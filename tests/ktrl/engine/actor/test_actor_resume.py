"""CPU regression for the pre-backward resume checks of both Actors."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from ktrl.workers.engine.fsdp.optim.master_adamw import MasterAdamW
from ktrl.trainer.multiturn.actor_entry import FormalActorCallback
from ktrl.trainer.resume import check_resume_proof, verify_actor_resume
from ktrl.workers.engine.fsdp.memory.residency import GPUStateParking


def make_actor():
    model = torch.nn.Linear(3, 1, bias=False, dtype=torch.bfloat16)
    model.weight.data.fill_(0.5)
    optimizer = MasterAdamW(model.parameters(), cpu_parameters=[model.weight], cpu_threads=1, lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    return model, optimizer, scheduler


def update(model, optimizer, scheduler):
    optimizer.zero_grad()
    model(torch.tensor([[1., -2., 3.]], dtype=torch.bfloat16)).float().square().sum().backward()
    optimizer.step()
    scheduler.step()


class ActorResumeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.checkpoint = Path(tmp.name) / "moved/checkpoint-2"
        self.plan = {"actor": {"optimizer_steps_per_rollout": 1}}
        self.model, self.optimizer, self.scheduler = make_actor()
        for _ in range(2):
            update(self.model, self.optimizer, self.scheduler)

    def verify(self, previous_records=None):
        return verify_actor_resume(
            samples=dict(self.model.named_parameters()), optimizer=self.optimizer, plan=self.plan,
            scheduler_epoch=self.scheduler.last_epoch, step=2, rank=0,
            checkpoint=self.checkpoint, previous_records=previous_records,
        )

    def test_standalone_checkpoint_next_update_matches_uninterrupted(self):
        reference = self.model, self.optimizer, self.scheduler
        with tempfile.TemporaryDirectory() as source:
            for obj, name in zip(reference, ("model", "optimizer", "scheduler")):
                torch.save(obj.state_dict(), Path(source) / f"{name}.pt")
            shutil.copytree(source, self.checkpoint)
        self.model, self.optimizer, self.scheduler = make_actor()
        for obj, name in zip((self.model, self.optimizer, self.scheduler), ("model", "optimizer", "scheduler")):
            obj.load_state_dict(torch.load(self.checkpoint / f"{name}.pt", weights_only=True))
        result = self.verify()
        self.assertEqual(result, dict(audit_source="none", exact_parameter_and_moment_positions=0))
        proof = dict(result, restored_step=2, scheduler_epoch=2, verified_before_backward=True)
        check_resume_proof(proof, step=2, epoch=2, from_disk=True, audit=False)
        for disk, audit in ((True, True), (False, False)):
            with self.assertRaises(ValueError):
                check_resume_proof(proof, step=2, epoch=2, from_disk=disk, audit=audit)
        update(*reference)
        update(self.model, self.optimizer, self.scheduler)
        self.assertTrue(torch.equal(self.model.weight, reference[0].weight))
        self.assertEqual(self.scheduler.state_dict(), reference[2].state_dict())
        for key in ("step", "exp_avg", "exp_avg_sq", "master"):
            self.assertTrue(torch.equal(self.optimizer.state[self.model.weight][key],
                                        reference[1].state[reference[0].weight][key]), key)

    def test_audit_checks_weight_moments_and_master(self):
        p = self.model.weight
        slots = self.optimizer.state[p]
        point = dict(local_flat_index=0, after=p[0, 0].item())
        point.update({key: slots[key][0, 0].item() for key in ("exp_avg", "exp_avg_sq", "master")})
        records = [dict(name="weight", step=2, examples=[point])]
        self.plan["resume_audit"] = True
        with self.assertRaisesRegex(ValueError, "update-rank0"):
            self.verify()
        log = self.checkpoint.parent.parent / "update-rank0.json"
        for disk in (False, True):
            if disk:
                log.write_text(json.dumps(records))
            proof = self.verify(None if disk else records)
            self.assertEqual(proof["exact_parameter_and_moment_positions"], 1)
            check_resume_proof(dict(proof, restored_step=2, scheduler_epoch=2, verified_before_backward=True),
                               step=2, epoch=2, from_disk=disk, audit=True)
        for key in ("after", "exp_avg", "exp_avg_sq", "master"):
            with self.subTest(key=key):
                log.write_text(json.dumps([dict(records[0], examples=[dict(point, **{key: 123.})])]))
                with self.assertRaisesRegex(ValueError, "mismatch"):
                    self.verify()
        log.write_text("[]")
        with self.assertRaisesRegex(ValueError, "no parameter"):
            self.verify()
        self.plan["resume_audit"] = False
        log.write_text("invalid JSON")
        self.assertEqual(self.verify()["audit_source"], "none")
        self.assertEqual(self.verify(records)["audit_source"], "memory")

    def test_checkpoint_only_still_checks_scheduler_and_adam(self):
        self.scheduler.last_epoch = 1
        with self.assertRaisesRegex(ValueError, "scheduler"):
            self.verify()
        self.scheduler.last_epoch = 2
        slots = self.optimizer.state[self.model.weight]
        slots["step"].fill_(1)
        with self.assertRaisesRegex(ValueError, "optimizer step"):
            self.verify()
        slots["step"].fill_(2)
        del slots["exp_avg"]
        with self.assertRaisesRegex(ValueError, "Incomplete Adam"):
            self.verify()
        self.optimizer.state.clear()
        self.optimizer.state[torch.nn.Parameter(torch.zeros(1))] = slots
        with self.assertRaisesRegex(ValueError, "missing Adam state for weight"):
            self.verify()
        self.optimizer.state.clear()
        with self.assertRaisesRegex(ValueError, "nonempty Adam"):
            self.verify()


class MultiturnResumeTest(unittest.TestCase):
    """The multi-turn Actor checks the state it continues from, whether it came from disk or stayed in memory."""

    def setUp(self):
        self.model = torch.nn.ParameterDict({
            name: torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16)) for name in ("expert", "gate", "q_proj")})
        self.optimizer = MasterAdamW(self.model.parameters(), cpu_parameters=list(self.model.values()), cpu_threads=1, lr=0.01)
        for _ in range(4):
            self.optimizer.zero_grad()
            sum(p.float().square().sum() for p in self.model.values()).backward()
            self.optimizer.step()
        self.model._kt_wrappers = []

    def begin(self, step=4, epoch=2, optimizer=None):
        """Run on_train_begin; return whether it got as far as the old log probabilities."""
        calls = []
        with tempfile.TemporaryDirectory() as folder, patch("torch.distributed.get_rank", return_value=0):
            actor = FormalActorCallback(Path(folder), None, step)
        actor.plan = dict(actor=dict(optimizer_steps_per_rollout=2))
        actor.cpu_parameters = [("kt.layers.0.experts.base.gate_proj", self.model["expert"])]
        actor.check_model = lambda model, state: ([], [
            ("model.layers.0.self_attn.q_proj.weight", self.model["q_proj"]), ("model.layers.0.mlp.gate.weight", self.model["gate"])])
        actor.event = lambda *a, **k: None
        actor.trainer = SimpleNamespace(
            lr_scheduler=SimpleNamespace(last_epoch=epoch), freeze_old_logp=calls.append,
            optimizer=optimizer or self.optimizer, rollout_state_parking=GPUStateParking())
        try:
            actor.on_train_begin(None, SimpleNamespace(global_step=step), None, self.model, optimizer or self.optimizer)
        finally:
            self.reached = bool(calls)
        return self.reached

    def test_matching_state_is_accepted(self):
        self.assertTrue(self.begin())

    def test_a_new_run_has_nothing_to_check(self):
        self.assertTrue(self.begin(step=0, epoch=0, optimizer=SimpleNamespace(state={})))

    def test_wrong_state_stops_before_any_forward(self):
        def rejected(message, **kwargs):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self.begin(**kwargs)
            self.assertFalse(self.reached)

        rejected("scheduler", epoch=1)
        rejected("optimizer step", step=6, epoch=3)
        rejected("nonempty Adam", optimizer=SimpleNamespace(state={}))
        for name in ("expert", "gate", "q_proj"):
            state = {p: slots for p, slots in self.optimizer.state.items() if p is not self.model[name]}
            rejected("missing Adam state", optimizer=SimpleNamespace(state=state))
        del self.optimizer.state[self.model["gate"]]["exp_avg_sq"]
        rejected("Incomplete Adam")
