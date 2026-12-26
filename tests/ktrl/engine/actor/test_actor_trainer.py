"""The single-turn and multi-turn trainers must share one loss, one clipping path and one optimizer setup."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import Trainer

from ktrl.trainer.multiturn.actor_entry import MultiturnGRPOTrainer
from ktrl.workers.engine.fsdp.actor.actor_trainer import BaseGRPOTrainer
from ktrl.workers.engine.fsdp.actor_update import GRPOTrainer


TRAINERS = (GRPOTrainer, MultiturnGRPOTrainer)
WORLD, GAS, TOKENS = 4, 2, 37


class SharedTrainerTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        (self.out / "old_logp").mkdir()
        for name, value in (("get_world_size", WORLD), ("get_rank", 0)):
            patcher = patch(f"torch.distributed.{name}", return_value=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = patch("torch.cuda.synchronize")
        patcher.start()
        self.addCleanup(patcher.stop)

        torch.manual_seed(11)
        self.targets = torch.randint(0, 19, (12,))
        self.logits = torch.randn(12, 19)
        self.mask = torch.arange(12) % 5 != 0
        # Wide enough to reach the lower, upper and dual clip bounds.
        self.old = self.logp(self.logits) + torch.linspace(-2, 2, 12)
        torch.save(self.old, self.out / "old_logp/u0.pt")

    def logp(self, logits):
        return logits.log_softmax(-1).gather(1, self.targets[:, None]).squeeze(1)

    def trainer(self, cls, *, clip_impl="joint_sumsq", **algorithm):
        events = []
        evidence = SimpleNamespace(
            out=self.out, rank=0, start_step=3, target_step=4, cpu_parameters=[], phase_timings={}, events=events,
            event=lambda phase, **fields: events.append((phase, fields)),
            plan=dict(actor=dict(update_optimization=dict(clip_impl=clip_impl, clip_threads=1,
                                                          clip_audit_mode="sampled", audit_sample_elements=8)),
                      algorithm_params=dict(dict(clip_ratio_low=0.2, clip_ratio_high=0.28, clip_ratio_c=3.0), **algorithm)),
        )
        trainer = object.__new__(cls)
        digest = hashlib.sha256((self.out / "old_logp/u0.pt").read_bytes()).hexdigest()
        trainer.__dict__.update(
            evidence=evidence, seen=[], step_seen=[], scale_checks=0, old_hashes={"u0": digest},
            rollout_correction=dict(rollout_is=None, rollout_rs=None, bypass_mode=False),
            state=SimpleNamespace(global_step=3), current_gradient_accumulation_steps=GAS,
            response_logp=lambda model, ids, n: self.logp(model),
        )
        return trainer

    def inputs(self, advantage, **changes):
        return dict(dict(uid="u0", input_ids=torch.cat([torch.zeros(3, dtype=torch.long), self.targets])[None],
                         advantage=torch.tensor(advantage), response_length=12, response_mask=self.mask,
                         rollout_logprobs=torch.tensor([]), policy_version="v3", loss_tokens=TOKENS,
                         ppo_epoch=0, minibatch=0), **changes)

    def test_shared_steps_are_defined_once(self):
        shared = ("_save_checkpoint", "create_optimizer", "create_scheduler", "_get_train_sampler",
                  "freeze_old_logp", "compute_loss", "record_ratio", "clip_gradients", "record_grad_norm")
        for cls in TRAINERS:
            self.assertTrue(issubclass(cls, BaseGRPOTrainer))
            self.assertEqual([name for name in shared if name in vars(cls)], [], cls.__name__)

    def test_loss_and_gradient_match_the_formula(self):
        low, high, dual = 0.1, 0.4, 2.5
        for advantage in (1.5, -0.75):
            reference = self.logits.clone().requires_grad_()
            ratio = (self.logp(reference) - self.old).exp()
            tokens = torch.maximum(-advantage * ratio, -advantage * ratio.clamp(1 - low, 1 + high))
            if advantage < 0:
                self.assertTrue((tokens > -dual * advantage)[self.mask].any())
                tokens = torch.minimum(tokens, torch.tensor(-dual * advantage))
            wanted = tokens[self.mask].sum() * WORLD * GAS / TOKENS
            wanted.backward()
            for cls in TRAINERS:
                with self.subTest(trainer=cls.__name__, advantage=advantage):
                    trainer = self.trainer(cls, clip_ratio_low=low, clip_ratio_high=high, clip_ratio_c=dual)
                    logits = self.logits.clone().requires_grad_()
                    loss = trainer.compute_loss(logits, self.inputs(advantage))
                    (loss / GAS).backward()  # The native Trainer divides by GAS before backward.
                    torch.testing.assert_close(loss, wanted, atol=1e-6, rtol=1e-6)
                    torch.testing.assert_close(logits.grad * GAS, reference.grad, atol=1e-6, rtol=1e-5)
                    self.assertEqual(logits.grad[~self.mask].count_nonzero().item(), 0)
                    self.assertEqual((trainer.seen, trainer.step_seen), (["u0"], ["u0"]))

    def test_observers_run_in_order_and_do_not_change_the_loss(self):
        expected = {GRPOTrainer: ["actor_forward_start", "ppo_ratio", "backward_start", "backward_loss_scale"],
                    MultiturnGRPOTrainer: ["ppo_ratio", "backward_start"]}
        results = []
        for cls in (BaseGRPOTrainer, *TRAINERS):
            trainer, logits = self.trainer(cls), self.logits.clone().requires_grad_()
            loss = trainer.compute_loss(logits, self.inputs(1.5))
            (loss / GAS).backward()
            self.assertEqual([name for name, _ in trainer.evidence.events], expected.get(cls, []))
            results.append((loss.detach(), logits.grad))
        for loss, grad in results[1:]:
            self.assertTrue(torch.equal(loss, results[0][0]) and torch.equal(grad, results[0][1]))

    def test_invalid_updates_are_rejected(self):
        for cls in TRAINERS:
            with self.subTest(trainer=cls.__name__):
                trainer, logits = self.trainer(cls), self.logits.clone().requires_grad_()
                trainer.compute_loss(logits, self.inputs(1.0))
                with self.assertRaisesRegex(RuntimeError, "Duplicate response"):
                    trainer.compute_loss(logits, self.inputs(1.0))
                trainer = self.trainer(cls)
                trainer.old_hashes["u0"] = "0" * 64
                with self.assertRaisesRegex(RuntimeError, "Frozen old logp changed"):
                    trainer.compute_loss(self.logits, self.inputs(1.0))

    def test_both_record_the_same_ratio(self):
        low, high = 0.1, 1.0
        ratio = (self.logp(self.logits) - self.old)[self.mask].exp()
        self.assertTrue(((ratio > 1 + low) & (ratio < 1 + high)).any())  # Tells the two bounds apart.
        for advantage in (1.5, -0.75):
            outside = (ratio > 1 + high) if advantage > 0 else (ratio < 1 - low)  # Where clipping raises the loss.
            for cls in TRAINERS:
                with self.subTest(trainer=cls.__name__, advantage=advantage):
                    trainer = self.trainer(cls, clip_ratio_low=low, clip_ratio_high=high)
                    trainer.compute_loss(self.logits.clone().requires_grad_(), self.inputs(advantage))
                    record = dict(trainer.evidence.events)["ppo_ratio"]
                    self.assertEqual((record["uid"], record["optimizer_step"], record["tokens"]), ("u0", 3, len(ratio)))
                    self.assertEqual(record["nonunit_tokens"], int((ratio != 1).sum()))
                    for key, wanted in (("ratio_mean", ratio.mean()), ("ratio_min", ratio.min()), ("ratio_max", ratio.max()),
                                        ("clip_fraction", outside.float().mean()), ("approx_kl", -ratio.log().mean())):
                        self.assertAlmostEqual(record[key], wanted.item(), places=5, msg=key)
                    trainer = self.trainer(cls)
                    trainer.record_ratio(self.inputs(advantage), self.old, self.old, torch.zeros(12, dtype=torch.bool))
                    self.assertEqual(trainer.evidence.events, [])

    def test_responses_of_another_policy_are_rejected_before_any_forward(self):
        for cls in TRAINERS:
            for versions, accepted in ((("v3", "v3"), True), ((None, "v3"), True), (("v3", "v2"), False), (("v4", "v4"), False)):
                with self.subTest(trainer=cls.__name__, versions=versions):
                    trainer = self.trainer(cls)
                    trainer.train_dataset = SimpleNamespace(rows=[
                        dict(uid=f"u{i}", policy_version=version) for i, version in enumerate(versions)])
                    model = SimpleNamespace(eval=lambda: (_ for _ in ()).throw(InterruptedError))  # First use of the model.
                    with self.assertRaisesRegex(*((InterruptedError, "") if accepted else (RuntimeError, "Actor is at v3.*u1"))):
                        trainer.freeze_old_logp(model)

    def test_native_clipping_stays_available(self):
        parameter = torch.nn.Parameter(torch.zeros(4))
        for cls in TRAINERS:
            for norm in (0.75, float("nan")):
                with self.subTest(trainer=cls.__name__, norm=norm):
                    parameter.grad = torch.full((4,), 0.375)  # Norm 0.75, below max_grad_norm.
                    trainer = self.trainer(cls, clip_impl="legacy")
                    trainer.__dict__.update(args=SimpleNamespace(max_grad_norm=1.0),
                                            optimizer=SimpleNamespace(param_groups=[dict(params=[parameter])]))
                    model = torch.nn.ParameterList([parameter])
                    with patch.object(Trainer, "_clip_grad_norm", return_value=torch.tensor(norm)) as native:
                        if norm == norm:
                            self.assertEqual(trainer._clip_grad_norm(model).item(), norm)
                            self.assertEqual(trainer.grad_norm, norm)
                        else:
                            with self.assertRaisesRegex(RuntimeError, "invalid full gradient norm"):
                                trainer._clip_grad_norm(model)
                    native.assert_called_once()


if __name__ == "__main__":
    unittest.main()
