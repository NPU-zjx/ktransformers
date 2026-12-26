"""Both Actors must share one resident round: export, park, wait for the publication, restore, continue."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ktrl.trainer.multiturn.actor_entry import FormalActorCallback
from ktrl.workers.engine.fsdp.actor import actor_rounds as rounds
from ktrl.workers.engine.fsdp.actor import actor_setup as setup
from ktrl.workers.engine.fsdp.actor_update import Evidence


ACTORS = (Evidence, FormalActorCallback)
NONCE, MANIFEST = "a" * 32, "b" * 64
STEPS = 2  # optimizer steps per rollout


class Rows:
    """Stands in for FixedRows, both for the running dataset and for the next batch."""

    def __init__(self, folder=None):
        self.rows = [dict(uid="new" if folder else "old")]
        self.valid_tokens = 7 if folder else 3
        self.configured = []

    def __len__(self):
        return len(self.rows)

    def configure(self, plan, round_index):
        self.configured.append(round_index)


class RoundsTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.calls = []
        self.rank = 0
        for index in (1, 2):
            (self.root / f"round-{index:02d}/actor").mkdir(parents=True)

        def start(target, *names, **kwargs):
            for name in names:
                patcher = patch.object(target, name, **kwargs)
                patcher.start()
                self.addCleanup(patcher.stop)

        def gather(out, value):
            out[:] = [value] * len(out)

        start(rounds.dist, "get_rank", side_effect=lambda: self.rank)
        start(rounds.dist, "get_world_size", return_value=1)
        start(rounds.dist, "barrier", "broadcast_object_list")
        start(rounds.dist, "all_gather_object", side_effect=gather)
        start(rounds.torch.cuda, "synchronize", "empty_cache")
        start(rounds, "release_cuda_gradients", return_value=0)
        start(rounds, "validate_rows")
        patcher = patch.object(rounds, "WAIT_SECONDS", 2)  # A lost message must fail the test, not hang it.
        patcher.start()
        self.addCleanup(patcher.stop)
        start(rounds, "FixedRows", side_effect=Rows)
        start(rounds, "get_projection_server_nonce", return_value=NONCE)
        for name in ("wait_projection_export", "cancel_projection_export", "cleanup_nonexpert_shm"):
            start(rounds, name, side_effect=lambda checkpoint, _name=name: self.calls.append(_name))
        for name in ("transition_gradients", "transition_packed_pool", "transition_bf16_compute", "transition_packed_weights"):
            start(rounds, name, side_effect=lambda *a, _name=name, resume, **k: self.transition(_name, resume, k))

    def transition(self, name, resume, options):
        self.calls.append(f"{name}:{'resume' if resume else 'retire'}")
        self.options = options
        return dict(layers=2, retired_storage_bytes=10, restored_storage_bytes=0, post_storage_bytes=0,
                    logical_bytes=10, mapped_bytes=16, seconds=0.5)

    def actor(self, cls, *, storage="packed", round_index=1, **actor):
        evidence = cls(self.root / f"round-{round_index:02d}/actor", Rows())
        log = self.calls.append
        parking = SimpleNamespace(
            parked=True, park=lambda *a: log("gpu:park") or {}, restore=lambda: log("gpu:restore") or {},
            park_optimizer=lambda optimizer: None, restore_optimizer=lambda: None)  # What they return without deferral.
        evidence.trainer = SimpleNamespace(
            optimizer="optimizer", args=SimpleNamespace(), seen=["old"], state=SimpleNamespace(global_step=round_index * STEPS),
            lr_scheduler=SimpleNamespace(last_epoch=round_index * STEPS), rollout_state_parking=parking,
            _save_checkpoint=lambda model, trial: log("export"))
        evidence.plan = dict(save_freq=0, actor=dict(dict(
            kt_config=dict(kt_full_weight_storage=storage), reclaim_actor_packed_pages=True, bf16_restore_threads=3,
            retire_actor_bf16_compute_copy=True, retire_cpu_gradients_during_rollout=True,
            exclusive_cpu_packed_weights=True, offload_gpu_state_during_rollout=True, ppo_epochs=1,
            optimizer_steps_per_rollout=STEPS, update_optimization=dict(compute_copy_audit_mode="sampled")), **actor))
        evidence.round_index, evidence.resident_rounds = round_index, 2
        evidence.start_step, evidence.target_step = (round_index - 1) * STEPS, round_index * STEPS
        evidence.projection_checkpoint = self.root / "checkpoint"
        evidence.events = []
        evidence.event = lambda phase, **fields: evidence.events.append(phase)
        evidence.finish_round = lambda model, *, model_only, synchronize: (
            log("finish"), evidence.park_round(model, synchronize))
        evidence.before_gradients_retired = lambda model: log("before_gradients_retired")
        evidence.before_exit = lambda model, state: log("before_exit")
        evidence.on_train_begin = lambda *a: log("train_begin")
        return evidence

    def write(self, name, **data):
        (self.root / name).write_text(json.dumps(data), encoding="utf-8")

    def release(self, round_index=1, **changes):
        step = round_index * STEPS
        self.write(f"round-{round_index:02d}/actor-release-compute-v{step}.json", **dict(dict(
            run_id="run", batch=0, round_step=round_index, actor_step=step, policy_version=f"v{step}", action="retire",
            publication_nonce=NONCE, manifest_sha256=MANIFEST), **changes))

    def end_step(self, evidence, step=None):
        """The shared part of on_step_end, without the audits and timings that a subclass adds before it."""
        control = SimpleNamespace(should_save=None, should_training_stop=False)
        state = SimpleNamespace(global_step=step or evidence.target_step)
        rounds.ResidentCallback.on_step_end(evidence, "args", state, control, "model")
        return control

    def test_neither_actor_keeps_its_own_copy(self):
        hooks = {"finish_round", "detail", "before_gradients_retired", "packed_weights_retired", "before_exit"}
        shared = {name for name, value in vars(rounds.ResidentCallback).items()
                  if callable(value) and not name.startswith("__")} - hooks - {"on_step_begin", "on_step_end"}
        self.assertLessEqual({"_handle_post_publication_release", "check_stop", "check_release", "check_ready"}, shared)
        for cls in ACTORS:
            self.assertTrue(issubclass(cls, rounds.ResidentCallback))
            self.assertFalse(shared & set(vars(cls)), cls)

    def test_order_of_a_full_round(self):
        for cls in ACTORS:
            with self.subTest(cls=cls.__name__):
                self.calls.clear()
                evidence = self.actor(cls)
                self.release()
                self.write("round-02/actor-ready.json", step=2)
                control = self.end_step(evidence)
                self.assertEqual(self.calls, [
                    "before_gradients_retired", "transition_gradients:retire", "export", "finish", "gpu:park",
                    "wait_projection_export", "cleanup_nonexpert_shm", "transition_packed_pool:retire",
                    "gpu:restore", "transition_packed_pool:resume", "transition_gradients:resume", "train_begin"])
                self.assertFalse(control.should_training_stop)
                self.assertFalse(control.should_save)
                self.assertTrue(evidence.trainer.args.save_only_model)
                self.assertEqual(evidence.trainer.args.output_dir, str(self.root / "round-01/actor/trainer"))
                self.assertEqual((evidence.round_index, evidence.start_step, evidence.target_step), (2, 2, 4))
                self.assertEqual(evidence.out, self.root / "round-02/actor")
                self.assertEqual((evidence.data.rows, evidence.data.valid_tokens), ([dict(uid="new")], 7))
                self.assertEqual(evidence.data.configured, [2])
                self.assertEqual(evidence.trainer.seen, [])
                self.assertIn("restore_s", evidence.phase_timings)
                self.assertIsNone(evidence.projection_checkpoint)
                ack = json.loads((self.root / "round-01/actor/release-compute-ack-v2-rank0.json").read_text())
                self.assertEqual({key: ack[key] for key in ("status", "round_step", "actor_step", "policy_version", "action",
                                                            "publication_nonce", "manifest_sha256", "retired_layers")},
                                 dict(status="ok", round_step=1, actor_step=2, policy_version="v2", action="retire",
                                      publication_nonce=NONCE, manifest_sha256=MANIFEST, retired_layers=2))
                for name in ("actor-restored", "actor-bf16-restored", "actor-packed-restored"):
                    self.assertTrue((self.root / f"round-02/{name}-rank0.json").is_file(), name)
                    (self.root / f"round-02/{name}-rank0.json").unlink()

    def test_restore_uses_the_configured_threads_and_audit(self):
        evidence = self.actor(Evidence)
        evidence.resume_compute("model", "optimizer")
        self.assertEqual(self.options, dict(expect_mode="mmap_slab", threads=3, audit_mode="sampled"))
        evidence = self.actor(Evidence, storage="legacy", reclaim_actor_packed_pages=False)
        evidence.resume_compute("model", "optimizer")
        self.assertEqual((self.calls[-1], self.options), ("transition_bf16_compute:resume", dict(threads=3)))

    def test_legacy_storage_swaps_both_copies(self):
        for cls in ACTORS:
            with self.subTest(cls=cls.__name__):
                self.calls.clear()
                evidence = self.actor(cls, storage="legacy", retire_cpu_gradients_during_rollout=False)
                self.release()
                self.write("round-02/actor-ready.json", step=2)
                self.end_step(evidence)
                self.assertEqual([call for call in self.calls if call.startswith("transition")], [
                    "transition_packed_weights:retire", "transition_bf16_compute:retire",
                    "transition_bf16_compute:resume", "transition_packed_weights:resume"])

    def test_nothing_is_retired_when_the_recipe_keeps_it(self):
        for cls in ACTORS:
            with self.subTest(cls=cls.__name__):
                self.calls.clear()
                evidence = self.actor(cls, retire_actor_bf16_compute_copy=False, retire_cpu_gradients_during_rollout=False,
                                      offload_gpu_state_during_rollout=False)
                evidence.trainer.rollout_state_parking.parked = False
                self.release(action="noop")
                self.write("round-02/actor-ready.json", step=2)
                self.end_step(evidence)
                self.assertEqual(self.calls, ["export", "finish", "wait_projection_export", "cleanup_nonexpert_shm", "train_begin"])
                ack = json.loads((self.root / "round-01/actor/release-compute-ack-v2-rank0.json").read_text())
                self.assertEqual((ack["action"], ack["retired_layers"], ack["post_storage_bytes"]), ("noop", 0, None))

    def test_save_frequency_selects_a_full_checkpoint(self):
        evidence = self.actor(FormalActorCallback, round_index=2)
        evidence.plan["save_freq"] = 2
        self.release(2)
        self.end_step(evidence)
        self.assertFalse(evidence.trainer.args.save_only_model)

    def test_last_round_stops_after_the_publication(self):
        for cls in ACTORS:
            with self.subTest(cls=cls.__name__):
                self.calls.clear()
                evidence = self.actor(cls, round_index=2)
                self.release(2)
                self.assertTrue(self.end_step(evidence).should_training_stop)
                self.assertEqual(self.calls[-2:], ["transition_packed_pool:retire", "before_exit"])

    def test_steps_inside_a_rollout_do_not_publish(self):
        for cls in ACTORS:
            evidence = self.actor(cls)
            control = self.end_step(evidence, step=1)
            self.assertEqual((self.calls, control.should_training_stop, control.should_save), ([], False, False))

    def test_deferred_optimizer_state_is_parked_between_steps(self):
        for cls in ACTORS:
            with self.subTest(cls=cls.__name__):
                evidence = self.actor(cls)
                fields = {}
                evidence.event = lambda phase, **values: fields.update({phase: values})
                evidence.trainer.rollout_state_parking.park_optimizer = (
                    lambda optimizer: self.calls.append(f"park:{optimizer}") or dict(bytes=8, seconds=0.1))
                evidence.trainer.rollout_state_parking.restore_optimizer = (
                    lambda: self.calls.append("restore") or dict(bytes=8, seconds=0.2))
                self.calls.clear()
                evidence.restore_optimizer(0)
                self.end_step(evidence, step=1)
                self.assertEqual(self.calls, ["restore", "park:optimizer"])
                self.assertEqual(evidence.phase_timings["optimizer_restore_s"], 0.2)
                self.assertEqual(fields["optimizer_state_restored"], dict(optimizer_step=0, bytes=8, seconds=0.2))
                self.assertEqual(fields["optimizer_state_parked"], dict(optimizer_step=1, bytes=8, seconds=0.1))
                # After the last step the whole state is exported and parked for the rollout, as without deferral.
                self.calls.clear()
                evidence.resident_rounds = None
                self.end_step(evidence)
                self.assertEqual(self.calls, [])

    def test_multi_turn_restores_before_the_step(self):
        evidence = self.actor(FormalActorCallback)
        evidence.event = lambda phase, **fields: self.calls.append(phase)
        evidence.trainer.grad_norm = 1.0
        evidence.trainer.rollout_state_parking.restore_optimizer = lambda: dict(bytes=8, seconds=0.2)
        evidence.on_pre_optimizer_step(None, SimpleNamespace(global_step=0), None, SimpleNamespace(param_groups=[dict(lr=1e-6)]))
        self.assertEqual(self.calls, ["optimizer_state_restored", "optimizer_start"])

    def test_a_single_run_ends_without_waiting(self):
        for cls, saves in ((Evidence, True), (FormalActorCallback, False)):
            evidence = self.actor(cls)
            evidence.resident_rounds = None
            control = self.end_step(evidence)
            self.assertEqual((self.calls, control.should_training_stop, control.should_save), ([], True, saves))

    def test_stop_cancels_the_publication(self):
        for cls in ACTORS:
            for rank in (0, 1):
                with self.subTest(cls=cls.__name__, rank=rank):
                    self.rank = rank
                    evidence = self.actor(cls)
                    self.calls.clear()
                    self.write("actor-stop.json", step=1)
                    self.assertEqual(evidence._handle_post_publication_release("model", evidence.trainer), "stop")
                    self.assertEqual(self.calls, ["cancel_projection_export", "cleanup_nonexpert_shm"] if rank == 0 else [])
                    self.assertIsNone(evidence.projection_checkpoint)
                    self.assertFalse(list(self.root.rglob("release-compute-ack-*")))

    def test_nothing_is_exported_after_a_failed_publication(self):
        for cls in ACTORS:
            for round_index in (1, 2):  # Also in the last round.
                with self.subTest(cls=cls.__name__, round_index=round_index):
                    self.calls.clear()
                    evidence = self.actor(cls, round_index=round_index)
                    self.write("actor-stop.json", step=round_index, reason="publication_failed")
                    self.assertTrue(self.end_step(evidence).should_training_stop)
                    self.assertEqual(self.calls[-2:], ["cancel_projection_export", "cleanup_nonexpert_shm"])
                    self.assertNotIn("before_exit", self.calls)

    def test_stop_while_waiting_for_the_next_batch(self):
        for cls in ACTORS:
            with self.subTest(cls=cls.__name__):
                self.calls.clear()
                evidence = self.actor(cls)
                self.release()
                self.write("actor-stop.json", step=1)
                self.assertTrue(self.end_step(evidence).should_training_stop)
                self.assertNotIn("gpu:restore", self.calls)
                self.assertNotIn("before_exit", self.calls)
                self.assertEqual(evidence.round_index, 1)

    def test_broken_handshakes_close_the_weight_server(self):
        def early():
            self.write("round-02/actor-ready.json", step=2)

        def wrong_nonce():
            self.release(publication_nonce="c" * 32)

        for cls in ACTORS:
            for prepare, error, message in ((early, RuntimeError, "Protocol violation"),
                                            (wrong_nonce, RuntimeError, "nonce mismatch"),
                                            (lambda: None, TimeoutError, "Timed out")):
                with self.subTest(cls=cls.__name__, message=message):
                    self.calls.clear()
                    for path in self.root.glob("round-*/actor-*.json"):
                        path.unlink()
                    prepare()
                    evidence = self.actor(cls)
                    with patch.object(rounds, "WAIT_SECONDS", 0), self.assertRaisesRegex(error, message):
                        evidence._handle_post_publication_release("model", evidence.trainer)
                    self.assertEqual(self.calls, ["cancel_projection_export", "cleanup_nonexpert_shm"])
                    self.assertIsNone(evidence.projection_checkpoint)

    def test_release_for_another_round_is_rejected(self):
        for cls in ACTORS:
            for changes in (dict(round_step=2), dict(actor_step=4), dict(policy_version="v1"), dict(action="noop"),
                            dict(publication_nonce=""), dict(publication_nonce=None), dict(manifest_sha256="b"),
                            dict(manifest_sha256=None)):
                with self.subTest(cls=cls.__name__, **changes):
                    self.calls.clear()
                    self.release(**changes)
                    evidence = self.actor(cls)
                    with self.assertRaisesRegex(RuntimeError, "Invalid post-publication release"):
                        evidence._handle_post_publication_release("model", evidence.trainer)
                    self.assert_closed_without_ack(evidence)

    def test_repeated_release_is_rejected(self):
        for cls in ACTORS:
            with self.subTest(cls=cls.__name__):
                self.calls.clear()
                self.release()
                evidence = self.actor(cls)
                evidence._last_released_step = 2
                with self.assertRaisesRegex(RuntimeError, "out-of-order"):
                    evidence._handle_post_publication_release("model", evidence.trainer)
                self.assert_closed_without_ack(evidence)

    def test_ranks_must_read_the_same_release(self):
        def gather(out, value):
            out[:] = [value, dict(value, run_id="another run")]

        for cls in ACTORS:
            with self.subTest(cls=cls.__name__), patch.object(rounds.dist, "get_world_size", return_value=2), \
                    patch.object(rounds.dist, "all_gather_object", side_effect=gather):
                self.calls.clear()
                self.release()
                evidence = self.actor(cls)
                with self.assertRaisesRegex(RuntimeError, "differed across ranks"):
                    evidence._handle_post_publication_release("model", evidence.trainer)
                self.assert_closed_without_ack(evidence)

    def test_stop_for_another_round_is_rejected(self):
        for cls in ACTORS:
            for message in (dict(step=2), dict(step=0), dict(reason="no step")):
                with self.subTest(cls=cls.__name__, **message):
                    self.calls.clear()
                    self.write("actor-stop.json", **message)
                    evidence = self.actor(cls)
                    with self.assertRaisesRegex(RuntimeError, "different Actor step"):
                        evidence._handle_post_publication_release("model", evidence.trainer)
                    self.assert_closed_without_ack(evidence)

    def test_batch_for_another_round_is_rejected_before_any_restore(self):
        for cls in ACTORS:
            for message in (dict(step=1), dict(step=3), dict(reason="no step")):
                with self.subTest(cls=cls.__name__, **message):
                    self.calls.clear()
                    evidence = self.actor(cls)
                    self.release()
                    self.write("round-02/actor-ready.json", **message)
                    with self.assertRaisesRegex(RuntimeError, "wrong Actor step"):
                        self.end_step(evidence)
                    self.assertEqual(self.calls[-1], "transition_packed_pool:retire")
                    self.assertEqual((evidence.round_index, evidence.trainer.seen), (1, ["old"]))

    def assert_closed_without_ack(self, evidence):
        self.assertEqual(self.calls, ["cancel_projection_export", "cleanup_nonexpert_shm"])
        self.assertIsNone(evidence.projection_checkpoint)
        self.assertFalse(list(self.root.rglob("release-compute-ack-*")))

    def test_unused_or_repeated_responses_are_rejected(self):
        for cls in ACTORS:
            for seen in ([], ["old", "old"], ["other"]):
                evidence = self.actor(cls)
                evidence.trainer.seen = seen
                with self.subTest(cls=cls.__name__, seen=seen), self.assertRaises(AssertionError):
                    evidence.park_round("model", True)
                self.assertNotIn("gpu:park", self.calls)
            evidence = self.actor(cls)
            evidence.trainer.state.global_step -= 1
            with self.assertRaises(AssertionError):
                evidence.park_round("model", True)

    def test_allocator_phases_reach_the_observer(self):
        evidence = self.actor(FormalActorCallback)
        evidence.allocator_adapter = SimpleNamespace()
        self.release()
        self.write("round-02/actor-ready.json", step=2)
        self.end_step(evidence)
        self.assertEqual(evidence.allocator_adapter._seventask_allocator_phase, "after_to")


class SetupTest(unittest.TestCase):
    def test_the_recipe_selects_deferred_optimizer_restore(self):
        for option in ({}, dict(defer_optimizer_restore=True)):
            with self.subTest(option=option):
                plan = dict(rollout_correction=None, actor=dict(
                    parking_slab_mib=0, mixed_precision_policy=dict(reduce_dtype="bfloat16"), **option))
                plugin = SimpleNamespace(set_state_dict_type=lambda kind: None)
                trainer = SimpleNamespace(args=SimpleNamespace(), accelerator=SimpleNamespace(
                    state=SimpleNamespace(fsdp_plugin=plugin)))
                evidence = SimpleNamespace(plan=plan, data=None, resident_rounds=2)
                setup.build_trainer(lambda *a, **k: trainer, evidence, model=None, args=None)
                self.assertEqual(trainer.rollout_state_parking.optimizer_parking is not None, bool(option))

    def test_round_and_step_follow_the_checkpoint(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "trainer_state.json").write_text(json.dumps(dict(global_step=6)))
            plan = dict(actor=dict(optimizer_steps_per_rollout=STEPS))
            for cls in ACTORS:
                for resume, expected in ((False, (0, 2, 1)), (True, (6, 8, 4))):
                    with patch.object(setup, "FixedRows", side_effect=Rows), patch.object(setup, "validate_rows"), \
                            patch.object(rounds.dist, "get_rank", return_value=0):
                        evidence = setup.first_round(cls, plan, root / "batch", root, root, resume, 5)
                    self.assertEqual((evidence.start_step, evidence.target_step, evidence.round_index), expected)
                    self.assertEqual((evidence.data.configured, evidence.resident_rounds), ([expected[2]], 5))
                    self.assertEqual(evidence.resume_checkpoint, root)

    def test_model_length_covers_every_later_batch(self):
        actor = dict(kt_config=dict(kt_activation_policy=dict(gpu="none")), learning_rate=1e-6, weight_decay=0.05,
                     betas=[0.8, 0.95], clip_grad=0.5)
        plan = dict(actor=actor, inputs=dict(context_length=4096, seed=3), gradient_accumulation_steps=2,
                    optimizer_schedule_steps=9, model=dict(architecture="Qwen3MoeForCausalLM"))
        data = SimpleNamespace(rows=[dict(prompt=[1] * 5, response=[2] * 6), dict(prompt=[1], response=[2])])
        for resident, length in ((None, 11), (3, 4096)):
            evidence = SimpleNamespace(plan=plan, data=data, resident_rounds=resident, out=Path("out"))
            with patch.object(setup, "TrainingArguments", side_effect=lambda **kwargs: kwargs):
                args = setup.training_arguments(evidence, Path("checkpoint"))
            self.assertEqual(args["kt_config"]["kt_model_max_length"], length)
            self.assertEqual(args["kt_config"]["kt_expert_checkpoint_path"], "checkpoint")
            self.assertEqual((args["learning_rate"], args["weight_decay"], args["adam_beta1"], args["adam_beta2"],
                              args["max_grad_norm"], args["max_steps"], args["seed"]), (1e-6, 0.05, 0.8, 0.95, 0.5, 9, 3))
        self.assertNotIn("kt_model_max_length", actor["kt_config"])


if __name__ == "__main__":
    unittest.main()
