"""Resident rounds shared by the single-turn and multi-turn Actors.

One Actor process serves many rollouts. After the optimizer steps of a rollout it
  1. exports the weights and parks its GPU state, so that the rollout can use the memory;
  2. waits until the controller has published the weights, then retires the CPU compute copy;
  3. waits for the next batch, restores its state and starts the next round.
With actor.defer_optimizer_restore, optimizer state returns only for optimizer.step().
A subclass supplies finish_round and may override the hooks.
"""
import json
import os
import time

import torch
import torch.distributed as dist
from kt_kernel.sft import get_kt_named_trainable_params
from transformers import TrainerCallback

from ktrl.weights.nonexpert_shm import cleanup_nonexpert_shm
from ktrl.weights.projection_stream import (
    cancel_projection_export,
    get_projection_server_nonce,
    wait_projection_export,
)
from ktrl.workers.engine.fsdp.memory.cpu_residency import (
    transition_bf16_compute,
    transition_gradients,
    transition_packed_pool,
    transition_packed_weights,
)
from ktrl.workers.engine.fsdp.memory.residency import release_cuda_gradients

from .actor_batch import FixedRows, validate_rows
from .actor_trainer import save

WAIT_SECONDS = 21600


def packed_page_mode(plan):
    return "mmap_slab" if plan["actor"]["reclaim_actor_packed_pages"] else "legacy"


class ResidentCallback(TrainerCallback):
    save_on_exit = False  # Whether the Trainer saves after the last step of a non-resident run.
    allocator_adapter = None
    projection_checkpoint = None  # Set by the Trainer while this Actor serves its weights to the rollout.

    def __init__(self, folder, dataset, start_step=0):
        self.out, self.data = folder, dataset
        self.start_step, self.target_step = start_step, start_step + 1
        self.rank = dist.get_rank()
        self.trainer = None
        self.plan = None
        self.round_index = 1
        self.resident_rounds = None
        self.resume_checkpoint = None
        self.cpu_parameters = []
        self.phase_timings = {}
        self._last_released_step = start_step

    # What a subclass supplies.
    def finish_round(self, model, *, model_only, synchronize=False):
        """Verify the round, call park_round and write accepted.json."""
        raise NotImplementedError

    def detail(self, phase, **fields):
        """Residency details that only the single-turn Actor logs."""

    def before_gradients_retired(self, model):
        """Last point of a round at which the CPU gradients are still in memory."""

    def packed_weights_retired(self, result):
        """After the legacy packed CPU weights are released."""

    def before_exit(self, model, state):
        """After the last round is published, before training stops."""

    # Shared helpers.
    def event(self, phase, **fields):
        item = dict(phase=phase, rank=self.rank, time_unix_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(),
                    allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(), **fields)
        with (self.out / f"events-rank{self.rank}.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(item, allow_nan=False) + "\n")

    def set_allocator_phase(self, name):
        if self.allocator_adapter is not None:
            self.allocator_adapter._seventask_allocator_phase = name

    def park_optimizer(self, step):
        """Keep deferred optimizer state on CPU during the backward passes. No effect unless the recipe defers it."""
        parked = self.trainer.rollout_state_parking.park_optimizer(self.trainer.optimizer)
        if parked:
            self.event("optimizer_state_parked", optimizer_step=step, **parked)

    def restore_optimizer(self, step):
        """Return deferred optimizer state to CUDA before anything reads its values."""
        restored = self.trainer.rollout_state_parking.restore_optimizer()
        if restored:
            self.event("optimizer_state_restored", optimizer_step=step, **restored)
            self.phase_timings["optimizer_restore_s"] = restored["seconds"]

    @property
    def single_packed_pool(self):
        return self.plan["actor"]["kt_config"].get("kt_full_weight_storage", "legacy") == "packed"

    def check_model(self, model, state):
        """Check parameter ownership and precision; return the named KT parameters and FSDP2 shards."""
        trainer, actor = self.trainer, self.plan["actor"]
        assert trainer.is_kt_enabled and trainer.accelerator.is_fsdp2
        assert trainer.accelerator.gradient_accumulation_steps == 1
        if state.global_step != self.start_step:
            raise ValueError("Actor global step differs from expected start step")
        owned = list(get_kt_named_trainable_params(model))
        ndim = 1 if self.single_packed_pool else 3
        self.cpu_parameters = [(n, p) for n, p in owned if p.device.type == "cpu" and p.ndim == ndim]
        layers = len(model._kt_wrappers)
        assert layers and len(self.cpu_parameters) == (3 * layers if self.rank == 0 else 0), (
            self.rank, len(self.cpu_parameters))
        shards = [(n, p) for n, p in model.named_parameters() if hasattr(p, "to_local")]
        assert shards
        assert all(p.dtype == getattr(torch, actor["gpu_shard_dtype"]) for _, p in shards if p.requires_grad)
        policy = trainer.accelerator.state.fsdp_plugin.mixed_precision_policy
        assert policy.param_dtype == torch.bfloat16
        assert policy.reduce_dtype == getattr(torch, actor["mixed_precision_policy"]["reduce_dtype"])
        return owned, shards

    def sample_parameters(self, shards):
        """One expert tensor on the rank that owns them, one router and one attention shard, as (role, name, parameter)."""
        samples = [("cpu_expert", *self.cpu_parameters[0])] if self.cpu_parameters else []
        samples.append(("gpu_router", *next(
            (n, p) for n, p in shards if ".layers." in n and n.endswith(".mlp.gate.weight"))))
        samples.append(("gpu_attention", *next((n, p) for n, p in shards if ".self_attn.q_proj.weight" in n)))
        return samples

    def resume_compute(self, model, optimizer):
        """Rebuild the CPU copy that the expert forward and backward read."""
        actor = self.plan["actor"]
        if not self.single_packed_pool:
            return transition_bf16_compute(model, optimizer, resume=True, threads=actor["bf16_restore_threads"])
        return transition_packed_pool(
            model, optimizer, resume=True, expect_mode=packed_page_mode(self.plan), threads=actor["bf16_restore_threads"],
            audit_mode=actor.get("update_optimization", {}).get("compute_copy_audit_mode", "full"))

    # Controller messages: a stale or misdirected one must fail before it changes any state.
    def check_stop(self, stop):
        if stop.get("step") != self.round_index:
            raise RuntimeError(f"Controller stop refers to a different Actor step: {stop} vs round {self.round_index}")

    def check_ready(self, ready):
        if ready.get("step") != self.round_index + 1:
            raise RuntimeError(f"Controller released the wrong Actor step: {ready} after round {self.round_index}")

    def check_release(self, request, action):
        requests = [None] * dist.get_world_size()
        dist.all_gather_object(requests, request)
        if any(item != request for item in requests):
            raise RuntimeError(f"Post-publication release request differed across ranks: {requests}")
        nonce, manifest = request.get("publication_nonce"), request.get("manifest_sha256")
        if (request.get("round_step") != self.round_index
                or request.get("actor_step") != self.target_step
                or request.get("policy_version") != f"v{self.target_step}"
                or request.get("action") != action
                or not isinstance(nonce, str) or not nonce
                or not isinstance(manifest, str) or len(manifest) != 64):
            raise RuntimeError(
                f"Invalid post-publication release request for round {self.round_index} / v{self.target_step}: {request}"
            )
        if self.target_step <= self._last_released_step:
            raise RuntimeError(
                f"Duplicate or out-of-order release request for actor_step={self.target_step} "
                f"(last_released={self._last_released_step})"
            )

    # Trainer events.
    def on_step_begin(self, args, state, control, **kwargs):
        self.trainer.step_seen = []
        control.should_save = False

    def on_step_end(self, args, state, control, model, **kwargs):
        assert self.start_step < state.global_step <= self.target_step
        released = release_cuda_gradients(self.trainer.optimizer)
        self.event("cuda_gradients_released", bytes=released, optimizer_step=state.global_step)
        control.should_save = False
        if state.global_step < self.target_step:
            self.park_optimizer(state.global_step)
            return control
        if not self.resident_rounds:
            control.should_training_stop, control.should_save = True, self.save_on_exit
            return control
        self._export_round(model)
        if self._handle_post_publication_release(model, self.trainer) == "stop":
            # The publication failed. Exporting now would hide that error behind one about the unreleased compute copy.
            control.should_training_stop = True
            return control
        if self.round_index == self.resident_rounds:
            self.before_exit(model, state)
            control.should_training_stop = True
            return control
        folder = self.out.parent.parent / f"round-{self.round_index + 1:02d}"
        if self._wait(folder / "actor-ready.json", 0.2) is not None:
            control.should_training_stop = True
            return control
        self._start_round(args, state, control, model, folder)
        return control

    # 1. Export the weights and park.
    def _export_round(self, model):
        trainer = self.trainer
        full = bool(self.plan["save_freq"] and self.round_index % self.plan["save_freq"] == 0)
        trainer.args.output_dir = str(self.out / "trainer")
        trainer.args.save_only_model = not full
        if self.plan["actor"]["retire_cpu_gradients_during_rollout"]:
            self.before_gradients_retired(model)
            self.event("cpu_gradients_retired", **transition_gradients(model, resume=False))
        started = time.monotonic()
        trainer._save_checkpoint(model, None)
        self.phase_timings["checkpoint_export_s"] = time.monotonic() - started
        self.finish_round(model, model_only=not full, synchronize=True)

    def park_round(self, model, synchronize):
        """Check that the round used every response; with synchronize, also hand the GPU to the rollout."""
        trainer, actor, world = self.trainer, self.plan["actor"], dist.get_world_size()
        if synchronize and actor["exclusive_cpu_packed_weights"]:
            if self.single_packed_pool:
                # The publication reads this pool, so it is retired only after the release message.
                self.event("cpu_packed_retained_for_publication", storage="packed")
            else:
                self.packed_weights_retired(
                    transition_packed_weights(model, resume=False, expect_mode=packed_page_mode(self.plan)))
        assert trainer.state.global_step == self.target_step and len(trainer.seen) == len(self.data) // world
        uids = [None] * world
        dist.all_gather_object(uids, trainer.seen)
        assert sorted(uid for part in uids for uid in part) == sorted(
            row["uid"] for row in self.data.rows for _ in range(actor["ppo_epochs"]))
        dist.barrier()
        if not synchronize:
            return
        started = time.monotonic()
        released = release_cuda_gradients(trainer.optimizer)
        torch.cuda.synchronize()
        parking = None
        if actor["offload_gpu_state_during_rollout"]:
            parking = trainer.rollout_state_parking.park(model, trainer.optimizer)
        torch.cuda.empty_cache()
        self.phase_timings["park_s"] = time.monotonic() - started
        save(self.out / f"actor-idle-rank{self.rank}.json", dict(
            released_cuda_gradient_bytes=released, parking=parking,
            allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved()))
        save(self.out / f"resident-rank{self.rank}.json", dict(
            pid=os.getpid(), step=trainer.state.global_step, scheduler_epoch=trainer.lr_scheduler.last_epoch,
            optimizer_id=id(trainer.optimizer),
            allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved()))
        dist.barrier()

    # 2. Wait for the publication, then retire the compute copy.
    def _wait(self, wanted, poll_seconds, too_early=None):
        """Return None once the file exists, or the controller's stop message if that comes first."""
        stop_path = self.out.parent.parent / "actor-stop.json"
        deadline = time.monotonic() + WAIT_SECONDS
        while not wanted.is_file():
            if stop_path.is_file():
                stop = json.loads(stop_path.read_text(encoding="utf-8"))
                self._cancel_publication()
                self.check_stop(stop)
                dist.barrier()
                return stop
            if too_early is not None and too_early.is_file():
                self._cancel_publication()
                raise RuntimeError(f"Protocol violation: {too_early} arrived before {wanted}")
            if time.monotonic() >= deadline:
                self._cancel_publication()
                raise TimeoutError(f"Timed out waiting for {wanted}")
            time.sleep(poll_seconds)
        return None

    def _cancel_publication(self):
        if self.rank == 0 and self.projection_checkpoint is not None:
            cancel_projection_export(self.projection_checkpoint)
            cleanup_nonexpert_shm(self.projection_checkpoint)
        self.projection_checkpoint = None

    def _close_publication(self, nonce):
        error, checkpoint = [None], self.projection_checkpoint
        if self.rank == 0 and checkpoint is not None:
            try:
                expected = get_projection_server_nonce(checkpoint)
                if expected is not None and nonce != expected:
                    raise RuntimeError(f"Publication nonce mismatch: request={nonce!r} vs server={expected!r}")
                wait_projection_export(checkpoint)
                cleanup_nonexpert_shm(checkpoint)
            except BaseException as exc:
                self._cancel_publication()
                error[0] = repr(exc)
        # Clear it on every rank, or the ranks diverge at a barrier in the next round.
        self.projection_checkpoint = None
        dist.broadcast_object_list(error, src=0)
        if error[0] is not None:
            raise RuntimeError(f"Projection publication close failed before release: {error[0]}")
        dist.barrier()

    def _handle_post_publication_release(self, model, trainer):
        """Wait for the release message of this version, close the weight server, retire the copy and acknowledge."""
        current, version = self.out.parent, f"v{self.target_step}"
        release_path = current / f"actor-release-compute-{version}.json"
        next_ready = current.parent / f"round-{self.round_index + 1:02d}" / "actor-ready.json"
        stop = self._wait(release_path, 0.05, too_early=next_ready)
        if stop is not None:
            self.detail("actor_stopped_before_release", round_step=self.round_index, stop=stop)
            return "stop"
        request = json.loads(release_path.read_text(encoding="utf-8"))
        action = "retire" if self.plan["actor"]["retire_actor_bf16_compute_copy"] else "noop"
        try:
            self.check_release(request, action)
        except RuntimeError:
            self._cancel_publication()
            raise
        self._close_publication(request["publication_nonce"])
        if action == "retire":
            if self.single_packed_pool:
                result = transition_packed_pool(model, trainer.optimizer, resume=False,
                                                expect_mode=packed_page_mode(self.plan))
            else:
                result = transition_bf16_compute(model, trainer.optimizer, resume=False)
            self.event("cpu_bf16_compute_retired", **result)
        else:
            dist.barrier()
            result = dict(layers=0, retired_storage_bytes=0, post_storage_bytes=None, seconds=0.0)
            self.detail("cpu_bf16_compute_release_noop", policy_version=request.get("policy_version"),
                        publication_nonce=request["publication_nonce"])
        save(self.out / f"release-compute-ack-{version}-rank{self.rank}.json", dict(
            status="ok", rank=self.rank, pid=os.getpid(), run_id=request.get("run_id"), batch=request.get("batch"),
            round_step=self.round_index, actor_step=self.target_step, policy_version=version,
            publication_nonce=request["publication_nonce"], manifest_sha256=request["manifest_sha256"], action=action,
            retired_layers=int(result["layers"]), retired_storage_bytes=int(result["retired_storage_bytes"]),
            post_storage_bytes=result["post_storage_bytes"], seconds=float(result["seconds"]),
            time_unix_ns=time.time_ns()))
        self._last_released_step = self.target_step
        dist.barrier()
        return "released"

    # 3. Restore the state and start the next round.
    def _start_round(self, args, state, control, model, folder):
        trainer, actor = self.trainer, self.plan["actor"]
        self.check_ready(json.loads((folder / "actor-ready.json").read_text(encoding="utf-8")))
        started = time.monotonic()
        self.set_allocator_phase("to")
        if trainer.rollout_state_parking.parked:
            save(folder / f"actor-restored-rank{self.rank}.json", trainer.rollout_state_parking.restore())
        if actor["retire_actor_bf16_compute_copy"]:
            restored = self.resume_compute(model, trainer.optimizer)
            save(folder / f"actor-bf16-restored-rank{self.rank}.json", restored)
            self.detail("cpu_bf16_compute_restored", **restored)
            if self.single_packed_pool:
                self._record_packed(folder, restored)
        if actor["exclusive_cpu_packed_weights"] and not self.single_packed_pool:
            self._record_packed(folder, transition_packed_weights(
                model, resume=True, expect_mode=packed_page_mode(self.plan)))
        if actor["retire_cpu_gradients_during_rollout"]:
            self.detail("cpu_gradients_restored", **transition_gradients(model, resume=True))
        restore_seconds = time.monotonic() - started
        self.set_allocator_phase("after_to")

        dataset = FixedRows(folder / "batch")
        validate_rows(dataset, self.plan)
        self.round_index += 1
        self.data.rows, self.data.valid_tokens = dataset.rows, dataset.valid_tokens
        self.data.configure(self.plan, self.round_index)
        self.out = folder / "actor"
        (self.out / "old_logp").mkdir(exist_ok=True)
        self.start_step = state.global_step
        self.target_step = state.global_step + actor["optimizer_steps_per_rollout"]
        trainer.seen.clear()
        self.on_train_begin(args, state, control, model, trainer.optimizer)
        self.phase_timings["restore_s"] = restore_seconds

    def _record_packed(self, folder, restored):
        save(folder / f"actor-packed-restored-rank{self.rank}.json", restored)
        self.detail("cpu_packed_restored", next_round=str(folder),
                    **{key: restored[key] for key in ("layers", "logical_bytes", "mapped_bytes", "seconds")})
