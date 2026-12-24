"""Dedicated multi-turn & 32K formal Actor entrypoint for KTRL (Phase 4 K4-0).

Reuses Phase 1-3 residency, restore, publication, and joint_clip modules
unmodified while adding:
  - response_mask support (generated_assistant_tokens_only) with global token-mean
  - explicit clip_ratio_low / clip_ratio_high (0.2) / clip_ratio_c (3.0)
  - chunked LM-head + TokenLogProbs for 32K sequences (no full logits materialization)
  - fail-closed formal observer (observer-config + allocator_observer 0.5 s sampler)
  - zero-advantage step retention without heavy optimizer sampling or extra forward passes
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import Dataset, SequentialSampler
import transformers
from transformers import Trainer, TrainerCallback, TrainingArguments
from kt_kernel.sft import get_kt_named_trainable_params, get_kt_rank_local_parameter_names

from ktrl.configs.recipe import architecture_spec, load_plan
from ktrl.trainer.cpu_thread_scope import cpu_intraop_threads
from ktrl.trainer.grpo import policy_loss_sum, sampling_temperature
from ktrl.trainer.rollout_correction import freeze_response, loss_terms, rejection_plan
from ktrl.trainer.master_adamw import MasterAdamW
from ktrl.trainer.multiturn.chunked_logprob import compute_chunked_response_logprobs
from ktrl.trainer.multiturn.observer import (
    emit_observer_config,
    require_formal_observer_level,
    resolve_profiles_dir,
    start_actor_allocator_observer,
)
from ktrl.workers.engine.fsdp import checkpoint_context
from ktrl.workers.engine.fsdp.bounded_model_save import save_bounded_model
from ktrl.workers.engine.fsdp.cpu_residency import (
    transition_bf16_compute,
    transition_gradients,
    transition_packed_pool,
    transition_packed_weights,
    verify_packed_weight_allocator,
)
from ktrl.workers.engine.fsdp.gradient_accumulation import GradientAccumulationTrainerMixin
from ktrl.workers.engine.fsdp.joint_clip import clip_grad_norm_joint_sumsq, resolve_rank_local_parameters
from ktrl.workers.engine.fsdp.residency import (
    GPUStateParking,
    release_cuda_gradients,
    release_unused_router_weights,
)
from ktrl.weights.nonexpert_shm import cleanup_nonexpert_shm
from ktrl.weights.projection_stream import (
    cancel_projection_export,
    export_projection_index,
    get_projection_server_nonce,
    wait_projection_export,
)
from ktrl.weights.publication_trace import profiled


def save(path: Path, data) -> None:
    temp = path.with_name(path.name + ".tmp")
    payload = json.dumps(data, indent=2, allow_nan=False)
    with temp.open("w", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def local_tensor(tensor):
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


def masked_schedule(rows, minibatch_responses, epochs, *, shuffle=False, seed=42):
    if not rows or len(rows) % minibatch_responses:
        raise ValueError("Rollout batch must contain whole PPO minibatches")
    result = []
    for epoch in range(epochs):
        order = list(range(len(rows)))
        if shuffle:
            random.Random(seed + epoch).shuffle(order)
        for mini, start in enumerate(range(0, len(order), minibatch_responses)):
            indices = order[start : start + minibatch_responses]
            tokens = sum(
                sum(int(m) for m in rows[i]["response_mask"]) if "response_mask" in rows[i] else len(rows[i]["response"])
                for i in indices
            )
            if tokens <= 0:
                raise ValueError("Empty masked response minibatch")
            result.extend((i, epoch, mini, tokens) for i in indices)
    return result


class MaskedFixedRows(Dataset):
    def __init__(self, folder: Path):
        audit = json.loads((folder / "batch-audit.json").read_text(encoding="utf-8"))
        raw = (folder / "fixed-rows.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != audit["fixed_sha256"]:
            raise ValueError("fixed batch changed since the GRPO audit")
        self.rows = json.loads(raw)
        self.audit = audit
        self.valid_tokens = sum(
            sum(int(m) for m in r["response_mask"]) if "response_mask" in r else len(r["response"])
            for r in self.rows
        )
        assert self.valid_tokens == audit["valid_response_tokens"], (
            f"valid_tokens={self.valid_tokens} != audit={audit['valid_response_tokens']}"
        )

    def configure(self, plan, round_index: int = 1):
        self.entries = masked_schedule(
            self.rows,
            plan["actor"]["minibatch_responses"],
            plan["actor"]["ppo_epochs"],
            shuffle=plan["actor"]["shuffle"],
            seed=plan["actor"]["data_loader_seed"] + round_index - 1,
        )

    def __len__(self):
        return len(self.entries) if hasattr(self, "entries") else len(self.rows)

    def __getitem__(self, index):
        if not hasattr(self, "entries"):
            return self.rows[index]
        i, epoch, mini, tokens = self.entries[index]
        return dict(self.rows[i], ppo_epoch=epoch, minibatch=mini, loss_tokens=tokens)


def collate(rows):
    (row,) = rows
    resp = row["response"]
    mask = row.get("response_mask")
    if mask is None:
        mask = [1] * len(resp)
    if len(mask) != len(resp):
        raise ValueError(f"response_mask length {len(mask)} != response length {len(resp)}")
    return {
        "input_ids": torch.tensor([row["prompt"] + resp], dtype=torch.long),
        "advantage": torch.tensor(row["advantage"], dtype=torch.float32),
        "response_length": len(resp),
        "response_mask": torch.tensor(mask, dtype=torch.bool),
        "uid": row["uid"],
        "rollout_logprobs": torch.tensor(row.get("rollout_logprobs", []), dtype=torch.float32),
        "policy_version": row.get("policy_version"),
        "loss_tokens": row.get("loss_tokens"),
        "ppo_epoch": row.get("ppo_epoch"),
        "minibatch": row.get("minibatch"),
    }


def validate_rows(dataset: MaskedFixedRows, plan: dict) -> None:
    assert len(dataset.rows) == plan["inputs"]["responses_per_update"]
    assert plan["actor"]["minibatch_responses"] // plan["actor"]["world_size"] == plan["gradient_accumulation_steps"]
    for row in dataset.rows:
        n = len(row["response"])
        assert 0 < n <= plan["inputs"]["max_response_tokens"]
        assert len(row["prompt"]) + n <= plan["inputs"]["context_length"]
        if "response_mask" in row:
            assert len(row["response_mask"]) == n
            assert all(m in (0, 1) for m in row["response_mask"])


class FormalActorCallback(TrainerCallback):
    """Lightweight formal callback: phase timings, allocator phase markers, optional T5 smoke param check."""

    def __init__(self, folder: Path, dataset: MaskedFixedRows, start_step: int = 0, allocator_adapter=None):
        self.out = folder
        self.data = dataset
        self.start_step = start_step
        self.target_step = start_step + 1
        self.rank = dist.get_rank()
        self.trainer = None
        self.allocator_adapter = allocator_adapter
        self.resident_rounds = None
        self.plan = None
        self.round_index = 1
        self.resume_checkpoint = None
        self.previous_round = None
        self.projection_checkpoint = None
        self._last_released_step = start_step
        self.cpu_parameters = []
        self.phase_timings = {}
        self._smoke_param_before = None

    def set_allocator_phase(self, name: str) -> None:
        if self.allocator_adapter is not None:
            self.allocator_adapter._seventask_allocator_phase = name

    def event(self, phase: str, **fields) -> None:
        item = dict(
            phase=phase,
            rank=self.rank,
            time_unix_ns=time.time_ns(),
            monotonic_ns=time.monotonic_ns(),
            allocated=torch.cuda.memory_allocated(),
            reserved=torch.cuda.memory_reserved(),
            **fields,
        )
        with (self.out / f"events-rank{self.rank}.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(item, allow_nan=False) + "\n")

    def _snapshot_smoke_params(self, model) -> dict[str, torch.Tensor]:
        snaps: dict[str, torch.Tensor] = {}
        if self.cpu_parameters:
            n, p = self.cpu_parameters[0]
            flat = local_tensor(p.detach()).reshape(-1)
            snaps[f"cpu_expert:{n}"] = flat[: min(256, flat.numel())].float().cpu().clone()
        for n, p in model.named_parameters():
            if hasattr(p, "to_local") and p.requires_grad and ".self_attn.q_proj.weight" in n:
                flat = local_tensor(p.detach()).reshape(-1)
                snaps[f"gpu_attention:{n}"] = flat[: min(256, flat.numel())].float().cpu().clone()
                break
        return snaps

    def on_train_begin(self, args, state, control, model, optimizer, **kwargs):
        trainer = self.trainer
        assert trainer.is_kt_enabled and trainer.accelerator.is_fsdp2 and trainer.accelerator.gradient_accumulation_steps == 1
        owned = list(get_kt_named_trainable_params(model))
        storage_mode = self.plan["actor"]["kt_config"].get("kt_full_weight_storage", "legacy")
        expected_cpu_ndim = 1 if storage_mode == "packed" else 3
        cpu = [(n, p) for n, p in owned if p.device.type == "cpu" and p.ndim == expected_cpu_ndim]
        self.cpu_parameters = cpu
        assert state.global_step == self.start_step
        expert_layers = len(model._kt_wrappers)
        assert expert_layers and len(cpu) == (3 * expert_layers if self.rank == 0 else 0), (self.rank, len(cpu))
        shards = [(n, p) for n, p in model.named_parameters() if hasattr(p, "to_local")]
        assert shards
        assert all(p.dtype == getattr(torch, self.plan["actor"]["gpu_shard_dtype"]) for _, p in shards if p.requires_grad)
        policy = trainer.accelerator.state.fsdp_plugin.mixed_precision_policy
        expected_reduce = getattr(torch, self.plan["actor"]["mixed_precision_policy"]["reduce_dtype"])
        assert policy.param_dtype == torch.bfloat16 and policy.reduce_dtype == expected_reduce

        if self.plan.get("multiturn", {}).get("verify_param_change", False):
            self._smoke_param_before = self._snapshot_smoke_params(model)
        else:
            self._smoke_param_before = None

        self.phase_timings = {"round_index": self.round_index, "start_step": self.start_step}
        self.event("begin", wrappers=expert_layers, cpu_owned=len(cpu))

        t_old0 = time.monotonic()
        self.set_allocator_phase("old_log_prob")
        trainer.freeze_old_logp(model)
        self.set_allocator_phase("after_old_log_prob")
        self.phase_timings["old_logp_s"] = time.monotonic() - t_old0
        self._train_t0 = time.monotonic()
        self.set_allocator_phase("train")

    def on_step_begin(self, args, state, control, **kwargs):
        self.trainer.step_seen = []
        control.should_save = False

    def on_pre_optimizer_step(self, args, state, control, optimizer, **kwargs):
        save(
            self.out / f"preoptimizer-rank{self.rank}.json",
            {
                "grad_norm_preclip": self.trainer.grad_norm,
                "lr": [float(g["lr"]) for g in optimizer.param_groups],
            },
        )
        self._opt_t0 = time.monotonic()
        self.set_allocator_phase("optimizer_step")
        self.event("optimizer_start", grad_norm_preclip=self.trainer.grad_norm)

    def on_optimizer_step(self, args, state, control, optimizer, model, **kwargs):
        self.phase_timings["optimizer_step_s"] = time.monotonic() - self._opt_t0
        self.set_allocator_phase("after_optimizer_step")
        self.event("optimizer_return")
        if self._smoke_param_before is not None:
            after = self._snapshot_smoke_params(model)
            summary = {}
            for key, old_t in self._smoke_param_before.items():
                new_t = after[key]
                diff = (new_t - old_t).abs()
                summary[key] = {
                    "sampled": int(old_t.numel()),
                    "changed_elements": int((diff > 0).sum().item()),
                    "max_abs_diff": float(diff.max().item()),
                }
            save(self.out / f"smoke-param-change-rank{self.rank}.json", summary)

    def _handle_post_publication_release(self, model, trainer):
        current_round = self.out.parent
        run_root = current_round.parent
        next_round = run_root / f"round-{self.round_index + 1:02d}"
        release_path = current_round / f"actor-release-compute-v{self.target_step}.json"
        stop_path = run_root / "actor-stop.json"
        ready_path = next_round / "actor-ready.json"
        deadline = time.monotonic() + 21600
        while not release_path.is_file():
            if stop_path.is_file():
                if dist.get_rank() == 0 and self.projection_checkpoint is not None:
                    cancel_projection_export(self.projection_checkpoint)
                    cleanup_nonexpert_shm(self.projection_checkpoint)
                self.projection_checkpoint = None
                dist.barrier()
                return "stop"
            if ready_path.is_file():
                if dist.get_rank() == 0 and self.projection_checkpoint is not None:
                    cancel_projection_export(self.projection_checkpoint)
                    cleanup_nonexpert_shm(self.projection_checkpoint)
                self.projection_checkpoint = None
                raise RuntimeError(f"Protocol violation: {ready_path} arrived before {release_path}")
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for {release_path}")
            time.sleep(0.05)

        req = json.loads(release_path.read_text(encoding="utf-8"))
        expected_action = "retire" if self.plan["actor"]["retire_actor_bf16_compute_copy"] else "noop"
        proj_error = [None]
        if dist.get_rank() == 0 and self.projection_checkpoint is not None:
            try:
                expected_nonce = get_projection_server_nonce(self.projection_checkpoint)
                if expected_nonce is not None and req["publication_nonce"] != expected_nonce:
                    cancel_projection_export(self.projection_checkpoint)
                    cleanup_nonexpert_shm(self.projection_checkpoint)
                    raise RuntimeError(f"Publication nonce mismatch: {req['publication_nonce']!r} vs {expected_nonce!r}")
                wait_projection_export(self.projection_checkpoint)
                cleanup_nonexpert_shm(self.projection_checkpoint)
            except BaseException as exc:
                cancel_projection_export(self.projection_checkpoint)
                cleanup_nonexpert_shm(self.projection_checkpoint)
                proj_error[0] = repr(exc)
        self.projection_checkpoint = None
        dist.broadcast_object_list(proj_error, src=0)
        if proj_error[0] is not None:
            raise RuntimeError(f"Projection publication close failed: {proj_error[0]}")
        dist.barrier()

        if expected_action == "retire":
            storage_mode = self.plan["actor"]["kt_config"].get("kt_full_weight_storage", "legacy")
            if storage_mode == "packed":
                expect_mode = "mmap_slab" if self.plan["actor"]["reclaim_actor_packed_pages"] else "legacy"
                release_result = transition_packed_pool(model, trainer.optimizer, resume=False, expect_mode=expect_mode)
            else:
                release_result = transition_bf16_compute(model, trainer.optimizer, resume=False)
            self.event("cpu_bf16_compute_retired", **release_result)
        else:
            dist.barrier()
            release_result = dict(
                action="noop",
                layers=0,
                retired_storage_bytes=0,
                restored_storage_bytes=0,
                post_storage_bytes=None,
                seconds=0.0,
            )

        ack = dict(
            status="ok",
            rank=self.rank,
            pid=os.getpid(),
            run_id=req.get("run_id"),
            batch=req.get("batch"),
            round_step=self.round_index,
            actor_step=self.target_step,
            policy_version=f"v{self.target_step}",
            publication_nonce=req["publication_nonce"],
            manifest_sha256=req["manifest_sha256"],
            action=expected_action,
            retired_layers=int(release_result["layers"]),
            retired_storage_bytes=int(release_result["retired_storage_bytes"]),
            post_storage_bytes=release_result["post_storage_bytes"],
            seconds=float(release_result["seconds"]),
            time_unix_ns=time.time_ns(),
        )
        save(self.out / f"release-compute-ack-v{self.target_step}-rank{self.rank}.json", ack)
        self._last_released_step = self.target_step
        dist.barrier()
        return "released"

    def on_step_end(self, args, state, control, model, **kwargs):
        assert self.start_step < state.global_step <= self.target_step
        self.phase_timings["train_plus_optim_s"] = time.monotonic() - self._train_t0
        released = release_cuda_gradients(self.trainer.optimizer)
        self.event("cuda_gradients_released", bytes=released, optimizer_step=state.global_step)
        control.should_save = False
        if state.global_step < self.target_step:
            return control
        if self.resident_rounds:
            trainer = self.trainer
            trainer.args.output_dir = str(self.out / "trainer")
            full = bool(self.plan["save_freq"] and self.round_index % self.plan["save_freq"] == 0)
            trainer.args.save_only_model = not full
            if self.plan["actor"]["retire_cpu_gradients_during_rollout"]:
                retired = transition_gradients(model, resume=False)
                self.event("cpu_gradients_retired", **retired)
            t_exp0 = time.monotonic()
            trainer._save_checkpoint(model, None)
            self.phase_timings["checkpoint_export_s"] = time.monotonic() - t_exp0
            finish_formal_round(trainer, self, model, model_only=not full, synchronize=True)
            release_outcome = self._handle_post_publication_release(model, trainer)
            if release_outcome == "stop" or self.round_index == self.resident_rounds:
                if self.plan.get("export_final_hf"):
                    from .hf_export import export_standalone_hf_bf16
                    if trainer.rollout_state_parking.parked:
                        trainer.rollout_state_parking.restore()
                    if self.plan["actor"]["retire_actor_bf16_compute_copy"]:
                        storage_mode = self.plan["actor"]["kt_config"].get("kt_full_weight_storage", "legacy")
                        if storage_mode == "packed":
                            expect_mode = "mmap_slab" if self.plan["actor"]["reclaim_actor_packed_pages"] else "legacy"
                            restore_audit = self.plan["actor"].get("update_optimization", {}).get("compute_copy_audit_mode", "full")
                            transition_packed_pool(
                                model,
                                trainer.optimizer,
                                resume=True,
                                expect_mode=expect_mode,
                                threads=self.plan["actor"]["bf16_restore_threads"],
                                audit_mode=restore_audit,
                            )
                        else:
                            transition_bf16_compute(
                                model,
                                trainer.optimizer,
                                resume=True,
                                threads=self.plan["actor"]["bf16_restore_threads"],
                            )
                    run_root = self.out.parent.parent
                    hf_out = run_root / f"hf_model_step{int(state.global_step)}"
                    val = export_standalone_hf_bf16(
                        model,
                        model._kt_wrappers,
                        Path(self.plan["model"]["path"]),
                        hf_out,
                    )
                    if dist.get_rank() == 0 and val is not None:
                        save(run_root / "hf-export-validation.json", val)
                control.should_training_stop = True
                return control
            self.previous_round = self.out
            run_root = self.out.parent.parent
            next_round = run_root / f"round-{self.round_index + 1:02d}"
            deadline = time.monotonic() + 21600
            while not (next_round / "actor-ready.json").is_file():
                stop = run_root / "actor-stop.json"
                if stop.is_file():
                    if dist.get_rank() == 0 and self.projection_checkpoint is not None:
                        cancel_projection_export(self.projection_checkpoint)
                        cleanup_nonexpert_shm(self.projection_checkpoint)
                    self.projection_checkpoint = None
                    dist.barrier()
                    control.should_training_stop = True
                    return control
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"No training batch released for {next_round}")
                time.sleep(0.2)

            t_res0 = time.monotonic()
            self.set_allocator_phase("to")
            if trainer.rollout_state_parking.parked:
                restored = trainer.rollout_state_parking.restore()
                save(next_round / f"actor-restored-rank{self.rank}.json", restored)
            storage_mode = self.plan["actor"]["kt_config"].get("kt_full_weight_storage", "legacy")
            if storage_mode == "packed":
                if self.plan["actor"]["retire_actor_bf16_compute_copy"]:
                    expect_mode = "mmap_slab" if self.plan["actor"]["reclaim_actor_packed_pages"] else "legacy"
                    restore_audit = self.plan["actor"].get("update_optimization", {}).get("compute_copy_audit_mode", "full")
                    restored_pool = transition_packed_pool(
                        model,
                        trainer.optimizer,
                        resume=True,
                        expect_mode=expect_mode,
                        threads=self.plan["actor"]["bf16_restore_threads"],
                        audit_mode=restore_audit,
                    )
                    save(next_round / f"actor-bf16-restored-rank{self.rank}.json", restored_pool)
                    save(next_round / f"actor-packed-restored-rank{self.rank}.json", restored_pool)
            else:
                if self.plan["actor"]["retire_actor_bf16_compute_copy"]:
                    restored_bf16 = transition_bf16_compute(
                        model,
                        trainer.optimizer,
                        resume=True,
                        threads=self.plan["actor"]["bf16_restore_threads"],
                    )
                    save(next_round / f"actor-bf16-restored-rank{self.rank}.json", restored_bf16)
                if self.plan["actor"]["exclusive_cpu_packed_weights"]:
                    expect_mode = "mmap_slab" if self.plan["actor"]["reclaim_actor_packed_pages"] else "legacy"
                    restored_packed = transition_packed_weights(model, resume=True, expect_mode=expect_mode)
                    save(next_round / f"actor-packed-restored-rank{self.rank}.json", restored_packed)
            if self.plan["actor"]["retire_cpu_gradients_during_rollout"]:
                transition_gradients(model, resume=True)
            restore_s = time.monotonic() - t_res0
            self.set_allocator_phase("after_to")

            dataset = MaskedFixedRows(next_round / "batch")
            validate_rows(dataset, self.plan)
            self.round_index += 1
            self.data.rows, self.data.valid_tokens, self.data.audit = dataset.rows, dataset.valid_tokens, dataset.audit
            self.data.configure(self.plan, self.round_index)
            self.out = next_round / "actor"
            (self.out / "old_logp").mkdir(exist_ok=True)
            self.start_step = state.global_step
            self.target_step = state.global_step + self.plan["actor"]["optimizer_steps_per_rollout"]
            trainer.seen.clear()
            self.on_train_begin(args, state, control, model, trainer.optimizer)
            self.phase_timings["restore_s"] = restore_s
            return control
        control.should_training_stop = True
        control.should_save = False
        return control


class MultiturnGRPOTrainer(GradientAccumulationTrainerMixin, Trainer):
    def __init__(self, dataset, evidence: FormalActorCallback, *, rollout_correction, **kwargs):
        self.evidence = evidence
        self.seen: list[str] = []
        self.step_seen: list[str] = []
        self.rollout_correction = rollout_correction
        super().__init__(train_dataset=dataset, callbacks=[evidence], **kwargs)
        self.gradient_accumulation_dtype = evidence.plan["actor"]["gradient_accumulation_dtype"]
        self.model_accepts_loss_kwargs = False
        self.grad_norm = None

    @profiled("actor_checkpoint_export")
    def _save_checkpoint(self, model, trial):
        started = time.monotonic()
        for layer in getattr(model, "_kt_wrappers", ()):
            backend = getattr(layer, "wrapper", None)
            if backend is not None and getattr(backend, "_bf16_compute_retired", False):
                raise RuntimeError("Refusing checkpoint save while Actor CPU BF16 compute copy is retired")
        if self.evidence.plan["actor"]["stream_cpu_expert_publication"] and self.args.save_only_model:
            if self.evidence.plan["model"]["architecture"] != "Qwen3MoeForCausalLM":
                raise RuntimeError("BF16 wire dtype is verified for Qwen3MoeForCausalLM only")
            checkpoint = Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"
            error = [None]
            pub_cfg = self.evidence.plan["actor"]["publication"]
            pub_mode = pub_cfg.get("mode", "audit")
            ne_transport = pub_cfg.get("nonexpert_transport", "disk")
            if dist.get_rank() == 0:
                try:
                    export_projection_index(
                        model._kt_wrappers,
                        checkpoint,
                        self.state.global_step,
                        producer_hash_workers=pub_cfg["producer_hash_workers"],
                        mode=pub_mode,
                    )
                except Exception as exc:
                    error[0] = repr(exc)
            dist.broadcast_object_list(error, src=0)
            if error[0]:
                raise RuntimeError("Cannot create expert projection owner: " + error[0])
            saved = save_bounded_model(model, checkpoint, wire_bf16=True, transport=ne_transport)
            if dist.get_rank() == 0:
                self.state.save_to_json(str(checkpoint / "trainer_state.json"))
                model.config.save_pretrained(str(checkpoint))
                save(self.evidence.out / "bounded-model-save.json", saved)
            dist.barrier()
            self.evidence.projection_checkpoint = checkpoint
        else:
            super()._save_checkpoint(model, trial)
        self.evidence.event("checkpoint_saved", seconds=time.monotonic() - started, model_only=self.args.save_only_model)

    def create_scheduler(self, num_training_steps, optimizer=None):
        if self.lr_scheduler is None:
            from ktrl.trainer.ppo_scheduler import RolloutScheduler

            self.lr_scheduler = RolloutScheduler(
                optimizer or self.optimizer,
                self.evidence.plan["actor"]["optimizer_steps_per_rollout"],
                self.evidence.plan["actor"]["warmup_steps"],
            )
        return self.lr_scheduler

    def create_optimizer(self, model=None):
        if self.optimizer is None:
            uopt = self.evidence.plan["actor"]["update_optimization"]
            precision = self.evidence.plan["actor"]["precision"]
            self.optimizer_cls_and_kwargs = (
                MasterAdamW,
                dict(
                    lr=self.args.learning_rate,
                    betas=(self.args.adam_beta1, self.args.adam_beta2),
                    eps=self.args.adam_epsilon,
                    weight_decay=self.args.weight_decay,
                    cpu_parameters=getattr(self, "_kt_rank_local_optimizer_parameters", ()),
                    gpu_keep_fp32_master=precision["gpu"]["keep_fp32_master"],
                    cpu_keep_fp32_master=precision["cpu_expert"]["keep_fp32_master"],
                    gpu_adam_state_dtype=getattr(torch, precision["gpu"]["adam_state_dtype"]),
                    cpu_adam_state_dtype=getattr(torch, precision["cpu_expert"]["adam_state_dtype"]),
                    cpu_threads=uopt["optimizer_threads"],
                    cpu_optimizer_backend=uopt["cpu_optimizer_backend"],
                    compute_copy_audit_mode=uopt["compute_copy_audit_mode"],
                    audit_sample_elements=uopt["audit_sample_elements"],
                    reuse_grad_cast_buffer=uopt["reuse_grad_cast_buffer"],
                ),
            )
        return super().create_optimizer(model)

    def _get_train_sampler(self, train_dataset=None):
        return SequentialSampler(train_dataset if train_dataset is not None else self.train_dataset)

    def _compute_logp(self, model, ids: torch.Tensor, n: int) -> torch.Tensor:
        chunk_size = int(self.evidence.plan["actor"].get("logprob_chunk_size") or 2048)
        return compute_chunked_response_logprobs(
            model, ids, n, chunk_size=chunk_size, temperature=sampling_temperature(self.evidence.plan)
        )

    def freeze_old_logp(self, model):
        folder = self.evidence.out / "old_logp"
        self.old_hashes = {}
        model.eval()
        with torch.no_grad():
            for row in self.train_dataset.rows[dist.get_rank() :: dist.get_world_size()]:
                uid = row["uid"]
                n = len(row["response"])
                ids = torch.tensor([row["prompt"] + row["response"]], device=torch.cuda.current_device(), dtype=torch.long)
                def recompute():
                    return self._compute_logp(model, ids, n)
                old = freeze_response(row, ids[0, -n:], recompute, self.rollout_correction, self.evidence.event)
                torch.save(old, folder / f"{uid}.pt")
        model.train()
        dist.barrier()
        self.rs_counts, self.rs_masks = rejection_plan(self.train_dataset, folder, self.rollout_correction)
        if self.rs_counts:
            self.evidence.event("rollout_rejection", kept_tokens=sum(int(m.sum()) for m in self.rs_masks.values()),
                                input_tokens=self.train_dataset.valid_tokens)
        for row in self.train_dataset.rows:
            path = folder / f"{row['uid']}.pt"
            self.old_hashes[row["uid"]] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.evidence.event("old_logp_batch_frozen", optimizer_step=self.state.global_step, responses=len(self.old_hashes))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        uid = inputs["uid"]
        ids = inputs["input_ids"]
        if uid in self.step_seen:
            raise RuntimeError("Duplicate response inside a PPO minibatch")
        assert self.evidence.start_step <= self.state.global_step < self.evidence.target_step
        n = int(inputs["response_length"])
        mask = inputs["response_mask"].to(ids.device)
        old_path = self.evidence.out / "old_logp" / f"{uid}.pt"
        if hashlib.sha256(old_path.read_bytes()).hexdigest() != self.old_hashes[uid]:
            raise RuntimeError("Frozen old logp changed during PPO updates")
        old = torch.load(old_path, weights_only=True).to(ids.device).detach()
        current = self._compute_logp(model, ids, n)
        assert torch.isfinite(current).all()

        algo = self.evidence.plan["algorithm_params"]
        clip_low = float(algo["clip_ratio_low"])
        clip_high = float(algo["clip_ratio_high"])
        dual_clip = float(algo["clip_ratio_c"])

        weights, mask, denom = loss_terms(self, inputs, old, mask)
        numerator = policy_loss_sum(
            current,
            old,
            inputs["advantage"],
            mask,
            clip_low=clip_low,
            clip_high=clip_high,
            dual_clip=dual_clip,
            rollout_is_weights=weights,
        )
        loss = numerator * dist.get_world_size() * self.current_gradient_accumulation_steps / denom
        self.seen.append(uid)
        self.step_seen.append(uid)
        masked_count = int(mask.sum().item())
        self.evidence.event(
            "backward_start",
            uid=uid,
            loss=float(loss.detach().item()),
            optimizer_step=int(self.state.global_step),
            response_tokens=n,
            masked_tokens=masked_count,
            old_new_max=float((current.detach() - old)[mask].abs().max().item()) if masked_count else 0.0,
        )
        return loss

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)
        torch.cuda.synchronize()
        self.evidence.event("backward_complete", uid=inputs["uid"], microbatch=len(self.seen))
        return loss

    def _clip_grad_norm(self, model):
        t0 = time.monotonic()
        torch.cuda.synchronize()
        uopt = self.evidence.plan["actor"]["update_optimization"]
        clip_impl = uopt.get("clip_impl", "joint_sumsq")
        owned = self.evidence.cpu_parameters
        clip_threads = uopt["clip_threads"] if owned else None
        with cpu_intraop_threads(clip_threads):
            if clip_impl == "joint_sumsq":
                rank_local_parameters = resolve_rank_local_parameters(self, owned)
                collective_device = (
                    self.accelerator._fsdp2_grad_clip_collective_device(self.accelerator.device)
                    if self.accelerator.is_fsdp2
                    else self.accelerator.device
                )
                value, _ = clip_grad_norm_joint_sumsq(
                    model.parameters(),
                    self.args.max_grad_norm,
                    rank_local_parameters=rank_local_parameters,
                    collective_device=collective_device,
                    unscale_gradients=self.accelerator.unscale_gradients,
                )
            else:
                value = super()._clip_grad_norm(model)
        self.grad_norm = float(value.item())
        if not 0.0 <= self.grad_norm < float("inf"):
            raise RuntimeError(f"invalid full gradient norm: {self.grad_norm}")
        self.evidence.phase_timings["clip_s"] = time.monotonic() - t0
        return value


def finish_formal_round(trainer, evidence: FormalActorCallback, model, *, model_only: bool, synchronize: bool = False):
    folder, dataset = evidence.out, evidence.data
    rank, world = dist.get_rank(), dist.get_world_size()
    if synchronize and evidence.plan["actor"]["exclusive_cpu_packed_weights"]:
        storage_mode = evidence.plan["actor"]["kt_config"].get("kt_full_weight_storage", "legacy")
        if storage_mode == "packed":
            evidence.event("cpu_packed_retained_for_publication", storage="packed")
        else:
            expect_mode = "mmap_slab" if evidence.plan["actor"]["reclaim_actor_packed_pages"] else "legacy"
            transition_packed_weights(model, resume=False, expect_mode=expect_mode)

    assert trainer.state.global_step == evidence.target_step and len(trainer.seen) == len(dataset) // world
    all_uids = [None] * world
    dist.all_gather_object(all_uids, trainer.seen)
    assert sorted(uid for part in all_uids for uid in part) == sorted(
        r["uid"] for r in dataset.rows for _ in range(evidence.plan["actor"]["ppo_epochs"])
    )
    dist.barrier()

    if synchronize:
        t_park0 = time.monotonic()
        released_grad_bytes = release_cuda_gradients(trainer.optimizer)
        torch.cuda.synchronize()
        parking = None
        if evidence.plan["actor"]["offload_gpu_state_during_rollout"]:
            parking = trainer.rollout_state_parking.park(model, trainer.optimizer)
        torch.cuda.empty_cache()
        evidence.phase_timings["park_s"] = time.monotonic() - t_park0
        save(
            folder / f"actor-idle-rank{rank}.json",
            dict(
                released_cuda_gradient_bytes=released_grad_bytes,
                parking=parking,
                allocated=torch.cuda.memory_allocated(),
                reserved=torch.cuda.memory_reserved(),
            ),
        )
        save(
            folder / f"resident-rank{rank}.json",
            dict(
                pid=os.getpid(),
                step=trainer.state.global_step,
                scheduler_epoch=trainer.lr_scheduler.last_epoch,
                optimizer_id=id(trainer.optimizer),
                allocated=torch.cuda.memory_allocated(),
                reserved=torch.cuda.memory_reserved(),
            ),
        )
        dist.barrier()

    evidence.phase_timings["gpu_allocated_peak_bytes"] = torch.cuda.max_memory_allocated()
    evidence.phase_timings["gpu_reserved_peak_bytes"] = torch.cuda.max_memory_reserved()
    save(folder / f"actor-phase-timing-rank{rank}.json", evidence.phase_timings)

    if rank == 0:
        save(
            folder / "accepted.json",
            dict(
                world=world,
                updates=evidence.target_step - evidence.start_step,
                start_step=evidence.start_step,
                end_step=evidence.target_step,
                unique_responses=len(dataset.rows),
                ppo_epochs=evidence.plan["actor"]["ppo_epochs"],
                minibatches_per_epoch=evidence.plan["actor"]["minibatches_per_epoch"],
                checkpoint_kind="model_only" if model_only else "full",
                valid_response_tokens=dataset.valid_tokens,
                grad_norm_preclip=trainer.grad_norm,
                optimizer_schedule_steps=evidence.plan["optimizer_schedule_steps"],
            ),
        )


def main(
    config_path: Path,
    batch_dir: Path,
    folder: Path,
    restore_from: Path | None = None,
    resume_training: bool = False,
    save_model_only: bool = False,
    resident_rounds: int | None = None,
    no_checkpoint_save: bool = False,
):
    plan = load_plan(config_path)
    mt = plan.get("multiturn", {})
    from ktrl.workers.engine.fsdp.hot_experts import configure_hot_experts
    configure_hot_experts(plan["actor"])
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=75), device_id=torch.device("cuda", rank))
    world = dist.get_world_size()
    if world != plan["actor"]["world_size"]:
        raise ValueError(f"Actor has {world} ranks, expected {plan['actor']['world_size']}")

    allocator_adapter = None
    if mt.get("enabled", False) or os.environ.get("SEVENTASK_OBSERVER_LEVEL"):
        require_formal_observer_level()
        profiles_dir = resolve_profiles_dir(folder.parent.parent)
        emit_observer_config(
            profiles_dir,
            role="actor",
            client_semaphore_cap=int(mt.get("client_semaphore_cap", 32)),
            rank=rank,
        )
        obs_dir = mt.get("formal_observer_dir")
        if obs_dir:
            allocator_adapter, _ = start_actor_allocator_observer(profiles_dir, Path(obs_dir))

    dataset = MaskedFixedRows(batch_dir)
    validate_rows(dataset, plan)
    start_step = json.loads((restore_from / "trainer_state.json").read_text())["global_step"] if resume_training else 0
    evidence = FormalActorCallback(folder, dataset, start_step, allocator_adapter=allocator_adapter)
    evidence.resume_checkpoint = restore_from
    evidence.previous_round = restore_from.parent.parent if restore_from else None
    evidence.resident_rounds = resident_rounds
    evidence.plan = plan
    evidence.round_index = start_step // plan["actor"]["optimizer_steps_per_rollout"] + 1
    evidence.target_step = start_step + plan["actor"]["optimizer_steps_per_rollout"]
    dataset.configure(plan, evidence.round_index)
    (folder / "old_logp").mkdir(exist_ok=True)
    t_init0 = time.monotonic()
    evidence.event("load_start")

    kt = dict(
        plan["actor"]["kt_config"],
        kt_skip_expert_loading=True,
        kt_lora_rank=0,
        kt_model_max_length=(
            plan["inputs"]["context_length"]
            if resident_rounds
            else max(len(r["prompt"]) + len(r["response"]) for r in dataset.rows)
        ),
        kt_max_cache_depth=1,
    )
    gpu_recompute = kt["kt_activation_policy"]["gpu"] == "recompute"
    if restore_from:
        kt["kt_expert_checkpoint_path"] = str(restore_from)

    betas = plan["actor"].get("betas", [0.9, 0.999])
    args = TrainingArguments(
        output_dir=str(folder / "trainer"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=plan["gradient_accumulation_steps"],
        learning_rate=plan["actor"]["learning_rate"],
        weight_decay=float(plan["actor"].get("weight_decay", 0.01)),
        adam_beta1=float(betas[0]),
        adam_beta2=float(betas[1]),
        adam_epsilon=1e-8,
        optim="adamw_torch",
        max_grad_norm=float(plan["actor"].get("clip_grad", 1.0)),
        lr_scheduler_type=str(plan["actor"].get("lr_scheduler_type", "constant")),
        warmup_steps=int(plan["actor"].get("warmup_steps", 0)),
        max_steps=plan["optimizer_schedule_steps"],
        logging_steps=1,
        save_strategy="no" if no_checkpoint_save else "steps",
        save_steps=1,
        report_to="none",
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        accelerator_config={"gradient_accumulation_kwargs": {"sync_each_batch": True}},
        bf16=True,
        seed=plan["inputs"]["seed"],
        ignore_data_skip=True,
        gradient_checkpointing=gpu_recompute,
        gradient_checkpointing_kwargs=(
            {"use_reentrant": False, "context_fn": checkpoint_context} if gpu_recompute else None
        ),
        fsdp="full_shard auto_wrap",
        fsdp_config={
            "version": 2,
            "cpu_ram_efficient_loading": True,
            "reshard_after_forward": True,
            "transformer_layer_cls_to_wrap": architecture_spec(plan["model"]["architecture"])["wrap_classes"],
        },
        kt_config=kt,
    )
    shard_dtype = getattr(torch, plan["actor"]["gpu_shard_dtype"])
    arch_spec = architecture_spec(plan["model"]["architecture"])
    auto_model_cls = getattr(transformers, arch_spec["auto_model_cls"])
    model = auto_model_cls.from_pretrained(
        str(restore_from or plan["model"]["path"]),
        dtype=shard_dtype if restore_from else torch.bfloat16,
        device_map={"": f"cuda:{rank}"},
        attn_implementation="sdpa",
        local_files_only=True,
    )
    for parameter in model.parameters():
        if parameter.requires_grad and parameter.numel():
            assert parameter.device.type == "cuda"
            parameter.data = parameter.data.to(shard_dtype)
    del parameter
    release_unused_router_weights(model)
    if not model._kt_wrappers:
        raise RuntimeError("Actor model has no KT expert layers")
    expect_allocator = "mmap_slab" if plan["actor"]["reclaim_actor_packed_pages"] else "legacy"
    if rank == 0:
        verify_packed_weight_allocator(model, expect_mode=expect_allocator)
    dist.barrier()
    model.config.use_cache = False
    evidence.event("loaded", wrappers=len(model._kt_wrappers), init_s=time.monotonic() - t_init0)

    trainer = MultiturnGRPOTrainer(
        dataset,
        evidence,
        model=model,
        args=args,
        data_collator=collate,
        rollout_correction=plan["rollout_correction"],
    )
    from torch.distributed.fsdp import MixedPrecisionPolicy

    reduce_dtype = getattr(torch, plan["actor"]["mixed_precision_policy"]["reduce_dtype"])
    trainer.accelerator.state.fsdp_plugin.mixed_precision_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=reduce_dtype,
    )
    evidence.trainer = trainer
    trainer.rollout_state_parking = GPUStateParking(slab_bytes=plan["actor"]["parking_slab_mib"] * 2**20)
    trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
    trainer.args.save_only_model = save_model_only or bool(resident_rounds)

    trainer.train(resume_from_checkpoint=str(restore_from) if resume_training else None)
    if not resident_rounds:
        finish_formal_round(trainer, evidence, trainer.model, model_only=save_model_only, synchronize=False)
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("config", "batch-dir", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--restore-from", type=Path)
    parser.add_argument("--resume-training", action="store_true")
    parser.add_argument("--save-model-only", action="store_true")
    parser.add_argument("--resident-rounds", type=int)
    parser.add_argument("--no-checkpoint-save", action="store_true")
    opts = parser.parse_args()
    main(
        opts.config,
        opts.batch_dir,
        opts.out,
        restore_from=opts.restore_from,
        resume_training=opts.resume_training,
        save_model_only=opts.save_model_only,
        resident_rounds=opts.resident_rounds,
        no_checkpoint_save=opts.no_checkpoint_save,
    )
