"""Dedicated multi-turn & 32K formal Actor entrypoint for KTRL (Phase 4 K4-0).

Shares the Trainer, the resident rounds and the start-up with the single-turn
Actor while adding:
  - response_mask support (generated_assistant_tokens_only) with global token-mean
  - explicit clip_ratio_low / clip_ratio_high (0.2) / clip_ratio_c (3.0)
  - chunked LM-head + TokenLogProbs for 32K sequences (no full logits materialization)
  - optional, fail-closed formal observer (observer-config + allocator_observer 0.5 s sampler)
  - zero-advantage step retention without heavy optimizer sampling or extra forward passes
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.distributed as dist

from ktrl.configs.recipe import load_plan
from ktrl.trainer.algorithm.grpo import sampling_temperature
from ktrl.trainer.multiturn.chunked_logprob import compute_chunked_response_logprobs
from ktrl.trainer.multiturn.observer import (
    emit_observer_config,
    observer_requested,
    require_formal_observer_level,
    resolve_profiles_dir,
    start_actor_allocator_observer,
)
from ktrl.trainer.resume import verify_optimizer_state
from ktrl.workers.engine.fsdp.actor.actor_batch import FixedRows
from ktrl.workers.engine.fsdp.actor.actor_rounds import ResidentCallback
from ktrl.workers.engine.fsdp.actor.actor_setup import (
    build_trainer,
    first_round,
    init_distributed,
    load_model,
    training_arguments,
)
from ktrl.workers.engine.fsdp.actor.actor_trainer import BaseGRPOTrainer, save
from ktrl.workers.engine.fsdp.memory.residency import local_tensor


class FormalActorCallback(ResidentCallback):
    """Multi-turn rounds: phase timings, allocator phase markers, optional T5 smoke param check and HF export."""

    def __init__(self, folder: Path, dataset: FixedRows, start_step: int = 0, allocator_adapter=None):
        super().__init__(folder, dataset, start_step)
        self.allocator_adapter = allocator_adapter
        self._smoke_param_before = None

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
        _, shards = self.check_model(model, state)
        if self.start_step:
            verify_optimizer_state(
                optimizer=optimizer, samples={name: p for _, name, p in self.sample_parameters(shards)},
                step=self.start_step, scheduler_epoch=trainer.lr_scheduler.last_epoch, plan=self.plan)
        expert_layers, cpu = len(model._kt_wrappers), self.cpu_parameters
        if self.plan.get("multiturn", {}).get("verify_param_change", False):
            self._smoke_param_before = self._snapshot_smoke_params(model)
        else:
            self._smoke_param_before = None

        self.phase_timings = {"round_index": self.round_index, "start_step": self.start_step}
        self.event("begin", wrappers=expert_layers, cpu_owned=len(cpu))
        # A resumed first round loads Adam state onto CUDA. Later rounds left it parked.
        self.park_optimizer(state.global_step)

        t_old0 = time.monotonic()
        self.set_allocator_phase("old_log_prob")
        trainer.freeze_old_logp(model)
        self.set_allocator_phase("after_old_log_prob")
        self.phase_timings["old_logp_s"] = time.monotonic() - t_old0
        self._train_t0 = time.monotonic()
        self.set_allocator_phase("train")

    def on_pre_optimizer_step(self, args, state, control, optimizer, **kwargs):
        self.restore_optimizer(state.global_step)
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

    def on_step_end(self, args, state, control, model, **kwargs):
        self.phase_timings["train_plus_optim_s"] = time.monotonic() - self._train_t0
        return super().on_step_end(args, state, control, model, **kwargs)

    def before_exit(self, model, state):
        if not self.plan.get("export_final_hf"):
            return
        from .hf_export import export_standalone_hf_bf16
        trainer = self.trainer
        if trainer.rollout_state_parking.parked:
            trainer.rollout_state_parking.restore()
        if self.plan["actor"]["retire_actor_bf16_compute_copy"]:
            self.resume_compute(model, trainer.optimizer)
        run_root = self.out.parent.parent
        val = export_standalone_hf_bf16(
            model,
            model._kt_wrappers,
            Path(self.plan["model"]["path"]),
            run_root / f"hf_model_step{int(state.global_step)}",
        )
        if self.rank == 0 and val is not None:
            save(run_root / "hf-export-validation.json", val)

    def finish_round(self, model, *, model_only: bool, synchronize: bool = False):
        self.park_round(model, synchronize)
        self.phase_timings["gpu_allocated_peak_bytes"] = torch.cuda.max_memory_allocated()
        self.phase_timings["gpu_reserved_peak_bytes"] = torch.cuda.max_memory_reserved()
        save(self.out / f"actor-phase-timing-rank{self.rank}.json", self.phase_timings)
        if self.rank == 0:
            save(
                self.out / "accepted.json",
                dict(
                    world=dist.get_world_size(),
                    updates=self.target_step - self.start_step,
                    start_step=self.start_step,
                    end_step=self.target_step,
                    unique_responses=len(self.data.rows),
                    ppo_epochs=self.plan["actor"]["ppo_epochs"],
                    minibatches_per_epoch=self.plan["actor"]["minibatches_per_epoch"],
                    checkpoint_kind="model_only" if model_only else "full",
                    valid_response_tokens=self.data.valid_tokens,
                    grad_norm_preclip=self.trainer.grad_norm,
                    optimizer_schedule_steps=self.plan["optimizer_schedule_steps"],
                ),
            )


class MultiturnGRPOTrainer(BaseGRPOTrainer):
    """Multi-turn trainer: chunked LM head for long sequences, masked loss, lightweight timings."""

    def response_logp(self, model, ids, n):
        chunk_size = int(self.evidence.plan["actor"].get("logprob_chunk_size") or 512)
        return compute_chunked_response_logprobs(
            model, ids, n, chunk_size=chunk_size, temperature=sampling_temperature(self.evidence.plan)
        )

    def before_backward(self, inputs, loss, current, old, mask):
        self.record_ratio(inputs, current, old, mask)
        masked_count = int(mask.sum().item())
        self.evidence.event(
            "backward_start",
            uid=inputs["uid"],
            loss=float(loss.detach().item()),
            optimizer_step=int(self.state.global_step),
            response_tokens=int(inputs["response_length"]),
            masked_tokens=masked_count,
            old_new_max=float((current.detach() - old)[mask].abs().max().item()) if masked_count else 0.0,
        )

    def _clip_grad_norm(self, model):
        t0 = time.monotonic()
        value = super()._clip_grad_norm(model)
        self.evidence.phase_timings["clip_s"] = time.monotonic() - t0
        return value


def main(
    config_path: Path,
    batch_dir: Path,
    folder: Path,
    restore_from: Path | None = None,
    resume_training: bool = False,
    save_model_only: bool = False,
    resident_rounds: int | None = None,
    no_checkpoint_save: bool = False,
    steps: int | None = None,
):
    plan = load_plan(config_path, steps=steps)
    mt = plan.get("multiturn", {})
    rank = init_distributed(plan)

    allocator_adapter = None
    if observer_requested(mt):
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
    evidence = first_round(FormalActorCallback, plan, batch_dir, folder, restore_from, resume_training, resident_rounds,
                           allocator_adapter=allocator_adapter)
    t_init0 = time.monotonic()
    args = training_arguments(evidence, restore_from, save_strategy="no" if no_checkpoint_save else "steps")
    model, _, _ = load_model(plan, restore_from)
    evidence.event("loaded", wrappers=len(model._kt_wrappers), init_s=time.monotonic() - t_init0)
    trainer = build_trainer(MultiturnGRPOTrainer, evidence, model, args, save_model_only)
    trainer.train(resume_from_checkpoint=str(restore_from) if resume_training else None)
    if not resident_rounds:
        evidence.finish_round(trainer.model, model_only=save_model_only)
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("config", "batch-dir", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--restore-from", type=Path)
    parser.add_argument("--resume-training", action="store_true")
    parser.add_argument("--save-model-only", action="store_true")
    parser.add_argument("--steps", type=int, help="Total dataset batches requested by the controller")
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
        steps=opts.steps,
        no_checkpoint_save=opts.no_checkpoint_save,
    )
