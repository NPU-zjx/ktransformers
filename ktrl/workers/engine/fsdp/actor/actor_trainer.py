"""GRPO Trainer shared by the single-turn and multi-turn Actors.

It holds the only copy of the token loss, optimizer, scheduler, joint clipping, checkpoint export and
frozen old log probabilities. A subclass supplies response_logp and may override the observer hooks.
Observers only read: they must not change the loss, the mask or any gradient.
"""
import hashlib
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import SequentialSampler
from transformers import Trainer

from ktrl.trainer.algorithm.grpo import clip_options, policy_loss_sum
from ktrl.trainer.algorithm.ppo_scheduler import RolloutScheduler
from ktrl.trainer.algorithm.rollout_correction import freeze_response, loss_terms, rejection_plan
from ktrl.weights.projection_stream import export_projection_index
from ktrl.weights.publication_trace import profiled
from ktrl.workers.engine.fsdp.optim.cpu_thread_scope import cpu_intraop_threads
from ktrl.workers.engine.fsdp.optim.gradient_accumulation import GradientAccumulationTrainerMixin
from ktrl.workers.engine.fsdp.optim.joint_clip import clip_grad_norm_joint_sumsq, resolve_rank_local_parameters
from ktrl.workers.engine.fsdp.optim.master_adamw import MasterAdamW

from .bounded_model_save import save_bounded_model


def save(path, data):
    temp = path.with_name(path.name + ".tmp")
    payload = json.dumps(data, indent=2, allow_nan=False)
    with temp.open("w", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


class BaseGRPOTrainer(GradientAccumulationTrainerMixin, Trainer):
    update_profiler = None

    def __init__(self, dataset, evidence, *, rollout_correction, **kwargs):
        self.evidence, self.seen, self.step_seen = evidence, [], []
        self.rollout_correction = rollout_correction
        super().__init__(train_dataset=dataset, callbacks=[evidence], **kwargs)
        self.gradient_accumulation_dtype = evidence.plan["actor"]["gradient_accumulation_dtype"]
        self.model_accepts_loss_kwargs = False
        self.grad_norm = None

    def response_logp(self, model, ids, n):
        """Log probabilities of the last n tokens of ids[0] under the sampling temperature."""
        raise NotImplementedError

    # Observer hooks.
    def before_forward(self, inputs):
        """Before the policy forward of one response."""

    def after_forward(self):
        """Right after the forward returns, before anything waits for the GPU."""

    def before_backward(self, inputs, loss, current, old, mask):
        """After the loss is built; mask is the final loss mask."""

    def after_old_logp_frozen(self):
        """After every old log probability of the rollout batch is on disk."""

    def record_ratio(self, inputs, current, old, mask):
        """Log how far the policy has moved from the frozen one on the trained tokens of a response."""
        delta = (current.detach() - old)[mask]
        if delta.numel():
            clip = clip_options(self.evidence.plan)
            ratio = delta.clamp(-20, 20).exp()
            advantage = inputs["advantage"]
            plain = -advantage * ratio
            clipped = -advantage * ratio.clamp(1 - clip["clip_low"], 1 + clip["clip_high"])
            self.evidence.event("ppo_ratio", uid=inputs["uid"], optimizer_step=self.state.global_step,
                ppo_epoch=inputs["ppo_epoch"], minibatch=inputs["minibatch"],
                tokens=delta.numel(), ratio_mean=ratio.mean().item(), ratio_min=ratio.min().item(),
                ratio_max=ratio.max().item(), nonunit_tokens=int((ratio != 1).sum()),
                clip_fraction=(clipped > plain).float().mean().item(),
                approx_kl=-delta.mean().item())

    @profiled("actor_checkpoint_export")
    def _save_checkpoint(self, model, trial):
        started = time.monotonic()
        for layer in getattr(model, "_kt_wrappers", ()):
            backend = getattr(layer, "wrapper", None)
            if backend is not None and getattr(backend, "_bf16_compute_retired", False):
                raise RuntimeError("Refusing checkpoint save while Actor CPU BF16 compute copy is retired")
        plan = self.evidence.plan
        if plan["actor"]["stream_cpu_expert_publication"] and self.args.save_only_model:
            # KTRL-owned model-only protocol at this application's existing save
            # extension point. Full persistent saves retain the original path.
            if plan["model"]["architecture"] != "Qwen3MoeForCausalLM":
                raise RuntimeError("BF16 wire dtype is verified for Qwen3MoeForCausalLM only")
            checkpoint = Path(self.args.output_dir) / f"checkpoint-{self.state.global_step}"
            error = [None]
            publication = plan["actor"]["publication"]
            if dist.get_rank() == 0:
                try:
                    export_projection_index(
                        model._kt_wrappers, checkpoint, self.state.global_step,
                        producer_hash_workers=publication["producer_hash_workers"],
                        mode=publication.get("mode", "audit"),
                    )
                except Exception as exc:
                    error[0] = repr(exc)
            dist.broadcast_object_list(error, src=0)
            if error[0]:
                raise RuntimeError("Cannot create expert projection owner: " + error[0])
            saved = save_bounded_model(model, checkpoint, wire_bf16=True,
                                       transport=publication.get("nonexpert_transport", "disk"))
            if dist.get_rank() == 0:
                self.state.save_to_json(str(checkpoint / "trainer_state.json"))
                model.config.save_pretrained(str(checkpoint))
                save(self.evidence.out / "bounded-model-save.json", saved)
            dist.barrier()
            self.evidence.projection_checkpoint = checkpoint
        else:
            super()._save_checkpoint(model, trial)
        self.evidence.event("checkpoint_saved", seconds=time.monotonic() - started,
                            model_only=self.args.save_only_model)

    def create_scheduler(self, num_training_steps, optimizer=None):
        if self.lr_scheduler is None:
            actor = self.evidence.plan["actor"]
            self.lr_scheduler = RolloutScheduler(
                optimizer or self.optimizer, actor["optimizer_steps_per_rollout"], actor["warmup_steps"])
        return self.lr_scheduler

    def create_optimizer(self, model=None):
        if self.optimizer is None:
            uopt = self.evidence.plan["actor"]["update_optimization"]
            precision = self.evidence.plan["actor"]["precision"]
            self.optimizer_cls_and_kwargs = (MasterAdamW, dict(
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
                update_profiler=self.update_profiler,
            ))
        return super().create_optimizer(model)

    def _get_train_sampler(self, train_dataset=None):
        # One shared global schedule, sharded by native Accelerate across ranks.
        return SequentialSampler(train_dataset if train_dataset is not None else self.train_dataset)

    def freeze_old_logp(self, model):
        """Compute every trajectory at the same pre-update policy, once per rollout."""
        policy = f"v{self.evidence.start_step}"
        stale = {row["uid"]: row["policy_version"] for row in self.train_dataset.rows
                 if row.get("policy_version") not in (None, policy)}
        if stale:
            raise RuntimeError(f"The Actor is at {policy}, but other policies generated these responses: {stale}")
        folder = self.evidence.out / "old_logp"
        self.old_hashes = {}
        model.eval()
        with torch.no_grad():
            for row in self.train_dataset.rows[dist.get_rank()::dist.get_world_size()]:
                n = len(row["response"])
                ids = torch.tensor([row["prompt"] + row["response"]],
                                   device=torch.cuda.current_device(), dtype=torch.long)
                old = freeze_response(row, ids[0, -n:], lambda: self.response_logp(model, ids, n),
                                      self.rollout_correction, self.evidence.event)
                torch.save(old, folder / f"{row['uid']}.pt")
        model.train()
        dist.barrier()
        self.rs_counts, self.rs_masks = rejection_plan(self.train_dataset, folder, self.rollout_correction)
        if self.rs_counts:
            self.evidence.event("rollout_rejection", kept_tokens=sum(int(m.sum()) for m in self.rs_masks.values()),
                                input_tokens=self.train_dataset.valid_tokens)
        for row in self.train_dataset.rows:
            path = folder / f"{row['uid']}.pt"
            self.old_hashes[row["uid"]] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.after_old_logp_frozen()
        self.evidence.event("old_logp_batch_frozen", optimizer_step=self.state.global_step,
                            responses=len(self.old_hashes))

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        uid, ids, n = inputs["uid"], inputs["input_ids"], int(inputs["response_length"])
        if uid in self.step_seen:
            raise RuntimeError("Duplicate response inside a PPO minibatch")
        assert self.evidence.start_step <= self.state.global_step < self.evidence.target_step
        old_path = self.evidence.out / "old_logp" / f"{uid}.pt"
        if hashlib.sha256(old_path.read_bytes()).hexdigest() != self.old_hashes[uid]:
            raise RuntimeError("Frozen old logp changed during PPO updates")
        old = torch.load(old_path, weights_only=True).to(ids.device).detach()
        weights, mask, denom = loss_terms(self, inputs, old, inputs["response_mask"].to(ids.device))
        self.before_forward(inputs)
        current = self.response_logp(model, ids, n)
        self.after_forward()
        assert torch.isfinite(current).all()
        numerator = policy_loss_sum(current, old, inputs["advantage"], mask,
                                    rollout_is_weights=weights, **clip_options(self.evidence.plan))
        # Trainer divides by GAS; FSDP and KT divide by world size once.
        loss = numerator * dist.get_world_size() * self.current_gradient_accumulation_steps / denom
        self.seen.append(uid)
        self.step_seen.append(uid)
        self.before_backward(inputs, loss, current, old, mask)
        return loss

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)
        torch.cuda.synchronize()
        self.evidence.event("backward_complete", uid=inputs["uid"], microbatch=len(self.seen))
        return loss

    def clip_gradients(self, model):
        """Clip GPU shards and CPU experts by one norm; return it with the joint_clip counters."""
        uopt = self.evidence.plan["actor"]["update_optimization"]
        if uopt.get("clip_impl", "joint_sumsq") != "joint_sumsq":
            return super()._clip_grad_norm(model), None
        accelerator = self.accelerator
        return clip_grad_norm_joint_sumsq(
            model.parameters(),
            self.args.max_grad_norm,
            rank_local_parameters=resolve_rank_local_parameters(self, self.evidence.cpu_parameters),
            collective_device=(accelerator._fsdp2_grad_clip_collective_device(accelerator.device)
                               if accelerator.is_fsdp2 else accelerator.device),
            unscale_gradients=accelerator.unscale_gradients,
        )

    def record_grad_norm(self, value):
        self.grad_norm = float(value.item())
        if not 0 <= self.grad_norm < float("inf"):
            raise RuntimeError(f"invalid full gradient norm: {self.grad_norm}")

    def _clip_grad_norm(self, model):
        torch.cuda.synchronize()
        threads = self.evidence.plan["actor"]["update_optimization"]["clip_threads"]
        with cpu_intraop_threads(threads if self.evidence.cpu_parameters else None):
            value, _ = self.clip_gradients(model)
        self.record_grad_norm(value)
        return value
