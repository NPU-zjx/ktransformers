"""Replay one full-model GRPO update through the native KT Transformers Trainer."""

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch
import torch.distributed as dist
from ktrl.trainer.resume import verify_actor_resume
from kt_kernel.sft import get_kt_rank_local_parameter_names
from kt_kernel.sft.profiler import collect_kt_sft_profile

from ktrl.configs.recipe import load_plan
from ktrl.trainer.cpu_thread_scope import cpu_intraop_threads
from ktrl.trainer.grpo import clip_options, policy_loss_sum, sampling_temperature
from ktrl.trainer.rollout_correction import correction as correction_terms
from ktrl.workers.engine.fsdp.diagnostics.gradient_audit import watch_loss_scale, gradient_snapshot, verify_clip, verify_clip_sampled
from ktrl.workers.engine.fsdp.diagnostics.update_profile import UpdateStepProfiler
from .actor_batch import FixedRows  # Not used here: replay scripts outside this repository import it from this module.
from .actor_rounds import ResidentCallback, packed_page_mode
from .actor_setup import build_trainer, first_round, init_distributed, load_model, training_arguments
from .actor_trainer import BaseGRPOTrainer, save
from .logprob import TokenLogProbs
from .residency import local_tensor
from .diagnostics.train_breakdown import TrainBreakdownProfiler


def validate_loss_math(device):
    rng = torch.Generator(device=device).manual_seed(41)
    x = torch.randn(137, 53, device=device, generator=rng, requires_grad=True)
    reference = x.detach().clone().requires_grad_()
    labels = torch.arange(137, device=device) % 53
    got = TokenLogProbs.apply(x, labels)
    wanted = reference.log_softmax(-1).gather(1, labels[:, None]).squeeze(1)
    torch.testing.assert_close(got, wanted, atol=2e-6, rtol=1e-5)
    mask = torch.arange(137, device=device) % 7 != 0
    old = wanted.detach() + torch.linspace(-2, 2, 137, device=device)
    adv = torch.where(labels % 2 == 0, 1.0, -0.5)
    loss = policy_loss_sum(got, old, adv, mask)
    ratio = (wanted - old).exp()
    ref = -torch.minimum(ratio * adv, ratio.clamp(0.8, 1.28) * adv)
    ref = torch.where(adv < 0, torch.minimum(ref, -3 * adv), ref)[mask].sum()
    loss.backward()
    ref.backward()
    torch.testing.assert_close(x.grad, reference.grad, atol=2e-6, rtol=1e-4)
    assert x.grad[~mask].count_nonzero().item() == 0


class Evidence(ResidentCallback):
    """Single-turn rounds: strict controller messages plus parameter samples, probes and restore proofs."""
    save_on_exit = True

    def __init__(self, folder, dataset, start_step=0):
        super().__init__(folder, dataset, start_step)
        self.samples = []
        self.probe_before = None
        self.previous_records = None
        self.round_checked = False

    def probe(self, model):
        ids = torch.tensor([self.data.rows[0]["prompt"]], device=torch.cuda.current_device())
        model.eval()
        with torch.no_grad():
            logits = model(input_ids=ids, use_cache=False, logits_to_keep=1).logits[0, -1].detach().float().cpu()
        model.train()
        if not torch.isfinite(logits).all():
            raise RuntimeError("fixed probe logits are not finite")
        return logits

    def on_train_begin(self, args, state, control, model, optimizer, **kwargs):
        trainer = self.trainer
        owned, shards = self.check_model(model, state)
        cpu = self.cpu_parameters
        placeholders = list(get_kt_rank_local_parameter_names(model))
        params = dict(model.named_parameters())
        for n in placeholders:
            p = params[n]
            if hasattr(p, "to_local") or (p.device.type == "cuda" and p.numel()):
                raise RuntimeError(f"FSDP claimed a real expert parameter: {n}")
        membership = {id(p) for group in optimizer.param_groups for p in group["params"]}
        assert all(id(p) in membership for _, p in owned)
        gpu_names = [next((n,p) for n,p in shards if ".layers." in n and n.endswith(".mlp.gate.weight")),
                     next((n,p) for n,p in shards if ".self_attn.q_proj.weight" in n)]
        self.samples = [("cpu_expert", *cpu[0])] if cpu else []
        self.samples.extend((role,n,p) for role,(n,p) in zip(("gpu_router","gpu_attention"),gpu_names))
        if self.start_step:
            proof = verify_actor_resume(
                optimizer=optimizer, samples={name: p for _, name, p in self.samples},
                step=self.start_step,
                scheduler_epoch=trainer.lr_scheduler.last_epoch, plan=self.plan,
                checkpoint=self.resume_checkpoint, rank=self.rank, previous_records=self.previous_records,
            )
            save(self.out/f'resume-rank{self.rank}.json',dict(checkpoint=str(self.resume_checkpoint),
                restored_step=self.start_step,scheduler_epoch=trainer.lr_scheduler.last_epoch,
                **proof,verified_before_backward=True,
                resident=bool(self.resident_rounds),pid=os.getpid()))
        save(self.out / f"inventory-rank{self.rank}.json", dict(
            fsdp2=True, kt=True, wrappers=len(model._kt_wrappers), cpu_parameters=[
                {"name":n, "shape":list(p.shape), "dtype":str(p.dtype),"device":str(p.device)} for n,p in cpu],
            fsdp_shards=len(shards), rank_local_placeholders=placeholders,
            optimizer_class=type(getattr(optimizer,"optimizer",optimizer)).__name__,
            normalization="native Trainer divides by GAS, FSDP2 averages over ranks, KT owner applies 1/world on native backward"))
        self.probe_before = self.probe(model)
        if os.environ.get("KTRL_TRAIN_BREAKDOWN", "0") == "1" and getattr(trainer, "train_breakdown", None) is None:
            trainer.train_breakdown = TrainBreakdownProfiler(model)
        self.event("begin", wrappers=len(model._kt_wrappers), cpu_owned=len(cpu))
        trainer.freeze_old_logp(model)

    def on_step_begin(self, args, state, control, **kwargs):
        super().on_step_begin(args, state, control, **kwargs)
        self.trainer.scale_checks = 0
        self.trainer.clip_audit_passed = False
        self.trainer.clip_contract_verified = False
        self.trainer.clip_audit_mode = None
        self.trainer.clip_full_audit_performed = False
        if getattr(self.trainer, "update_profiler", None) is not None:
            self.trainer.update_profiler.reset()

    def on_pre_optimizer_step(self, args, state, control, optimizer, **kwargs):
        pre_t0 = time.perf_counter_ns()
        pre_c0 = time.process_time_ns()
        assert self.trainer.scale_checks == self.plan["gradient_accumulation_steps"]
        assert self.trainer.clip_contract_verified, 'Native unified clipping contract was not verified'
        sample_t0 = time.perf_counter_ns()
        self.before = []
        self.master_before = []
        for role, name, p in self.samples:
            flat = local_tensor(p.detach()).reshape(-1)
            grad = local_tensor(p.grad).reshape(-1)
            idx = torch.linspace(0,flat.numel()-1,min(8192,flat.numel()), device=flat.device,
                                 dtype=torch.float64).long()
            val = flat[idx].float().cpu()
            g = grad[idx].float().cpu()
            assert torch.isfinite(g).all(), (role, name)
            self.before.append((idx,val,g))
            st=optimizer.state.get(p,{})
            self.master_before.append(local_tensor(st['master']).reshape(-1)[idx].float().cpu()
                                      if 'master' in st else val.clone())
        sample_ns = time.perf_counter_ns() - sample_t0
        json_t0 = time.perf_counter_ns()
        save(self.out / f"preoptimizer-rank{self.rank}.json",
             {"grad_norm_preclip":self.trainer.grad_norm,"lr":[float(g["lr"]) for g in optimizer.param_groups]})
        json_ns = time.perf_counter_ns() - json_t0
        bar_t0 = time.perf_counter_ns()
        dist.barrier()
        if self.rank == 0:
            with (self.out / f"optimizer-started-step{state.global_step + 1}.json").open("x") as f:
                json.dump({"attempt":self.out.name, "step":int(state.global_step)+1,"time":time.time()},f)
        dist.barrier()
        bar_ns = time.perf_counter_ns() - bar_t0
        pre_ns = time.perf_counter_ns() - pre_t0
        pre_cpu_ns = time.process_time_ns() - pre_c0
        up = getattr(self.trainer, "update_profiler", None)
        if up is not None:
            up.set_duration("preoptimizer_callback", pre_ns, pre_cpu_ns)
            up.meta["preoptimizer_sub_s"] = {
                "sample_s": sample_ns / 1e9,
                "json_s": json_ns / 1e9,
                "barrier_s": bar_ns / 1e9,
            }
        self._optimizer_start_ns = time.monotonic_ns()
        self.event("optimizer_start")

    def on_optimizer_step(self, args, state, control, optimizer, model, **kwargs):
        post_t0 = time.perf_counter_ns()
        post_c0 = time.process_time_ns()
        sample_t0 = time.perf_counter_ns()
        records = []
        for (role,name,p),(idx,old,grad),master_old in zip(self.samples,self.before,self.master_before):
            flat = local_tensor(p.detach()).reshape(-1)
            new = flat[idx].float().cpu()
            changed = (old != new) & (grad != 0)
            st = optimizer.state[p]
            master_new=local_tensor(st['master']).reshape(-1)[idx].float().cpu() if 'master' in st else new
            master_changed=(master_new!=master_old)&(grad!=0)
            examples = []
            for k in (changed.nonzero().flatten()[:12].tolist() or list(range(min(12, len(idx))))):
                i = int(idx[k].item())
                if role == "cpu_expert":
                    if p.ndim == 3:
                        exp_id = i // (p.shape[1] * p.shape[2])
                    else:
                        num_exp = int(getattr(model.config, "num_experts", 1))
                        exp_id = i // max(1, p.numel() // num_exp)
                else:
                    exp_id = None
                examples.append(dict(local_flat_index=i,expert_id=exp_id,
                    before=old[k].item(), after=new[k].item(), clipped_grad=grad[k].item(),
                    exp_avg=local_tensor(st["exp_avg"]).reshape(-1)[i].item(),
                    exp_avg_sq=local_tensor(st["exp_avg_sq"]).reshape(-1)[i].item()))
                if 'master' in st:
                    examples[-1]['master'] = local_tensor(st['master']).reshape(-1)[i].item()
            records.append(dict(role=role,name=name,device=str(flat.device),dtype=str(flat.dtype),
                local_shape=list(local_tensor(p).shape),sampled=len(idx),nonzero_gradient=int(grad.count_nonzero()),
                changed_with_nonzero_grad=int(changed.sum()),master_changed_with_nonzero_grad=int(master_changed.sum()),
                master_change_fraction=float(master_changed.sum()/grad.count_nonzero()) if grad.count_nonzero() else 0.0,
                master_dtype=str(st['master'].dtype) if 'master' in st else ('torch.float32' if p.dtype == torch.float32 else None),
                moment_dtypes={k:str(st[k].dtype) for k in ('exp_avg','exp_avg_sq')},
                step=int(st["step"].item()),examples=examples))
        sample_ns = time.perf_counter_ns() - sample_t0
        json_t0 = time.perf_counter_ns()
        save(self.out / f"update-rank{self.rank}.json",records)
        if self.resident_rounds:
            self.previous_records = records  # Scalar samples only, no tensor references.
        json_ns = time.perf_counter_ns() - json_t0
        post_ns = time.perf_counter_ns() - post_t0
        post_cpu_ns = time.process_time_ns() - post_c0
        self.event("optimizer_return")
        up = getattr(self.trainer, "update_profiler", None)
        if up is not None:
            up.set_duration("postoptimizer_callback", post_ns, post_cpu_ns)
            up.meta["postoptimizer_sub_s"] = {
                "sample_s": sample_ns / 1e9,
                "json_s": json_ns / 1e9,
            }
            up.finalize_and_record(
                self.out / f"update-profile-rank{self.rank}.jsonl",
                optimizer=optimizer,
                cpu_parameters=self.cpu_parameters,
                optimizer_step=int(state.global_step) + 1,
                grad_norm=getattr(self.trainer, "grad_norm", None),
                is_cold_init=bool(up.meta.get("is_cold_state_init", False)),
            )
        tb = getattr(self.trainer, "train_breakdown", None)
        if tb is not None and getattr(self, "_optimizer_start_ns", None) is not None:
            tb.record_optimizer_step(
                self.out / f"train-breakdown-rank{self.rank}.jsonl",
                rank=self.rank,
                optimizer_step=int(state.global_step) + 1,
                start_ns=self._optimizer_start_ns,
                end_ns=time.monotonic_ns(),
                grad_norm=getattr(self.trainer, "grad_norm", None),
            )
            self._optimizer_start_ns = None

    def on_step_end(self, args, state, control, model, **kwargs):
        snapshot = self.out / "optimizer-steps" / f"step-{state.global_step}"
        snapshot.mkdir(parents=True, exist_ok=True)
        for name in ("update", "preoptimizer", "joint-clip"):
            shutil.copyfile(self.out / f"{name}-rank{self.rank}.json",
                            snapshot / f"{name}-rank{self.rank}.json")
        self.event("optimizer_step_verified", optimizer_step=state.global_step,
                   rollout_round=self.round_index)
        return super().on_step_end(args, state, control, model, **kwargs)

    def detail(self, phase, **fields):
        self.event(phase, **fields)

    def check_stop(self, stop):
        if stop.get("step") != self.round_index:
            raise RuntimeError(f"Controller stop refers to a different Actor step: {stop} vs round {self.round_index}")

    def check_ready(self, ready):
        if ready["step"] != self.round_index + 1:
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

    def packed_weights_retired(self, result):
        save(self.out / f"actor-packed-retired-rank{self.rank}.json", result)
        self.event("cpu_packed_retired", **{key: result[key] for key in ("layers", "logical_bytes", "mapped_bytes", "seconds")})

    def check_round(self, model):
        self.check_postforward(model)
        self.check_update_direction(model)
        self.round_checked = True

    def before_gradients_retired(self, model):
        self.check_round(model)

    def check_postforward(self, model):
        now = self.probe(model)
        torch.save(now, self.out / f"postforward-logits-rank{self.rank}.pt")
        delta = now - self.probe_before
        save(self.out / f"postforward-rank{self.rank}.json",dict(
            logits_max_abs=delta.abs().max().item(),logits_l2=delta.norm().item(),
            dirty_experts=sum(bool(getattr(w.wrapper,"_base_weights_dirty",False)) for w in model._kt_wrappers),
            gpu_allocated_peak=torch.cuda.max_memory_allocated(),gpu_reserved_peak=torch.cuda.max_memory_reserved()))
        self.event("step_verified", step=self.target_step)

    def check_update_direction(self,model):
        model.eval()
        clip = clip_options(self.plan)
        correction = self.trainer.rollout_correction
        bypass = correction["bypass_mode"]
        records=[]
        with torch.no_grad():
            for row in self.data.rows[self.rank::dist.get_world_size()]:
                uid=row['uid'];n=len(row['response'])
                ids=torch.tensor([row['prompt']+row['response']],device=torch.cuda.current_device())
                logits=model(input_ids=ids,use_cache=False,logits_to_keep=n+1).logits[0,:-1]
                new=TokenLogProbs.apply(logits,ids[0,-n:],sampling_temperature(self.plan)).float().cpu()
                old=torch.load(self.out/'old_logp'/f'{uid}.pt',weights_only=True)
                # In bypass, old is the sampling policy. No separate pre-update Actor pass.
                delta=(new-old).double()
                assert torch.isfinite(delta).all()
                weights, kept = correction_terms(old, torch.tensor(row.get("rollout_logprobs", [])),
                                                 torch.ones_like(old, dtype=torch.bool), correction)
                proxy_delta = delta * kept
                if weights is not None:
                    proxy_delta = proxy_delta * weights
                record = dict(uid=uid,advantage=row['advantage'],tokens=n,
                    mean_delta=delta.mean().item(),mean_absolute_delta=delta.abs().mean().item(),
                    weighted_delta_sum=(proxy_delta*row['advantage']).sum().item())
                if bypass:
                    mask = torch.ones_like(old, dtype=torch.bool)
                    advantage = torch.tensor(row["advantage"])
                    record["surrogate_loss_drop"] = (
                        policy_loss_sum(old, old, advantage, mask, **clip) -
                        policy_loss_sum(new, old, advantage, mask, **clip)
                    ).item()
                records.append(record)
                del logits,ids,new,old,delta
        gathered=[None]*dist.get_world_size()
        dist.all_gather_object(gathered,records)
        all_rows=[r for part in gathered for r in part]
        total=sum(r['weighted_delta_sum'] for r in all_rows)
        surrogate_drop = sum(r["surrogate_loss_drop"] for r in all_rows) if bypass else None
        if self.rank==0:
            groups={}
            for name,sign in [('positive',1),('negative',-1),('zero',0)]:
                selected=[r for r in all_rows if (1 if r['advantage']>0 else -1 if r['advantage']<0 else 0)==sign]
                count=sum(r['tokens'] for r in selected)
                groups[name]=dict(responses=len(selected),tokens=count,
                    mean_delta=sum(r['mean_delta']*r['tokens'] for r in selected)/count if count else None,
                    mean_absolute_delta=sum(r['mean_absolute_delta']*r['tokens'] for r in selected)/count if count else None)
            save(self.out/'update-direction.json',dict(weighted_delta_sum=total,groups=groups,rows=all_rows,
                surrogate_loss_drop=surrogate_drop, delta_reference="rollout" if bypass else "actor", old_logp_source="rollout" if bypass else "actor",
                note='Zero-advantage samples can change through shared parameters; per-answer signs are diagnostics, not universal guarantees'))
        # A nonlinear multi-update policy need not improve this first-order proxy.
        # Record it as a diagnostic, never reject a valid optimizer step on its sign.
        self.event('update_direction_verified',weighted_delta_sum=total,surrogate_loss_drop=surrogate_drop)

    def finish_round(self, model, *, model_only, synchronize=False):
        if not self.round_checked:
            self.check_round(model)
        self.round_checked = False
        folder, world, plan = self.out, dist.get_world_size(), self.plan
        if self.rank == 0:
            save(folder / "native-expert-profile.json", collect_kt_sft_profile(model))
        self.park_round(model, synchronize)
        if self.rank != 0:
            return
        all_records=[x for i in range(world) for x in json.loads((folder/f"update-rank{i}.json").read_text())]
        for role in ("cpu_expert","gpu_router","gpu_attention"):
            assert any(x["role"]==role and x["step"]==self.target_step and x["examples"] for x in all_records),role
        for record in all_records:
            role = 'cpu_expert' if record['role'] == 'cpu_expert' else 'gpu'
            mode = plan['actor']['precision'][role]
            assert record['master_dtype'] == ('torch.float32' if mode['keep_fp32_master'] else None)
            assert set(record['moment_dtypes'].values()) == {'torch.' + mode['adam_state_dtype']}
            # A sparse/zero-advantage minibatch can have zero gradients or
            # momentum cancellation; exact nonzero movement is diagnostic.
        for i in range(world):
            probe=json.loads((folder/f"postforward-rank{i}.json").read_text())
            assert probe["logits_max_abs"]>0 and probe["dirty_experts"]==0
        checkpoint = folder/f"trainer/checkpoint-{self.target_step}"
        for key in ("kt_full_experts.index.json", "trainer_state.json"):
            assert (checkpoint/key).is_file(), key
        assert any(checkpoint.glob("model*.safetensors")) or (checkpoint / "kt_nonexpert_shm.index.json").is_file(), "Missing nonexpert weights"
        for key in ("kt_optimizer.index.json", "scheduler.pt"):
            assert (checkpoint/key).is_file() != model_only, key
        save(folder/"accepted.json",dict(world=world,updates=self.target_step-self.start_step,roles=[x["role"] for x in all_records],
            start_step=self.start_step,end_step=self.target_step,unique_responses=len(self.data.rows),ppo_epochs=plan["actor"]["ppo_epochs"],
            minibatches_per_epoch=plan["actor"]["minibatches_per_epoch"],
            checkpoint_kind="model_only" if model_only else "full",
            valid_response_tokens=self.data.valid_tokens,optimizer_schedule_steps=plan['optimizer_schedule_steps']))


class GRPOTrainer(BaseGRPOTrainer):
    """Single-turn trainer: full response logits plus per-step audits and profiles."""

    def __init__(self, dataset, evidence, **kwargs):
        uopt = evidence.plan["actor"]["update_optimization"]
        if uopt["profile_update"]:
            self.update_profiler = UpdateStepProfiler(
                rank=evidence.rank,
                clip_threads=uopt["clip_threads"],
                optimizer_threads=uopt["optimizer_threads"],
                cpu_optimizer_backend=uopt["cpu_optimizer_backend"],
                clip_audit_mode=uopt["clip_audit_mode"],
                compute_copy_audit_mode=uopt["compute_copy_audit_mode"],
                reuse_grad_cast_buffer=uopt["reuse_grad_cast_buffer"],
            )
        super().__init__(dataset, evidence, **kwargs)
        self.scale_checks = 0
        self.clip_audit_passed = False
        self.clip_contract_verified = False
        self.clip_audit_mode = None
        self.clip_full_audit_performed = False

    def response_logp(self, model, ids, n):
        logits = model(input_ids=ids, use_cache=False, logits_to_keep=n+1).logits[0, :-1]
        return TokenLogProbs.apply(logits, ids[0, -n:], sampling_temperature(self.evidence.plan))

    def after_old_logp_frozen(self):
        save(self.evidence.out / f"old-logp-frozen-rank{dist.get_rank()}.json",
             dict(optimizer_step=self.state.global_step, source="rollout" if self.rollout_correction["bypass_mode"] else "actor",
                  responses=len(self.old_hashes), hashes=self.old_hashes))

    def record_scale(self, record):
        self.scale_checks += 1
        self.evidence.event('backward_loss_scale', **record)

    def before_forward(self, inputs):
        if inputs["policy_version"] is not None:
            assert inputs["policy_version"] == f"v{self.evidence.start_step}"
        self.evidence.event("actor_forward_start", uid=inputs["uid"])
        tb = getattr(self, "train_breakdown", None)
        if tb is not None:
            n = inputs["response_length"]
            tb.begin_forward(
                uid=inputs["uid"],
                optimizer_step=int(self.state.global_step),
                ppo_epoch=inputs["ppo_epoch"],
                minibatch=inputs["minibatch"],
                prompt_tokens=int(inputs["input_ids"].shape[1] - n),
                response_tokens=int(n),
            )

    def after_forward(self):
        tb = getattr(self, "train_breakdown", None)
        if tb is not None:
            tb.end_forward()

    def before_backward(self, inputs, loss, current, old, mask):
        uid, current = inputs["uid"], current.detach()
        delta = (current - old)[mask]
        if delta.numel():
            clip = clip_options(self.evidence.plan)
            ratio = delta.clamp(-20, 20).exp()
            advantage = inputs["advantage"]
            plain = -advantage * ratio
            clipped = -advantage * ratio.clamp(1 - clip["clip_low"], 1 + clip["clip_high"])
            self.evidence.event("ppo_ratio", uid=uid, optimizer_step=self.state.global_step,
                ppo_epoch=inputs["ppo_epoch"], minibatch=inputs["minibatch"],
                tokens=delta.numel(), ratio_mean=ratio.mean().item(), ratio_min=ratio.min().item(),
                ratio_max=ratio.max().item(), nonunit_tokens=int((ratio != 1).sum()),
                clip_fraction=(clipped > plain).float().mean().item(),
                approx_kl=-delta.mean().item())
        watch_loss_scale(loss, self.current_gradient_accumulation_steps, self.record_scale)
        self.evidence.event("backward_start", uid=uid, loss=loss.detach().item(), optimizer_step=self.state.global_step,
                            old_new_max=(current - old).abs().max().item())
        tb = getattr(self, "train_breakdown", None)
        if tb is not None:
            tb.begin_backward()

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)
        tb = getattr(self, "train_breakdown", None)
        if tb is not None:
            tb.end_backward_and_record(
                self.evidence.out / f"train-breakdown-rank{self.evidence.rank}.jsonl",
                rank=self.evidence.rank,
                microbatch=len(self.seen),
            )
        return loss

    def on_gradient_accumulation(self, snapshot):
        self.evidence.event("gpu_gradient_accumulation", **snapshot)

    def _clip_grad_norm(self, model):
        # Synchronous audit before native clipping, not the post-clip callback.
        outer_t0 = time.perf_counter_ns()
        outer_c0 = time.process_time_ns()
        sync_t0 = time.perf_counter_ns()
        torch.cuda.synchronize()
        sync_ns = time.perf_counter_ns() - sync_t0

        uopt = self.evidence.plan["actor"]["update_optimization"]
        clip_impl = uopt.get("clip_impl", "joint_sumsq")
        clip_mode = uopt["clip_audit_mode"]
        sample_elems = uopt["audit_sample_elements"]
        owned = self.evidence.cpu_parameters
        clip_threads = uopt["clip_threads"] if owned else None

        struct_t0 = time.perf_counter_ns()
        names = {id(p): n for n, p in model.named_parameters()}
        names.update({id(p): n for n, p in owned})
        parameters = [(names.get(id(p), f'optimizer-{i}-{j}'), p)
                      for i, g in enumerate(self.optimizer.param_groups) for j, p in enumerate(g['params'])]
        struct_ns = time.perf_counter_ns() - struct_t0

        snap_ns = 0
        coll_ns = 0
        native_ns = 0
        post_ns = 0
        native_cpu_ns = 0
        with cpu_intraop_threads(clip_threads) as thread_info:
            snap_t0 = time.perf_counter_ns()
            local_sum, rows = gradient_snapshot(
                parameters, {id(p) for _, p in owned}, dist.get_rank(),
                mode=clip_mode, sample_elements=sample_elems,
            )
            snap_ns = time.perf_counter_ns() - snap_t0

            expected_norm = None
            if clip_mode == "full":
                coll_t0 = time.perf_counter_ns()
                total = torch.tensor(local_sum, dtype=torch.float64, device=torch.cuda.current_device())
                dist.all_reduce(total)
                expected_norm = total.sqrt().item()
                coll_ns = time.perf_counter_ns() - coll_t0

            cuda_avail = torch.cuda.is_available()
            gpu_alloc_before = torch.cuda.memory_allocated() if cuda_avail else None
            gpu_resv_before = torch.cuda.memory_reserved() if cuda_avail else None
            gpu_max_alloc_before = torch.cuda.max_memory_allocated() if cuda_avail else None
            gpu_max_resv_before = torch.cuda.max_memory_reserved() if cuda_avail else None
            nat_t0 = time.perf_counter_ns()
            nat_c0 = time.process_time_ns()
            value, joint_meta = self.clip_gradients(model)
            native_ns = time.perf_counter_ns() - nat_t0
            native_cpu_ns = time.process_time_ns() - nat_c0
            gpu_alloc_after = torch.cuda.memory_allocated() if cuda_avail else None
            gpu_resv_after = torch.cuda.memory_reserved() if cuda_avail else None
            gpu_max_alloc_after = torch.cuda.max_memory_allocated() if cuda_avail else None
            gpu_max_resv_after = torch.cuda.max_memory_reserved() if cuda_avail else None

            self.record_grad_norm(value)

            post_t0 = time.perf_counter_ns()
            if clip_mode == "full":
                proof = verify_clip(rows, expected_norm, self.grad_norm, self.args.max_grad_norm)
            else:
                proof = verify_clip_sampled(rows, self.grad_norm, self.args.max_grad_norm)
            proof["clip_threads_active"] = thread_info["active_threads"]
            proof["clip_impl"] = clip_impl
            if joint_meta is not None:
                proof["fallback_tensors"] = joint_meta["fallback_tensors"]
                if joint_meta["fallback_tensors"]:
                    proof["fallback_tensor_details"] = joint_meta["fallback_tensor_details"]
                proof["cpu_bf16_sumsq_tensors"] = joint_meta["cpu_bf16_sumsq_tensors"]
                proof["gpu_tensors_counted"] = joint_meta["gpu_tensors_counted"]
                proof["gpu_replicated_skipped"] = joint_meta["gpu_replicated_skipped"]
            else:
                proof["fallback_tensors"] = 0
            save(self.evidence.out / f'joint-clip-rank{dist.get_rank()}.json', proof)
            post_ns = time.perf_counter_ns() - post_t0

        self.clip_audit_mode = clip_mode
        self.clip_full_audit_performed = (clip_mode == "full")
        self.clip_contract_verified = True
        self.clip_audit_passed = (clip_mode == "full")

        outer_ns = time.perf_counter_ns() - outer_t0
        outer_cpu_ns = time.process_time_ns() - outer_c0
        up = getattr(self, "update_profiler", None)
        if up is not None:
            up.set_duration("clip_outer", outer_ns, outer_cpu_ns)
            up.set_duration("clip_sync", sync_ns)
            up.set_duration("clip_structure_check", struct_ns)
            up.set_duration("clip_audit_snapshot", snap_ns)
            up.set_duration("clip_audit_collective", coll_ns)
            up.set_duration("clip_native", native_ns, native_cpu_ns)
            up.set_duration("clip_postcheck", post_ns)
            up.meta["clip_threads_active"] = thread_info["active_threads"]
            up.meta["clip_threads_previous"] = thread_info["previous_threads"]
            up.meta["clip_impl"] = clip_impl
            up.meta["clip_fallback_tensors"] = joint_meta["fallback_tensors"] if joint_meta is not None else 0
            if cuda_avail:
                up.meta["clip_gpu_allocated_before"] = gpu_alloc_before
                up.meta["clip_gpu_allocated_after"] = gpu_alloc_after
                up.meta["clip_gpu_reserved_before"] = gpu_resv_before
                up.meta["clip_gpu_reserved_after"] = gpu_resv_after
                up.meta["clip_gpu_max_allocated_before"] = gpu_max_alloc_before
                up.meta["clip_gpu_max_allocated_after"] = gpu_max_alloc_after
                up.meta["clip_gpu_max_reserved_before"] = gpu_max_resv_before
                up.meta["clip_gpu_max_reserved_after"] = gpu_max_resv_after
        return value


def main(config_path, batch_dir, folder, restore_from=None, resume_training=False,
         validation=False, save_model_only=False, resident_rounds=None):
    if resume_training and not (restore_from / "kt_optimizer.index.json").is_file():
        raise ValueError(f"Training resume requires a full KT checkpoint: {restore_from}")
    plan = load_plan(config_path)
    if validation:
        validation_root = folder.parent.parent if resident_rounds else folder.parent
        assert validation_root.name.startswith('validation-fixed-') and not resume_training
    elif plan["runtime"]["require_precision_gate"]:
        from ktrl.trainer.precision_gate import verify
        verify(config_path)
    rank = init_distributed(plan)
    evidence = first_round(Evidence, plan, batch_dir, folder, restore_from, resume_training, resident_rounds)
    validate_loss_math(torch.device("cuda", rank))
    args = training_arguments(evidence, restore_from)
    model, router_cleanup, allocator_proof = load_model(plan, restore_from)
    save(folder / f"router-cleanup-rank{rank}.json", router_cleanup)
    if allocator_proof is not None:
        save(folder / f"packed-allocator-init-rank{rank}.json", allocator_proof)
        evidence.event("packed_allocator_verified", expected_mode=packed_page_mode(plan),
                       **{key: allocator_proof[key] for key in ("layers", "total_logical_bytes", "total_mapped_bytes")})
    evidence.event("loaded", wrappers=len(model._kt_wrappers))
    trainer = build_trainer(GRPOTrainer, evidence, model, args, save_model_only)
    if restore_from and not resume_training:
        from .restore import restore_only
        restore_only(trainer, evidence, restore_from)
        dist.destroy_process_group()
        return
    trainer.train(resume_from_checkpoint=str(restore_from) if resume_training else None)
    if not resident_rounds:
        evidence.finish_round(trainer.model, model_only=save_model_only)
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("config","batch-dir","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--restore-from",type=Path)
    parser.add_argument("--resume-training",action='store_true')
    parser.add_argument("--save-model-only", action="store_true")
    parser.add_argument("--resident-rounds", type=int)
    parser.add_argument('--validation-run',action='store_true',help='Only an isolated validation-fixed-* directory; never an online round')
    opts=parser.parse_args()
    if opts.resume_training and opts.restore_from is None:
        parser.error('--resume-training requires --restore-from')
    if opts.resident_rounds is not None and opts.resident_rounds < 1:
        parser.error("--resident-rounds must be positive")
    if opts.resident_rounds and opts.restore_from and not opts.resume_training:
        parser.error("Resident resume requires --resume-training")
    main(opts.config,opts.batch_dir,opts.out,opts.restore_from,opts.resume_training,
         opts.validation_run,opts.save_model_only,opts.resident_rounds)
