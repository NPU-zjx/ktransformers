"""Replay one full-model GRPO update through the native KT Transformers Trainer."""

import argparse
import hashlib
import json
import os
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import Dataset, SequentialSampler
from ktrl.trainer.ppo_schedule import schedule
import transformers
from transformers import Trainer, TrainerCallback, TrainingArguments
from kt_kernel.sft import get_kt_named_trainable_params, get_kt_rank_local_parameter_names
from kt_kernel.sft.profiler import collect_kt_sft_profile

from ktrl.configs.recipe import architecture_spec, load_plan
from ktrl.trainer.cpu_thread_scope import cpu_intraop_threads
from ktrl.trainer.grpo import policy_loss_sum, select_old_logp, token_tis_weights
from ktrl.trainer.gradient_audit import watch_loss_scale, gradient_snapshot, verify_clip, verify_clip_sampled
from ktrl.trainer.master_adamw import MasterAdamW
from ktrl.trainer.update_profile import UpdateStepProfiler
from . import checkpoint_context
from .cpu_residency import (
    transition_bf16_compute,
    transition_gradients,
    transition_packed_pool,
    transition_packed_weights,
    verify_packed_weight_allocator,
)
from .bounded_model_save import save_bounded_model
from ktrl.weights.publication_trace import profiled
from ktrl.weights.nonexpert_shm import cleanup_nonexpert_shm
from ktrl.weights.projection_stream import (
    cancel_projection_export,
    export_projection_index,
    get_projection_server_nonce,
    wait_projection_export,
)
from .gradient_accumulation import GradientAccumulationTrainerMixin
from .joint_clip import clip_grad_norm_joint_sumsq, resolve_rank_local_parameters
from .residency import GPUStateParking, release_cuda_gradients, release_unused_router_weights
from .train_breakdown import TrainBreakdownProfiler


def save(path, data):
    temp = path.with_name(path.name + ".tmp")
    payload = json.dumps(data, indent=2, allow_nan=False)
    with temp.open("w", encoding="utf-8") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


class FixedRows(Dataset):
    def __init__(self, folder):
        audit = json.loads((folder / "batch-audit.json").read_text())
        raw = (folder / "fixed-rows.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != audit["fixed_sha256"]:
            raise ValueError("fixed batch changed since the GRPO audit")
        self.rows = json.loads(raw)
        self.valid_tokens = sum(len(r["response"]) for r in self.rows)
        assert self.valid_tokens == audit["valid_response_tokens"]

    def configure(self, plan, round_index=1):
        self.entries = schedule(self.rows, plan["actor"]["minibatch_responses"],
            plan["actor"]["ppo_epochs"], shuffle=plan["actor"]["shuffle"],
            seed=plan["actor"]["data_loader_seed"] + round_index - 1)

    def __len__(self):
        return len(self.entries) if hasattr(self, "entries") else len(self.rows)

    def __getitem__(self, index):
        if not hasattr(self, "entries"):
            return self.rows[index]
        i, epoch, mini, tokens = self.entries[index]
        return dict(self.rows[i], ppo_epoch=epoch, minibatch=mini, loss_tokens=tokens)


def collate(rows):
    row, = rows
    return {"input_ids": torch.tensor([row["prompt"] + row["response"]]),
            "advantage": torch.tensor(row["advantage"], dtype=torch.float32),
            "response_length": len(row["response"]), "uid": row["uid"],
            "rollout_logprobs": torch.tensor(row.get('rollout_logprobs',[]),dtype=torch.float32),
            "policy_version": row.get('policy_version'),
            "loss_tokens": row.get("loss_tokens"), "ppo_epoch": row.get("ppo_epoch"),
            "minibatch": row.get("minibatch")}


class TokenLogProbs(torch.autograd.Function):
    """Categorical log probabilities with bounded FP32 softmax workspace."""

    @staticmethod
    def forward(ctx, logits, labels):
        ctx.save_for_backward(logits, labels)
        result = torch.empty(labels.shape, device=logits.device, dtype=torch.float32)
        for start in range(0, labels.numel(), 128):
            part = slice(start, start + 128)
            block = logits[part].float()
            result[part] = block.gather(1, labels[part, None]).squeeze(1) - block.logsumexp(-1)
        return result

    @staticmethod
    def backward(ctx, derivative):
        logits, labels = ctx.saved_tensors
        grad = torch.empty_like(logits)
        for start in range(0, labels.numel(), 128):
            part = slice(start, start + 128)
            block = -logits[part].float().softmax(-1)
            # d log p(label) / d logits = one_hot(label) - softmax(logits).
            block.scatter_add_(1, labels[part, None], torch.ones_like(derivative[part, None]))
            grad[part].copy_(block * derivative[part, None])
        return grad, None


def local_tensor(tensor):
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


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


class Evidence(TrainerCallback):
    def __init__(self, folder, dataset, start_step=0):
        self.out, self.data = folder, dataset
        self.start_step, self.target_step = start_step, start_step+1
        self.rank = dist.get_rank()
        self.trainer = None
        self.samples = []
        self.probe_before = None
        self.resident_rounds = None
        self._last_released_step = start_step

    def event(self, phase, **fields):
        item = dict(phase=phase, rank=self.rank, time_unix_ns=time.time_ns(), monotonic_ns=time.monotonic_ns(),
                    allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(), **fields)
        with (self.out / f"events-rank{self.rank}.jsonl").open("a") as f:
            f.write(json.dumps(item, allow_nan=False) + "\n")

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
        assert trainer.is_kt_enabled and trainer.accelerator.is_fsdp2 and trainer.accelerator.gradient_accumulation_steps == 1
        owned = list(get_kt_named_trainable_params(model))
        storage_mode = self.plan["actor"]["kt_config"].get("kt_full_weight_storage", "legacy")
        expected_cpu_ndim = 1 if storage_mode == "packed" else 3
        cpu = [(n, p) for n, p in owned if p.device.type == "cpu" and p.ndim == expected_cpu_ndim]
        self.cpu_parameters = cpu
        assert state.global_step == self.start_step
        if self.start_step:
            assert trainer.lr_scheduler.last_epoch == self.start_step // self.plan["actor"]["optimizer_steps_per_rollout"]
            assert optimizer.state, 'Resume must restore nonempty Adam state'
            for record in optimizer.state.values():
                if 'step' in record:
                    assert int(record['step']) == self.start_step
            previous = self.previous_round if self.resident_rounds else self.resume_checkpoint.parent.parent
            records = json.loads((previous/f'update-rank{self.rank}.json').read_text())
            named = dict(model.named_parameters())
            named.update(owned)
            checked = 0
            for record in records:
                parameter = named[record['name']]
                slots = optimizer.state[parameter]
                assert int(slots['step']) == self.start_step
                for point in record['examples']:
                    i = point['local_flat_index']
                    assert local_tensor(parameter).detach().reshape(-1)[i].item() == point['after']
                    for key in ('exp_avg','exp_avg_sq')+ (('master',) if 'master' in point else ()):
                        assert local_tensor(slots[key]).reshape(-1)[i].item() == point[key]
                    checked += 1
            assert checked > 0
            save(self.out/f'resume-rank{self.rank}.json',dict(checkpoint=str(self.resume_checkpoint),
                restored_step=self.start_step,scheduler_epoch=trainer.lr_scheduler.last_epoch,
                exact_parameter_and_moment_positions=checked,verified_before_backward=True,
                resident=bool(self.resident_rounds),pid=os.getpid()))
        expert_layers = len(model._kt_wrappers)
        assert expert_layers and len(cpu) == (3 * expert_layers if self.rank == 0 else 0), (self.rank, len(cpu))
        shards = [(n, p) for n, p in model.named_parameters() if hasattr(p, "to_local")]
        assert all(p.dtype == getattr(torch, self.plan['actor']['gpu_shard_dtype']) for _, p in shards if p.requires_grad)
        policy=trainer.accelerator.state.fsdp_plugin.mixed_precision_policy
        expected_reduce = getattr(torch, self.plan['actor']['mixed_precision_policy']['reduce_dtype'])
        assert policy.param_dtype==torch.bfloat16 and policy.reduce_dtype==expected_reduce
        assert shards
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
        self.trainer.scale_checks = 0
        self.trainer.clip_audit_passed = False
        self.trainer.clip_contract_verified = False
        self.trainer.clip_audit_mode = None
        self.trainer.clip_full_audit_performed = False
        self.trainer.step_seen = []
        if getattr(self.trainer, "update_profiler", None) is not None:
            self.trainer.update_profiler.reset()
        control.should_save = False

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

    def _handle_post_publication_release(self, model, trainer):
        """Wait for versioned post-publication release signal, close ProjectionServer, retire/noop BF16, and ACK."""
        current_round = self.out.parent
        run_root = current_round.parent
        next_round = run_root / f"round-{self.round_index + 1:02d}"
        release_path = current_round / f"actor-release-compute-v{self.target_step}.json"
        stop_path = run_root / "actor-stop.json"
        ready_path = next_round / "actor-ready.json"
        deadline = time.monotonic() + 21600
        while not release_path.is_file():
            if stop_path.is_file():
                stop_info = json.loads(stop_path.read_text())
                if stop_info.get("step") != self.round_index:
                    raise RuntimeError(
                        f"Controller stop refers to a different Actor step: {stop_info} vs round {self.round_index}"
                    )
                if dist.get_rank() == 0 and getattr(self, "projection_checkpoint", None) is not None:
                    cancel_projection_export(self.projection_checkpoint)
                    cleanup_nonexpert_shm(self.projection_checkpoint)
                self.projection_checkpoint = None
                dist.barrier()
                self.event("actor_stopped_before_release", round_step=self.round_index, stop=stop_info)
                return "stop"
            if ready_path.is_file():
                if dist.get_rank() == 0 and getattr(self, "projection_checkpoint", None) is not None:
                    cancel_projection_export(self.projection_checkpoint)
                    cleanup_nonexpert_shm(self.projection_checkpoint)
                self.projection_checkpoint = None
                raise RuntimeError(
                    f"Protocol violation: {ready_path} arrived before post-publication release {release_path}"
                )
            if time.monotonic() >= deadline:
                if dist.get_rank() == 0 and getattr(self, "projection_checkpoint", None) is not None:
                    cancel_projection_export(self.projection_checkpoint)
                    cleanup_nonexpert_shm(self.projection_checkpoint)
                self.projection_checkpoint = None
                raise TimeoutError(f"Timed out waiting for post-publication release request {release_path}")
            time.sleep(0.05)

        req = json.loads(release_path.read_text())
        all_reqs = [None] * dist.get_world_size()
        dist.all_gather_object(all_reqs, req)
        if any(item != req for item in all_reqs):
            raise RuntimeError(f"Post-publication release request differed across ranks: {all_reqs}")

        expected_action = "retire" if self.plan["actor"]["retire_actor_bf16_compute_copy"] else "noop"
        if (req.get("round_step") != self.round_index
                or req.get("actor_step") != self.target_step
                or req.get("policy_version") != f"v{self.target_step}"
                or req.get("action") != expected_action
                or not isinstance(req.get("publication_nonce"), str) or not req["publication_nonce"]
                or not isinstance(req.get("manifest_sha256"), str) or len(req["manifest_sha256"]) != 64):
            raise RuntimeError(
                f"Invalid post-publication release request for round {self.round_index} / v{self.target_step}: {req}"
            )
        if self.target_step <= self._last_released_step:
            raise RuntimeError(
                f"Duplicate or out-of-order release request for actor_step={self.target_step} "
                f"(last_released={self._last_released_step})"
            )

        proj_error = [None]
        if dist.get_rank() == 0 and getattr(self, "projection_checkpoint", None) is not None:
            try:
                expected_nonce = get_projection_server_nonce(self.projection_checkpoint)
                if expected_nonce is not None and req["publication_nonce"] != expected_nonce:
                    cancel_projection_export(self.projection_checkpoint)
                    cleanup_nonexpert_shm(self.projection_checkpoint)
                    raise RuntimeError(
                        f"Publication nonce mismatch: request={req['publication_nonce']!r} vs "
                        f"server={expected_nonce!r}"
                    )
                wait_projection_export(self.projection_checkpoint)
                cleanup_nonexpert_shm(self.projection_checkpoint)
            except BaseException as exc:
                cancel_projection_export(getattr(self, "projection_checkpoint", None))
                cleanup_nonexpert_shm(getattr(self, "projection_checkpoint", None))
                proj_error[0] = repr(exc)
        # Clear on ALL ranks so Round-2 entry never diverges on dist.barrier() across ranks.
        self.projection_checkpoint = None
        dist.broadcast_object_list(proj_error, src=0)
        if proj_error[0] is not None:
            raise RuntimeError(f"Projection publication close failed before release: {proj_error[0]}")
        dist.barrier()

        if expected_action == "retire":
            storage_mode = self.plan["actor"]["kt_config"].get("kt_full_weight_storage", "legacy")
            if storage_mode == "packed":
                expect_mode = "mmap_slab" if self.plan["actor"]["reclaim_actor_packed_pages"] else "legacy"
                release_result = transition_packed_pool(
                    model, trainer.optimizer, resume=False, expect_mode=expect_mode
                )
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
            self.event(
                "cpu_bf16_compute_release_noop",
                policy_version=req["policy_version"],
                publication_nonce=req["publication_nonce"],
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
        snapshot = self.out / "optimizer-steps" / f"step-{state.global_step}"
        snapshot.mkdir(parents=True, exist_ok=True)
        import shutil
        for name in ("update", "preoptimizer", "joint-clip"):
            shutil.copyfile(self.out / f"{name}-rank{self.rank}.json",
                            snapshot / f"{name}-rank{self.rank}.json")
        self.event("optimizer_step_verified", optimizer_step=state.global_step,
                   rollout_round=self.round_index)
        released = release_cuda_gradients(self.trainer.optimizer)
        self.event("cuda_gradients_released", bytes=released, optimizer_step=state.global_step)
        control.should_save = False
        if state.global_step < self.target_step:
            return control
        if self.resident_rounds:
            trainer = self.trainer
            control.should_save = False
            trainer.args.output_dir = str(self.out / "trainer")
            full = bool(self.plan["save_freq"] and self.round_index % self.plan["save_freq"] == 0)
            trainer.args.save_only_model = not full
            checks_complete = False
            if self.plan['actor']['retire_cpu_gradients_during_rollout']:
                self.check_postforward(model)
                self.check_update_direction(model)
                checks_complete = True
                retired = transition_gradients(model, resume=False)
                self.event('cpu_gradients_retired', **retired)
            trainer._save_checkpoint(model, None)
            finish_round(trainer, self, model, model_only=not full, synchronize=True,
                         checks_complete=checks_complete)
            release_outcome = self._handle_post_publication_release(model, trainer)
            if release_outcome == "stop" or self.round_index == self.resident_rounds:
                control.should_training_stop = True
                return control
            self.previous_round = self.out
            run_root = self.out.parent.parent
            next_round = run_root / f"round-{self.round_index + 1:02d}"
            deadline = time.monotonic() + 21600
            while not (next_round / "actor-ready.json").is_file():
                stop = run_root / "actor-stop.json"
                if stop.is_file():
                    if json.loads(stop.read_text())["step"] != self.round_index:
                        raise RuntimeError("Controller stop refers to a different Actor step")
                    if dist.get_rank() == 0 and getattr(self, "projection_checkpoint", None) is not None:
                        cancel_projection_export(self.projection_checkpoint)
                    cleanup_nonexpert_shm(self.projection_checkpoint)
                    self.projection_checkpoint = None
                    dist.barrier()
                    control.should_training_stop = True
                    return control
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"No training batch released for {next_round}")
                time.sleep(0.2)
            if json.loads((next_round / "actor-ready.json").read_text())["step"] != self.round_index + 1:
                raise RuntimeError(f"Controller released the wrong Actor step: {next_round}")
            if getattr(self, 'projection_checkpoint', None) is not None:
                if dist.get_rank() == 0:
                    wait_projection_export(self.projection_checkpoint)
                cleanup_nonexpert_shm(self.projection_checkpoint)
                dist.barrier()
                self.projection_checkpoint = None
            if trainer.rollout_state_parking.parked:
                restored = trainer.rollout_state_parking.restore()
                save(next_round/f"actor-restored-rank{self.rank}.json", restored)
            storage_mode = self.plan['actor']['kt_config'].get('kt_full_weight_storage', 'legacy')
            if storage_mode == 'packed':
                if self.plan['actor']['retire_actor_bf16_compute_copy']:
                    expect_mode = "mmap_slab" if self.plan['actor']['reclaim_actor_packed_pages'] else "legacy"
                    restore_audit = self.plan['actor'].get('update_optimization', {}).get('compute_copy_audit_mode', 'full')
                    restored_pool = transition_packed_pool(
                        model,
                        trainer.optimizer,
                        resume=True,
                        expect_mode=expect_mode,
                        threads=self.plan['actor']['bf16_restore_threads'],
                        audit_mode=restore_audit,
                    )
                    save(next_round / f"actor-bf16-restored-rank{self.rank}.json", restored_pool)
                    save(next_round / f"actor-packed-restored-rank{self.rank}.json", restored_pool)
                    self.event('cpu_bf16_compute_restored', **restored_pool)
                    self.event(
                        'cpu_packed_restored',
                        next_round=str(next_round),
                        layers=restored_pool['layers'],
                        logical_bytes=restored_pool['logical_bytes'],
                        mapped_bytes=restored_pool['mapped_bytes'],
                        seconds=restored_pool['seconds'],
                    )
            else:
                if self.plan['actor']['retire_actor_bf16_compute_copy']:
                    restored_bf16 = transition_bf16_compute(
                        model,
                        trainer.optimizer,
                        resume=True,
                        threads=self.plan['actor']['bf16_restore_threads'],
                    )
                    save(next_round / f"actor-bf16-restored-rank{self.rank}.json", restored_bf16)
                    self.event('cpu_bf16_compute_restored', **restored_bf16)
                if self.plan['actor']['exclusive_cpu_packed_weights']:
                    expect_mode = "mmap_slab" if self.plan['actor']['reclaim_actor_packed_pages'] else "legacy"
                    restored_packed = transition_packed_weights(model, resume=True, expect_mode=expect_mode)
                    save(next_round / f"actor-packed-restored-rank{self.rank}.json", restored_packed)
                    self.event(
                        'cpu_packed_restored',
                        next_round=str(next_round),
                        layers=restored_packed['layers'],
                        logical_bytes=restored_packed['logical_bytes'],
                        mapped_bytes=restored_packed['mapped_bytes'],
                        seconds=restored_packed['seconds'],
                    )
            if self.plan['actor']['retire_cpu_gradients_during_rollout']:
                restored_cpu = transition_gradients(model, resume=True)
                self.event('cpu_gradients_restored', **restored_cpu)
            dataset = FixedRows(next_round / "batch")
            validate_rows(dataset, self.plan)
            self.round_index += 1
            self.data.rows, self.data.valid_tokens = dataset.rows, dataset.valid_tokens
            self.data.configure(self.plan, self.round_index)
            self.out = next_round / "actor"
            (self.out / "old_logp").mkdir(exist_ok=True)
            self.start_step, self.target_step = state.global_step, state.global_step + self.plan["actor"]["optimizer_steps_per_rollout"]
            trainer.seen.clear()
            trainer.scale_checks = 0
            trainer.clip_audit_passed = False
            self.on_train_begin(args, state, control, model, trainer.optimizer)
            return control
        control.should_training_stop = True
        control.should_save = True
        return control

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
        lookup={r['uid']:r for r in self.data.rows}
        correction = self.trainer.rollout_correction
        bypass = correction["bypass_mode"]
        records=[]
        with torch.no_grad():
            for row in self.data.rows[self.rank::dist.get_world_size()]:
                uid=row['uid'];n=len(row['response'])
                ids=torch.tensor([row['prompt']+row['response']],device=torch.cuda.current_device())
                logits=model(input_ids=ids,use_cache=False,logits_to_keep=n+1).logits[0,:-1]
                new=TokenLogProbs.apply(logits,ids[0,-n:]).float().cpu()
                old=torch.load(self.out/'old_logp'/f'{uid}.pt',weights_only=True)
                before = (torch.load(self.out/'old_logp'/f'{uid}.actor-before.pt',weights_only=True)
                          if bypass else old)
                delta=(new-before).double()
                assert torch.isfinite(delta).all()
                proxy_delta = delta
                if correction["rollout_is"] == "token":
                    sampling = torch.tensor(row["rollout_logprobs"], dtype=torch.float32)
                    proxy_delta = delta * token_tis_weights(old, sampling, correction["rollout_is_threshold"])
                record = dict(uid=uid,advantage=row['advantage'],tokens=n,
                    mean_delta=delta.mean().item(),mean_absolute_delta=delta.abs().mean().item(),
                    weighted_delta_sum=(proxy_delta*row['advantage']).sum().item())
                if bypass:
                    mask = torch.ones_like(old, dtype=torch.bool)
                    advantage = torch.tensor(row["advantage"])
                    record["surrogate_loss_drop"] = (
                        policy_loss_sum(before, old, advantage, mask) -
                        policy_loss_sum(new, old, advantage, mask)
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
                surrogate_loss_drop=surrogate_drop, old_logp_source="rollout" if bypass else "actor",
                note='Zero-advantage samples can change through shared parameters; per-answer signs are diagnostics, not universal guarantees'))
        # A nonlinear multi-update policy need not improve this first-order proxy.
        # Record it as a diagnostic, never reject a valid optimizer step on its sign.
        self.event('update_direction_verified',weighted_delta_sum=total,surrogate_loss_drop=surrogate_drop)


class GRPOTrainer(GradientAccumulationTrainerMixin, Trainer):
    @profiled('actor_checkpoint_export')
    def _save_checkpoint(self, model, trial):
        started = time.monotonic()
        for layer in getattr(model, '_kt_wrappers', ()):
            backend = getattr(layer, 'wrapper', None)
            if backend is not None and getattr(backend, '_bf16_compute_retired', False):
                raise RuntimeError('Refusing checkpoint save while Actor CPU BF16 compute copy is retired')
        if self.evidence.plan['actor']['stream_cpu_expert_publication'] and self.args.save_only_model:
            # KTRL-owned model-only protocol at this application's existing save
            # extension point. Full persistent saves retain the original path.
            if self.evidence.plan['model']['architecture'] != 'Qwen3MoeForCausalLM':
                raise RuntimeError('M4 BF16 wire dtype is verified for Qwen3MoeForCausalLM only')
            checkpoint = Path(self.args.output_dir) / f'checkpoint-{self.state.global_step}'
            error = [None]
            pub_cfg = self.evidence.plan['actor']['publication']
            pub_mode = pub_cfg.get('mode', 'audit')
            ne_transport = pub_cfg.get('nonexpert_transport', 'disk')
            if dist.get_rank() == 0:
                try:
                    export_projection_index(
                        model._kt_wrappers, checkpoint, self.state.global_step,
                        producer_hash_workers=pub_cfg['producer_hash_workers'],
                        mode=pub_mode,
                    )
                except Exception as exc:
                    error[0] = repr(exc)
            dist.broadcast_object_list(error, src=0)
            if error[0]:
                raise RuntimeError('Cannot create expert projection owner: ' + error[0])
            saved = save_bounded_model(model, checkpoint, wire_bf16=True, transport=ne_transport)
            if dist.get_rank() == 0:
                self.state.save_to_json(str(checkpoint/'trainer_state.json'))
                model.config.save_pretrained(str(checkpoint))
                save(self.evidence.out/'bounded-model-save.json', saved)
            dist.barrier()
            self.evidence.projection_checkpoint = checkpoint
        else:
            super()._save_checkpoint(model, trial)
        self.evidence.event("checkpoint_saved", seconds=time.monotonic() - started,
                            model_only=self.args.save_only_model)

    def create_scheduler(self, num_training_steps, optimizer=None):
        if self.lr_scheduler is None:
            from ktrl.trainer.ppo_scheduler import RolloutScheduler
            self.lr_scheduler = RolloutScheduler(optimizer or self.optimizer,
                self.evidence.plan["actor"]["optimizer_steps_per_rollout"])
        return self.lr_scheduler

    def create_optimizer(self,model=None):
        if self.optimizer is None:
            uopt = self.evidence.plan["actor"]["update_optimization"]
            precision = self.evidence.plan['actor']['precision']
            self.optimizer_cls_and_kwargs=(MasterAdamW,dict(lr=self.args.learning_rate,
                betas=(self.args.adam_beta1,self.args.adam_beta2),eps=self.args.adam_epsilon,
                cpu_parameters=getattr(self,'_kt_rank_local_optimizer_parameters',()),
                gpu_keep_fp32_master=precision['gpu']['keep_fp32_master'],
                cpu_keep_fp32_master=precision['cpu_expert']['keep_fp32_master'],
                gpu_adam_state_dtype=getattr(torch, precision['gpu']['adam_state_dtype']),
                cpu_adam_state_dtype=getattr(torch, precision['cpu_expert']['adam_state_dtype']),
                cpu_threads=uopt["optimizer_threads"],
                cpu_optimizer_backend=uopt["cpu_optimizer_backend"],
                compute_copy_audit_mode=uopt["compute_copy_audit_mode"],
                audit_sample_elements=uopt["audit_sample_elements"],
                reuse_grad_cast_buffer=uopt["reuse_grad_cast_buffer"],
                update_profiler=getattr(self, "update_profiler", None)))
        return super().create_optimizer(model)

    def __init__(self, dataset, evidence, *, rollout_correction, **kwargs):
        self.evidence, self.seen = evidence, []
        self.rollout_correction = rollout_correction
        uopt = evidence.plan["actor"]["update_optimization"]
        self.update_profiler = (
            UpdateStepProfiler(
                rank=evidence.rank,
                clip_threads=uopt["clip_threads"],
                optimizer_threads=uopt["optimizer_threads"],
                cpu_optimizer_backend=uopt["cpu_optimizer_backend"],
                clip_audit_mode=uopt["clip_audit_mode"],
                compute_copy_audit_mode=uopt["compute_copy_audit_mode"],
                reuse_grad_cast_buffer=uopt["reuse_grad_cast_buffer"],
            )
            if uopt["profile_update"]
            else None
        )
        super().__init__(train_dataset=dataset, callbacks=[evidence], **kwargs)
        self.gradient_accumulation_dtype = evidence.plan['actor']['gradient_accumulation_dtype']
        self.model_accepts_loss_kwargs = False
        self.grad_norm = None
        self.scale_checks = 0
        self.clip_audit_passed = False
        self.clip_contract_verified = False
        self.clip_audit_mode = None
        self.clip_full_audit_performed = False

    def _get_train_sampler(self, train_dataset=None):
        # One shared global schedule, sharded by native Accelerate across ranks.
        return SequentialSampler(train_dataset if train_dataset is not None else self.train_dataset)

    def freeze_old_logp(self, model):
        """Compute every trajectory at the same pre-update policy, once per rollout."""
        folder = self.evidence.out / "old_logp"
        self.old_hashes = {}
        model.eval()
        with torch.no_grad():
            for row in self.train_dataset.rows[dist.get_rank()::dist.get_world_size()]:
                uid = row["uid"]
                n = len(row["response"])
                ids = torch.tensor([row["prompt"] + row["response"]], device=torch.cuda.current_device())
                logits = model(input_ids=ids, use_cache=False, logits_to_keep=n+1).logits[0,:-1]
                actor_old = TokenLogProbs.apply(logits, ids[0,-n:]).detach()
                old = select_old_logp(bypass_mode=self.rollout_correction["bypass_mode"],
                    rollout_logp=torch.tensor(row.get("rollout_logprobs", []), device=ids.device),
                    targets=ids[0,-n:], recompute=lambda: actor_old)
                torch.save(old.cpu(), folder / f"{uid}.pt")
                if self.rollout_correction["bypass_mode"]:
                    torch.save(actor_old.cpu(), folder / f"{uid}.actor-before.pt")
                sampling = torch.tensor(row.get("rollout_logprobs", []), device=ids.device)
                if sampling.numel():
                    delta = actor_old - sampling
                    self.evidence.event("actor_rollout_logprob_difference", uid=uid,
                        mean_abs=delta.abs().mean().item(), max_abs=delta.abs().max().item())
                del logits, ids, actor_old, old
        model.train()
        dist.barrier()
        for row in self.train_dataset.rows:
            path = folder / f'{row["uid"]}.pt'
            self.old_hashes[row["uid"]] = hashlib.sha256(path.read_bytes()).hexdigest()
        save(self.evidence.out / f"old-logp-frozen-rank{dist.get_rank()}.json",
             dict(optimizer_step=self.state.global_step, source="rollout" if self.rollout_correction["bypass_mode"] else "actor",
                  responses=len(self.old_hashes), hashes=self.old_hashes))
        self.evidence.event("old_logp_batch_frozen", optimizer_step=self.state.global_step,
                            responses=len(self.old_hashes))

    def record_scale(self, record):
        self.scale_checks += 1
        self.evidence.event('backward_loss_scale', **record)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        uid, ids = inputs["uid"], inputs["input_ids"]
        if uid in self.step_seen:
            raise RuntimeError("Duplicate response inside a PPO minibatch")
        assert self.evidence.start_step <= self.state.global_step < self.evidence.target_step
        if inputs["policy_version"] is not None:
            assert inputs["policy_version"] == f"v{self.evidence.start_step}"
        n = inputs["response_length"]
        targets = ids[0,-n:]
        old_path = self.evidence.out / "old_logp" / f"{uid}.pt"
        if hashlib.sha256(old_path.read_bytes()).hexdigest() != self.old_hashes[uid]:
            raise RuntimeError("Frozen old logp changed during PPO updates")
        old = torch.load(old_path, weights_only=True).to(ids.device).detach()
        sampling = inputs["rollout_logprobs"]
        def token_logp():
            logits = model(input_ids=ids, use_cache=False, logits_to_keep=n+1).logits[0,:-1]
            return TokenLogProbs.apply(logits, targets)
        weights = None
        if self.rollout_correction["rollout_is"] == "token":
            threshold = self.rollout_correction["rollout_is_threshold"]
            weights = token_tis_weights(old, sampling, threshold)
            self.evidence.event("rollout_token_tis", uid=uid, threshold=threshold,
                                mean_weight=weights.mean().item(), max_weight=weights.max().item())
        tb = getattr(self, "train_breakdown", None)
        self.evidence.event("actor_forward_start", uid=uid)
        if tb is not None:
            tb.begin_forward(
                uid=uid,
                optimizer_step=int(self.state.global_step),
                ppo_epoch=inputs["ppo_epoch"],
                minibatch=inputs["minibatch"],
                prompt_tokens=int(ids.shape[1] - n),
                response_tokens=int(n),
            )
        current = token_logp()
        if tb is not None:
            tb.end_forward()
        assert torch.isfinite(current).all()
        ratio = (current.detach() - old).exp()
        advantage = inputs["advantage"]
        plain = -advantage * ratio
        clipped = -advantage * ratio.clamp(0.8, 1.28)
        self.evidence.event("ppo_ratio", uid=uid, optimizer_step=self.state.global_step,
            ppo_epoch=inputs["ppo_epoch"], minibatch=inputs["minibatch"],
            tokens=n, ratio_mean=ratio.mean().item(), ratio_min=ratio.min().item(),
            ratio_max=ratio.max().item(), nonunit_tokens=int((ratio != 1).sum()),
            clip_fraction=(clipped > plain).float().mean().item(),
            approx_kl=(old-current.detach()).mean().item())
        # Trainer divides by GAS; FSDP and KT divide by world size once.
        numerator = policy_loss_sum(current, old, inputs["advantage"], torch.ones_like(targets,dtype=torch.bool),
                                    rollout_is_weights=weights)
        loss = numerator * dist.get_world_size() * self.current_gradient_accumulation_steps / inputs["loss_tokens"]
        watch_loss_scale(loss,self.current_gradient_accumulation_steps,self.record_scale)
        self.seen.append(uid)
        self.step_seen.append(uid)
        self.evidence.event("backward_start", uid=uid, loss=loss.detach().item(), optimizer_step=self.state.global_step, old_new_max=(current.detach()-old).abs().max().item())
        if tb is not None:
            tb.begin_backward()
        return loss

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)
        torch.cuda.synchronize()
        self.evidence.event("backward_complete", uid=inputs["uid"], microbatch=len(self.seen))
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
            joint_meta = None
            if clip_impl == "joint_sumsq":
                rank_local_parameters = resolve_rank_local_parameters(self, owned)
                collective_device = (
                    self.accelerator._fsdp2_grad_clip_collective_device(self.accelerator.device)
                    if self.accelerator.is_fsdp2
                    else self.accelerator.device
                )
                value, joint_meta = clip_grad_norm_joint_sumsq(
                    model.parameters(),
                    self.args.max_grad_norm,
                    rank_local_parameters=rank_local_parameters,
                    collective_device=collective_device,
                    unscale_gradients=self.accelerator.unscale_gradients,
                )
            else:
                value = super()._clip_grad_norm(model)
            native_ns = time.perf_counter_ns() - nat_t0
            native_cpu_ns = time.process_time_ns() - nat_c0
            gpu_alloc_after = torch.cuda.memory_allocated() if cuda_avail else None
            gpu_resv_after = torch.cuda.memory_reserved() if cuda_avail else None
            gpu_max_alloc_after = torch.cuda.max_memory_allocated() if cuda_avail else None
            gpu_max_resv_after = torch.cuda.max_memory_reserved() if cuda_avail else None

            self.grad_norm = float(value.item())
            if not 0 <= self.grad_norm < float("inf"):
                raise RuntimeError(f"invalid full gradient norm: {self.grad_norm}")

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


def validate_rows(dataset, plan):
    assert len(dataset.rows) == plan["inputs"]["responses_per_update"]
    assert plan["actor"]["minibatch_responses"] // plan["actor"]["world_size"] == plan["gradient_accumulation_steps"]
    for row in dataset.rows:
        assert 0 < len(row["response"]) <= plan["inputs"]["max_response_tokens"]
        assert len(row["prompt"]) + len(row["response"]) <= plan["inputs"]["context_length"]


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
    from ktrl.workers.engine.fsdp.hot_experts import configure_hot_experts
    configure_hot_experts(plan["actor"])
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=75), device_id=torch.device("cuda",rank))
    world = dist.get_world_size()
    if world != plan["actor"]["world_size"]:
        raise ValueError(f"Actor has {world} ranks, expected {plan['actor']['world_size']}")
    dataset = FixedRows(batch_dir)
    validate_rows(dataset, plan)
    start_step = json.loads((restore_from/'trainer_state.json').read_text())['global_step'] if resume_training else 0
    evidence = Evidence(folder, dataset,start_step)
    evidence.resume_checkpoint = restore_from
    evidence.previous_round = restore_from.parent.parent if restore_from else None
    evidence.resident_rounds = resident_rounds
    evidence.resident_smoke = validation and bool(resident_rounds)
    evidence.plan = plan
    evidence.round_index = start_step // plan["actor"]["optimizer_steps_per_rollout"] + 1
    evidence.target_step = start_step + plan["actor"]["optimizer_steps_per_rollout"]
    dataset.configure(plan, evidence.round_index)
    (folder/"old_logp").mkdir(exist_ok=True)
    evidence.event("load_start")
    validate_loss_math(torch.device("cuda", rank))
    kt = dict(plan["actor"]["kt_config"],kt_skip_expert_loading=True,kt_lora_rank=0,
              kt_model_max_length=(plan["inputs"]["context_length"] if resident_rounds
                                   else max(len(r["prompt"])+len(r["response"]) for r in dataset.rows)),
              kt_max_cache_depth=1)
    gpu_recompute = kt["kt_activation_policy"]["gpu"] == "recompute"
    if restore_from:
        kt["kt_expert_checkpoint_path"] = str(restore_from)
    args = TrainingArguments(output_dir=str(folder/"trainer"), per_device_train_batch_size=1,
        gradient_accumulation_steps=plan["gradient_accumulation_steps"], learning_rate=plan["actor"]["learning_rate"],
        weight_decay=0.01,
        adam_beta1=0.9,adam_beta2=0.999,adam_epsilon=1e-8,optim="adamw_torch",max_grad_norm=1.0,
        lr_scheduler_type="constant",max_steps=plan['optimizer_schedule_steps'],logging_steps=1,save_strategy="steps",save_steps=1,report_to="none",
        dataloader_num_workers=0, dataloader_pin_memory=False,remove_unused_columns=False,
        accelerator_config={'gradient_accumulation_kwargs':{'sync_each_batch':True}},
        bf16=True,seed=plan['inputs']['seed'],ignore_data_skip=True,gradient_checkpointing=gpu_recompute,
        gradient_checkpointing_kwargs=(
            {"use_reentrant": False, "context_fn": checkpoint_context} if gpu_recompute else None
        ),
        fsdp="full_shard auto_wrap",fsdp_config={"version":2,"cpu_ram_efficient_loading":True,
           "reshard_after_forward":True,"transformer_layer_cls_to_wrap":architecture_spec(plan["model"]["architecture"])["wrap_classes"]},
        kt_config=kt)
    shard_dtype = getattr(torch, plan['actor']['gpu_shard_dtype'])
    arch_spec = architecture_spec(plan['model']['architecture'])
    auto_model_cls = getattr(transformers, arch_spec['auto_model_cls'])
    model = auto_model_cls.from_pretrained(str(restore_from or plan["model"]["path"]),
                dtype=shard_dtype if restore_from else torch.bfloat16,
                device_map={"":f"cuda:{rank}"},attn_implementation="sdpa",local_files_only=True)
    # LlamaFactory full tuning upcasts registered trainable parameters; native KT
    # owns its BF16 CPU expert buffers separately. Never upcast/migrate those buffers.
    for parameter in model.parameters():
        if parameter.requires_grad and parameter.numel():
            assert parameter.device.type=='cuda'
            parameter.data = parameter.data.to(shard_dtype)
    # A loop variable would otherwise retain the original full lm_head after
    # FSDP2 replaces module parameters with new DTensor Parameters.
    del parameter
    router_cleanup = release_unused_router_weights(model)
    save(folder/f"router-cleanup-rank{dist.get_rank()}.json", router_cleanup)
    if not model._kt_wrappers:
        raise RuntimeError("Actor model has no KT expert layers")
    expect_allocator = "mmap_slab" if plan["actor"]["reclaim_actor_packed_pages"] else "legacy"
    allocator_error = [None]
    allocator_proof = None
    if rank == 0:
        try:
            allocator_proof = verify_packed_weight_allocator(model, expect_mode=expect_allocator)
            save(folder / f"packed-allocator-init-rank{rank}.json", allocator_proof)
        except BaseException as exc:
            allocator_error[0] = repr(exc)
    dist.broadcast_object_list(allocator_error, src=0)
    if allocator_error[0] is not None:
        raise RuntimeError(f"Initial packed weight allocator verification failed: {allocator_error[0]}")
    if allocator_proof is not None:
        evidence.event(
            "packed_allocator_verified",
            expected_mode=expect_allocator,
            layers=allocator_proof["layers"],
            total_logical_bytes=allocator_proof["total_logical_bytes"],
            total_mapped_bytes=allocator_proof["total_mapped_bytes"],
        )
    model.config.use_cache=False
    evidence.event("loaded",wrappers=len(model._kt_wrappers))
    trainer = GRPOTrainer(dataset,evidence,model=model,args=args,data_collator=collate,
                          rollout_correction=plan["rollout_correction"])
    from torch.distributed.fsdp import MixedPrecisionPolicy
    reduce_dtype = getattr(torch, plan['actor']['mixed_precision_policy']['reduce_dtype'])
    trainer.accelerator.state.fsdp_plugin.mixed_precision_policy=MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,reduce_dtype=reduce_dtype)
    evidence.trainer=trainer
    trainer.rollout_state_parking = GPUStateParking(slab_bytes=evidence.plan["actor"]["parking_slab_mib"] * 2**20)
    trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
    # Trainer initializes the FSDP plugin in sharded mode and rejects model-only
    # saves in that mode. Enable them after selecting the native full export.
    trainer.args.save_only_model = save_model_only or bool(resident_rounds)
    if restore_from and not resume_training:
        from .restore import restore_only
        restore_only(trainer, evidence, restore_from)
        dist.destroy_process_group()
        return
    trainer.train(resume_from_checkpoint=str(restore_from) if resume_training else None)
    if not resident_rounds:
        finish_round(trainer, evidence, trainer.model, model_only=save_model_only)
    dist.destroy_process_group()


def finish_round(trainer, evidence, model, *, model_only, synchronize=False, checks_complete=False):
    folder, dataset = evidence.out, evidence.data
    rank, world = dist.get_rank(), dist.get_world_size()
    if not checks_complete:
        evidence.check_postforward(model)
        evidence.check_update_direction(model)
    if rank == 0:
        save(folder/"native-expert-profile.json", collect_kt_sft_profile(model))
    if synchronize and evidence.plan['actor']['exclusive_cpu_packed_weights']:
        storage_mode = evidence.plan['actor']['kt_config'].get('kt_full_weight_storage', 'legacy')
        if storage_mode == 'packed':
            # Packed single-copy pool must stay alive for Option (a) publication and
            # is retired after ATOMIC_READY inside _handle_post_publication_release.
            evidence.event('cpu_packed_retained_for_publication', storage='packed')
        else:
            expect_mode = "mmap_slab" if evidence.plan['actor']['reclaim_actor_packed_pages'] else "legacy"
            retired_packed = transition_packed_weights(model, resume=False, expect_mode=expect_mode)
            save(folder / f"actor-packed-retired-rank{rank}.json", retired_packed)
            evidence.event(
                'cpu_packed_retired',
                layers=retired_packed['layers'],
                logical_bytes=retired_packed['logical_bytes'],
                mapped_bytes=retired_packed['mapped_bytes'],
                seconds=retired_packed['seconds'],
            )
    assert trainer.state.global_step==evidence.target_step and len(trainer.seen)==len(dataset)//world
    all_uids=[None]*world
    dist.all_gather_object(all_uids,trainer.seen)
    assert sorted(uid for part in all_uids for uid in part)==sorted(r["uid"] for r in dataset.rows for _ in range(evidence.plan["actor"]["ppo_epochs"]))
    dist.barrier()
    if synchronize:
        # CPU gradient buffers belong to KT and must retain their contract.
        released_grad_bytes = release_cuda_gradients(trainer.optimizer)
        torch.cuda.synchronize()
        parking = None
        if evidence.plan['actor']['offload_gpu_state_during_rollout']:
            parking = trainer.rollout_state_parking.park(model, trainer.optimizer)
        torch.cuda.empty_cache()
        save(folder/f"actor-idle-rank{rank}.json", dict(
            released_cuda_gradient_bytes=released_grad_bytes, parking=parking,
            allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved()))
        save(folder/f"resident-rank{rank}.json", dict(pid=os.getpid(), step=trainer.state.global_step,
             scheduler_epoch=trainer.lr_scheduler.last_epoch, optimizer_id=id(trainer.optimizer),
             allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved()))
        dist.barrier()
    if rank==0:
        all_records=[x for i in range(world) for x in json.loads((folder/f"update-rank{i}.json").read_text())]
        for role in ("cpu_expert","gpu_router","gpu_attention"):
            assert any(x["role"]==role and x["step"]==evidence.target_step and x["examples"] for x in all_records),role
        for record in all_records:
            role = 'cpu_expert' if record['role'] == 'cpu_expert' else 'gpu'
            mode = evidence.plan['actor']['precision'][role]
            assert record['master_dtype'] == ('torch.float32' if mode['keep_fp32_master'] else None)
            assert set(record['moment_dtypes'].values()) == {'torch.' + mode['adam_state_dtype']}
            # A sparse/zero-advantage minibatch can have zero gradients or
            # momentum cancellation; exact nonzero movement is diagnostic.
        for i in range(world):
            probe=json.loads((folder/f"postforward-rank{i}.json").read_text())
            assert probe["logits_max_abs"]>0 and probe["dirty_experts"]==0
        checkpoint = folder/f"trainer/checkpoint-{evidence.target_step}"
        for key in ("kt_full_experts.index.json", "trainer_state.json"):
            assert (checkpoint/key).is_file(), key
        assert any(checkpoint.glob("model*.safetensors")) or (checkpoint / "kt_nonexpert_shm.index.json").is_file(), "Missing nonexpert weights"
        for key in ("kt_optimizer.index.json", "scheduler.pt"):
            assert (checkpoint/key).is_file() != model_only, key
        save(folder/"accepted.json",dict(world=world,updates=evidence.target_step-evidence.start_step,roles=[x["role"] for x in all_records],
            start_step=evidence.start_step,end_step=evidence.target_step,unique_responses=len(dataset.rows),ppo_epochs=evidence.plan["actor"]["ppo_epochs"],
            minibatches_per_epoch=evidence.plan["actor"]["minibatches_per_epoch"],
            checkpoint_kind="model_only" if model_only else "full",
            valid_response_tokens=dataset.valid_tokens,optimizer_schedule_steps=evidence.plan['optimizer_schedule_steps']))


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
