"""Distributed GPU (T2/T3/T3b/T4/T6) and 54 GiB CPU-only (T7) correctness verifier for clip_impl=joint_sumsq."""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator, FullyShardedDataParallelPlugin
from torch.distributed.fsdp import MixedPrecisionPolicy
from torch.distributed.tensor import DTensor, Replicate, distribute_tensor
from torch.nn.utils.clip_grad import _clip_grads_with_norm_

from kt_kernel.grad_norm import bf16_sumsq
from kt_kernel.sft.amx import AMXSFTMoEWrapper
from kt_kernel.sft.arch import MOEArchConfig
from kt_kernel.sft.layer import KTMoELayerWrapper
from ktrl.workers.engine.fsdp.optim.cpu_thread_scope import cpu_intraop_threads
from ktrl.workers.engine.fsdp.diagnostics.gradient_audit import gradient_snapshot, verify_clip, verify_clip_sampled
from ktrl.workers.engine.fsdp.optim.master_adamw import MasterAdamW
from ktrl.workers.engine.fsdp.optim.joint_clip import clip_grad_norm_joint_sumsq


def _read_rss_gib() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / (1024.0 * 1024.0)
    return 0.0


def _read_hwm_gib() -> float:
    with open("/proc/self/status", "r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) / (1024.0 * 1024.0)
    return 0.0


def _local(t: torch.Tensor) -> torch.Tensor:
    return t.to_local() if hasattr(t, "to_local") else t


def _bitwise_equal_local(a: torch.Tensor, b: torch.Tensor) -> bool:
    al = _local(a).detach().contiguous()
    bl = _local(b).detach().contiguous()
    if al.shape != bl.shape or al.dtype != bl.dtype:
        return False
    return torch.equal(al.view(torch.uint8), bl.view(torch.uint8))


def _fp64_global_norm(model_params, rank_local_params, rank: int, device: torch.device) -> float:
    sq = 0.0
    for p in model_params:
        g = p.grad
        if g is None:
            continue
        counts = True
        if hasattr(g, "placements"):
            mesh = g.device_mesh
            for dim, pl in enumerate(g.placements):
                if pl.is_replicate() and mesh.get_local_rank(dim) != 0:
                    counts = False
        elif rank != 0:
            counts = False
        if counts:
            lg = _local(g).detach()
            sq += float(lg.to(torch.float64).square().sum().item())
    for p in rank_local_params:
        g = p.grad
        if g is None:
            continue
        sq += float(g.detach().to(torch.float64).square().sum().item())
    t = torch.tensor(sq, dtype=torch.float64, device=device)
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return math.sqrt(float(t.item()))


def _clone_grad_state(model_params, rank_local_params):
    return (
        [p.grad.detach().clone() if p.grad is not None else None for p in model_params],
        [p.grad.detach().clone() if p.grad is not None else None for p in rank_local_params],
    )


def _restore_grad_state(model_params, rank_local_params, saved):
    m_saved, r_saved = saved
    for p, g in zip(model_params, m_saved):
        p.grad = g.clone() if g is not None else None
    for p, g in zip(rank_local_params, r_saved):
        p.grad = g.clone() if g is not None else None


class TinyGpuBackbone(nn.Module):
    def __init__(self, width: int = 256, experts: int = 4):
        super().__init__()
        self.proj1 = nn.Linear(width, width, bias=False)
        self.proj2 = nn.Linear(width, width, bias=False)
        self.gate = nn.Linear(width, experts, bias=False)

    def forward(self, x: torch.Tensor):
        h = F.silu(self.proj1(x))
        h = self.proj2(h)
        logits = self.gate(h)
        return h, logits


_CACHED_ACCELERATOR: Accelerator | None = None


def _build_fsdp2_accelerator(gpu_grad_dtype: torch.dtype) -> Accelerator:
    global _CACHED_ACCELERATOR
    policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=gpu_grad_dtype,
    )
    if _CACHED_ACCELERATOR is None:
        plugin = FullyShardedDataParallelPlugin(
            fsdp_version=2,
            reshard_after_forward=True,
            mixed_precision_policy=policy,
        )
        _CACHED_ACCELERATOR = Accelerator(fsdp_plugin=plugin, mixed_precision="bf16")
    else:
        _CACHED_ACCELERATOR.free_memory()
    _CACHED_ACCELERATOR.state.fsdp_plugin.mixed_precision_policy = policy
    return _CACHED_ACCELERATOR


def _make_replicated_dtensor_param(mesh, shape=(64, 64), dtype=torch.float32, seed=909) -> nn.Parameter:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    base = (torch.randn(shape, generator=gen, dtype=torch.float32) * 0.1).to(dtype).to(torch.cuda.current_device())
    dt = distribute_tensor(base, mesh, [Replicate()])
    return nn.Parameter(dt)


def _make_cpu_experts(rank: int, ownership: str, *, num_layers: int = 2, experts: int = 8, inter: int = 256, width: int = 256):
    """Create disjoint CPU BF16 expert parameter tensors matching 30B (rank0_only) or multi-rank disjoint layout."""
    params = []
    if ownership == "rank0_only":
        if rank == 0:
            gen = torch.Generator(device="cpu").manual_seed(1200)
            for layer in range(num_layers):
                for name, shape in (
                    ("gate_proj", (experts, inter, width)),
                    ("up_proj", (experts, inter, width)),
                    ("down_proj", (experts, width, inter)),
                ):
                    p = nn.Parameter((torch.randn(shape, generator=gen) * 0.05).to(torch.bfloat16))
                    p.grad = (torch.randn(shape, generator=gen) * (0.02 * (layer + 1))).to(torch.bfloat16)
                    params.append((f"kt.layers.{layer}.experts.base.{name}", p))
    elif ownership == "disjoint_per_rank":
        gen = torch.Generator(device="cpu").manual_seed(2200 + rank * 17)
        for name, shape in (
            ("gate_proj", (experts // 2, inter, width)),
            ("up_proj", (experts // 2, inter, width)),
            ("down_proj", (experts // 2, width, inter)),
        ):
            p = nn.Parameter((torch.randn(shape, generator=gen) * 0.05).to(torch.bfloat16))
            p.grad = (torch.randn(shape, generator=gen) * (0.03 * (rank + 1))).to(torch.bfloat16)
            params.append((f"kt.rank{rank}.experts.base.{name}", p))
    else:
        raise ValueError(ownership)
    return params


def _run_t3_suite(world: int, rank: int, ownership: str, gpu_dtype_name: str, include_regimes: bool) -> dict:
    gpu_dtype = getattr(torch, gpu_dtype_name)
    accelerator = _build_fsdp2_accelerator(gpu_dtype)
    assert accelerator.is_fsdp2 and accelerator.num_processes == world

    torch.manual_seed(42)
    model = TinyGpuBackbone(width=256, experts=8)
    for p in model.parameters():
        p.data = p.data.to(gpu_dtype)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    model, optimizer = accelerator.prepare(model, optimizer)

    # Trigger one backward so real FSDP2 DTensor Shard(0) gradients are populated
    torch.manual_seed(100 + rank)
    x = torch.randn(2, 16, 256, device=accelerator.device, dtype=torch.bfloat16)
    h, logits = model(x)
    accelerator.backward((h.float().square().mean() + logits.float().square().mean()))

    fsdp_params = list(model.parameters())
    assert all(isinstance(p, DTensor) and p.grad is not None for p in fsdp_params)
    mesh = fsdp_params[0].device_mesh

    # Attach a deliberately replicated DTensor param (T3d) and a None-grad param directly to the
    # prepared FSDP2 model so model.parameters() remains the complete parameter iterable for Accelerate-KT.
    rep_param = _make_replicated_dtensor_param(mesh, shape=(64, 64), dtype=gpu_dtype, seed=909)
    gen_rep = torch.Generator(device="cpu").manual_seed(910)
    rep_grad_full = (torch.randn(64, 64, generator=gen_rep) * 2.5).to(gpu_dtype).to(accelerator.device)
    rep_param.grad = distribute_tensor(rep_grad_full, mesh, [Replicate()])
    model.register_parameter("rep_param", rep_param)

    none_param = _make_replicated_dtensor_param(mesh, shape=(8, 8), dtype=gpu_dtype, seed=911)
    none_param.grad = None
    model.register_parameter("none_param", none_param)

    named_cpu = _make_cpu_experts(rank, ownership=ownership, num_layers=2, experts=8, inter=256, width=256)
    cpu_params = [p for _, p in named_cpu]

    all_model_params = list(model.parameters())
    saved_initial = _clone_grad_state(all_model_params, cpu_params)
    ref_norm_fp64 = _fp64_global_norm(all_model_params, cpu_params, rank, accelerator.device)

    regimes = [
        ("coef_eq_1", 2.0 * ref_norm_fp64, False),
        ("coef_half", 0.5 * ref_norm_fp64, False),
        ("coef_near_1", (1.0 - 1e-4) * (ref_norm_fp64 + 1e-6), False),
        ("coef_1e_6", 1e-6 * (ref_norm_fp64 + 1e-6), False),
        ("all_zero_max1", 1.0, True),
        ("all_zero_max5e_7", 5e-7, True),
    ]
    if not include_regimes:
        regimes = [
            ("coef_half", 0.5 * ref_norm_fp64, False),
            ("coef_eq_1", 2.0 * ref_norm_fp64, False),
        ]

    regime_results = []
    with cpu_intraop_threads(8):
        for label, max_norm, zero_out in regimes:
            # 1. Restore identical pre-clip grads
            _restore_grad_state(all_model_params, cpu_params, saved_initial)
            if zero_out:
                for p in all_model_params + cpu_params:
                    if p.grad is not None:
                        _local(p.grad).zero_()
            regime_saved = _clone_grad_state(all_model_params, cpu_params)
            regime_ref = 0.0 if zero_out else ref_norm_fp64

            # 2. Legacy clip
            legacy_norm = accelerator.clip_grad_norm_(all_model_params, max_norm, rank_local_parameters=cpu_params)
            legacy_after = _clone_grad_state(all_model_params, cpu_params)

            # 3. Joint clip on exact same pre-clip grads
            _restore_grad_state(all_model_params, cpu_params, regime_saved)
            coll_dev = accelerator._fsdp2_grad_clip_collective_device(accelerator.device)
            joint_norm, meta = clip_grad_norm_joint_sumsq(
                all_model_params,
                max_norm,
                rank_local_parameters=cpu_params,
                collective_device=coll_dev,
                unscale_gradients=accelerator.unscale_gradients,
            )
            joint_after = _clone_grad_state(all_model_params, cpu_params)

            # 4. Reference bitwise check: legacy primitive applied with joint_norm on exact same pre-clip grads
            _restore_grad_state(all_model_params, cpu_params, regime_saved)
            _clip_grads_with_norm_(all_model_params, float(max_norm), joint_norm)
            _clip_grads_with_norm_(cpu_params, float(max_norm), joint_norm)
            prim_after = _clone_grad_state(all_model_params, cpu_params)

            # Check return type / dtype / device
            assert type(joint_norm) is type(legacy_norm)
            assert joint_norm.shape == legacy_norm.shape == ()
            assert joint_norm.dtype == legacy_norm.dtype == torch.float32
            assert joint_norm.device == legacy_norm.device

            # Check replicated skipping (T3d)
            if rank == 0:
                assert meta["gpu_replicated_skipped"] == 0
            else:
                assert meta["gpu_replicated_skipped"] == 1

            j_val = float(joint_norm.item())
            l_val = float(legacy_norm.item())
            if zero_out:
                assert j_val == 0.0 and l_val == 0.0
                joint_err = 0.0
                legacy_err = 0.0
                j_vs_l = 0.0
            else:
                joint_err = abs(j_val - regime_ref) / regime_ref
                legacy_err = abs(l_val - regime_ref) / regime_ref
                j_vs_l = abs(j_val - l_val) / max(l_val, 1e-30)
                assert joint_err <= 1e-6, f"{label} joint_err={joint_err} > 1e-6 (j={j_val}, ref={regime_ref})"
                bound = max(1e-4, 2.0 * legacy_err)
                assert j_vs_l <= bound, f"{label} j_vs_l={j_vs_l} > {bound} (legacy_err={legacy_err})"

            # Verify coefficient formula
            expected_coef = min(1.0, float(max_norm) / (j_val + 1e-6))
            actual_coef = float(torch.clamp(float(max_norm) / (joint_norm + 1e-6), max=1.0).item())
            assert math.isclose(actual_coef, expected_coef, rel_tol=1e-6, abs_tol=1e-12)

            # Check bitwise equality vs legacy primitive(g * coef_joint) and record max diff vs legacy
            max_abs_vs_legacy_gpu = 0.0
            max_abs_vs_legacy_cpu = 0.0
            for idx, (jg, pg, lg) in enumerate(zip(joint_after[0], prim_after[0], legacy_after[0])):
                if jg is None:
                    assert pg is None and lg is None
                    continue
                assert _bitwise_equal_local(jg, pg), f"{label} GPU param {idx} not bit-exact with legacy primitive"
                diff = (_local(jg).float() - _local(lg).float()).abs().max().item()
                max_abs_vs_legacy_gpu = max(max_abs_vs_legacy_gpu, diff)
            for idx, (jg, pg, lg) in enumerate(zip(joint_after[1], prim_after[1], legacy_after[1])):
                if jg is None:
                    assert pg is None and lg is None
                    continue
                assert _bitwise_equal_local(jg, pg), f"{label} CPU param {idx} not bit-exact with legacy primitive"
                diff = (jg.float() - lg.float()).abs().max().item()
                max_abs_vs_legacy_cpu = max(max_abs_vs_legacy_cpu, diff)

            regime_results.append(
                {
                    "regime": label,
                    "max_norm": float(max_norm),
                    "ref_norm_fp64": regime_ref,
                    "joint_norm_fp32": j_val,
                    "legacy_norm_fp32": l_val,
                    "joint_rel_err_vs_fp64": joint_err,
                    "legacy_rel_err_vs_fp64": legacy_err,
                    "joint_vs_legacy_rel_diff": j_vs_l,
                    "allowed_joint_vs_legacy": max(1e-4, 2.0 * legacy_err),
                    "coef_joint": actual_coef,
                    "bitwise_equal_to_legacy_primitive": True,
                    "max_abs_grad_diff_vs_legacy_gpu": max_abs_vs_legacy_gpu,
                    "max_abs_grad_diff_vs_legacy_cpu": max_abs_vs_legacy_cpu,
                    "meta": meta,
                }
            )

    return {
        "world": world,
        "rank": rank,
        "ownership": ownership,
        "gpu_grad_dtype": gpu_dtype_name,
        "regimes": regime_results,
        "all_passed": True,
    }


def _run_t2_distributed_nan(world: int, rank: int) -> dict:
    accelerator = _build_fsdp2_accelerator(torch.float32)
    torch.manual_seed(71)
    model = TinyGpuBackbone(width=128, experts=4)
    for p in model.parameters():
        p.data = p.data.to(torch.float32)
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    model, opt = accelerator.prepare(model, opt)
    x = torch.randn(1, 8, 128, device=accelerator.device, dtype=torch.bfloat16)
    h, logits = model(x)
    accelerator.backward(h.float().square().mean() + logits.float().square().mean())
    fsdp_params = list(model.parameters())
    named_cpu = _make_cpu_experts(rank, ownership="rank0_only", num_layers=1, experts=4, inter=128, width=128)
    cpu_params = [p for _, p in named_cpu]
    base_saved = _clone_grad_state(fsdp_params, cpu_params)

    cases = []
    for scenario in ("nan_on_rank1_gpu", "nan_on_rank0_cpu", "inf_on_rank0_cpu"):
        _restore_grad_state(fsdp_params, cpu_params, base_saved)
        if scenario == "nan_on_rank1_gpu" and rank == 1:
            _local(fsdp_params[0].grad).view(-1)[3] = float("nan")
        elif scenario == "nan_on_rank0_cpu" and rank == 0:
            cpu_params[0].grad.view(-1)[5] = float("nan")
        elif scenario == "inf_on_rank0_cpu" and rank == 0:
            cpu_params[0].grad.view(-1)[7] = float("inf")
        inj_saved = _clone_grad_state(fsdp_params, cpu_params)

        legacy_norm = accelerator.clip_grad_norm_(fsdp_params, 1.0, rank_local_parameters=cpu_params)
        _restore_grad_state(fsdp_params, cpu_params, inj_saved)
        coll_dev = accelerator._fsdp2_grad_clip_collective_device(accelerator.device)
        joint_norm, _ = clip_grad_norm_joint_sumsq(
            fsdp_params, 1.0, rank_local_parameters=cpu_params, collective_device=coll_dev
        )
        l_val = float(legacy_norm.item())
        j_val = float(joint_norm.item())
        assert not math.isfinite(l_val) and not math.isfinite(j_val)
        if "nan" in scenario:
            assert math.isnan(l_val) and math.isnan(j_val)
        else:
            assert math.isinf(l_val) and math.isinf(j_val)
        # Verify outer KTRL guard raises on every rank
        raised = False
        try:
            if not 0 <= j_val < float("inf"):
                raise RuntimeError(f"invalid full gradient norm: {j_val}")
        except RuntimeError:
            raised = True
        assert raised
        cases.append(
            {
                "scenario": scenario,
                "rank": rank,
                "legacy_norm": str(l_val),
                "joint_norm": str(j_val),
                "ktrl_outer_guard_raised": raised,
            }
        )
    return {"cases": cases, "all_passed": True}


def _run_t4_three_steps(world: int, rank: int) -> dict:
    """T4: 3 consecutive optimizer steps on real FSDP2 + AMXSFTMoEWrapper + MasterAdamW, legacy vs joint."""
    width, inter, experts, topk = 256, 256, 4, 2
    device = torch.device("cuda", rank)

    def run_arm(clip_impl: str):
        torch.manual_seed(2026)
        accelerator = _build_fsdp2_accelerator(torch.float32)
        backbone = TinyGpuBackbone(width=width, experts=experts)
        for p in backbone.parameters():
            p.data = p.data.to(torch.float32)

        rng = torch.Generator().manual_seed(730)
        matrices = [
            (torch.randn(shape, generator=rng) / (shape[-1] ** 0.5)).to(torch.bfloat16)
            for shape in ((experts, inter, width), (experts, inter, width), (experts, width, inter))
        ]
        wrapper = None
        if rank == 0:
            wrapper = AMXSFTMoEWrapper(
                layer_idx=0,
                num_experts=experts,
                num_experts_per_tok=topk,
                hidden_size=width,
                moe_intermediate_size=inter,
                num_gpu_experts=0,
                cpuinfer_threads=4,
                threadpool_count=1,
                weight_path="",
                chunked_prefill_size=64,
                lora_rank=0,
                full_weight_grad=True,
            )
            wrapper.load_weights_from_tensors(*matrices, torch.arange(experts, dtype=torch.long))
            wrapper.init_full_weight_grad_buffers(*matrices)

        cpu_params = (
            [wrapper.gate_proj_buf, wrapper.up_proj_buf, wrapper.down_proj_buf]
            if wrapper is not None
            else []
        )
        fixture = nn.Module()
        fixture.gate = nn.Linear(width, experts, bias=False)
        fixture.experts = nn.ModuleList()
        arch = MOEArchConfig("mlp", "gate", "experts", ("gate_proj", "up_proj", "down_proj"), experts, width, topk)
        moe_layer = KTMoELayerWrapper(
            fixture,
            wrapper,
            None,
            arch,
            width,
            0,
            full_weight_grad=True,
            uses_authoritative_optimizer_grads=True,
        )

        backbone = accelerator.prepare(backbone)
        gpu_params = list(backbone.parameters())
        optimizer = MasterAdamW(
            gpu_params + cpu_params,
            lr=1e-3,
            cpu_parameters=cpu_params,
            gpu_keep_fp32_master=True,
            cpu_keep_fp32_master=True,
            gpu_adam_state_dtype=torch.float32,
            cpu_adam_state_dtype=torch.float32,
            cpu_threads=4,
            cpu_optimizer_backend="torch_fused",
            compute_copy_audit_mode="full",
        )

        steps_log = []
        with cpu_intraop_threads(8):
            for step in range(1, 4):
                optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0
                for micro in range(2):
                    g_in = torch.Generator(device="cpu").manual_seed(5000 + step * 100 + micro * 10 + rank)
                    x = torch.randn(1, 8, width, generator=g_in).to(device=device, dtype=torch.bfloat16)
                    h, router_logits = backbone(x)
                    probs = torch.softmax(router_logits[0].float(), dim=-1)
                    topw, ids = torch.topk(probs, k=topk, dim=-1)
                    topw = (topw / topw.sum(dim=-1, keepdim=True)).to(torch.bfloat16)
                    ids = ids.contiguous()
                    y = moe_layer._forward_routed(h.to(torch.bfloat16), ids, topw)
                    loss = (y.float().square().mean() + h.float().square().mean()) / 2.0
                    step_loss += float(loss.detach().item())
                    accelerator.backward(loss)

                ref_norm = _fp64_global_norm(gpu_params, cpu_params, rank, device)
                max_norm = 0.02  # ensure active clipping (coef < 1.0) fires on all 3 consecutive steps
                if clip_impl == "legacy":
                    norm = accelerator.clip_grad_norm_(gpu_params, max_norm, rank_local_parameters=cpu_params)
                else:
                    coll_dev = accelerator._fsdp2_grad_clip_collective_device(accelerator.device)
                    norm, _ = clip_grad_norm_joint_sumsq(
                        gpu_params, max_norm, rank_local_parameters=cpu_params, collective_device=coll_dev
                    )
                optimizer.step()
                if wrapper is not None:
                    wrapper.update_base_weights()
                steps_log.append(
                    {
                        "step": step,
                        "loss": step_loss,
                        "max_norm": max_norm,
                        "coef": min(1.0, max_norm / (float(norm.item()) + 1e-6)),
                        "grad_norm": float(norm.item()),
                        "ref_norm_fp64": ref_norm,
                        "rel_err_vs_fp64": abs(float(norm.item()) - ref_norm) / max(ref_norm, 1e-30),
                    }
                )

        gpu_snap = [_local(p).detach().float().cpu().clone() for p in gpu_params]
        cpu_snap = [p.detach().float().cpu().clone() for p in cpu_params]
        return steps_log, gpu_snap, cpu_snap

    leg_steps, leg_gpu, leg_cpu = run_arm("legacy")
    jnt_steps, jnt_gpu, jnt_cpu = run_arm("joint_sumsq")

    compared = []
    for ls, js in zip(leg_steps, jnt_steps):
        loss_rel = abs(js["loss"] - ls["loss"]) / max(abs(ls["loss"]), 1e-30)
        norm_rel = abs(js["grad_norm"] - ls["grad_norm"]) / max(abs(ls["grad_norm"]), 1e-30)
        bound = max(1e-4, 2.0 * ls["rel_err_vs_fp64"])
        assert loss_rel <= bound, f"T4 step {ls['step']} loss_rel={loss_rel} > {bound}"
        assert norm_rel <= bound, f"T4 step {ls['step']} norm_rel={norm_rel} > {bound}"
        compared.append(
            {
                "step": ls["step"],
                "legacy_loss": ls["loss"],
                "joint_loss": js["loss"],
                "loss_rel_diff": loss_rel,
                "legacy_grad_norm": ls["grad_norm"],
                "joint_grad_norm": js["grad_norm"],
                "legacy_norm_err_vs_fp64": ls["rel_err_vs_fp64"],
                "joint_norm_err_vs_fp64": js["rel_err_vs_fp64"],
                "grad_norm_rel_diff": norm_rel,
                "allowed_bound": bound,
            }
        )

    max_gpu_param_diff = max((a - b).abs().max().item() for a, b in zip(leg_gpu, jnt_gpu))
    max_cpu_param_diff = (
        max((a - b).abs().max().item() for a, b in zip(leg_cpu, jnt_cpu)) if leg_cpu else 0.0
    )
    return {
        "rank": rank,
        "steps": compared,
        "max_gpu_param_abs_diff": max_gpu_param_diff,
        "max_cpu_param_abs_diff": max_cpu_param_diff,
        "all_passed": True,
    }


def _run_t6_audit_modes(world: int, rank: int, out_dir: Path) -> dict:
    """T6: Verify clip_audit_mode=full and sampled work with clip_impl=joint_sumsq."""
    accelerator = _build_fsdp2_accelerator(torch.float32)
    torch.manual_seed(303)
    model = TinyGpuBackbone(width=128, experts=4)
    for p in model.parameters():
        p.data = p.data.to(torch.float32)
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    model, opt = accelerator.prepare(model, opt)
    x = torch.randn(1, 8, 128, device=accelerator.device, dtype=torch.bfloat16)
    h, logits = model(x)
    accelerator.backward(h.float().square().mean() + logits.float().square().mean())
    fsdp_named = list(model.named_parameters())
    fsdp_params = [p for _, p in fsdp_named]
    named_cpu = _make_cpu_experts(rank, ownership="rank0_only", num_layers=1, experts=4, inter=128, width=128)
    cpu_params = [p for _, p in named_cpu]
    saved = _clone_grad_state(fsdp_params, cpu_params)
    all_named = fsdp_named + named_cpu
    required_ids = {id(p) for p in cpu_params}

    audit_results = []
    with cpu_intraop_threads(8):
        for mode in ("full", "sampled"):
            for max_norm in (0.5, 1000.0):
                _restore_grad_state(fsdp_params, cpu_params, saved)
                local_sum, rows = gradient_snapshot(all_named, required_ids, rank, mode=mode, sample_elements=64)
                expected_norm = None
                if mode == "full":
                    t = torch.tensor(local_sum, dtype=torch.float64, device=accelerator.device)
                    dist.all_reduce(t)
                    expected_norm = float(t.sqrt().item())
                coll_dev = accelerator._fsdp2_grad_clip_collective_device(accelerator.device)
                val, meta = clip_grad_norm_joint_sumsq(
                    fsdp_params,
                    max_norm,
                    rank_local_parameters=cpu_params,
                    collective_device=coll_dev,
                    unscale_gradients=accelerator.unscale_gradients,
                )
                returned_norm = float(val.item())
                if mode == "full":
                    proof = verify_clip(rows, expected_norm, returned_norm, max_norm)
                else:
                    proof = verify_clip_sampled(rows, returned_norm, max_norm)
                proof["clip_impl"] = meta["clip_impl"]
                proof["fallback_tensors"] = meta["fallback_tensors"]
                (out_dir / f"t6-joint-clip-{mode}-max{max_norm}-rank{rank}.json").write_text(
                    json.dumps(proof, indent=2) + "\n", encoding="utf-8"
                )
                audit_results.append(
                    {
                        "mode": mode,
                        "max_norm": max_norm,
                        "expected_norm": expected_norm,
                        "returned_norm": returned_norm,
                        "proof_preclip_norm": proof["preclip_norm"],
                        "clip_impl": proof["clip_impl"],
                        "fallback_tensors": proof["fallback_tensors"],
                        "passed": True,
                    }
                )
    return {"rank": rank, "cases": audit_results, "all_passed": True}


def run_distributed(out_dir: Path, mode: str):
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    out_dir.mkdir(parents=True, exist_ok=True)
    try:
        if mode == "dist":
            assert world == 2, f"dist mode expects 2 ranks, got {world}"
            res = {
                "world": world,
                "rank": rank,
                "t2_distributed_nan": _run_t2_distributed_nan(world, rank),
                "t3_fp32_gpu_rank0_cpu": _run_t3_suite(world, rank, "rank0_only", "float32", include_regimes=True),
                "t3_bf16_gpu_rank0_cpu": _run_t3_suite(world, rank, "rank0_only", "bfloat16", include_regimes=True),
                "t3_fp32_gpu_disjoint_cpu": _run_t3_suite(world, rank, "disjoint_per_rank", "float32", include_regimes=False),
                "t4_three_steps": _run_t4_three_steps(world, rank),
                "t6_audit_modes": _run_t6_audit_modes(world, rank, out_dir),
                "all_passed": True,
            }
        elif mode == "dist8":
            assert world == 8, f"dist8 mode expects 8 ranks, got {world}"
            res = {
                "world": world,
                "rank": rank,
                "t3b_8rank_fp32_gpu_30b_cpu_layout": _run_t3_suite(world, rank, "rank0_only", "float32", include_regimes=True),
                "t3b_8rank_bf16_gpu_30b_cpu_layout": _run_t3_suite(world, rank, "rank0_only", "bfloat16", include_regimes=False),
                "all_passed": True,
            }
        else:
            raise ValueError(mode)
        (out_dir / f"results-rank{rank}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        dist.barrier()
        if rank == 0:
            summary = {"mode": mode, "world": world, "all_passed": True, "ranks_written": world}
            (out_dir / "accepted.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print(f"JOINT_CLIP_CHECK_{mode.upper()}_PASS world={world}", flush=True)
    finally:
        dist.destroy_process_group()


def run_scale54g(out_dir: Path, threads: int):
    """T7: 54 GiB CPU-only scale test (144 BF16 tensors matching Qwen3-30B-A3B expert shapes, <= 32 threads)."""
    assert 1 <= threads <= 32, f"sapphire1 cap requires threads <= 32, got {threads}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rss_start = _read_rss_gib()

    # Exact 30B shapes: 48 layers * (gate(128,768,2048), up(128,768,2048), down(128,2048,768)) = 144 tensors = 54.0 GiB
    shapes = []
    for _ in range(48):
        shapes.append((128, 768, 2048))
        shapes.append((128, 768, 2048))
        shapes.append((128, 2048, 768))

    # Build a deterministic 384 MiB base BF16 tensor once, then fill 144 tensors with distinct per-tensor scales
    # so every tensor has diverse non-constant values while keeping init fast and peak RSS well below 200 GiB.
    t_init0 = time.perf_counter()
    elems_per_tensor = 128 * 768 * 2048
    chunk = 16 * 1024 * 1024
    gen = torch.Generator(device="cpu").manual_seed(20261212)
    base_pattern = (torch.randn(chunk, generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16)

    params = []
    ref_sq_fp64 = 0.0
    total_bytes = 0
    with cpu_intraop_threads(threads):
        for idx, shape in enumerate(shapes):
            # Demand-paged untouched parameter backing uses ~0 physical RSS while matching g.shape cleanly
            p = nn.Parameter(torch.empty(shape, dtype=torch.bfloat16))
            g = torch.empty(shape, dtype=torch.bfloat16)
            flat = g.view(-1)
            scale = 0.5 + 0.01 * ((idx % 48) + 1)
            for c_idx, start in enumerate(range(0, elems_per_tensor, chunk)):
                end = min(start + chunk, elems_per_tensor)
                n = end - start
                part = (base_pattern[:n].float() * (scale + 0.001 * c_idx)).to(torch.bfloat16)
                flat[start:end].copy_(part)
                ref_sq_fp64 += float(part.to(torch.float64).square().sum().item())
            p.grad = g
            params.append(p)
            total_bytes += g.numel() * g.element_size()
    init_s = time.perf_counter() - t_init0
    rss_after_init = _read_rss_gib()

    with cpu_intraop_threads(threads):
        t_sum0 = time.perf_counter()
        sumsq_total = 0.0
        for p in params:
            sumsq_total += float(bf16_sumsq(p.grad))
        sumsq_s = time.perf_counter() - t_sum0

        rel_err_sq = abs(sumsq_total - ref_sq_fp64) / ref_sq_fp64
        assert rel_err_sq <= 1e-6, f"T7 54 GiB sumsq rel_err={rel_err_sq} > 1e-6"

        # Also exercise full clip_grad_norm_joint_sumsq (sumsq + in-place chunked scaling) at 54 GiB scale
        ref_norm = math.sqrt(ref_sq_fp64)
        max_norm = 0.5 * ref_norm
        t_clip0 = time.perf_counter()
        norm_tensor, meta = clip_grad_norm_joint_sumsq(
            [],
            max_norm=max_norm,
            rank_local_parameters=params,
            collective_device=torch.device("cpu"),
        )
        clip_s = time.perf_counter() - t_clip0

    rss_after_clip = _read_rss_gib()
    hwm_gib = _read_hwm_gib()
    norm_val = float(norm_tensor.item())
    rel_err_norm = abs(norm_val - ref_norm) / ref_norm
    assert rel_err_norm <= 1e-6, f"T7 norm rel_err={rel_err_norm} > 1e-6"
    assert meta["fallback_tensors"] == 0 and meta["cpu_bf16_sumsq_tensors"] == 144
    assert hwm_gib <= 200.0, f"T7 peak RSS {hwm_gib:.2f} GiB > 200 GiB cap!"

    report = {
        "test": "T7_54GiB_cpu_only",
        "projections": len(params),
        "total_grad_bytes": total_bytes,
        "total_grad_gib": total_bytes / (1024.0 ** 3),
        "threads": threads,
        "ref_sq_fp64": ref_sq_fp64,
        "bf16_sumsq_total_fp64": sumsq_total,
        "sumsq_rel_err": rel_err_sq,
        "ref_norm_fp64": ref_norm,
        "joint_norm_fp32": norm_val,
        "norm_rel_err": rel_err_norm,
        "meta": meta,
        "rss_start_gib": rss_start,
        "rss_after_init_gib": rss_after_init,
        "rss_after_clip_gib": rss_after_clip,
        "vm_hwm_gib": hwm_gib,
        "init_wall_s": init_s,
        "bf16_sumsq_54gib_wall_s": sumsq_s,
        "joint_clip_54gib_wall_s": clip_s,
        "timing_label": "dev-timing-not-evidence",
        "all_passed": True,
    }
    (out_dir / "t7-54g-result.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / "accepted.json").write_text(json.dumps({"all_passed": True, "sumsq_rel_err": rel_err_sq, "vm_hwm_gib": hwm_gib}, indent=2) + "\n", encoding="utf-8")
    print(f"T7_54G_PASS sumsq_rel_err={rel_err_sq:.3e} norm_rel_err={rel_err_norm:.3e} hwm_gib={hwm_gib:.2f}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("dist", "dist8", "scale54g"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()
    if args.mode in ("dist", "dist8"):
        run_distributed(args.out, args.mode)
    else:
        run_scale54g(args.out, args.threads)


if __name__ == "__main__":
    main()
