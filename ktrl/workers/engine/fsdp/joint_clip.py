"""Joint GPU FSDP2 + CPU bf16_sumsq L2 gradient clipping for KTRL.

Aligns with Accelerate-KT's `_clip_grad_norm_with_rank_local_parameters` and
PyTorch's `_clip_grads_with_norm_` semantics while avoiding FP32 full-tensor
copies of CPU BF16 routed-expert gradients by using `kt_kernel.grad_norm.bf16_sumsq`.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable

import torch
import torch.distributed as dist
from torch.nn.utils.clip_grad import _clip_grads_with_norm_

from kt_kernel.grad_norm import bf16_sumsq

# 8 Mi elements = 16 MiB for BF16; multiple of 64 elements for AVX-512 alignment.
DEFAULT_CPU_SCALE_CHUNK_ELEMENTS = 8 * 1024 * 1024
# 1 Mi elements = 8 MiB max FP64 scratch on CUDA (avoids ~296 MiB copy on 30B vocab shards).
DEFAULT_GPU_SUMSQ_CHUNK_ELEMENTS = 1 * 1024 * 1024


def _materialize_param_list(parameters: torch.Tensor | Iterable[torch.Tensor]) -> list[torch.Tensor]:
    if isinstance(parameters, torch.Tensor):
        return [parameters]
    return list(parameters)


def _should_count_model_grad(grad: torch.Tensor, rank: int) -> bool:
    """Return True iff this rank's local tensor should contribute to the global sum-of-squares."""
    if hasattr(grad, "placements"):
        placements = grad.placements
        for placement in placements:
            is_shard = getattr(placement, "is_shard", None)
            is_replicate = getattr(placement, "is_replicate", None)
            if not ((callable(is_shard) and is_shard()) or (callable(is_replicate) and is_replicate())):
                raise RuntimeError(
                    f"Unsupported DTensor gradient placement for clip_impl='joint_sumsq': {placements!r}"
                )
        mesh = grad.device_mesh
        for dim, placement in enumerate(placements):
            if placement.is_replicate() and mesh.get_local_rank(dim) != 0:
                return False
        return True
    # Non-DTensor parameter in model_parameters is replicated across ranks; count once on rank 0.
    return rank == 0


def _gpu_slice_sumsq_fp64(slice_grad: torch.Tensor) -> torch.Tensor:
    if slice_grad.dtype in (torch.bfloat16, torch.float16, torch.float32, torch.float64):
        norm64 = torch.linalg.vector_norm(slice_grad, ord=2.0, dtype=torch.float64)
        return norm64 * norm64
    return slice_grad.float().square().sum(dtype=torch.float64)


def _gpu_local_sumsq_fp64(
    local_grad: torch.Tensor,
    chunk_elements: int = DEFAULT_GPU_SUMSQ_CHUNK_ELEMENTS,
) -> torch.Tensor:
    """Compute local sum-of-squares for a GPU/model gradient shard in FP64 with bounded peak VRAM.

    PyTorch's `vector_norm(..., dtype=torch.float64)` materializes an FP64 buffer proportional to
    the input tensor (~296 MiB on a 30B vocab shard). Chunking contiguous views into <= 1M-element
    slices bounds temporary CUDA allocations to <= 8 MiB while preserving exact FP64 reduction
    precision and NaN/Inf propagation.
    """
    numel = local_grad.numel()
    if numel == 0:
        return torch.zeros((), dtype=torch.float64, device=local_grad.device)
    if numel <= chunk_elements:
        return _gpu_slice_sumsq_fp64(local_grad)
    acc = torch.zeros((), dtype=torch.float64, device=local_grad.device)
    if local_grad.is_contiguous():
        flat = local_grad.view(-1)
        for start in range(0, numel, chunk_elements):
            acc.add_(_gpu_slice_sumsq_fp64(flat[start : start + chunk_elements]))
        return acc
    # Non-contiguous large tensor: iterate along dim 0 in bounded row batches to avoid full copy.
    row_elems = max(1, numel // max(1, local_grad.shape[0]))
    rows_per_chunk = max(1, chunk_elements // row_elems)
    for start in range(0, local_grad.shape[0], rows_per_chunk):
        part = local_grad[start : start + rows_per_chunk]
        if part.numel() <= chunk_elements:
            acc.add_(_gpu_slice_sumsq_fp64(part))
        else:
            flat_part = part.contiguous().view(-1)
            for sub in range(0, flat_part.numel(), chunk_elements):
                acc.add_(_gpu_slice_sumsq_fp64(flat_part[sub : sub + chunk_elements]))
    return acc


def _fallback_cpu_sumsq_fp64(grad: torch.Tensor, chunk_elements: int) -> float:
    """Fallback FP32->FP64 sum-of-squares for non-contiguous or non-BF16 rank-local gradients."""
    if grad.numel() == 0:
        return 0.0
    if grad.is_contiguous():
        flat = grad.view(-1)
        total = 0.0
        for start in range(0, flat.numel(), chunk_elements):
            part = flat[start : start + chunk_elements]
            total += float(part.float().square().sum(dtype=torch.float64).item())
        return total
    return float(grad.float().square().sum(dtype=torch.float64).item())


def _resolve_collective_device(collective_device: torch.device | None) -> torch.device:
    if collective_device is not None:
        return torch.device(collective_device)
    if dist.is_available() and dist.is_initialized():
        if str(dist.get_backend()).lower() == "gloo":
            return torch.device("cpu")
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def resolve_rank_local_parameters(
    trainer: object,
    expected_cpu_parameters: Iterable[tuple[str, torch.Tensor]],
    *,
    attr_name: str = "_kt_rank_local_optimizer_parameters",
) -> tuple[torch.Tensor, ...]:
    """Resolve and validate rank-local CPU expert parameters against `evidence.cpu_parameters`.

    Guards against upstream attribute renames or missing initialization that would
    otherwise silently drop all rank-local CPU expert gradients from joint clipping.
    """
    if not hasattr(trainer, attr_name):
        raise RuntimeError(
            f"clip_impl='joint_sumsq' requires trainer attribute {attr_name!r}, "
            "but it is missing; refusing to silently omit rank-local CPU expert gradients. "
            "For a run without KT CPU experts, set "
            "actor_rollout_ref.actor.update_optimization.clip_impl=legacy."
        )
    raw = getattr(trainer, attr_name)
    if raw is None:
        raise RuntimeError(
            f"clip_impl='joint_sumsq' requires trainer attribute {attr_name!r} to be a parameter "
            "collection, got None."
        )
    rank_local = tuple(_materialize_param_list(raw))
    expected_list = list(expected_cpu_parameters)
    actual_ids = {id(p) for p in rank_local}
    expected_ids = {id(p) for _, p in expected_list}
    if expected_ids and not actual_ids:
        raise RuntimeError(
            f"clip_impl='joint_sumsq' expected {len(expected_ids)} rank-local CPU expert parameter(s) "
            f"from evidence.cpu_parameters, but {attr_name!r} is empty."
        )
    if actual_ids != expected_ids:
        missing = len(expected_ids - actual_ids)
        extra = len(actual_ids - expected_ids)
        raise RuntimeError(
            f"clip_impl='joint_sumsq' rank-local parameter set mismatch between {attr_name!r} "
            f"(unique={len(actual_ids)}) and evidence.cpu_parameters (unique={len(expected_ids)}): "
            f"missing={missing}, extra={extra}."
        )
    return rank_local


def clip_grad_norm_joint_sumsq(
    model_parameters: torch.Tensor | Iterable[torch.Tensor],
    max_norm: float,
    *,
    rank_local_parameters: torch.Tensor | Iterable[torch.Tensor] = (),
    norm_type: float = 2.0,
    collective_device: torch.device | None = None,
    unscale_gradients: Callable[[], None] | None = None,
    cpu_chunk_elements: int = DEFAULT_CPU_SCALE_CHUNK_ELEMENTS,
) -> tuple[torch.Tensor, dict]:
    """Joint L2 gradient clipping across FSDP2 model parameters and rank-local CPU experts.

    Steps:
      1. Validate parameters (disjointness, dedup) and invoke `unscale_gradients()` if given.
      2. Accumulate local sum-of-squares in FP64:
         - GPU FSDP2 local shards (skipping replicated parameters on non-owner ranks);
         - CPU rank-local contiguous BF16 expert gradients via `bf16_sumsq` (explicitly
           counting and recording any fallback for non-contiguous or non-BF16 CPU grads).
      3. Perform a single FP64 `dist.all_reduce(..., op=SUM)` on `collective_device`
         and compute `total_norm = sqrt(global_sq).to(torch.float32)`.
      4. Compute the exact legacy coefficient `clamp(max_norm / (total_norm + 1e-6), max=1.0)`
         and scale GPU gradients via PyTorch's `_clip_grads_with_norm_` and CPU gradients
         in-place in chunks under the caller's `cpu_intraop_threads(clip_threads)` scope
         (preserving legacy behavior of executing multiplication even when coef == 1.0,
         and preserving legacy non-finite propagation with `error_if_nonfinite=False`).

    Returns:
      (total_norm, metadata) where `total_norm` is a 0-D `torch.float32` tensor on
      `collective_device` matching `Accelerator.clip_grad_norm_`.
    """
    if float(norm_type) != 2.0:
        raise ValueError(f"clip_impl='joint_sumsq' only supports norm_type=2.0, got {norm_type!r}")
    if cpu_chunk_elements < 1:
        raise ValueError(f"cpu_chunk_elements must be positive, got {cpu_chunk_elements!r}")

    raw_model_params = _materialize_param_list(model_parameters)
    raw_local_params = _materialize_param_list(rank_local_parameters)

    model_params: list[torch.Tensor] = []
    model_ids: set[int] = set()
    for p in raw_model_params:
        if not isinstance(p, torch.Tensor):
            raise TypeError(f"model_parameters entries must be torch.Tensor, got {type(p).__name__}")
        pid = id(p)
        if pid not in model_ids:
            model_ids.add(pid)
            model_params.append(p)

    local_params: list[torch.Tensor] = []
    local_ids: set[int] = set()
    for p in raw_local_params:
        if not isinstance(p, torch.Tensor):
            raise TypeError(f"rank_local_parameters entries must be torch.Tensor, got {type(p).__name__}")
        pid = id(p)
        if pid in model_ids:
            raise RuntimeError(
                "Parameters in `rank_local_parameters` must be disjoint from `model_parameters`."
            )
        if pid not in local_ids:
            local_ids.add(pid)
            local_params.append(p)

    if unscale_gradients is not None:
        unscale_gradients()

    is_dist = dist.is_available() and dist.is_initialized()
    rank = dist.get_rank() if is_dist else 0
    world_size = dist.get_world_size() if is_dist else 1
    coll_dev = _resolve_collective_device(collective_device)

    gpu_sq_fp64 = torch.zeros((), dtype=torch.float64, device=coll_dev)
    gpu_tensors_counted = 0
    gpu_replicated_skipped = 0
    none_grad_skipped = 0

    for p in model_params:
        g = p.grad
        if g is None:
            none_grad_skipped += 1
            continue
        if not _should_count_model_grad(g, rank):
            gpu_replicated_skipped += 1
            continue
        local_g = g.to_local().detach() if hasattr(g, "to_local") else g.detach()
        gpu_sq_fp64.add_(_gpu_local_sumsq_fp64(local_g).to(device=coll_dev, dtype=torch.float64))
        gpu_tensors_counted += 1

    cpu_sq_fp64 = 0.0
    cpu_bf16_sumsq_tensors = 0
    fallback_tensors = 0
    fallback_details: list[dict] = []

    for idx, p in enumerate(local_params):
        g = p.grad
        if g is None:
            none_grad_skipped += 1
            continue
        g_det = g.detach()
        if g_det.device.type == "cpu" and g_det.dtype == torch.bfloat16 and g_det.is_contiguous():
            cpu_sq_fp64 += float(bf16_sumsq(g_det))
            cpu_bf16_sumsq_tensors += 1
        else:
            fallback_tensors += 1
            fallback_details.append(
                {
                    "index": idx,
                    "device": str(g_det.device),
                    "dtype": str(g_det.dtype),
                    "contiguous": bool(g_det.is_contiguous()),
                    "shape": list(g_det.shape),
                }
            )
            cpu_sq_fp64 += _fallback_cpu_sumsq_fp64(g_det, cpu_chunk_elements)

    total_sq = gpu_sq_fp64 + torch.tensor(cpu_sq_fp64, dtype=torch.float64, device=coll_dev)
    if is_dist and world_size > 1:
        dist.all_reduce(total_sq, op=dist.ReduceOp.SUM)

    # Match Accelerate-KT return type/dtype/device: 0-D float32 tensor on collective_device.
    total_norm = torch.sqrt(total_sq).to(dtype=torch.float32)

    max_norm_f = float(max_norm)
    clip_coef = max_norm_f / (total_norm + 1e-6)
    clip_coef_clamped = torch.clamp(clip_coef, max=1.0)

    # Scale GPU / model parameters using the exact PyTorch legacy primitive
    # (`_clip_grads_with_norm_` calls `torch._foreach_mul_` on CUDA DTensors and
    # still executes multiplication when clip_coef_clamped == 1.0).
    if model_params:
        _clip_grads_with_norm_(model_params, max_norm_f, total_norm)

    # Scale rank-local CPU expert gradients in-place in chunks under the caller's
    # `cpu_intraop_threads(clip_threads)` scope, preserving legacy behavior when coef == 1.0.
    local_grads = [p.grad.detach() for p in local_params if p.grad is not None]
    if local_grads:
        clip_coef_clamped_cpu = clip_coef_clamped.to(device="cpu")
        coef_is_finite = math.isfinite(float(clip_coef_clamped_cpu.item()))
        for g_det in local_grads:
            coef_dev = (
                clip_coef_clamped_cpu
                if g_det.device.type == "cpu"
                else clip_coef_clamped.to(device=g_det.device)
            )
            if g_det.is_contiguous():
                flat = g_det.view(-1)
                numel = flat.numel()
                if numel == 0:
                    continue
                if not coef_is_finite:
                    flat.mul_(coef_dev)
                else:
                    for start in range(0, numel, cpu_chunk_elements):
                        flat[start : start + cpu_chunk_elements].mul_(coef_dev)
            else:
                g_det.mul_(coef_dev)

    metadata = {
        "clip_impl": "joint_sumsq",
        "fallback_tensors": fallback_tensors,
        "fallback_tensor_details": fallback_details,
        "gpu_tensors_counted": gpu_tensors_counted,
        "gpu_replicated_skipped": gpu_replicated_skipped,
        "cpu_bf16_sumsq_tensors": cpu_bf16_sumsq_tensors,
        "none_grad_skipped": none_grad_skipped,
    }
    return total_norm, metadata
