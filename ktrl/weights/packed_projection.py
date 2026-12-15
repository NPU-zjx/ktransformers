"""Option (a) packed full-weight projection adapter for KTRL streaming publication.

Decouples packed pool unpacking from projection_stream.py:
- production mode: unpacks directly into /dev/shm slot via C++ multi-threaded
  moe.unpack_pool_buffer(..., tp_part=0) with 0 B extra CPU staging RAM;
- audit mode: hashes row-major unpacked bytes using bounded per-worker staging
  buffers (<= 1 projection per worker, worker count capped at <= 4 -> <= 1.5 GiB).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import math
import threading
from typing import Any

import torch

# CPUInfer WorkerPool::do_work_stealing_job is single-issuer (not re-entrant across concurrent Python threads).
# Serialize only the C++ multi-threaded unpack call while letting hashlib.sha256 run concurrently across threads.
_UNPACK_POOL_LOCK = threading.Lock()


@dataclass(frozen=True)
class PackedProjectionSource:
    """Descriptor for a single 1-D packed CPU expert projection owned by C++ MOE."""

    parameter: torch.nn.Parameter
    backend: Any
    proj: str
    shape: list[int]
    numel: int
    nbytes: int


def is_packed_backend(backend: Any) -> bool:
    return bool(getattr(backend, "is_packed_full_weight", False))


def resolve_projection_source(backend: Any, name: str) -> tuple[Any, list[int], int]:
    """Validate and resolve a backend's gate/up/down projection for ProjectionServer.

    Returns (source, rowmajor_shape, nbytes).
    For legacy 3-D backends, returns the original 3-D nn.Parameter untouched.
    For packed 1-D backends, validates single-copy invariants and returns a
    PackedProjectionSource carrying the logical row-major shape [E, n, k].
    """
    if getattr(backend, "_bf16_compute_retired", False) or getattr(backend, "_packed_suspended", False):
        raise RuntimeError("Cannot export projection stream while BF16 compute copy or packed pool is retired")
    parameter = getattr(backend, name + "_proj_buf")
    if getattr(parameter, "_ktrl_bf16_compute_retired", False) or parameter.numel() == 0:
        raise RuntimeError("Cannot export retired or zero-storage BF16 expert parameter")
    if is_packed_backend(backend):
        tp_count = int(getattr(backend, "threadpool_count", 1))
        if tp_count != 1:
            raise ValueError(
                f"Packed projection stream requires kt_threadpool_count == 1 (got {tp_count})"
            )
        if getattr(backend, "moe", None) is None:
            raise RuntimeError("Cannot export packed projection stream: C++ MOE pool is missing or retired")
        if parameter.dtype != torch.bfloat16 or parameter.ndim != 1 or not parameter.is_contiguous():
            raise ValueError("Packed projection stream requires contiguous 1-D BF16 packed expert parameters")
        expected_shapes = backend.expected_full_base_weight_shapes()
        shape = list(expected_shapes[name + "_proj_buf"])
        if len(shape) != 3 or math.prod(shape) != int(parameter.numel()):
            raise ValueError(
                f"Packed projection {name} numel {parameter.numel()} != row-major shape {shape}"
            )
        nbytes = int(parameter.numel()) * int(parameter.element_size())
        src = PackedProjectionSource(
            parameter=parameter,
            backend=backend,
            proj=name,
            shape=shape,
            numel=int(parameter.numel()),
            nbytes=nbytes,
        )
        return src, shape, nbytes

    if parameter.dtype != torch.bfloat16 or parameter.ndim != 3:
        raise ValueError("Projection stream requires full BF16 expert parameters")
    nbytes = int(parameter.numel()) * int(parameter.element_size())
    return parameter, list(parameter.shape), nbytes


def source_nbytes(source: Any) -> int:
    if isinstance(source, PackedProjectionSource):
        return source.nbytes
    return int(source.numel()) * int(source.element_size())


def source_numel(source: Any) -> int:
    if isinstance(source, PackedProjectionSource):
        return source.numel
    return int(source.numel())


def write_projection_to_slot(source: Any, target_slice: torch.Tensor) -> None:
    """Write a single row-major BF16 projection into the destination SHM slot slice.

    In packed mode (Option a), calls C++ moe.unpack_pool_buffer directly into
    target_slice with zero intermediate CPU RAM allocation.
    """
    if isinstance(source, PackedProjectionSource):
        if getattr(source.backend, "_bf16_compute_retired", False) or getattr(source.backend, "_packed_suspended", False):
            raise RuntimeError("Cannot stream packed projection: packed pool is retired")
        moe = getattr(source.backend, "moe", None)
        if moe is None:
            raise RuntimeError("Cannot stream packed projection: C++ MOE owner is None")
        if target_slice.dtype != torch.bfloat16 or not target_slice.is_contiguous():
            raise ValueError("Packed projection destination slice must be contiguous BF16")
        if int(target_slice.numel()) != source.numel:
            raise ValueError(
                f"Packed projection destination numel {target_slice.numel()} != {source.numel}"
            )
        with _UNPACK_POOL_LOCK:
            moe.unpack_pool_buffer(source.parameter.data_ptr(), target_slice.data_ptr(), source.proj, 0)
        return
    target_slice.copy_(source.detach().reshape(-1))


def digest_projection_source(source: Any, legacy_digest_fn, *, staging_buf: torch.Tensor | None = None) -> str:
    """Compute row-major BF16 SHA256 for either a legacy 3-D tensor or PackedProjectionSource."""
    if not isinstance(source, PackedProjectionSource):
        return legacy_digest_fn(source)
    moe = getattr(source.backend, "moe", None)
    if moe is None:
        raise RuntimeError("Cannot hash packed projection: C++ MOE owner is None")
    if staging_buf is not None and int(staging_buf.numel()) >= source.numel:
        dst = staging_buf[: source.numel]
    else:
        dst = torch.empty((source.numel,), dtype=torch.bfloat16, device="cpu")
    with _UNPACK_POOL_LOCK:
        moe.unpack_pool_buffer(source.parameter.data_ptr(), dst.data_ptr(), source.proj, 0)
    return hashlib.sha256(memoryview(dst.view(torch.uint8).numpy())).hexdigest()


def compute_packed_aware_digests(
    items,
    measured_digest_fn,
    hash_workers: int,
    *,
    projection_digests_fn,
    audit_max_workers: int = 4,
) -> tuple[dict, int]:
    """Compute producer digests with bounded staging memory (<= min(workers,4) * max_proj_bytes) in audit mode.

    Returns (checksums_dict, extra_staging_bytes_allocated).
    For legacy-only inputs, delegates directly to projection_digests_fn with 0 extra staging.
    """
    entries = list(items)
    has_packed = any(isinstance(src, PackedProjectionSource) for _, src in entries)
    if not has_packed:
        return projection_digests_fn(entries, measured_digest_fn, hash_workers, with_key=True), 0

    max_numel = max(source_numel(src) for _, src in entries)
    eff_workers = max(1, min(int(hash_workers), int(audit_max_workers), len(entries)))
    extra_bytes = eff_workers * max_numel * 2

    if eff_workers == 1:
        buf = torch.empty((max_numel,), dtype=torch.bfloat16, device="cpu")
        try:
            out = {key: measured_digest_fn(key, src, staging_buf=buf) for key, src in entries}
        finally:
            del buf
        return out, extra_bytes

    local = threading.local()
    allocated_refs: list[torch.Tensor] = []
    alloc_lock = threading.Lock()

    def _worker(item):
        key, src = item
        buf = getattr(local, "buf", None)
        if buf is None:
            buf = torch.empty((max_numel,), dtype=torch.bfloat16, device="cpu")
            local.buf = buf
            with alloc_lock:
                allocated_refs.append(buf)
        return key, measured_digest_fn(key, src, staging_buf=buf)

    try:
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            results = list(pool.map(_worker, entries))
    finally:
        allocated_refs.clear()
    return dict(results), extra_bytes
