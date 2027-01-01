"""Owned CPU gradient, packed-weight, and BF16 compute residency at drained GRPO round boundaries."""
import gc
import time
import torch
import torch.distributed as dist


def _full_wrappers(model):
    return [layer.wrapper for layer in getattr(model, "_kt_wrappers", ())
            if getattr(layer.wrapper, "_full_weight_grad", False)]


def is_packed_full_weight_model(model) -> bool:
    return any(getattr(w, "is_packed_full_weight", False) for w in _full_wrappers(model))


def verify_packed_weight_allocator(model, *, expect_mode):
    """Verify native packed weight allocator stats on rank 0 across all KT layers."""
    wrappers = _full_wrappers(model)
    summaries = []
    total_logical = 0
    total_mapped = 0
    for wrapper in wrappers:
        stats = wrapper.packed_weight_allocator_stats()
        if expect_mode == "mmap_slab":
            if not isinstance(stats, dict) or stats.get("allocator_mode") != "mmap_slab":
                raise RuntimeError(
                    f"Layer {wrapper.layer_idx}: expected packed allocator 'mmap_slab', got {stats!r}"
                )
            if stats.get("all_mmap_active") is not True:
                raise RuntimeError(
                    f"Layer {wrapper.layer_idx}: expected all TP parts mmap_active=True, got {stats!r}"
                )
            logical = int(stats.get("total_logical_bytes", 0))
            mapped = int(stats.get("total_mapped_bytes", 0))
            if logical <= 0 or mapped < logical:
                raise RuntimeError(
                    f"Layer {wrapper.layer_idx}: invalid mmap slab sizes logical={logical}, mapped={mapped}"
                )
            total_logical += logical
            total_mapped += mapped
            summaries.append(dict(
                layer_idx=int(wrapper.layer_idx),
                allocator_mode=stats["allocator_mode"],
                logical_bytes=logical,
                mapped_bytes=mapped,
                owner_generations=[int(p["owner_generation"]) for p in stats.get("parts", [])],
            ))
        else:
            if isinstance(stats, dict):
                if stats.get("allocator_mode") != expect_mode:
                    raise RuntimeError(
                        f"Layer {wrapper.layer_idx}: expected packed allocator {expect_mode!r}, got {stats!r}"
                    )
                logical = int(stats.get("total_logical_bytes", 0))
                mapped = int(stats.get("total_mapped_bytes", 0))
                total_logical += logical
                total_mapped += mapped
                summaries.append(dict(
                    layer_idx=int(wrapper.layer_idx),
                    allocator_mode=stats["allocator_mode"],
                    logical_bytes=logical,
                    mapped_bytes=mapped,
                    owner_generations=[int(p["owner_generation"]) for p in stats.get("parts", [])],
                ))
    return dict(
        expected_mode=expect_mode,
        layers=len(wrappers),
        total_logical_bytes=total_logical,
        total_mapped_bytes=total_mapped,
        layer_summaries=summaries,
    )


def transition_packed_weights(model, *, resume, expect_mode=None):
    """Synchronously retire or restore private CPU packed BufferB owners across all ranks."""
    started = time.monotonic()
    wrappers = _full_wrappers(model)
    error = None
    try:
        for wrapper in wrappers:
            if resume:
                wrapper._check_residency_idle_common()
                if not getattr(wrapper, "_packed_suspended", False) or wrapper.moe is not None:
                    raise RuntimeError("Packed weights are not suspended before restore")
                if getattr(wrapper, "_bf16_compute_retired", False):
                    raise RuntimeError("Restore BF16 compute copy before restoring packed weights")
            else:
                wrapper._check_gradient_residency_idle()
                if getattr(wrapper, "_packed_suspended", False) or wrapper.moe is None:
                    raise RuntimeError("Packed weights already suspended or missing")
    except Exception as exc:
        error = repr(exc)
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    if any(errors):
        raise RuntimeError(f"CPU packed residency preflight failed: {errors}")
    torch.cuda.synchronize()
    dist.barrier()
    layer_summaries = []
    total_logical = 0
    total_mapped = 0
    for wrapper in wrappers:
        info = wrapper.resume_packed_weights() if resume else wrapper.suspend_packed_weights()
        if isinstance(info, dict):
            layer_summaries.append(info)
            total_logical += int(info.get("logical_bytes", 0))
            total_mapped += int(info.get("mapped_bytes", 0))
    if resume and expect_mode is not None and wrappers:
        verified = verify_packed_weight_allocator(model, expect_mode=expect_mode)
        total_logical = verified["total_logical_bytes"]
        total_mapped = verified["total_mapped_bytes"]
    dist.barrier()
    return dict(
        action="restored" if resume else "retired",
        expected_mode=expect_mode,
        layers=len(wrappers),
        logical_bytes=total_logical,
        mapped_bytes=total_mapped,
        seconds=time.monotonic() - started,
        layer_summaries=layer_summaries,
    )


def transition_bf16_compute(model, optimizer, *, resume, threads=None):
    """Two-phase all-rank preflight + Actor Python BF16 compute retirement or FP32-master restoration."""
    started = time.monotonic()
    wrappers = _full_wrappers(model)
    error = None
    try:
        for wrapper in wrappers:
            if resume:
                wrapper._check_residency_idle_common()
                if not getattr(wrapper, "_bf16_compute_retired", False):
                    raise RuntimeError(f"Layer {wrapper.layer_idx}: BF16 compute copy is not retired")
                if not getattr(wrapper, "_packed_suspended", False) or wrapper.moe is not None:
                    raise RuntimeError(f"Layer {wrapper.layer_idx}: packed weights must remain suspended during BF16 restore")
                if optimizer is None:
                    raise RuntimeError("BF16 compute restore requires optimizer")
                meta = getattr(wrapper, "_bf16_compute_retired_meta", None)
                if not isinstance(meta, dict):
                    raise RuntimeError(f"Layer {wrapper.layer_idx}: missing retired BF16 metadata")
                for name, expected_shape in wrapper.expected_full_base_weight_shapes().items():
                    param = getattr(wrapper, name, None)
                    info = meta["entries"][name]
                    if param is None or id(param) != info["param_id"]:
                        raise RuntimeError(f"Layer {wrapper.layer_idx} {name}: Parameter identity changed")
                    state = optimizer.state.get(param)
                    if (not isinstance(state, dict) or "master" not in state
                            or state["master"].dtype != torch.float32
                            or state["master"].device.type != "cpu"
                            or tuple(state["master"].shape) != expected_shape):
                        raise RuntimeError(f"Layer {wrapper.layer_idx} {name}: invalid FP32 master before restore")
            else:
                wrapper.preflight_bf16_compute_retirement(optimizer)
    except Exception as exc:
        error = repr(exc)
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    if any(errors):
        raise RuntimeError(f"CPU BF16 compute residency preflight failed: {errors}")

    torch.cuda.synchronize()
    dist.barrier()
    previous_threads = torch.get_num_threads()
    applied_threads = previous_threads
    layer_summaries = []
    total_bytes = 0
    post_bytes = 0
    try:
        if resume and wrappers and threads is not None:
            applied_threads = int(threads)
            torch.set_num_threads(applied_threads)
        for wrapper in wrappers:
            if resume:
                info = wrapper.resume_bf16_compute_storage(optimizer)
                total_bytes += int(info["restored_storage_bytes"])
                post_bytes += int(info["restored_storage_bytes"])
            else:
                info = wrapper.suspend_bf16_compute_storage(optimizer)
                total_bytes += int(info["retired_storage_bytes"])
                post_bytes += int(info["post_storage_bytes"])
            layer_summaries.append(info)
    finally:
        if resume and wrappers and threads is not None:
            torch.set_num_threads(previous_threads)
    dist.barrier()
    return dict(
        action="restored" if resume else "retired",
        layers=len(wrappers),
        retired_storage_bytes=0 if resume else total_bytes,
        restored_storage_bytes=total_bytes if resume else 0,
        post_storage_bytes=post_bytes,
        threads=applied_threads,
        seconds=time.monotonic() - started,
        scope="known tensor storage capacity; physical effect measured separately",
    )


def transition_packed_pool(model, optimizer, *, resume, expect_mode=None, threads=None, audit_mode="full"):
    """Unified all-rank preflight + packed full-weight pool retirement (munmap) or FP32-master restoration."""
    started = time.monotonic()
    wrappers = _full_wrappers(model)
    error = None
    try:
        for wrapper in wrappers:
            if not getattr(wrapper, "is_packed_full_weight", False):
                raise RuntimeError(f"Layer {wrapper.layer_idx}: transition_packed_pool requires packed storage")
            if resume:
                wrapper._check_residency_idle_common()
                if not getattr(wrapper, "_packed_suspended", False) or not getattr(wrapper, "_bf16_compute_retired", False):
                    raise RuntimeError(f"Layer {wrapper.layer_idx}: packed pool is not retired before restore")
                if wrapper.moe is not None:
                    raise RuntimeError(f"Layer {wrapper.layer_idx}: C++ MOE owner still present before restore")
                if optimizer is None:
                    raise RuntimeError("Packed pool restore requires MasterAdamW optimizer")
            else:
                wrapper._check_gradient_residency_idle()
                if not getattr(wrapper, "_full_grad_suspended", False):
                    raise RuntimeError(f"Layer {wrapper.layer_idx}: retire CPU gradients before retiring packed pool")
                if getattr(wrapper, "_packed_suspended", False) or wrapper.moe is None:
                    raise RuntimeError(f"Layer {wrapper.layer_idx}: packed pool already retired or missing")
                if optimizer is None:
                    raise RuntimeError("Packed pool retirement requires MasterAdamW optimizer")
    except Exception as exc:
        error = repr(exc)
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    if any(errors):
        raise RuntimeError(f"CPU packed pool residency preflight failed: {errors}")

    torch.cuda.synchronize()
    dist.barrier()
    if wrappers and not resume:
        gc.collect()  # Once for all layers. Each layer then checks that nothing else holds its pool.
    previous_threads = torch.get_num_threads()
    applied_threads = previous_threads
    layer_summaries = []
    total_bytes = 0
    post_bytes = 0
    total_logical = 0
    total_mapped = 0
    try:
        if resume and wrappers and threads is not None:
            applied_threads = int(threads)
            torch.set_num_threads(applied_threads)
        for wrapper in wrappers:
            if resume:
                info = wrapper.resume_packed_full_weight_pool(optimizer, audit_mode=audit_mode)
                total_bytes += int(info["restored_storage_bytes"])
                post_bytes += int(info["restored_storage_bytes"])
            else:
                info = wrapper.suspend_packed_full_weight_pool(optimizer)
                total_bytes += int(info["retired_storage_bytes"])
                post_bytes += int(info["post_storage_bytes"])
            total_logical += int(info.get("logical_bytes", 0))
            total_mapped += int(info.get("mapped_bytes", 0))
            layer_summaries.append(info)
    finally:
        if resume and wrappers and threads is not None:
            torch.set_num_threads(previous_threads)
    if resume and expect_mode is not None and wrappers:
        verified = verify_packed_weight_allocator(model, expect_mode=expect_mode)
        total_logical = verified["total_logical_bytes"]
        total_mapped = verified["total_mapped_bytes"]
    dist.barrier()
    return dict(
        action="restored" if resume else "retired",
        expected_mode=expect_mode,
        layers=len(wrappers),
        retired_storage_bytes=0 if resume else total_bytes,
        restored_storage_bytes=total_bytes if resume else 0,
        post_storage_bytes=post_bytes,
        logical_bytes=total_logical,
        mapped_bytes=total_mapped,
        threads=applied_threads,
        audit_mode=audit_mode if resume else None,
        seconds=time.monotonic() - started,
        layer_summaries=layer_summaries,
        scope="unified packed pool storage; physical mmap reclamation measured separately",
    )


def transition_gradients(model, *, resume):
    started = time.monotonic()
    wrappers = _full_wrappers(model)
    error = None
    try:
        for wrapper in wrappers:
            wrapper._check_gradient_residency_idle()
            if resume and getattr(wrapper, "_bf16_compute_retired", False):
                raise RuntimeError("Restore BF16 compute copy before resuming CPU gradients")
            if bool(getattr(wrapper, "_full_grad_suspended", False)) != resume:
                raise RuntimeError("Unexpected CPU gradient residency state")
            if not resume and wrapper.validate_authoritative_optimizer_grad_state() != "closed":
                raise RuntimeError("Optimizer window must be closed before retirement")
    except Exception as exc:
        error = repr(exc)
    errors = [None] * dist.get_world_size()
    dist.all_gather_object(errors, error)
    if any(errors):
        raise RuntimeError(f"CPU gradient residency preflight failed: {errors}")
    torch.cuda.synchronize()
    dist.barrier()
    capacity = 0
    for wrapper in wrappers:
        method = (wrapper.resume_full_weight_grad_buffers if resume
                  else wrapper.suspend_full_weight_grad_buffers)
        capacity += method()
    dist.barrier()
    return dict(action="restored" if resume else "retired", bytes=capacity,
                layers=len(wrappers), seconds=time.monotonic()-started,
                scope="known tensor storage capacity; physical effect measured separately")
