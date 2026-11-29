"""Owned CPU gradient residency at drained GRPO round boundaries."""
import time
import torch
import torch.distributed as dist


def transition_gradients(model, *, resume):
    started = time.monotonic()
    wrappers = [layer.wrapper for layer in model._kt_wrappers
                if getattr(layer.wrapper, "_full_weight_grad", False)]
    error = None
    try:
        for wrapper in wrappers:
            wrapper._check_gradient_residency_idle()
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
