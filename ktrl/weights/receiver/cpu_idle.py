"""Release the packed CPU experts while the service is idle, so the Actor can use the memory."""

import os
import sys
import time

import torch
import torch.distributed as dist

from .state import atomic_write_json


def _cpu_methods(runner):
    return [module.quant_method for module in runner.model.modules()
            if type(getattr(module, "quant_method", None)).__name__ == "KTEPWrapperMethod"]


def retire_cpu_experts(state, runner, request):
    """Requests stay refused afterwards, until a publication has loaded the experts again."""
    if os.environ.get("KTRL_EXCLUSIVE_CPU_PACKED") != "1":
        return False, "Exclusive CPU packed residency is disabled"
    error = None
    try:
        if request != "ktrl-cpu-idle:" + state.policy or state.failed or state.updating:
            raise RuntimeError("Invalid CPU retirement version/state")
        methods = _cpu_methods(runner)
        for method in methods:
            wrapper = method.wrapper
            if wrapper is not None:
                if wrapper.method != "BF16" or wrapper.moe is None or sys.getrefcount(wrapper.moe) != 2:
                    raise RuntimeError("CPU packed backend is unsupported, already retired or externally owned")
                wrapper.cpu_infer.sync()
        torch.cuda.synchronize()
    except Exception as exc:
        error = repr(exc)
    errors = state.from_every_rank(error)
    if any(errors):
        return False, f"CPU retirement preflight failed: {errors}"

    state.cpu_retired = True
    state.wait_for_every_rank()
    gpu_count = state.gpu_budget(runner)
    for method in methods:
        # Even an all-GPU mask uses KT's empty CPU dispatcher in forward.
        # It owns no routed weights; keep it alive across graph recapture.
        if method.wrapper is not None and (not gpu_count or method.num_gpu_experts < method.wrapper.num_experts):
            method.wrapper.moe = None
    state.wait_for_every_rank()
    atomic_write_json(
        state.root / f"cpu-retired-{state.policy}-rank{dist.get_rank()}.json",
        dict(version=state.policy, retired=True, time_unix_ns=time.time_ns()),
    )
    return True, "CPU packed owners retired at drained idle boundary"
