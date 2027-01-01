"""Select ephemeral training experts only in the torchrun Actor process."""

import os


def configure_hot_experts(actor):
    hot = actor.get("hot_experts_per_layer", 0)
    if not hot and not actor.get("hot_expert_control", False):
        if os.environ.get("KT_PACKED_GPU_EXPERTS") == "1":
            raise ValueError("Enable packed hot experts explicitly with actor.hot_experts_per_layer")
        return
    world = actor["world_size"]
    if int(os.environ.get("LOCAL_WORLD_SIZE", 0)) != world or int(os.environ.get("WORLD_SIZE", 0)) != world:
        raise ValueError("Packed hot experts require a single-node torchrun group")
    from kt_kernel.sft.gpu_offload import packed_hot_enabled

    if os.environ.get("KT_GPU_EXPERTS_LAYERS"):
        raise ValueError("KT_GPU_EXPERTS_LAYERS conflicts with the Actor hot expert budget")
    expected = {
        "KT_SHM_HUB": "1", "KT_GPU_EXPERTS": "1", "KT_PACKED_GPU_EXPERTS": "1",
        "KT_GPU_EXPERTS_TOKEN_WINDOW": str(actor.get("hot_expert_token_window", 0)),
        "KT_GPU_EXPERTS_BACKWARD_OVERLAP": "1" if actor.get("hot_expert_backward_overlap") else "0",
    }
    # Keep TOPK unset for the upstream cost model. Capacity only sizes the
    # single shared layer of staging buffers, it never forces a GPU route.
    if hot == "auto":
        if os.environ.get("KT_GPU_EXPERTS_TOPK"):
            raise ValueError("KT_GPU_EXPERTS_TOPK conflicts with automatic placement")
        expected["KT_PACKED_GPU_EXPERTS_CAPACITY"] = str(actor["expert_placement"]["routed_experts_per_moe_layer"])
    else:
        if os.environ.get("KT_PACKED_GPU_EXPERTS_CAPACITY"):
            raise ValueError("Automatic staging capacity conflicts with fixed placement")
        expected["KT_GPU_EXPERTS_TOPK"] = str(hot)
    for key, value in expected.items():
        if os.environ.get(key, value) != value:
            raise ValueError(f"{key} conflicts with hot_experts_per_layer")
    os.environ.update(expected)
    if not packed_hot_enabled():
        raise RuntimeError("Packed expert staging unavailable")
    if actor.get("hot_expert_backward_overlap"):
        print(f"[KTRL] hot expert backward overlap enabled, window={actor['hot_expert_token_window']}", flush=True)
    print(f"[KTRL] packed hot experts per layer={hot}, CPU ownership, dual recompute", flush=True)
