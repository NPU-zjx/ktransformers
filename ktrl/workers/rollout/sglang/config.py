"""Resolve KT-SGLang server settings without importing its CUDA runtime."""

from pathlib import Path

from ktrl.configs.fields import fields, integer, path_from, require


def plan_rollout(config, model, recipe_dir, placement):
    label = "actor_rollout_ref.rollout"
    fields(config, label, (
        "name", "tp_size", "native_gpu_moe", "kt_method", "kt_weight_path", "kt_num_gpu_experts",
        "kt_expert_placement_strategy", "init_expert_location", "kt_cpuinfer", "kt_threadpool_count", "mem_fraction_static", "enable_prefix_cache", "disable_overlap_schedule",
        "disable_custom_all_reduce", "reuse_cuda_graph", "calculate_log_probs",
    ))
    require(config.get("name", "sglang"), f"{label}.name", ("sglang",))
    weights = path_from(config.get("kt_weight_path", model["path"]), f"{label}.kt_weight_path", recipe_dir)
    if not weights.is_dir():
        raise ValueError(f"{label}.kt_weight_path: missing directory {weights}")
    mem_fraction = config.get("mem_fraction_static", 0.35)
    if type(mem_fraction) not in (int, float) or not 0 < mem_fraction <= 1:
        raise ValueError(f"{label}.mem_fraction_static must be in (0, 1]")
    for key in ("enable_prefix_cache", "disable_overlap_schedule", "disable_custom_all_reduce", "native_gpu_moe", "reuse_cuda_graph", "calculate_log_probs"):
        if type(config.get(key, False)) is not bool:
            raise ValueError(f"{label}.{key} must be boolean")
    args = {
        "disable_radix_cache": not config.get("enable_prefix_cache", False),
        "disable_overlap_schedule": config.get("disable_overlap_schedule", False),
        "model_path": model["path"],
        "dtype": model["dtype"],
        "tp_size": integer(config.get("tp_size", 1), f"{label}.tp_size"),
        "kt_weight_path": str(weights),
        "kt_method": require(config.get("kt_method", "BF16"), f"{label}.kt_method", ("BF16",)),
        "kt_num_gpu_experts": placement["gpu"]["count"],
        "kt_expert_placement_strategy": placement["policy"],
        "kt_enable_dynamic_expert_update": False,
        "kt_gpu_prefill_token_threshold": 0,
        "kt_cpuinfer": integer(config.get("kt_cpuinfer", 32), f"{label}.kt_cpuinfer"),
        "kt_threadpool_count": integer(config.get("kt_threadpool_count", 2), f"{label}.kt_threadpool_count"),
        "disable_cuda_graph": False,
        "mem_fraction_static": mem_fraction,
    }
    # Repeated graph captures can exhaust the custom communicator's address table.
    # Preserve existing launch plans when the recipe leaves the backend unspecified.
    if "disable_custom_all_reduce" in config:
        args["disable_custom_all_reduce"] = config["disable_custom_all_reduce"]
    native = config.get("native_gpu_moe", False)
    reuse = config.get("reuse_cuda_graph", False)
    if reuse and not native:
        raise ValueError("reuse_cuda_graph requires native_gpu_moe=true")
    if native:
        if (model["architecture"] != "Qwen3MoeForCausalLM" or model["dtype"] != "bfloat16"
                or placement["policy"] != "uniform" or placement["cpu"]["count"]
                or placement["gpu"]["count"] != model["routed_experts_per_moe_layer"]
                or weights.resolve() != Path(model["path"]).resolve()):
            raise ValueError("native_gpu_moe requires all Qwen3 MoE BF16 experts on GPU from the model directory")
        # Leave the KT backend unconfigured so SGLang selects its own fused MoE.
        args = {k: v for k, v in args.items() if not k.startswith("kt_")}
    if placement["policy"] == "frequency":
        from ktrl.configs.placement import activation_counts
        path = path_from(config.get("init_expert_location"), f"{label}.init_expert_location", recipe_dir)
        _, checksum = activation_counts(path, model["text_layers"], placement["routed_experts_per_moe_layer"],
                                        placement["gpu"]["count"])
        placement = dict(placement, activation_sha256=checksum)
        args["init_expert_location"] = str(path)
    elif "init_expert_location" in config:
        raise ValueError("init_expert_location is only valid with frequency")
    return {
        "backend": "KT-SGLang",
        "native_entrypoint": "sglang.launch_server",
        "native_source": "third_party/sglang/python/sglang/launch_server.py",
        "server_args": args,
        **({"native_gpu_moe": True} if native else {}),
        **({"reuse_cuda_graph": True} if reuse else {}),
        "calculate_log_probs": config.get("calculate_log_probs", True),
        "expert_placement": placement,
    }
