"""Resolve the HF/FSDP2 actor's planned GPU shards and KT CPU expert owner."""

from ktrl.configs.fields import fields, integer, require
from ktrl.weights.publication_hash import resolve_hash_workers, validate_workers


def _boolean(value, label):
    if type(value) is not bool:
        raise ValueError(f"{label} must be boolean, got {value!r}")
    return value


def plan_update_optimization(raw, kt_num_threads: int):
    label = "actor_rollout_ref.actor.update_optimization"
    cfg = fields(raw, label, (
        "clip_threads",
        "optimizer_threads",
        "cpu_optimizer_backend",
        "reuse_grad_cast_buffer",
        "clip_audit_mode",
        "compute_copy_audit_mode",
        "audit_sample_elements",
        "profile_update",
        "clip_impl",
    ))
    clip_threads = cfg.get("clip_threads", None)
    if clip_threads is not None:
        clip_threads = integer(clip_threads, f"{label}.clip_threads", 1, 256)
    opt_threads = cfg.get("optimizer_threads", None)
    if opt_threads is not None:
        opt_threads = integer(opt_threads, f"{label}.optimizer_threads", 1, 256)
    backend = require(
        cfg.get("cpu_optimizer_backend", "torch_unfused"),
        f"{label}.cpu_optimizer_backend",
        ("torch_unfused", "torch_fused"),
    )
    reuse_cast = _boolean(cfg.get("reuse_grad_cast_buffer", False), f"{label}.reuse_grad_cast_buffer")
    clip_audit = require(
        cfg.get("clip_audit_mode", "full"),
        f"{label}.clip_audit_mode",
        ("full", "sampled"),
    )
    copy_audit = require(
        cfg.get("compute_copy_audit_mode", "full"),
        f"{label}.compute_copy_audit_mode",
        ("full", "sampled"),
    )
    sample_elems = integer(cfg.get("audit_sample_elements", 64), f"{label}.audit_sample_elements", 4, 1024)
    profile_update = _boolean(cfg.get("profile_update", False), f"{label}.profile_update")
    clip_impl = require(
        cfg.get("clip_impl", "joint_sumsq"),
        f"{label}.clip_impl",
        ("legacy", "joint_sumsq"),
    )
    return {
        "clip_impl": clip_impl,
        "clip_threads": clip_threads,
        "optimizer_threads": opt_threads if opt_threads is not None else kt_num_threads,
        "configured_optimizer_threads": opt_threads,
        "cpu_optimizer_backend": backend,
        "reuse_grad_cast_buffer": reuse_cast,
        "clip_audit_mode": clip_audit,
        "compute_copy_audit_mode": copy_audit,
        "audit_sample_elements": sample_elems,
        "profile_update": profile_update,
    }


def plan_actor(config, placement):
    label = "actor_rollout_ref.actor"
    fields(config, label, (
        "strategy", "world_size", "training_scope", "kt_num_gpu_experts",
        "kt_num_threads", "kt_threadpool_count", "nonexpert_parameter_dtype", "reduce_dtype",
        "gradient_accumulation_dtype", "learning_rate", "ppo_mini_batch_size", "ppo_epochs",
        "shuffle", "data_loader_seed", "offload_gpu_state_during_rollout", "defer_optimizer_restore",
        "retire_cpu_gradients_during_rollout", "parking_slab_mib", "exclusive_cpu_packed_weights",
        "stream_cpu_expert_publication", "reclaim_actor_packed_pages",
        "retire_actor_bf16_compute_copy", "bf16_restore_threads", "publication",
        "update_optimization", "precision", "activation_recompute",
        "kt_full_weight_storage", "hot_experts_per_layer", "hot_expert_control", "hot_expert_token_window",
        "hot_expert_backward_overlap",
        "gradient_parking",
    ))
    strategy = require(config.get("strategy", "fsdp2"), f"{label}.strategy", ("fsdp2",))
    scope = require(config.get("training_scope", "full"), f"{label}.training_scope", ("full",))
    recompute_label = f"{label}.activation_recompute"
    recompute = fields(config.get("activation_recompute", {}), recompute_label, ("gpu", "cpu_expert"))
    gpu_recompute = _boolean(recompute.get("gpu", True), f"{recompute_label}.gpu")
    cpu_recompute = _boolean(recompute.get("cpu_expert", True), f"{recompute_label}.cpu_expert")
    if cpu_recompute and not gpu_recompute:
        raise ValueError(f"{recompute_label}.cpu_expert=true requires gpu=true")
    if not cpu_recompute and placement["gpu"]["count"]:
        raise ValueError(f"{recompute_label}.cpu_expert=false requires all routed experts on CPU")
    pools = integer(config.get("kt_threadpool_count", 1), f"{label}.kt_threadpool_count")
    learning_rate = config.get("learning_rate", 1e-6)
    if type(learning_rate) not in (int, float) or not 0 < learning_rate < float("inf"):
        raise ValueError(f"{label}.learning_rate must be finite and positive")
    if type(config.get("shuffle", False)) is not bool:
        raise ValueError(f"{label}.shuffle must be boolean")
    offload = config.get("offload_gpu_state_during_rollout", False)
    if type(offload) is not bool:
        raise ValueError(f"{label}.offload_gpu_state_during_rollout must be boolean")
    defer_optimizer = _boolean(config.get("defer_optimizer_restore", False), f"{label}.defer_optimizer_restore")
    if defer_optimizer and not offload:
        raise ValueError(f"{label}.defer_optimizer_restore requires offload_gpu_state_during_rollout=true")
    retire = config.get("retire_cpu_gradients_during_rollout", False)
    if type(retire) is not bool:
        raise ValueError(f"{label}.retire_cpu_gradients_during_rollout must be boolean")
    exclusive = config.get("exclusive_cpu_packed_weights", False)
    if type(exclusive) is not bool or (exclusive and not retire):
        raise ValueError(f"{label}.exclusive_cpu_packed_weights requires boolean true and CPU gradient retirement")
    streaming = config.get("stream_cpu_expert_publication", False)
    if type(streaming) is not bool or (streaming and not exclusive):
        raise ValueError(f"{label}.stream_cpu_expert_publication requires exclusive CPU packed residency")
    reclaim_packed = config.get("reclaim_actor_packed_pages", False)
    if type(reclaim_packed) is not bool:
        raise ValueError(f"{label}.reclaim_actor_packed_pages must be boolean")
    if reclaim_packed and (scope != "full" or placement["gpu"]["count"] != 0 or not retire or not exclusive):
        raise ValueError(
            f"{label}.reclaim_actor_packed_pages requires full training scope, "
            "0 GPU routed experts, retire_cpu_gradients_during_rollout=true, and exclusive_cpu_packed_weights=true"
        )
    retire_bf16 = config.get("retire_actor_bf16_compute_copy", False)
    if type(retire_bf16) is not bool:
        raise ValueError(f"{label}.retire_actor_bf16_compute_copy must be boolean")
    if retire_bf16 and (not reclaim_packed or not streaming or not exclusive or not retire
                        or scope != "full" or placement["gpu"]["count"] != 0):
        raise ValueError(
            f"{label}.retire_actor_bf16_compute_copy requires reclaim_actor_packed_pages=true, "
            "stream_cpu_expert_publication=true, exclusive_cpu_packed_weights=true, "
            "retire_cpu_gradients_during_rollout=true, full training scope, and 0 GPU routed experts"
        )
    full_weight_storage = require(
        config.get("kt_full_weight_storage", "legacy"),
        f"{label}.kt_full_weight_storage",
        ("legacy", "packed"),
    )
    hot = config.get("hot_experts_per_layer", 0)
    if hot != "auto":
        hot = integer(hot, f"{label}.hot_experts_per_layer", 0)
    control = _boolean(config.get("hot_expert_control", False), f"{label}.hot_expert_control")
    if control and hot:
        raise ValueError("hot_expert_control is only valid at zero hot experts")
    token_window = integer(config.get("hot_expert_token_window", 0), f"{label}.hot_expert_token_window", 0)
    if token_window and not hot:
        raise ValueError("hot_expert_token_window requires hot_experts_per_layer")
    overlap = _boolean(config.get("hot_expert_backward_overlap", False), f"{label}.hot_expert_backward_overlap")
    if overlap and not token_window:
        raise ValueError("hot_expert_backward_overlap requires a positive hot_expert_token_window")
    if hot or control:
        if full_weight_storage != "packed" or not (gpu_recompute and cpu_recompute):
            raise ValueError("hot_experts_per_layer requires packed storage and both activation recomputes")
        if hot != "auto" and hot > placement["routed_experts_per_moe_layer"]:
            raise ValueError("hot_experts_per_layer exceeds the routed expert count")
        if integer(config.get("world_size", 1), f"{label}.world_size") < 2:
            raise ValueError("hot_experts_per_layer requires multiple ranks on one host")
    if full_weight_storage == "packed":
        if pools != 1:
            raise ValueError(
                f"{label}.kt_full_weight_storage='packed' requires kt_threadpool_count == 1 (got {pools})"
            )
        if scope != "full" or placement["gpu"]["count"] != 0:
            raise ValueError(
                f"{label}.kt_full_weight_storage='packed' requires full training scope and 0 GPU routed experts"
            )
    bf16_restore_threads = (
        integer(config["bf16_restore_threads"], f"{label}.bf16_restore_threads", 1, 256)
        if config.get("bf16_restore_threads") is not None
        else None
    )
    if "bf16_restore_threads" in config and config["bf16_restore_threads"] is None:
        raise ValueError(f"{label}.bf16_restore_threads must be a positive integer when specified")
    publication = fields(
        config.get("publication", {}),
        f"{label}.publication",
        ("producer_hash_workers", "mode", "nonexpert_transport"),
    )
    pub_mode = require(
        publication.get("mode", "audit"),
        f"{label}.publication.mode",
        ("audit", "production"),
    )
    nonexpert_transport = require(
        publication.get("nonexpert_transport", "disk"),
        f"{label}.publication.nonexpert_transport",
        ("disk", "shm"),
    )
    if nonexpert_transport == "shm" and not streaming:
        raise ValueError(
            f"{label}.publication.nonexpert_transport='shm' requires stream_cpu_expert_publication=true"
        )
    configured_workers = validate_workers(publication.get("producer_hash_workers", 1))
    hash_workers, hash_source = resolve_hash_workers(configured_workers)
    if hash_source != "environment":
        hash_source = "yaml" if "producer_hash_workers" in publication else "default"
    kt_num_threads = integer(config.get("kt_num_threads", 48), f"{label}.kt_num_threads")
    update_opt = plan_update_optimization(config.get("update_optimization", {}), kt_num_threads)
    precision = fields(config.get("precision", {}), f"{label}.precision", ("gpu", "cpu_expert"))
    modes = {}
    for role in ("gpu", "cpu_expert"):
        mode_label = f"{label}.precision.{role}"
        mode = fields(precision.get(role, {}), mode_label, ("keep_fp32_master", "adam_state_dtype"))
        modes[role] = {
            "keep_fp32_master": _boolean(mode.get("keep_fp32_master", True), f"{mode_label}.keep_fp32_master"),
            "adam_state_dtype": require(mode.get("adam_state_dtype", "float32"),
                                        f"{mode_label}.adam_state_dtype", ("float32", "bfloat16")),
        }
    gp_label = f"{label}.gradient_parking"
    gp = fields(config.get("gradient_parking", {}), gp_label,
                ("enabled", "overlap", "min_sequence_length", "chunk_size_mb"))
    parking_enabled = _boolean(gp.get("enabled", False), f"{gp_label}.enabled")
    parking = {
        "enabled": parking_enabled,
        # Enabling parking selects overlapped copies on every microbatch.
        "overlap": _boolean(gp.get("overlap", parking_enabled), f"{gp_label}.overlap"),
        "min_sequence_length": integer(gp.get("min_sequence_length", 1), f"{gp_label}.min_sequence_length"),
        "chunk_size_mb": integer(gp.get("chunk_size_mb", 16), f"{gp_label}.chunk_size_mb", 1, 256),
    }
    if parking["overlap"] and not parking["enabled"]:
        raise ValueError("gradient_parking.overlap requires gradient_parking.enabled=true")
    accumulation = require(config.get("gradient_accumulation_dtype", "float32"),
                           f"{label}.gradient_accumulation_dtype", ("bfloat16", "float32"))
    if accumulation == "float32" and not modes["gpu"]["keep_fp32_master"]:
        raise ValueError("GPU FP32 accumulation requires keep_fp32_master=true on the native FSDP2 path")
    if retire_bf16 and not modes["cpu_expert"]["keep_fp32_master"]:
        raise ValueError("retire_actor_bf16_compute_copy requires a CPU expert FP32 master for restoration")
    if retire_bf16 and modes["cpu_expert"]["adam_state_dtype"] != "float32":
        raise ValueError("retire_actor_bf16_compute_copy requires CPU expert FP32 Adam m/v")
    return {
        "publication": {
            "mode": pub_mode,
            "nonexpert_transport": nonexpert_transport,
            "producer_hash_workers": hash_workers,
            "producer_hash_workers_source": hash_source,
        },
        "update_optimization": update_opt,
        **({"gradient_parking": parking} if parking["enabled"] else {}),
        **({"defer_optimizer_restore": True} if defer_optimizer else {}),
        **({"hot_experts_per_layer": hot} if hot else {}),
        **({"hot_expert_control": True} if control else {}),
        **({"hot_expert_token_window": token_window} if token_window else {}),
        **({"hot_expert_backward_overlap": True} if overlap else {}),
        "reclaim_actor_packed_pages": reclaim_packed,
        "retire_actor_bf16_compute_copy": retire_bf16,
        "bf16_restore_threads": bf16_restore_threads if bf16_restore_threads is not None else kt_num_threads,
        "stream_cpu_expert_publication": streaming,
        "exclusive_cpu_packed_weights": exclusive,
        "retire_cpu_gradients_during_rollout": retire,
        "parking_slab_mib": integer(config.get("parking_slab_mib", 0), f"{label}.parking_slab_mib", 0, 512),
        "offload_gpu_state_during_rollout": offload,
        "ppo_mini_batch_size": (integer(config["ppo_mini_batch_size"], f"{label}.ppo_mini_batch_size")
                                if "ppo_mini_batch_size" in config else None),
        "ppo_epochs": integer(config.get("ppo_epochs", 1), f"{label}.ppo_epochs"),
        "shuffle": config.get("shuffle", False),
        "data_loader_seed": integer(config.get("data_loader_seed", 42), f"{label}.data_loader_seed", 0),
        "backend": "HF/FSDP2 + KT SFT",
        "strategy": strategy,
        "world_size": integer(config.get("world_size", 1), f"{label}.world_size"),
        "training_scope": scope,
        "learning_rate": learning_rate,
        "nonexpert_parameter_dtype": require(config.get('nonexpert_parameter_dtype', 'float32'),
            f'{label}.nonexpert_parameter_dtype', ('float32',)),
        'mixed_precision_policy': {'param_dtype': 'bfloat16', 'reduce_dtype': require(config.get('reduce_dtype', 'float32'), f'{label}.reduce_dtype', ('bfloat16', 'float32'))},
        'gradient_accumulation_dtype': accumulation,
        'gpu_shard_dtype': accumulation,
        'precision': modes,
        'cpu_expert_optimizer': {'name': 'KTRL MasterAdamW',
            'master_dtype': 'float32' if modes['cpu_expert']['keep_fp32_master'] else None,
            'moment_dtype': modes['cpu_expert']['adam_state_dtype'], 'compute_copy_dtype': 'bfloat16',
            'gradient_buffer_dtype': 'bfloat16', 'device': 'cpu'},
        "fsdp_api": "torch.distributed.fsdp.fully_shard",
        "kt_loader": "kt_kernel.sft.wrapper.load_kt_model",
        "native_source": "kt-kernel/python/sft/wrapper.py",
        "kt_config": {
            "kt_backend": "AMXBF16",
            "kt_expert_weight_format": "bf16",
            "kt_train_mode": scope,
            "kt_num_gpu_experts": placement["gpu"]["count"],
            "kt_num_threads": kt_num_threads,
            "kt_threadpool_count": pools,
            "kt_tp_enabled": pools > 1,
            "kt_activation_policy": {
                "gpu": "recompute" if gpu_recompute else "retain",
                "cpu": "recompute" if cpu_recompute else "retain",
            },
            "kt_packed_weight_allocator": "mmap_slab" if reclaim_packed else "legacy",
            "kt_full_weight_storage": full_weight_storage,
        },
        "expert_placement": placement,
        "ownership_target": {
            "cpu": "KT routed expert weights, gradients and optimizer state on the rank-0 owner",
            "gpu": "FSDP2-managed non-expert parameters including attention, router and shared path",
        },
    }
