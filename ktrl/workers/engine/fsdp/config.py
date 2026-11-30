"""Resolve the HF/FSDP2 actor's planned GPU shards and KT CPU expert owner."""

from ktrl.configs.fields import fields, integer, require
from ktrl.weights.publication_hash import resolve_hash_workers, validate_workers


def plan_actor(config, placement):
    label = "actor_rollout_ref.actor"
    fields(config, label, (
        "strategy", "world_size", "training_scope", "kt_num_gpu_experts",
        "kt_num_threads", "kt_threadpool_count", "nonexpert_parameter_dtype", "reduce_dtype", "gradient_accumulation_dtype", "learning_rate", "ppo_mini_batch_size", "ppo_epochs", "shuffle", "data_loader_seed", "offload_gpu_state_during_rollout", "retire_cpu_gradients_during_rollout", "parking_slab_mib", "exclusive_cpu_packed_weights", "stream_cpu_expert_publication", "reclaim_actor_packed_pages", "retire_actor_bf16_compute_copy", "bf16_restore_threads", "publication",
    ))
    strategy = require(config.get("strategy", "fsdp2"), f"{label}.strategy", ("fsdp2",))
    scope = require(config.get("training_scope", "full"), f"{label}.training_scope", ("full",))
    pools = integer(config.get("kt_threadpool_count", 1), f"{label}.kt_threadpool_count")
    learning_rate = config.get("learning_rate", 1e-6)
    if type(learning_rate) not in (int, float) or not 0 < learning_rate < float("inf"):
        raise ValueError(f"{label}.learning_rate must be finite and positive")
    if type(config.get("shuffle", False)) is not bool:
        raise ValueError(f"{label}.shuffle must be boolean")
    offload = config.get("offload_gpu_state_during_rollout", False)
    if type(offload) is not bool:
        raise ValueError(f"{label}.offload_gpu_state_during_rollout must be boolean")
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
    bf16_restore_threads = (
        integer(config["bf16_restore_threads"], f"{label}.bf16_restore_threads", 1, 256)
        if config.get("bf16_restore_threads") is not None
        else None
    )
    if "bf16_restore_threads" in config and config["bf16_restore_threads"] is None:
        raise ValueError(f"{label}.bf16_restore_threads must be a positive integer when specified")
    publication = fields(config.get("publication", {}), f"{label}.publication", ("producer_hash_workers",))
    configured_workers = validate_workers(publication.get("producer_hash_workers", 1))
    hash_workers, hash_source = resolve_hash_workers(configured_workers)
    if hash_source != "environment":
        hash_source = "yaml" if "producer_hash_workers" in publication else "default"
    kt_num_threads = integer(config.get("kt_num_threads", 48), f"{label}.kt_num_threads")
    return {
        "publication": {"producer_hash_workers": hash_workers, "producer_hash_workers_source": hash_source},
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
        "nonexpert_parameter_dtype": require(config.get('nonexpert_parameter_dtype','float32'),
            f'{label}.nonexpert_parameter_dtype',('float32',)),
        'mixed_precision_policy':{'param_dtype':'bfloat16','reduce_dtype':require(config.get('reduce_dtype','float32'),f'{label}.reduce_dtype',('bfloat16','float32'))},
        'gradient_accumulation_dtype':require(config.get('gradient_accumulation_dtype','float32'),f'{label}.gradient_accumulation_dtype',('bfloat16','float32')),
        'cpu_expert_optimizer':{'name':'KTRL MasterAdamW','master_dtype':'float32',
            'moment_dtype':'float32','compute_copy_dtype':'bfloat16','gradient_buffer_dtype':'bfloat16','device':'cpu'},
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
            "kt_packed_weight_allocator": "mmap_slab" if reclaim_packed else "legacy",
        },
        "expert_placement": placement,
        "ownership_target": {
            "cpu": "KT routed expert weights, gradients and optimizer state on the rank-0 owner",
            "gpu": "FSDP2-managed non-expert parameters including attention, router and shared path",
        },
    }
