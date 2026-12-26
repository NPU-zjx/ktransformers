"""Static KT rollout. Only rank zero owns the producer socket."""

from contextlib import contextmanager
import mmap
import os
import stat

import torch
import torch.distributed as dist

from ktrl.weights.projection_stream import NAMES, PROTOCOL


def layer_id(module, method):
    """Native SGLang layers have no KT method or CPU owner."""
    return module.layer_id if method is None else method.kt_config.layer_idx


def native_gpu_layers(model, count):
    """Bind the actual Qwen3 FusedMoE modules without replacing their methods."""
    config = model.config
    if (type(model).__name__ != "Qwen3MoeForCausalLM" or config.num_experts != count
            or len(model.model.layers) != config.num_hidden_layers):
        raise ValueError("Native rollout needs the complete Qwen3 MoE model")
    result = []
    for idx, block in enumerate(model.model.layers):
        module = block.mlp.experts
        if (module.layer_id != idx or module.num_experts != count
                or module.num_local_experts != count or module.moe_ep_size != 1):
            raise ValueError("Native rollout requires all experts in logical order and EP=1")
        result.append((module, None))
    return result


def frequency_layout(args, methods, budget):
    """Ask KT for the expected IDs. Never infer them from the mean budget."""
    if getattr(args, "kt_expert_placement_strategy", None) != "frequency":
        return None
    from kt_kernel import generate_gpu_experts_masks
    from ktrl.configs.placement import activation_counts

    layers = len(methods)
    experts = methods[0][1].gpu_experts_mask.numel()
    freq, checksum = activation_counts(args.init_expert_location, layers, experts, budget)
    masks = generate_gpu_experts_masks(freq, layers * budget)
    ids = {str(i): row.nonzero().flatten().tolist() for i, row in enumerate(masks)}
    if sum(map(len, ids.values())) != layers * budget:
        raise ValueError("KT returned an inconsistent GPU budget")
    return {"activation_sha256": checksum, "gpu_ids": ids}


def check_layout(module, method, rank, world, count, shapes=None, expected_ids=None):
    """Only standard, unshuffled BF16 Qwen3 TP weights are supported by readback."""
    if method is None:
        gpu = module.quant_method
        if (expected_ids is not None or module.moe_tp_rank != rank or module.moe_tp_size != world
                or module.num_local_experts != count or module.num_experts != count
                or module.moe_ep_size != 1 or getattr(gpu, "load_up_proj_weight_first", False)):
            raise ValueError("Unexpected native GPU TP layout")
    else:
        cfg, gpu = method.kt_config, method.gpu_method
        if (cfg.method != "BF16" or cfg.kt_enable_dynamic_expert_update
                or cfg.gpu_prefill_token_threshold or cfg.expert_lora_path):
            raise ValueError("GPU expert publication needs static unshuffled BF16 KT weights")
    if (type(gpu).__name__ != "UnquantizedFusedMoEMethod"
            or torch.version.hip or os.environ.get("SGLANG_KT_BYPASS_GPU_MOE") == "1"
            or any(getattr(gpu, key, False) for key in (
                "use_triton_kernels", "use_flashinfer_trtllm_moe", "use_flashinfer_cutlass"
            )) or getattr(method, "load_up_proj_weight_first", False)):
        raise ValueError("GPU expert publication needs static unshuffled BF16 KT weights")
    if method is None:
        _check_tensors(module, count, count, world, shapes)
        return
    total = method.gpu_experts_mask.numel()
    if expected_ids is None and not 0 < count <= total:
        raise ValueError("Invalid GPU expert count")
    if expected_ids is not None:
        count = len(expected_ids)
    slots = torch.arange(count, dtype=torch.int32, device="cpu")
    ids = slots if expected_ids is None else torch.tensor(expected_ids, dtype=torch.int32, device="cpu")
    to_gpu = torch.full((total,), -1, dtype=torch.int32, device="cpu")
    to_gpu[ids.long()] = slots
    mask = to_gpu >= 0
    if (method.tp_rank != rank or method.num_gpu_experts != count
            or not torch.equal(method.gpu_experts_mask, mask)
            or not torch.equal(method.logical_to_gpu_index.cpu(), to_gpu)
            or not torch.equal(method.gpu_index_to_logical.cpu(), ids)
            or not torch.equal(method.logical_to_gpu_index_cuda.cpu(), to_gpu)
            or not torch.equal(method.gpu_experts_mask_cuda.cpu(), mask)):
        raise ValueError("GPU expert publication needs the planned static placement on every TP rank")
    if count < total and rank == 0:
        wrapper = method.wrapper
        if (wrapper is None or wrapper.num_experts != total or wrapper.method != "BF16"
                or not torch.equal(wrapper.gpu_experts_mask, mask)):
            raise ValueError("Missing or inconsistent CPU expert owner")
    _check_tensors(module, count, total, world, shapes)


def _check_tensors(module, count, total, world, shapes):
    w13, w2 = module.w13_weight, module.w2_weight
    experts, hidden, shard = w2.shape
    if (experts != count or not hidden or not shard or w13.shape != (count, 2 * shard, hidden)
            or any(t.dtype != torch.bfloat16 or not t.is_cuda or not t.is_contiguous()
                   for t in (w13, w2))):
        raise ValueError("Unsupported fused GPU expert layout")
    if shapes is not None and shapes != {
        "gate_proj": [total, shard * world, hidden],
        "up_proj": [total, shard * world, hidden],
        "down_proj": [total, hidden, shard * world],
    }:
        raise ValueError("Actor projection shapes do not match GPU TP shards")


def validate_gpu_methods(methods, rank, world, count, index=None, layout=None):
    from sglang.srt.eplb.expert_location_dispatch import get_global_expert_location_metadata
    metadata = get_global_expert_location_metadata()
    mapping = getattr(metadata, "physical_to_logical_map_cpu", None)
    native_disk = (index is not None and "transport" not in index
                   and index.get("format") == "kt_full_experts" and index.get("dtype") == "BF16"
                   and all(method is None for _, method in methods))
    if not methods or (index is not None and index.get("transport") != PROTOCOL and not native_disk):
        raise ValueError("Missing KT methods or projection stream")
    for module, method in methods:
        layer = layer_id(module, method)
        total = module.num_experts if method is None else method.gpu_experts_mask.numel()
        if mapping is not None and not torch.equal(mapping[layer].cpu(), torch.arange(total, device="cpu")):
            raise ValueError("EPLB remapping is unsupported for GPU expert publication")
        shapes = None if index is None else index["layers"][str(layer)]["shapes"]
        ids = layout["gpu_ids"][str(layer)] if layout is not None else None
        check_layout(module, method, rank, world, count, shapes, ids)


def tp_views(module, source, projection, rank, world, ids=None):
    """Gate and up share w13 along rows. Down partitions the input columns."""
    axis = 2 if projection == 2 else 1
    width, remainder = divmod(source.size(axis), world)
    if remainder or not 0 <= rank < world or projection not in (0, 1, 2):
        raise ValueError("Invalid expert TP partition")
    target = (module.w2_weight if projection == 2 else
              module.w13_weight.narrow(1, projection * width, width))
    shard = source.narrow(axis, rank * width, width)
    shard = shard[:target.size(0)] if ids is None else shard.index_select(0, ids)
    if target.shape != shard.shape or target.dtype != shard.dtype:
        raise ValueError("Expert TP shard mismatch")
    return target, shard


@contextmanager
def shared_slots(index, receiver, group, world):
    nonce = index["nonce"]
    size, slots = index["slot_bytes"], index.get("slot_count", 1)
    if (len(nonce) != 32 or any(c not in "0123456789abcdef" for c in nonce)
            or index["slot"] != "/dev/shm/ktrl-" + nonce or not 1 <= slots <= 4
            or not 0 < size <= 384 * 2**20):
        raise ValueError("Invalid GPU publication slot")
    # Compare the actual inodes with the receiver, not only path strings.
    fd = receiver.fd if receiver else os.open(index["slot"], os.O_RDONLY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid()
                or info.st_size != size * slots):
            raise ValueError("Invalid shared projection object")
        identity = (info.st_dev, info.st_ino, index["version"], nonce, size, slots)
        peers = [None] * world
        dist.all_gather_object(peers, identity, group=group)
        if any(peer != identity for peer in peers):
            raise RuntimeError("TP ranks mapped different expert streams")
        with mmap.mmap(fd, info.st_size, access=mmap.ACCESS_READ) as mapping:
            yield mapping
    finally:
        if receiver is None:
            os.close(fd)


class _LayerSource:
    """Supply one streamed layer through KT's existing checkpoint loader interface."""

    def __init__(self, layer, tensors):
        self.layer = layer
        self.tensors = tensors

    def load_experts(self, base_key):
        if base_key != f"model.layers.{self.layer}":
            raise KeyError(base_key)
        return {name: list(t.unbind(0)) for name, t in self.tensors.items()}

    def close_all_handles(self):
        pass  # The projection receiver owns the shared slot until load_weights returns.


def _load_cpu(wrapper, load_cpu, tensors, count, receiver, output, state):
    from ktrl.weights.projection_stream import _hash_amx_or_stream_bytes, _verify_streamed_layer, digest

    if wrapper.moe is not None or wrapper.loader is not None:
        raise RuntimeError("CPU expert owner must be retired before publication")
    index, layer = receiver.index, str(wrapper.layer_idx)
    total = wrapper.num_experts
    wrapper._stream_mapping = torch.arange(total, dtype=torch.int64, device="cpu")
    wrapper.loader = _LayerSource(layer, tensors)
    load_cpu(wrapper, wrapper._stream_mapping)
    k = min(wrapper.num_experts_per_tok, total - count)
    candidates = (~wrapper.gpu_experts_mask.cpu().bool()).nonzero().flatten()
    if candidates.numel() != total - count or not k:
        raise RuntimeError("Inconsistent CPU ownership")
    positions = torch.linspace(0, candidates.numel() - 1, k, dtype=torch.float64, device="cpu").long()
    selected = candidates[positions]
    probes = {name: tensor[selected] for name, tensor in tensors.items()}
    _verify_streamed_layer(wrapper.moe, wrapper, probes, selected, index["layers"][layer], output, index)
    if os.environ.get("KTRL_DUMP_LOADED_WEIGHT_DIGESTS") == "1":
        hashes = {name: digest(tensor) for name, tensor in tensors.items()}
        state["amx_layer_digests"][layer] = _hash_amx_or_stream_bytes(wrapper.moe, hashes)
    state["loaded_layers"].add(layer)


@torch.no_grad()
def publish_native_checkpoint(methods, checkpoint, rank, world, load_gpu):
    """Publish a full disk checkpoint to native GPU experts, checking every TP shard."""
    from safetensors import safe_open

    checked = nbytes = 0
    for module, method in methods:
        if method is not None:
            raise ValueError("Disk publication requires native GPU experts")
        layer = str(layer_id(module, method))
        meta = checkpoint.index["layers"][layer]
        path = checkpoint.path / meta["file"]
        if path.parent != checkpoint.path or path.stat().st_size != meta["size_bytes"]:
            raise ValueError("Invalid native expert checkpoint file")
        with safe_open(path, framework="pt", device="cpu") as weights:
            for projection, name in enumerate(NAMES):
                key = name + "_proj"
                source = weights.get_tensor(key)
                if (source.dtype != torch.bfloat16 or list(source.shape) != meta["shapes"][key]
                        or len(source) != module.w2_weight.size(0)):
                    raise ValueError(f"Invalid expert tensor for layer {layer}, {key}")
                load_gpu((f"model.layers.{layer}.mlp.experts.{i}.{key}.weight", source[i])
                         for i in range(len(source)))
                target, shard = tp_views(module, source, projection, rank, world)
                if not torch.equal(target.cpu().view(torch.int16), shard.view(torch.int16)):
                    raise RuntimeError(f"GPU checkpoint mismatch at rank {rank}, layer {layer}, {key}")
                checked += 1
                nbytes += shard.numel() * shard.element_size()
    return checked, nbytes


@torch.no_grad()
def publish_gpu_projections(methods, index, receiver, group, *, load_gpu, load_cpu, output=None, stream_state=None, layout=None):
    """Pass checkpoint names to SGLang and a one-layer source to KT. Verify before ACK."""
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    if (rank == 0) != (receiver is not None):
        raise RuntimeError("Only rank zero can own the expert projection socket")
    checked = nbytes = 0
    # Private to one publication. Native loading and CPU probes complete
    # synchronously before the next layer can overwrite either buffer.
    staging = {}
    with shared_slots(index, receiver, group, world) as mapping:
        for module, method in sorted(methods, key=lambda pair: layer_id(*pair)):
            layer = str(layer_id(module, method))
            shapes = index["layers"][layer]["shapes"]
            count = module.w2_weight.size(0)
            logical = range(count) if layout is None else layout["gpu_ids"][layer]
            ids = None if layout is None else torch.tensor(logical, dtype=torch.long, device="cpu")
            cpu = {} if rank == 0 and count < shapes["gate_proj"][0] else None
            for projection, name in enumerate(NAMES):
                shape = shapes[name + "_proj"]
                ticket = torch.empty(3, dtype=torch.int64, device="cpu")
                if receiver is not None:
                    source = receiver.get(layer, projection)
                    ticket[:] = torch.tensor([int(layer), projection, receiver.active_slot or 0], device="cpu")
                dist.broadcast(ticket, src=0, group=group)
                owner_layer, owner_proj, slot = ticket.tolist()
                if ((owner_layer, owner_proj) != (int(layer), projection)
                        or not 0 <= slot < index.get("slot_count", 1)):
                    raise RuntimeError("Invalid shared projection ticket")
                if receiver is None:
                    source = torch.frombuffer(mapping, dtype=torch.bfloat16,
                                              count=torch.Size(shape).numel(),
                                              offset=slot * index["slot_bytes"]).view(shape)
                if count:
                    load_gpu((f"model.layers.{layer}.mlp.experts.{i}.{name}_proj.weight", source[i])
                             for i in logical)
                    target, shard = tp_views(module, source, projection, rank, world, ids)
                    if not torch.equal(target.cpu().view(torch.int16), shard.view(torch.int16)):
                        raise RuntimeError(f"GPU expert load mismatch at rank {rank}, layer {layer}, {name}")
                    checked += 1
                    nbytes += shard.numel() * shard.element_size()
                    del target, shard
                if cpu is not None:
                    # KT consumes all three projections together. Only the final slot
                    # stays borrowed until its synchronous native load has finished.
                    if projection + 1 < len(NAMES):
                        if name not in staging or staging[name].shape != source.shape:
                            staging[name] = torch.empty_like(source)
                        cpu[name] = staging[name].copy_(source)
                    else:
                        cpu[name] = source
                        _load_cpu(method.wrapper, load_cpu, cpu, count, receiver, output, stream_state)
                        cpu.clear()
                del source
                dist.barrier(group=group)
                if receiver is not None:
                    receiver.ack()
    return checked, nbytes
