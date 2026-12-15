"""KTRL-owned bounded model-only writer supporting disk (A0/A1) and bounded /dev/shm (A2) transport."""
import json
import math
import os
from pathlib import Path
import struct
import time
import uuid

import torch
import torch.distributed as dist

from ktrl.weights.nonexpert_shm import (
    NONEXPERT_SHM_PREFIX,
    NONEXPERT_SHM_PROTOCOL,
    is_valid_nonce,
    register_nonexpert_shm,
    unlink_nonexpert_shm_path,
)
from ktrl.weights.publication_sync import BoundedSync
from ktrl.weights.publication_trace import publication_span, profiled

DTYPES = {
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
    torch.float64: "F64",
}


@profiled("writer_error_broadcast")
def _root_error(error):
    row = [error]
    dist.broadcast_object_list(row, src=0)
    if row[0] is not None:
        raise RuntimeError("Bounded model save failed: " + row[0])


def _write_all(fd, data, offset):
    view = memoryview(data).cast("B")
    while view:
        written = os.pwrite(fd, view, offset)
        if written <= 0:
            raise OSError("No progress writing model shard")
        offset += written
        view = view[written:]


@profiled("bounded_model_save")
def save_bounded_model(
    model,
    output,
    *,
    rank_chunk_bytes=16 * 2**20,
    reclaim=True,
    wire_bf16=False,
    transport="disk",
    nonce=None,
):
    """Save FSDP2 Shard(0)/Replicate non-expert tensors without constructing a full state copy.

    transport='disk' (default): writes model.safetensors with BoundedSync / fsync / os.replace.
    transport='shm' (Phase 2 A2): writes safetensors layout directly into bounded
    /dev/shm/ktrl-nonexpert-<nonce> (0o600, O_EXCL|O_NOFOLLOW) and writes atomic
    kt_nonexpert_shm.index.json without disk fdatasync/fsync overhead.
    """
    if transport not in ("disk", "shm"):
        raise ValueError(f"Unsupported non-expert transport: {transport!r}")
    if nonce is not None and not is_valid_nonce(nonce):
        raise ValueError(f"Invalid non-expert SHM nonce: {nonce!r}")
    if type(rank_chunk_bytes) is not int or not 0 < rank_chunk_bytes <= 16 * 2**20:
        raise ValueError("Rank model-save chunk must be positive and at most 16 MiB")
    sync_bytes = int(os.environ.get("KTRL_PUBLICATION_SYNC_BYTES", "0"))
    if not 0 <= sync_bytes <= 256 * 2**20:
        raise ValueError("Publication sync threshold must be between 0 and 256 MiB")
    reuse_staging = os.environ.get("KTRL_PUBLICATION_REUSE_STAGING", "0")
    if reuse_staging not in ("0", "1"):
        raise ValueError("Publication staging flag must be 0 or 1")
    for layer in getattr(model, "_kt_wrappers", ()):
        backend = getattr(layer, "wrapper", None)
        if backend is not None and getattr(backend, "_bf16_compute_retired", False):
            raise RuntimeError("Refusing bounded model save while Actor CPU BF16 compute copy is retired")

    output = Path(output)
    rank, world = dist.get_rank(), dist.get_world_size()
    started = time.monotonic()
    values = model.state_dict(keep_vars=True)
    parameter_names = set(dict(model.named_parameters()))
    tensors = {name: value for name, value in values.items() if ".experts." not in name}
    metadata, descriptions, inventory_rows, offset = {}, [], [], 0
    for name in sorted(tensors):
        value = tensors[name]
        if not isinstance(value, torch.Tensor) or value.dtype not in DTYPES:
            raise ValueError("Unsupported model state entry: " + name)
        shape, mode = list(value.shape), "replicate"
        local = value.to_local() if hasattr(value, "to_local") else value
        if hasattr(value, "placements"):
            placements = value.placements
            if len(placements) != 1 or type(placements[0]).__name__ not in ("Shard", "Replicate"):
                raise ValueError("Unsupported model save DTensor layout: " + name)
            if type(placements[0]).__name__ == "Shard":
                if placements[0].dim != 0:
                    raise ValueError("Bounded model save requires Shard(0): " + name)
                mode = "shard0"
            if value.device_mesh.mesh.flatten().tolist() != list(range(world)):
                raise ValueError("Bounded save requires the complete ordered actor mesh")
        if not local.is_contiguous():
            raise ValueError("Noncontiguous state cannot be copied within the bounded budget: " + name)
        wire_dtype = (
            torch.bfloat16
            if wire_bf16 and name in parameter_names and value.is_floating_point()
            else value.dtype
        )
        wire_itemsize = torch.empty((), dtype=wire_dtype).element_size()
        size = math.prod(shape) * wire_itemsize
        metadata[name] = dict(dtype=DTYPES[wire_dtype], shape=shape, data_offsets=[offset, offset + size])
        descriptions.append(
            dict(name=name, shape=shape, dtype=str(value.dtype), wire_dtype=DTYPES[wire_dtype], mode=mode)
        )
        inventory_rows.append(
            dict(name=name, shape=shape, dtype=DTYPES[wire_dtype], nbytes=size, data_offsets=[offset, offset + size])
        )
        offset += size

    descriptions_all = [None] * world
    dist.all_gather_object(descriptions_all, descriptions)
    if any(item != descriptions for item in descriptions_all):
        raise ValueError("Model save schemas differ between ranks")

    metadata["__metadata__"] = dict(format="pt")
    encoded = json.dumps(metadata, separators=(",", ":")).encode()
    encoded += b" " * ((-len(encoded)) % 8)
    data_start = 8 + len(encoded)
    total_size = data_start + offset

    fd, error, temporary, shm_path, shm_nonce, syncer, staging = None, None, None, None, None, None, None
    shm_committed = False
    if rank == 0:
        try:
            output.mkdir(parents=True, exist_ok=True)
            if transport == "shm":
                shm_nonce = nonce or uuid.uuid4().hex
                shm_path = NONEXPERT_SHM_PREFIX + shm_nonce
                fd = os.open(shm_path, os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW, 0o600)
                _write_all(fd, struct.pack("<Q", len(encoded)) + encoded, 0)
                os.ftruncate(fd, total_size)
            else:
                temporary = output / ("model-" + uuid.uuid4().hex + ".safetensors.tmp")
                fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                _write_all(fd, struct.pack("<Q", len(encoded)) + encoded, 0)
                os.ftruncate(fd, total_size)
                if sync_bytes:
                    syncer = BoundedSync(fd, sync_bytes, reclaim=reclaim)
                    syncer.record_write(0, data_start)
        except BaseException as exc:
            error = repr(exc)
            if fd is not None:
                os.close(fd)
                fd = None
            if temporary is not None:
                temporary.unlink(missing_ok=True)
            if shm_path is not None:
                unlink_nonexpert_shm_path(shm_path)
                shm_path = None
    _root_error(error)

    written_bytes, operations = 0, 0
    try:
        for description in descriptions:
            name, mode, shape = description["name"], description["mode"], description["shape"]
            value = tensors[name]
            local = (value.to_local() if hasattr(value, "to_local") else value).detach().view(-1)
            wire_dtype = next(dtype for dtype, label in DTYPES.items() if label == description["wire_dtype"])
            itemsize = torch.empty((), dtype=wire_dtype).element_size()
            full_elements = math.prod(shape)
            if full_elements == 0:
                continue
            row_elements = math.prod(shape[1:]) if shape else 1
            per_rank = math.ceil(shape[0] / world) * row_elements if mode == "shard0" else full_elements
            capacity = min(rank_chunk_bytes // itemsize, per_rank)
            rounds = math.ceil(per_rank / capacity)
            for chunk in range(rounds):
                begin = chunk * capacity
                if mode == "shard0":
                    send = torch.zeros(capacity, dtype=wire_dtype, device=local.device)
                    valid = max(0, min(capacity, local.numel() - begin))
                    if valid:
                        send[:valid].copy_(local[begin : begin + valid])
                    gathered = [torch.empty_like(send) for _ in range(world)] if rank == 0 else None
                    with publication_span("writer_gather", bytes=capacity * itemsize, source_mode=mode):
                        dist.gather(send, gather_list=gathered, dst=0)
                else:
                    gathered = [local[begin : begin + capacity]] if rank == 0 else None
                error = None
                if rank == 0:
                    try:
                        for source_rank, buffer in enumerate(gathered):
                            logical = source_rank * per_rank + begin if mode == "shard0" else begin
                            count = max(0, min(capacity, per_rank - begin, full_elements - logical))
                            if not count:
                                continue
                            part = buffer[:count]
                            if part.device.type == "cuda" or part.dtype != wire_dtype:
                                pinned = part.device.type == "cuda"
                                if reuse_staging == "1":
                                    if staging is None or staging.is_pinned() != pinned:
                                        staging = torch.empty(
                                            rank_chunk_bytes, dtype=torch.uint8, device="cpu", pin_memory=pinned
                                        )
                                    cpu = staging[: count * itemsize].view(wire_dtype)
                                else:
                                    cpu = torch.empty(count, dtype=wire_dtype, device="cpu", pin_memory=pinned)
                                with publication_span("writer_to_cpu", bytes=count * itemsize):
                                    cpu.copy_(part, non_blocking=False)
                            else:
                                cpu = part
                            file_offset = data_start + metadata[name]["data_offsets"][0] + logical * itemsize
                            span_name = "writer_shm_pwrite" if transport == "shm" else "writer_pwrite"
                            with publication_span(span_name, offset=file_offset, bytes=count * itemsize):
                                _write_all(fd, cpu.view(torch.uint8).numpy(), file_offset)
                            if transport == "disk":
                                if syncer is not None:
                                    syncer.record_write(file_offset, count * itemsize)
                                    syncer.maybe_sync()
                                else:
                                    with publication_span("writer_fdatasync_legacy"):
                                        os.fdatasync(fd)
                                    if reclaim:
                                        with publication_span(
                                            "writer_fadvise_legacy", offset=file_offset, bytes=count * itemsize
                                        ):
                                            os.posix_fadvise(
                                                fd, file_offset, count * itemsize, os.POSIX_FADV_DONTNEED
                                            )
                            written_bytes += count * itemsize
                            operations += 1
                            del cpu, part
                    except BaseException as exc:
                        error = repr(exc)
                _root_error(error)
                del gathered
                if mode == "shard0":
                    del send

        error = None
        if rank == 0:
            try:
                if transport == "shm":
                    os.close(fd)
                    fd = None
                    index_target = output / "kt_nonexpert_shm.index.json"
                    if index_target.exists():
                        raise ValueError("Refuse to replace an existing published non-expert SHM index")
                    descriptor = {
                        "transport": NONEXPERT_SHM_PROTOCOL,
                        "nonce": shm_nonce,
                        "shm_path": shm_path,
                        "size_bytes": total_size,
                        "header_bytes": data_start,
                        "tensors": inventory_rows,
                    }
                    tmp_index = index_target.with_suffix(".tmp")
                    with tmp_index.open("x", encoding="utf-8") as stream:
                        json.dump(descriptor, stream, sort_keys=True, separators=(",", ":"))
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(tmp_index, index_target)
                    register_nonexpert_shm(output, shm_path)
                    shm_committed = True
                else:
                    if syncer is not None:
                        syncer.finish(total_size)
                    else:
                        with publication_span("writer_final_fsync", bytes=total_size):
                            os.fsync(fd)
                    os.close(fd)
                    fd = None
                    if (output / "model.safetensors").exists():
                        raise ValueError("Refuse to replace an existing published model")
                    os.replace(temporary, output / "model.safetensors")
                    directory = os.open(output, os.O_RDONLY | os.O_DIRECTORY)
                    try:
                        os.fsync(directory)
                    finally:
                        os.close(directory)
            except BaseException as exc:
                error = repr(exc)
        _root_error(error)
    finally:
        if fd is not None:
            os.close(fd)
        if rank == 0 and temporary is not None:
            temporary.unlink(missing_ok=True)
        if rank == 0 and shm_path is not None and not shm_committed:
            unlink_nonexpert_shm_path(shm_path)

    return dict(
        bytes=written_bytes,
        write_operations=operations,
        seconds=time.monotonic() - started,
        rank_chunk_bytes=rank_chunk_bytes,
        reclaim_new_ranges=reclaim,
        wire_bf16_parameters=wire_bf16,
        transport=transport,
        shm_path=shm_path,
        nonexpert_tensor_count=len(inventory_rows),
        sync_policy=(
            dict(mode="shm")
            if transport == "shm"
            else (syncer.stats() if syncer is not None else dict(mode="legacy"))
        ),
        reused_staging=reuse_staging == "1",
        scope="model-only nonexpert tensors; no optimizer/scheduler persistence",
    )
