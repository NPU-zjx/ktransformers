"""Bounded /dev/shm non-expert weight transport (Phase 2 A2) and safetensors inventory helpers."""

from __future__ import annotations

import atexit
from contextlib import contextmanager
import hashlib
import json
import math
import mmap
import os
from pathlib import Path
import struct
import threading

from .publication_trace import publication_span

NONEXPERT_SHM_PROTOCOL = "ktrl-nonexpert-shm-v1"
NONEXPERT_SHM_PREFIX = "/dev/shm/ktrl-nonexpert-"

SAFETENSORS_DTYPE_BYTES = {
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "I64": 8,
    "I32": 4,
    "I16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
    "F64": 8,
}


def safetensors_to_torch_map():
    import torch
    return {
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I64": torch.int64,
        "I32": torch.int32,
        "I16": torch.int16,
        "I8": torch.int8,
        "U8": torch.uint8,
        "BOOL": torch.bool,
        "F64": torch.float64,
    }


def torch_dtype_to_safetensors(dtype) -> str:
    rev = {v: k for k, v in safetensors_to_torch_map().items()}
    return rev.get(dtype, str(dtype))

_SHM_LOCK = threading.Lock()
_ACTIVE_SHM: dict[str, str] = {}


def is_valid_nonce(nonce: object) -> bool:
    return (
        isinstance(nonce, str)
        and len(nonce) == 32
        and all(ch in "0123456789abcdef" for ch in nonce)
    )


def register_nonexpert_shm(checkpoint: Path | str, shm_path: str) -> None:
    if not isinstance(shm_path, str) or not shm_path.startswith(NONEXPERT_SHM_PREFIX):
        raise ValueError(f"Unsafe non-expert SHM path: {shm_path!r}")
    key = str(Path(checkpoint).resolve())
    with _SHM_LOCK:
        _ACTIVE_SHM[key] = shm_path


def unlink_nonexpert_shm_path(shm_path: str | None) -> bool:
    if not shm_path:
        return False
    if not isinstance(shm_path, str) or not shm_path.startswith(NONEXPERT_SHM_PREFIX):
        raise ValueError(f"Refusing to unlink non-KTRL SHM path: {shm_path!r}")
    try:
        os.unlink(shm_path)
        return True
    except FileNotFoundError:
        return False


def cleanup_nonexpert_shm(checkpoint: Path | str | None) -> bool:
    if checkpoint is None:
        return False
    key = str(Path(checkpoint).resolve())
    with _SHM_LOCK:
        shm_path = _ACTIVE_SHM.pop(key, None)
    if shm_path is None:
        index_path = Path(checkpoint) / "kt_nonexpert_shm.index.json"
        if index_path.is_file():
            try:
                desc = json.loads(index_path.read_text(encoding="utf-8"))
                cand = desc.get("shm_path")
                if isinstance(cand, str) and cand.startswith(NONEXPERT_SHM_PREFIX):
                    shm_path = cand
            except (OSError, json.JSONDecodeError):
                return False
    return unlink_nonexpert_shm_path(shm_path)


def cleanup_all_nonexpert_shm() -> None:
    with _SHM_LOCK:
        paths = list(_ACTIVE_SHM.values())
        _ACTIVE_SHM.clear()
    for path in paths:
        try:
            unlink_nonexpert_shm_path(path)
        except OSError:
            pass


atexit.register(cleanup_all_nonexpert_shm)


def validate_nonexpert_shm_descriptor(desc: dict) -> dict:
    if not isinstance(desc, dict):
        raise ValueError("Non-expert SHM descriptor must be a JSON object")
    if desc.get("transport") != NONEXPERT_SHM_PROTOCOL:
        raise ValueError(f"Unsupported non-expert SHM transport: {desc.get('transport')!r}")
    nonce = desc.get("nonce")
    if not is_valid_nonce(nonce):
        raise ValueError(f"Invalid non-expert SHM nonce: {nonce!r}")
    expected_path = NONEXPERT_SHM_PREFIX + nonce
    if desc.get("shm_path") != expected_path:
        raise ValueError(f"Unsafe or mismatched non-expert SHM path: {desc.get('shm_path')!r}")
    size_bytes = desc.get("size_bytes")
    header_bytes = desc.get("header_bytes")
    if type(size_bytes) is not int or size_bytes <= 8:
        raise ValueError(f"Invalid non-expert SHM size_bytes: {size_bytes!r}")
    if type(header_bytes) is not int or not 8 <= header_bytes <= size_bytes:
        raise ValueError(f"Invalid non-expert SHM header_bytes: {header_bytes!r}")
    tensors = desc.get("tensors")
    if not isinstance(tensors, list) or not tensors:
        raise ValueError("Non-expert SHM descriptor must list non-empty tensors")
    payload_bytes = size_bytes - header_bytes
    seen: set[str] = set()
    for item in tensors:
        if not isinstance(item, dict):
            raise ValueError("Invalid tensor entry in non-expert SHM descriptor")
        name = item.get("name")
        shape = item.get("shape")
        dtype = item.get("dtype")
        nbytes = item.get("nbytes")
        offsets = item.get("data_offsets")
        if not isinstance(name, str) or not name or ".experts." in name or name in seen:
            raise ValueError(f"Invalid or duplicate non-expert tensor name: {name!r}")
        seen.add(name)
        if not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape):
            raise ValueError(f"Invalid shape for {name}: {shape!r}")
        if dtype not in SAFETENSORS_DTYPE_BYTES:
            raise ValueError(f"Unsupported dtype for {name}: {dtype!r}")
        itemsize = SAFETENSORS_DTYPE_BYTES[dtype]
        expected_nbytes = math.prod(shape) * itemsize
        if type(nbytes) is not int or nbytes != expected_nbytes:
            raise ValueError(f"Tensor nbytes mismatch for {name}: {nbytes} vs {expected_nbytes}")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(type(v) is not int for v in offsets)
            or not (0 <= offsets[0] <= offsets[1] <= payload_bytes)
            or (offsets[1] - offsets[0]) != nbytes
        ):
            raise ValueError(f"Invalid data_offsets for {name}: {offsets!r}")
    return desc


def stat_nonexpert_shm(desc: dict) -> os.stat_result:
    validate_nonexpert_shm_descriptor(desc)
    fd = os.open(desc["shm_path"], os.O_RDONLY | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
    finally:
        os.close(fd)
    if st.st_uid != os.getuid() or st.st_size != desc["size_bytes"]:
        raise ValueError(
            f"Non-expert SHM owner/size mismatch for {desc['shm_path']}: "
            f"uid={st.st_uid} (expected {os.getuid()}), size={st.st_size} (expected {desc['size_bytes']})"
        )
    return st


def compute_nonexpert_shm_sha256(desc: dict) -> str:
    validate_nonexpert_shm_descriptor(desc)
    h = hashlib.sha256()
    with publication_span("publication_file_sha256", path=desc["shm_path"]):
        fd = os.open(desc["shm_path"], os.O_RDONLY | os.O_NOFOLLOW)
        try:
            st = os.fstat(fd)
            if st.st_uid != os.getuid() or st.st_size != desc["size_bytes"]:
                raise ValueError("Non-expert SHM owner/size mismatch during hashing")
            with os.fdopen(fd, "rb", closefd=False) as handle:
                for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                    h.update(block)
        finally:
            os.close(fd)
    return h.hexdigest()


def read_safetensors_header_inventory(file_path: Path | str) -> list[dict] | None:
    """Parse non-expert tensor inventory from a safetensors header without reading tensor data.

    Returns None if the file is not a valid safetensors binary (e.g., synthetic unit-test fixtures).
    """
    path = Path(file_path)
    size = path.stat().st_size
    if size < 8:
        return None
    with path.open("rb") as handle:
        raw_len = handle.read(8)
        if len(raw_len) != 8:
            return None
        header_len = struct.unpack("<Q", raw_len)[0]
        if header_len == 0 or 8 + header_len > size or header_len > 64 * 1024 * 1024:
            return None
        header_bytes = handle.read(header_len)
    try:
        header = json.loads(header_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(header, dict):
        return None
    payload_bytes = size - (8 + header_len)
    rows = []
    for name in sorted(header):
        if name == "__metadata__" or ".experts." in name:
            continue
        meta = header[name]
        if not isinstance(meta, dict):
            raise ValueError(f"Malformed safetensors header entry: {name}")
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        offsets = meta.get("data_offsets")
        if (
            dtype not in SAFETENSORS_DTYPE_BYTES
            or not isinstance(shape, list)
            or not isinstance(offsets, list)
            or len(offsets) != 2
        ):
            raise ValueError(f"Malformed safetensors metadata for {name}")
        start, end = offsets
        if type(start) is not int or type(end) is not int or not (0 <= start <= end <= payload_bytes):
            raise ValueError(f"Truncated or invalid safetensors data range for {name}: {offsets} > {payload_bytes}")
        itemsize = SAFETENSORS_DTYPE_BYTES[dtype]
        nbytes = end - start
        if nbytes != math.prod(shape) * itemsize:
            raise ValueError(f"Safetensors byte-count mismatch for {name}: {nbytes} vs {math.prod(shape) * itemsize}")
        rows.append({"name": name, "shape": list(shape), "dtype": dtype, "nbytes": nbytes})
    return rows


@contextmanager
def iter_nonexpert_shm_tensors(desc: dict):
    """Read-only mmap context over /dev/shm/ktrl-nonexpert-<nonce> yielding (name, tensor) pairs."""
    validate_nonexpert_shm_descriptor(desc)
    fd = os.open(desc["shm_path"], os.O_RDONLY | os.O_NOFOLLOW)
    mapping = None
    try:
        st = os.fstat(fd)
        if st.st_uid != os.getuid() or st.st_size != desc["size_bytes"]:
            raise ValueError(
                f"Non-expert SHM owner/size mismatch: uid={st.st_uid}, size={st.st_size} vs {desc['size_bytes']}"
            )
        mapping = mmap.mmap(fd, st.st_size, access=mmap.ACCESS_READ)
        header_len = struct.unpack("<Q", mapping[:8])[0]
        data_start = 8 + header_len
        if data_start != desc["header_bytes"] or data_start > st.st_size:
            raise ValueError(
                f"Non-expert SHM header length mismatch: {data_start} vs {desc['header_bytes']}"
            )
        header = json.loads(mapping[8:data_start].decode("utf-8"))
        header_keys = sorted(k for k in header if k != "__metadata__" and ".experts." not in k)
        desc_keys = sorted(item["name"] for item in desc["tensors"])
        if header_keys != desc_keys:
            missing = sorted(set(desc_keys) - set(header_keys))
            extra = sorted(set(header_keys) - set(desc_keys))
            raise ValueError(f"Non-expert SHM header tensor set mismatch: missing={missing}, extra={extra}")

        def _gen():
            import torch
            st_map = safetensors_to_torch_map()
            for item in desc["tensors"]:
                name = item["name"]
                meta = header[name]
                if (
                    meta["dtype"] != item["dtype"]
                    or list(meta["shape"]) != item["shape"]
                    or list(meta["data_offsets"]) != item["data_offsets"]
                ):
                    raise ValueError(f"Non-expert SHM metadata mismatch for tensor {name}")
                torch_dtype = st_map[item["dtype"]]
                start, end = item["data_offsets"]
                numel = math.prod(item["shape"])
                if numel == 0:
                    tensor = torch.empty(item["shape"], dtype=torch_dtype)
                else:
                    tensor = torch.frombuffer(
                        mapping,
                        dtype=torch_dtype,
                        count=numel,
                        offset=data_start + start,
                    ).view(item["shape"])
                yield name, tensor
                del tensor

        yield _gen()
    finally:
        if mapping is not None:
            mapping.close()
        os.close(fd)
