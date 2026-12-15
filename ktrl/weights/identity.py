"""Immutable publication identity supporting audit (full SHA256) and production (inventory-only) modes."""

import hashlib
import json
import math
from pathlib import Path

from .nonexpert_shm import (
    compute_nonexpert_shm_sha256,
    read_safetensors_header_inventory,
    stat_nonexpert_shm,
    validate_nonexpert_shm_descriptor,
)
from .publication_trace import publication_span, profiled

PUBLICATION_MODES = ("audit", "production")


def sha256(path):
    h = hashlib.sha256()
    with publication_span("publication_file_sha256", path=str(path)):
        with Path(path).open("rb") as handle:
            for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
                h.update(block)
    return h.hexdigest()


def _canonical_json_bytes(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _build_expert_inventory(index: dict) -> dict | None:
    layers_raw = index.get("layers")
    if not isinstance(layers_raw, dict) or not layers_raw:
        return None
    layers_out = {}
    proj_count = 0
    total_bytes = 0
    for layer_key in sorted(layers_raw, key=lambda x: int(x) if str(x).isdigit() else str(x)):
        meta = layers_raw[layer_key]
        shapes = meta.get("shapes") if isinstance(meta, dict) else None
        if not isinstance(shapes, dict):
            return None
        layer_entry = {}
        for proj_name in ("gate_proj", "up_proj", "down_proj"):
            if proj_name not in shapes:
                raise ValueError(f"Missing expert projection {proj_name} in layer {layer_key}")
            shape = list(shapes[proj_name])
            if len(shape) != 3 or any(type(d) is not int or d <= 0 for d in shape):
                raise ValueError(f"Invalid expert projection shape for layer {layer_key}.{proj_name}: {shape!r}")
            nbytes = math.prod(shape) * 2  # BF16
            layer_entry[proj_name] = {"shape": shape, "dtype": "BF16", "nbytes": nbytes}
            proj_count += 1
            total_bytes += nbytes
        layers_out[str(layer_key)] = layer_entry
    return {
        "expert_layer_count": len(layers_out),
        "expert_projection_count": proj_count,
        "expert_bytes": total_bytes,
        "expert_layers": layers_out,
    }


def _collect_nonexpert_inventory(path: Path, nonexpert_transport: str) -> list[dict] | None:
    if nonexpert_transport == "shm":
        desc = json.loads((path / "kt_nonexpert_shm.index.json").read_text(encoding="utf-8"))
        validate_nonexpert_shm_descriptor(desc)
        return [
            {
                "name": item["name"],
                "shape": list(item["shape"]),
                "dtype": item["dtype"],
                "nbytes": int(item["nbytes"]),
            }
            for item in desc["tensors"]
        ]
    shards = sorted(path.glob("model*.safetensors"))
    if not shards:
        return None
    rows = []
    for shard in shards:
        parsed = read_safetensors_header_inventory(shard)
        if parsed is None:
            return None
        rows.extend(parsed)
    rows.sort(key=lambda item: item["name"])
    names = [item["name"] for item in rows]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate non-expert tensor names across safetensors shards")
    return rows


def build_publication_inventory(path: Path, index: dict, nonexpert_transport: str) -> tuple[dict | None, str | None]:
    ne_rows = _collect_nonexpert_inventory(path, nonexpert_transport)
    ex_inv = _build_expert_inventory(index)
    if ne_rows is None and ex_inv is None:
        return None, None
    inv = {
        "nonexpert_transport": nonexpert_transport,
        "nonexpert_count": len(ne_rows) if ne_rows is not None else 0,
        "nonexpert_bytes": sum(item["nbytes"] for item in ne_rows) if ne_rows is not None else 0,
        "nonexpert_tensors": ne_rows,
        "expert_layer_count": ex_inv["expert_layer_count"] if ex_inv is not None else len(index.get("layers", {})),
        "expert_projection_count": ex_inv["expert_projection_count"] if ex_inv is not None else None,
        "expert_bytes": ex_inv["expert_bytes"] if ex_inv is not None else None,
        "expert_layers": ex_inv["expert_layers"] if ex_inv is not None else None,
    }
    digest = hashlib.sha256(_canonical_json_bytes(inv)).hexdigest()
    return inv, digest


@profiled("publication_manifest_build")
def build_manifest(path, *, mode=None):
    path = Path(path)
    index = json.loads((path / "kt_full_experts.index.json").read_text(encoding="utf-8"))
    if mode is None:
        mode = index.get("publication_mode", "audit")
    if mode not in PUBLICATION_MODES:
        raise ValueError(f"Unsupported publication mode: {mode!r}")

    streaming = index.get("transport") == "ktrl-bf16-projection-stream-v1"
    has_shm = (path / "kt_nonexpert_shm.index.json").is_file()
    nonexpert_transport = "shm" if has_shm else "disk"

    files = set() if streaming else {entry["file"] for entry in index["layers"].values()}
    if has_shm:
        files.add("kt_nonexpert_shm.index.json")
    else:
        files.update(p.name for p in path.glob("model*.safetensors"))
    files.update(["kt_full_experts.index.json", "trainer_state.json"])
    if not has_shm and (path / "model.safetensors.index.json").exists():
        files.add("model.safetensors.index.json")

    records = {}
    for name in sorted(files):
        file = path / name
        if file.resolve().parent != path.resolve():
            raise ValueError("Unsafe publication filename")
        file_sha = sha256(file) if mode == "audit" else None
        records[name] = dict(bytes=file.stat().st_size, sha256=file_sha)

    nonexpert_shm_sha256 = None
    if has_shm:
        shm_desc = json.loads((path / "kt_nonexpert_shm.index.json").read_text(encoding="utf-8"))
        stat_nonexpert_shm(shm_desc)
        if mode == "audit":
            nonexpert_shm_sha256 = compute_nonexpert_shm_sha256(shm_desc)

    inventory, inventory_digest = build_publication_inventory(path, index, nonexpert_transport)
    step = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))["global_step"]
    manifest = dict(
        version_id=step,
        publication_mode=mode,
        nonexpert_transport=nonexpert_transport,
        publication_nonce=index.get("nonce"),
        files=records,
        nonexpert_shm_sha256=nonexpert_shm_sha256,
        publication_inventory=inventory,
        inventory_digest=inventory_digest,
    )
    raw = _canonical_json_bytes(manifest)
    with (path / "publication-manifest.json").open("xb") as handle:
        handle.write(raw)
    return hashlib.sha256(raw).hexdigest()


@profiled("publication_manifest_validate")
def validate_manifest(path, verify_content=True, *, verify_shm_live=True):
    path = Path(path)
    raw = (path / "publication-manifest.json").read_bytes()
    manifest = json.loads(raw)
    step = json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))["global_step"]
    if type(step) is not int or step < 1 or manifest["version_id"] != step:
        raise ValueError("Invalid policy version")

    mode = manifest.get("publication_mode", "audit")
    if mode not in PUBLICATION_MODES:
        raise ValueError(f"Unsupported manifest publication_mode: {mode!r}")

    index = json.loads((path / "kt_full_experts.index.json").read_text(encoding="utf-8"))
    streaming = index.get("transport") == "ktrl-bf16-projection-stream-v1"
    if streaming and index["version"] != step:
        raise ValueError("Streamed expert policy version differs from the model checkpoint")

    has_shm = (path / "kt_nonexpert_shm.index.json").is_file()
    declared_transport = manifest.get("nonexpert_transport", "shm" if has_shm else "disk")
    if declared_transport not in ("disk", "shm"):
        raise ValueError(f"Unsupported nonexpert_transport: {declared_transport!r}")
    if declared_transport == "shm" and not has_shm:
        raise ValueError("Incomplete publication manifest: missing kt_nonexpert_shm.index.json")

    expected = set() if streaming else {entry["file"] for entry in index["layers"].values()}
    if declared_transport == "shm":
        expected.add("kt_nonexpert_shm.index.json")
    else:
        expected.update(p.name for p in path.glob("model*.safetensors"))
    expected.update(["kt_full_experts.index.json", "trainer_state.json"])
    if declared_transport == "disk" and (path / "model.safetensors.index.json").exists():
        expected.add("model.safetensors.index.json")
    if not expected or not expected.issubset(manifest["files"]):
        raise ValueError("Incomplete publication manifest")

    for name, record in manifest["files"].items():
        file = path / name
        if file.resolve().parent != path.resolve() or file.stat().st_size != record["bytes"]:
            raise ValueError("Publication size/path mismatch")
        if mode == "audit" and verify_content:
            if not record.get("sha256") or sha256(file) != record["sha256"]:
                raise ValueError(f"Publication content changed: {name}")

    if declared_transport == "shm":
        shm_desc = json.loads((path / "kt_nonexpert_shm.index.json").read_text(encoding="utf-8"))
        validate_nonexpert_shm_descriptor(shm_desc)
        if verify_shm_live:
            stat_nonexpert_shm(shm_desc)
            if mode == "audit" and verify_content:
                expected_shm_sha = manifest.get("nonexpert_shm_sha256")
                if not expected_shm_sha or compute_nonexpert_shm_sha256(shm_desc) != expected_shm_sha:
                    raise ValueError("Publication content changed: nonexpert_shm")

    inv = manifest.get("publication_inventory")
    if inv is not None:
        expected_digest = manifest.get("inventory_digest")
        actual_digest = hashlib.sha256(_canonical_json_bytes(inv)).hexdigest()
        if actual_digest != expected_digest:
            raise ValueError("Publication inventory digest mismatch")
        if inv.get("nonexpert_transport") != declared_transport:
            raise ValueError("Publication inventory transport mismatch")
        live_inv, live_digest = build_publication_inventory(path, index, declared_transport)
        if live_inv is None or live_digest != expected_digest:
            raise ValueError("Publication source inventory differs from manifest inventory")

    return step, hashlib.sha256(raw).hexdigest()
