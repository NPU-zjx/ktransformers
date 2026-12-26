"""Standalone HuggingFace BF16 model-only export for KTRL multiturn runs.

Merges FSDP2-sharded GPU non-expert weights (`save_bounded_model(..., transport='disk')`)
and packed/legacy CPU routed expert weights (`save_full_weight_checkpoint`) into a
standard HuggingFace safetensors directory (`model-*.safetensors`,
`model.safetensors.index.json`, `config.json`, tokenizer files) with zero precision
casting (BF16 preserved) and `_original_router` aliases stripped.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import time

from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.distributed as dist

from kt_kernel.sft.checkpoint import save_full_weight_checkpoint
from ktrl.workers.engine.fsdp.actor.bounded_model_save import save_bounded_model

_TOKENIZER_FILES = (
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "special_tokens_map.json",
)


def validate_hf_bf16_export(export_dir: Path, reference_model_dir: Path | None = None) -> dict:
    """Validate HF model-only export completeness and BF16 safetensors headers."""
    export_dir = Path(export_dir)
    if not (export_dir / "config.json").is_file():
        raise RuntimeError(f"Missing config.json in {export_dir}")
    idx_path = export_dir / "model.safetensors.index.json"
    if not idx_path.is_file():
        raise RuntimeError(f"Missing model.safetensors.index.json in {export_dir}")
    index = json.loads(idx_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise RuntimeError(f"Empty weight_map in {idx_path}")

    shard_names = sorted(set(weight_map.values()))
    non_bf16 = []
    seen_keys: set[str] = set()
    total_bytes = 0
    for sname in shard_names:
        spath = export_dir / sname
        if not spath.is_file():
            raise RuntimeError(f"Missing shard {spath}")
        with safe_open(str(spath), framework="pt", device="cpu") as f:
            for k in f.keys():
                seen_keys.add(k)
                sl = f.get_slice(k)
                dt = str(sl.get_dtype())
                if dt != "BF16":
                    non_bf16.append({"key": k, "dtype": dt, "shard": sname})
                numel = 1
                for dim in sl.get_shape():
                    numel *= int(dim)
                total_bytes += numel * 2

    missing = sorted(set(weight_map.keys()) - seen_keys)
    extra = sorted(seen_keys - set(weight_map.keys()))
    router_aliases = sorted(k for k in seen_keys if "._original_router." in k)
    ref_missing = []
    ref_extra = []
    if reference_model_dir is not None:
        ref_dir = Path(reference_model_dir)
        ref_keys: set[str] = set()
        if (ref_dir / "model.safetensors.index.json").is_file():
            ref_keys = set(json.loads((ref_dir / "model.safetensors.index.json").read_text())["weight_map"].keys())
        elif (ref_dir / "model.safetensors").is_file():
            with safe_open(str(ref_dir / "model.safetensors"), framework="pt", device="cpu") as f:
                ref_keys = set(f.keys())
        if ref_keys:
            ref_missing = sorted(ref_keys - seen_keys)
            ref_extra = sorted(seen_keys - ref_keys)

    report = {
        "export_dir": str(export_dir),
        "shard_count": len(shard_names),
        "tensor_count": len(seen_keys),
        "total_bytes": total_bytes,
        "non_bf16_tensors": non_bf16,
        "missing_from_shards": missing,
        "extra_in_shards": extra,
        "router_aliases": router_aliases,
        "ref_missing_keys": ref_missing,
        "ref_extra_keys": ref_extra,
        "passed": (
            not non_bf16
            and not missing
            and not extra
            and not router_aliases
            and not ref_missing
            and not ref_extra
        ),
    }
    if not report["passed"]:
        raise RuntimeError(f"HF BF16 export validation failed: {json.dumps(report, indent=2)}")
    return report


def export_standalone_hf_bf16(
    model,
    wrappers: list,
    source_model_dir: Path,
    target_dir: Path,
) -> dict | None:
    """Export FSDP2 + KT CPU expert model to a standalone HF BF16 directory."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    source_model_dir = Path(source_model_dir)
    target_dir = Path(target_dir)
    t0 = time.monotonic()

    if rank == 0:
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        raw_dir = Path(tempfile.mkdtemp(prefix=".ktrl-hf-raw-", dir=str(target_dir.parent)))
    else:
        raw_dir = None
    if dist.is_initialized():
        obj = [str(raw_dir) if raw_dir is not None else ""]
        dist.broadcast_object_list(obj, src=0)
        raw_dir = Path(obj[0])

    failed = False
    try:
        save_bounded_model(model, raw_dir, wire_bf16=True, transport="disk")
        save_full_weight_checkpoint(wrappers, str(raw_dir))
        if dist.is_initialized():
            dist.barrier()

        if rank != 0:
            return None

        model.config.save_pretrained(str(raw_dir))
        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.mkdir(parents=True, exist_ok=False)

        shutil.copyfile(raw_dir / "config.json", target_dir / "config.json")
        for fname in _TOKENIZER_FILES:
            src_f = source_model_dir / fname
            if src_f.is_file():
                shutil.copyfile(src_f, target_dir / fname)

        index = json.loads((raw_dir / "kt_full_experts.index.json").read_text(encoding="utf-8"))
        if index.get("dtype") != "BF16":
            raise RuntimeError(f"Expected BF16 expert checkpoint, got {index.get('dtype')!r}")
        layers = sorted(index["layers"], key=int)
        total_shards = len(layers) + 1
        weight_map: dict[str, str] = {}
        total_bytes = 0

        # 1. Dense / non-expert weights shard (strip _original_router aliases)
        single_dense = raw_dir / "model.safetensors"
        if single_dense.is_file():
            dense_shards = [single_dense]
        else:
            didx = json.loads((raw_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
            dense_shards = [raw_dir / fn for fn in sorted(set(didx["weight_map"].values()))]

        all_dense_keys: set[str] = set()
        for sp in dense_shards:
            with safe_open(str(sp), framework="pt", device="cpu") as f:
                all_dense_keys.update(f.keys())

        dense: dict[str, torch.Tensor] = {}
        for sp in dense_shards:
            with safe_open(str(sp), framework="pt", device="cpu") as f:
                for k in sorted(f.keys()):
                    if "._original_router." in k:
                        canonical = k.replace("._original_router.", ".gate.")
                        if canonical not in all_dense_keys:
                            raise RuntimeError(f"Missing canonical router key {canonical}")
                        continue
                    t = f.get_tensor(k)
                    if t.dtype != torch.bfloat16:
                        t = t.to(torch.bfloat16)
                    dense[k] = t.contiguous()

        dense_file = f"model-00001-of-{total_shards:05d}.safetensors"
        save_file({k: dense[k] for k in sorted(dense)}, str(target_dir / dense_file), metadata={"format": "pt"})
        for k, v in dense.items():
            weight_map[k] = dense_file
            total_bytes += v.numel() * v.element_size()
        del dense

        # 2. One shard per MoE layer for CPU routed experts
        for pos, layer in enumerate(layers, start=2):
            item = index["layers"][layer]
            shard_file = f"model-{pos:05d}-of-{total_shards:05d}.safetensors"
            tensors: dict[str, torch.Tensor] = {}
            with safe_open(str(raw_dir / item["file"]), framework="pt", device="cpu") as f:
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    mat = f.get_tensor(proj)
                    if mat.dtype != torch.bfloat16:
                        mat = mat.to(torch.bfloat16)
                    for e in range(int(mat.shape[0])):
                        key = f"model.layers.{layer}.mlp.experts.{e}.{proj}.weight"
                        t = mat[e].contiguous()
                        tensors[key] = t
                        weight_map[key] = shard_file
                        total_bytes += t.numel() * t.element_size()
            save_file(tensors, str(target_dir / shard_file), metadata={"format": "pt"})
            del tensors
            (raw_dir / item["file"]).unlink(missing_ok=True)

        hf_index = {
            "metadata": {"total_size": total_bytes},
            "weight_map": {k: weight_map[k] for k in sorted(weight_map)},
        }
        (target_dir / "model.safetensors.index.json").write_text(
            json.dumps(hf_index, indent=2) + "\n", encoding="utf-8"
        )
        validation = validate_hf_bf16_export(target_dir, reference_model_dir=source_model_dir)
        validation["elapsed_s"] = round(time.monotonic() - t0, 3)
        (target_dir / "ktrl-hf-export-validation.json").write_text(
            json.dumps(validation, indent=2) + "\n", encoding="utf-8"
        )
        return validation
    except BaseException:
        failed = True
        raise
    finally:
        if not failed and dist.is_initialized():
            dist.barrier()
        if rank == 0 and raw_dir is not None and raw_dir.exists():
            shutil.rmtree(raw_dir, ignore_errors=True)
