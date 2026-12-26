"""Checks before a publication may change any weight. Nothing here writes, and every TP rank must agree to go on."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import torch.distributed as dist

from ktrl.weights.identity import validate_manifest
from ktrl.weights.nonexpert_shm import validate_nonexpert_shm_descriptor
from ktrl.weights.projection_stream import PROTOCOL
from .checkpoint import ExpertCheckpoint
from .gpu_projection import frequency_layout, layer_id, validate_gpu_methods


@dataclass
class Plan:
    """What will be published, and where it goes in this rank's model."""
    # From the manifest.
    path: Path
    step: int
    manifest_sha256: str
    mode: str                # "audit" or "production"
    transport: str           # Of the non-expert weights: "disk" or "shm"
    nonce: str | None
    inventory: dict | None
    inventory_digest: str | None
    # From the rollout model.
    methods: list            # (expert module, KT method) pairs
    layers: set              # Every expert layer, as strings
    cpu_layers: set          # Layers with at least one CPU expert
    gpu_layers: int          # Number of layers with at least one GPU expert
    gpu_count: int           # GPU experts per layer, on average
    layout: dict | None      # Expert IDs on the GPU, for frequency placement
    reuse_graphs: bool
    # Opened by the structure check.
    index: dict | None = None
    streaming: bool = False  # Experts arrive through shared memory instead of files
    experts: ExpertCheckpoint | None = None
    shm: dict | None = None

    @property
    def policy(self):
        return f"v{self.step}"


def preflight(state, runner, model_path, recapture_cuda_graph):
    """Return (plan, None), or (None, reply) if there is nothing to publish or the publication is refused."""
    path = Path(model_path)
    step, manifest_sha256, error = _check_manifest(state, path)
    errors = state.from_every_rank(error)
    if any(errors):
        return None, (False, f"Publication preflight failed: {errors}")

    manifest = json.loads((path / "publication-manifest.json").read_bytes())
    reply = _check_version(state, path, step, manifest_sha256)
    if reply is not None:
        return None, reply

    plan = _make_plan(state, runner, path, step, manifest_sha256, manifest, recapture_cuda_graph)
    error = None
    try:
        _check_structure(state, runner, plan)
    except Exception as exc:
        error = str(exc)
    errors = state.from_every_rank(error)
    if any(errors):
        return None, (False, f"Publication preflight failed: {errors}")
    return plan, None


def _check_manifest(state, path):
    """Only rank 0 hashes the files. A repeated publication may have removed its shared memory already."""
    repeated, file = False, path / "publication-manifest.json"
    try:
        if file.is_file():
            repeated = not state.failed and state.manifest_sha256 == hashlib.sha256(file.read_bytes()).hexdigest()
    except OSError:
        pass  # validate_manifest reports it.
    try:
        step, manifest_sha256 = validate_manifest(path, verify_content=dist.get_rank() == 0, verify_shm_live=not repeated)
        return step, manifest_sha256, None
    except Exception as exc:
        return None, None, str(exc)


def _check_version(state, path, step, manifest_sha256):
    """Repeats are answered before looking at the CPU experts, which may be retired at this point."""
    if step < 1:
        return False, "Invalid policy step"
    same_path, same_content = state.checkpoint == str(path), state.manifest_sha256 == manifest_sha256
    if same_path and not same_content:
        return False, "Same checkpoint path has changed content"
    if same_path or same_content:
        if state.failed:
            return False, "Service requires recovery"
        return True, "Already published" if same_path else "Already published identical policy content"
    if step <= int(state.policy[1:]):
        return False, "Policy rollback is forbidden"
    if state.failed:
        return False, "Service requires recovery"
    return None


def _make_plan(state, runner, path, step, manifest_sha256, manifest, recapture_cuda_graph):
    gpu_count = state.gpu_budget(runner)
    methods = state.expert_layers(runner)
    return Plan(
        path=path,
        step=step,
        manifest_sha256=manifest_sha256,
        mode=manifest.get("publication_mode", "audit"),
        transport=manifest.get("nonexpert_transport", "disk"),
        nonce=manifest.get("publication_nonce"),
        inventory=manifest.get("publication_inventory"),
        inventory_digest=manifest.get("inventory_digest"),
        methods=methods,
        layers={str(layer_id(module, method)) for module, method in methods},
        cpu_layers={str(m.kt_config.layer_idx) for _, m in methods
                    if m is not None and (not gpu_count or m.num_gpu_experts < m.gpu_experts_mask.numel())},
        gpu_layers=sum(m is None or m.num_gpu_experts > 0 for _, m in methods) if gpu_count else 0,
        gpu_count=gpu_count,
        layout=runner._ktrl_layout if gpu_count else None,
        reuse_graphs=state.graph_guard is not None and not recapture_cuda_graph,
    )


def _check_structure(state, runner, plan):
    """Compare the published files with this rank's model."""
    if plan.reuse_graphs:
        state.graph_guard.verify(runner)
    plan.index = json.loads((plan.path / "kt_full_experts.index.json").read_text(encoding="utf-8"))
    plan.streaming = plan.index.get("transport") == PROTOCOL
    _check_expert_layers(plan)

    if plan.gpu_count:
        if plan.layout != frequency_layout(runner.server_args, plan.methods, plan.gpu_count):
            raise ValueError("Frequency statistics changed since cold load")
        validate_gpu_methods(plan.methods, dist.get_rank(), dist.get_world_size(), plan.gpu_count, plan.index, plan.layout)
    elif any(module.w13_weight.shape[0] for module, _ in plan.methods):
        raise ValueError("Unexpected GPU expert weights in CPU-only rollout")

    if plan.transport == "shm":
        plan.shm = json.loads((plan.path / "kt_nonexpert_shm.index.json").read_text(encoding="utf-8"))
        validate_nonexpert_shm_descriptor(plan.shm)
    _check_nonexpert_names(state, plan)

    if plan.streaming:
        if plan.index.get("version") != plan.step or not state.cpu_retired:
            raise RuntimeError("Stream publication requires the matching version and retired CPU owners")
    else:
        plan.experts = ExpertCheckpoint(plan.path)
        for item in plan.experts.index["layers"].values():
            file = plan.path / item["file"]
            if file.parent != plan.path or file.stat().st_size != item["size_bytes"]:
                raise RuntimeError("Incomplete expert checkpoint")


def _check_expert_layers(plan):
    published = plan.index.get("layers")
    if not isinstance(published, dict) or plan.layers != set(published) or len(plan.layers) != len(plan.methods):
        missing_layers = sorted(plan.layers - set(published or ()))
        extra_layers = sorted(set(published or ()) - plan.layers)
        raise ValueError(
            f"Published CPU expert layers do not match the rollout model: "
            f"missing={missing_layers}, extra={extra_layers}"
        )
    if not plan.streaming:
        return
    for module, method in plan.methods:
        layer = str(layer_id(module, method))
        meta = published[layer]
        shapes = meta.get("shapes") if isinstance(meta, dict) else None
        if not isinstance(shapes, dict):
            raise ValueError(f"Missing shapes in expert layer {layer}")
        for name in ("gate_proj", "up_proj", "down_proj"):
            if name not in shapes:
                raise ValueError(f"Missing projection {name} in expert layer {layer}")
            if method is not None and method.wrapper is not None:
                w = method.wrapper
                expected = (
                    [w.num_experts, w.hidden_size, w.moe_intermediate_size]
                    if name == "down_proj"
                    else [w.num_experts, w.moe_intermediate_size, w.hidden_size]
                )
                if list(shapes[name]) != expected:
                    raise ValueError(f"Projection shape mismatch for layer {layer}.{name}: {shapes[name]} vs {expected}")


def _check_nonexpert_names(state, plan):
    if plan.inventory is None or plan.inventory.get("nonexpert_tensors") is None:
        return
    published = {item["name"] for item in plan.inventory["nonexpert_tensors"]}
    if not published:
        raise ValueError("Publication inventory lists zero non-expert tensors")
    if state.expected_nonexpert_names is not None and not state.expected_nonexpert_names.issubset(published):
        missing = sorted(state.expected_nonexpert_names - published)
        raise ValueError(f"Non-expert publication inventory missing required model tensors: {missing}")
