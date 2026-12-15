"""Resolve shared legacy and explicit per-role routed-expert budgets."""

from .fields import fields, integer, require, uniform_placement


def role_placements(recipe, roles, model):
    label = "expert_placement"
    common = fields(recipe.get(label, {}), label, ("strategy", "gpu_experts_per_layer"))
    require(common.get("strategy", "uniform"), f"{label}.strategy", ("uniform",))
    total = model["routed_experts_per_moe_layer"]
    budgets = {}
    if "gpu_experts_per_layer" in common:
        key = f"{label}.gpu_experts_per_layer"
        budgets[key] = integer(common["gpu_experts_per_layer"], key, 0, total)

    for role in ("actor", "rollout"):
        options = roles.get(role, {})
        path = f"actor_rollout_ref.{role}"
        if not isinstance(options, dict):
            raise ValueError(f"{path} must be a mapping")
        if "kt_num_gpu_experts" in options:
            key = f"{path}.kt_num_gpu_experts"
            budgets[key] = integer(options["kt_num_gpu_experts"], key, 0, total)
        if "kt_expert_placement_strategy" in options:
            require(options["kt_expert_placement_strategy"], f"{path}.kt_expert_placement_strategy", ("uniform", "frequency") if role == "rollout" else ("uniform",))
    if roles.get("rollout", {}).get("kt_expert_placement_strategy") == "frequency":
        count = budgets.get("actor_rollout_ref.rollout.kt_num_gpu_experts", 0)
        if ("gpu_experts_per_layer" in common or budgets.get("actor_rollout_ref.actor.kt_num_gpu_experts", 0)
                or not 0 < count < total):
            raise ValueError("kt_expert_placement_strategy=frequency needs a partial rollout-only budget and a CPU expert Actor")
        require(model["architecture"], "frequency rollout architecture", ("Qwen3MoeForCausalLM",))
        return uniform_placement(total, 0), {
            "policy": "frequency", "budget_scope": "mean_per_layer",
            "routed_experts_per_moe_layer": total,
            "gpu": {"count": count}, "cpu": {"count": total - count},
        }
    # A shared budget remains a constraint on BOTH roles. Opt in to
    # asymmetry only through the rollout field, without a shared budget.
    if "gpu_experts_per_layer" not in common:
        actor = budgets.get("actor_rollout_ref.actor.kt_num_gpu_experts", 0)
        rollout = budgets.get("actor_rollout_ref.rollout.kt_num_gpu_experts", 0)
        if actor == 0 and rollout > 0 and (rollout == total or model["architecture"] == "Qwen3MoeForCausalLM"):
            require(model["architecture"], "GPU expert rollout architecture", ("Qwen3MoeForCausalLM",))
            return uniform_placement(total, 0), uniform_placement(total, rollout)
    if len(set(budgets.values())) > 1:
        raise ValueError(f"Actor and rollout require the same expert placement; conflicting values: {budgets}")
    gpu = next(iter(budgets.values()), 0)
    if gpu:
        raise ValueError(f"Phase 1 Full Actor requires 0 GPU routed experts per layer for both roles; got {budgets}")
    return uniform_placement(total, gpu), uniform_placement(total, gpu)


def activation_counts(path, layers, experts, budget):
    """Validate KT recorder input before SGLang can silently choose a fallback."""
    import hashlib
    import io
    from pathlib import Path
    import torch

    path = Path(path)
    if path.suffix != ".pt" or not path.is_file() or not 0 < path.stat().st_size <= 256 * 1024**2:
        raise ValueError("frequency requires a nonempty KT recorder .pt file (<=256 MiB)")
    raw = path.read_bytes()
    record = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if not isinstance(record, dict) or "physical_to_logical_map" in record:
        raise ValueError("Expected logical activation counts, not an EPLB remapping")
    counts = record.get("logical_count")
    if (not isinstance(counts, torch.Tensor) or counts.ndim != 3 or not counts.size(0)
            or counts.shape[1:] != (layers, experts) or counts.dtype not in (torch.int32, torch.int64)
            or counts.min() < 0):
        raise ValueError("Invalid logical_count: expected nonnegative integer [samples, layers, experts]")
    freq = counts.sum(dim=0).float()
    if (freq < 0).any() or (freq.sum(dim=1) <= 0).any() or freq.count_nonzero() < budget * layers:
        raise ValueError("Insufficient activation coverage for frequency placement")
    return freq, hashlib.sha256(raw).hexdigest()
