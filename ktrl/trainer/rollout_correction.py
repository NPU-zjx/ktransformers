"""Detached rollout diagnostics and opt-in correction for one unpadded response."""
import math
from collections import Counter


def rejection_rules(modes, thresholds):
    if modes is None and thresholds is None:
        return []
    if not isinstance(modes, str) or type(thresholds) not in (str, float, int):
        raise ValueError("rollout_rs requires modes and rollout_rs_threshold")
    names = list(dict.fromkeys(m.strip() for m in modes.split(",")))
    specs = str(thresholds).split(",")
    if len(specs) == 1:
        specs *= len(names)
    if len(specs) != len(names):
        raise ValueError("rollout_rs_threshold must match rollout_rs")
    rules = []
    for name, spec in zip(names, specs):
        level, _, stat = name.rpartition("_")
        if (level not in ("token", "seq_sum", "seq_mean", "seq_max")
                or stat not in ("k1", "k2", "k3") or (level == "seq_max" and stat == "k1")):
            raise ValueError(f"Invalid rollout_rs mode {name}")
        bounds = [float(x) for x in spec.split("_")]
        if not all(math.isfinite(x) and x > 0 for x in bounds):
            raise ValueError("rollout_rs_threshold must be positive and finite")
        low, high = None, bounds[-1]
        if stat == "k1":
            low = bounds[0] if len(bounds) == 2 else 1 / high
            if len(bounds) > 2 or low > high:
                raise ValueError("Invalid rollout_rs k1 interval")
            low, high = math.log(low), math.log(high)
        elif len(bounds) != 1:
            raise ValueError("rollout_rs k2/k3 require one upper bound")
        rules.append((level, stat, low, high))
    return rules


def correction(old, rollout, mask, config):
    """IS uses the original assistant mask. RS then narrows the loss mask."""
    mode = config["rollout_is"]
    if mode is None and not config.get("rollout_rs"):
        return None, mask
    import torch
    if old.shape != rollout.shape or old.shape != mask.shape or old.ndim != 1:
        raise ValueError("Correction requires aligned response log probabilities and mask")
    ratio = (old.detach().float() - rollout.detach().to(old.device, torch.float32)).masked_fill(~mask, 0)
    if not torch.isfinite(ratio).all():
        raise ValueError("Non-finite valid rollout ratio")
    weights = None
    if mode is not None:
        if mode not in ("sequence", "token"):
            raise ValueError("Invalid rollout_is")
        raw = ratio.sum().expand_as(ratio) if mode == "sequence" else ratio
        weights = raw.clamp(-20, 20).exp().clamp(max=config["rollout_is_threshold"]) * mask
    keep = mask
    if config.get("rollout_rs"):
        safe = ratio.clamp(-20, 20)
        for level, stat, low, high in rejection_rules(config["rollout_rs"], config["rollout_rs_threshold"]):
            x = -safe if stat == "k1" else (0.5 * safe.square() if stat == "k2" else safe.exp() - 1 - safe)
            if level == "seq_sum":
                x = x.sum()
            elif level == "seq_mean":
                x = x.sum() / mask.sum().clamp_min(1)
            elif level == "seq_max":
                x = x.max()
            keep = keep & (x <= high)
            if low is not None:
                keep = keep & (x >= low)
    return weights, keep


def rejection_plan(dataset, folder, config):
    """Global per-minibatch denominators, shared by all ranks even with shuffling."""
    if not config.get("rollout_rs"):
        return {}, {}
    import torch
    counts = []
    masks = {}
    for row in dataset.rows:
        old = torch.load(folder / (row["uid"] + ".pt"), weights_only=True, map_location="cpu")
        mask = torch.tensor(row.get("response_mask", [1] * len(old)), dtype=torch.bool)
        _, keep = correction(old, torch.tensor(row["rollout_logprobs"]), mask, config)
        masks[row["uid"]] = keep
        counts.append(int(keep.sum()))
    result = Counter()
    for index, epoch, mini, _ in dataset.entries:
        result[epoch, mini] += counts[index]
    if min(result.values()) == 0:
        raise ValueError("rollout_rs rejected a whole PPO minibatch; no optimizer update allowed")
    return dict(result), masks


def drift_stats(actor, rollout, mask):
    """Sufficient statistics for batch-level veRL probability metrics, never average per-row correlations."""
    import torch
    if actor.shape != rollout.shape or actor.shape != mask.shape or actor.ndim != 1:
        raise ValueError("Rollout metric token alignment mismatch")
    a, b = actor.detach().float()[mask], rollout.detach().float()[mask]
    if not a.numel() or not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Missing or non-finite assistant log probabilities")
    gap = (a - b).abs()
    x, y = a.exp().double(), b.exp().double()
    diff = (x - y).abs()
    return dict(tokens=a.numel(), mean_abs=gap.double().mean().item(), max_abs=gap.max().item(),
                prob_max=diff.max().item(), prob_sum=diff.sum().item(), prob_sq=diff.square().sum().item(),
                sx=x.sum().item(), sy=y.sum().item(), sxx=x.dot(x).item(), syy=y.dot(y).item(), sxy=x.dot(y).item())


def aggregate_drift(events):
    def total(key):
        return math.fsum(event[key] for event in events)
    n = sum(r["tokens"] for r in events)
    if not n:
        raise ValueError("No valid assistant tokens")
    x, y, d = total("sx"), total("sy"), total("prob_sum")
    norm = math.sqrt(max(0, total("sxx")-x*x/n) * max(0, total("syy")-y*y/n))
    return {
        "token_mean_abs_actor_rollout_logp_diff": math.fsum(r["tokens"]*r["mean_abs"] for r in events)/n,
        "rollout_diff_tokens": n,
        "training/rollout_probs_diff_valid": 1,
        "training/rollout_probs_diff_mean": d/n,
        "training/rollout_probs_diff_max": max(r["prob_max"] for r in events),
        "training/rollout_probs_diff_std": math.sqrt(max(0, total("prob_sq")-d*d/n)/(n-1)) if n>1 else None,
        "training/rollout_actor_probs_pearson_corr": (total("sxy")-x*y/n)/norm if norm else None,
    }


def freeze_response(row, targets, recompute, config, event):
    """Bypass must not evaluate recompute or emit a synthetic zero discrepancy."""
    import torch
    from .grpo import select_old_logp
    sampling = torch.tensor(row.get("rollout_logprobs", []), dtype=torch.float32)
    old = select_old_logp(bypass_mode=config["bypass_mode"], rollout_logp=sampling,
                          targets=targets, recompute=recompute).cpu()
    if not config["bypass_mode"] and sampling.numel():
        mask = torch.tensor(row["response_mask"], dtype=torch.bool) if "response_mask" in row else torch.ones_like(old, dtype=torch.bool)
        event("actor_rollout_logprob_difference", uid=row["uid"], **drift_stats(old, sampling, mask))
    return old


def loss_terms(trainer, inputs, old, mask):
    """Use the precomputed, global RS counts rather than rank-local token counts."""
    cfg = trainer.rollout_correction
    weights = None
    if cfg["rollout_is"] is not None:
        weights, _ = correction(old, inputs["rollout_logprobs"], mask, dict(cfg, rollout_rs=None))
        trainer.evidence.event("rollout_" + cfg["rollout_is"] + "_tis", uid=inputs["uid"],
                               threshold=cfg["rollout_is_threshold"],
                               mean_weight=weights[mask].mean().item(), max_weight=weights[mask].max().item())
    denom = inputs["loss_tokens"]
    if cfg.get("rollout_rs"):
        denom = trainer.rs_counts[int(inputs["ppo_epoch"]), int(inputs["minibatch"])]
        mask = trainer.rs_masks[inputs["uid"]].to(old.device)
    return weights, mask, denom
