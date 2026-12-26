"""Published boundary: model, optimizer and dataset cursor agree."""
import json
from pathlib import Path

def contract(plan):
    return {key: plan[key] for key in ("model", "expert_placement", "actor", "inputs",
                                      "rollout_correction", "gradient_accumulation_steps",
                                      "optimizer_schedule_steps")}

def load_resume(checkpoint, plan):
    checkpoint = Path(checkpoint).resolve()
    for name in ("kt_optimizer.index.json", "scheduler.pt", "trainer_state.json", "ktrl-resume.json"):
        if not (checkpoint/name).is_file():
            raise ValueError(f"Full published resume checkpoint missing {name}: {checkpoint}")
    data = json.loads((checkpoint/"ktrl-resume.json").read_text())
    saved_contract = data["contract"]
    saved_kt = saved_contract["actor"].get("kt_config")
    if saved_kt is not None and "kt_activation_policy" not in saved_kt:
        # Earlier Actor versions always recomputed on both sides.
        saved_contract = {
            **saved_contract,
            "actor": {**saved_contract["actor"], "kt_config": {
                **saved_kt, "kt_activation_policy": {"cpu": "recompute", "gpu": "recompute"},
            }},
        }
    expected_contract = contract(plan)
    def _with_default_storage(cfg):
        kt_cfg = cfg.get("actor", {}).get("kt_config")
        if kt_cfg is not None and "kt_full_weight_storage" not in kt_cfg:
            return {
                **cfg,
                "actor": {**cfg["actor"], "kt_config": {**kt_cfg, "kt_full_weight_storage": "legacy"}},
            }
        return cfg

    saved_norm = _with_default_storage(saved_contract)
    expected_norm = _with_default_storage(expected_contract)
    saved_storage = (saved_norm.get("actor", {}).get("kt_config") or {}).get("kt_full_weight_storage")
    expected_storage = (expected_norm.get("actor", {}).get("kt_config") or {}).get("kt_full_weight_storage")
    if saved_storage != expected_storage:
        raise ValueError(
            f"Resume layout mismatch: checkpoint kt_full_weight_storage={saved_storage!r} != runtime {expected_storage!r}"
        )
    if saved_norm != expected_norm:
        raise ValueError("Resume model/data/optimizer/PPO configuration differs from checkpoint")
    state = json.loads((checkpoint/"trainer_state.json").read_text())
    if state["global_step"] != data["optimizer_steps"]:
        raise ValueError("Resume optimizer step differs from data cursor")
    if data["optimizer_steps"] != data["completed_rounds"] * plan["actor"]["optimizer_steps_per_rollout"]:
        raise ValueError("Resume must be at a complete PPO rollout boundary")
    if not 0 < data["batches_consumed"] < plan["max_updates"]:
        raise ValueError("Resume cursor must leave unconsumed dataset batches")
    if plan.get("resume_audit", False):
        for rank in range(plan["actor"]["world_size"]):
            audit_log(checkpoint, rank)
    return data


def audit_log(checkpoint, rank):
    path = checkpoint.parent.parent / f"update-rank{rank}.json"
    if not path.is_file():
        raise ValueError(f"trainer.resume_audit requires {path}. Disable it for checkpoint-only resume.")
    return path


def verify_optimizer_state(*, optimizer, samples, step, scheduler_epoch, plan):
    """The scheduler and every Adam slot must belong to this optimizer step; samples must have Adam state."""
    if scheduler_epoch != step // plan["actor"]["optimizer_steps_per_rollout"]:
        raise ValueError("Resume scheduler epoch differs from optimizer step")
    if not optimizer.state:
        raise ValueError("Resume must restore nonempty Adam state")
    for name, parameter in samples.items():
        if not optimizer.state.get(parameter):
            raise ValueError(f"Resume missing Adam state for {name}")
    for slots in optimizer.state.values():
        if not {"step", "exp_avg", "exp_avg_sq"}.issubset(slots) or float(slots["step"]) != step:
            raise ValueError("Incomplete Adam state or mismatched optimizer step")


def verify_actor_resume(*, optimizer, samples, step, scheduler_epoch, plan,
                        checkpoint, rank, previous_records=None):
    """Check the restored state before backward. Only explicit disk audits read old logs."""
    verify_optimizer_state(optimizer=optimizer, samples=samples, step=step, scheduler_epoch=scheduler_epoch, plan=plan)
    if previous_records is not None:
        records, source = previous_records, "memory"
    elif plan.get("resume_audit", False):
        records = json.loads(audit_log(checkpoint, rank).read_text())
        source = "update_log"
    else:
        return dict(audit_source="none", exact_parameter_and_moment_positions=0)

    from ktrl.workers.engine.fsdp.memory.residency import local_tensor

    if not records or {record["name"] for record in records} != set(samples):
        raise ValueError("Resume audit found no parameter samples or a different sample set")
    checked = 0
    for record in records:
        name = record["name"]
        parameter = samples[name]
        slots = optimizer.state.get(parameter)
        if record["step"] != step:
            raise ValueError(f"Resume audit wrong step for {name}")
        for point in record["examples"]:
            i = point["local_flat_index"]
            if local_tensor(parameter).detach().reshape(-1)[i].item() != point["after"]:
                raise ValueError(f"Resume audit parameter mismatch for {name}[{i}]")
            for key in ("exp_avg", "exp_avg_sq") + (("master",) if "master" in point else ()):
                if key not in slots or local_tensor(slots[key]).reshape(-1)[i].item() != point[key]:
                    raise ValueError(f"Resume audit {key} mismatch for {name}[{i}]")
            checked += 1
    if not checked:
        raise ValueError("Resume audit found no parameter and moment samples")
    return dict(audit_source=source, exact_parameter_and_moment_positions=checked)


def check_resume_proof(proof, *, step, epoch, from_disk, audit):
    expected = "update_log" if audit else "none"
    if not from_disk:
        expected = "memory"
    count = proof["exact_parameter_and_moment_positions"]
    valid_count = count == 0 if expected == "none" else count > 0
    if (proof["restored_step"] != step or proof["scheduler_epoch"] != epoch
            or proof["verified_before_backward"] is not True or proof["audit_source"] != expected
            or not valid_count):
        raise ValueError(f"Inconsistent Actor resume evidence for step {step}, expected audit source {expected}")


def retire_old_full_checkpoints(root, keep):
    """Only retire this run's obsolete binary states after a newer durable save."""
    root = Path(root).resolve()
    candidates = sorted(root.glob("round-*/actor/trainer/checkpoint-*/ktrl-resume.json"),
                        key=lambda p: json.loads(p.read_text())["optimizer_steps"])
    for marker in candidates[:-keep]:
        checkpoint = marker.parent
        if checkpoint.is_symlink() or not checkpoint.resolve().is_relative_to(root):
            raise ValueError("Unsafe checkpoint retention path")
        binaries = [p for p in checkpoint.rglob("*") if p.suffix in (".pt", ".bin", ".safetensors") and p.is_file()]
        if any(p.is_symlink() or not p.resolve().is_relative_to(checkpoint.resolve()) for p in binaries):
            raise ValueError("Unsafe checkpoint binary path")
        # Publish the retired marker first: it must never be offered for resume.
        marker.rename(checkpoint/"ktrl-resume-retired.json")
        for p in binaries:
            p.unlink()
        (checkpoint/"retired-files.json").write_text(json.dumps([str(p.relative_to(checkpoint)) for p in binaries]))
