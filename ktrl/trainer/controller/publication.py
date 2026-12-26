"""Controller side of a publication: check every rank's receipt, release the Actor's copy, retire old files."""
import json
import shutil
import tarfile
import time

from ktrl.trainer.online import save
from ktrl.weights.identity import sha256


def wait_publication_receipts(service, version, world, checkpoint, manifest_sha, *, timeout=10.0):
    """Allow all TP ranks to finish their atomic receipt renames after RPC success."""
    deadline = time.monotonic() + timeout
    receipts = []
    for rank in range(world):
        path = service / f"published-v{version}-rank{rank}.json"
        while True:
            try:
                proof = json.loads(path.read_bytes())
                break
            except FileNotFoundError as exc:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"Missing publication receipt {path}") from exc
                time.sleep(min(remaining, 0.01))
        expected = {"rank": rank, "version": str(checkpoint),
                    "actor_step": version, "manifest_sha256": manifest_sha}
        for key, value in expected.items():
            if proof.get(key) != value:
                raise RuntimeError(f"Invalid {key} in publication receipt {path}")
        receipts.append(proof)
    return receipts


def verify_frequency_publication(root, step, layers, plan):
    """Cross-check all rank proofs and CPU samples against the frozen rollout plan."""
    import torch
    placement = plan["rollout"]["expert_placement"]
    total = placement["routed_experts_per_moe_layer"]
    budget = placement["gpu"]["count"]
    layout = None
    for rank in range(plan["rollout"]["server_args"]["tp_size"]):
        proof = json.loads((root / f"published-v{step}-rank{rank}.json").read_text())
        if rank == 0:
            layout = proof["frequency_layout"]
            ids = layout["gpu_ids"]
            if (layout["activation_sha256"] != placement["activation_sha256"] or set(ids) != set(layers)
                    or sum(map(len, ids.values())) != budget * len(layers)
                    or any(row != sorted(set(row)) or not set(row) <= set(range(total)) for row in ids.values())):
                raise RuntimeError("Invalid frequency placement proof")
            gpu_layers = sum(bool(row) for row in ids.values())
            cpu_layers = sum(len(row) < total for row in ids.values())
        if (proof["frequency_layout"] != layout or proof["gpu_experts_per_layer"] != budget
                or proof["gpu_expert_layers"] != gpu_layers or proof["gpu_projections_verified"] != 3 * gpu_layers
                or proof["cpu_expert_layers"] != (cpu_layers if rank == 0 else 0)):
            raise RuntimeError(f"Incomplete frequency publication on rank {rank}")
    for layer, gpu in ids.items():
        cpu = sorted(set(range(total)) - set(gpu))
        if not cpu:
            continue
        check = json.loads((root / f"cpu-verified-v{step}-layer{layer}.json").read_text())
        size = min(len(cpu), plan["model"]["experts_per_token"])
        sample = torch.linspace(0, len(cpu) - 1, size, dtype=torch.float64).long().tolist()
        if (check["selected_experts"] != [cpu[i] for i in sample]
                or not check["packed_native_forward_relative_l2"] <= .06):
            raise RuntimeError(f"CPU expert verification failed on layer {layer}")


def verify_expert_publication(service, version, receipts, layers, plan):
    """Every rank must hold the experts its placement assigns; `layers` are the expert layers of the checkpoint."""
    placement = plan["rollout"]["expert_placement"]
    gpu_count, cpu_count = placement["gpu"]["count"], placement["cpu"]["count"]

    def cpu_check(layer):
        return json.loads((service / f"cpu-verified-v{version}-layer{layer}.json").read_text())

    if placement["policy"] == "frequency":
        verify_frequency_publication(service, version, layers, plan)
    elif gpu_count:
        native = plan["rollout"].get("native_gpu_moe", False)
        for rank, proof in enumerate(receipts):
            if (proof.get("native_gpu_moe", False) != native
                    or proof["gpu_expert_layers"] != len(layers)
                    or proof["gpu_experts_per_layer"] != gpu_count
                    or proof["gpu_projections_verified"] != 3 * len(layers)
                    or proof["cpu_expert_layers"] != (len(layers) if cpu_count and rank == 0 else 0)):
                raise RuntimeError(f"Incomplete expert publication on rank {rank}")
        for layer in layers if cpu_count else ():
            check = cpu_check(layer)
            if (not check["selected_experts"]
                    or min(check["selected_experts"]) != gpu_count
                    or max(check["selected_experts"]) != gpu_count + cpu_count - 1
                    or not check["packed_native_forward_relative_l2"] <= .06):
                raise RuntimeError(f"CPU expert verification failed on layer {layer}")
    elif plan["actor"]["publication"].get("mode", "audit") == "audit":
        for layer in layers:
            assert cpu_check(layer)["packed_native_forward_relative_l2"] <= .06
    else:
        assert receipts[0]["cpu_expert_layers"] == len(layers)
        assert receipts[0]["expert_gpu_staging_bytes"] == 0


def release_actor_compute(actor_proc, out, current, *, batch_index, step, actor_end,
                          checkpoint, manifest_sha, plan, model_only, final_round, timeout=300):
    """Post-publication versioned handshake: authorize Actor BF16 retirement (or noop) and wait for all-rank ACKs."""
    started = time.monotonic()
    actor_world = plan["actor"]["world_size"]
    index = json.loads((checkpoint / "kt_full_experts.index.json").read_text())
    expected_layers = len(index.get("layers", {}))
    if plan["actor"]["stream_cpu_expert_publication"] and model_only:
        publication_nonce = index.get("nonce")
        if not isinstance(publication_nonce, str) or not publication_nonce:
            raise RuntimeError(f"Missing projection stream nonce in {checkpoint / 'kt_full_experts.index.json'}")
    else:
        publication_nonce = f"disk-{manifest_sha[:32]}"

    action = "retire" if plan["actor"]["retire_actor_bf16_compute_copy"] else "noop"
    request = dict(
        run_id=str(out),
        batch=batch_index + 1,
        round_step=step,
        policy_version=f"v{actor_end}",
        actor_step=actor_end,
        publication_nonce=publication_nonce,
        manifest_sha256=manifest_sha,
        action=action,
        final_round=bool(final_round),
        time_unix_ns=time.time_ns(),
    )
    request_path = current / f"actor-release-compute-v{actor_end}.json"
    save(request_path, request)

    ack_paths = [current / "actor" / f"release-compute-ack-v{actor_end}-rank{rank}.json"
                 for rank in range(actor_world)]
    deadline = time.monotonic() + timeout
    while not all(path.is_file() for path in ack_paths):
        if actor_proc.poll() is not None:
            if actor_proc.returncode == 0 and all(path.is_file() for path in ack_paths):
                break
            raise RuntimeError(
                f"Resident Actor exited {actor_proc.returncode} before writing all release-compute ACKs for v{actor_end}"
            )
        if time.monotonic() >= deadline:
            missing = [p.name for p in ack_paths if not p.is_file()]
            raise TimeoutError(f"Timed out waiting for Actor release-compute ACKs for v{actor_end}: {missing}")
        time.sleep(0.05)

    acks = []
    for rank, path in enumerate(ack_paths):
        ack = json.loads(path.read_text())
        if (ack.get("status") != "ok"
                or ack.get("rank") != rank
                or ack.get("round_step") != step
                or ack.get("actor_step") != actor_end
                or ack.get("policy_version") != f"v{actor_end}"
                or ack.get("publication_nonce") != publication_nonce
                or ack.get("manifest_sha256") != manifest_sha
                or ack.get("action") != action):
            raise RuntimeError(f"Invalid Actor release-compute ACK on rank {rank} for v{actor_end}: {ack}")
        if rank == 0:
            if action == "retire":
                if (ack.get("retired_layers") != expected_layers
                        or ack.get("retired_storage_bytes", 0) <= 0
                        or ack.get("post_storage_bytes") != 0):
                    raise RuntimeError(f"Incomplete Actor BF16 retirement reported on rank 0 for v{actor_end}: {ack}")
            else:
                if ack.get("retired_layers") != 0 or ack.get("retired_storage_bytes") != 0:
                    raise RuntimeError(f"Unexpected BF16 retirement reported under action='noop' for v{actor_end}: {ack}")
        acks.append(ack)

    summary = dict(
        policy_version=f"v{actor_end}",
        round_step=step,
        actor_step=actor_end,
        action=action,
        publication_nonce=publication_nonce,
        manifest_sha256=manifest_sha,
        expected_layers=expected_layers,
        seconds=time.monotonic() - started,
        acks=acks,
    )
    save(current / f"release-compute-verified-v{actor_end}.json", summary)
    return summary


def retire_model_export(root, checkpoint, step, optimizer_step=None):
    """Remove only manifest-listed weight shards from a superseded run export."""
    optimizer_step = step if optimizer_step is None else optimizer_step
    expected = root / f"round-{step:02d}" / "actor" / "trainer" / f"checkpoint-{optimizer_step}"
    if checkpoint.resolve() != expected or not checkpoint.is_relative_to(root):
        raise ValueError(f"Unexpected checkpoint path: {checkpoint}")
    manifest = json.loads((checkpoint / "publication-manifest.json").read_text())
    if manifest["version_id"] != optimizer_step:
        raise ValueError(f"Unexpected checkpoint version at {checkpoint}")
    shards = [checkpoint / name for name in manifest["files"] if name.endswith(".safetensors")]
    if manifest.get("nonexpert_transport") == "shm" and not shards:
        save(checkpoint.parent.parent / "export-retired.json",
             dict(step=step, manifest=str(checkpoint / "publication-manifest.json"),
                  removed_files=[], nonexpert_transport="shm"))
        return
    if not shards or any(p.resolve().parent != checkpoint or p.is_symlink() for p in shards):
        raise ValueError(f"Unsafe publication shards at {checkpoint}")
    for shard in shards:
        shard.unlink()
    save(checkpoint.parent.parent / "export-retired.json",
         dict(step=step, manifest=str(checkpoint / "publication-manifest.json"),
              removed_files=[shard.name for shard in shards]))


def archive_rollout(current):
    """Keep lossless raw rollout evidence in a bounded-size per-batch archive."""
    rollout = current / "rollout"
    archive = current / "rollout.tar.gz"
    if rollout.resolve() != current.resolve() / "rollout" or rollout.is_symlink():
        raise ValueError(f"Unexpected rollout path: {rollout}")
    with tarfile.open(archive, "x:gz", compresslevel=1) as writer:
        writer.add(rollout, arcname="rollout")
    with tarfile.open(archive, "r:gz") as reader:
        expected = {p.relative_to(current).as_posix(): p.stat().st_size for p in rollout.rglob("*") if p.is_file()}
        actual = {item.name: item.size for item in reader if item.isfile()}
        if actual != expected:
            raise RuntimeError(f"Incomplete rollout archive: {archive}")
    save(current / "rollout-archive.json", dict(file=archive.name, sha256=sha256(archive), files=len(expected)))
    shutil.rmtree(rollout)
