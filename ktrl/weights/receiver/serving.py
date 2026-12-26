"""Scoped M3/Phase-2 publication hooks for a dedicated, drained KT-SGLang service.

Implements the phase2-publish-v1 4-state machine (PREFLIGHT -> MUTATING ->
LOAD_AND_BARRIER -> ATOMIC_READY), audit/production modes (A0/A1), bounded
/dev/shm non-expert loading (A2), defect fixes D1-D4, and env-var-only fault
injection hooks (default OFF, zero overhead when OFF).
"""

from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import signal
import time

from ktrl.weights.nonexpert_shm import (
    torch_dtype_to_safetensors,
    iter_nonexpert_shm_tensors,
    unlink_nonexpert_shm_path,
    validate_nonexpert_shm_descriptor,
)
from ktrl.weights.publication_trace import publication_span, profiled


def _atomic_write_json(target: Path, payload: dict) -> None:
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    raw = json.dumps(payload, separators=(",", ":"))
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, target)


def _fault_matches(stage: str, rank: int) -> bool:
    active = os.environ.get("KTRL_PUB_FAULT_STAGE")
    if not active or active != stage:
        return False
    target_rank = os.environ.get("KTRL_PUB_FAULT_RANK")
    if target_rank is None or target_rank == "":
        return True
    return int(target_rank) == rank


def _resolve_publication_timeout() -> timedelta:
    if (
        os.environ.get("KTRL_PUB_FAULT_ALLOW_TEST_TIMEOUT") == "1"
        and os.environ.get("KTRL_PUB_BARRIER_TIMEOUT_S")
    ):
        seconds = float(os.environ["KTRL_PUB_BARRIER_TIMEOUT_S"])
        if seconds <= 0:
            raise ValueError(f"Invalid KTRL_PUB_BARRIER_TIMEOUT_S: {seconds!r}")
        return timedelta(seconds=seconds)
    return timedelta(minutes=15)


def install():
    import torch
    import torch.distributed as dist
    from kt_kernel.utils.amx import NativeMoEWrapper
    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.cuda_graph_runner import CudaGraphRunner
    from safetensors import safe_open
    from .checkpoint import ExpertCheckpoint
    from ktrl.weights.identity import validate_manifest

    root = Path(os.environ["KTRL_PUBLICATION_OUTPUT"])
    version = {
        "value": "v0",
        "checkpoint": None,
        "manifest_sha256": None,
        "inventory_digest": None,
        "failed": False,
        "updating": False,
        "cpu_retired": False,
        "capturing_graphs": False,
    }

    def register_tp_worker_pid():
        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
        else:
            rank = 0
        _atomic_write_json(
            root / f"tp-worker-rank{rank}.pid",
            {
                "rank": rank,
                "pid": os.getpid(),
                "pgid": os.getpgrp(),
                "ppid": os.getppid(),
                "time_unix_ns": time.time_ns(),
            },
        )

    def _compute_gpu_parameter_hashes(model):
        records = {}
        for name, parameter in model.named_parameters():
            value = parameter.detach()
            if not value.is_contiguous():
                raise RuntimeError("Publication hashing requires a contiguous parameter: " + name)
            raw = value.view(torch.uint8).reshape(-1)
            checksum = hashlib.sha256()
            for offset in range(0, raw.numel(), 16 * 2**20):
                chunk = raw[offset : offset + 16 * 2**20].cpu()
                checksum.update(memoryview(chunk.numpy()))
                del chunk
            records[name] = {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "sha256": checksum.hexdigest(),
            }
        return records

    @profiled("serving_parameter_hashes")
    def parameter_hashes(model, stage):
        records = _compute_gpu_parameter_hashes(model)
        (root / f"parameters-{stage}-rank{dist.get_rank()}.json").write_text(json.dumps(records))
        return records

    from .gpu_projection import layer_id, native_gpu_layers
    native_count = int(os.environ.get("KTRL_NATIVE_GPU_EXPERTS", 0))

    def expert_layers(runner):
        if native_count:
            if getattr(runner.server_args, "kt_weight_path", None):
                raise ValueError("Native GPU MoE cannot use a KT expert wrapper")
            return native_gpu_layers(runner.model, native_count)
        return [(m, m.quant_method) for m in runner.model.modules()
                if type(getattr(m, "quant_method", None)).__name__ == "KTEPWrapperMethod"]

    def gpu_budget(runner):
        return native_count or int(getattr(runner.server_args, "kt_num_gpu_experts", 0) or 0)

    original_load = ModelRunner.load_model
    model_inventory_state = {"expected_nonexpert_names": None}

    def _discover_model_nonexpert_names(runner) -> set[str] | None:
        model_path_raw = getattr(getattr(runner, "model_config", None), "model_path", None)
        if not model_path_raw:
            return None
        model_dir = Path(model_path_raw)
        if not model_dir.is_dir():
            return None
        shards = sorted(model_dir.glob("model*.safetensors"))
        if not shards:
            return None
        names: set[str] = set()
        for shard in shards:
            with safe_open(shard, framework="pt", device="cpu") as source:
                for key in source.keys():
                    if ".experts." in key or "rotary_emb.inv_freq" in key:
                        continue
                    names.add(key)
        return names if names else None

    def wrapped_load_model(self, *args, **kwargs):
        result = original_load(self, *args, **kwargs)
        if gpu_budget(self):
            from .gpu_projection import frequency_layout, validate_gpu_methods
            methods = expert_layers(self)
            self._ktrl_layout = frequency_layout(self.server_args, methods, gpu_budget(self))
            validate_gpu_methods(methods, dist.get_rank(), dist.get_world_size(), gpu_budget(self),
                                 layout=self._ktrl_layout)
        register_tp_worker_pid()
        model_inventory_state["expected_nonexpert_names"] = _discover_model_nonexpert_names(self)
        if os.environ.get("KTRL_FORWARD_TRACE"):
            from .forward_trace import attach
            parameter_hashes(self.model, "cold")
            self._ktrl_trace_handles = attach(self.model, root / "trace", lambda: version["value"])
        return result

    ModelRunner.load_model = wrapped_load_model

    original_loader = NativeMoEWrapper._create_loader

    def create_loader(method, path):
        if (Path(path) / "kt_full_experts.index.json").exists():
            if method != "BF16":
                raise ValueError("M3 requires BF16")
            return ExpertCheckpoint(path)
        return original_loader(method, path)

    NativeMoEWrapper._create_loader = staticmethod(create_loader)
    original_expert_load = NativeMoEWrapper.load_weights
    stream_state = {"receiver": None, "loaded_layers": set(), "amx_layer_digests": {}}

    def load_expert(self, *args, **kwargs):
        if stream_state["receiver"] is not None:
            from ktrl.weights.projection_stream import load_native_projection_layer
            mapping = args[0] if args else kwargs["physical_to_logical_map_cpu"]
            proof = load_native_projection_layer(self, mapping, stream_state["receiver"], root)
            stream_state["loaded_layers"].add(str(self.layer_idx))
            if isinstance(proof, dict) and "amx_packed_sha256" in proof:
                stream_state["amx_layer_digests"][str(self.layer_idx)] = proof["amx_packed_sha256"]
            return None
        result = original_expert_load(self, *args, **kwargs)
        if (Path(self.weight_path) / "kt_full_experts.index.json").exists():
            mapping = args[0] if args else kwargs["physical_to_logical_map_cpu"]
            assert mapping.device.type == "cpu"
            assert torch.equal(
                mapping.reshape(-1), torch.arange(mapping.numel(), dtype=mapping.dtype)
            ), "Phase 1 requires identity expert placement"
            from .expert_verify import verify_native_expert
            proof = verify_native_expert(self, self.weight_path)
            step = json.loads((Path(self.weight_path) / "trainer_state.json").read_text())["global_step"]
            (root / f"cpu-verified-v{step}-layer{self.layer_idx}.json").write_text(json.dumps(proof))
            stream_state["loaded_layers"].add(str(self.layer_idx))
        return result

    NativeMoEWrapper.load_weights = load_expert

    original_replay = CudaGraphRunner.replay
    original_forward = ModelRunner.forward
    from .graph_reuse import GraphGuard
    guard = GraphGuard() if os.environ.get("KTRL_REUSE_CUDA_GRAPH") == "1" else None
    if guard is not None and not native_count:
        raise ValueError("CUDA graph reuse requires native GPU experts")

    def guarded_forward(self, *args, **kwargs):
        if version["failed"] or version["updating"] or version["cpu_retired"]:
            raise RuntimeError(
                f"Rollout blocked during/after publication state: "
                f"failed={version['failed']}, updating={version['updating']}, cpu_retired={version['cpu_retired']}"
            )
        if guard is not None:
            guard.observe(self)
        return original_forward(self, *args, **kwargs)

    ModelRunner.forward = guarded_forward
    counts = {}

    def flush_replay_counts():
        target = root / f"replays-rank{dist.get_rank()}.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(counts))
        temporary.replace(target)

    if os.environ.get("KTRL_ONLINE_PHASES") == "1":
        import phase_hooks
        original_phase_end = phase_hooks.end

        def phase_end():
            result = original_phase_end()
            flush_replay_counts()
            return result

        phase_hooks.end = phase_end

    def replay(self, *args, **kwargs):
        result = original_replay(self, *args, **kwargs)
        label = version["value"]
        counts[label] = counts.get(label, 0) + 1
        if counts[label] == 1:
            flush_replay_counts()
        return result

    CudaGraphRunner.replay = replay
    original_logits = LogitsProcessor.forward

    def logits(self, *args, **kwargs):
        if version["capturing_graphs"]:
            return original_logits(self, *args, **kwargs)
        if version["failed"] or version["updating"] or version["cpu_retired"]:
            raise RuntimeError("Publication failed or in progress, service requires recovery")
        result = original_logits(self, *args, **kwargs)
        metadata = args[3] if len(args) > 3 else kwargs["logits_metadata"]
        requested = root / "capture-next-prefill.json"
        if (
            dist.get_rank() == 0
            and requested.exists()
            and metadata.forward_mode.is_extend()
            and result.next_token_logits is not None
        ):
            name = json.loads(requested.read_text())["filename"]
            assert Path(name).name == name and name.endswith(".pt")
            torch.save(result.next_token_logits.detach().float().cpu(), root / name)
            requested.unlink()
        if (
            metadata.forward_mode.is_extend()
            and result.next_token_logits is not None
            and not os.environ.get("KTRL_SKIP_LOGITS_DUMP")
        ):
            if dist.get_rank() == 0:
                torch.save(
                    result.next_token_logits.detach().float().cpu(),
                    root / (version["value"] + "-logits.pt"),
                )
        return result

    LogitsProcessor.forward = logits

    publication_group = None
    publication_timeout = _resolve_publication_timeout()

    def update(self, model_path, load_format, weight_name_filter=None, recapture_cuda_graph=False):
        nonlocal publication_group
        register_tp_worker_pid()
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        if publication_group is None:
            # Rank 0 loads and verifies CPU experts while its peers wait. A
            # GPU barrier would start the NCCL watchdog during that CPU work.
            publication_group = dist.new_group(backend="gloo", timeout=publication_timeout)
        flush_replay_counts()

        gpu_count = gpu_budget(self)
        if load_format == "ktrl_cpu_idle":
            if os.environ.get("KTRL_EXCLUSIVE_CPU_PACKED") != "1":
                return False, "Exclusive CPU packed residency is disabled"
            errors = [None] * world_size
            error = None
            try:
                if model_path != "ktrl-cpu-idle:" + version["value"] or version["failed"] or version["updating"]:
                    raise RuntimeError("Invalid CPU retirement version/state")
                methods = [
                    module.quant_method
                    for module in self.model.modules()
                    if type(getattr(module, "quant_method", None)).__name__ == "KTEPWrapperMethod"
                ]
                import sys
                for method in methods:
                    wrapper = method.wrapper
                    if wrapper is not None:
                        if wrapper.method != "BF16" or wrapper.moe is None or sys.getrefcount(wrapper.moe) != 2:
                            raise RuntimeError("CPU packed backend is unsupported, already retired or externally owned")
                        wrapper.cpu_infer.sync()
                torch.cuda.synchronize()
            except Exception as exc:
                error = repr(exc)
            dist.all_gather_object(errors, error, group=publication_group)
            if any(errors):
                return False, f"CPU retirement preflight failed: {errors}"
            version["cpu_retired"] = True
            dist.monitored_barrier(group=publication_group, timeout=publication_timeout)
            for method in methods:
                # Even an all-GPU mask uses KT's empty CPU dispatcher in forward.
                # It owns no routed weights; keep it alive across graph recapture.
                if method.wrapper is not None and (not gpu_count or method.num_gpu_experts < method.wrapper.num_experts):
                    method.wrapper.moe = None
            dist.monitored_barrier(group=publication_group, timeout=publication_timeout)
            _atomic_write_json(
                root / f"cpu-retired-{version['value']}-rank{rank}.json",
                dict(version=version["value"], retired=True, time_unix_ns=time.time_ns()),
            )
            return True, "CPU packed owners retired at drained idle boundary"

        # ------------------------------------------------------------------
        # STATE 1: PREFLIGHT (read-only; idempotency checked BEFORE cpu_retired)
        # ------------------------------------------------------------------
        path = Path(model_path)
        manifest_path = path / "publication-manifest.json"
        raw_manifest = None
        manifest = None
        candidate_manifest_sha = None
        if manifest_path.is_file():
            try:
                raw_manifest = manifest_path.read_bytes()
                candidate_manifest_sha = hashlib.sha256(raw_manifest).hexdigest()
                manifest = json.loads(raw_manifest)
            except Exception:
                manifest = None

        is_idempotent_candidate = (
            candidate_manifest_sha is not None
            and not version["failed"]
            and (
                (version["checkpoint"] == str(path) and version.get("manifest_sha256") == candidate_manifest_sha)
                or (version.get("manifest_sha256") == candidate_manifest_sha)
            )
        )

        error = None
        step = None
        manifest_sha = None
        try:
            step, manifest_sha = validate_manifest(
                path,
                verify_content=(rank == 0),
                verify_shm_live=not is_idempotent_candidate,
            )
        except Exception as exc:
            error = str(exc)
        errors = [None] * world_size
        dist.all_gather_object(errors, error, group=publication_group)
        if any(errors):
            return False, f"Publication preflight failed: {errors}"

        manifest = json.loads((path / "publication-manifest.json").read_bytes())
        pub_mode = manifest.get("publication_mode", "audit")
        ne_transport = manifest.get("nonexpert_transport", "disk")
        pub_nonce = manifest.get("publication_nonce")
        pub_inventory = manifest.get("publication_inventory")
        inventory_digest = manifest.get("inventory_digest")
        label = f"v{step}"

        if step < 1:
            return False, "Invalid policy step"

        # D1 FIX: Check idempotency / same-path tamper / rollback BEFORE cpu_retired.
        if version["checkpoint"] == str(path):
            if version.get("manifest_sha256") != manifest_sha:
                return False, "Same checkpoint path has changed content"
            if version["failed"]:
                return False, "Service requires recovery"
            return True, "Already published"
        if version.get("manifest_sha256") == manifest_sha:
            if version["failed"]:
                return False, "Service requires recovery"
            return True, "Already published identical policy content"
        if step <= int(version["value"][1:]):
            return False, "Policy rollback is forbidden"
        if version["failed"]:
            return False, "Service requires recovery"

        # Full structural preflight across all TP ranks before entering MUTATING.
        preflight_error = None
        raw_index = None
        streaming = False
        shm_desc = None
        methods = expert_layers(self)
        native_layers = {str(layer_id(module, method)) for module, method in methods}
        cpu_layers = {str(m.kt_config.layer_idx) for _, m in methods
                      if m is not None and (not gpu_count or m.num_gpu_experts < m.gpu_experts_mask.numel())}
        gpu_layers = sum(m is None or m.num_gpu_experts > 0 for _, m in methods) if gpu_count else 0
        layout = self._ktrl_layout if gpu_count else None

        reuse = guard is not None and not recapture_cuda_graph
        try:
            if reuse:
                guard.verify(self)
            raw_index = json.loads((path / "kt_full_experts.index.json").read_text(encoding="utf-8"))
            streaming = raw_index.get("transport") == "ktrl-bf16-projection-stream-v1"

            # F3a preflight check: verify expert layer coverage and all 3 projections per layer first
            idx_layers = raw_index.get("layers")
            if not isinstance(idx_layers, dict) or native_layers != set(idx_layers) or len(native_layers) != len(methods):
                missing_layers = sorted(native_layers - set(idx_layers or ()))
                extra_layers = sorted(set(idx_layers or ()) - native_layers)
                raise ValueError(
                    f"Published CPU expert layers do not match the rollout model: "
                    f"missing={missing_layers}, extra={extra_layers}"
                )
            for module, method in methods:
                lkey = str(layer_id(module, method))
                meta = idx_layers[lkey]
                shapes = meta.get("shapes") if isinstance(meta, dict) else None
                if streaming:
                    if not isinstance(shapes, dict):
                        raise ValueError(f"Missing shapes in expert layer {lkey}")
                    for proj_name in ("gate_proj", "up_proj", "down_proj"):
                        if proj_name not in shapes:
                            raise ValueError(f"Missing projection {proj_name} in expert layer {lkey}")
                        if method is not None and method.wrapper is not None:
                            w = method.wrapper
                            exp_shape = (
                                [w.num_experts, w.hidden_size, w.moe_intermediate_size]
                                if proj_name == "down_proj"
                                else [w.num_experts, w.moe_intermediate_size, w.hidden_size]
                            )
                            if list(shapes[proj_name]) != exp_shape:
                                raise ValueError(
                                    f"Projection shape mismatch for layer {lkey}.{proj_name}: "
                                    f"{shapes[proj_name]} vs {exp_shape}"
                                )

            if gpu_count:
                from .gpu_projection import frequency_layout, validate_gpu_methods
                if layout != frequency_layout(self.server_args, methods, gpu_count):
                    raise ValueError("Frequency statistics changed since cold load")
                validate_gpu_methods(methods, rank, world_size, gpu_count, raw_index, layout)
            elif any(module.w13_weight.shape[0] for module, _ in methods):
                raise ValueError("Unexpected GPU expert weights in CPU-only rollout")

            if ne_transport == "shm":
                shm_desc = json.loads((path / "kt_nonexpert_shm.index.json").read_text(encoding="utf-8"))
                validate_nonexpert_shm_descriptor(shm_desc)
            if pub_inventory is not None and pub_inventory.get("nonexpert_tensors") is not None:
                expected_ne_names = {item["name"] for item in pub_inventory["nonexpert_tensors"]}
                if not expected_ne_names:
                    raise ValueError("Publication inventory lists zero non-expert tensors")
                model_ne_names = model_inventory_state["expected_nonexpert_names"]
                if model_ne_names is not None and not model_ne_names.issubset(expected_ne_names):
                    missing_ne = sorted(model_ne_names - expected_ne_names)
                    raise ValueError(
                        f"Non-expert publication inventory missing required model tensors: {missing_ne}"
                    )

            if streaming:
                if raw_index.get("version") != step or not version["cpu_retired"]:
                    raise RuntimeError("Stream publication requires the matching version and retired CPU owners")
            else:
                index = ExpertCheckpoint(path)
                for item in index.index["layers"].values():
                    file = path / item["file"]
                    if file.parent != path or file.stat().st_size != item["size_bytes"]:
                        raise RuntimeError("Incomplete expert checkpoint")
        except Exception as exc:
            preflight_error = str(exc)

        preflight_errors = [None] * world_size
        dist.all_gather_object(preflight_errors, preflight_error, group=publication_group)
        if any(preflight_errors):
            return False, f"Publication preflight failed: {preflight_errors}"

        # ------------------------------------------------------------------
        # STATE 2: MUTATING (poison service BEFORE touching any weights)
        # ------------------------------------------------------------------
        version["failed"] = True
        version["updating"] = True
        shm_path_to_unlink = shm_desc["shm_path"] if shm_desc is not None else None
        try:
            # --------------------------------------------------------------
            # STATE 3: LOAD_AND_BARRIER
            # --------------------------------------------------------------
            torch.cuda.synchronize()
            NativeMoEWrapper.force_release_loader()
            for module, method in methods:
                if method is None or str(layer_id(module, method)) not in cpu_layers:
                    continue
                if method.wrapper is not None:
                    method.wrapper.cpu_infer.sync()
                    method.wrapper.weight_path = str(path)
                method.kt_config.weight_path = str(path)

            first_layer = min(map(int, native_layers))
            router_suffix = f"layers.{first_layer}.mlp.gate.weight"
            router_name, router = next(
                (name, param) for name, param in self.model.named_parameters() if name.endswith(router_suffix)
            )
            router_sample = min(64, router.numel() - 1)
            expected_router = None

            loaded = []
            loaded_tuples = set()

            def _record_and_yield(key, tensor):
                nonlocal expected_router
                nbytes = tensor.numel() * tensor.element_size()
                dtype_label = torch_dtype_to_safetensors(tensor.dtype)
                loaded.append(
                    {"name": key, "shape": list(tensor.shape), "dtype": dtype_label, "bytes": nbytes}
                )
                loaded_tuples.add((key, tuple(tensor.shape), dtype_label, nbytes))
                if key.endswith(router_suffix):
                    assert expected_router is None
                    expected_router = tensor.detach().reshape(-1)[router_sample].to(router.dtype).item()
                return key, tensor

            drop_fault_tensor = (
                os.environ.get("KTRL_PUB_FAULT_TENSOR", "model.layers.0.self_attn.q_proj.weight")
                if _fault_matches("drop_nonexpert_tensor", rank)
                else None
            )
            with publication_span("nonexpert_load_call", version=step, transport=ne_transport):
                if ne_transport == "shm":
                    with iter_nonexpert_shm_tensors(shm_desc) as shm_gen:
                        def shm_tensors():
                            for key, tensor in shm_gen:
                                if drop_fault_tensor is not None and key == drop_fault_tensor:
                                    continue
                                yield _record_and_yield(key, tensor)
                        self.model.load_weights(shm_tensors())
                else:
                    def disk_tensors():
                        for file in sorted(path.glob("model*.safetensors")):
                            with safe_open(file, framework="pt", device="cpu") as source:
                                for key in source.keys():
                                    if ".experts." in key:
                                        continue
                                    if drop_fault_tensor is not None and key == drop_fault_tensor:
                                        continue
                                    tensor = source.get_tensor(key)
                                    yield _record_and_yield(key, tensor)
                    self.model.load_weights(disk_tensors())

            # D3 FIX: 100% full-coverage non-expert inventory assertion
            if pub_inventory is not None and pub_inventory.get("nonexpert_tensors") is not None:
                expected_tuples = {
                    (item["name"], tuple(item["shape"]), item["dtype"], int(item["nbytes"]))
                    for item in pub_inventory["nonexpert_tensors"]
                }
                if loaded_tuples != expected_tuples:
                    missing = sorted(t[0] for t in (expected_tuples - loaded_tuples))
                    extra = sorted(t[0] for t in (loaded_tuples - expected_tuples))
                    raise RuntimeError(
                        f"Non-expert publication inventory mismatch: missing={missing}, extra={extra}"
                    )

            if streaming or ne_transport == "shm":
                with publication_span("nonexpert_existing_cuda_sync", version=step):
                    torch.cuda.synchronize()
                dist.monitored_barrier(group=publication_group, timeout=publication_timeout)
                if rank == 0:
                    if ne_transport == "shm" and shm_path_to_unlink is not None:
                        unlink_nonexpert_shm_path(shm_path_to_unlink)
                        shm_path_to_unlink = None
                    elif ne_transport == "disk":
                        for file in sorted(path.glob("model*.safetensors")):
                            descriptor = os.open(file, os.O_RDONLY | os.O_NOFOLLOW)
                            try:
                                os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
                            finally:
                                os.close(descriptor)
                dist.monitored_barrier(group=publication_group, timeout=publication_timeout)

            if _fault_matches("after_gpu_load", rank):
                raise RuntimeError("Explicit publication fault injection after GPU load")

            router_value = router.detach().reshape(-1)[router_sample].item()
            assert expected_router is not None
            assert router_value == expected_router

            # F1b fault points right at expert load boundary (env-var only, default OFF)
            if _fault_matches("sigkill_during_expert_load", rank):
                os.kill(os.getpid(), signal.SIGKILL)
            if _fault_matches("hang_expert_load", rank):
                time.sleep(float(os.environ.get("KTRL_PUB_FAULT_SLEEP_S", "25")))

            expert_load_start = time.monotonic()
            stream_state["loaded_layers"] = set()
            stream_state["amx_layer_digests"] = {}
            if streaming and rank == 0:
                from ktrl.weights.projection_stream import ProjectionReceiver
                stream_state["receiver"] = ProjectionReceiver(raw_index)
            with publication_span("expert_load_total", version=step):
                verified = expert_bytes = 0
                if native_count and not streaming:
                    from .gpu_projection import publish_native_checkpoint
                    verified, expert_bytes = publish_native_checkpoint(
                        methods, index, rank, world_size, self.model.load_weights,
                    )
                elif gpu_count:
                    from .gpu_projection import publish_gpu_projections
                    verified, expert_bytes = publish_gpu_projections(
                        methods, raw_index, stream_state["receiver"], publication_group,
                        load_gpu=self.model.load_weights, load_cpu=original_expert_load,
                        output=root, stream_state=stream_state, layout=layout,
                    )
                else:
                    for module, method in methods:
                        method.process_weights_after_loading(module)
            if stream_state["receiver"] is not None:
                stream_state["receiver"].finish()
                stream_state["receiver"] = None
            expert_load_seconds = time.monotonic() - expert_load_start

            if rank == 0 and stream_state["loaded_layers"] != cpu_layers:
                missing_ex = sorted(cpu_layers - stream_state["loaded_layers"])
                raise RuntimeError(f"Incomplete CPU expert layer load on rank 0: missing={missing_ex}")

            if pub_mode == "audit":
                parameter_hashes(self.model, f"published-v{step}")

            if os.environ.get("KTRL_DUMP_LOADED_WEIGHT_DIGESTS") == "1":
                gpu_hashes = _compute_gpu_parameter_hashes(self.model)
                _atomic_write_json(
                    root / f"loaded-weight-digests-v{step}-rank{rank}.json",
                    {
                        "rank": rank,
                        "actor_step": step,
                        "publication_mode": pub_mode,
                        "nonexpert_transport": ne_transport,
                        "gpu_parameters": gpu_hashes,
                        "cpu_amx_packed_layers": dict(stream_state["amx_layer_digests"]) if rank == 0 else {},
                    },
                )

            # Explicit cross-rank LOAD ACK (all_gather_object)
            nonexpert_bytes_loaded = sum(item["bytes"] for item in loaded)
            local_load_ack = {
                "ok": True,
                "rank": rank,
                "version_id": step,
                "nonce": pub_nonce,
                "nonexpert_tensor_count": len(loaded),
                "nonexpert_bytes": nonexpert_bytes_loaded,
                "frequency_layout": layout,
                "native_gpu_moe": bool(native_count),
                "expert_layers": len(methods) if gpu_count or rank == 0 else 0,
                "cpu_expert_layers": len(stream_state["loaded_layers"]),
                "gpu_experts_per_layer": gpu_count,
                "gpu_projections_verified": verified,
                "gpu_expert_bytes": expert_bytes,
                "expert_gpu_staging_bytes": 0,
            }
            load_acks = [None] * world_size
            dist.all_gather_object(load_acks, local_load_ack, group=publication_group)
            for peer_rank, ack in enumerate(load_acks):
                if (
                    not isinstance(ack, dict)
                    or not ack.get("ok")
                    or ack.get("rank") != peer_rank
                    or ack.get("version_id") != step
                    or ack.get("nonce") != pub_nonce
                    or ack.get("nonexpert_tensor_count") != len(loaded)
                    or ack.get("nonexpert_bytes") != nonexpert_bytes_loaded
                    or ack.get("native_gpu_moe") != bool(native_count)
                    or ack.get("gpu_experts_per_layer") != gpu_count
                    or ack.get("frequency_layout") != layout
                    or ack.get("cpu_expert_layers") != (len(cpu_layers) if peer_rank == 0 else 0)
                    or ack.get("gpu_expert_bytes") != expert_bytes
                    or ack.get("gpu_projections_verified") != 3 * gpu_layers
                    or (gpu_count and ack.get("expert_layers") != len(methods))
                    or ack.get("expert_gpu_staging_bytes") != 0
                ):
                    raise RuntimeError(f"Cross-rank load_ack mismatch on peer rank {peer_rank}: {ack}")
            if load_acks[0]["expert_layers"] != len(methods):
                raise RuntimeError(f"Rank 0 expert layer coverage mismatch in load_ack: {load_acks[0]}")

            # Keep the service blocked until every rank has confirmed the graph mode.
            graph_start = time.monotonic()
            checked_tensors = 0
            graph_error = None
            with publication_span("graph_reuse" if reuse else "graph_recapture", version=step):
                if reuse:
                    try:
                        torch.cuda.synchronize()
                        checked_tensors = guard.verify(self)
                    except Exception as exc:
                        graph_error = str(exc)
                else:
                    if _fault_matches("graph_recapture_fail", rank):
                        raise RuntimeError("Injected CUDA graph capture failure")
                    version["capturing_graphs"] = True
                    try:
                        self.init_device_graphs()
                        torch.cuda.synchronize()
                        if guard is not None:
                            guard.baseline = None
                            guard.observe(self)
                    finally:
                        version["capturing_graphs"] = False
            graph_seconds = time.monotonic() - graph_start

            # Explicit cross-rank GRAPH ACK (all_gather_object) + final monitored_barrier
            local_graph_ack = {
                "ok": True,
                "rank": rank,
                "version_id": step,
                "nonce": pub_nonce,
                "graph_recaptured": not reuse,
                "graph_reused": reuse,
                "graph_error": graph_error,
            }
            graph_acks = [None] * world_size
            dist.all_gather_object(graph_acks, local_graph_ack, group=publication_group)
            for peer_rank, ack in enumerate(graph_acks):
                if (
                    not isinstance(ack, dict)
                    or not ack.get("ok")
                    or ack.get("graph_error") is not None
                    or ack.get("graph_recaptured") is not (not reuse)
                    or ack.get("graph_reused") is not reuse
                    or ack.get("rank") != peer_rank
                    or ack.get("version_id") != step
                    or ack.get("nonce") != pub_nonce
                ):
                    raise RuntimeError(f"Cross-rank graph_ack mismatch on peer rank {peer_rank}: {ack}")
            dist.monitored_barrier(group=publication_group, timeout=publication_timeout)

            # --------------------------------------------------------------
            # STATE 4: ATOMIC_READY (synchronized file commit + in-memory flip)
            # --------------------------------------------------------------
            proof = {
                "rank": rank,
                "version": str(path),
                "cpu_expert_layers": len(stream_state["loaded_layers"]),
                "gpu_expert_layers": gpu_layers,
                "frequency_layout": layout,
                "native_gpu_moe": bool(native_count),
                "gpu_experts_per_layer": gpu_count,
                "gpu_projections_verified": verified,
                "gpu_expert_bytes": expert_bytes,
                "router_name": router_name,
                "router_flat_index": router_sample,
                "router_value": router_value,
                "checkpoint_router_value": expected_router,
                "expert_gpu_staging_bytes": 0,
                "nonexpert_tensor_count": len(loaded),
                "nonexpert_bytes": nonexpert_bytes_loaded,
                "nonexpert_tensors": loaded,
                "graph_recaptured": not reuse,
                "graph_reused": reuse,
                "graph_tensors_checked": checked_tensors,
                "policy_version": label,
                "actor_step": step,
                "publication_mode": pub_mode,
                "nonexpert_transport": ne_transport,
                "publication_nonce": pub_nonce,
                "inventory_digest": inventory_digest,
                "publication_rendezvous_backend": "gloo",
                "expert_load_seconds": expert_load_seconds,
                "graph_capture_seconds": 0.0 if reuse else graph_seconds,
                "graph_verify_seconds": graph_seconds if reuse else 0.0,
                "manifest_sha256": manifest_sha,
            }
            for filename in (f"published-rank{rank}.json", f"published-{label}-rank{rank}.json"):
                _atomic_write_json(root / filename, proof)

            version["checkpoint"] = str(path)
            version["manifest_sha256"] = manifest_sha
            version["inventory_digest"] = inventory_digest
            version["value"] = label
            version["cpu_retired"] = False
            version["failed"] = False
            version["updating"] = False
            with publication_span("serving_rank_ready", version=step, rank=rank):
                pass
            return True, f"Published Actor step {step}"
        except BaseException as exc:
            import traceback
            traceback.print_exc()
            if stream_state["receiver"] is not None:
                try:
                    stream_state["receiver"].close()
                except Exception:
                    pass
                stream_state["receiver"] = None
            if rank == 0 and shm_path_to_unlink is not None:
                try:
                    unlink_nonexpert_shm_path(shm_path_to_unlink)
                except OSError:
                    pass
            try:
                _atomic_write_json(
                    root / f"publication-failed-rank{rank}.json",
                    dict(
                        checkpoint=str(path),
                        policy_version=label,
                        manifest_sha256=manifest_sha,
                        publication_mode=pub_mode,
                        nonexpert_transport=ne_transport,
                        error=str(exc),
                        exit_code=81,
                        failed_closed=True,
                    ),
                )
            except OSError:
                pass
            # Abort all ranks to prevent serving a mixed policy after partial mutation.
            os._exit(81)

    ModelRunner.update_weights_from_disk = update
