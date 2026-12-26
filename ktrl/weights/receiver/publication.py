"""Load one checked policy into the running service, compare all TP ranks, then switch to it.

Once `run` has blocked the service, every failure ends the process with exit code 81. The weights may be
half new by then, and only a restart from a complete checkpoint makes the service safe again.
"""

import os
import signal
import time
import traceback

from safetensors import safe_open
import torch
import torch.distributed as dist

from ktrl.weights.nonexpert_shm import iter_nonexpert_shm_tensors, torch_dtype_to_safetensors, unlink_nonexpert_shm_path
from ktrl.weights.projection_stream import ProjectionReceiver
from ktrl.weights.publication_trace import publication_span
from .faults import fault_matches
from .gpu_projection import layer_id, publish_gpu_projections, publish_native_checkpoint
from .preflight import preflight
from .state import atomic_write_json, gpu_parameter_hashes

EXIT_CODE = 81


def publish(state, runner, model_path, recapture_cuda_graph):
    """Return (success, message) like SGLang's own update_weights_from_disk."""
    plan, reply = preflight(state, runner, model_path, recapture_cuda_graph)
    return reply if plan is None else Publication(state, runner, plan).run()


class Publication:
    def __init__(self, state, runner, plan):
        self.state, self.runner, self.plan = state, runner, plan
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.shm_path = plan.shm["shm_path"] if plan.shm is not None else None  # Until it is unlinked.
        self.loaded = []            # One entry per non-expert tensor given to SGLang.
        self.projections = 0        # GPU expert projections read back and compared.
        self.gpu_expert_bytes = 0

    def run(self):
        self.state.failed = True
        self.state.updating = True
        try:
            self.point_cpu_experts_to_checkpoint()
            self.find_router()
            self.load_nonexpert_weights()
            self.check_nonexpert_inventory()
            self.release_nonexpert_source()
            self.check_router()
            self.load_expert_weights()
            self.write_weight_hashes()
            self.compare_loaded_weights()
            self.refresh_graphs()
            self.compare_graphs()
            return self.switch_policy()
        except BaseException as exc:
            self.stop_service(exc)

    # ------------------------------------------------------------ load

    def point_cpu_experts_to_checkpoint(self):
        from kt_kernel.utils.amx import NativeMoEWrapper
        torch.cuda.synchronize()
        NativeMoEWrapper.force_release_loader()
        for module, method in self.plan.methods:
            if method is None or str(layer_id(module, method)) not in self.plan.cpu_layers:
                continue
            if method.wrapper is not None:
                method.wrapper.cpu_infer.sync()
                method.wrapper.weight_path = str(self.plan.path)
            method.kt_config.weight_path = str(self.plan.path)

    def find_router(self):
        """One value of the first router shows whether SGLang really wrote the new weights to the GPU."""
        self.router_suffix = f"layers.{min(map(int, self.plan.layers))}.mlp.gate.weight"
        self.router_name, self.router = next(
            (name, param) for name, param in self.runner.model.named_parameters() if name.endswith(self.router_suffix)
        )
        self.router_index = min(64, self.router.numel() - 1)
        self.expected_router = None

    def load_nonexpert_weights(self):
        plan = self.plan
        dropped = (
            os.environ.get("KTRL_PUB_FAULT_TENSOR", "model.layers.0.self_attn.q_proj.weight")
            if fault_matches("drop_nonexpert_tensor", self.rank)
            else None
        )

        def from_disk():
            for file in sorted(plan.path.glob("model*.safetensors")):
                with safe_open(file, framework="pt", device="cpu") as source:
                    for key in source.keys():
                        if ".experts." not in key and key != dropped:
                            tensor = source.get_tensor(key)
                            self.note_loaded(key, tensor)
                            yield key, tensor

        def from_shm(tensors):
            for key, tensor in tensors:
                if key != dropped:
                    self.note_loaded(key, tensor)
                    yield key, tensor

        with publication_span("nonexpert_load_call", version=plan.step, transport=plan.transport):
            if plan.transport == "shm":
                with iter_nonexpert_shm_tensors(plan.shm) as tensors:
                    self.runner.model.load_weights(from_shm(tensors))
            else:
                self.runner.model.load_weights(from_disk())

    def note_loaded(self, key, tensor):
        self.loaded.append({
            "name": key,
            "shape": list(tensor.shape),
            "dtype": torch_dtype_to_safetensors(tensor.dtype),
            "bytes": tensor.numel() * tensor.element_size(),
        })
        if key.endswith(self.router_suffix):
            assert self.expected_router is None
            self.expected_router = tensor.detach().reshape(-1)[self.router_index].to(self.router.dtype).item()

    def check_nonexpert_inventory(self):
        inventory = self.plan.inventory
        if inventory is None or inventory.get("nonexpert_tensors") is None:
            return
        loaded = {(t["name"], tuple(t["shape"]), t["dtype"], t["bytes"]) for t in self.loaded}
        expected = {(t["name"], tuple(t["shape"]), t["dtype"], int(t["nbytes"])) for t in inventory["nonexpert_tensors"]}
        if loaded != expected:
            missing = sorted(t[0] for t in (expected - loaded))
            extra = sorted(t[0] for t in (loaded - expected))
            raise RuntimeError(f"Non-expert publication inventory mismatch: missing={missing}, extra={extra}")

    def release_nonexpert_source(self):
        """Free the shared memory or page cache as soon as every rank has copied the weights to its GPU."""
        plan = self.plan
        if not plan.streaming and plan.transport != "shm":
            return
        with publication_span("nonexpert_existing_cuda_sync", version=plan.step):
            torch.cuda.synchronize()
        self.state.wait_for_every_rank()
        if self.rank == 0:
            if plan.transport == "shm":
                unlink_nonexpert_shm_path(self.shm_path)
                self.shm_path = None
            else:
                for file in sorted(plan.path.glob("model*.safetensors")):
                    descriptor = os.open(file, os.O_RDONLY | os.O_NOFOLLOW)
                    try:
                        os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
                    finally:
                        os.close(descriptor)
        self.state.wait_for_every_rank()

    def check_router(self):
        if fault_matches("after_gpu_load", self.rank):
            raise RuntimeError("Explicit publication fault injection after GPU load")
        self.router_value = self.router.detach().reshape(-1)[self.router_index].item()
        assert self.expected_router is not None
        assert self.router_value == self.expected_router

    def load_expert_weights(self):
        if fault_matches("sigkill_during_expert_load", self.rank):
            os.kill(os.getpid(), signal.SIGKILL)
        if fault_matches("hang_expert_load", self.rank):
            time.sleep(float(os.environ.get("KTRL_PUB_FAULT_SLEEP_S", "25")))

        state, plan, stream, load_gpu = self.state, self.plan, self.state.stream, self.runner.model.load_weights
        start = time.monotonic()
        stream["loaded_layers"] = set()
        stream["amx_layer_digests"] = {}
        if plan.streaming and self.rank == 0:
            stream["receiver"] = ProjectionReceiver(plan.index)
        with publication_span("expert_load_total", version=plan.step):
            if state.native_count and not plan.streaming:
                self.projections, self.gpu_expert_bytes = publish_native_checkpoint(
                    plan.methods, plan.experts, self.rank, self.world, load_gpu,
                )
            elif plan.gpu_count:
                self.projections, self.gpu_expert_bytes = publish_gpu_projections(
                    plan.methods, plan.index, stream["receiver"], state.group,
                    load_gpu=load_gpu, load_cpu=state.load_expert,
                    output=state.root, stream_state=stream, layout=plan.layout,
                )
            else:
                for module, method in plan.methods:
                    method.process_weights_after_loading(module)
        if stream["receiver"] is not None:
            stream["receiver"].finish()
            stream["receiver"] = None
        self.expert_load_seconds = time.monotonic() - start

        if self.rank == 0 and stream["loaded_layers"] != plan.cpu_layers:
            missing = sorted(plan.cpu_layers - stream["loaded_layers"])
            raise RuntimeError(f"Incomplete CPU expert layer load on rank 0: missing={missing}")

    def write_weight_hashes(self):
        plan, model = self.plan, self.runner.model
        if plan.mode == "audit":
            self.state.write_parameter_hashes(model, f"published-v{plan.step}")
        if os.environ.get("KTRL_DUMP_LOADED_WEIGHT_DIGESTS") == "1":
            gpu_hashes = gpu_parameter_hashes(model)
            atomic_write_json(
                self.state.root / f"loaded-weight-digests-v{plan.step}-rank{self.rank}.json",
                {
                    "rank": self.rank,
                    "actor_step": plan.step,
                    "publication_mode": plan.mode,
                    "nonexpert_transport": plan.transport,
                    "gpu_parameters": gpu_hashes,
                    "cpu_amx_packed_layers": dict(self.state.stream["amx_layer_digests"]) if self.rank == 0 else {},
                },
            )

    # ------------------------------------------------------------ compare all ranks

    def compare_loaded_weights(self):
        """Every rank must have loaded the same publication completely."""
        plan, native = self.plan, bool(self.state.native_count)
        self.nonexpert_bytes = sum(item["bytes"] for item in self.loaded)
        acks = self.state.from_every_rank({
            "ok": True,
            "rank": self.rank,
            "version_id": plan.step,
            "nonce": plan.nonce,
            "nonexpert_tensor_count": len(self.loaded),
            "nonexpert_bytes": self.nonexpert_bytes,
            "frequency_layout": plan.layout,
            "native_gpu_moe": native,
            "expert_layers": len(plan.methods) if plan.gpu_count or self.rank == 0 else 0,
            "cpu_expert_layers": len(self.state.stream["loaded_layers"]),
            "gpu_experts_per_layer": plan.gpu_count,
            "gpu_projections_verified": self.projections,
            "gpu_expert_bytes": self.gpu_expert_bytes,
            "expert_gpu_staging_bytes": 0,
        })
        for peer, ack in enumerate(acks):
            if (
                not isinstance(ack, dict)
                or not ack.get("ok")
                or ack.get("rank") != peer
                or ack.get("version_id") != plan.step
                or ack.get("nonce") != plan.nonce
                or ack.get("nonexpert_tensor_count") != len(self.loaded)
                or ack.get("nonexpert_bytes") != self.nonexpert_bytes
                or ack.get("native_gpu_moe") != native
                or ack.get("gpu_experts_per_layer") != plan.gpu_count
                or ack.get("frequency_layout") != plan.layout
                or ack.get("cpu_expert_layers") != (len(plan.cpu_layers) if peer == 0 else 0)
                or ack.get("gpu_expert_bytes") != self.gpu_expert_bytes
                or ack.get("gpu_projections_verified") != 3 * plan.gpu_layers
                or (plan.gpu_count and ack.get("expert_layers") != len(plan.methods))
                or ack.get("expert_gpu_staging_bytes") != 0
            ):
                raise RuntimeError(f"Cross-rank load_ack mismatch on peer rank {peer}: {ack}")
        if acks[0]["expert_layers"] != len(plan.methods):
            raise RuntimeError(f"Rank 0 expert layer coverage mismatch in load_ack: {acks[0]}")

    def refresh_graphs(self):
        """Capture the CUDA graphs again, or check that the old ones still point at the same tensors."""
        state, reuse = self.state, self.plan.reuse_graphs
        self.graph_tensors, self.graph_error = 0, None
        start = time.monotonic()
        with publication_span("graph_reuse" if reuse else "graph_recapture", version=self.plan.step):
            if reuse:
                try:
                    torch.cuda.synchronize()
                    self.graph_tensors = state.graph_guard.verify(self.runner)
                except Exception as exc:
                    self.graph_error = str(exc)
            else:
                if fault_matches("graph_recapture_fail", self.rank):
                    raise RuntimeError("Injected CUDA graph capture failure")
                state.capturing_graphs = True
                try:
                    self.runner.init_device_graphs()
                    torch.cuda.synchronize()
                    if state.graph_guard is not None:
                        state.graph_guard.baseline = None
                        state.graph_guard.observe(self.runner)
                finally:
                    state.capturing_graphs = False
        self.graph_seconds = time.monotonic() - start

    def compare_graphs(self):
        """Keep the service blocked until every rank has confirmed the same graph mode."""
        plan, reuse = self.plan, self.plan.reuse_graphs
        acks = self.state.from_every_rank({
            "ok": True,
            "rank": self.rank,
            "version_id": plan.step,
            "nonce": plan.nonce,
            "graph_recaptured": not reuse,
            "graph_reused": reuse,
            "graph_error": self.graph_error,
        })
        for peer, ack in enumerate(acks):
            if (
                not isinstance(ack, dict)
                or not ack.get("ok")
                or ack.get("graph_error") is not None
                or ack.get("graph_recaptured") is not (not reuse)
                or ack.get("graph_reused") is not reuse
                or ack.get("rank") != peer
                or ack.get("version_id") != plan.step
                or ack.get("nonce") != plan.nonce
            ):
                raise RuntimeError(f"Cross-rank graph_ack mismatch on peer rank {peer}: {ack}")
        self.state.wait_for_every_rank()

    # ------------------------------------------------------------ finish

    def switch_policy(self):
        """Write the receipt, then unblock requests. The controller reads the receipt of every rank."""
        state, plan = self.state, self.plan
        receipt = {
            "rank": self.rank,
            "version": str(plan.path),
            "cpu_expert_layers": len(state.stream["loaded_layers"]),
            "gpu_expert_layers": plan.gpu_layers,
            "frequency_layout": plan.layout,
            "native_gpu_moe": bool(state.native_count),
            "gpu_experts_per_layer": plan.gpu_count,
            "gpu_projections_verified": self.projections,
            "gpu_expert_bytes": self.gpu_expert_bytes,
            "router_name": self.router_name,
            "router_flat_index": self.router_index,
            "router_value": self.router_value,
            "checkpoint_router_value": self.expected_router,
            "expert_gpu_staging_bytes": 0,
            "nonexpert_tensor_count": len(self.loaded),
            "nonexpert_bytes": self.nonexpert_bytes,
            "nonexpert_tensors": self.loaded,
            "graph_recaptured": not plan.reuse_graphs,
            "graph_reused": plan.reuse_graphs,
            "graph_tensors_checked": self.graph_tensors,
            "policy_version": plan.policy,
            "actor_step": plan.step,
            "publication_mode": plan.mode,
            "nonexpert_transport": plan.transport,
            "publication_nonce": plan.nonce,
            "inventory_digest": plan.inventory_digest,
            "publication_rendezvous_backend": "gloo",
            "expert_load_seconds": self.expert_load_seconds,
            "graph_capture_seconds": 0.0 if plan.reuse_graphs else self.graph_seconds,
            "graph_verify_seconds": self.graph_seconds if plan.reuse_graphs else 0.0,
            "manifest_sha256": plan.manifest_sha256,
        }
        for filename in (f"published-rank{self.rank}.json", f"published-{plan.policy}-rank{self.rank}.json"):
            atomic_write_json(state.root / filename, receipt)

        state.checkpoint = str(plan.path)
        state.manifest_sha256 = plan.manifest_sha256
        state.policy = plan.policy
        state.cpu_retired = False
        state.failed = False
        state.updating = False
        with publication_span("serving_rank_ready", version=plan.step, rank=self.rank):
            pass
        return True, f"Published Actor step {plan.step}"

    def stop_service(self, exc):
        """End this rank. Its peers fail at their next exchange, so no rank keeps serving a mixed policy."""
        state, plan = self.state, self.plan
        traceback.print_exc()
        if state.stream["receiver"] is not None:
            try:
                state.stream["receiver"].close()
            except Exception:
                pass
            state.stream["receiver"] = None
        if self.rank == 0 and self.shm_path is not None:
            try:
                unlink_nonexpert_shm_path(self.shm_path)
            except OSError:
                pass
        try:
            atomic_write_json(
                state.root / f"publication-failed-rank{self.rank}.json",
                dict(
                    checkpoint=str(plan.path),
                    policy_version=plan.policy,
                    manifest_sha256=plan.manifest_sha256,
                    publication_mode=plan.mode,
                    nonexpert_transport=plan.transport,
                    error=str(exc),
                    exit_code=EXIT_CODE,
                    failed_closed=True,
                ),
            )
        except OSError:
            pass
        os._exit(EXIT_CODE)
