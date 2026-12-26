"""Hooks that let a KT-SGLang rollout service receive new policy weights from the Actor.

`install()` runs in every service process before SGLang starts. It replaces the entry points
that load weights and serve requests, so that a request can never see a half-written policy:

    preflight.py    check a publication without changing anything
    publication.py  load it, compare all ranks, then switch to the new policy
    cpu_idle.py     release the CPU expert copies while the service is idle
    state.py        what is shared between the hooks and the publications
"""

import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open

from ktrl.weights.projection_stream import load_native_projection_layer
from .checkpoint import ExpertCheckpoint
from .cpu_idle import retire_cpu_experts
from .expert_verify import verify_native_expert
from .forward_trace import attach
from .gpu_projection import frequency_layout, validate_gpu_methods
from .publication import publish
from .state import ServingState


def install():
    from kt_kernel.utils.amx import NativeMoEWrapper
    from sglang.srt.layers.logits_processor import LogitsProcessor
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.cuda_graph_runner import CudaGraphRunner

    state = ServingState()
    _hook_model_loading(state, ModelRunner)
    _hook_expert_loading(state, NativeMoEWrapper)
    _hook_forward(state, ModelRunner)
    _hook_graph_replay(state, CudaGraphRunner)
    _hook_logits(state, LogitsProcessor)

    def update_weights_from_disk(self, model_path, load_format, weight_name_filter=None, recapture_cuda_graph=False):
        state.register_worker()
        state.publication_group()
        state.flush_replay_counts()
        if load_format == "ktrl_cpu_idle":
            return retire_cpu_experts(state, self, model_path)
        return publish(state, self, model_path, recapture_cuda_graph)

    ModelRunner.update_weights_from_disk = update_weights_from_disk


def _nonexpert_names(runner) -> set[str] | None:
    """Names every publication must contain, or None if the service was not started from local files."""
    model_path_raw = getattr(getattr(runner, "model_config", None), "model_path", None)
    if not model_path_raw:
        return None
    model_dir = Path(model_path_raw)
    if not model_dir.is_dir():
        return None
    names: set[str] = set()
    for shard in sorted(model_dir.glob("model*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as source:
            for key in source.keys():
                if ".experts." in key or "rotary_emb.inv_freq" in key:
                    continue
                names.add(key)
    return names if names else None


def _hook_model_loading(state, ModelRunner):
    original_load = ModelRunner.load_model

    def load_model(self, *args, **kwargs):
        result = original_load(self, *args, **kwargs)
        budget = state.gpu_budget(self)
        if budget:
            methods = state.expert_layers(self)
            self._ktrl_layout = frequency_layout(self.server_args, methods, budget)
            validate_gpu_methods(methods, dist.get_rank(), dist.get_world_size(), budget, layout=self._ktrl_layout)
        state.register_worker()
        state.expected_nonexpert_names = _nonexpert_names(self)
        if os.environ.get("KTRL_FORWARD_TRACE"):
            state.write_parameter_hashes(self.model, "cold")
            self._ktrl_trace_handles = attach(self.model, state.root / "trace", lambda: state.policy)
        return result

    ModelRunner.load_model = load_model


def _hook_expert_loading(state, NativeMoEWrapper):
    original_loader = NativeMoEWrapper._create_loader
    state.load_expert = original_load = NativeMoEWrapper.load_weights

    def create_loader(method, path):
        if (Path(path) / "kt_full_experts.index.json").exists():
            if method != "BF16":
                raise ValueError("M3 requires BF16")
            return ExpertCheckpoint(path)
        return original_loader(method, path)

    def load_weights(self, *args, **kwargs):
        stream = state.stream
        if stream["receiver"] is not None:
            mapping = args[0] if args else kwargs["physical_to_logical_map_cpu"]
            proof = load_native_projection_layer(self, mapping, stream["receiver"], state.root)
            stream["loaded_layers"].add(str(self.layer_idx))
            if isinstance(proof, dict) and "amx_packed_sha256" in proof:
                stream["amx_layer_digests"][str(self.layer_idx)] = proof["amx_packed_sha256"]
            return None
        result = original_load(self, *args, **kwargs)
        if (Path(self.weight_path) / "kt_full_experts.index.json").exists():
            mapping = args[0] if args else kwargs["physical_to_logical_map_cpu"]
            assert mapping.device.type == "cpu"
            assert torch.equal(
                mapping.reshape(-1), torch.arange(mapping.numel(), dtype=mapping.dtype)
            ), "Phase 1 requires identity expert placement"
            proof = verify_native_expert(self, self.weight_path)
            step = json.loads((Path(self.weight_path) / "trainer_state.json").read_text())["global_step"]
            (state.root / f"cpu-verified-v{step}-layer{self.layer_idx}.json").write_text(json.dumps(proof))
            stream["loaded_layers"].add(str(self.layer_idx))
        return result

    NativeMoEWrapper._create_loader = staticmethod(create_loader)
    NativeMoEWrapper.load_weights = load_weights


def _hook_forward(state, ModelRunner):
    original_forward = ModelRunner.forward

    def forward(self, *args, **kwargs):
        if state.blocked:
            raise RuntimeError(
                f"Rollout blocked during/after publication state: "
                f"failed={state.failed}, updating={state.updating}, cpu_retired={state.cpu_retired}"
            )
        if state.graph_guard is not None:
            state.graph_guard.observe(self)
        return original_forward(self, *args, **kwargs)

    ModelRunner.forward = forward


def _hook_graph_replay(state, CudaGraphRunner):
    """Count CUDA graph replays per policy. The controller uses them to see that the graphs are in use."""
    original_replay = CudaGraphRunner.replay

    def replay(self, *args, **kwargs):
        result = original_replay(self, *args, **kwargs)
        counts = state.replay_counts
        counts[state.policy] = counts.get(state.policy, 0) + 1
        if counts[state.policy] == 1:
            state.flush_replay_counts()
        return result

    CudaGraphRunner.replay = replay

    if os.environ.get("KTRL_ONLINE_PHASES") == "1":
        import phase_hooks
        original_phase_end = phase_hooks.end

        def phase_end():
            result = original_phase_end()
            state.flush_replay_counts()
            return result

        phase_hooks.end = phase_end


def _hook_logits(state, LogitsProcessor):
    original_logits = LogitsProcessor.forward

    def forward(self, *args, **kwargs):
        if state.capturing_graphs:
            return original_logits(self, *args, **kwargs)
        if state.blocked:
            raise RuntimeError("Publication failed or in progress, service requires recovery")
        result = original_logits(self, *args, **kwargs)
        metadata = args[3] if len(args) > 3 else kwargs["logits_metadata"]
        if dist.get_rank() == 0 and metadata.forward_mode.is_extend() and result.next_token_logits is not None:
            requested = state.root / "capture-next-prefill.json"
            if requested.exists():
                name = json.loads(requested.read_text())["filename"]
                assert Path(name).name == name and name.endswith(".pt")
                torch.save(result.next_token_logits.detach().float().cpu(), state.root / name)
                requested.unlink()
            if not os.environ.get("KTRL_SKIP_LOGITS_DUMP"):
                torch.save(result.next_token_logits.detach().float().cpu(), state.root / (state.policy + "-logits.pt"))
        return result

    LogitsProcessor.forward = forward
