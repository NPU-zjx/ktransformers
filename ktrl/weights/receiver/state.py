"""What one TP rank of the rollout service knows about the policy it serves."""

import hashlib
import json
import os
from pathlib import Path
import time

import torch
import torch.distributed as dist

from ktrl.weights.publication_trace import profiled
from .faults import resolve_publication_timeout
from .gpu_projection import native_gpu_layers
from .graph_reuse import GraphGuard


def atomic_write_json(target: Path, payload: dict) -> None:
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    raw = json.dumps(payload, separators=(",", ":"))
    with tmp.open("w", encoding="utf-8") as handle:
        handle.write(raw)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, target)


def gpu_parameter_hashes(model):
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


class ServingState:
    """Shared by the SGLang hooks and by every publication. One object per service process."""

    def __init__(self):
        self.root = Path(os.environ["KTRL_PUBLICATION_OUTPUT"])

        # The policy being served. Only a finished publication changes these three.
        self.policy = "v0"
        self.checkpoint = None
        self.manifest_sha256 = None

        # Requests are refused while any of these is set. `failed` is set before the first weight
        # changes and cleared after the last check, so a broken publication can never be served.
        self.failed = False
        self.updating = False
        self.cpu_retired = False
        self.capturing_graphs = False

        self.native_count = int(os.environ.get("KTRL_NATIVE_GPU_EXPERTS", 0))
        self.graph_guard = GraphGuard() if os.environ.get("KTRL_REUSE_CUDA_GRAPH") == "1" else None
        if self.graph_guard is not None and not self.native_count:
            raise ValueError("CUDA graph reuse requires native GPU experts")

        self.expected_nonexpert_names = None  # From the model the service started with.
        self.stream = {"receiver": None, "loaded_layers": set(), "amx_layer_digests": {}}
        self.load_expert = None  # KT's own NativeMoEWrapper.load_weights, set when it is hooked.
        self.replay_counts = {}
        self.group = None
        self.timeout = resolve_publication_timeout()

    @property
    def blocked(self):
        return self.failed or self.updating or self.cpu_retired

    def gpu_budget(self, runner):
        return self.native_count or int(getattr(runner.server_args, "kt_num_gpu_experts", 0) or 0)

    def expert_layers(self, runner):
        """Pairs of expert module and KT method. The method is None for native SGLang experts."""
        if self.native_count:
            if getattr(runner.server_args, "kt_weight_path", None):
                raise ValueError("Native GPU MoE cannot use a KT expert wrapper")
            return native_gpu_layers(runner.model, self.native_count)
        return [(m, m.quant_method) for m in runner.model.modules()
                if type(getattr(m, "quant_method", None)).__name__ == "KTEPWrapperMethod"]

    def publication_group(self):
        if self.group is None:
            # Rank 0 loads and verifies CPU experts while its peers wait. A
            # GPU barrier would start the NCCL watchdog during that CPU work.
            self.group = dist.new_group(backend="gloo", timeout=self.timeout)
        return self.group

    def from_every_rank(self, value):
        values = [None] * dist.get_world_size()
        dist.all_gather_object(values, value, group=self.group)
        return values

    def wait_for_every_rank(self):
        dist.monitored_barrier(group=self.group, timeout=self.timeout)

    def register_worker(self):
        """Tell the controller which process serves this rank."""
        rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
        atomic_write_json(
            self.root / f"tp-worker-rank{rank}.pid",
            {
                "rank": rank,
                "pid": os.getpid(),
                "pgid": os.getpgrp(),
                "ppid": os.getppid(),
                "time_unix_ns": time.time_ns(),
            },
        )

    def flush_replay_counts(self):
        target = self.root / f"replays-rank{dist.get_rank()}.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.replay_counts))
        temporary.replace(target)

    @profiled("serving_parameter_hashes")
    def write_parameter_hashes(self, model, stage):
        records = gpu_parameter_hashes(model)
        (self.root / f"parameters-{stage}-rank{dist.get_rank()}.json").write_text(json.dumps(records))
