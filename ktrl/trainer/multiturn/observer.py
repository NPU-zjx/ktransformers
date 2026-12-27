"""Fail-closed formal observer for KTRL without sitecustomize or per-op hooks.

Writes profiles/observer-config-<pid>.jsonl matching veRL's formal_observer
schema and imports formal_observer/allocator_observer.py as a normal module
(verifying its frozen SHA256) to record 0.5 s allocated/reserved samples per
Actor rank.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

ALLOCATOR_OBSERVER_EXPECTED_SHA256 = "1d29c759d9cc701c3f2376ebfdb5fab128273bb303a15c399e72e1dacdd8691a"

_EMIT_LOCK = threading.Lock()


def observer_requested(multiturn: dict[str, Any]) -> bool:
    """A recipe asks for the observer with formal_observer_dir. Setting SEVENTASK_OBSERVER_LEVEL asks for it too."""
    return bool(multiturn.get("formal_observer_dir") or os.environ.get("SEVENTASK_OBSERVER_LEVEL"))


def require_formal_observer_level() -> str:
    """Fail closed unless SEVENTASK_OBSERVER_LEVEL is explicitly 'formal'."""
    level = os.environ.get("SEVENTASK_OBSERVER_LEVEL", "")
    if level != "formal":
        raise RuntimeError(
            f"The formal observer needs SEVENTASK_OBSERVER_LEVEL=formal, got {level!r}. "
            "It runs because multiturn.formal_observer_dir or this variable is set"
        )
    if os.environ.get("P4_PROFILE_ALL_UPDATES", "0") != "0":
        raise RuntimeError("P4_PROFILE_ALL_UPDATES must be '0' under formal observer")
    return level


def resolve_profiles_dir(default_root: Path | None = None) -> Path:
    base = os.environ.get("GPU_PROFILE_OUT")
    if base:
        out = Path(base) / "profiles"
    elif default_root is not None:
        out = Path(default_root) / "profiles"
    else:
        raise RuntimeError("GPU_PROFILE_OUT or default_root is required for formal observer output")
    out.mkdir(parents=True, exist_ok=True)
    return out


def make_emitter(profiles_dir: Path):
    profiles_dir = Path(profiles_dir)
    profiles_dir.mkdir(parents=True, exist_ok=True)

    def emit(kind: str, **fields: Any) -> None:
        row = dict(
            pid=os.getpid(),
            time_ns=time.time_ns(),
            monotonic_ns=time.monotonic_ns(),
            **fields,
        )
        with _EMIT_LOCK, (profiles_dir / f"{kind}-{os.getpid()}.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, default=str) + "\n")

    return emit


def emit_observer_config(
    profiles_dir: Path,
    *,
    role: str,
    client_semaphore_cap: int,
    rank: int | None = None,
) -> Path:
    level = require_formal_observer_level()
    emit = make_emitter(profiles_dir)
    fields: dict[str, Any] = dict(
        mode="light",
        observer_level=level,
        collective_audit_dispatch_mode=False,
        client_semaphore_cap=int(client_semaphore_cap),
        heavy_profiler=False,
        module_hooks=False,
        per_token_stream=False,
        extra_tensor_audits=False,
        nccl_debug=os.environ.get("NCCL_DEBUG"),
        role=role,
    )
    if rank is not None:
        fields["rank"] = int(rank)
    emit("observer-config", **fields)
    return Path(profiles_dir) / f"observer-config-{os.getpid()}.jsonl"


def load_allocator_observer_module(formal_observer_dir: Path):
    """Import formal_observer/allocator_observer.py as a normal module after verifying SHA256."""
    mod_path = (Path(formal_observer_dir) / "allocator_observer.py").resolve()
    if not mod_path.is_file():
        raise FileNotFoundError(f"Missing formal_observer allocator_observer.py: {mod_path}")
    actual_sha = hashlib.sha256(mod_path.read_bytes()).hexdigest()
    if actual_sha != ALLOCATOR_OBSERVER_EXPECTED_SHA256:
        raise ValueError(
            f"allocator_observer.py SHA256 mismatch: got {actual_sha}, expected {ALLOCATOR_OBSERVER_EXPECTED_SHA256}"
        )
    spec = importlib.util.spec_from_file_location("seventask_formal_allocator_observer", str(mod_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load module spec for {mod_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, actual_sha


class ActorAllocatorAdapter:
    """Thin lifecycle bridge allowing formal_observer/allocator_observer.install() to observe KTRL Actor."""

    def initialize(self):
        return None

    def forward_backward_batch(self, *, forward_only: bool = False):
        del forward_only
        return None

    def optimizer_step(self):
        return None

    def to(self, *args, **kwargs):
        del args, kwargs
        return None


def start_actor_allocator_observer(
    profiles_dir: Path,
    formal_observer_dir: Path,
) -> tuple[ActorAllocatorAdapter, str]:
    """Start the 0.5 s CUDA allocator sampler thread via formal_observer/allocator_observer.py."""
    require_formal_observer_level()
    module, sha = load_allocator_observer_module(formal_observer_dir)
    emit = make_emitter(profiles_dir)
    # Create a fresh subclass per process so install() attaches cleanly.
    cls = type("KtrlActorAllocatorBridge", (ActorAllocatorAdapter,), {})
    module.install(cls, emit)
    adapter = cls()
    adapter.initialize()
    return adapter, sha
