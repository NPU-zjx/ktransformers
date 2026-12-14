# Base classes for SFT MoE operations
# SPDX-License-Identifier: Apache-2.0

"""
SFT (Supervised Fine-Tuning) MoE base classes and buffer management.

Provides:
- KExpertsSFTBuffer: Grow-only shared buffer for forward/backward passes
- BaseSFTMoEWrapper: Abstract base with concrete buffer management (template method pattern)
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from enum import Enum
import math
import weakref
import torch
from typing import Any, Optional, Tuple
from abc import ABC, abstractmethod

from ..experts_base import KExpertsCPUBuffer, _MoEBase
from .config import normalize_full_weight_storage, validate_packed_full_weight_storage

_FULL_WEIGHT_PROJS: tuple[tuple[str, str], ...] = (
    ("gate_proj", "gate"),
    ("up_proj", "up"),
    ("down_proj", "down"),
)


class _OwnedPoolBytes:
    """ctypes uint8 array wrapper holding a strong ref to the C++ MOE owner."""

    def __init__(self, ptr: int, nbytes: int, owner: Any) -> None:
        self._owner = owner
        self._buf = (ctypes.c_uint8 * nbytes).from_address(ptr)

    def __buffer__(self, flags: int) -> memoryview:
        return memoryview(self._buf)


def _wrap_pool_as_bf16_param(moe_owner: Any, ptr: int, nbytes: int) -> torch.nn.Parameter:
    if nbytes <= 0 or nbytes % 2 != 0:
        raise ValueError(f"Invalid packed pool byte size: {nbytes}")
    owned = _OwnedPoolBytes(ptr, nbytes, moe_owner)
    u8 = torch.frombuffer(owned._buf, dtype=torch.uint8)
    # Keep owned (and therefore moe_owner) alive as long as the storage lives.
    weakref.finalize(u8.untyped_storage(), lambda _o=owned: None)
    view = u8.view(torch.bfloat16)
    param = torch.nn.Parameter(view, requires_grad=True)
    param._kt_moe_owner = moe_owner
    return param
from .backend import is_fp8_sft_method, is_int8_sft_method, is_rawint4_sft_method, is_mxfp4_sft_method


def _supports_authoritative_optimizer_grads(
    method: str,
    num_gpu_experts: int,
    *,
    full_weight_grad: bool = False,
    lora_rank: int = 1,
) -> bool:
    """Whether this SFT configuration can use C++-authoritative gradients.

    BF16 supports both base and LoRA authoritative gradients. Quantized base
    weights are frozen, so INT8/FP8/MXFP4 support the lifecycle only for pure LoRA.
    """
    if int(num_gpu_experts) != 0:
        return False
    if method == "AMXBF16_SFT":
        return True
    return (
        (is_int8_sft_method(method) or is_fp8_sft_method(method) or is_rawint4_sft_method(method) or is_mxfp4_sft_method(method))
        and not bool(full_weight_grad)
        and int(lora_rank) > 0
    )


@dataclass(frozen=True)
class _AuthoritativeOptimizerGrad:
    """Stable Parameter-to-C++-gradient binding for one optimizer tensor."""

    name: str
    parameter: torch.nn.Parameter
    grad_view: torch.Tensor
    metadata: tuple


class _CheckpointCacheState(str, Enum):
    EMPTY = "EMPTY"
    READY = "READY"
    POISONED = "POISONED"


def _authoritative_grad_metadata(tensor: torch.Tensor) -> tuple:
    device_index = tensor.device.index if tensor.device.index is not None else -1
    return (
        tensor.dtype,
        tensor.layout,
        tensor.device.type,
        device_index,
        tuple(tensor.shape),
        tuple(tensor.stride()),
        int(tensor.storage_offset()),
        int(tensor.data_ptr()),
    )


class KExpertsSFTBuffer:
    """
    CPU buffer management for SFT expert computation.

    Single grow-only buffer (never shrinks). Callers must use [:qlen] slicing
    since the buffer may be larger than the current batch.
    """

    _shared_buffer: Optional["KExpertsSFTBuffer"] = None

    def __init__(
        self,
        qlen: int,
        hidden_size: int,
        moe_intermediate_size: int,
        num_experts: int,
        num_experts_per_tok: int,
        lora_rank: int,
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.qlen = qlen
        self.hidden_size = hidden_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.lora_rank = lora_rank
        self.dtype = dtype

        pin_memory = False

        # Forward buffers
        self.input_cpu = torch.empty((qlen, hidden_size), dtype=dtype, device="cpu", pin_memory=pin_memory)
        self.expert_ids_cpu = torch.empty(
            (qlen, num_experts_per_tok), dtype=torch.int64, device="cpu", pin_memory=pin_memory
        )
        self.weights_cpu = torch.empty(
            (qlen, num_experts_per_tok), dtype=torch.float32, device="cpu", pin_memory=pin_memory
        )
        self.output_cpu = torch.empty((qlen, hidden_size), dtype=dtype, device="cpu", pin_memory=pin_memory)

        # Backward buffers
        self.grad_output_cpu = torch.empty((qlen, hidden_size), dtype=dtype, device="cpu", pin_memory=pin_memory)
        self.grad_input_cpu = torch.empty((qlen, hidden_size), dtype=dtype, device="cpu", pin_memory=pin_memory)
        self.grad_weights = torch.empty((qlen, num_experts_per_tok), dtype=torch.float32, device="cpu")

        # Batch size tensor for C++ interface
        self.bsz_tensor = torch.tensor([qlen], dtype=torch.int32, device="cpu")

    @classmethod
    def get_buffer(
        cls,
        qlen: int,
        hidden_size: int,
        moe_intermediate_size: int,
        num_experts: int,
        num_experts_per_tok: int,
        lora_rank: int,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "KExpertsSFTBuffer":
        """Get or grow the single shared buffer. Only reallocates when qlen exceeds capacity."""
        buf = cls._shared_buffer
        if buf is not None and qlen <= buf.qlen:
            return buf
        cls._shared_buffer = cls(
            qlen=qlen,
            hidden_size=hidden_size,
            moe_intermediate_size=moe_intermediate_size,
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            lora_rank=lora_rank,
            dtype=dtype,
        )
        return cls._shared_buffer

    @classmethod
    def clear_cache(cls) -> None:
        """Clear the shared buffer."""
        cls._shared_buffer = None


class _SFTForwardBufferView:
    """Minimal buffer view consumed by AMXSFTMoEWrapper._make_forward_task."""

    __slots__ = ("bsz_tensor", "expert_ids_cpu", "weights_cpu", "input_cpu", "output_cpu")

    def __init__(
        self,
        bsz_tensor: torch.Tensor,
        expert_ids_cpu: torch.Tensor,
        weights_cpu: torch.Tensor,
        input_cpu: torch.Tensor,
        output_cpu: torch.Tensor,
    ):
        self.bsz_tensor = bsz_tensor
        self.expert_ids_cpu = expert_ids_cpu
        self.weights_cpu = weights_cpu
        self.input_cpu = input_cpu
        self.output_cpu = output_cpu


class BaseSFTMoEWrapper(_MoEBase, ABC):
    """
    Base class for SFT MoE CPU operations with concrete buffer management.

    Subclasses implement:
    - _make_forward_task(buffer, save_for_backward) -> C++ task object
    - _make_backward_task(buffer) -> C++ task object
    - load_weights(physical_to_logical_map_cpu)
    - init_lora_weights(...)
    - update_lora_weights()
    """

    def __init__(
        self,
        layer_idx: int,
        num_experts: int,
        num_experts_per_tok: int,
        hidden_size: int,
        moe_intermediate_size: int,
        num_gpu_experts: int,
        cpuinfer_threads: int,
        threadpool_count: int,
        weight_path: str,
        chunked_prefill_size: int,
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.0,
        max_cache_depth: int = 1,
        full_weight_grad: bool = False,
        full_weight_storage: str = "legacy",
    ):
        self.cpu_infer = self._get_cpu_infer(cpuinfer_threads, threadpool_count)

        self._validate_base_config(
            num_experts=num_experts,
            hidden_size=hidden_size,
            moe_intermediate_size=moe_intermediate_size,
            num_experts_per_tok=num_experts_per_tok,
        )
        self._validate_sft_config(
            lora_rank,
            lora_alpha,
            lora_dropout,
            max_cache_depth,
            full_weight_grad=full_weight_grad,
        )

        self.layer_idx = layer_idx
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.hidden_size = hidden_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_gpu_experts = num_gpu_experts
        self.weight_path = weight_path
        self.chunked_prefill_size = chunked_prefill_size
        self.threadpool_count = threadpool_count

        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.lora_scaling = lora_alpha / lora_rank if lora_rank > 0 else 0.0
        self.max_cache_depth = max_cache_depth

        self._full_weight_grad = full_weight_grad
        self.kt_full_weight_storage: str = normalize_full_weight_storage(full_weight_storage)
        self._packed_proj_params: dict[str, tuple[torch.nn.Parameter, ...]] = {}
        self._packed_proj_grads: dict[str, tuple[torch.Tensor, ...]] = {}
        self._pending_resume_checkpoint_meta: Optional[dict[str, Any]] = None
        self._validated_optimizers: weakref.WeakSet[Any] = weakref.WeakSet()

        self.gate_lora_a: Optional[torch.Tensor] = None
        self.gate_lora_b: Optional[torch.Tensor] = None
        self.up_lora_a: Optional[torch.Tensor] = None
        self.up_lora_b: Optional[torch.Tensor] = None
        self.down_lora_a: Optional[torch.Tensor] = None
        self.down_lora_b: Optional[torch.Tensor] = None

        # Base weight parameters for full fine-tuning
        self.gate_proj_buf: Optional[torch.Tensor] = None
        self.up_proj_buf: Optional[torch.Tensor] = None
        self.down_proj_buf: Optional[torch.Tensor] = None
        self.grad_gate_proj_buf: Optional[torch.Tensor] = None
        self.grad_up_proj_buf: Optional[torch.Tensor] = None
        self.grad_down_proj_buf: Optional[torch.Tensor] = None

        self._weights_loaded: bool = False
        self._lora_initialized: bool = False
        self._cache_depth: int = 0
        self._is_skip_lora: bool = False
        self._base_weights_dirty: bool = False
        # AMXSFTMoEWrapper enables this for supported CPU-only SFT methods.
        # Keeping it false here preserves legacy INT4/SkipLoRA behavior.
        self._uses_authoritative_optimizer_grads: bool = False
        self._init_authoritative_optimizer_grads()
        self.reuse_checkpoint_forward: bool = False
        self._checkpoint_cache_state = _CheckpointCacheState.EMPTY
        self._checkpoint_cache_error: Optional[str] = None
        self._checkpoint_output_cpu: Optional[torch.Tensor] = None
        self._checkpoint_output_qlen: int = 0
        self._backward_repack_pending: bool = False
        self._inference_inflight: list[tuple[torch.cuda.Event, _SFTForwardBufferView]] = []
        self._bf16_compute_retired: bool = False
        self._bf16_compute_retired_meta: Optional[dict] = None
        self._bf16_compute_allocation_generation: int = 0

        self.moe = None

    # ========== Authoritative optimizer-gradient lifecycle ==========

    def _init_authoritative_optimizer_grads(self) -> None:
        self._authoritative_optimizer_grads: list[_AuthoritativeOptimizerGrad] = []
        self._authoritative_grad_submission_pending: bool = False
        self._authoritative_grad_pending_accumulate: bool = False

    @property
    def authoritative_optimizer_grads(self) -> tuple[_AuthoritativeOptimizerGrad, ...]:
        """Read-only view of the persistent C++ optimizer-gradient bindings."""
        return tuple(self._authoritative_optimizer_grads)

    def register_authoritative_optimizer_grad(
        self,
        name: str,
        parameter: torch.nn.Parameter,
        grad_view: torch.Tensor,
    ) -> None:
        """Register a C++-written gradient as the Parameter's sole grad copy."""
        if not self._uses_authoritative_optimizer_grads:
            return
        if not isinstance(parameter, torch.nn.Parameter):
            raise TypeError(f"{name}: expected nn.Parameter, got {type(parameter)!r}")
        if not isinstance(grad_view, torch.Tensor):
            raise TypeError(f"{name}: expected Tensor grad view, got {type(grad_view)!r}")
        if parameter.shape != grad_view.shape:
            raise ValueError(
                f"{name}: Parameter/grad shape mismatch: {tuple(parameter.shape)} != {tuple(grad_view.shape)}"
            )
        if parameter.dtype != grad_view.dtype or parameter.device != grad_view.device:
            raise ValueError(
                f"{name}: Parameter/grad dtype or device mismatch: "
                f"{parameter.dtype}/{parameter.device} != {grad_view.dtype}/{grad_view.device}"
            )
        for entry in self._authoritative_optimizer_grads:
            if entry.parameter is parameter:
                raise RuntimeError(f"{name}: Parameter is already registered as {entry.name}")
            if entry.grad_view is grad_view:
                raise RuntimeError(f"{name}: grad view is already registered as {entry.name}")

        # Initial state is always a closed optimizer window.  The view remains
        # alive in this registry while Parameter.grad is None.
        parameter.grad = None
        self._authoritative_optimizer_grads.append(
            _AuthoritativeOptimizerGrad(
                name=name,
                parameter=parameter,
                grad_view=grad_view,
                metadata=_authoritative_grad_metadata(grad_view),
            )
        )

    def _validate_authoritative_grad_metadata(self) -> None:
        for entry in self._authoritative_optimizer_grads:
            current = _authoritative_grad_metadata(entry.grad_view)
            if current != entry.metadata:
                raise RuntimeError(
                    f"{entry.name}: authoritative grad view metadata changed; "
                    "replacing or resizing a C++ gradient buffer is unsupported"
                )
            parameter = entry.parameter
            grad_view = entry.grad_view
            if parameter.shape != grad_view.shape or parameter.dtype != grad_view.dtype:
                raise RuntimeError(f"{entry.name}: Parameter metadata no longer matches its authoritative grad view")
            if parameter.device != grad_view.device:
                raise RuntimeError(f"{entry.name}: Parameter device no longer matches its authoritative grad view")

    def validate_authoritative_optimizer_grad_state(self) -> str:
        """Validate aliases and return ``empty``, ``closed``, or ``open``."""
        if not self._uses_authoritative_optimizer_grads or not self._authoritative_optimizer_grads:
            return "empty"
        self._validate_authoritative_grad_metadata()

        none_count = 0
        alias_count = 0
        for entry in self._authoritative_optimizer_grads:
            grad = entry.parameter.grad
            if grad is None:
                none_count += 1
            elif grad is entry.grad_view:
                alias_count += 1
            else:
                raise RuntimeError(
                    f"{entry.name}: Parameter.grad was externally replaced; "
                    "expected None or the registered authoritative grad view"
                )

        total = len(self._authoritative_optimizer_grads)
        if none_count == total:
            return "closed"
        if alias_count == total:
            return "open"
        raise RuntimeError(
            "Mixed authoritative optimizer-gradient state: some KT Parameter.grad values are None "
            "while others still alias their C++ buffers"
        )

    def _prepare_authoritative_optimizer_grad_write(self, optimizer_grad_scale: float) -> bool:
        if self._authoritative_grad_submission_pending:
            raise RuntimeError("An authoritative optimizer-gradient backward submission is already pending")
        if getattr(self, "_bf16_compute_retired", False):
            raise RuntimeError("Restore BF16 compute copy before backward")
        if getattr(self, "_full_grad_suspended", False):
            raise RuntimeError("Resume full gradient buffers before backward")
        scale = float(optimizer_grad_scale)
        if not math.isfinite(scale) or scale <= 0.0:
            raise ValueError(f"optimizer_grad_scale must be finite and positive, got {optimizer_grad_scale}")
        state = self.validate_authoritative_optimizer_grad_state()
        accumulate = state == "open"
        self._authoritative_grad_submission_pending = True
        self._authoritative_grad_pending_accumulate = accumulate
        return accumulate

    def _publish_authoritative_optimizer_grads(self) -> None:
        if not self._authoritative_grad_submission_pending:
            raise RuntimeError("No authoritative optimizer-gradient backward submission is pending")
        expected_state = "open" if self._authoritative_grad_pending_accumulate else "closed"
        try:
            state = self.validate_authoritative_optimizer_grad_state()
            if state not in ("empty", expected_state):
                raise RuntimeError(
                    f"Authoritative optimizer-gradient state changed during C++ backward: "
                    f"expected {expected_state}, got {state}"
                )
            for entry in self._authoritative_optimizer_grads:
                entry.parameter.grad = entry.grad_view
        except Exception:
            self._abort_authoritative_optimizer_grad_write()
            raise
        self._authoritative_grad_submission_pending = False
        self._authoritative_grad_pending_accumulate = False

    def _abort_authoritative_optimizer_grad_write(self) -> None:
        # A failed C++ task may have partially modified its outputs.  Closing
        # the Python window forces the next task down the overwrite/full-init path.
        for entry in self._authoritative_optimizer_grads:
            entry.parameter.grad = None
        self._authoritative_grad_submission_pending = False
        self._authoritative_grad_pending_accumulate = False

    def release_authoritative_optimizer_grads(self) -> None:
        """Close the optimizer window after step without touching C++ buffers."""
        if not self._uses_authoritative_optimizer_grads:
            return
        if self._authoritative_grad_submission_pending:
            raise RuntimeError("Cannot release authoritative gradients while C++ backward is pending")
        self.validate_authoritative_optimizer_grad_state()
        for entry in self._authoritative_optimizer_grads:
            entry.parameter.grad = None

    @staticmethod
    def _validate_sft_config(
        lora_rank: int,
        lora_alpha: float,
        lora_dropout: float,
        max_cache_depth: int,
        full_weight_grad: bool = False,
    ) -> None:
        if not full_weight_grad and lora_rank <= 0:
            raise ValueError(
                f"lora_rank must be positive in LoRA mode, got {lora_rank}. "
                "Set kt_train_mode='full' for full fine-tuning."
            )
        if lora_rank > 0 and lora_alpha <= 0:
            raise ValueError(f"lora_alpha must be positive, got {lora_alpha}")
        if not 0.0 <= lora_dropout < 1.0:
            raise ValueError(f"lora_dropout must be in [0, 1), got {lora_dropout}")
        if max_cache_depth <= 0:
            raise ValueError(f"max_cache_depth must be positive, got {max_cache_depth}")

    def _check_residency_idle_common(self) -> None:
        """Idle check independent of whether self.moe currently exists."""
        if not self._uses_authoritative_optimizer_grads or not self._full_weight_grad or self.lora_rank:
            raise RuntimeError("CPU residency supports CPU authoritative full BF16 without LoRA only")
        if (self._authoritative_grad_submission_pending or self._cache_depth
                or getattr(self, "_async_bwd_qlen", None) is not None
                or getattr(self, "_async_fwd_qlen", None) is not None
                or getattr(self, "_pending_buffer", None) is not None
                or getattr(self, "_backward_repack_pending", False)
                or getattr(self, "_pending_inference_output_cpu", None) is not None
                or bool(getattr(self, "_inference_inflight", None))):
            raise RuntimeError("Cannot change CPU residency while work is pending")

    def _check_gradient_residency_idle(self) -> None:
        self._check_residency_idle_common()
        if not callable(getattr(self.moe, "invalidate_optimizer_grad_outputs", None)):
            raise RuntimeError("M1 requires a rebuilt native gradient invalidation API")

    def expected_full_base_weight_shapes(self) -> dict[str, tuple[int, int, int]]:
        return {
            "gate_proj_buf": (int(self.num_experts), int(self.moe_intermediate_size), int(self.hidden_size)),
            "up_proj_buf": (int(self.num_experts), int(self.moe_intermediate_size), int(self.hidden_size)),
            "down_proj_buf": (int(self.num_experts), int(self.hidden_size), int(self.moe_intermediate_size)),
        }

    def preflight_bf16_compute_retirement(self, optimizer) -> dict:
        """Validate strict ownership & MasterAdamW FP32 master invariants without mutating state."""
        import torch.nn as nn
        from torch.multiprocessing.reductions import StorageWeakRef

        self._check_residency_idle_common()
        if getattr(self, "method", None) != "AMXBF16_SFT":
            raise RuntimeError("BF16 compute retirement requires AMXBF16_SFT")
        if not getattr(self, "_full_grad_suspended", False) or self._authoritative_optimizer_grads:
            raise RuntimeError("Retire CPU gradients before retiring BF16 compute copy")
        if not getattr(self, "_packed_suspended", False) or self.moe is not None:
            raise RuntimeError("Retire CPU packed weights before retiring BF16 compute copy")
        if getattr(self, "_bf16_compute_retired", False):
            raise RuntimeError("BF16 compute copy is already retired")
        for alias_name in ("gate_proj", "up_proj", "down_proj"):
            if getattr(self, alias_name, None) is not None:
                raise RuntimeError(
                    f"Layer {self.layer_idx}: residual raw alias wrapper.{alias_name} prevents BF16 compute retirement"
                )
        native_cfg = getattr(self, "_native_residency_config", None)
        if native_cfg is not None:
            for ptr_name in ("gate_proj", "up_proj", "down_proj"):
                if getattr(native_cfg, ptr_name, 0) != 0:
                    raise RuntimeError(
                        f"Layer {self.layer_idx}: native residency config still holds non-zero {ptr_name} pointer"
                    )
        use_count = getattr(torch._C, "_storage_Use_Count", None)
        if not callable(use_count):
            raise RuntimeError("Cannot validate BF16 compute storage ownership on this PyTorch")
        if optimizer is None:
            raise RuntimeError("BF16 compute retirement requires MasterAdamW optimizer instance")
        optimizer_param_ids = {id(param) for group in optimizer.param_groups for param in group["params"]}

        expected_shapes = self.expected_full_base_weight_shapes()
        seen_storage = set()
        entries = {}
        total_bytes = 0
        for name, expected_shape in expected_shapes.items():
            param = getattr(self, name, None)
            if not isinstance(param, nn.Parameter):
                raise RuntimeError(f"Layer {self.layer_idx} {name}: expected nn.Parameter")
            if param.device.type != "cpu" or param.dtype != torch.bfloat16:
                raise RuntimeError(
                    f"Layer {self.layer_idx} {name}: expected CPU BF16 parameter, got {param.dtype} on {param.device}"
                )
            if tuple(param.shape) != expected_shape or not param.is_contiguous():
                raise RuntimeError(
                    f"Layer {self.layer_idx} {name}: expected contiguous shape {expected_shape}, "
                    f"got {tuple(param.shape)} (contiguous={param.is_contiguous()})"
                )
            if param.grad is not None:
                raise RuntimeError(f"Layer {self.layer_idx} {name}: parameter.grad must be None before retirement")
            if id(param) not in optimizer_param_ids:
                raise RuntimeError(f"Layer {self.layer_idx} {name}: parameter is not registered in optimizer.param_groups")
            state = optimizer.state.get(param)
            if not isinstance(state, dict) or not state:
                raise RuntimeError(
                    f"Layer {self.layer_idx} {name}: missing FP32 master optimizer state; cannot retire BF16 compute copy"
                )
            for state_key in ("master", "exp_avg", "exp_avg_sq"):
                tensor = state.get(state_key)
                if (not torch.is_tensor(tensor) or tensor.device.type != "cpu"
                        or tensor.dtype != torch.float32 or tuple(tensor.shape) != expected_shape
                        or not tensor.is_contiguous()):
                    raise RuntimeError(
                        f"Layer {self.layer_idx} {name}: invalid optimizer state[{state_key!r}] for BF16 retirement"
                    )
            step_tensor = state.get("step")
            if not torch.is_tensor(step_tensor) or step_tensor.numel() != 1:
                raise RuntimeError(f"Layer {self.layer_idx} {name}: invalid optimizer state['step']")
            storage_cdata = param.untyped_storage()._cdata
            storage_nbytes = int(param.untyped_storage().nbytes())
            expected_nbytes = int(param.numel() * param.element_size())
            if storage_nbytes < expected_nbytes or expected_nbytes <= 0:
                raise RuntimeError(
                    f"Layer {self.layer_idx} {name}: unexpected storage size {storage_nbytes} < {expected_nbytes}"
                )
            if storage_cdata in seen_storage:
                raise RuntimeError(f"Layer {self.layer_idx} {name}: shares storage with another projection")
            seen_storage.add(storage_cdata)
            for state_key in ("master", "exp_avg", "exp_avg_sq"):
                if state[state_key].untyped_storage()._cdata == storage_cdata:
                    raise RuntimeError(
                        f"Layer {self.layer_idx} {name}: compute storage aliases optimizer state[{state_key!r}]"
                    )
            ref = StorageWeakRef(param.untyped_storage())
            count = int(use_count(ref.cdata))
            if count != 1:
                raise RuntimeError(
                    f"Layer {self.layer_idx} {name}: external storage alias prevents BF16 compute retirement "
                    f"(storage_use_count={count})"
                )
            entries[name] = {
                "param_id": id(param),
                "shape": list(expected_shape),
                "dtype": str(param.dtype),
                "storage_nbytes": storage_nbytes,
                "storage_cdata": int(storage_cdata),
            }
            total_bytes += storage_nbytes

        return {
            "layer_idx": int(self.layer_idx),
            "entries": entries,
            "total_storage_bytes": total_bytes,
        }

    @torch.no_grad()
    def suspend_bf16_compute_storage(self, optimizer) -> dict:
        """Retire Actor Python BF16 compute storage via zero-capacity placeholder while preserving nn.Parameter identity."""
        meta = self.preflight_bf16_compute_retirement(optimizer)
        self.cpu_infer.sync()
        post_bytes = 0
        for name, info in meta["entries"].items():
            param = getattr(self, name)
            old_cdata = info["storage_cdata"]
            param.data = torch.empty((0,), dtype=torch.bfloat16, device="cpu")
            param._ktrl_bf16_compute_retired = True
            new_nbytes = int(param.untyped_storage().nbytes())
            new_cdata = int(param.untyped_storage()._cdata)
            if new_nbytes != 0 or new_cdata == old_cdata or id(param) != info["param_id"]:
                raise RuntimeError(f"Layer {self.layer_idx} {name}: failed to release BF16 compute storage cleanly")
            post_bytes += new_nbytes
        self._bf16_compute_retired = True
        self._bf16_compute_retired_meta = meta
        return {
            "layer_idx": int(self.layer_idx),
            "retired_storage_bytes": int(meta["total_storage_bytes"]),
            "post_storage_bytes": int(post_bytes),
            "param_ids": {name: info["param_id"] for name, info in meta["entries"].items()},
            "generation": int(self._bf16_compute_allocation_generation),
        }

    @torch.no_grad()
    def resume_bf16_compute_storage(self, optimizer, *, verify_chunk: int = 1048576) -> dict:
        """Restore contiguous CPU BF16 compute copies from FP32 MasterAdamW masters with bitwise verification."""
        self._check_residency_idle_common()
        if not getattr(self, "_bf16_compute_retired", False) or self._bf16_compute_retired_meta is None:
            raise RuntimeError("BF16 compute copy is not retired")
        if not getattr(self, "_packed_suspended", False) or self.moe is not None:
            raise RuntimeError("BF16 compute copy must be restored before packed weights")
        if optimizer is None:
            raise RuntimeError("BF16 compute restore requires MasterAdamW optimizer instance")

        meta = self._bf16_compute_retired_meta
        expected_shapes = self.expected_full_base_weight_shapes()
        restored_tensors: dict[str, torch.Tensor] = {}
        restored_bytes = 0
        for name, expected_shape in expected_shapes.items():
            param = getattr(self, name, None)
            info = meta["entries"][name]
            if param is None or id(param) != info["param_id"]:
                raise RuntimeError(f"Layer {self.layer_idx} {name}: Parameter identity changed while retired")
            state = optimizer.state.get(param)
            if not isinstance(state, dict) or "master" not in state:
                raise RuntimeError(f"Layer {self.layer_idx} {name}: FP32 master missing during BF16 restore")
            master = state["master"]
            if (not torch.is_tensor(master) or master.device.type != "cpu"
                    or master.dtype != torch.float32 or tuple(master.shape) != expected_shape
                    or not master.is_contiguous()):
                raise RuntimeError(f"Layer {self.layer_idx} {name}: invalid FP32 master during BF16 restore")
            dst = torch.empty(expected_shape, dtype=torch.bfloat16, device="cpu")
            dst.copy_(master)
            flat_dst = dst.view(-1)
            flat_master = master.view(-1)
            for start in range(0, flat_dst.numel(), verify_chunk):
                end = start + verify_chunk
                if not torch.equal(flat_dst[start:end], flat_master[start:end].to(torch.bfloat16)):
                    raise RuntimeError(
                        f"Layer {self.layer_idx} {name}: restored BF16 compute copy differs from FP32 master"
                    )
            restored_tensors[name] = dst
            restored_bytes += int(dst.untyped_storage().nbytes())

        for name, dst in restored_tensors.items():
            param = getattr(self, name)
            param.data = dst
            param._ktrl_bf16_compute_retired = False

        self._bf16_compute_retired = False
        self._bf16_compute_retired_meta = None
        self._bf16_compute_allocation_generation = int(self._bf16_compute_allocation_generation) + 1
        return {
            "layer_idx": int(self.layer_idx),
            "restored_storage_bytes": int(restored_bytes),
            "param_ids": {name: info["param_id"] for name, info in meta["entries"].items()},
            "generation": int(self._bf16_compute_allocation_generation),
        }

    def suspend_full_weight_grad_buffers(self) -> int:
        """Retire known owners at a closed optimizer boundary; no Parameter changes.

        External tensor aliases are forbidden by the caller's ownership contract.
        Returned bytes describe storage capacity, not physical pages reclaimed.
        """
        self._check_gradient_residency_idle()
        if getattr(self, "_full_grad_suspended", False):
            raise RuntimeError("Full gradients are already suspended")
        if self.validate_authoritative_optimizer_grad_state() != "closed":
            raise RuntimeError("Close the optimizer gradient window before suspending")
        import sys
        from torch.multiprocessing.reductions import StorageWeakRef
        use_count = getattr(torch._C, "_storage_Use_Count", None)
        if not callable(use_count):
            raise RuntimeError("Cannot validate gradient storage ownership on this PyTorch")
        expected_refcount = 4 if self.is_packed_full_weight else 3
        for entry in self._authoritative_optimizer_grads:
            # Known Python owners: wrapper field, registry entry (+ _packed_proj_grads in packed mode).
            # The argument passed to getrefcount contributes one temporary owner.
            reference = StorageWeakRef(entry.grad_view.untyped_storage())
            if sys.getrefcount(entry.grad_view) != expected_refcount or use_count(reference.cdata) != 1:
                raise RuntimeError("External gradient tensor/storage alias prevents retirement")
        self.cpu_infer.sync()
        self.moe.invalidate_optimizer_grad_outputs()
        if self.is_packed_full_weight:
            capacity = sum(
                g.untyped_storage().nbytes()
                for gparts in self._packed_proj_grads.values()
                for g in gparts
            )
            self._packed_proj_grads = {}
        else:
            capacity = sum(getattr(self, "grad_" + name + "_proj_buf").untyped_storage().nbytes()
                           for name in ("gate", "up", "down"))
        self._authoritative_optimizer_grads.clear()
        self.grad_gate_proj_buf = self.grad_up_proj_buf = self.grad_down_proj_buf = None
        self._full_grad_suspended = True
        return capacity

    def resume_full_weight_grad_buffers(self) -> int:
        """Rebind fresh buffers; native first use must initialize every expert."""
        self._check_gradient_residency_idle()
        if getattr(self, "_bf16_compute_retired", False):
            raise RuntimeError("Restore BF16 compute copy before resuming gradient buffers")
        if getattr(self, "_packed_suspended", False) or self.moe is None:
            raise RuntimeError("Restore packed weight pool before resuming gradient buffers")
        if not getattr(self, "_full_grad_suspended", False):
            raise RuntimeError("Full gradients are not suspended")
        self.cpu_infer.sync()
        self.moe.invalidate_optimizer_grad_outputs()
        if self.is_packed_full_weight:
            grads_by_proj: dict[str, list[torch.Tensor]] = {proj: [] for proj, _ in _FULL_WEIGHT_PROJS}
            for tp_part in range(self.threadpool_count):
                tp_grads: list[torch.Tensor] = []
                for proj, _ in _FULL_WEIGHT_PROJS:
                    param = self._packed_proj_params[proj][tp_part]
                    grad = torch.empty_like(param)
                    grads_by_proj[proj].append(grad)
                    tp_grads.append(grad)
                self.moe.set_packed_grad_buffers(
                    tp_grads[0].data_ptr(), tp_grads[1].data_ptr(), tp_grads[2].data_ptr(), tp_part
                )
            try:
                for proj, _ in _FULL_WEIGHT_PROJS:
                    parts = self._packed_proj_params[proj]
                    gparts = grads_by_proj[proj]
                    for tp_idx, (param, grad) in enumerate(zip(parts, gparts)):
                        suffix = "" if len(parts) == 1 else f".tp{tp_idx}"
                        self.register_authoritative_optimizer_grad(f"base.{proj}{suffix}", param, grad)
            except BaseException:
                self._authoritative_optimizer_grads.clear()
                self.moe.invalidate_optimizer_grad_outputs()
                raise
            self._packed_proj_grads = {proj: tuple(vals) for proj, vals in grads_by_proj.items()}
            self.grad_gate_proj_buf = self._packed_proj_grads["gate_proj"][0]
            self.grad_up_proj_buf = self._packed_proj_grads["up_proj"][0]
            self.grad_down_proj_buf = self._packed_proj_grads["down_proj"][0]
            self._full_grad_suspended = False
            self._full_grad_allocation_generation = getattr(self, "_full_grad_allocation_generation", 0) + 1
            return sum(g.untyped_storage().nbytes() for vals in grads_by_proj.values() for g in vals)

        # Allocate before committing, so allocation failure leaves a suspended state.
        buffers = [torch.empty_like(getattr(self, name + "_proj_buf"))
                   for name in ("gate", "up", "down")]
        try:
            for name, buffer in zip(("gate", "up", "down"), buffers):
                self.register_authoritative_optimizer_grad(
                    "base." + name + "_proj", getattr(self, name + "_proj_buf"), buffer)
        except BaseException:
            self._authoritative_optimizer_grads.clear()
            raise
        self.grad_gate_proj_buf, self.grad_up_proj_buf, self.grad_down_proj_buf = buffers
        self._full_grad_suspended = False
        self._full_grad_allocation_generation = getattr(self, "_full_grad_allocation_generation", 0) + 1
        return sum(buffer.untyped_storage().nbytes() for buffer in buffers)

    # ========== Full weight grad methods ==========

    @property
    def is_packed_full_weight(self) -> bool:
        return normalize_full_weight_storage(getattr(self, "kt_full_weight_storage", "legacy")) == "packed"

    def iter_full_weight_named_params(self) -> list[tuple[str, torch.nn.Parameter]]:
        """Return (relative_name, Parameter) pairs for full-weight base projections."""
        if self.is_packed_full_weight:
            items: list[tuple[str, torch.nn.Parameter]] = []
            for proj, _ in _FULL_WEIGHT_PROJS:
                parts = self._packed_proj_params.get(proj, ())
                if len(parts) == 1:
                    items.append((proj, parts[0]))
                else:
                    for tp_idx, param in enumerate(parts):
                        items.append((f"{proj}.tp{tp_idx}", param))
            return items
        return [
            (proj, param)
            for proj, _ in _FULL_WEIGHT_PROJS
            if isinstance((param := getattr(self, f"{proj}_buf", None)), torch.nn.Parameter)
        ]

    def _init_packed_full_weight_grad_buffers(self) -> None:
        validate_packed_full_weight_storage(
            storage=self.kt_full_weight_storage,
            backend=getattr(self, "method", None),
            full_weight_grad=self._full_weight_grad,
            lora_rank=self.lora_rank,
            train_mode="full",
            num_gpu_experts=self.num_gpu_experts,
        )
        if self.moe is None:
            raise RuntimeError("C++ MOE instance must be initialized before binding packed weight pools")
        if self._packed_proj_params:
            raise RuntimeError("Packed full-weight parameters are already initialized and must not be recreated")
        if not self._uses_authoritative_optimizer_grads:
            raise RuntimeError("kt_full_weight_storage='packed' requires authoritative optimizer gradients")

        params_by_proj: dict[str, list[torch.nn.Parameter]] = {proj: [] for proj, _ in _FULL_WEIGHT_PROJS}
        grads_by_proj: dict[str, list[torch.Tensor]] = {proj: [] for proj, _ in _FULL_WEIGHT_PROJS}
        for tp_part in range(self.threadpool_count):
            tp_grads: list[torch.Tensor] = []
            for proj, short_proj in _FULL_WEIGHT_PROJS:
                ptr, nbytes = self.moe.forward_weight_pool(short_proj, tp_part)
                param = _wrap_pool_as_bf16_param(self.moe, int(ptr), int(nbytes))
                # C++ clears these authoritative gradient buffers before first use.
                grad = torch.empty((int(nbytes) // 2,), dtype=torch.bfloat16, device="cpu")
                params_by_proj[proj].append(param)
                grads_by_proj[proj].append(grad)
                tp_grads.append(grad)
            self.moe.set_packed_grad_buffers(
                tp_grads[0].data_ptr(), tp_grads[1].data_ptr(), tp_grads[2].data_ptr(), tp_part
            )

        self._packed_proj_params = {proj: tuple(vals) for proj, vals in params_by_proj.items()}
        self._packed_proj_grads = {proj: tuple(vals) for proj, vals in grads_by_proj.items()}
        self.gate_proj_buf = self._packed_proj_params["gate_proj"][0]
        self.up_proj_buf = self._packed_proj_params["up_proj"][0]
        self.down_proj_buf = self._packed_proj_params["down_proj"][0]
        self.grad_gate_proj_buf = self._packed_proj_grads["gate_proj"][0]
        self.grad_up_proj_buf = self._packed_proj_grads["up_proj"][0]
        self.grad_down_proj_buf = self._packed_proj_grads["down_proj"][0]
        if getattr(self, "gate_proj", None) is not None:
            self.gate_proj = None
            self.up_proj = None
            self.down_proj = None

        for proj, _ in _FULL_WEIGHT_PROJS:
            parts = self._packed_proj_params[proj]
            gparts = self._packed_proj_grads[proj]
            for tp_idx, (param, grad) in enumerate(zip(parts, gparts)):
                suffix = "" if len(parts) == 1 else f".tp{tp_idx}"
                self.register_authoritative_optimizer_grad(f"base.{proj}{suffix}", param, grad)
        from .checkpoint import register_full_weight_backend_for_layout_check

        register_full_weight_backend_for_layout_check(self)

    def init_full_weight_grad_buffers(
        self,
        gate_proj: Optional[torch.Tensor] = None,
        up_proj: Optional[torch.Tensor] = None,
        down_proj: Optional[torch.Tensor] = None,
    ) -> None:
        """Initialize base weight nn.Parameter buffers and gradient buffers for full fine-tuning.

        Args:
            gate_proj: [num_experts, intermediate_size, hidden_size] BF16 CPU tensor
            up_proj: [num_experts, intermediate_size, hidden_size] BF16 CPU tensor
            down_proj: [num_experts, hidden_size, intermediate_size] BF16 CPU tensor
        """
        if self.is_packed_full_weight:
            self._init_packed_full_weight_grad_buffers()
            return
        import torch.nn as nn

        dtype = torch.bfloat16
        E = self.num_experts
        I = self.moe_intermediate_size
        H = self.hidden_size

        # Create nn.Parameter buffers (optimizer-visible)
        self.gate_proj_buf = nn.Parameter(gate_proj.to(dtype=dtype, device="cpu").contiguous(), requires_grad=True)
        self.up_proj_buf = nn.Parameter(up_proj.to(dtype=dtype, device="cpu").contiguous(), requires_grad=True)
        self.down_proj_buf = nn.Parameter(down_proj.to(dtype=dtype, device="cpu").contiguous(), requires_grad=True)

        # C++ clears these authoritative gradient buffers before first use.
        self.grad_gate_proj_buf = torch.empty(E, I, H, dtype=dtype, device="cpu")
        self.grad_up_proj_buf = torch.empty(E, I, H, dtype=dtype, device="cpu")
        self.grad_down_proj_buf = torch.empty(E, H, I, dtype=dtype, device="cpu")

        if self._uses_authoritative_optimizer_grads:
            self.register_authoritative_optimizer_grad("base.gate_proj", self.gate_proj_buf, self.grad_gate_proj_buf)
            self.register_authoritative_optimizer_grad("base.up_proj", self.up_proj_buf, self.grad_up_proj_buf)
            self.register_authoritative_optimizer_grad("base.down_proj", self.down_proj_buf, self.grad_down_proj_buf)
        # Clear any loading-time aliases so *_proj_buf remain sole Python storage owners.
        for alias_name in ("gate_proj", "up_proj", "down_proj"):
            if hasattr(self, alias_name):
                setattr(self, alias_name, None)
        from .checkpoint import register_full_weight_backend_for_layout_check

        register_full_weight_backend_for_layout_check(self)
        # Legacy backends leave .grad unset here and return these buffers from
        # KTMoEFunction.backward(), preserving their existing AccumulateGrad path.

    @abstractmethod
    def update_base_weights(self) -> None:
        """Sync updated base weight parameters back to C++ kernel after optimizer step."""
        ...

    # ========== Abstract methods for subclasses ==========

    @abstractmethod
    def _make_forward_task(self, buffer: KExpertsSFTBuffer, save_for_backward: bool):
        """Construct the C++ forward task object. Backend-specific."""
        ...

    @abstractmethod
    def _make_backward_task(
        self,
        buffer: KExpertsSFTBuffer,
        accumulate_optimizer_grads: bool = False,
        optimizer_grad_scale: float = 1.0,
    ):
        """Construct the C++ backward task object. Backend-specific."""
        ...

    @abstractmethod
    def load_weights(self, physical_to_logical_map_cpu: torch.Tensor) -> None: ...

    @abstractmethod
    def init_lora_weights(
        self,
        gate_lora_a: torch.Tensor,
        gate_lora_b: torch.Tensor,
        up_lora_a: torch.Tensor,
        up_lora_b: torch.Tensor,
        down_lora_a: torch.Tensor,
        down_lora_b: torch.Tensor,
        grad_gate_lora_a: torch.Tensor,
        grad_gate_lora_b: torch.Tensor,
        grad_up_lora_a: torch.Tensor,
        grad_up_lora_b: torch.Tensor,
        grad_down_lora_a: torch.Tensor,
        grad_down_lora_b: torch.Tensor,
    ) -> None: ...

    @abstractmethod
    def update_lora_weights(self) -> None: ...

    # ========== Buffer helpers ==========

    def _get_buffer(self, qlen: int) -> KExpertsSFTBuffer:
        return KExpertsSFTBuffer.get_buffer(
            qlen=qlen,
            hidden_size=self.hidden_size,
            moe_intermediate_size=self.moe_intermediate_size,
            num_experts=self.num_experts,
            num_experts_per_tok=self.num_experts_per_tok,
            lora_rank=self.lora_rank,
            dtype=torch.bfloat16,
        )

    def _validate_forward_inputs(self, hidden_states: torch.Tensor, expert_ids: torch.Tensor, weights: torch.Tensor):
        if not self._weights_loaded:
            raise RuntimeError("Weights not loaded. Call load_weights() or load_weights_from_tensors() first.")
        if getattr(self, "_bf16_compute_retired", False):
            raise RuntimeError("Restore BF16 compute copy before forward")
        if getattr(self, "_packed_suspended", False):
            raise RuntimeError("Resume packed weights before forward")
        # Hybrid mode still requires LoRA buffers even though base gradients are
        # enabled.  Only pure Full (lora_rank == 0) may legitimately skip them.
        if self.lora_rank > 0 and not self._lora_initialized and not self._is_skip_lora:
            raise RuntimeError("LoRA weights not initialized. Call init_lora_weights() first.")
        qlen = hidden_states.shape[0]
        if qlen > self.chunked_prefill_size:
            raise ValueError(
                f"qlen ({qlen}) exceeds chunked_prefill_size ({self.chunked_prefill_size}). "
                "Increase chunked_prefill_size or reduce qlen to avoid buffer overrun."
            )
        if expert_ids.shape[0] != qlen or expert_ids.shape[1] != self.num_experts_per_tok:
            raise ValueError(
                f"expert_ids shape {tuple(expert_ids.shape)} must be ({qlen}, {self.num_experts_per_tok})."
            )
        if weights.shape[0] != qlen or weights.shape[1] != self.num_experts_per_tok:
            raise ValueError(f"weights shape {tuple(weights.shape)} must be ({qlen}, {self.num_experts_per_tok}).")

    def _copy_inputs_to_buffer(
        self,
        buffer: KExpertsSFTBuffer,
        hidden_states: torch.Tensor,
        expert_ids: torch.Tensor,
        weights: torch.Tensor,
        qlen: int,
    ) -> torch.device:
        """Copy inputs to CPU buffer, return input device."""
        input_device = hidden_states.device
        buffer.input_cpu[:qlen].copy_(hidden_states.to(torch.bfloat16), non_blocking=True)
        buffer.expert_ids_cpu[:qlen].copy_(expert_ids.to(torch.int64), non_blocking=True)
        buffer.weights_cpu[:qlen].copy_(weights.to(torch.float32), non_blocking=True)
        buffer.bsz_tensor[0] = qlen
        if input_device.type == "cuda":
            torch.cuda.synchronize(input_device)
        return input_device

    def _copy_grad_output_to_cpu(self, buffer: KExpertsSFTBuffer, grad_output: torch.Tensor, qlen: int):
        """Copy grad_output to CPU buffer."""
        input_device = grad_output.device
        if input_device.type == "cuda":
            torch.cuda.synchronize(input_device)
        buffer.grad_output_cpu[:qlen].copy_(grad_output.to(torch.bfloat16))

    def _return_output(self, buffer: KExpertsSFTBuffer, qlen: int, output_device: Optional[torch.device]):
        if output_device is not None:
            return buffer.output_cpu[:qlen].to(device=output_device, non_blocking=True)
        else:
            return buffer.output_cpu[:qlen].clone()

    @property
    def checkpoint_cache_state(self) -> _CheckpointCacheState:
        return self._checkpoint_cache_state

    @property
    def _kt_has_cached_forward(self) -> bool:
        """Compatibility view; cache state is authoritative."""
        return self._checkpoint_cache_state is _CheckpointCacheState.READY

    def poison_checkpoint_output(self, error: BaseException | str) -> None:
        self._checkpoint_output_cpu = None
        self._checkpoint_output_qlen = 0
        self._checkpoint_cache_state = _CheckpointCacheState.POISONED
        self._checkpoint_cache_error = str(error)

    def validate_checkpoint_output(self, qlen: int) -> None:
        state = self._checkpoint_cache_state
        if state is _CheckpointCacheState.POISONED:
            detail = f": {self._checkpoint_cache_error}" if self._checkpoint_cache_error else ""
            raise RuntimeError(f"Checkpoint forward cache is poisoned{detail}")
        if state is not _CheckpointCacheState.READY or self._checkpoint_output_cpu is None:
            raise RuntimeError("No cached checkpoint forward output is available.")
        if int(qlen) != self._checkpoint_output_qlen:
            error = RuntimeError(
                f"Cached checkpoint qlen mismatch: cached={self._checkpoint_output_qlen}, requested={qlen}"
            )
            self.poison_checkpoint_output(error)
            raise error

    def validate_checkpoint_cache_empty(self) -> None:
        state = self._checkpoint_cache_state
        if state is _CheckpointCacheState.POISONED:
            detail = f": {self._checkpoint_cache_error}" if self._checkpoint_cache_error else ""
            raise RuntimeError(f"Checkpoint forward cache is poisoned{detail}")
        if state is not _CheckpointCacheState.EMPTY or self._checkpoint_output_cpu is not None:
            error = RuntimeError("Checkpoint forward cache is still live before a new first forward")
            self.poison_checkpoint_output(error)
            raise error

    def cache_checkpoint_output(self, output_cpu: torch.Tensor, qlen: int) -> None:
        try:
            if self._checkpoint_cache_state is _CheckpointCacheState.POISONED:
                self.validate_checkpoint_output(qlen)
            if self._checkpoint_cache_state is not _CheckpointCacheState.EMPTY:
                raise RuntimeError(
                    "Cannot replace a live checkpoint forward cache before backward consumes it"
                )
            if output_cpu.device.type != "cpu":
                raise ValueError("checkpoint CPU expert output must reside on CPU")
            if output_cpu.shape[0] < qlen:
                raise ValueError(f"checkpoint output is shorter than qlen: {output_cpu.shape[0]} < {qlen}")
            cached_output = output_cpu[:qlen].contiguous()
        except Exception as exc:
            self.poison_checkpoint_output(exc)
            raise
        self._checkpoint_output_cpu = cached_output
        self._checkpoint_output_qlen = int(qlen)
        self._checkpoint_cache_error = None
        self._checkpoint_cache_state = _CheckpointCacheState.READY

    def get_checkpoint_output(self, qlen: int, output_device: Optional[torch.device] = None) -> torch.Tensor:
        self.validate_checkpoint_output(qlen)
        output = self._checkpoint_output_cpu
        assert output is not None
        try:
            if output_device is not None:
                return output.to(device=output_device, non_blocking=True)
            return output
        except Exception as exc:
            self.poison_checkpoint_output(exc)
            raise

    def clear_checkpoint_output(self) -> None:
        self._checkpoint_output_cpu = None
        self._checkpoint_output_qlen = 0
        if self._checkpoint_cache_state is not _CheckpointCacheState.POISONED:
            self._checkpoint_cache_state = _CheckpointCacheState.EMPTY
            self._checkpoint_cache_error = None

    def _return_grads(self, buffer: KExpertsSFTBuffer, qlen: int, output_device: Optional[torch.device]):
        if output_device is not None:
            grad_input = buffer.grad_input_cpu[:qlen].to(device=output_device, non_blocking=True)
            grad_weights = buffer.grad_weights[:qlen].to(device=output_device, non_blocking=True)
        else:
            grad_input = buffer.grad_input_cpu[:qlen].clone()
            grad_weights = buffer.grad_weights[:qlen].clone()
        return grad_input, grad_weights

    # ========== Concrete forward/backward ==========

    def _wait_for_pending_backward_repack(self) -> None:
        if getattr(self, "_backward_repack_pending", False):
            with torch.profiler.record_function("kt.sft.wait_backward_repack"):
                self.wait_backward_repack()

    def forward(
        self,
        hidden_states: torch.Tensor,
        expert_ids: torch.Tensor,
        weights: torch.Tensor,
        save_for_backward: bool = True,
        output_device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Synchronous forward pass with optional gradient caching."""
        self._validate_forward_inputs(hidden_states, expert_ids, weights)
        qlen = hidden_states.shape[0]
        buffer = self._get_buffer(qlen)
        self._copy_inputs_to_buffer(buffer, hidden_states, expert_ids, weights, qlen)

        self._wait_for_pending_backward_repack()
        self.cpu_infer.submit(self._make_forward_task(buffer, save_for_backward))
        self.cpu_infer.sync()

        if save_for_backward and self._cache_depth == 0:
            self._cache_depth += 1

        return self._return_output(buffer, qlen, output_device)

    def backward(
        self,
        grad_output: torch.Tensor,
        output_device: Optional[torch.device] = None,
        optimizer_grad_scale: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Backward pass computing grad_input and grad_weights."""
        if self._cache_depth <= 0:
            raise RuntimeError("No forward cache available. Call forward(save_for_backward=True) first.")
        if self._uses_authoritative_optimizer_grads and self._authoritative_grad_submission_pending:
            raise RuntimeError("An authoritative optimizer-gradient backward submission is already pending")
        optimizer_grad_scale = float(optimizer_grad_scale)
        if not math.isfinite(optimizer_grad_scale) or optimizer_grad_scale <= 0.0:
            raise ValueError(f"optimizer_grad_scale must be finite and positive, got {optimizer_grad_scale}")

        qlen = grad_output.shape[0]
        buffer = self._get_buffer(qlen)
        self._copy_grad_output_to_cpu(buffer, grad_output, qlen)

        use_authoritative = self._uses_authoritative_optimizer_grads
        accumulate_optimizer_grads = False
        if use_authoritative:
            accumulate_optimizer_grads = self._prepare_authoritative_optimizer_grad_write(optimizer_grad_scale)
        try:
            if use_authoritative:
                backward_task = self._make_backward_task(
                    buffer,
                    accumulate_optimizer_grads=accumulate_optimizer_grads,
                    optimizer_grad_scale=optimizer_grad_scale,
                )
            elif optimizer_grad_scale != 1.0:
                # Legacy backends still let PyTorch AccumulateGrad own GAS
                # accumulation, but their C++ dWeight producer must apply
                # distributed world-size normalization before grad clipping.
                backward_task = self._make_backward_task(
                    buffer,
                    accumulate_optimizer_grads=False,
                    optimizer_grad_scale=optimizer_grad_scale,
                )
            else:
                # Preserve the historical task signature for single-rank
                # legacy backends and older compatible extension builds.
                backward_task = self._make_backward_task(buffer)
            self._wait_for_pending_backward_repack()
            self.cpu_infer.submit(backward_task)
            self.cpu_infer.sync()
            result = self._return_grads(buffer, qlen, output_device)
            if use_authoritative:
                self._publish_authoritative_optimizer_grads()
        except Exception:
            if use_authoritative:
                self._abort_authoritative_optimizer_grad_write()
                # The C++ forward cache may already have been consumed by a
                # partially executed backward. Require a fresh forward before
                # retrying instead of reusing an indeterminate cache entry.
                self._cache_depth = max(0, self._cache_depth - 1)
            raise

        self._cache_depth -= 1
        return result

    # ========== Async forward ==========

    def submit_forward(
        self,
        hidden_states: torch.Tensor,
        expert_ids: torch.Tensor,
        weights: torch.Tensor,
        save_for_backward: bool = True,
    ) -> None:
        """Submit forward pass asynchronously (non-blocking). Call sync_forward() to get results."""
        self._validate_forward_inputs(hidden_states, expert_ids, weights)
        qlen = hidden_states.shape[0]
        buffer = self._get_buffer(qlen)
        self._copy_inputs_to_buffer(buffer, hidden_states, expert_ids, weights, qlen)

        self._pending_buffer = buffer
        self._pending_save_for_backward = save_for_backward
        self._pending_qlen = qlen

        self._wait_for_pending_backward_repack()
        self.cpu_infer.submit(self._make_forward_task(buffer, save_for_backward))

    def sync_forward(self, output_device: Optional[torch.device] = None) -> torch.Tensor:
        """Synchronize and retrieve forward results. Must be called after submit_forward()."""
        if not hasattr(self, "_pending_buffer") or self._pending_buffer is None:
            raise RuntimeError("No pending forward. Call submit_forward() first.")

        self.cpu_infer.sync()

        buffer = self._pending_buffer
        save_for_backward = self._pending_save_for_backward
        qlen = self._pending_qlen

        if save_for_backward and self._cache_depth == 0:
            self._cache_depth += 1

        self._pending_buffer = None
        self._pending_save_for_backward = None
        self._pending_qlen = None

        return self._return_output(buffer, qlen, output_device)

    # ========== Inference-only async forward ==========

    def submit_forward_inference(
        self,
        hidden_states: torch.Tensor,
        expert_ids: torch.Tensor,
        weights: torch.Tensor,
        cuda_stream,
    ) -> None:
        """
        Submit an SFT MoE forward pass for serving.

        This path mirrors the normal KT inference wrapper: inputs are copied to
        pinned CPU staging buffers, the CPUInfer task is enqueued with the
        caller CUDA stream, and sync_forward_inference() returns a persistent
        GPU output buffer. It deliberately avoids the training-oriented
        torch.cuda.synchronize() in _copy_inputs_to_buffer().
        """
        if not hasattr(self.cpu_infer, "submit_with_cuda_stream"):
            self.submit_forward(hidden_states, expert_ids, weights, save_for_backward=False)
            self._pending_inference_fallback = True
            self._pending_inference_fallback_device = hidden_states.device
            return

        self._validate_forward_inputs(hidden_states, expert_ids, weights)
        if hasattr(self, "_pending_inference_buffer"):
            raise RuntimeError("An inference forward is already pending; call sync_forward_inference() first.")
        if not torch.cuda.is_current_stream_capturing():
            self._inference_inflight = [
                (event, buffer) for event, buffer in self._inference_inflight if not event.query()
            ]
        flat_hidden_states = hidden_states.view(-1, hidden_states.shape[-1])

        (
            input_tensor_cpu,
            expert_ids_cpu,
            _deferred_expert_ids_cpu,
            weights_cpu,
            output_cpu,
            bsz_tensor_cpu,
            output_gpu,
        ) = KExpertsCPUBuffer.get_buffer(flat_hidden_states, self.num_experts_per_tok)

        current_slot = self.layer_idx % KExpertsCPUBuffer.buffer_depth
        bsz_slot_tensor = bsz_tensor_cpu[current_slot]

        torch_stream = (
            cuda_stream
            if isinstance(cuda_stream, torch.cuda.Stream)
            else torch.cuda.ExternalStream(cuda_stream, device=flat_hidden_states.device)
        )
        with torch.cuda.stream(torch_stream):
            input_tensor_cpu[current_slot].copy_(flat_hidden_states.to(torch.bfloat16), non_blocking=True)
            expert_ids_cpu[current_slot].copy_(expert_ids.to(torch.int64), non_blocking=True)
            weights_cpu[current_slot].copy_(weights.to(torch.float32), non_blocking=True)

        buffer_view = _SFTForwardBufferView(
            bsz_tensor=bsz_slot_tensor,
            expert_ids_cpu=expert_ids_cpu[current_slot],
            weights_cpu=weights_cpu[current_slot],
            input_cpu=input_tensor_cpu[current_slot],
            output_cpu=output_cpu[current_slot],
        )

        self._pending_inference_fallback = False
        # The native task owns raw pointers, including a CPU-only batch-size scalar.
        # Keep their tensors alive when another batch replaces the shared buffer.
        self._pending_inference_buffer = buffer_view
        self._pending_inference_output_cpu = output_cpu[current_slot]
        self._pending_inference_output_gpu = output_gpu[current_slot]

        self._wait_for_pending_backward_repack()
        self.cpu_infer.submit_with_cuda_stream(
            cuda_stream,
            self._make_forward_task(buffer_view, save_for_backward=False),
        )

    def sync_forward_inference(self, cuda_stream) -> torch.Tensor:
        """
        Synchronize a serving forward submitted by submit_forward_inference().

        Returns a persistent GPU buffer matching the input batch shape. Consumers
        on the same CUDA stream will naturally wait for the non-blocking D2H/H2D
        staging work ordered through CPUInfer's stream synchronization.
        """
        if getattr(self, "_pending_inference_fallback", False):
            self._pending_inference_fallback = False
            output_device = getattr(self, "_pending_inference_fallback_device", None)
            self._pending_inference_fallback_device = None
            return self.sync_forward(output_device=output_device)

        if not hasattr(self, "_pending_inference_output_cpu"):
            raise RuntimeError("No pending inference forward. Call submit_forward_inference() first.")

        torch_stream = (
            cuda_stream
            if isinstance(cuda_stream, torch.cuda.Stream)
            else torch.cuda.ExternalStream(cuda_stream, device=self._pending_inference_output_gpu.device)
        )
        self.cpu_infer.sync_with_cuda_stream(cuda_stream)
        with torch.cuda.stream(torch_stream):
            self._pending_inference_output_gpu.copy_(self._pending_inference_output_cpu, non_blocking=True)
            self._pending_inference_output_gpu.record_stream(torch_stream)
            completed = torch.cuda.Event()
            completed.record(torch_stream)
        self._inference_inflight.append((completed, self._pending_inference_buffer))
        output = self._pending_inference_output_gpu

        del self._pending_inference_buffer
        del self._pending_inference_output_cpu
        del self._pending_inference_output_gpu
        return output

    # ========== Async backward ==========

    def submit_backward_async(
        self,
        grad_output: torch.Tensor,
        output_device: Optional[torch.device] = None,
        optimizer_grad_scale: float = 1.0,
    ) -> None:
        """Submit backward task without waiting. Call sync_backward() for results."""
        if self._cache_depth <= 0:
            raise RuntimeError("No forward cache available. Call forward(save_for_backward=True) first.")
        if self._uses_authoritative_optimizer_grads and self._authoritative_grad_submission_pending:
            raise RuntimeError("An authoritative optimizer-gradient backward submission is already pending")
        optimizer_grad_scale = float(optimizer_grad_scale)
        if not math.isfinite(optimizer_grad_scale) or optimizer_grad_scale <= 0.0:
            raise ValueError(f"optimizer_grad_scale must be finite and positive, got {optimizer_grad_scale}")

        qlen = grad_output.shape[0]
        buffer = self._get_buffer(qlen)
        self._copy_grad_output_to_cpu(buffer, grad_output, qlen)

        use_authoritative = self._uses_authoritative_optimizer_grads
        accumulate_optimizer_grads = False
        if use_authoritative:
            accumulate_optimizer_grads = self._prepare_authoritative_optimizer_grad_write(optimizer_grad_scale)
        try:
            if use_authoritative:
                backward_task = self._make_backward_task(
                    buffer,
                    accumulate_optimizer_grads=accumulate_optimizer_grads,
                    optimizer_grad_scale=optimizer_grad_scale,
                )
            elif optimizer_grad_scale != 1.0:
                backward_task = self._make_backward_task(
                    buffer,
                    accumulate_optimizer_grads=False,
                    optimizer_grad_scale=optimizer_grad_scale,
                )
            else:
                backward_task = self._make_backward_task(buffer)
            self._wait_for_pending_backward_repack()
            self.cpu_infer.submit(backward_task)
        except Exception:
            if use_authoritative:
                # submit() is expected to be atomic, but drain defensively in
                # case a backend queued work before reporting an error.
                try:
                    self.cpu_infer.sync()
                except Exception:
                    pass
                self._abort_authoritative_optimizer_grad_write()
                self._cache_depth = max(0, self._cache_depth - 1)
            self._async_bwd_qlen = None
            self._async_bwd_output_device = None
            self._async_bwd_uses_authoritative = False
            raise
        self._async_bwd_qlen = qlen
        self._async_bwd_output_device = output_device
        self._async_bwd_uses_authoritative = use_authoritative

    def sync_backward(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Wait for async backward and return results."""
        if not hasattr(self, "_async_bwd_qlen") or self._async_bwd_qlen is None:
            raise RuntimeError("No pending backward. Call submit_backward_async() first.")

        use_authoritative = getattr(self, "_async_bwd_uses_authoritative", False)
        try:
            self.cpu_infer.sync()
            qlen = self._async_bwd_qlen
            output_device = self._async_bwd_output_device
            buffer = self._get_buffer(qlen)
            result = self._return_grads(buffer, qlen, output_device)
            if use_authoritative:
                self._publish_authoritative_optimizer_grads()
        except Exception:
            if use_authoritative:
                self._abort_authoritative_optimizer_grad_write()
                self._cache_depth = max(0, self._cache_depth - 1)
            self._async_bwd_qlen = None
            self._async_bwd_output_device = None
            self._async_bwd_uses_authoritative = False
            raise

        self._cache_depth -= 1
        self._async_bwd_qlen = None
        self._async_bwd_output_device = None
        self._async_bwd_uses_authoritative = False
        return result

    # ========== Backward repack (optional, subclasses may override) ==========

    def submit_backward_repack(self):
        if not self._weights_loaded or self.moe is None:
            return
        if hasattr(self.moe, "submit_backward_repack"):
            self.moe.submit_backward_repack()
            self._backward_repack_pending = True

    def wait_backward_repack(self):
        if not self._weights_loaded or self.moe is None:
            self._backward_repack_pending = False
            return
        if hasattr(self.moe, "wait_backward_repack"):
            self.moe.wait_backward_repack()
        self._backward_repack_pending = False
