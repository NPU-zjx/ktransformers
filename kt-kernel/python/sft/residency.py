# SPDX-License-Identifier: Apache-2.0
"""CPU expert storage transitions between RL training and rollout.

These mixins operate on the wrapper's existing parameter objects. The optimizer
keeps their identities across retirement, including when the AMX pool moves.
"""
from __future__ import annotations

import sys
from typing import List, Optional

import torch

_FULL_WEIGHT_PROJS = (("gate_proj", "gate"), ("up_proj", "up"), ("down_proj", "down"))


class FullWeightResidency:
    """Suspend gradients before weights, and restore them in reverse order."""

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


class AMXPoolResidency:
    """AMX allocator checks and pool transitions for legacy and packed weights."""

    def _apply_packed_weight_allocator(self, config) -> None:
        if self.packed_weight_allocator == "mmap_slab":
            if not hasattr(config, "packed_weight_allocator_mode"):
                raise RuntimeError(
                    "P0 mmap_slab requested but kt_kernel_ext MOESFTConfig lacks packed_weight_allocator_mode; "
                    "rebuild kt_kernel_ext before enabling reclaim_actor_packed_pages"
                )
            config.packed_weight_allocator_mode = 1
        elif hasattr(config, "packed_weight_allocator_mode"):
            config.packed_weight_allocator_mode = 0

    def _verify_packed_weight_allocator(
        self,
        native,
        *,
        previous_generations: Optional[List[int]] = None,
    ) -> Optional[dict]:
        getter = getattr(native, "packed_weight_allocator_stats", None)
        if self.packed_weight_allocator == "mmap_slab":
            if not callable(getter):
                raise RuntimeError(
                    "P0 mmap_slab requested but native object lacks packed_weight_allocator_stats(); "
                    "rebuild kt_kernel_ext before enabling reclaim_actor_packed_pages"
                )
            stats = getter()
            if stats.get("allocator_mode") != "mmap_slab":
                raise RuntimeError(
                    f"Layer {self.layer_idx}: expected packed allocator_mode='mmap_slab', got {stats!r}"
                )
            if stats.get("all_mmap_active") is not True:
                raise RuntimeError(
                    f"Layer {self.layer_idx}: expected all TP parts mmap_active=True, got {stats!r}"
                )
            logical = int(stats.get("total_logical_bytes", 0))
            mapped = int(stats.get("total_mapped_bytes", 0))
            if logical <= 0 or mapped < logical:
                raise RuntimeError(
                    f"Layer {self.layer_idx}: invalid mmap slab sizes logical={logical}, mapped={mapped}"
                )
            parts = stats.get("parts", [])
            if not parts:
                raise RuntimeError(f"Layer {self.layer_idx}: empty packed_weight_allocator_stats parts")
            for idx, part in enumerate(parts):
                if (part.get("allocator_mode") != "mmap_slab"
                        or part.get("mmap_active") is not True
                        or int(part.get("mapped_bytes", 0)) < int(part.get("logical_bytes", 0))
                        or int(part.get("logical_bytes", 0)) <= 0
                        or int(part.get("base_addr", 0)) == 0
                        or int(part.get("owner_generation", 0)) <= 0):
                    raise RuntimeError(f"Layer {self.layer_idx} TP part {idx}: invalid mmap slab stats {part!r}")
                if previous_generations is not None:
                    if len(parts) != len(previous_generations):
                        raise RuntimeError(
                            f"Layer {self.layer_idx}: TP part count changed ({len(previous_generations)} -> {len(parts)})"
                        )
                    if int(part["owner_generation"]) <= int(previous_generations[idx]):
                        raise RuntimeError(
                            f"Layer {self.layer_idx} TP part {idx}: owner_generation did not advance "
                            f"({previous_generations[idx]} -> {part['owner_generation']})"
                        )
            self._last_packed_allocator_stats = stats
            return stats
        if callable(getter):
            stats = getter()
            if stats.get("allocator_mode") != "legacy" or stats.get("all_mmap_active") is not False:
                raise RuntimeError(
                    f"Layer {self.layer_idx}: legacy allocator expected but native reported {stats!r}"
                )
            self._last_packed_allocator_stats = stats
            return stats
        return None

    def packed_weight_allocator_stats(self) -> Optional[dict]:
        if self.moe is not None and callable(getattr(self.moe, "packed_weight_allocator_stats", None)):
            return self.moe.packed_weight_allocator_stats()
        return self._last_packed_allocator_stats

    def suspend_packed_weights(self) -> dict:
        """Release the private packed owner after all forward/backward consumers."""
        if getattr(self, "is_packed_full_weight", False):
            raise RuntimeError(
                "Packed full-weight storage uses suspend_packed_full_weight_pool(optimizer) after publication"
            )
        import sys
        self._check_gradient_residency_idle()
        if self.method != "AMXBF16_SFT" or not getattr(self, "_full_grad_suspended", False):
            raise RuntimeError("Packed retirement requires pure BF16 full mode with retired gradients")
        if getattr(self, "_packed_suspended", False):
            raise RuntimeError("Packed weights already suspended")
        if getattr(self, "_pending_inference_output_cpu", None) is not None:
            raise RuntimeError("An inference forward is pending")
        if sys.getrefcount(self.moe) != 2:
            raise RuntimeError("External native owner reference prevents packed retirement")
        before_stats = self.packed_weight_allocator_stats()
        self.cpu_infer.sync()
        for event, _ in self._inference_inflight:
            event.synchronize()
        self._inference_inflight.clear()
        self.moe = None
        config = getattr(self, "_native_residency_config", None)
        if config is not None:
            config.gate_proj = 0
            config.up_proj = 0
            config.down_proj = 0
        self._packed_suspended = True
        self._retired_packed_owner_generations = (
            [int(p["owner_generation"]) for p in before_stats.get("parts", [])]
            if isinstance(before_stats, dict) and before_stats.get("parts")
            else None
        )
        return {
            "layer_idx": int(self.layer_idx),
            "allocator_mode": (
                before_stats.get("allocator_mode")
                if isinstance(before_stats, dict)
                else self.packed_weight_allocator
            ),
            "logical_bytes": int(before_stats.get("total_logical_bytes", 0)) if isinstance(before_stats, dict) else 0,
            "mapped_bytes": int(before_stats.get("total_mapped_bytes", 0)) if isinstance(before_stats, dict) else 0,
            "owner_generations": self._retired_packed_owner_generations,
        }

    def resume_packed_weights(self) -> dict:
        if getattr(self, "is_packed_full_weight", False):
            raise RuntimeError(
                "Packed full-weight storage uses resume_packed_full_weight_pool(optimizer) from FP32 master"
            )
        if not getattr(self, "_packed_suspended", False) or self.moe is not None:
            raise RuntimeError("Packed weights are not suspended")
        if getattr(self, "_bf16_compute_retired", False):
            raise RuntimeError("Restore BF16 compute copy before resuming packed weights")
        expected_shapes = self.expected_full_base_weight_shapes()
        for name, expected_shape in expected_shapes.items():
            buf = getattr(self, name, None)
            if (buf is None or buf.device.type != "cpu" or buf.dtype != torch.bfloat16
                    or tuple(buf.shape) != expected_shape or not buf.is_contiguous()):
                raise RuntimeError(
                    f"Layer {self.layer_idx} {name}: invalid BF16 compute buffer before packed resume"
                )
        config = self._native_residency_config
        self._apply_packed_weight_allocator(config)
        config.gate_proj = self.gate_proj_buf.data_ptr()
        config.up_proj = self.up_proj_buf.data_ptr()
        config.down_proj = self.down_proj_buf.data_ptr()
        native = self._moe_class(config)
        stats = self._verify_packed_weight_allocator(
            native,
            previous_generations=getattr(self, "_retired_packed_owner_generations", None),
        )
        self.cpu_infer.submit(native.load_weights_task())
        self.cpu_infer.sync()
        if config.share_backward_bb:
            # A process-global shared pool can still claim this layer ID from
            # the destroyed owner. Publish the new owner's backward packing
            # even when the object address/layer ID is reused.
            native.submit_backward_repack()
            native.wait_backward_repack()
        self.moe = native
        self._base_weights_dirty = False
        self._packed_suspended = False
        self._packed_allocation_generation = getattr(self, "_packed_allocation_generation", 0) + 1
        return {
            "layer_idx": int(self.layer_idx),
            "allocator_mode": (
                stats.get("allocator_mode") if isinstance(stats, dict) else self.packed_weight_allocator
            ),
            "logical_bytes": int(stats.get("total_logical_bytes", 0)) if isinstance(stats, dict) else 0,
            "mapped_bytes": int(stats.get("total_mapped_bytes", 0)) if isinstance(stats, dict) else 0,
            "owner_generations": (
                [int(p["owner_generation"]) for p in stats.get("parts", [])]
                if isinstance(stats, dict) and stats.get("parts")
                else None
            ),
            "generation": int(self._packed_allocation_generation),
        }

    @torch.no_grad()
    def suspend_packed_full_weight_pool(self, optimizer) -> dict:
        """Retire the single C++ packed weight pool (MmapSlab munmap) while preserving nn.Parameter identity."""
        import gc
        import sys

        if not getattr(self, "is_packed_full_weight", False):
            raise RuntimeError("suspend_packed_full_weight_pool requires kt_full_weight_storage='packed'")
        if int(self.threadpool_count) != 1:
            raise RuntimeError(
                f"suspend_packed_full_weight_pool requires kt_threadpool_count == 1 (got {self.threadpool_count})"
            )
        self._check_gradient_residency_idle()
        if not getattr(self, "_full_grad_suspended", False):
            raise RuntimeError("Retire full-weight gradients before suspending packed full-weight pool")
        if getattr(self, "_packed_suspended", False) or getattr(self, "_bf16_compute_retired", False):
            raise RuntimeError("Packed full-weight pool is already suspended/retired")
        if getattr(self, "_pending_inference_output_cpu", None) is not None:
            raise RuntimeError("An inference forward is pending")
        if optimizer is None:
            raise RuntimeError("Packed full-weight pool retirement requires MasterAdamW optimizer instance")
        if self.moe is None:
            raise RuntimeError("C++ MOE owner is already None")

        self._assert_packed_pool_aliases()
        entries: dict[str, dict] = {}
        total_bytes = 0
        for proj, short_proj in _FULL_WEIGHT_PROJS:
            buf_name = f"{proj}_buf"
            param = getattr(self, buf_name, None)
            if param is None or not isinstance(param, torch.nn.Parameter):
                raise RuntimeError(f"Layer {self.layer_idx} {buf_name}: missing packed Parameter")
            expected_shape = tuple(param.shape)
            state = optimizer.state.get(param)
            if not isinstance(state, dict) or "master" not in state:
                raise RuntimeError(
                    f"Layer {self.layer_idx} {buf_name}: missing FP32 master optimizer state; cannot retire packed pool"
                )
            for state_key in ("master", "exp_avg", "exp_avg_sq"):
                tensor = state.get(state_key)
                if (
                    not torch.is_tensor(tensor)
                    or tensor.device.type != "cpu"
                    or tensor.dtype != torch.float32
                    or tuple(tensor.shape) != expected_shape
                    or not tensor.is_contiguous()
                ):
                    raise RuntimeError(
                        f"Layer {self.layer_idx} {buf_name}: invalid optimizer state[{state_key!r}] for packed pool retirement"
                    )
            step_tensor = state.get("step")
            if not torch.is_tensor(step_tensor) or step_tensor.numel() != 1:
                raise RuntimeError(f"Layer {self.layer_idx} {buf_name}: invalid optimizer state['step']")
            nbytes = int(param.untyped_storage().nbytes())
            entries[buf_name] = {
                "proj": proj,
                "short_proj": short_proj,
                "param_id": id(param),
                "shape": list(expected_shape),
                "storage_nbytes": nbytes,
            }
            total_bytes += nbytes

        before_stats = self.packed_weight_allocator_stats()
        self.cpu_infer.sync()
        for event, _ in self._inference_inflight:
            event.synchronize()
        self._inference_inflight.clear()

        post_bytes = 0
        for buf_name, info in entries.items():
            param = getattr(self, buf_name)
            param.data = torch.empty((0,), dtype=torch.bfloat16, device="cpu")
            param._kt_moe_owner = None
            param._ktrl_bf16_compute_retired = True
            new_nbytes = int(param.untyped_storage().nbytes())
            if new_nbytes != 0 or id(param) != info["param_id"]:
                raise RuntimeError(f"Layer {self.layer_idx} {buf_name}: failed to release packed pool view cleanly")
            post_bytes += new_nbytes

        # A full collection walks every Python object of the process, once per layer. Only a reference cycle needs it.
        if sys.getrefcount(self.moe) != 2:
            gc.collect()
        if sys.getrefcount(self.moe) != 2:
            raise RuntimeError(
                f"Layer {self.layer_idx}: external native owner reference prevents packed pool retirement "
                f"(refcount={sys.getrefcount(self.moe)})"
            )
        self.moe = None
        config = getattr(self, "_native_residency_config", None)
        if config is not None:
            config.gate_proj = 0
            config.up_proj = 0
            config.down_proj = 0
        self._packed_suspended = True
        self._bf16_compute_retired = True
        self._bf16_compute_retired_meta = {
            "layer_idx": int(self.layer_idx),
            "entries": entries,
            "total_storage_bytes": int(total_bytes),
        }
        self._retired_packed_owner_generations = (
            [int(p["owner_generation"]) for p in before_stats.get("parts", [])]
            if isinstance(before_stats, dict) and before_stats.get("parts")
            else None
        )
        return {
            "layer_idx": int(self.layer_idx),
            "allocator_mode": (
                before_stats.get("allocator_mode")
                if isinstance(before_stats, dict)
                else self.packed_weight_allocator
            ),
            "retired_storage_bytes": int(total_bytes),
            "post_storage_bytes": int(post_bytes),
            "logical_bytes": int(before_stats.get("total_logical_bytes", 0)) if isinstance(before_stats, dict) else 0,
            "mapped_bytes": int(before_stats.get("total_mapped_bytes", 0)) if isinstance(before_stats, dict) else 0,
            "owner_generations": self._retired_packed_owner_generations,
            "param_ids": {name: info["param_id"] for name, info in entries.items()},
        }

    @torch.no_grad()
    def resume_packed_full_weight_pool(
        self,
        optimizer,
        *,
        verify_chunk: int = 1048576,
        audit_mode: str = "full",
        audit_sample_chunks: int = 64,
        audit_seed: int = 20261213,
        sample_chunk: int = 262144,
    ) -> dict:
        """Allocate a fresh C++ packed pool and populate it directly from 1-D packed FP32 master weights."""
        from .base import _packed_pool_view

        if not getattr(self, "is_packed_full_weight", False):
            raise RuntimeError("resume_packed_full_weight_pool requires kt_full_weight_storage='packed'")
        self._check_residency_idle_common()
        if not getattr(self, "_packed_suspended", False) or not getattr(self, "_bf16_compute_retired", False):
            raise RuntimeError("Packed full-weight pool is not suspended/retired")
        if self.moe is not None:
            raise RuntimeError("C++ MOE owner must be None while packed pool is suspended")
        if optimizer is None:
            raise RuntimeError("Packed full-weight pool restore requires MasterAdamW optimizer instance")
        meta = getattr(self, "_bf16_compute_retired_meta", None)
        if not isinstance(meta, dict) or "entries" not in meta:
            raise RuntimeError("Missing packed pool retirement metadata")

        config = self._native_residency_config
        config.full_weight_packed = True
        config.gate_proj = 0
        config.up_proj = 0
        config.down_proj = 0
        self._apply_packed_weight_allocator(config)
        native = self._moe_class(config)
        stats = self._verify_packed_weight_allocator(
            native,
            previous_generations=getattr(self, "_retired_packed_owner_generations", None),
        )

        if audit_mode not in ("full", "sampled"):
            raise ValueError(f"resume_packed_full_weight_pool audit_mode must be 'full' or 'sampled', got {audit_mode!r}")
        import random as _random
        restored_views: dict[str, torch.Tensor] = {}
        restored_bytes = 0
        verified_chunks_total = 0
        for proj_idx, (proj, short_proj) in enumerate(_FULL_WEIGHT_PROJS):
            buf_name = f"{proj}_buf"
            info = meta["entries"][buf_name]
            param = getattr(self, buf_name, None)
            if param is None or id(param) != info["param_id"]:
                raise RuntimeError(f"Layer {self.layer_idx} {buf_name}: Parameter identity changed while retired")
            state = optimizer.state.get(param)
            if not isinstance(state, dict) or "master" not in state:
                raise RuntimeError(f"Layer {self.layer_idx} {buf_name}: FP32 master missing during packed pool restore")
            master = state["master"]
            expected_shape = tuple(info["shape"])
            if (
                not torch.is_tensor(master)
                or master.device.type != "cpu"
                or master.dtype != torch.float32
                or tuple(master.shape) != expected_shape
                or not master.is_contiguous()
            ):
                raise RuntimeError(f"Layer {self.layer_idx} {buf_name}: invalid FP32 master during packed pool restore")

            ptr, nbytes = native.forward_weight_pool(short_proj, 0)
            if int(nbytes) != int(info["storage_nbytes"]):
                raise RuntimeError(
                    f"Layer {self.layer_idx} {buf_name}: restored pool nbytes {nbytes} != {info['storage_nbytes']}"
                )
            view = _packed_pool_view(native, int(ptr), int(nbytes))
            if tuple(view.shape) != expected_shape:
                raise RuntimeError(
                    f"Layer {self.layer_idx} {buf_name}: restored view shape {tuple(view.shape)} != {expected_shape}"
                )

            # Single multi-threaded FP32->BF16 conversion directly into the packed MmapSlab pool.
            view.copy_(master)
            total_elems = int(view.numel())
            if audit_mode == "full":
                for start in range(0, total_elems, verify_chunk):
                    end = min(start + verify_chunk, total_elems)
                    if not torch.equal(view[start:end], master[start:end].to(torch.bfloat16)):
                        raise RuntimeError(
                            f"Layer {self.layer_idx} {buf_name}: restored packed pool chunk differs from master.to(bfloat16)"
                        )
                    verified_chunks_total += 1
            else:
                blk_sz = max(1, min(int(sample_chunk), total_elems))
                n_blocks = (total_elems + blk_sz - 1) // blk_sz
                if n_blocks <= int(audit_sample_chunks) + 2:
                    block_indices = list(range(n_blocks))
                else:
                    rng = _random.Random(int(audit_seed) ^ (int(self.layer_idx) * 1009 + proj_idx * 97))
                    interior = rng.sample(range(1, n_blocks - 1), int(audit_sample_chunks))
                    block_indices = [0, *sorted(interior), n_blocks - 1]
                for bi in block_indices:
                    start = bi * blk_sz
                    end = min(start + blk_sz, total_elems)
                    if not torch.equal(view[start:end], master[start:end].to(torch.bfloat16)):
                        raise RuntimeError(
                            f"Layer {self.layer_idx} {buf_name}: restored packed pool sampled block {bi} differs from master.to(bfloat16)"
                        )
                    verified_chunks_total += 1
            restored_views[buf_name] = view
            restored_bytes += int(nbytes)

        for buf_name, view in restored_views.items():
            param = getattr(self, buf_name)
            param.data = view
            param._kt_moe_owner = native
            param._ktrl_bf16_compute_retired = False

        native.invalidate_weight_derived_caches()
        self.moe = native
        self._assert_packed_pool_aliases()
        self._base_weights_dirty = False
        self._backward_repack_pending = False
        self._packed_suspended = False
        self._bf16_compute_retired = False
        self._bf16_compute_retired_meta = None
        self._packed_allocation_generation = getattr(self, "_packed_allocation_generation", 0) + 1
        self._bf16_compute_allocation_generation = int(self._bf16_compute_allocation_generation) + 1
        return {
            "layer_idx": int(self.layer_idx),
            "allocator_mode": (
                stats.get("allocator_mode") if isinstance(stats, dict) else self.packed_weight_allocator
            ),
            "restored_storage_bytes": int(restored_bytes),
            "logical_bytes": int(stats.get("total_logical_bytes", 0)) if isinstance(stats, dict) else 0,
            "mapped_bytes": int(stats.get("total_mapped_bytes", 0)) if isinstance(stats, dict) else 0,
            "owner_generations": (
                [int(p["owner_generation"]) for p in stats.get("parts", [])]
                if isinstance(stats, dict) and stats.get("parts")
                else None
            ),
            "param_ids": {name: info["param_id"] for name, info in meta["entries"].items()},
            "generation": int(self._packed_allocation_generation),
            "audit_mode": audit_mode,
            "verified_chunks": int(verified_chunks_total),
        }
