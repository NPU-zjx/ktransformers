# SPDX-License-Identifier: Apache-2.0
"""One layer of transient hot experts. Only rank zero accesses packed AMX pools."""

from __future__ import annotations

import os

import torch


def _tiles(packed, matrix):
    """Paired aliasing views of GemmKernel224BF16 BufferB and logical rows.

    Mirror amx_raw_buffers.hpp::pack_block. Each 32x32 tile contains two
    16x16 transposes of BF16 pairs. Keep the short final N/K blocks separate.
    """
    n, k = matrix.shape
    if not n or not k or n % 32 or k % 32 or packed.numel() != n * k:
        raise ValueError("Expected a dense, 32-aligned AMX BF16 expert")
    if any(t.dtype != torch.bfloat16 or not t.is_contiguous() or t.device.type != "cpu"
           for t in (matrix, packed)):
        raise ValueError("Expected contiguous CPU BF16 storage")
    flat = packed.view(-1)
    for start, end, height in ((0, n - n % 256, 256), (n - n % 256, n, n % 256)):
        if start == end:
            continue
        groups = (end - start) // height
        blocks = flat[start * k:end * k].view(groups, height * k)
        for col in range(0, k, 1792):
            width = min(1792, k - col)
            dst = blocks[:, col * height:(col + width) * height].view(
                groups, height // 32, width // 32, 2, 16, 16, 2
            )
            src = matrix[start:end, col:col + width].view(
                groups, height // 32, 2, 16, width // 32, 16, 2
            )
            yield dst, src.permute(0, 1, 4, 2, 5, 3, 6)


class PackedExpertStage:
    """One shared BF16 slot per selected expert, reused for the returned dW.

    Never hold references to the trainer's parameter or gradient pools across
    calls. Their backing storage can be retired between online updates.
    """

    def __init__(self, hub, capacity):
        if capacity < 1:
            raise ValueError("Packed expert staging needs a positive capacity")
        self.hub = hub
        self.capacity = capacity
        self.mode = os.environ.get("KT_PACKED_HOT_IMPL", "auto")
        if self.mode not in ("auto", "native", "python"):
            raise ValueError("KT_PACKED_HOT_IMPL must be auto, native, or python")
        self._scratch = None
        self.written = {}  # layer -> union of GPU writers in the optimizer window

    def buffers(self, backend=None):
        result = []
        for proj in ("gate", "up", "down"):
            key = "packed.hot." + proj
            if backend is not None and key not in self.hub._tensors:
                i, h = backend.moe_intermediate_size, backend.hidden_size
                shape = (h, i) if proj == "down" else (i, h)
                self.hub.allocate(key, (self.capacity, *shape), torch.bfloat16)
            result.append(self.hub.get(key))
        return tuple(result)

    def _pairs(self, backend, experts, *, grad):
        if not backend.is_packed_full_weight or backend.threadpool_count != 1:
            raise ValueError("Packed hot experts require a single AMX pool")
        count = backend.num_experts
        if backend._physical_to_logical_map_cpu[:count].tolist() != list(range(count)):
            raise ValueError("Packed hot experts require identity physical-to-logical mapping")
        if len(experts) > self.capacity or experts != sorted(set(experts)) or any(
            e < 0 or e >= count for e in experts
        ):
            raise ValueError("Invalid packed expert selection")
        for name, rows in zip(("gate", "up", "down"), self.buffers(backend)):
            pool = getattr(backend, ("grad_" if grad else "") + name + "_proj_buf")
            if pool is None or pool.ndim != 1 or pool.numel() != count * rows[0].numel():
                raise ValueError("Packed pool missing or incompatible with staged projection")
            if pool.dtype != torch.bfloat16 or pool.device.type != "cpu" or not pool.is_contiguous():
                raise ValueError("Expected a contiguous CPU BF16 packed pool")
            yield name, pool.detach().view(count, -1), rows

    def _native(self, backend):
        if self.mode == "python":
            return None
        fn = getattr(backend.moe, "transform_selected_experts", None)
        if self.mode == "native" and fn is None:
            raise RuntimeError("Native packed hot experts require a rebuilt kt-kernel extension")
        return fn

    @torch.no_grad()
    def load(self, backend, experts):
        native = self._native(backend)
        if native is not None and experts:
            # Recompute stages hot weights before submit_forward() reaches its wait.
            # Native unpack and the previous layer's async repack share one CPUInfer pool.
            backend._wait_for_pending_backward_repack()
        for name, pool, rows in self._pairs(backend, experts, grad=False):
            if native is not None:
                if experts:
                    native(pool.data_ptr(), rows.data_ptr(), name, experts, False)
                continue
            for slot, expert in enumerate(experts):
                for packed, logical in _tiles(pool[expert], rows[slot]):
                    logical.copy_(packed)

    @torch.no_grad()
    def merge(self, backend, experts, cpu_active, *, accumulate):
        """Called after CPU lazy clearing and all peers' dW transfers."""
        current = set(experts)
        if current.intersection(cpu_active):
            raise RuntimeError("An expert cannot have two gradient writers in one microbatch")
        previous = self.written.get(backend.layer_idx, set())
        # The native lazy clear tracks CPU writers only. A CPU writer in
        # the new window has already overwritten its whole slice.
        stale = set() if accumulate else previous - current - cpu_active
        native = self._native(backend)
        for name, pool, rows in self._pairs(backend, experts, grad=True):
            for expert in stale:
                pool[expert].zero_()
            if native is not None:
                if experts:
                    # Reuse one local packed projection for accumulation, never alias dW or master weights.
                    scratch = 0
                    if accumulate:
                        size = len(experts) * pool.size(1)
                        if self._scratch is None or self._scratch.numel() < size:
                            self._scratch = pool.new_empty(size)
                        scratch = self._scratch.data_ptr()
                    native(rows.data_ptr(), pool.data_ptr(), name, experts, True, scratch)
                continue
            for slot, expert in enumerate(experts):
                for packed, logical in _tiles(pool[expert], rows[slot]):
                    if accumulate:
                        packed.add_(logical)
                    else:
                        packed.copy_(logical)
        self.written[backend.layer_idx] = previous | current if accumulate else current
