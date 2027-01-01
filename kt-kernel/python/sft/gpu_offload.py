"""Host-hub expert parallelism: GPUs compute whole experts for all ranks' rows.

Enabled with ``KT_SHM_HUB=1 KT_GPU_EXPERTS=1`` (multi-rank only).  Per layer and
micro-batch, rank 0 derives a placement ``plan[e] in {-1 (CPU), g (GPU rank)}``
from the global routed-row counts, masks GPU routes out of the CPU backend
(sentinel id ``E``), and publishes the plan in shared memory.  Each GPU then
reads all ranks' input rows from the shared IO buffer, computes its experts with
weights streamed from the authoritative shared BF16 parameters, and writes a
dense BF16 partial output.  Every rank sums the CPU output and the GPU partials
for its own rows.

Backward recomputes each GPU expert (replay + VJP).  Its dx / routing-weight
partials are published like the forward output; dW stays on the GPU until rank
0's CPU backward of the layer finished (so C++ lazy gradient clearing cannot
race with it) and is then copied into the authoritative gradient (overwrite:
first micro-batch of the optimizer window; legacy GAS > 1 is rejected).
Packed training instead reuses the selected weight slots for dW and merges
on rank zero after a rendezvous, including subsequent microbatches.

``KT_GPU_EXPERTS_TOKEN_WINDOW=N`` (default 0, off) bounds GPU memory and token
traffic for long inputs. Forward then moves the weights of all GPU experts through
every GPU, which computes only its own rank's rows. Backward keeps the split by
expert, but reads at most N of all ranks' rows at a time.

``KT_GPU_EXPERTS_BACKWARD_OVERLAP=1`` (default off) overlaps the backward windows:
the next window is uploaded and the previous dx is written back while the current
window computes. It needs packed training and at least two windows, otherwise the
windows run one after another. Results are the same, two buffers per window tensor
cost extra GPU memory.

Ownership is unchanged: parameters, gradients and optimizer state stay on the
CPU; GPUs only hold transient weight slots, activations and per-layer dW.
"""

from __future__ import annotations

import os
import time

import torch

from . import expert_timing
from .gpu_experts import ExpertWeights, ExpertWeightSupply, expert_backward, expert_forward
from .hub_io import HubIO
from .packed_hot import PackedExpertStage
from .placement import CPU, CostModel, plan_layer


def packed_hot_enabled() -> bool:
    return os.environ.get("KT_PACKED_GPU_EXPERTS") == "1"


def gpu_experts_enabled() -> bool:
    return os.environ.get("KT_GPU_EXPERTS", "0") == "1"


def _fixed_topk(layer_idx: int) -> int | None:
    layers = os.environ.get("KT_GPU_EXPERTS_LAYERS")
    if layers and layer_idx not in {int(x) for x in layers.split(",") if x.strip()}:
        return 0  # debugging: offload only the listed layers
    v = os.environ.get("KT_GPU_EXPERTS_TOPK")
    return int(v) if v not in (None, "") else None


def token_window() -> int:
    """Rows of all ranks that one backward step may load, 0 for no limit."""
    size = int(os.environ.get("KT_GPU_EXPERTS_TOKEN_WINDOW") or 0)
    if size < 0:
        raise ValueError("KT_GPU_EXPERTS_TOKEN_WINDOW must not be negative")
    return size


class GpuOffload:
    """Per-process GPU expert worker (one per rank / GPU)."""

    def __init__(self, hub_io: HubIO, device: torch.device, num_gpus: int):
        self.io = hub_io
        self.hub = hub_io.hub
        self.rank = hub_io.rank
        self.device = device
        self.num_gpus = num_gpus
        self.stage = None
        if packed_hot_enabled():
            capacity = os.environ.get("KT_GPU_EXPERTS_TOPK") or os.environ["KT_PACKED_GPU_EXPERTS_CAPACITY"]
            # A zero budget exercises the same SHM plan with no GPU writers.
            self.stage = PackedExpertStage(self.hub, max(1, int(capacity)))
        self.model: CostModel | None = None  # built from the first layer's geometry
        self._supply: ExpertWeightSupply | None = None
        self._window_streams: tuple[torch.cuda.Stream, torch.cuda.Stream] | None = None
        self._pending_dw: dict[int, list[tuple[int, ExpertWeights]]] = {}
        self._prev_gpu_experts: dict[int, set[int]] = {}
        self._cpu_active: dict[int, set[int]] = {}
        self.stats: list[dict] = []
        self._own_out: torch.Tensor | None = None  # forward_own_rows() result, taken by combine_rows()

    # ------------------------------------------------------------ shm views
    def _tensor(self, name: str, shape=None, dtype=None) -> torch.Tensor:
        if self.rank == 0 and name not in self.hub._tensors:
            return self.hub.allocate(name, shape, dtype)
        return self.hub.get(name)

    def route_ids(self) -> torch.Tensor:
        """Unmasked expert ids of all ranks' rows (the CPU receives a masked copy)."""
        like = self.io.io("expert_ids")
        return self._tensor("route.ids", tuple(like.shape), like.dtype)

    def plan(self, layer_idx: int, num_experts: int) -> torch.Tensor:
        return self._tensor(f"plan.L{layer_idx}", (num_experts,), torch.int32)

    _PARTIAL_LIKE = {"out": "output", "dx": "grad_input", "da": "grad_weights"}

    def partial(self, kind: str, rank: int, like: torch.Tensor | None = None) -> torch.Tensor:
        """Dense per-GPU partial slab; rank 0 allocates every rank's slabs up front."""
        if self.rank == 0 and f"gpu.{kind}.R{rank}" not in self.hub._tensors:
            for k, io_name in self._PARTIAL_LIKE.items():
                src = self.io.io(io_name)
                for g in range(self.num_gpus):
                    name = f"gpu.{k}.R{g}"
                    if name not in self.hub._tensors:
                        self.hub.allocate(name, tuple(src.shape), src.dtype)
        return self.hub.get(f"gpu.{kind}.R{rank}")

    def selected(self, layer_idx: int) -> list[int]:
        return torch.nonzero(self.plan(layer_idx, 0) >= 0).flatten().tolist()

    def merge_packed(self, backend, layer_idx: int) -> None:
        experts = self.selected(layer_idx)
        start = time.perf_counter() if expert_timing.enabled() else None
        self.stage.merge(
            backend, experts, self._cpu_active[layer_idx],
            accumulate=backend._last_accumulate_optimizer_grads,
        )

        if start is not None:
            expert_timing.record(self.rank, kind="packed_merge", layer=layer_idx, experts=len(experts),
                                 seconds=time.perf_counter() - start)

    def _slots(self, layer_idx: int, experts):
        if self.stage is None:
            return experts
        indices = {e: idx for idx, e in enumerate(self.selected(layer_idx))}
        return [indices[e] for e in experts]

    def _stream(self, layer_idx, routes):
        gate, up, down = self.weights(layer_idx)
        supply = self.supply(gate.shape[1], gate.shape[2])
        slots = self._slots(layer_idx, [r[0] for r in routes])
        for route, (_, weight) in zip(routes, supply.iterate(slots, gate, up, down), strict=True):
            yield route[0], route[1], route[2], weight

    def weights(self, layer_idx: int):
        if self.stage is not None:
            return self.stage.buffers()
        return tuple(self.hub.get(f"L{layer_idx}.{n}") for n in ("gate_proj", "up_proj", "down_proj"))

    def grads(self, layer_idx: int):
        if self.stage is not None:
            return self.stage.buffers()
        return tuple(self.hub.get(f"L{layer_idx}.grad_{n}") for n in ("gate_proj", "up_proj", "down_proj"))

    def supply(self, intermediate: int, hidden: int) -> ExpertWeightSupply:
        if self._supply is None:
            self._supply = ExpertWeightSupply(self.device, intermediate, hidden)
        return self._supply

    # ---------------------------------------------------------------- plan
    def cpu_rows(self, layer_idx: int) -> int | None:
        for st in reversed(self.stats):
            if st["layer"] == layer_idx:
                return st["rows"] - st["gpu_rows"]
        return None

    def make_plan(self, layer_idx: int, total_qlen: int, num_experts: int, backend=None) -> torch.Tensor:
        """Rank 0: compute + publish the plan; return masked expert ids for the CPU."""
        ids = self.route_ids()[:total_qlen]
        valid = (ids >= 0) & (ids < num_experts)
        counts = torch.bincount(ids[valid], minlength=num_experts)
        if self.model is None:
            if self.stage is None:
                gate = self.hub.get(f"L{layer_idx}.gate_proj")
                hidden, intermediate = gate.shape[2], gate.shape[1]
            else:
                hidden, intermediate = backend.hidden_size, backend.moe_intermediate_size
            self.model = CostModel.from_env(hidden=int(hidden), intermediate=int(intermediate))
        plan = plan_layer(counts, self.num_gpus, model=self.model, fixed_topk=_fixed_topk(layer_idx))
        self.plan(layer_idx, num_experts).copy_(plan)
        if self.stage is not None:
            experts = self.selected(layer_idx)
            start = time.perf_counter() if expert_timing.enabled() else None
            self.stage.load(backend, experts)
            if start is not None:
                expert_timing.record(self.rank, kind="packed_load", layer=layer_idx, experts=len(experts),
                                     seconds=time.perf_counter() - start, total_qlen=total_qlen,
                                     counts=counts.tolist(), owners=plan.tolist())
        self.partial("out", 0)  # publish all partial slabs before peers need them
        on_gpu = torch.zeros(num_experts + 1, dtype=torch.bool)
        on_gpu[:num_experts] = plan >= 0
        safe = torch.where(valid, ids, torch.full_like(ids, num_experts))
        masked = torch.where(on_gpu[safe], torch.full_like(ids, num_experts), ids)
        cpu_counts = counts.clone()
        cpu_counts[plan >= 0] = 0
        self._cpu_active[layer_idx] = set(torch.nonzero(cpu_counts).flatten().tolist())
        self.stats.append(
            {
                "layer": layer_idx,
                "gpu_experts": int((plan >= 0).sum()),
                "gpu_rows": int(counts[plan >= 0].sum()),
                "rows": int(counts.sum()),
            }
        )
        return masked

    def gpus_with_work(self, layer_idx: int, num_experts: int) -> list[int]:
        plan = self.plan(layer_idx, num_experts)
        return sorted({int(g) for g in plan.tolist() if g >= 0})

    # ----------------------------------------------------------- row index
    def _routes(self, layer_idx: int, total_qlen: int, num_experts: int):
        """This GPU's routes grouped by expert: [(e, token_idx, slot_idx)]."""
        ids = HubIO.read_rows(self.route_ids(), 0, total_qlen, self.device)
        return self._group_routes(layer_idx, num_experts, ids, lambda owner: owner == self.rank), ids

    def _group_routes(self, layer_idx: int, num_experts: int, ids: torch.Tensor, wanted):
        """Routes in ``ids`` whose expert's owner is ``wanted``, by expert, token indices ascending."""
        plan_dev = self.plan(layer_idx, num_experts).to(self.device, dtype=torch.int64)
        k = ids.shape[1]
        flat = ids.reshape(-1)
        valid = (flat >= 0) & (flat < num_experts)
        owner = torch.full_like(flat, CPU, dtype=torch.int64)
        owner[valid] = plan_dev[flat[valid]]
        sel = torch.nonzero(wanted(owner)).flatten()
        if sel.numel() == 0:
            return []
        e_of = flat[sel]
        order = torch.argsort(e_of, stable=True)
        sel, e_of = sel[order], e_of[order]
        experts, counts = torch.unique_consecutive(e_of, return_counts=True)
        out = []
        start = 0
        for e, c in zip(experts.tolist(), counts.tolist()):
            idx = sel[start : start + c]
            out.append((e, idx // k, idx % k))
            start += c
        return out

    # ------------------------------------------------------------- forward
    def forward(self, layer_idx: int, total_qlen: int, num_experts: int) -> None:
        """Compute this GPU's experts for all rows; publish dense partial output."""
        routes, _ = self._routes(layer_idx, total_qlen, num_experts)
        out_slab = self.partial("out", self.rank)
        if not routes:
            return 0, 0
        x_all = HubIO.read_rows(self.io.io("input"), 0, total_qlen, self.device)
        w_all = HubIO.read_rows(self.io.io("weights"), 0, total_qlen, self.device)
        acc = torch.zeros(total_qlen, x_all.shape[1], device=self.device, dtype=torch.float32)
        for _, tok, slot, w in self._stream(layer_idx, routes):
            y = expert_forward(x_all[tok], w)
            acc.index_add_(0, tok, y.float() * w_all[tok, slot].float().unsqueeze(-1))
        HubIO.write_rows(out_slab, acc.to(out_slab.dtype), 0)
        return len(routes), sum(int(r[1].numel()) for r in routes)

    def forward_own_rows(self, layer_idx: int, num_experts: int, x: torch.Tensor, ids: torch.Tensor, weights: torch.Tensor):
        """Compute every GPU expert for this rank's rows only; combine_rows() adds the result.

        Moves one layer of expert weights per GPU, whatever the sequence length and rank count.
        """
        routes = self._group_routes(layer_idx, num_experts, ids, lambda owner: owner != CPU)
        acc = torch.zeros(x.shape, device=self.device, dtype=torch.float32)
        for _, tok, slot, w in self._stream(layer_idx, routes):
            y = expert_forward(x[tok], w)
            acc.index_add_(0, tok, y.float() * weights[tok, slot].float().unsqueeze(-1))
        self._own_out = acc
        return len(routes), sum(int(r[1].numel()) for r in routes)

    # ------------------------------------------------------------ backward
    def backward(self, layer_idx: int, total_qlen: int, num_experts: int, dw_scale: float) -> None:
        """Replay + VJP for this GPU's experts; publish dx / da partials, keep dW."""
        routes, _ = self._routes(layer_idx, total_qlen, num_experts)
        self._pending_dw[layer_idx] = []
        if not routes:
            return 0, 0
        if token_window():
            return self._backward_windows(layer_idx, total_qlen, routes, dw_scale)
        x_all = HubIO.read_rows(self.io.io("input"), 0, total_qlen, self.device)
        w_all = HubIO.read_rows(self.io.io("weights"), 0, total_qlen, self.device)
        gy_all = HubIO.read_rows(self.io.io("grad_output"), 0, total_qlen, self.device)
        dx_acc = torch.zeros(total_qlen, x_all.shape[1], device=self.device, dtype=torch.float32)
        da_acc = torch.zeros(total_qlen, w_all.shape[1], device=self.device, dtype=torch.float32)
        for e, tok, slot, w in self._stream(layer_idx, routes):
            dx, da, dw = expert_backward(x_all[tok], w_all[tok, slot], gy_all[tok], w, dw_scale=dw_scale)
            dx_acc.index_add_(0, tok, dx.float())
            da_acc[tok, slot] = da
            self._pending_dw[layer_idx].append((e, dw))
        HubIO.write_rows(self.partial("dx", self.rank), dx_acc.to(torch.bfloat16), 0)
        HubIO.write_rows(self.partial("da", self.rank), da_acc, 0)
        return len(routes), sum(int(r[1].numel()) for r in routes)

    def _backward_windows(self, layer_idx: int, total_qlen: int, routes, dw_scale: float):
        """backward() with this GPU's expert weights resident and all ranks' rows read in windows."""
        size = token_window()
        starts = list(range(0, total_qlen, size))
        edges = torch.tensor([*starts, total_qlen], device=self.device)
        # Token indices ascend within an expert, so each window is one slice of its routes.
        cuts = torch.stack([torch.searchsorted(tok, edges) for _, tok, _ in routes]).tolist()
        experts = []
        for e, tok, slot, w in self._stream(layer_idx, routes):
            w = ExpertWeights(w.gate.clone(), w.up.clone(), w.down.clone())
            experts.append((e, tok, slot, w, [torch.zeros_like(v, dtype=torch.float32) for v in (w.gate, w.up, w.down)]))
        w_all = HubIO.read_rows(self.io.io("weights"), 0, total_qlen, self.device)
        da_acc = torch.zeros(total_qlen, w_all.shape[1], device=self.device, dtype=torch.float32)

        def compute(i, start, x, gy):
            dx_acc = torch.zeros(x.shape, device=self.device, dtype=torch.float32)
            for (_, tok, slot, w, dw_sum), cut in zip(experts, cuts, strict=True):
                t, j = tok[cut[i] : cut[i + 1]], slot[cut[i] : cut[i + 1]]
                if not t.numel():
                    continue
                dx, da, dw = expert_backward(x[t - start], w_all[t, j], gy[t - start], w, dw_scale=dw_scale)
                dx_acc.index_add_(0, t - start, dx.float())
                da_acc[t, j] = da
                for total, part in zip(dw_sum, (dw.gate, dw.up, dw.down), strict=True):
                    total.add_(part)
            return dx_acc

        if len(starts) > 1 and os.environ.get("KT_GPU_EXPERTS_BACKWARD_OVERLAP") == "1" and packed_hot_enabled():
            self._overlap_window_io(starts, size, total_qlen, compute)
        else:
            for i, start in enumerate(starts):
                rows = min(size, total_qlen - start)
                x = HubIO.read_rows(self.io.io("input"), start, rows, self.device)
                gy = HubIO.read_rows(self.io.io("grad_output"), start, rows, self.device)
                dx_acc = compute(i, start, x, gy)
                HubIO.write_rows(self.partial("dx", self.rank), dx_acc.to(torch.bfloat16), start)
                del dx_acc
        HubIO.write_rows(self.partial("da", self.rank), da_acc, 0)
        self._pending_dw[layer_idx] = [(e, ExpertWeights(*(v.to(torch.bfloat16) for v in dw))) for e, *_, dw in experts]
        return len(routes), sum(int(r[1].numel()) for r in routes)

    def _overlap_window_io(self, starts, size, total_qlen, compute):
        """Pipeline shared-host input, VJP and dx. Host partials must be ready on return."""
        main = torch.cuda.current_stream(self.device)
        if self._window_streams is None:
            self._window_streams = (torch.cuda.Stream(device=self.device), torch.cuda.Stream(device=self.device))
        upload, download = self._window_streams
        inputs, grads = self.io.io("input"), self.io.io("grad_output")
        partial = self.partial("dx", self.rank)

        # Allocate on the compute stream. Two slots bound live buffers even if
        # Python enqueues the entire layer before the first DMA completes.
        def buffers(src):
            return torch.empty((2, size, *src.shape[1:]), dtype=src.dtype, device=self.device)

        x, gy, dx = buffers(inputs), buffers(grads), buffers(partial)
        ready = [torch.cuda.Event() for _ in range(2)]
        consumed = [torch.cuda.Event() for _ in range(2)]
        written = [torch.cuda.Event() for _ in range(2)]
        upload.wait_stream(main)  # respect prior use of recycled allocation blocks

        def prefetch(i):
            slot = i % 2
            start = starts[i]
            rows = min(size, total_qlen - start)
            with torch.cuda.stream(upload):
                if i >= 2:
                    upload.wait_event(consumed[slot])
                x[slot, :rows].copy_(inputs[start : start + rows], non_blocking=True)
                gy[slot, :rows].copy_(grads[start : start + rows], non_blocking=True)
                ready[slot].record(upload)

        try:
            prefetch(0)
            for i, start in enumerate(starts):
                slot = i % 2
                rows = min(size, total_qlen - start)
                if i + 1 < len(starts):
                    prefetch(i + 1)
                main.wait_event(ready[slot])
                acc = compute(i, start, x[slot, :rows], gy[slot, :rows])
                consumed[slot].record(main)
                if i >= 2:
                    main.wait_event(written[slot])
                dx[slot, :rows].copy_(acc)
                del acc
                download.wait_stream(main)
                with torch.cuda.stream(download):
                    partial[start : start + rows].copy_(dx[slot, :rows], non_blocking=True)
                    written[slot].record(download)
        finally:
            # Also drain queued copies on exceptions before the hub can signal
            # peers, recycle host storage, or release the device buffers.
            try:
                upload.synchronize()
            finally:
                download.synchronize()

    def flush_dw(self, layer_idx: int) -> None:
        """Copy pending dW into the authoritative CPU gradients (after CPU backward)."""
        pending = self._pending_dw.pop(layer_idx, [])
        if not pending:
            return
        g_gate, g_up, g_down = self.grads(layer_idx)
        slots = self._slots(layer_idx, [e for e, _ in pending])
        for e, (_, dw) in zip(slots, pending, strict=True):
            g_gate[e].copy_(dw.gate, non_blocking=True)
            g_up[e].copy_(dw.up, non_blocking=True)
            g_down[e].copy_(dw.down, non_blocking=True)
        torch.cuda.current_stream(self.device).synchronize()

    def clear_stale_gpu_grads(self, layer_idx: int, num_experts: int) -> None:
        """Rank 0: zero grads of experts GPU-written last window and inactive now.

        C++ only tracks CPU-active experts for its lazy clearing, so stale
        GPU-written slices are retired here (after the CPU backward finished).
        """
        cpu_active = self._cpu_active.get(layer_idx, set())
        plan = self.plan(layer_idx, num_experts).tolist()
        gpu_now = {e for e, g in enumerate(plan) if g >= 0}
        stale = self._prev_gpu_experts.get(layer_idx, set()) - gpu_now - cpu_active
        if stale:
            for t in self.grads(layer_idx):
                for e in stale:
                    t[e].zero_()
        self._prev_gpu_experts[layer_idx] = gpu_now

    # ------------------------------------------------------------- combine
    def combine_rows(self, base: torch.Tensor, kind: str, gpus: list[int], offset: int, qlen: int) -> torch.Tensor:
        """base (this rank's CPU rows, on device) + GPU partials of ``gpus`` for the same rows."""
        if kind == "out" and self._own_out is not None:
            own, self._own_out = self._own_out, None
            return own.add_(base).to(base.dtype)
        if not gpus:
            return base
        acc = base.float()
        for g in gpus:
            slab = self.partial(kind, g)
            acc = acc + HubIO.read_rows(slab, offset, qlen, self.device).float()
        return acc.to(base.dtype)


_OFFLOAD: GpuOffload | None = None


def get_gpu_offload(hub_io: HubIO, device: torch.device, num_gpus: int) -> GpuOffload:
    global _OFFLOAD
    if _OFFLOAD is None:
        _OFFLOAD = GpuOffload(hub_io, device, num_gpus)
    return _OFFLOAD
