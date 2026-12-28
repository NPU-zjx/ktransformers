# SPDX-License-Identifier: Apache-2.0
"""CUDA tests for kt_kernel.sft.gpu_experts against an FP64 autograd reference (one GPU)."""

import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, suite="stage-a-test-1")

from kt_kernel.sft.gpu_experts import ExpertWeights, ExpertWeightSupply, expert_backward, expert_forward
from kt_kernel.sft.gpu_offload import GpuOffload


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def reference(x, a, gy, w):
    x = x.double().requires_grad_()
    wg, wu, wd = (t.double().requires_grad_() for t in (w.gate, w.up, w.down))
    a = a.double().requires_grad_()
    y = (F.silu(x @ wg.t()) * (x @ wu.t())) @ wd.t()
    out = a.unsqueeze(-1) * y
    out.backward(gy.double())
    return y.detach(), x.grad, a.grad, wg.grad, wu.grad, wd.grad


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_expert_math_and_weight_supply():
    torch.manual_seed(0)
    dev = torch.device("cuda")
    H, I = 512, 256
    failures = []
    for M in (1, 7, 64, 333):
        x = torch.randn(M, H, device=dev).bfloat16()
        a = torch.rand(M, device=dev)
        gy = (torch.randn(M, H, device=dev) * 0.1).bfloat16()
        w = ExpertWeights(
            gate=(torch.randn(I, H, device=dev) / H**0.5).bfloat16(),
            up=(torch.randn(I, H, device=dev) / H**0.5).bfloat16(),
            down=(torch.randn(H, I, device=dev) / I**0.5).bfloat16(),
        )
        y_ref, dx_ref, da_ref, dwg_ref, dwu_ref, dwd_ref = reference(x, a, gy, w)
        y = expert_forward(x, w)
        dx, da, dw = expert_backward(x, a, gy, w, dw_scale=0.125)
        errs = {
            "y": rel(y, y_ref),
            "dx": rel(dx, dx_ref),
            "da": rel(da, da_ref),
            "dW_gate": rel(dw.gate, 0.125 * dwg_ref),
            "dW_up": rel(dw.up, 0.125 * dwu_ref),
            "dW_down": rel(dw.down, 0.125 * dwd_ref),
        }
        # BF16 storage of inputs/intermediates: expect ~1e-2 relative L2 at most.
        failures += [f"M={M} {k}={v:.3e}" for k, v in errs.items() if v > 2e-2]

    # supply pipeline: copies arrive intact and in order
    E = 5
    cpu = [torch.randn(E, I, H).bfloat16().pin_memory() for _ in range(2)] + [
        torch.randn(E, H, I).bfloat16().pin_memory()
    ]
    sup = ExpertWeightSupply(dev, I, H)
    order = [3, 0, 4, 1]
    for e, s in sup.iterate(order, *cpu):
        if not (
            torch.equal(s.gate.cpu(), cpu[0][e])
            and torch.equal(s.up.cpu(), cpu[1][e])
            and torch.equal(s.down.cpu(), cpu[2][e])
        ):
            failures.append(f"supply mismatch expert {e}")
    assert not failures, failures


class FakeIO:
    """One process stands in for all ranks: plain pinned buffers instead of the shared-memory hub."""

    def __init__(self, tensors):
        self.tensors, self.rank, self.hub = tensors, 0, None

    def io(self, name):
        return self.tensors[name]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("window", (37, 64, 1000))
def test_token_window_matches_whole_layer(window, monkeypatch):
    """Two ranks, 96 rows each, 6 experts: 0-3 on GPUs, 4 on CPU, 5 on a GPU without any row."""
    torch.manual_seed(0)
    dev, bf16 = torch.device("cuda"), torch.bfloat16
    ranks, rows, k, E, H, I = 2, 96, 3, 6, 512, 256
    total = ranks * rows
    pinned = {
        "input": torch.randn(total, H).to(bf16),
        "grad_output": (torch.randn(total, H) * 0.1).to(bf16),
        "weights": torch.rand(total, k),
        "route.ids": torch.stack([torch.randperm(5)[:k] for _ in range(total)]),
    }
    pinned["route.ids"][5, 1] = E  # a masked route
    pinned["route.ids"][100:, 0] = 0  # expert 0 is hot, also twice in some rows
    pinned = {name: t.pin_memory() for name, t in pinned.items()}
    layer_weights = [(torch.randn(E, *s) / H**0.5).to(bf16).pin_memory() for s in ((I, H), (I, H), (H, I))]
    owners = torch.tensor([0, 1, 1, 0, -1, 1], dtype=torch.int32)

    def worker(rank):
        monkeypatch.delenv("KT_PACKED_GPU_EXPERTS", raising=False)
        offload = GpuOffload(FakeIO(pinned), dev, ranks)
        offload.rank = rank
        slabs = {"out": torch.zeros(total, H, dtype=bf16), "dx": torch.zeros(total, H, dtype=bf16), "da": torch.zeros(total, k)}
        monkeypatch.setattr(offload, "partial", lambda kind, r, like=None: slabs[kind])
        monkeypatch.setattr(offload, "route_ids", lambda: pinned["route.ids"])
        monkeypatch.setattr(offload, "plan", lambda layer, n: owners)
        monkeypatch.setattr(offload, "weights", lambda layer: layer_weights)
        return offload, slabs

    def backward(size):
        monkeypatch.setenv("KT_GPU_EXPERTS_TOKEN_WINDOW", str(size))
        result = []
        for rank in range(ranks):
            offload, slabs = worker(rank)
            counts = offload.backward(0, total, E, 0.125)
            dw = {e: torch.cat([t.flatten() for t in (w.gate, w.up, w.down)]).cpu() for e, w in offload._pending_dw[0]}
            result.append((counts, slabs["dx"], slabs["da"], dw))
        return result

    out = torch.zeros(total, H)
    monkeypatch.setenv("KT_GPU_EXPERTS_TOKEN_WINDOW", "0")
    routed = 0
    for rank in range(ranks):
        offload, slabs = worker(rank)
        routed += offload.forward(0, total, E)[1]
        out += slabs["out"].float()
    own_routed = 0
    for rank in range(ranks):
        offload, _ = worker(rank)
        mine = slice(rank * rows, (rank + 1) * rows)
        own_routed += offload.forward_own_rows(0, E, *(pinned[n][mine].to(dev) for n in ("input", "route.ids", "weights")))[1]
        cpu_rows = torch.ones(rows, H, device=dev, dtype=bf16)
        combined = offload.combine_rows(cpu_rows, "out", [0, 1], mine.start, rows)
        assert rel(combined.cpu().float() - 1, out[mine]) < 2e-2
        assert offload._own_out is None  # the next layer must not see it
    assert own_routed == routed

    for (counts, dx, da, dw), (counts_w, dx_w, da_w, dw_w) in zip(backward(0), backward(window), strict=True):
        assert counts == counts_w and dw.keys() == dw_w.keys()
        assert rel(dx_w, dx) < 2e-2 and rel(da_w, da) < 2e-2
        assert all(rel(dw_w[e], dw[e]) < 2e-2 for e in dw)
        if window >= total:  # one window is the whole layer
            assert torch.equal(dx, dx_w) and torch.equal(da, da_w) and all(torch.equal(dw[e], dw_w[e]) for e in dw)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
