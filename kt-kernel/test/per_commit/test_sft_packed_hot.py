"""Verify the packed hot path against the native AMX packer, including GAS and window reset."""
from types import SimpleNamespace

import pytest
import torch

from kt_kernel.sft.packed_hot import PackedExpertStage
from test_sft_packed_full_weight import _make_cpu, _make_moe


class FakeHub:
    def __init__(self):
        self._tensors = {}

    def allocate(self, name, shape, dtype):
        self._tensors[name] = torch.empty(shape, dtype=dtype)

    def get(self, name):
        return self._tensors[name]


def test_recompute_joins_repack_before_native_unpack(monkeypatch):
    monkeypatch.setenv("KT_PACKED_HOT_IMPL", "native")
    events = []

    def unpack(src, dst, name, experts, pack):
        assert not pack
        events.append(name)

    backend = SimpleNamespace(
        layer_idx=43, hidden_size=32, moe_intermediate_size=32, threadpool_count=1, num_experts=2,
        moe=SimpleNamespace(transform_selected_experts=unpack), is_packed_full_weight=True,
        _physical_to_logical_map_cpu=torch.arange(2),
        _wait_for_pending_backward_repack=lambda: events.append("joined"),
    )
    for name in ("gate", "up", "down"):
        setattr(backend, name + "_proj_buf", torch.empty(2 * 32 * 32, dtype=torch.bfloat16))
    stage = PackedExpertStage(FakeHub(), 2)
    stage.load(backend, [])
    assert events == []
    stage.load(backend, [1])
    assert events == ["joined", "gate", "up", "down"]

    def failed_repack():
        raise RuntimeError("repack failed")

    events.clear()
    backend._wait_for_pending_backward_repack = failed_repack
    with pytest.raises(RuntimeError, match="repack failed"):
        stage.load(backend, [0])
    assert events == []


@pytest.mark.parametrize("h,i", [(128, 96), (2048, 768), (1856, 288)])
@pytest.mark.parametrize("mode", ["python", "native"])
def test_packed_hot_expert_native_layout_and_gas(h, i, mode, monkeypatch):
    monkeypatch.setenv("KT_PACKED_HOT_IMPL", mode)
    torch.manual_seed(301)
    cpu = _make_cpu(1, 4)
    count = 4
    ids = torch.arange(count)
    moe = _make_moe(cpu, E=count, H=h, I=i, top_k=2, max_len=16, packed=True, p2l_map=ids, load=False)
    backend = SimpleNamespace(
        layer_idx=3, hidden_size=h, moe_intermediate_size=i, threadpool_count=1, num_experts=count,
        moe=moe, is_packed_full_weight=True, _physical_to_logical_map_cpu=ids,
        _wait_for_pending_backward_repack=lambda: None,
    )
    stage = PackedExpertStage(FakeHub(), 2)
    names = ["gate", "up", "down"]
    shapes = [(i, h), (i, h), (h, i)]
    weights = []
    grads = []
    expected = []

    def pack(x, name):
        result = torch.empty_like(x).flatten()
        moe.pack_pool_buffer(x.data_ptr(), result.data_ptr(), name, 0)
        return result

    for name, shape in zip(names, shapes):
        x = torch.randn(count, *shape, dtype=torch.bfloat16)
        weights.append(x)
        setattr(backend, name + "_proj_buf", pack(x, name))
        grads.append(torch.zeros(x.numel(), dtype=x.dtype))
        setattr(backend, "grad_" + name + "_proj_buf", grads[-1])
        expected.append(torch.zeros_like(x))

    # CPU->GPU, GPU->CPU, GPU->GPU, GPU->inactive and a new window.
    if mode == "native":
        for invalid in ([1, 1], [-1], [2, 0], [4]):
            with pytest.raises(ValueError):
                moe.transform_selected_experts(weights[0].data_ptr(), grads[0].data_ptr(), "gate", invalid, False)
    cpu_window = set()
    for hot, active, accumulate in [([0, 1], {2}, False), ([1, 2], {0}, True),
                                     ([3], {1}, False), ([], {2}, True), ([], set(), False),
                                     ([0, 3], {2}, False), ([0, 3], {2}, True), ([], {0, 3}, False)]:
        stage.load(backend, hot)
        for row, x, ref, grad, name in zip(stage.buffers(), weights, expected, grads, names):
            if not accumulate:
                ref.zero_()
                for e in cpu_window:
                    grad.view(count, -1)[e].zero_()
            for slot, expert in enumerate(hot):
                assert torch.equal(row[slot].view(torch.int16), x[expert].view(torch.int16))
                row[slot].normal_()
                ref[expert].add_(row[slot])
            for e in active:
                if accumulate:
                    ref[e].add_(1)
                    grad.view(count, -1)[e].add_(1)
                else:
                    ref[e].fill_(1)
                    grad.view(count, -1)[e].fill_(1)
        cpu_window = cpu_window | active if accumulate else active
        stage.merge(backend, hot, active, accumulate=accumulate)
        for ref, grad, name in zip(expected, grads, names):
            assert torch.equal(pack(ref, name).view(torch.int16), grad.view(torch.int16))
    assert len(stage.hub._tensors) == 3
    with pytest.raises(RuntimeError, match="two gradient writers"):
        stage.merge(backend, [1], {1}, accumulate=True)
    with pytest.raises(ValueError, match="selection"):
        stage.load(backend, [0, 1, 2])
    backend._physical_to_logical_map_cpu = ids.flip(0)
    with pytest.raises(ValueError, match="identity"):
        stage.load(backend, [0])
