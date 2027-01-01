import pytest

from ktrl.configs.fields import uniform_placement
from ktrl.workers.engine.fsdp.config import plan_actor


def test_actor_hot_experts_are_ephemeral():
    p = uniform_placement(128, 0)
    base = {"kt_full_weight_storage": "packed", "world_size": 8}
    default = plan_actor(base, p)
    assert plan_actor(dict(base, hot_experts_per_layer=0), p) == default
    result = plan_actor(dict(base, hot_experts_per_layer=16), p)
    assert result.pop("hot_experts_per_layer") == 16
    assert result == default
    assert result["kt_config"]["kt_num_gpu_experts"] == 0
    assert result["kt_config"]["kt_activation_policy"] == dict(gpu="recompute", cpu="recompute")


def test_automatic_hot_expert_budget():
    base = {"kt_full_weight_storage": "packed", "world_size": 8, "hot_experts_per_layer": "auto"}
    plan = plan_actor(base, uniform_placement(128, 0))
    assert plan["hot_experts_per_layer"] == "auto"
    assert plan["expert_placement"]["routed_experts_per_moe_layer"] == 128
    for args in ({"kt_full_weight_storage": "legacy"}, {"activation_recompute": {"gpu": False}}):
        with pytest.raises(ValueError):
            plan_actor({**base, **args}, uniform_placement(128, 0))


def test_actor_hot_experts_auto_and_fixed(monkeypatch):
    import os
    from unittest.mock import patch

    pytest.importorskip("kt_kernel")
    from kt_kernel.sft.gpu_offload import _fixed_topk
    from ktrl.workers.engine.fsdp.hot_experts import configure_hot_experts

    for key in ("KT_GPU_EXPERTS_TOPK", "KT_PACKED_GPU_EXPERTS_CAPACITY", "KT_GPU_EXPERTS_LAYERS",
                "KT_PACKED_GPU_EXPERTS", "KT_SHM_HUB", "KT_GPU_EXPERTS"):
        monkeypatch.delenv(key, raising=False)
    actor = dict(world_size=8, hot_experts_per_layer="auto", expert_placement={"routed_experts_per_moe_layer": 128})
    with patch.dict(os.environ, WORLD_SIZE="8", LOCAL_WORLD_SIZE="8"):
        configure_hot_experts(actor)
        assert _fixed_topk(0) is None and os.environ["KT_PACKED_GPU_EXPERTS_CAPACITY"] == "128"
        with pytest.raises(ValueError):
            configure_hot_experts(dict(actor, hot_experts_per_layer=32))
        del os.environ["KT_PACKED_GPU_EXPERTS_CAPACITY"]
        configure_hot_experts(dict(actor, hot_experts_per_layer=32))
        assert _fixed_topk(0) == 32
        with pytest.raises(ValueError):
            configure_hot_experts(actor)


@pytest.mark.parametrize("hot", [16, "auto"])
def test_backward_overlap(hot):
    import os

    p = uniform_placement(128, 0)
    base = dict(kt_full_weight_storage="packed", world_size=8, hot_experts_per_layer=hot)
    with pytest.raises(ValueError, match="hot_expert_token_window"):
        plan_actor(dict(base, hot_expert_backward_overlap=True), p)
    base["hot_expert_token_window"] = 20480
    default = plan_actor(base, p)
    assert plan_actor(dict(base, hot_expert_backward_overlap=False), p) == default
    enabled = plan_actor(dict(base, hot_expert_backward_overlap=True), p)
    assert enabled == {**default, "hot_expert_backward_overlap": True}
    for invalid in (1, None, "true"):
        with pytest.raises(ValueError, match="boolean"):
            plan_actor(dict(base, hot_expert_backward_overlap=invalid), p)

    pytest.importorskip("kt_kernel")
    from ktrl.workers.engine.fsdp.hot_experts import configure_hot_experts
    from unittest.mock import patch

    with patch.dict(os.environ, WORLD_SIZE="8", LOCAL_WORLD_SIZE="8"):
        for key in list(os.environ):
            if key.startswith(("KT_GPU_EXPERTS", "KT_PACKED_GPU_EXPERTS", "KT_SHM_HUB")):
                del os.environ[key]
        configure_hot_experts(enabled)
        assert os.environ["KT_GPU_EXPERTS_BACKWARD_OVERLAP"] == "1"
        with pytest.raises(ValueError, match="KT_GPU_EXPERTS_BACKWARD_OVERLAP"):
            configure_hot_experts(default)


def test_window_overlap_cuda(monkeypatch):
    """Compare same-window products and exercise a failed pipeline on a non-default stream."""
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    pytest.importorskip("kt_kernel")
    from kt_kernel.sft import gpu_offload as go

    monkeypatch.setenv("KT_PACKED_GPU_EXPERTS", "1")
    monkeypatch.setenv("KT_GPU_EXPERTS_TOPK", "2")
    monkeypatch.setenv("KT_GPU_EXPERTS_TOKEN_WINDOW", "32")
    monkeypatch.delenv("KT_GPU_EXPERTS_BACKWARD_OVERLAP", raising=False)
    n, h, m = 161, 256, 128
    gen = torch.Generator().manual_seed(19)

    def bf(*shape):
        return (torch.randn(*shape, generator=gen) * 0.1).bfloat16().pin_memory()

    cpu = dict(input=bf(n, h), grad_output=bf(n, h), weights=torch.rand(n, 1, generator=gen).pin_memory())
    ids = (torch.arange(n) % 3).view(-1, 1).pin_memory()
    ids[32:64] = 1  # no GPU hits in the second window
    weights = (bf(2, m, h), bf(2, m, h), bf(2, h, m))
    target = dict(dx=bf(n, h), da=torch.empty(n, 1, pin_memory=True))
    worker = go.GpuOffload(SimpleNamespace(rank=0, hub=None, io=cpu.__getitem__), torch.device("cuda"), 2)
    monkeypatch.setattr(worker, "plan", lambda layer, count: torch.tensor([0, -1, 0]))
    monkeypatch.setattr(worker, "route_ids", lambda: ids)
    monkeypatch.setattr(worker, "weights", lambda layer: weights)
    monkeypatch.setattr(worker, "partial", lambda kind, rank: target[kind])

    def products():
        for value in target.values():
            value.fill_(float("nan"))
        worker.backward(0, n, 3, 0.125)
        # Read the CPU destinations immediately, before synchronizing on dW.
        values = [t.clone() for t in target.values()]
        for _, w in worker._pending_dw.pop(0):
            values.extend(v.cpu() for v in (w.gate, w.up, w.down))
        return values

    with torch.cuda.stream(torch.cuda.Stream()):
        expected = products()
        assert worker._window_streams is None
        monkeypatch.setenv("KT_GPU_EXPERTS_BACKWARD_OVERLAP", "1")
        with monkeypatch.context() as patch:
            def fail(*args, **kwargs):
                raise RuntimeError("injected VJP failure")

            patch.setattr(go, "expert_backward", fail)
            with pytest.raises(RuntimeError, match="injected VJP failure"):
                products()
            assert all(s.query() for s in worker._window_streams)
        for _ in range(2):
            actual = products()
            assert all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True))


def test_token_window(monkeypatch):
    import os
    from unittest.mock import patch

    p = uniform_placement(128, 0)
    base = {"kt_full_weight_storage": "packed", "world_size": 8, "hot_experts_per_layer": 16}
    default = plan_actor(base, p)
    assert plan_actor(dict(base, hot_expert_token_window=0), p) == default
    plan = plan_actor(dict(base, hot_expert_token_window=10240), p)
    assert plan == {**default, "hot_expert_token_window": 10240}
    with pytest.raises(ValueError):
        plan_actor(dict(base, hot_experts_per_layer=0, hot_expert_token_window=10240), p)

    pytest.importorskip("kt_kernel")
    from kt_kernel.sft.gpu_offload import token_window
    from ktrl.workers.engine.fsdp.hot_experts import configure_hot_experts
    with patch.dict(os.environ, WORLD_SIZE="8", LOCAL_WORLD_SIZE="8"):
        for key in list(os.environ):
            if key.startswith(("KT_GPU_EXPERTS", "KT_PACKED_GPU_EXPERTS", "KT_SHM_HUB")):
                del os.environ[key]
        assert token_window() == 0
        configure_hot_experts(plan)
        assert token_window() == 10240
        with pytest.raises(ValueError):
            configure_hot_experts(default)


@pytest.mark.parametrize("invalid", [
    {"hot_experts_per_layer": v} for v in (True, -1, 129, "16", None)
] + [
    {"hot_expert_token_window": v} for v in (True, -1, "10240", None)
] + [
    {"kt_full_weight_storage": "legacy"}, {"world_size": 1}, {"kt_threadpool_count": 2},
    {"activation_recompute": {"cpu_expert": False}},
])
def test_actor_hot_expert_invalid(invalid):
    base = {"kt_full_weight_storage": "packed", "world_size": 8, "hot_experts_per_layer": 8}
    with pytest.raises(ValueError):
        plan_actor({**base, **invalid}, uniform_placement(128, 0))


def test_zero_hot_control(monkeypatch):
    import os

    p = uniform_placement(128, 0)
    base = dict(kt_full_weight_storage="packed", world_size=8, hot_experts_per_layer=0)
    control = dict(base, hot_expert_control=True)
    actor = plan_actor(control, p)
    assert actor.pop("hot_expert_control") is True and actor == plan_actor(base, p)
    for kw in (dict(hot_experts_per_layer=1), dict(hot_experts_per_layer="auto"),
               dict(hot_expert_control=1), dict(world_size=1), dict(kt_full_weight_storage="legacy")):
        with pytest.raises(ValueError):
            plan_actor({**control, **kw}, p)

    pytest.importorskip("kt_kernel")
    from ktrl.workers.engine.fsdp.hot_experts import configure_hot_experts
    from unittest.mock import patch
    with patch.dict(os.environ, WORLD_SIZE="8", LOCAL_WORLD_SIZE="8"):
        for key in list(os.environ):
            if key.startswith(("KT_GPU_EXPERTS", "KT_PACKED_GPU_EXPERTS", "KT_SHM_HUB")):
                del os.environ[key]
        configure_hot_experts(plan_actor(base, p))
        assert "KT_SHM_HUB" not in os.environ
        configure_hot_experts(plan_actor(control, p))
        assert os.environ["KT_GPU_EXPERTS_TOPK"] == "0"
        assert os.environ["KT_SHM_HUB"] == os.environ["KT_PACKED_GPU_EXPERTS"] == "1"
