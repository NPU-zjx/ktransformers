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
