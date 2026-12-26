"""L0 unit and fault-injection tests for P0 (mmap packed slab) and P1 (BF16 compute retirement & handshake)."""
import copy
import json
import os
import socket
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

import torch
import torch.nn as nn
from torch.multiprocessing.reductions import StorageWeakRef

from ktrl.workers.engine.fsdp.optim.master_adamw import MasterAdamW, assert_compute_copy
from ktrl.trainer.controller.publication import release_actor_compute
from ktrl.workers.engine.fsdp.actor.bounded_model_save import save_bounded_model
from ktrl.workers.engine.fsdp.config import plan_actor


class _FakeCPUInfer:
    def __init__(self):
        self.backend_ = object()
        self.sync_calls = 0

    def submit(self, task):
        if callable(task):
            task()

    def sync(self):
        self.sync_calls += 1


class _FakeNativeConfig:
    def __init__(self, *, has_allocator_mode=True):
        self.gate_proj = 0
        self.up_proj = 0
        self.down_proj = 0
        self.share_backward_bb = True
        if has_allocator_mode:
            self.packed_weight_allocator_mode = 0


class _FakeNativeMoE:
    _gen_counter = 0

    def __init__(self, config, *, mode_override=None, expose_stats=True, freeze_generation=False):
        self.config = config
        self._mode_override = mode_override
        self._expose_stats = expose_stats
        if freeze_generation:
            self._gen = 1
        else:
            _FakeNativeMoE._gen_counter += 1
            self._gen = _FakeNativeMoE._gen_counter
        self.invalidated = 0
        self.repack_submitted = 0
        self.repack_waited = 0

    def load_weights_task(self):
        return lambda: None

    def invalidate_optimizer_grad_outputs(self):
        self.invalidated += 1

    def submit_backward_repack(self):
        self.repack_submitted += 1

    def wait_backward_repack(self):
        self.repack_waited += 1

    def packed_weight_allocator_stats(self):
        if not self._expose_stats:
            raise AttributeError("packed_weight_allocator_stats disabled")
        mode_id = getattr(self.config, "packed_weight_allocator_mode", 0)
        mode = self._mode_override or ("mmap_slab" if mode_id == 1 else "legacy")
        is_mmap = mode == "mmap_slab"
        return {
            "layer_idx": 0,
            "tp_count": 1,
            "allocator_mode": mode,
            "allocator_mode_id": 1 if is_mmap else 0,
            "total_logical_bytes": 1024 * 1024,
            "total_mapped_bytes": 1024 * 1024 if is_mmap else 0,
            "all_mmap_active": is_mmap,
            "parts": [
                {
                    "tp_part_idx": 0,
                    "allocator_mode": mode,
                    "allocator_mode_id": 1 if is_mmap else 0,
                    "owner_generation": self._gen,
                    "logical_bytes": 1024 * 1024,
                    "mapped_bytes": 1024 * 1024 if is_mmap else 0,
                    "base_addr": 0x7F0000000000 if is_mmap else 0,
                    "mmap_active": is_mmap,
                }
            ],
        }


def _build_fake_wrapper(layer_idx=0, num_experts=4, hidden=32, inter=16, allocator="mmap_slab"):
    """Construct a real BaseSFTMoEWrapper/AMXSFTMoEWrapper-compatible harness without C++ ext."""
    # Import BaseSFTMoEWrapper via installed kt_kernel.sft.base or lightweight source package loader.
    repo = Path(__file__).resolve().parents[4]
    try:
        from kt_kernel.sft.base import BaseSFTMoEWrapper
    except Exception:
        import importlib.util
        kt_py = repo / "kt-kernel" / "python"
        if "kt_kernel" not in sys.modules:
            root_pkg = types.ModuleType("kt_kernel")
            root_pkg.__path__ = [str(kt_py)]
            sys.modules["kt_kernel"] = root_pkg
        if "kt_kernel.sft" not in sys.modules:
            sft_pkg = types.ModuleType("kt_kernel.sft")
            sft_pkg.__path__ = [str(kt_py / "sft")]
            sys.modules["kt_kernel.sft"] = sft_pkg
        if "kt_kernel.experts_base" not in sys.modules:
            eb_mod = types.ModuleType("kt_kernel.experts_base")
            eb_mod.KExpertsCPUBuffer = type("KExpertsCPUBuffer", (), {})
            eb_mod._MoEBase = type("_MoEBase", (), {})
            sys.modules["kt_kernel.experts_base"] = eb_mod
        if "kt_kernel.sft.base" not in sys.modules:
            spec = importlib.util.spec_from_file_location("kt_kernel.sft.base", kt_py / "sft" / "base.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules["kt_kernel.sft.base"] = mod
            spec.loader.exec_module(mod)
        BaseSFTMoEWrapper = sys.modules["kt_kernel.sft.base"].BaseSFTMoEWrapper

    class _HarnessWrapper(BaseSFTMoEWrapper):
        def __init__(self):
            self.cpu_infer = _FakeCPUInfer()
            self.layer_idx = layer_idx
            self.num_experts = num_experts
            self.num_experts_per_tok = 2
            self.hidden_size = hidden
            self.moe_intermediate_size = inter
            self.num_gpu_experts = 0
            self.weight_path = ""
            self.chunked_prefill_size = 64
            self.threadpool_count = 1
            self.lora_rank = 0
            self.lora_alpha = 0.0
            self.lora_dropout = 0.0
            self.lora_scaling = 0.0
            self.max_cache_depth = 1
            self._full_weight_grad = True
            self._uses_authoritative_optimizer_grads = True
            self._weights_loaded = True
            self._lora_initialized = False
            self._cache_depth = 0
            self._is_skip_lora = False
            self._base_weights_dirty = False
            self._backward_repack_pending = False
            self._inference_inflight = []
            self._bf16_compute_retired = False
            self._bf16_compute_retired_meta = None
            self._bf16_compute_allocation_generation = 0
            self._init_authoritative_optimizer_grads()
            self.method = "AMXBF16_SFT"
            self.packed_weight_allocator = allocator
            self._last_packed_allocator_stats = None
            self.gate_proj = None
            self.up_proj = None
            self.down_proj = None
            self._native_residency_config = _FakeNativeConfig()
            self._native_residency_config.packed_weight_allocator_mode = 1 if allocator == "mmap_slab" else 0
            self.moe = _FakeNativeMoE(self._native_residency_config)
            self._packed_suspended = False
            self._full_grad_suspended = False
            g = torch.randn(num_experts, inter, hidden, dtype=torch.bfloat16)
            u = torch.randn(num_experts, inter, hidden, dtype=torch.bfloat16)
            d = torch.randn(num_experts, hidden, inter, dtype=torch.bfloat16)
            self.gate_proj = g
            self.up_proj = u
            self.down_proj = d
            self.init_full_weight_grad_buffers(g, u, d)
            self._native_residency_config.gate_proj = self.gate_proj_buf.data_ptr()
            self._native_residency_config.up_proj = self.up_proj_buf.data_ptr()
            self._native_residency_config.down_proj = self.down_proj_buf.data_ptr()

        def _make_forward_task(self, buffer, save_for_backward):
            return lambda: None

        def _make_backward_task(self, buffer, accumulate_optimizer_grads=False, optimizer_grad_scale=1.0):
            return lambda: None

        def load_weights(self, physical_to_logical_map_cpu):
            pass

        def init_lora_weights(self, *args, **kwargs):
            pass

        def update_lora_weights(self):
            pass

        def update_base_weights(self):
            if getattr(self, "_bf16_compute_retired", False):
                raise RuntimeError("Restore BF16 compute copy before update_base_weights()")

        def packed_weight_allocator_stats(self):
            if self.moe is not None:
                return self.moe.packed_weight_allocator_stats()
            return self._last_packed_allocator_stats

        def suspend_packed_weights(self):
            self._check_gradient_residency_idle()
            if not getattr(self, "_full_grad_suspended", False):
                raise RuntimeError("Retire gradients first")
            before = self.packed_weight_allocator_stats()
            self.moe = None
            self._native_residency_config.gate_proj = 0
            self._native_residency_config.up_proj = 0
            self._native_residency_config.down_proj = 0
            self._packed_suspended = True
            self._retired_packed_owner_generations = [p["owner_generation"] for p in before["parts"]]
            return {"layer_idx": self.layer_idx, "allocator_mode": before["allocator_mode"],
                    "logical_bytes": before["total_logical_bytes"], "mapped_bytes": before["total_mapped_bytes"]}

        def resume_packed_weights(self, *, moe_factory=None):
            if not self._packed_suspended or self.moe is not None:
                raise RuntimeError("Packed weights are not suspended")
            if self._bf16_compute_retired:
                raise RuntimeError("Restore BF16 compute copy before resuming packed weights")
            cfg = self._native_residency_config
            cfg.gate_proj = self.gate_proj_buf.data_ptr()
            cfg.up_proj = self.up_proj_buf.data_ptr()
            cfg.down_proj = self.down_proj_buf.data_ptr()
            native = moe_factory(cfg) if moe_factory else _FakeNativeMoE(cfg)
            stats = native.packed_weight_allocator_stats()
            if self.packed_weight_allocator == "mmap_slab":
                prev = getattr(self, "_retired_packed_owner_generations", None)
                if stats["allocator_mode"] != "mmap_slab" or not stats["all_mmap_active"]:
                    raise RuntimeError("Expected mmap_slab")
                if prev is not None and stats["parts"][0]["owner_generation"] <= prev[0]:
                    raise RuntimeError("owner_generation did not advance")
            self.moe = native
            self._packed_suspended = False
            self._last_packed_allocator_stats = stats
            return stats

    return _HarnessWrapper()


class ConfigValidationTest(unittest.TestCase):
    def setUp(self):
        self.cpu_only = {"gpu": {"count": 0}, "cpu": {"count": 128}}
        self.base_m4 = {
            "retire_cpu_gradients_during_rollout": True,
            "exclusive_cpu_packed_weights": True,
            "stream_cpu_expert_publication": True,
        }

    def test_defaults_preserve_legacy_r_behavior(self):
        plan = plan_actor(dict(self.base_m4), self.cpu_only)
        self.assertFalse(plan["reclaim_actor_packed_pages"])
        self.assertFalse(plan["retire_actor_bf16_compute_copy"])
        self.assertEqual(plan["kt_config"]["kt_packed_weight_allocator"], "legacy")
        self.assertEqual(plan["bf16_restore_threads"], 48)

    def test_p0_and_p1_valid_configs(self):
        p0 = plan_actor(dict(self.base_m4, reclaim_actor_packed_pages=True), self.cpu_only)
        self.assertTrue(p0["reclaim_actor_packed_pages"])
        self.assertFalse(p0["retire_actor_bf16_compute_copy"])
        self.assertEqual(p0["kt_config"]["kt_packed_weight_allocator"], "mmap_slab")

        p01 = plan_actor(
            dict(self.base_m4, reclaim_actor_packed_pages=True, retire_actor_bf16_compute_copy=True, bf16_restore_threads=32),
            self.cpu_only,
        )
        self.assertTrue(p01["reclaim_actor_packed_pages"])
        self.assertTrue(p01["retire_actor_bf16_compute_copy"])
        self.assertEqual(p01["bf16_restore_threads"], 32)
        self.assertEqual(p01["kt_config"]["kt_packed_weight_allocator"], "mmap_slab")

    def test_invalid_types_and_missing_dependencies_rejected(self):
        for bad in (1, "true", None):
            with self.assertRaises(ValueError):
                plan_actor(dict(self.base_m4, reclaim_actor_packed_pages=bad), self.cpu_only)
            with self.assertRaises(ValueError):
                plan_actor(dict(self.base_m4, reclaim_actor_packed_pages=True, retire_actor_bf16_compute_copy=bad), self.cpu_only)
        # P0 requires M1 + M3 + 0 GPU experts
        with self.assertRaises(ValueError):
            plan_actor({"reclaim_actor_packed_pages": True}, self.cpu_only)
        with self.assertRaises(ValueError):
            plan_actor({"retire_cpu_gradients_during_rollout": True, "reclaim_actor_packed_pages": True}, self.cpu_only)
        with self.assertRaises(ValueError):
            plan_actor(dict(self.base_m4, reclaim_actor_packed_pages=True), {"gpu": {"count": 1}, "cpu": {"count": 127}})
        # P1 requires P0 + M4
        with self.assertRaises(ValueError):
            plan_actor(dict(self.base_m4, retire_actor_bf16_compute_copy=True), self.cpu_only)
        with self.assertRaises(ValueError):
            plan_actor({
                "retire_cpu_gradients_during_rollout": True,
                "exclusive_cpu_packed_weights": True,
                "stream_cpu_expert_publication": False,
                "reclaim_actor_packed_pages": True,
                "retire_actor_bf16_compute_copy": True,
            }, self.cpu_only)
        with self.assertRaises(ValueError):
            plan_actor(dict(self.base_m4, bf16_restore_threads=0), self.cpu_only)
        with self.assertRaises(ValueError):
            plan_actor(dict(self.base_m4, bf16_restore_threads=None), self.cpu_only)


class P1MasterAdamWAndResidencyTest(unittest.TestCase):
    def test_multi_step_low_bit_fp32_exactness_across_6_retire_restore_cycles(self):
        """2 GAS x 6 optimizer steps at lr=1e-6: retire/restore every step must match reference bitwise."""
        torch.manual_seed(1234)
        ref_w = _build_fake_wrapper(layer_idx=0)
        cand_w = _build_fake_wrapper(layer_idx=0)
        for name in ("gate_proj_buf", "up_proj_buf", "down_proj_buf"):
            getattr(cand_w, name).data.copy_(getattr(ref_w, name).data)

        ref_params = [ref_w.gate_proj_buf, ref_w.up_proj_buf, ref_w.down_proj_buf]
        cand_params = [cand_w.gate_proj_buf, cand_w.up_proj_buf, cand_w.down_proj_buf]
        orig_ids = [id(p) for p in cand_params]

        ref_opt = MasterAdamW(ref_params, cpu_parameters=ref_params, cpu_threads=2, lr=1e-6, weight_decay=0.01)
        cand_opt = MasterAdamW(cand_params, cpu_parameters=cand_params, cpu_threads=2, lr=1e-6, weight_decay=0.01)

        for step in range(1, 7):
            # Simulate 2 GAS microbatches with small gradients that create sub-BF16 FP32 master deltas.
            grads = []
            for p in ref_params:
                g1 = (torch.randn(p.shape, dtype=torch.float32) * 1e-3).to(torch.bfloat16)
                g2 = (torch.randn(p.shape, dtype=torch.float32) * 1e-3).to(torch.bfloat16)
                grads.append((g1 + g2).to(torch.bfloat16))
            for p, g in zip(ref_params, grads):
                p.grad = g.clone()
            for p, g in zip(cand_params, grads):
                p.grad = g.clone()

            ref_opt.step()
            cand_opt.step()
            for p in ref_params:
                p.grad = None
            for p in cand_params:
                p.grad = None

            # Verify sub-BF16 precision actually exists in FP32 master!
            sub_bf16_delta = (cand_opt.state[cand_params[0]]["master"] - cand_params[0].detach().float()).abs().max().item()
            self.assertGreater(sub_bf16_delta, 0.0)

            # Full retire sequence: M1 -> M3/P0 -> P1
            cand_w.suspend_full_weight_grad_buffers()
            cand_w.suspend_packed_weights()
            retired = cand_w.suspend_bf16_compute_storage(cand_opt)
            self.assertGreater(retired["retired_storage_bytes"], 0)
            self.assertEqual(retired["post_storage_bytes"], 0)
            for p, orig_id in zip(cand_params, orig_ids):
                self.assertEqual(id(p), orig_id)
                self.assertEqual(p.untyped_storage().nbytes(), 0)
                self.assertTrue(getattr(p, "_ktrl_bf16_compute_retired", False))
                self.assertIn(p, cand_opt.state)

            # All unsafe operations must be blocked while retired
            with self.assertRaises(RuntimeError):
                cand_opt.step()
            with self.assertRaises(RuntimeError):
                cand_w.resume_packed_weights()
            with self.assertRaises(RuntimeError):
                cand_w.update_base_weights()
            with self.assertRaises(RuntimeError):
                cand_w._validate_forward_inputs(torch.zeros(1, 32), torch.zeros(1, 2, dtype=torch.long), torch.ones(1, 2))

            # Full restore sequence: P1 -> M3/P0 -> M1
            restored = cand_w.resume_bf16_compute_storage(cand_opt)
            self.assertEqual(restored["restored_storage_bytes"], retired["retired_storage_bytes"])
            self.assertEqual(restored["generation"], step)
            cand_w.resume_packed_weights()
            cand_w.resume_full_weight_grad_buffers()

            for rp, cp, orig_id in zip(ref_params, cand_params, orig_ids):
                self.assertEqual(id(cp), orig_id)
                self.assertTrue(torch.equal(rp.detach(), cp.detach()))
                assert_compute_copy(cp, cand_opt.state[cp]["master"])
                for key in ("master", "exp_avg", "exp_avg_sq", "step"):
                    self.assertTrue(torch.equal(ref_opt.state[rp][key], cand_opt.state[cp][key]))

    def test_fault_injections_alias_missing_master_and_native_abi(self):
        w = _build_fake_wrapper(layer_idx=0)
        params = [w.gate_proj_buf, w.up_proj_buf, w.down_proj_buf]
        opt = MasterAdamW(params, cpu_parameters=params, cpu_threads=2, lr=1e-5)

        # 1. Missing master state before step 1 -> refuse retirement without mutating storage!
        w.suspend_full_weight_grad_buffers()
        w.suspend_packed_weights()
        pre_nbytes = w.gate_proj_buf.untyped_storage().nbytes()
        with self.assertRaises(RuntimeError):
            w.suspend_bf16_compute_storage(opt)
        self.assertEqual(w.gate_proj_buf.untyped_storage().nbytes(), pre_nbytes)
        self.assertFalse(w._bf16_compute_retired)

        # Run 1 step so FP32 masters exist
        w.resume_packed_weights()
        w.resume_full_weight_grad_buffers()
        for p in params:
            p.grad = torch.ones_like(p)
        opt.step()
        for p in params:
            p.grad = None
        w.suspend_full_weight_grad_buffers()
        w.suspend_packed_weights()

        # 2. External storage alias -> must fail loudly without mutating storage!
        leaked_view = w.up_proj_buf.detach().view(-1)
        with self.assertRaises(RuntimeError) as ctx:
            w.suspend_bf16_compute_storage(opt)
        self.assertIn("external storage alias", str(ctx.exception))
        self.assertEqual(w.gate_proj_buf.untyped_storage().nbytes(), pre_nbytes)
        self.assertFalse(w._bf16_compute_retired)
        del leaked_view

        # 3. Residual wrapper.gate_proj alias -> must fail loudly!
        w.gate_proj = w.gate_proj_buf.detach()
        with self.assertRaises(RuntimeError) as ctx:
            w.suspend_bf16_compute_storage(opt)
        self.assertIn("residual raw alias", str(ctx.exception))
        w.gate_proj = None

        # 4. Non-zero native config pointer -> must fail loudly!
        w._native_residency_config.gate_proj = 12345
        with self.assertRaises(RuntimeError) as ctx:
            w.suspend_bf16_compute_storage(opt)
        self.assertIn("non-zero gate_proj pointer", str(ctx.exception))
        w._native_residency_config.gate_proj = 0

        # 5. Now clean -> retirement succeeds, bounded_model_save rejects retired model!
        w.suspend_bf16_compute_storage(opt)
        fake_model = nn.Module()
        fake_model._kt_wrappers = [types.SimpleNamespace(wrapper=w)]
        with self.assertRaises(RuntimeError):
            save_bounded_model(fake_model, Path(tempfile.gettempdir()) / "unused")

        # 6. Restore succeeds; frozen owner_generation on packed resume fails loudly!
        w.resume_bf16_compute_storage(opt)
        with self.assertRaises(RuntimeError):
            w.resume_packed_weights(moe_factory=lambda cfg: _FakeNativeMoE(cfg, freeze_generation=True))
        with self.assertRaises(RuntimeError):
            w.resume_packed_weights(moe_factory=lambda cfg: _FakeNativeMoE(cfg, mode_override="legacy"))
        # Proper resume succeeds
        stats = w.resume_packed_weights()
        self.assertEqual(stats["allocator_mode"], "mmap_slab")

    def test_master_adamw_load_state_dict_exception_safety(self):
        """Rejected load_state_dict() must leave existing FP32 master/m/v/step and param_groups completely intact."""
        torch.manual_seed(7)
        w = _build_fake_wrapper(layer_idx=0)
        dense = nn.Parameter(torch.randn(8, 8, dtype=torch.float32))
        cpu_params = [w.gate_proj_buf, w.up_proj_buf, w.down_proj_buf]
        opt = MasterAdamW(
            [{"params": [dense], "lr": 1e-4}, {"params": cpu_params, "lr": 1e-5}],
            cpu_parameters=cpu_params,
            cpu_threads=2,
            weight_decay=0.01,
        )
        dense.grad = torch.ones_like(dense) * 0.5
        for p in cpu_params:
            p.grad = (torch.randn(p.shape, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        opt.step()
        dense.grad = None
        for p in cpu_params:
            p.grad = None

        saved = copy.deepcopy(opt.state_dict())
        saved["param_groups"][0]["lr"] = 9e-4
        saved["param_groups"][1]["lr"] = 9e-5

        # Snapshot live optimizer state before injecting failures
        snap_dense = {k: v.clone() if torch.is_tensor(v) else v for k, v in opt.state[dense].items()}
        snap_cpu = {
            id(p): {k: v.clone() if torch.is_tensor(v) else v for k, v in opt.state[p].items()}
            for p in cpu_params
        }

        def assert_live_state_unchanged():
            self.assertEqual(opt.param_groups[0]["lr"], 1e-4)
            self.assertEqual(opt.param_groups[1]["lr"], 1e-5)
            for k, v in snap_dense.items():
                self.assertIn(k, opt.state[dense])
                self.assertTrue(torch.equal(opt.state[dense][k], v))
            for p in cpu_params:
                self.assertEqual(set(opt.state[p].keys()), {"step", "master", "exp_avg", "exp_avg_sq"})
                for k, v in snap_cpu[id(p)].items():
                    self.assertTrue(torch.equal(opt.state[p][k], v))

        # 1. Retired BF16 compute copy + full saved state -> refused, live state & lr 100% preserved
        w.suspend_full_weight_grad_buffers()
        w.suspend_packed_weights()
        w.suspend_bf16_compute_storage(opt)
        with self.assertRaises(RuntimeError):
            opt.load_state_dict(copy.deepcopy(saved))
        assert_live_state_unchanged()

        # 2. Retired BF16 compute copy + empty saved state -> refused, live state & lr 100% preserved
        empty_saved = copy.deepcopy(saved)
        empty_saved["state"] = {}
        with self.assertRaises(RuntimeError):
            opt.load_state_dict(empty_saved)
        assert_live_state_unchanged()

        # Restore compute copy for remaining shape / parity failure cases
        w.resume_bf16_compute_storage(opt)
        w.resume_packed_weights()
        w.resume_full_weight_grad_buffers()

        # 3. Shape mismatch in saved exp_avg -> refused before super().load_state_dict()
        bad_shape = copy.deepcopy(saved)
        bad_shape["state"][1]["exp_avg"] = torch.zeros(1, dtype=torch.float32)
        with self.assertRaises(ValueError):
            opt.load_state_dict(bad_shape)
        assert_live_state_unchanged()

        # 4. Missing required step key -> refused before super().load_state_dict()
        missing_step = copy.deepcopy(saved)
        del missing_step["state"][1]["step"]
        with self.assertRaises(ValueError):
            opt.load_state_dict(missing_step)
        assert_live_state_unchanged()

        # 5. Invalid step representations (str, None, bool, non-0D tensor, NaN, negative, non-int, complex)
        for bad_step in (
            "invalid",
            None,
            True,
            torch.tensor([1.0, 2.0]),
            torch.tensor([1.0]),
            torch.tensor(float("nan")),
            torch.tensor(float("inf")),
            torch.tensor(-1.0),
            -2,
            1.5,
            torch.tensor(1.0 + 2.0j),
        ):
            bad = copy.deepcopy(saved)
            bad["state"][1]["step"] = bad_step
            with self.assertRaises(ValueError):
                opt.load_state_dict(bad)
            assert_live_state_unchanged()

        # 6. Master differs from live BF16 compute copy -> refused before super().load_state_dict()
        bad_master = copy.deepcopy(saved)
        bad_master["state"][1]["master"] = bad_master["state"][1]["master"] + 1.0
        with self.assertRaises(RuntimeError):
            opt.load_state_dict(bad_master)
        assert_live_state_unchanged()

        # 7. Valid load_state_dict (including Python numeric scalar step) normalizes to 0-D float32 CPU tensor
        # and supports a subsequent mixed dense + CPU-expert step cleanly.
        numeric_saved = copy.deepcopy(saved)
        numeric_saved["state"][1]["step"] = 1
        numeric_saved["state"][2]["step"] = 1.0
        opt.load_state_dict(numeric_saved)
        self.assertEqual(opt.param_groups[0]["lr"], 9e-4)
        self.assertEqual(opt.param_groups[1]["lr"], 9e-5)
        for p in cpu_params:
            self.assertEqual(set(opt.state[p].keys()), {"step", "master", "exp_avg", "exp_avg_sq"})
            self.assertTrue(torch.is_tensor(opt.state[p]["step"]))
            self.assertEqual(opt.state[p]["step"].ndim, 0)
            self.assertEqual(opt.state[p]["step"].dtype, torch.float32)
            self.assertEqual(opt.state[p]["step"].device.type, "cpu")
            assert_compute_copy(p, opt.state[p]["master"])

        dense_before = dense.detach().clone()
        dense.grad = torch.ones_like(dense) * 0.25
        for p in cpu_params:
            p.grad = (torch.randn(p.shape, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        opt.step()
        dense.grad = None
        for p in cpu_params:
            p.grad = None
        self.assertFalse(torch.equal(dense.detach(), dense_before))
        self.assertEqual(float(opt.state[dense]["step"].item()), 2.0)
        for p in cpu_params:
            self.assertEqual(float(opt.state[p]["step"].item()), 2.0)
            assert_compute_copy(p, opt.state[p]["master"])


class ProjectionServerLifecycleTest(unittest.TestCase):
    @unittest.skipUnless(hasattr(socket, "AF_UNIX") and os.path.isdir("/dev/shm"), "Requires Linux AF_UNIX + /dev/shm")
    def test_projection_server_cancel_and_refcount_cleanup(self):
        from ktrl.weights.projection_stream import (
            ProjectionReceiver,
            cancel_projection_export,
            export_projection_index,
            wait_projection_export,
        )

        w = _build_fake_wrapper(layer_idx=0)
        layer_holder = types.SimpleNamespace(layer_idx=0, wrapper=w)
        use_count = torch._C._storage_Use_Count
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt-1"
            idx = export_projection_index([layer_holder], ckpt, version=1)
            self.assertTrue(os.path.exists(idx["socket"]))
            self.assertTrue(os.path.exists(idx["slot"]))
            # Cancel before consumer connects -> idempotent, unlinks own files, drops parameter refs
            self.assertTrue(cancel_projection_export(ckpt))
            self.assertFalse(cancel_projection_export(ckpt))
            self.assertFalse(os.path.exists(idx["socket"]))
            self.assertFalse(os.path.exists(idx["slot"]))
            ref = StorageWeakRef(w.gate_proj_buf.untyped_storage())
            self.assertEqual(use_count(ref.cdata), 1)

            # Normal publish followed by wait_projection_export drops refs cleanly
            ckpt2 = Path(tmp) / "ckpt-2"
            idx2 = export_projection_index([layer_holder], ckpt2, version=2)
            recv = ProjectionReceiver(idx2)
            for proj in range(3):
                t = recv.get(0, proj)
                del t
                recv.ack()
            recv.finish()
            wait_projection_export(ckpt2)
            self.assertFalse(os.path.exists(idx2["socket"]))
            self.assertFalse(os.path.exists(idx2["slot"]))
            self.assertEqual(use_count(StorageWeakRef(w.gate_proj_buf.untyped_storage()).cdata), 1)

    @unittest.skipUnless(hasattr(socket, "AF_UNIX") and os.path.isdir("/dev/shm"), "Requires Linux AF_UNIX + /dev/shm")
    def test_export_projection_index_failure_cleanup_stale_tmp_fsync_replace(self):
        from ktrl.weights import projection_stream as ps

        w = _build_fake_wrapper(layer_idx=0)
        layer_holder = types.SimpleNamespace(layer_idx=0, wrapper=w)
        use_count = torch._C._storage_Use_Count
        ref = StorageWeakRef(w.gate_proj_buf.untyped_storage())

        def ktrl_tmp_files():
            tmp_socks = {p.name for p in Path("/tmp").glob("ktrl-*.sock")}
            shm_slots = {p.name for p in Path("/dev/shm").glob("ktrl-*")}
            return tmp_socks, shm_slots

        def projection_threads():
            return [t for t in threading.enumerate() if t.name == "ktrl-projection-owner" and t.is_alive()]

        with tempfile.TemporaryDirectory() as tmp:
            # Keep an unrelated active server registered to prove cleanup ONLY touches the failed owner/nonce
            other_ckpt = Path(tmp) / "other-owner"
            other_idx = ps.export_projection_index([layer_holder], other_ckpt, version=99)
            other_key = str(other_ckpt.resolve())
            try:
                base_socks, base_slots = ktrl_tmp_files()
                base_threads = len(projection_threads())
                self.assertEqual(base_threads, 1)

                # 1. Pre-existing stale .tmp -> FileExistsError, stale .tmp preserved, zero leak
                ckpt1 = Path(tmp) / "stale-tmp"
                ckpt1.mkdir()
                stale_tmp = ckpt1 / "kt_full_experts.index.tmp"
                stale_tmp.write_text("stale-sentinel")
                with self.assertRaises(FileExistsError):
                    ps.export_projection_index([layer_holder], ckpt1, version=1)
                self.assertEqual(stale_tmp.read_text(), "stale-sentinel")
                self.assertFalse((ckpt1 / "kt_full_experts.index.json").exists())
                self.assertNotIn(str(ckpt1.resolve()), ps._SERVERS)
                self.assertIn(other_key, ps._SERVERS)
                self.assertEqual(len(projection_threads()), base_threads)
                self.assertEqual(ktrl_tmp_files(), (base_socks, base_slots))

                # 2. os.fsync failure -> OSError, created .tmp removed, zero leak, no half-baked index
                ckpt2 = Path(tmp) / "fsync-fail"
                with mock.patch.object(ps.os, "fsync", side_effect=OSError("injected fsync EIO")):
                    with self.assertRaises(OSError):
                        ps.export_projection_index([layer_holder], ckpt2, version=2)
                self.assertFalse((ckpt2 / "kt_full_experts.index.tmp").exists())
                self.assertFalse((ckpt2 / "kt_full_experts.index.json").exists())
                self.assertNotIn(str(ckpt2.resolve()), ps._SERVERS)
                self.assertIn(other_key, ps._SERVERS)
                self.assertEqual(len(projection_threads()), base_threads)
                self.assertEqual(ktrl_tmp_files(), (base_socks, base_slots))

                # 3. os.replace failure -> OSError, created .tmp removed, zero leak, no half-baked index
                ckpt3 = Path(tmp) / "replace-fail"
                with mock.patch.object(ps.os, "replace", side_effect=OSError("injected replace EACCES")):
                    with self.assertRaises(OSError):
                        ps.export_projection_index([layer_holder], ckpt3, version=3)
                self.assertFalse((ckpt3 / "kt_full_experts.index.tmp").exists())
                self.assertFalse((ckpt3 / "kt_full_experts.index.json").exists())
                self.assertNotIn(str(ckpt3.resolve()), ps._SERVERS)
                self.assertIn(other_key, ps._SERVERS)
                self.assertEqual(len(projection_threads()), base_threads)
                self.assertEqual(ktrl_tmp_files(), (base_socks, base_slots))
            finally:
                self.assertTrue(ps.cancel_projection_export(other_ckpt))
                self.assertFalse(os.path.exists(other_idx["socket"]))
                self.assertFalse(os.path.exists(other_idx["slot"]))

            self.assertEqual(len(projection_threads()), 0)
            self.assertEqual(use_count(ref.cdata), 1)


class ControllerReleaseHandshakeTest(unittest.TestCase):
    def test_release_actor_compute_retire_and_noop_validation(self):
        class _FakeProc:
            returncode = None
            def poll(self):
                return None

        for action, retire_flag in (("retire", True), ("noop", False)):
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp)
                current = out / "round-01"
                actor_dir = current / "actor"
                ckpt = actor_dir / "trainer" / "checkpoint-2"
                ckpt.mkdir(parents=True)
                nonce = "a" * 32
                manifest_sha = "b" * 64
                (ckpt / "kt_full_experts.index.json").write_text(
                    json.dumps({"nonce": nonce, "layers": {"0": {}, "1": {}}})
                )
                plan = {
                    "actor": {
                        "world_size": 2,
                        "stream_cpu_expert_publication": True,
                        "retire_actor_bf16_compute_copy": retire_flag,
                    }
                }

                def _actor_responder():
                    import time as _time
                    req_path = current / "actor-release-compute-v2.json"
                    while not req_path.is_file():
                        _time.sleep(0.01)
                    req = json.loads(req_path.read_text(encoding="utf-8"))
                    for rank in range(2):
                        ack = {
                            "status": "ok",
                            "rank": rank,
                            "pid": 1000 + rank,
                            "run_id": req["run_id"],
                            "batch": req["batch"],
                            "round_step": req["round_step"],
                            "actor_step": req["actor_step"],
                            "policy_version": req["policy_version"],
                            "publication_nonce": req["publication_nonce"],
                            "manifest_sha256": req["manifest_sha256"],
                            "action": req["action"],
                            "retired_layers": 2 if (retire_flag and rank == 0) else 0,
                            "retired_storage_bytes": 4096 if (retire_flag and rank == 0) else 0,
                            "post_storage_bytes": 0 if (retire_flag and rank == 0) else None,
                            "seconds": 0.01,
                        }
                        ack_path = actor_dir / f"release-compute-ack-v2-rank{rank}.json"
                        tmp_path = ack_path.with_name(ack_path.name + ".tmp")
                        tmp_path.write_text(json.dumps(ack), encoding="utf-8")
                        tmp_path.replace(ack_path)

                t = threading.Thread(target=_actor_responder, daemon=True)
                t.start()
                summary = release_actor_compute(
                    _FakeProc(), out, current,
                    batch_index=0, step=1, actor_end=2,
                    checkpoint=ckpt, manifest_sha=manifest_sha,
                    plan=plan, model_only=True, final_round=False, timeout=10,
                )
                t.join(timeout=5)
                self.assertEqual(summary["action"], action)
                self.assertEqual(summary["publication_nonce"], nonce)
                self.assertTrue((current / "release-compute-verified-v2.json").is_file())

    def test_release_actor_compute_rejects_bad_nonce_and_incomplete_retire(self):
        class _FakeProc:
            returncode = None
            def poll(self):
                return None

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            current = out / "round-01"
            actor_dir = current / "actor"
            ckpt = actor_dir / "trainer" / "checkpoint-2"
            ckpt.mkdir(parents=True)
            nonce = "c" * 32
            manifest_sha = "d" * 64
            (ckpt / "kt_full_experts.index.json").write_text(
                json.dumps({"nonce": nonce, "layers": {"0": {}}})
            )
            plan = {
                "actor": {
                    "world_size": 1,
                    "stream_cpu_expert_publication": True,
                    "retire_actor_bf16_compute_copy": True,
                }
            }
            # Pre-write an ACK with wrong nonce -> must be rejected immediately
            bad_ack = {
                "status": "ok",
                "rank": 0,
                "pid": 1234,
                "round_step": 1,
                "actor_step": 2,
                "policy_version": "v2",
                "publication_nonce": "e" * 32,
                "manifest_sha256": manifest_sha,
                "action": "retire",
                "retired_layers": 1,
                "retired_storage_bytes": 4096,
                "post_storage_bytes": 0,
                "seconds": 0.01,
            }
            (actor_dir / "release-compute-ack-v2-rank0.json").write_text(json.dumps(bad_ack))
            with self.assertRaises(RuntimeError) as ctx:
                release_actor_compute(
                    _FakeProc(), out, current,
                    batch_index=0, step=1, actor_end=2,
                    checkpoint=ckpt, manifest_sha=manifest_sha,
                    plan=plan, model_only=True, final_round=False, timeout=5,
                )
            self.assertIn("Invalid Actor release-compute ACK", str(ctx.exception))

    def test_post_publication_release_clears_projection_checkpoint_on_all_ranks(self):
        """Regression for a03 Round-2 deadlock: non-zero ranks must also clear projection_checkpoint."""
        import importlib
        import sys
        import types
        from unittest.mock import patch

        # Stub optional runtime deps only if missing so test runs cleanly in both Linux and minimal envs.
        from ktrl.workers.engine.fsdp.actor import actor_rounds as rounds
        from ktrl.workers.engine.fsdp import actor_update as au

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            round1 = root / "round-01"
            actor_dir = round1 / "actor"
            ckpt = actor_dir / "trainer" / "checkpoint-2"
            ckpt.mkdir(parents=True)
            nonce = "a" * 32
            manifest_sha = "b" * 64
            req = {
                "run_id": "test-run",
                "batch": 0,
                "round_step": 1,
                "actor_step": 2,
                "policy_version": "v2",
                "publication_nonce": nonce,
                "manifest_sha256": manifest_sha,
                "action": "noop",
            }
            (round1 / "actor-release-compute-v2.json").write_text(json.dumps(req))

            for rank in (0, 1, 2, 3):
                ev = au.Evidence.__new__(au.Evidence)
                ev.out = actor_dir
                ev.rank = rank
                ev.round_index = 1
                ev.target_step = 2
                ev._last_released_step = 0
                ev.projection_checkpoint = ckpt
                ev.plan = {"actor": {"retire_actor_bf16_compute_copy": False}}
                ev.events = []
                ev.event = lambda phase, _ev=ev, **kw: _ev.events.append((phase, kw))

                def fake_all_gather(out_list, obj):
                    for i in range(len(out_list)):
                        out_list[i] = obj

                def fake_bcast(obj_list, src=0):
                    return None

                wait_calls = []
                with patch.object(rounds.dist, "get_rank", return_value=rank), \
                     patch.object(rounds.dist, "get_world_size", return_value=4), \
                     patch.object(rounds.dist, "all_gather_object", side_effect=fake_all_gather), \
                     patch.object(rounds.dist, "broadcast_object_list", side_effect=fake_bcast), \
                     patch.object(rounds.dist, "barrier", return_value=None), \
                     patch.object(rounds, "get_projection_server_nonce", return_value=nonce), \
                     patch.object(rounds, "wait_projection_export", side_effect=lambda p: wait_calls.append(p)):
                    outcome = ev._handle_post_publication_release(model=None, trainer=types.SimpleNamespace(optimizer=None))

                self.assertEqual(outcome, "released")
                self.assertIsNone(
                    ev.projection_checkpoint,
                    f"rank {rank} retained stale projection_checkpoint after release (would deadlock Round 2)",
                )
                self.assertEqual(len(wait_calls), 1 if rank == 0 else 0)
                ack = json.loads((actor_dir / f"release-compute-ack-v2-rank{rank}.json").read_text())
                self.assertEqual(ack["status"], "ok")
                self.assertEqual(ack["rank"], rank)

            # Also verify stop path clears projection_checkpoint on non-zero ranks
            round2 = root / "round-02"
            actor2 = round2 / "actor"
            actor2.mkdir(parents=True)
            (root / "actor-stop.json").write_text(json.dumps({"step": 2}))
            for rank in (0, 1):
                ev = au.Evidence.__new__(au.Evidence)
                ev.out = actor2
                ev.rank = rank
                ev.round_index = 2
                ev.target_step = 4
                ev._last_released_step = 2
                ev.projection_checkpoint = ckpt
                ev.plan = {"actor": {"retire_actor_bf16_compute_copy": False}}
                ev.event = lambda phase, **kw: None
                cancel_calls = []
                with patch.object(rounds.dist, "get_rank", return_value=rank), \
                     patch.object(rounds.dist, "barrier", return_value=None), \
                     patch.object(rounds, "cancel_projection_export", side_effect=lambda p: cancel_calls.append(p)):
                    outcome = ev._handle_post_publication_release(model=None, trainer=types.SimpleNamespace(optimizer=None))
                self.assertEqual(outcome, "stop")
                self.assertIsNone(ev.projection_checkpoint)
                self.assertEqual(len(cancel_calls), 1 if rank == 0 else 0)


if __name__ == "__main__":
    unittest.main()
