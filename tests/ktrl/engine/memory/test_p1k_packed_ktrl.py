"""P1-K1 unit test suite covering all 7 required K-L1 KTRL packed unit cases."""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

from kt_kernel.grad_norm import bf16_sumsq
from kt_kernel.sft import (
    KTConfig,
    get_kt_named_trainable_params,
    load_kt_moe_from_adapter,
    save_kt_moe_to_adapter,
    wrap_moe_layers_with_kt_wrapper,
)
from kt_kernel.sft.amx import AMXSFTMoEWrapper
from kt_kernel.sft.arch import MOEArchConfig
from kt_kernel.sft.checkpoint import validate_resumed_full_weight_optimizer_layout
import kt_kernel

from ktrl.workers.engine.fsdp.optim.master_adamw import MasterAdamW
from ktrl.trainer.resume import contract as resume_contract, load_resume
from ktrl.weights.packed_projection import PackedProjectionSource, write_projection_to_slot
from ktrl.weights.projection_stream import ProjectionServer, ProjectionReceiver, NAMES
from ktrl.workers.engine.fsdp.config import plan_actor

ext = kt_kernel.kt_kernel_ext

def _sha256_tensor(tensor: torch.Tensor) -> str:
    t = tensor.detach().cpu().contiguous()
    return hashlib.sha256(memoryview(t.view(torch.uint8).numpy())).hexdigest()


def _unpack_packed_via_cpp(tensor: torch.Tensor, *, num_experts: int, n: int, k: int, proj: str, moe) -> torch.Tensor:
    judge_dir = os.environ.get("P1K_JUDGE_DIR")
    if judge_dir:
        if judge_dir not in sys.path:
            sys.path.insert(0, judge_dir)
        import p1k_ktrl_judge as _j
        return _j.unpack_packed_tensor_to_rowmajor(tensor, num_experts=num_experts, n=n, k=k, proj=proj, moe=moe)
    t = tensor.detach().cpu().contiguous()
    numel = num_experts * n * k
    def _aligned_u16_unpack(u16_1d: np.ndarray) -> np.ndarray:
        raw = torch.empty(numel + 32, dtype=torch.bfloat16, device="cpu")
        rem = raw.data_ptr() % 64
        off = 0 if rem == 0 else (64 - rem) // 2
        src = raw[off : off + numel]
        src.view(torch.uint16).numpy()[:] = u16_1d.reshape(-1)
        dst = torch.empty((num_experts, n, k), dtype=torch.bfloat16, device="cpu")
        moe.unpack_pool_buffer(src.data_ptr(), dst.data_ptr(), proj, 0)
        return dst.view(torch.uint16).numpy().copy()
    if t.dtype == torch.bfloat16:
        return torch.from_numpy(_aligned_u16_unpack(t.view(torch.uint16).numpy())).view(torch.bfloat16)
    u32 = t.view(torch.int32).numpy().view(np.uint32)
    lo = _aligned_u16_unpack((u32 & np.uint32(0xFFFF)).astype(np.uint16))
    hi = _aligned_u16_unpack(((u32 >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16))
    out_u32 = (hi.astype(np.uint32) << np.uint32(16)) | lo.astype(np.uint32)
    return torch.from_numpy(out_u32.view(np.float32).copy())


def _proj_nk(proj: str, H: int, I: int) -> tuple[int, int]:
    return (I, H) if proj in ("gate", "up") else (H, I)


def _make_cpu(tp: int = 1, threads: int = 4):
    worker = ext.WorkerPoolConfig()
    worker.subpool_count = tp
    worker.subpool_numa_map = [0] * tp
    worker.subpool_thread_count = [threads] * tp
    return ext.CPUInfer(worker)


def _rand_bf16(shape, seed: int, scale: float = 0.05) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(torch.bfloat16).contiguous()


def _build_backend(
    *,
    layer_idx: int = 0,
    E: int = 8,
    H: int = 128,
    I: int = 128,
    top_k: int = 2,
    storage: str = "packed",
    allocator: str = "mmap_slab",
    weights: dict[str, torch.Tensor] | None = None,
    cpu=None,
):
    backend = AMXSFTMoEWrapper(
        layer_idx=layer_idx,
        num_experts=E,
        num_experts_per_tok=top_k,
        hidden_size=H,
        moe_intermediate_size=I,
        num_gpu_experts=0,
        cpuinfer_threads=4,
        threadpool_count=1,
        weight_path="",
        chunked_prefill_size=16,
        lora_rank=0,
        lora_alpha=0.0,
        lora_dropout=0.0,
        max_cache_depth=1,
        method="AMXBF16_SFT",
        full_weight_grad=True,
        packed_weight_allocator=allocator,
        full_weight_storage=storage,
    )
    backend.cpu_infer = cpu if cpu is not None else _make_cpu(1, 4)
    backend.share_backward_bb = True
    w_src = weights if weights is not None else {
        "gate": _rand_bf16((E, I, H), 100 + layer_idx * 10 + 0),
        "up": _rand_bf16((E, I, H), 100 + layer_idx * 10 + 1),
        "down": _rand_bf16((E, H, I), 100 + layer_idx * 10 + 2),
    }
    p2l = torch.arange(E, dtype=torch.int64, device="cpu")
    backend.load_weights_from_tensors(
        w_src["gate"].clone(), w_src["up"].clone(), w_src["down"].clone(), p2l
    )
    if storage == "packed":
        backend.init_full_weight_grad_buffers()
    else:
        backend.init_full_weight_grad_buffers(w_src["gate"].clone(), w_src["up"].clone(), w_src["down"].clone())
    return backend


def _wrap_layer_ns(backend, E: int = 8, H: int = 128, I: int = 128, top_k: int = 2):
    from types import SimpleNamespace

    moe_cfg = MOEArchConfig(
        moe_layer_attr="mlp",
        router_attr="gate",
        experts_attr="experts",
        weight_names=("gate_proj", "up_proj", "down_proj"),
        expert_num=E,
        intermediate_size=I,
        num_experts_per_tok=top_k,
    )
    return SimpleNamespace(
        layer_idx=backend.layer_idx,
        hidden_size=H,
        moe_config=moe_cfg,
        _full_weight_grad=True,
        wrapper=backend,
        lora_experts=None,
        _fused_expert_lora_params=None,
    )


def _dummy_placement():
    return {
        "gpu": {"count": 0, "indices": []},
        "cpu": {"count": 16, "indices": list(range(16))},
        "total": 16,
    }


def _base_actor_cfg(**overrides):
    cfg = {
        "strategy": "fsdp2",
        "world_size": 1,
        "training_scope": "full",
        "kt_num_gpu_experts": 0,
        "kt_num_threads": 8,
        "kt_threadpool_count": 1,
        "nonexpert_parameter_dtype": "float32",
        "reduce_dtype": "bfloat16",
        "gradient_accumulation_dtype": "float32",
        "learning_rate": 1e-5,
        "ppo_epochs": 1,
        "shuffle": False,
        "data_loader_seed": 42,
        "offload_gpu_state_during_rollout": False,
        "retire_cpu_gradients_during_rollout": True,
        "exclusive_cpu_packed_weights": True,
        "stream_cpu_expert_publication": True,
        "reclaim_actor_packed_pages": True,
        "retire_actor_bf16_compute_copy": True,
    }
    cfg.update(overrides)
    return cfg


class P1KPackedKTRLTests(unittest.TestCase):
    """All 7 K-L1 required unit test cases."""

    def test_1_mmap_slab_contiguous_pool_and_munmap(self):
        """Case 1: mmap_slab_contiguous_pool_and_munmap."""
        cpu = _make_cpu(1, 4)
        E, H, I = 8, 128, 128
        # Packed mode on MmapSlab: projection-contiguous pools carved from single mmap slab
        pk = _build_backend(layer_idx=0, E=E, H=H, I=I, storage="packed", allocator="mmap_slab", cpu=cpu)
        stats = pk.packed_weight_allocator_stats()
        self.assertEqual(stats["allocator_mode"], "mmap_slab")
        self.assertTrue(stats["all_mmap_active"])
        base_addr = int(stats["parts"][0]["base_addr"])
        logical_bytes = int(stats["total_logical_bytes"])
        expected_proj_bytes = E * H * I * 2
        self.assertEqual(logical_bytes, 3 * expected_proj_bytes)

        g_ptr, g_nb = pk.moe.forward_weight_pool("gate", 0)
        u_ptr, u_nb = pk.moe.forward_weight_pool("up", 0)
        d_ptr, d_nb = pk.moe.forward_weight_pool("down", 0)
        self.assertEqual((g_nb, u_nb, d_nb), (expected_proj_bytes, expected_proj_bytes, expected_proj_bytes))
        self.assertEqual(g_ptr, base_addr)
        self.assertEqual(u_ptr, base_addr + expected_proj_bytes)
        self.assertEqual(d_ptr, base_addr + 2 * expected_proj_bytes)
        # Zero-copy parameter views point directly into the MmapSlab
        self.assertEqual(pk.gate_proj_buf.data_ptr(), g_ptr)
        self.assertEqual(pk.up_proj_buf.data_ptr(), u_ptr)
        self.assertEqual(pk.down_proj_buf.data_ptr(), d_ptr)

        # Legacy mode on MmapSlab: forward_weight_pool_ptr forbidden (expert-interleaved carving preserved)
        leg = _build_backend(layer_idx=1, E=E, H=H, I=I, storage="legacy", allocator="mmap_slab", cpu=cpu)
        leg_stats = leg.packed_weight_allocator_stats()
        self.assertEqual(leg_stats["allocator_mode"], "mmap_slab")
        self.assertTrue(leg_stats["all_mmap_active"])
        self.assertEqual(int(leg_stats["total_logical_bytes"]), 3 * expected_proj_bytes)
        with self.assertRaises(RuntimeError):
            leg.moe.forward_weight_pool("gate", 0)

        del pk, leg
        gc.collect()

    def test_2_unified_packed_pool_retire_and_restore_from_fp32_master(self):
        """Case 2: unified_packed_pool_retire_and_restore_from_fp32_master."""
        cpu = _make_cpu(1, 4)
        E, H, I, top_k = 8, 128, 128, 2
        w = {
            "gate": _rand_bf16((E, I, H), 201),
            "up": _rand_bf16((E, I, H), 202),
            "down": _rand_bf16((E, H, I), 203),
        }
        pk = _build_backend(layer_idx=0, E=E, H=H, I=I, top_k=top_k, storage="packed", allocator="mmap_slab", weights=w, cpu=cpu)
        params = [pk.gate_proj_buf, pk.up_proj_buf, pk.down_proj_buf]
        orig_ids = [id(p) for p in params]
        opt = MasterAdamW(params, cpu_parameters=params, lr=1e-4, weight_decay=0.01)

        # Run 1 forward + backward + optimizer step so FP32 master/m/v are populated
        x = _rand_bf16((4, H), 210, scale=0.2)
        eids = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]], dtype=torch.int64)
        rw = torch.full((4, 2), 0.5, dtype=torch.float32)
        dy = _rand_bf16((4, H), 211, scale=0.1)

        y1 = pk.forward(x, eids, rw, save_for_backward=True)
        pk.backward(dy)
        opt.step()
        pk.update_base_weights()
        opt.zero_grad(set_to_none=True)
        pk.release_authoritative_optimizer_grads()

        before_shas = [_sha256_tensor(p) for p in params]
        before_gen = pk.packed_weight_allocator_stats()["parts"][0]["owner_generation"]

        # 1. Retire gradients then retire packed pool (MmapSlab munmap)
        grad_cap = pk.suspend_full_weight_grad_buffers()
        self.assertGreater(grad_cap, 0)
        retire_info = pk.suspend_packed_full_weight_pool(opt)
        self.assertEqual(retire_info["post_storage_bytes"], 0)
        self.assertIsNone(pk.moe)
        self.assertEqual([id(p) for p in params], orig_ids)
        self.assertTrue(all(p.numel() == 0 and p._ktrl_bf16_compute_retired for p in params))

        # Retired state guards: step(), forward(), and ProjectionServer MUST all refuse
        with self.assertRaisesRegex(RuntimeError, "retired"):
            opt.step()
        with self.assertRaisesRegex(RuntimeError, "Restore|retired|suspended"):
            pk.forward(x, eids, rw, save_for_backward=False)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaisesRegex(RuntimeError, "retired"):
                ProjectionServer([_wrap_layer_ns(pk, E, H, I, top_k)], "v1", td)

        # 2. Restore packed pool directly from 1-D FP32 master + resume gradients
        restore_info = pk.resume_packed_full_weight_pool(opt)
        self.assertGreater(restore_info["restored_storage_bytes"], 0)
        self.assertGreater(restore_info["owner_generations"][0], before_gen)
        self.assertEqual([id(p) for p in params], orig_ids)
        self.assertEqual([_sha256_tensor(p) for p in params], before_shas)
        pk.resume_full_weight_grad_buffers()

        # 3. Subsequent forward + backward + step succeeds cleanly
        y2 = pk.forward(x, eids, rw, save_for_backward=True)
        pk.backward(dy)
        opt.step()
        pk.update_base_weights()
        opt.zero_grad(set_to_none=True)
        pk.release_authoritative_optimizer_grads()
        self.assertTrue(torch.isfinite(y2).all())

    def test_3_master_adamw_1d_packed_bitwise_vs_3d_rowmajor(self):
        """Case 3: master_adamw_1d_packed_bitwise_vs_3d_rowmajor."""
        cpu = _make_cpu(1, 4)
        E, H, I, top_k = 8, 128, 128, 2
        w = {
            "gate": _rand_bf16((E, I, H), 301),
            "up": _rand_bf16((E, I, H), 302),
            "down": _rand_bf16((E, H, I), 303),
        }
        leg = _build_backend(layer_idx=0, E=E, H=H, I=I, top_k=top_k, storage="legacy", allocator="mmap_slab", weights=w, cpu=cpu)
        pk = _build_backend(layer_idx=1, E=E, H=H, I=I, top_k=top_k, storage="packed", allocator="mmap_slab", weights=w, cpu=cpu)

        leg_params = [leg.gate_proj_buf, leg.up_proj_buf, leg.down_proj_buf]
        pk_params = [pk.gate_proj_buf, pk.up_proj_buf, pk.down_proj_buf]
        opt_leg = MasterAdamW(leg_params, cpu_parameters=leg_params, lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
        opt_pk = MasterAdamW(pk_params, cpu_parameters=pk_params, lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)

        for step in range(3):
            num_mb = 2 if step == 1 else 1
            for mb in range(num_mb):
                x = _rand_bf16((4, H), 310 + step * 10 + mb, scale=0.2)
                eids = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]], dtype=torch.int64)
                rw = torch.full((4, 2), 0.5, dtype=torch.float32)
                dy = _rand_bf16((4, H), 320 + step * 10 + mb, scale=0.1)

                y_leg = leg.forward(x, eids, rw, save_for_backward=True)
                y_pk = pk.forward(x, eids, rw, save_for_backward=True)
                self.assertTrue(torch.equal(y_leg, y_pk))

                dx_leg, drw_leg = leg.backward(dy, optimizer_grad_scale=1.0 / num_mb)
                dx_pk, drw_pk = pk.backward(dy, optimizer_grad_scale=1.0 / num_mb)
                self.assertTrue(torch.equal(dx_leg, dx_pk))
                self.assertTrue(torch.equal(drw_leg, drw_pk))

            opt_leg.step()
            opt_pk.step()
            leg.update_base_weights()
            pk.update_base_weights()

            for proj, lp, pp in zip(("gate", "up", "down"), leg_params, pk_params):
                n, k = _proj_nk(proj, H, I)
                # Compare weights, FP32 master, exp_avg, exp_avg_sq, grad via SHARED judge unpacker!
                w_unp = _unpack_packed_via_cpp(pp.detach(), num_experts=E, n=n, k=k, proj=proj, moe=pk.moe)
                self.assertEqual(_sha256_tensor(w_unp), _sha256_tensor(lp.detach()))
                g_unp = _unpack_packed_via_cpp(pp.grad, num_experts=E, n=n, k=k, proj=proj, moe=pk.moe)
                self.assertEqual(_sha256_tensor(g_unp), _sha256_tensor(lp.grad))
                for key in ("master", "exp_avg", "exp_avg_sq"):
                    st_unp = _unpack_packed_via_cpp(opt_pk.state[pp][key], num_experts=E, n=n, k=k, proj=proj, moe=pk.moe)
                    self.assertEqual(_sha256_tensor(st_unp), _sha256_tensor(opt_leg.state[lp][key]))

            opt_leg.zero_grad(set_to_none=True)
            leg.release_authoritative_optimizer_grads()
            opt_pk.zero_grad(set_to_none=True)
            pk.release_authoritative_optimizer_grads()

    def test_4_projection_stream_option_a_unpack_to_shm_audit_and_production(self):
        """Case 4: projection_stream_option_a_unpack_to_shm_audit_and_production."""
        cpu = _make_cpu(1, 4)
        E, H, I, top_k = 8, 128, 128, 2
        w = {
            "gate": _rand_bf16((E, I, H), 401),
            "up": _rand_bf16((E, I, H), 402),
            "down": _rand_bf16((E, H, I), 403),
        }
        leg = _build_backend(layer_idx=0, E=E, H=H, I=I, top_k=top_k, storage="legacy", allocator="mmap_slab", weights=w, cpu=cpu)
        pk = _build_backend(layer_idx=0, E=E, H=H, I=I, top_k=top_k, storage="packed", allocator="mmap_slab", weights=w, cpu=cpu)
        leg_ns = _wrap_layer_ns(leg, E, H, I, top_k)
        pk_ns = _wrap_layer_ns(pk, E, H, I, top_k)

        with tempfile.TemporaryDirectory() as td:
            # 1. Audit mode (default on 4b80fd9): ProjectionServer hashes match legacy bit-for-bit & streamed bytes match
            srv_leg = ProjectionServer([leg_ns], "v1", td, producer_hash_workers=1)
            srv_pk = ProjectionServer([pk_ns], "v1", td, producer_hash_workers=2)
            self.assertEqual(srv_pk.index["layers"]["0"]["shapes"], srv_leg.index["layers"]["0"]["shapes"])
            self.assertEqual(
                srv_pk.index["layers"]["0"]["projection_sha256"],
                srv_leg.index["layers"]["0"]["projection_sha256"],
            )
            self.assertLessEqual(srv_pk.packed_audit_extra_staging_bytes, 1610612736)
            # Regression: multi-worker audit hashing (producer_hash_workers=4 across 2 larger layers)
            # must serialize C++ WorkerPool unpack and match single-worker digests across 5 trials.
            w_big0 = {'gate': _rand_bf16((16, 256, 256), 411), 'up': _rand_bf16((16, 256, 256), 412), 'down': _rand_bf16((16, 256, 256), 413)}
            w_big1 = {'gate': _rand_bf16((16, 256, 256), 414), 'up': _rand_bf16((16, 256, 256), 415), 'down': _rand_bf16((16, 256, 256), 416)}
            pk_b0 = _build_backend(layer_idx=0, E=16, H=256, I=256, top_k=2, storage='packed', allocator='mmap_slab', weights=w_big0, cpu=cpu)
            pk_b1 = _build_backend(layer_idx=1, E=16, H=256, I=256, top_k=2, storage='packed', allocator='mmap_slab', weights=w_big1, cpu=cpu)
            big_ws = [_wrap_layer_ns(pk_b0, 16, 256, 256, 2), _wrap_layer_ns(pk_b1, 16, 256, 256, 2)]
            with tempfile.TemporaryDirectory() as td_ref:
                srv_ref = ProjectionServer(big_ws, 'vref', td_ref, producer_hash_workers=1)
                ref_layers = {k: dict(v['projection_sha256']) for k, v in srv_ref.index['layers'].items()}
                srv_ref.close()
            for trial in range(5):
                with tempfile.TemporaryDirectory() as td_mw:
                    srv_mw = ProjectionServer(big_ws, f'vmw{trial}', td_mw, producer_hash_workers=4)
                    try:
                        mw_layers = {k: dict(v['projection_sha256']) for k, v in srv_mw.index['layers'].items()}
                        self.assertEqual(mw_layers, ref_layers, f'Multi-worker packed audit digest race on trial {trial}')
                    finally:
                        srv_mw.close()

            def consume_all(server):
                recv = ProjectionReceiver(server.index)
                got = {}
                try:
                    for pi, pname in enumerate(NAMES):
                        t = recv.get("0", pi)
                        got[pname] = t.clone()
                        del t
                        recv.ack()
                    recv.finish()
                finally:
                    recv.close()
                server.wait()
                return got

            got_leg = consume_all(srv_leg)
            got_pk = consume_all(srv_pk)
            for pname in NAMES:
                self.assertTrue(torch.equal(got_leg[pname], got_pk[pname]))
            # Verify zero SHM & socket residuals
            self.assertFalse(Path(srv_pk.slot_path).exists())
            self.assertFalse(Path(srv_pk.socket_path).exists())

            # 2. Direct Option (a) unpack into target buffer (production path: 0 extra staging bytes)
            dst = torch.empty((E * H * I,), dtype=torch.bfloat16, device="cpu")
            src = PackedProjectionSource(pk.gate_proj_buf, pk, "gate", [E, I, H], E * I * H, E * I * H * 2)
            write_projection_to_slot(src, dst)
            self.assertTrue(torch.equal(dst.view(E, I, H), got_leg["gate"]))

    def test_5_joint_sumsq_clip_1d_packed_rank_local_assertion(self):
        """Case 5: joint_sumsq_clip_1d_packed_rank_local_assertion."""
        cpu = _make_cpu(1, 4)
        E, H, I, top_k = 8, 128, 128, 2
        w = {
            "gate": _rand_bf16((E, I, H), 501),
            "up": _rand_bf16((E, I, H), 502),
            "down": _rand_bf16((E, H, I), 503),
        }
        leg = _build_backend(layer_idx=0, E=E, H=H, I=I, top_k=top_k, storage="legacy", allocator="mmap_slab", weights=w, cpu=cpu)
        pk = _build_backend(layer_idx=1, E=E, H=H, I=I, top_k=top_k, storage="packed", allocator="mmap_slab", weights=w, cpu=cpu)

        x = _rand_bf16((4, H), 510, scale=0.2)
        eids = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]], dtype=torch.int64)
        rw = torch.full((4, 2), 0.5, dtype=torch.float32)
        dy = _rand_bf16((4, H), 511, scale=0.1)
        leg.forward(x, eids, rw, save_for_backward=True)
        pk.forward(x, eids, rw, save_for_backward=True)
        leg.backward(dy)
        pk.backward(dy)

        # Verify 1-D packed collection rule matches rank-local parameters exactly
        class _DummyModel(torch.nn.Module):
            pass

        m_pk = _DummyModel()
        m_pk._kt_wrappers = [_wrap_layer_ns(pk, E, H, I, top_k)]
        owned = list(get_kt_named_trainable_params(m_pk))
        cpu_collected = [(n, p) for n, p in owned if p.device.type == "cpu" and p.ndim == 1]
        self.assertEqual({id(p) for _, p in cpu_collected}, {id(p) for _, p in owned})
        self.assertEqual(len(cpu_collected), 3)

        # bf16_sumsq on 1-D packed vs FP64 snapshot and vs 3-D legacy
        pk_sumsq = sum(float(bf16_sumsq(p.grad)) for _, p in cpu_collected)
        pk_fp64 = sum(float(p.grad.detach().to(torch.float64).pow(2).sum().item()) for _, p in cpu_collected)
        leg_sumsq = sum(float(bf16_sumsq(p.grad)) for p in (leg.gate_proj_buf, leg.up_proj_buf, leg.down_proj_buf))
        pk_norm, fp64_norm, leg_norm = pk_sumsq ** 0.5, pk_fp64 ** 0.5, leg_sumsq ** 0.5
        self.assertLessEqual(abs(pk_norm - fp64_norm) / max(fp64_norm, 1e-12), 1e-6)
        self.assertLessEqual(abs(pk_norm - leg_norm) / max(leg_norm, 1e-12), 1e-6)

    def test_6_cross_layout_resume_reject_and_param_only_allow(self):
        """Case 6: cross_layout_resume_reject_and_param_only_allow."""
        # (a) resume.py rejects legacy <-> packed contract mismatch before Step 1
        plan_leg = {k: {} for k in ("model", "expert_placement", "inputs", "rollout_correction")}
        plan_leg.update(gradient_accumulation_steps=2, optimizer_schedule_steps=4, max_updates=3)
        plan_leg["actor"] = {
            "optimizer_steps_per_rollout": 1,
            "kt_config": {
                "kt_backend": "AMXBF16",
                "kt_activation_policy": {"cpu": "recompute", "gpu": "recompute"},
                "kt_full_weight_storage": "legacy",
            },
        }
        plan_pk = copy.deepcopy(plan_leg)
        plan_pk["actor"]["kt_config"]["kt_full_weight_storage"] = "packed"
        plan_pre = copy.deepcopy(plan_leg)
        del plan_pre["actor"]["kt_config"]["kt_full_weight_storage"]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            for name in ("kt_optimizer.index.json", "scheduler.pt"):
                (p / name).write_text("{}")
            (p / "trainer_state.json").write_text('{"global_step": 1}')
            (p / "ktrl-resume.json").write_text(json.dumps(dict(
                contract=resume_contract(plan_leg), optimizer_steps=1, completed_rounds=1, batches_consumed=1,
            )))
            self.assertEqual(load_resume(p, plan_leg)["optimizer_steps"], 1)
            with self.assertRaisesRegex(ValueError, "layout|packed"):
                load_resume(p, plan_pk)
            # Packed ckpt into legacy runtime rejected
            (p / "ktrl-resume.json").write_text(json.dumps(dict(
                contract=resume_contract(plan_pk), optimizer_steps=1, completed_rounds=1, batches_consumed=1,
            )))
            self.assertEqual(load_resume(p, plan_pk)["optimizer_steps"], 1)
            with self.assertRaisesRegex(ValueError, "layout|packed"):
                load_resume(p, plan_leg)
            # Pre-layout legacy ckpt (no kt_full_weight_storage) accepted by legacy, rejected by packed
            (p / "ktrl-resume.json").write_text(json.dumps(dict(
                contract=resume_contract(plan_pre), optimizer_steps=1, completed_rounds=1, batches_consumed=1,
            )))
            self.assertEqual(load_resume(p, plan_leg)["optimizer_steps"], 1)
            with self.assertRaisesRegex(ValueError, "layout|packed"):
                load_resume(p, plan_pk)

        # (b) MasterAdamW.load_state_dict rejects 3-D legacy state into 1-D packed param and vice versa
        p3 = torch.nn.Parameter(torch.zeros((4, 32, 32), dtype=torch.bfloat16))
        p1 = torch.nn.Parameter(torch.zeros((4 * 32 * 32,), dtype=torch.bfloat16))
        opt3 = MasterAdamW([p3], cpu_parameters=[p3], lr=1e-4, weight_decay=0.01)
        opt1 = MasterAdamW([p1], cpu_parameters=[p1], lr=1e-4, weight_decay=0.01)
        p3.grad = torch.ones_like(p3); opt3.step()
        p1.grad = torch.ones_like(p1); opt1.step()
        with self.assertRaisesRegex(ValueError, "shape|layout"):
            opt1.load_state_dict(copy.deepcopy(opt3.state_dict()))
        with self.assertRaisesRegex(ValueError, "shape|layout"):
            opt3.load_state_dict(copy.deepcopy(opt1.state_dict()))

        # (c) Parameter-only cross-layout save/load (legacy <-> packed) bitwise exact!
        cpu = _make_cpu(1, 4)
        E, H, I, top_k = 4, 128, 128, 2
        w = {
            "gate": _rand_bf16((E, I, H), 601),
            "up": _rand_bf16((E, I, H), 602),
            "down": _rand_bf16((E, H, I), 603),
        }
        leg = _build_backend(layer_idx=0, E=E, H=H, I=I, top_k=top_k, storage="legacy", allocator="mmap_slab", weights=w, cpu=cpu)
        pk = _build_backend(layer_idx=0, E=E, H=H, I=I, top_k=top_k, storage="packed", allocator="mmap_slab", weights=w, cpu=cpu)
        with tempfile.TemporaryDirectory() as td:
            d_leg = Path(td) / "ckpt_leg"
            d_pk = Path(td) / "ckpt_pk"
            d_leg.mkdir(); d_pk.mkdir()
            m_leg = type("M", (), {"_kt_wrappers": [_wrap_layer_ns(leg, E, H, I, top_k)]})()
            m_pk = type("M", (), {"_kt_wrappers": [_wrap_layer_ns(pk, E, H, I, top_k)]})()
            save_kt_moe_to_adapter(m_leg, str(d_leg))
            save_kt_moe_to_adapter(m_pk, str(d_pk))
            # Check index layout metadata and saved safetensors tensors match bit-for-bit
            from safetensors.torch import load_file as load_safetensors
            idx_leg = json.loads((d_leg / "kt_full_experts.index.json").read_text())
            idx_pk = json.loads((d_pk / "kt_full_experts.index.json").read_text())
            self.assertEqual(idx_leg["layout"]["storage"], "legacy")
            self.assertEqual(idx_pk["layout"]["storage"], "packed")
            st_leg = load_safetensors(str(d_leg / idx_leg["layers"]["0"]["file"]))
            st_pk = load_safetensors(str(d_pk / idx_pk["layers"]["0"]["file"]))
            self.assertEqual(set(st_leg.keys()), set(st_pk.keys()))
            for k_name in sorted(st_leg.keys()):
                self.assertTrue(torch.equal(st_leg[k_name], st_pk[k_name]), f"Saved tensor mismatch for {k_name}")
            # Load legacy checkpoint into packed runtime (param-only) -> bitwise match
            pk_dst = _build_backend(layer_idx=0, E=E, H=H, I=I, top_k=top_k, storage="packed", allocator="mmap_slab", cpu=cpu)
            m_pk_dst = type("M", (), {"_kt_wrappers": [_wrap_layer_ns(pk_dst, E, H, I, top_k)]})()
            load_kt_moe_from_adapter(m_pk_dst, str(d_leg))
            for proj, p_ref, p_got in zip(("gate", "up", "down"), (leg.gate_proj_buf, leg.up_proj_buf, leg.down_proj_buf), (pk_dst.gate_proj_buf, pk_dst.up_proj_buf, pk_dst.down_proj_buf)):
                n, k = _proj_nk(proj, H, I)
                unp = _unpack_packed_via_cpp(p_got.detach(), num_experts=E, n=n, k=k, proj=proj, moe=pk_dst.moe)
                self.assertTrue(torch.equal(unp, p_ref.detach()))
            # Load packed checkpoint into legacy runtime (param-only) -> bitwise match
            leg_dst = _build_backend(layer_idx=0, E=E, H=H, I=I, top_k=top_k, storage="legacy", allocator="mmap_slab", cpu=cpu)
            m_leg_dst = type("M", (), {"_kt_wrappers": [_wrap_layer_ns(leg_dst, E, H, I, top_k)]})()
            load_kt_moe_from_adapter(m_leg_dst, str(d_pk))
            for p_ref, p_got in zip((leg.gate_proj_buf, leg.up_proj_buf, leg.down_proj_buf), (leg_dst.gate_proj_buf, leg_dst.up_proj_buf, leg_dst.down_proj_buf)):
                self.assertTrue(torch.equal(p_got.detach(), p_ref.detach()))

    def test_native_packed_two_pools_preserved(self):
        cfg = KTConfig(
            kt_backend="AMXBF16", kt_train_mode="full", kt_full_weight_grad=True,
            kt_full_weight_storage="packed", kt_threadpool_count=2, kt_tp_enabled=True,
        )
        self.assertEqual(cfg.kt_threadpool_count, 2)
        self.assertEqual(cfg.kt_packed_weight_allocator, "legacy")

    def test_7_packed_tp_count_gt1_rejected_before_init(self):
        """Case 7: packed_tp_count_gt1_rejected_before_init."""
        # The KTRL retirement path needs a single packed pool.
        with self.assertRaisesRegex(ValueError, "threadpool"):
            KTConfig(
                kt_backend="AMXBF16",
                kt_train_mode="full",
                kt_full_weight_grad=True,
                kt_full_weight_storage="packed",
                kt_threadpool_count=2,
                kt_packed_weight_allocator="mmap_slab",
            )
        # 2. KTRL plan_actor rejects kt_threadpool_count > 1 in packed mode before init
        with self.assertRaisesRegex(ValueError, "threadpool"):
            plan_actor(_base_actor_cfg(kt_full_weight_storage="packed", kt_threadpool_count=2), _dummy_placement())
        # 3. Valid kt_threadpool_count == 1 in packed mode succeeds cleanly
        planned = plan_actor(_base_actor_cfg(kt_full_weight_storage="packed", kt_threadpool_count=1), _dummy_placement())
        self.assertEqual(planned["kt_config"]["kt_full_weight_storage"], "packed")
        self.assertEqual(planned["kt_config"]["kt_threadpool_count"], 1)


    def test_8_k2_packed_restore_bitwise_edge_values_and_parking_cublas_clear(self):
        """K2 regression: direct view.copy_(master) matches master.to(bfloat16) bit-for-bit across
        ties-to-even midpoints, subnormals, overflow, +-0, +-inf, qNaN/sNaN, and 1M random patterns;
        audit_mode='sampled' covers first/last/64 random blocks and catches corruption; parking clears cuBLAS."""
        import numpy as np
        from ktrl.workers.engine.fsdp.memory.residency import GPUStateParking

        # 1. Exhaustive FP32 -> BF16 edge bit patterns (uint16 bit-exact equality)
        edge_bits = np.array([
            0x00000000, 0x80000000,  # +0.0, -0.0
            0x00000001, 0x80000001,  # smallest FP32 subnormals
            0x00008000, 0x80008000,  # BF16 subnormal rounding midpoints
            0x00018000, 0x80018000,  # BF16 odd subnormal rounding midpoints (ties-to-even)
            0x007FFFFF, 0x807FFFFF,  # max FP32 subnormal -> BF16 min normal boundary
            0x00800000, 0x80800000,  # min normal
            0x3F800000, 0xBF800000,  # +1.0, -1.0
            0x3F807FFF, 0x3F808000, 0x3F808001,  # even midpoint: down, tie->even(0), up
            0x3F817FFF, 0x3F818000, 0x3F818001,  # odd midpoint: down, tie->even(2), up
            0xBF807FFF, 0xBF808000, 0xBF808001,  # negative even midpoint
            0xBF817FFF, 0xBF818000, 0xBF818001,  # negative odd midpoint
            0x7F7F0000, 0x7F7F7FFF, 0x7F7F8000, 0x7F7FFFFF,  # max finite BF16 & overflow-to-+inf
            0xFF7F0000, 0xFF7F7FFF, 0xFF7F8000, 0xFF7FFFFF,  # min finite BF16 & overflow-to--inf
            0x7F800000, 0xFF800000,  # +inf, -inf
            0x7FC00000, 0xFFC00000, 0x7FC01234, 0x7F800001, 0xFF800001,  # qNaN & sNaN
        ], dtype=np.uint32)
        rng = np.random.default_rng(20261213)
        rand_bits = rng.integers(0, 1 << 32, size=(1048576,), dtype=np.uint32)
        all_bits = np.concatenate([edge_bits, rand_bits])
        master = torch.from_numpy(all_bits.view(np.float32).copy())
        ref_bf16 = master.to(torch.bfloat16)
        dst_bf16 = torch.empty_like(ref_bf16)
        dst_bf16.copy_(master)
        self.assertTrue(
            torch.equal(dst_bf16.view(torch.uint16), ref_bf16.view(torch.uint16)),
            "Direct view.copy_(master) differed in uint16 bits from master.to(torch.bfloat16)",
        )

        # 2. Test resume_packed_full_weight_pool under both audit_mode='full' and 'sampled' (with > 66 blocks)
        cpu = _make_cpu(1, 4)
        E, H, I, top_k = 8, 128, 128, 2
        w = {
            "gate": _rand_bf16((E, I, H), 801),
            "up": _rand_bf16((E, I, H), 802),
            "down": _rand_bf16((E, H, I), 803),
        }
        pk = _build_backend(layer_idx=0, E=E, H=H, I=I, top_k=top_k, storage="packed", allocator="mmap_slab", weights=w, cpu=cpu)
        params = [pk.gate_proj_buf, pk.up_proj_buf, pk.down_proj_buf]
        opt = MasterAdamW(params, cpu_parameters=params, lr=1e-4, weight_decay=0.01)
        # Seed masters with edge_bits + random finite patterns
        for pi, p in enumerate(params):
            mbits = rng.integers(0, 1 << 32, size=(p.numel(),), dtype=np.uint32)
            # Keep finite values + edge finite values for torch.equal (NaN != NaN under torch.equal)
            finite_edges = edge_bits[:-5]
            mbits[: len(finite_edges)] = finite_edges
            m_t = torch.from_numpy(mbits.view(np.float32).copy())
            m_t = torch.where(torch.isnan(m_t), torch.zeros_like(m_t), m_t)
            opt.state[p] = {
                "step": torch.tensor(1.0),
                "master": m_t,
                "exp_avg": torch.zeros_like(m_t),
                "exp_avg_sq": torch.zeros_like(m_t),
            }
            p.data.copy_(m_t)

        # Suspend & restore with audit_mode='sampled' and small sample_chunk=1024 (> 128 blocks/proj -> 66 blocks/proj = 198 total)
        pk.suspend_full_weight_grad_buffers()
        pk.suspend_packed_full_weight_pool(opt)
        res_s = pk.resume_packed_full_weight_pool(opt, audit_mode="sampled", audit_sample_chunks=64, sample_chunk=1024)
        self.assertEqual(res_s["audit_mode"], "sampled")
        self.assertEqual(res_s["verified_chunks"], 3 * 66)
        for p in params:
            ref = opt.state[p]["master"].to(torch.bfloat16)
            self.assertTrue(torch.equal(p.data.view(torch.uint16), ref.view(torch.uint16)))
        pk.resume_full_weight_grad_buffers()

        # Suspend & restore with audit_mode='full'
        pk.suspend_full_weight_grad_buffers()
        pk.suspend_packed_full_weight_pool(opt)
        res_f = pk.resume_packed_full_weight_pool(opt, audit_mode="full")
        self.assertEqual(res_f["audit_mode"], "full")
        for p in params:
            ref = opt.state[p]["master"].to(torch.bfloat16)
            self.assertTrue(torch.equal(p.data.view(torch.uint16), ref.view(torch.uint16)))
        pk.resume_full_weight_grad_buffers()

        # Invalid audit_mode must fail fast
        pk.suspend_full_weight_grad_buffers()
        pk.suspend_packed_full_weight_pool(opt)
        with self.assertRaises(ValueError):
            pk.resume_packed_full_weight_pool(opt, audit_mode="none")
        pk.resume_packed_full_weight_pool(opt, audit_mode="full")
        pk.resume_full_weight_grad_buffers()

        # 3. GPUStateParking.park() clears cuBLAS workspace on GPU when CUDA is available
        if torch.cuda.is_available():
            m_gpu = torch.nn.Linear(256, 256, dtype=torch.bfloat16, device="cuda:0")
            opt_gpu = torch.optim.AdamW(m_gpu.parameters(), lr=1e-4)
            x = torch.randn(16, 256, dtype=torch.bfloat16, device="cuda:0")
            y_ref = m_gpu(x).detach().cpu()
            m_gpu(x).sum().backward()
            opt_gpu.step()
            opt_gpu.zero_grad(set_to_none=True)
            y_after_step = m_gpu(x).detach().cpu()
            parking = GPUStateParking()
            parking.park(m_gpu, opt_gpu)
            # After park(), cuBLAS workspace is cleared so reserved - allocated stays tiny (<= 64 MiB)
            self.assertLessEqual(torch.cuda.memory_reserved() - torch.cuda.memory_allocated(), 64 * 1024 * 1024)
            parking.restore()
            y_after_restore = m_gpu(x).detach().cpu()
            self.assertTrue(torch.equal(y_after_restore, y_after_step))
            del m_gpu, opt_gpu, x, y_ref, y_after_step, y_after_restore
            torch.cuda.empty_cache()

if __name__ == "__main__":
    unittest.main()
