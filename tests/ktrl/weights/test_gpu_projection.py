"""CPU-only checks for static KT rollout placement and the real shared-memory protocol."""
from datetime import timedelta
import os
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from ktrl.configs.placement import role_placements
from ktrl.weights.receiver.gpu_projection import check_layout, publish_gpu_projections, tp_views
from ktrl.weights.projection_stream import ProjectionReceiver, ProjectionServer


def weights(layer):
    base = torch.arange(4 * 8 * 6, dtype=torch.float32) + 101 * layer
    return NS(layer_idx=layer, gate_proj_buf=base.view(4, 8, 6).bfloat16(),
              up_proj_buf=(-base).view(4, 8, 6).bfloat16(),
              down_proj_buf=(base + 29).view(4, 6, 8).bfloat16())


def consumer(rank, folder, index, skip=False):
    dist.init_process_group("gloo", init_method=(Path(folder) / "gloo").as_uri(),
                            rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        layers = [
            (NS(w13_weight=torch.zeros(4, 8, 6, dtype=torch.bfloat16),
                w2_weight=torch.empty(4, 6, 4, dtype=torch.bfloat16)),
             NS(kt_config=NS(layer_idx=i))) for i in (2, 0)
        ]
        receiver = ProjectionReceiver(index) if rank == 0 else None
        def load_gpu(items):
            for key, value in items:
                model, layers_key, layer, mlp, experts, i, proj, suffix = key.split(".")
                assert (model, layers_key, mlp, experts, suffix) == ("model", "layers", "mlp", "experts", "weight")
                if skip:
                    continue
                dest = {m.kt_config.layer_idx: block for block, m in layers}[int(layer)]
                rows = slice(rank * 4, (rank + 1) * 4)
                if proj == "down_proj":
                    dest.w2_weight[int(i)] = value[:, rows]
                else:
                    offset = {"gate_proj": 0, "up_proj": 4}[proj]
                    dest.w13_weight[int(i), offset:offset+4] = value[rows]

        checked, size = publish_gpu_projections(
            layers, index, receiver, dist.group.WORLD, load_gpu=load_gpu, load_cpu=None
        )
        if receiver:
            receiver.finish()
        assert (checked, size) == (6, 6 * 4 * 4 * 6 * 2)
        for module, method in layers:
            ref = weights(method.kt_config.layer_idx)
            block = slice(rank * 4, (rank + 1) * 4)
            assert torch.equal(module.w13_weight[:, :4], ref.gate_proj_buf[:, block])
            assert torch.equal(module.w13_weight[:, 4:], ref.up_proj_buf[:, block])
            assert torch.equal(module.w2_weight, ref.down_proj_buf[:, :, block])
    finally:
        dist.destroy_process_group()


class GpuExpertTests(unittest.TestCase):
    @unittest.skipUnless(Path("/dev/shm").is_dir() and dist.is_gloo_available(), "needs Gloo and Linux SHM")
    def test_mixed_staging_reuses_storage_and_refreshes_both_projections(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, KTRL_PUBLICATION_STREAM_SLOTS="1"):
            dist.init_process_group("gloo", init_method=(Path(folder) / "gloo").as_uri(),
                                    rank=0, world_size=1, timeout=timedelta(seconds=30))
            self.addCleanup(dist.destroy_process_group)
            src = [weights(0), weights(2)]
            server = ProjectionServer(src, 1, folder, producer_hash_workers=1, mode="production")
            try:
                receiver = ProjectionReceiver(server.index)
                layers = [(NS(w13_weight=torch.empty(2, 16, 6, dtype=torch.bfloat16),
                              w2_weight=torch.empty(2, 6, 8, dtype=torch.bfloat16)),
                           NS(kt_config=NS(layer_idx=w.layer_idx), wrapper=w)) for w in src]
                targets = {m.kt_config.layer_idx: t for t, m in layers}
                saved = []

                def load_gpu(items):
                    for key, tensor in items:
                        _, _, layer, _, _, expert, proj, _ = key.split(".")
                        t = targets[int(layer)]
                        dst = {"gate_proj": t.w13_weight[:, :8], "up_proj": t.w13_weight[:, 8:],
                               "down_proj": t.w2_weight}[proj]
                        dst[int(expert)].copy_(tensor)

                def check_cpu(owner, loader, tensors, count, *args):
                    self.assertEqual(count, 2)
                    for name in ("gate", "up", "down"):
                        self.assertTrue(torch.equal(tensors[name], getattr(owner, name + "_proj_buf")))
                    saved.append((tensors["gate"], tensors["up"]))

                with patch("ktrl.weights.receiver.gpu_projection._load_cpu", side_effect=check_cpu):
                    publish_gpu_projections(layers, server.index, receiver, dist.group.WORLD,
                                            load_gpu=load_gpu, load_cpu=None)
                receiver.finish()
                server.wait(timeout=5)
                self.assertEqual(len(saved), 2)
                self.assertNotEqual(saved[0][0].data_ptr(), saved[0][1].data_ptr())
                for first, second in zip(*saved):
                    self.assertEqual(first.data_ptr(), second.data_ptr())
            finally:
                server.cancel()

    def test_frequency_input_and_budget(self):
        from ktrl.workers.rollout.sglang.config import plan_rollout
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "freq.pt"
            model = dict(architecture="Qwen3MoeForCausalLM", routed_experts_per_moe_layer=4,
                         text_layers=2, path=directory, dtype="bfloat16")
            config = dict(kt_num_gpu_experts=2, kt_expert_placement_strategy="frequency",
                          init_expert_location="freq.pt")
            actor, rollout = role_placements({}, {"rollout": config}, model)
            self.assertEqual(actor["gpu"]["count"], 0)
            self.assertNotIn("ids_inclusive", rollout["gpu"])
            for count in (0, 4):
                with self.assertRaises(ValueError):
                    role_placements({}, {"rollout": dict(config, kt_num_gpu_experts=count)}, model)
            with self.assertRaises(ValueError):
                plan_rollout(config, model, directory, rollout)
            for data in (torch.ones(1, 2, 3).long(), torch.zeros(1, 2, 4).long(),
                         -torch.ones(1, 2, 4).long(), torch.ones(1, 2, 4) * float("nan")):
                torch.save({"logical_count": data}, path)
                with self.assertRaises(ValueError):
                    plan_rollout(config, model, directory, rollout)
            torch.save({"logical_count": torch.tensor([[[1, 8, 1, 1], [1, 6, 7, 9]]])}, path)
            plan = plan_rollout(config, model, directory, rollout)
            self.assertEqual(plan["server_args"]["init_expert_location"], str(path.resolve()))
            self.assertEqual(len(plan["expert_placement"]["activation_sha256"]), 64)
            with self.assertRaises(ValueError):
                plan_rollout(config, model, directory, actor)

    def test_frequency_tp_readback(self):
        source = weights(0)
        for ids in ([], [3], [0, 2, 3], [0, 1, 2, 3]):
            n = len(ids)
            target = NS(w13_weight=torch.empty(n, 8, 6, dtype=torch.bfloat16),
                        w2_weight=torch.empty(n, 6, 4, dtype=torch.bfloat16))
            for proj, tensor in enumerate((source.gate_proj_buf, source.up_proj_buf, source.down_proj_buf)):
                for rank in range(2):
                    _, view = tp_views(target, tensor, proj, rank, 2, torch.tensor(ids, dtype=torch.long))
                    self.assertTrue(torch.equal(view, tensor[ids].chunk(2, dim=2 if proj == 2 else 1)[rank]))

    def test_placement(self):
        model = dict(architecture="Qwen3MoeForCausalLM", routed_experts_per_moe_layer=128)
        roles = {"actor": {"kt_num_gpu_experts": 0}, "rollout": {"kt_num_gpu_experts": 128}}
        actor, rollout = role_placements({}, roles, model)
        self.assertEqual((actor["gpu"]["count"], rollout["gpu"]["count"]), (0, 128))
        self.assertEqual(role_placements({}, {}, model), (actor, actor))
        with self.assertRaises(ValueError):
            role_placements({"expert_placement": {"gpu_experts_per_layer": 0}}, roles, model)
        with self.assertRaises(ValueError):
            role_placements({}, roles, dict(model, architecture="Qwen3_5MoeForConditionalGeneration"))
        for count in range(129):
            with self.subTest(count=count):
                a, r = role_placements({}, {"rollout": {"kt_num_gpu_experts": count}}, model)
                self.assertEqual(a, actor)
                self.assertEqual(r["gpu"]["count"], count)
                self.assertEqual(r["cpu"]["count"], 128 - count)
                self.assertEqual(r["gpu"]["ids_inclusive"], [0, count - 1] if count else None)
                self.assertEqual(r["cpu"]["ids_inclusive"], [count, 127] if count < 128 else None)
        for bad in (-1, 129, True, 3.5):
            with self.assertRaises(ValueError):
                role_placements({}, {"rollout": {"kt_num_gpu_experts": bad}}, model)
        with self.assertRaises(ValueError):
            role_placements({}, {"actor": {"kt_num_gpu_experts": 128}}, model)

    def test_only_gpu_prefix_is_sharded(self):
        src = weights(0)
        for count in (1, 2, 3, 4):
            for rank in range(2):
                module = NS(w13_weight=torch.empty(count, 8, 6, dtype=torch.bfloat16),
                            w2_weight=torch.empty(count, 6, 4, dtype=torch.bfloat16))
                for projection, buf in enumerate((src.gate_proj_buf, src.up_proj_buf, src.down_proj_buf)):
                    target, shard = tp_views(module, buf, projection, rank, 2)
                    target.copy_(shard)
                block = slice(rank * 4, rank * 4 + 4)
                self.assertTrue(torch.equal(module.w13_weight[:, :4], src.gate_proj_buf[:count, block]))
                self.assertTrue(torch.equal(module.w13_weight[:, 4:], src.up_proj_buf[:count, block]))
                self.assertTrue(torch.equal(module.w2_weight, src.down_proj_buf[:count, :, block]))

    def test_nonuniform_mask_rejected_before_write(self):
        gpu = type("UnquantizedFusedMoEMethod", (), {})()
        cfg = NS(method="BF16", kt_enable_dynamic_expert_update=False,
                 gpu_prefill_token_threshold=0, expert_lora_path=None)
        method = NS(kt_config=cfg, gpu_method=gpu, tp_rank=0, num_gpu_experts=2,
                    gpu_experts_mask=torch.tensor([True, False, True, False]))
        with self.assertRaisesRegex(ValueError, "planned static"):
            check_layout(None, method, 0, 2, 2)

    def test_bad_shard(self):
        with self.assertRaises(ValueError):
            tp_views(None, weights(0).gate_proj_buf, 0, 0, 3)

    def test_native_gpu_requires_full_uniform_rollout(self):
        from ktrl.workers.rollout.sglang.config import plan_rollout
        with tempfile.TemporaryDirectory() as folder:
            model = dict(path=folder, dtype="bfloat16", architecture="Qwen3MoeForCausalLM",
                         routed_experts_per_moe_layer=4)
            def plan(count, **extra):
                config = dict(kt_num_gpu_experts=count, **extra)
                _, placement = role_placements({}, {"rollout": config}, model)
                return plan_rollout(config, model, Path(folder), placement)
            self.assertEqual(plan(4)["server_args"]["kt_num_gpu_experts"], 4)
            self.assertNotIn("native_gpu_moe", plan(4, native_gpu_moe=False))
            direct = plan(4, native_gpu_moe=True)
            self.assertTrue(direct["native_gpu_moe"])
            self.assertFalse(direct.get("reuse_cuda_graph", False))
            with self.assertRaisesRegex(ValueError, "reuse_cuda_graph"):
                plan(4, reuse_cuda_graph=True)
            reuse = plan(4, native_gpu_moe=True, reuse_cuda_graph=True)
            self.assertTrue(reuse["reuse_cuda_graph"])
            self.assertNotIn("reuse_cuda_graph", reuse["server_args"])
            self.assertEqual(direct["expert_placement"]["gpu"]["count"], 4)
            self.assertFalse(any(k.startswith("kt_") for k in direct["server_args"]))
            for count in (0, 2):
                with self.assertRaisesRegex(ValueError, "native_gpu_moe"):
                    plan(count, native_gpu_moe=True)
            with self.assertRaises(ValueError):
                plan(4, native_gpu_moe="yes")
            with self.assertRaises(ValueError):
                plan(4, native_gpu_moe=True, kt_weight_path=str(Path(folder).parent))

    def test_native_gpu_refuses_remapped_or_incomplete_layers(self):
        from ktrl.weights.receiver.gpu_projection import native_gpu_layers, layer_id
        model = type("Qwen3MoeForCausalLM", (), {})()
        model.config = NS(num_experts=4, num_hidden_layers=1)
        moe = NS(layer_id=0, num_experts=4, num_local_experts=4, moe_ep_size=1,
                 moe_tp_rank=0, moe_tp_size=2, quant_method=None)
        model.model = NS(layers=[NS(mlp=NS(experts=moe))])
        self.assertEqual(layer_id(*native_gpu_layers(model, 4)[0]), 0)
        with self.assertRaisesRegex(ValueError, "TP layout"):
            check_layout(moe, None, 1, 2, 4)
        for attr,value in (("moe_ep_size", 2), ("layer_id", 1), ("num_local_experts", 3)):
            with patch.object(moe, attr, value), self.assertRaises(ValueError):
                native_gpu_layers(model, 4)
        with self.assertRaises(ValueError):
            native_gpu_layers(model, 2)
        with self.assertRaisesRegex(ValueError, "unshuffled"):
            check_layout(moe, None, 0, 2, 4)

    def test_shuffled_backend_rejected(self):
        gpu = type("UnquantizedFusedMoEMethod", (), {"use_flashinfer_trtllm_moe": True})()
        cfg = NS(method="BF16", kt_enable_dynamic_expert_update=False,
                 gpu_prefill_token_threshold=0, expert_lora_path=None)
        with self.assertRaisesRegex(ValueError, "unshuffled"):
            check_layout(None, NS(kt_config=cfg, gpu_method=gpu), 0, 2, 4)

    @unittest.skipUnless(Path("/dev/shm").is_dir() and dist.is_gloo_available(), "needs Gloo and Linux SHM")
    def test_disconnect_cannot_commit(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(
            os.environ, KTRL_PUBLICATION_STREAM_SLOTS="1", KTRL_PUB_FAULT_STAGE="producer_disconnect",
            KTRL_PUB_FAULT_PROJECTION="1"
        ):
            server = ProjectionServer([weights(0), weights(2)], 1, folder, producer_hash_workers=1, mode="production")
            try:
                with self.assertRaises(mp.ProcessRaisedException) as error:
                    mp.spawn(consumer, args=(folder, server.index), nprocs=2)
                self.assertIn("publish_gpu_projections", str(error.exception))
                self.assertIn("Injected producer disconnect", str(server.error))
            finally:
                server.cancel()
            self.assertFalse(Path(server.index["slot"]).exists())

    @unittest.skipUnless(Path("/dev/shm").is_dir() and dist.is_gloo_available(), "needs Gloo and Linux SHM")
    def test_noop_load_cannot_commit(self):
        with tempfile.TemporaryDirectory() as folder:
            server = ProjectionServer([weights(0), weights(2)], 1, folder, producer_hash_workers=1, mode="production")
            try:
                with self.assertRaisesRegex(mp.ProcessRaisedException, "GPU expert load mismatch"):
                    mp.spawn(consumer, args=(folder, server.index, True), nprocs=2)
            finally:
                server.cancel()
            self.assertFalse(Path(server.index["slot"]).exists())

    @unittest.skipUnless(Path("/dev/shm").is_dir() and dist.is_gloo_available(), "needs Gloo and Linux SHM")
    def test_multirank_stream(self):
        for slots, mode in (("1", "production"), ("2", "audit")):
            with self.subTest(slots=slots), tempfile.TemporaryDirectory() as folder, patch.dict(
                os.environ, KTRL_PUBLICATION_STREAM_SLOTS=slots
            ):
                server = ProjectionServer([weights(0), weights(2)], 1, folder, producer_hash_workers=1, mode=mode)
                try:
                    mp.spawn(consumer, args=(folder, server.index), nprocs=2)
                    server.wait(timeout=5)
                finally:
                    server.cancel()
                self.assertFalse(Path(server.index["slot"]).exists())


if __name__ == "__main__":
    unittest.main()
