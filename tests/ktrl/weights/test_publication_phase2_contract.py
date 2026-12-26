"""Phase 2 (phase2-publish-v1) unit tests for A1/A2, D1-D4 defect fixes, and env-gated fault hooks."""

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from safetensors.torch import load_file, save_file
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import Shard, distribute_tensor

from ktrl.trainer.controller.service import monitor_publication_failure
from ktrl.weights import identity as pub_id
from ktrl.weights import nonexpert_shm as ne_shm
from ktrl.weights import projection_stream as ps
from ktrl.workers.engine.fsdp.actor.bounded_model_save import save_bounded_model
from ktrl.workers.engine.fsdp.config import plan_actor


def _shm_save_worker(rank, directory, nonce):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method="file://" + directory + "/rendezvous", rank=rank, world_size=2)
    try:
        mesh = init_device_mesh("cpu", (2,))
        model = torch.nn.Module()
        original = (torch.arange(35, dtype=torch.float32).view(7, 5) / 17.0).contiguous()
        model.register_parameter("weight", torch.nn.Parameter(distribute_tensor(original, mesh, [Shard(0)])))
        model.register_parameter("bias", torch.nn.Parameter(torch.tensor([1.0, 2.0, 3.0], dtype=torch.bfloat16)))
        model.register_buffer("counter", torch.tensor(43, dtype=torch.int64))

        disk_dir = Path(directory) / "disk_out"
        shm_dir = Path(directory) / "shm_out"
        rep_disk = save_bounded_model(model, disk_dir, rank_chunk_bytes=32, wire_bf16=True, transport="disk")
        rep_shm = save_bounded_model(
            model, shm_dir, rank_chunk_bytes=32, wire_bf16=True, transport="shm", nonce=nonce
        )
        if rank == 0:
            assert rep_disk["bytes"] == rep_shm["bytes"]
            assert rep_shm["transport"] == "shm"
            assert not list(shm_dir.glob("model*.safetensors"))
            desc = json.loads((shm_dir / "kt_nonexpert_shm.index.json").read_text(encoding="utf-8"))
            st = ne_shm.stat_nonexpert_shm(desc)
            assert (st.st_mode & 0o777) == 0o600
            disk_loaded = load_file(str(disk_dir / "model.safetensors"))
            shm_loaded = {}
            with ne_shm.iter_nonexpert_shm_tensors(desc) as gen:
                for k, t in gen:
                    shm_loaded[k] = t.clone()
            assert set(disk_loaded.keys()) == set(shm_loaded.keys())
            for k in disk_loaded:
                assert torch.equal(disk_loaded[k], shm_loaded[k]), f"Bitwise mismatch on {k}"
            assert ne_shm.cleanup_nonexpert_shm(shm_dir) is True
            assert not Path(desc["shm_path"]).exists()
            assert ne_shm.cleanup_nonexpert_shm(shm_dir) is False
    finally:
        dist.destroy_process_group()


class Phase2ConfigTests(unittest.TestCase):
    def test_publication_mode_and_nonexpert_transport_defaults_and_validation(self):
        placement = {"gpu": {"count": 0}}
        with mock.patch.dict(os.environ, {}, clear=True):
            default_pub = plan_actor({}, placement)["publication"]
            self.assertEqual(default_pub["mode"], "audit")
            self.assertEqual(default_pub["nonexpert_transport"], "disk")

            a1_cfg = {
                "retire_cpu_gradients_during_rollout": True,
                "exclusive_cpu_packed_weights": True,
                "stream_cpu_expert_publication": True,
                "publication": {"mode": "production", "nonexpert_transport": "disk"},
            }
            a1_pub = plan_actor(a1_cfg, placement)["publication"]
            self.assertEqual(a1_pub["mode"], "production")
            self.assertEqual(a1_pub["nonexpert_transport"], "disk")

            a2_cfg = dict(a1_cfg, publication={"mode": "production", "nonexpert_transport": "shm"})
            a2_pub = plan_actor(a2_cfg, placement)["publication"]
            self.assertEqual(a2_pub["mode"], "production")
            self.assertEqual(a2_pub["nonexpert_transport"], "shm")

            # shm without stream_cpu_expert_publication=true rejected
            with self.assertRaisesRegex(ValueError, "stream_cpu_expert_publication"):
                plan_actor({"publication": {"mode": "production", "nonexpert_transport": "shm"}}, placement)

            for bad_mode in ("fast", "prod", None, True, 0):
                with self.assertRaises(ValueError):
                    plan_actor({"publication": {"mode": bad_mode}}, placement)

            for bad_tr in ("nccl", "ram", None, False):
                with self.assertRaises(ValueError):
                    plan_actor({"publication": {"nonexpert_transport": bad_tr}}, placement)


@unittest.skipUnless(os.path.isdir("/dev/shm") and hasattr(os, "O_NOFOLLOW"), "Linux /dev/shm required")
class Phase2ProductionStreamAndShmTests(unittest.TestCase):
    def _wrappers(self):
        return [
            SimpleNamespace(
                layer_idx=layer,
                wrapper=SimpleNamespace(
                    **{
                        name + "_proj_buf": torch.nn.Parameter(
                            torch.arange(16 * 32 * 32, dtype=torch.float32).reshape(16, 32, 32).bfloat16() + layer,
                            requires_grad=False,
                        )
                        for name in ps.NAMES
                    }
                ),
            )
            for layer in range(2)
        ]

    def test_production_projection_stream_single_and_multislot_no_hash_threads(self):
        wrappers = self._wrappers()
        with tempfile.TemporaryDirectory() as tmp:
            for slots in (1, 4):
                path = Path(tmp) / f"prod_slots_{slots}"
                receiver = None
                with mock.patch.dict(os.environ, {"KTRL_PUBLICATION_STREAM_SLOTS": str(slots)}):
                    index = ps.export_projection_index(wrappers, path, slots, mode="production")
                try:
                    self.assertEqual(index["publication_mode"], "production")
                    self.assertEqual(index["integrity_mode"], "inventory_only")
                    for meta in index["layers"].values():
                        self.assertEqual(meta["projection_sha256"], {"gate": None, "up": None, "down": None})
                    receiver = ps.ProjectionReceiver(index)
                    self.assertIsNone(receiver.executor)
                    for wrapper in wrappers:
                        for proj_idx, name in enumerate(ps.NAMES):
                            val = receiver.get(str(wrapper.layer_idx), proj_idx)
                            self.assertTrue(torch.equal(val, getattr(wrapper.wrapper, name + "_proj_buf")))
                            del val
                            receiver.ack()
                    receiver.finish()
                    receiver = None
                    ps.wait_projection_export(path)
                    self.assertFalse(Path(index["slot"]).exists())
                    self.assertFalse(Path(index["socket"]).exists())
                    self.assertFalse([t for t in threading.enumerate() if t.name.startswith("ktrl-consumer-hash")])
                finally:
                    if receiver is not None:
                        receiver.close()
                    ps.cancel_projection_export(path)

    def test_f2_env_fault_producer_disconnect_cleans_shm_and_socket(self):
        wrappers = self._wrappers()
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ("audit", "production"):
                path = Path(tmp) / f"f2_{mode}"
                env = {
                    "KTRL_PUBLICATION_STREAM_SLOTS": "2",
                    "KTRL_PUB_FAULT_STAGE": "producer_disconnect",
                    "KTRL_PUB_FAULT_PROJECTION": "2",
                }
                with mock.patch.dict(os.environ, env):
                    index = ps.export_projection_index(wrappers, path, 1, mode=mode)
                receiver = None
                try:
                    receiver = ps.ProjectionReceiver(index)
                    with self.assertRaises(RuntimeError):
                        for w in wrappers:
                            for p in range(3):
                                v = receiver.get(str(w.layer_idx), p)
                                del v
                                receiver.ack()
                finally:
                    if receiver is not None:
                        receiver.close()
                    ps.cancel_projection_export(path)
                self.assertFalse(Path(index["slot"]).exists())
                self.assertFalse(Path(index["socket"]).exists())

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "Gloo required")
    def test_a2_bounded_model_save_shm_bitwise_matches_disk_and_cleans_up(self):
        nonce = "0123456789abcdef0123456789abcdef"
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(_shm_save_worker, args=(directory, nonce), nprocs=2, join=True)
        self.assertFalse(Path(ne_shm.NONEXPERT_SHM_PREFIX + nonce).exists())

    def test_manifest_audit_vs_production_and_f3b_inventory_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ("audit", "production"):
                path = Path(tmp) / mode
                path.mkdir()
                save_file(
                    {
                        "model.layers.0.self_attn.q_proj.weight": torch.ones((4, 4), dtype=torch.bfloat16),
                        "model.layers.0.mlp.gate.weight": torch.zeros((2, 4), dtype=torch.bfloat16),
                    },
                    str(path / "model.safetensors"),
                )
                (path / "trainer_state.json").write_text(json.dumps({"global_step": 1}))
                (path / "kt_full_experts.index.json").write_text(
                    json.dumps(
                        {
                            "transport": ps.PROTOCOL,
                            "publication_mode": mode,
                            "integrity_mode": "sha256" if mode == "audit" else "inventory_only",
                            "version": 1,
                            "nonce": "a" * 32,
                            "layers": {
                                "0": {
                                    "shapes": {
                                        "gate_proj": [2, 4, 4],
                                        "up_proj": [2, 4, 4],
                                        "down_proj": [2, 4, 4],
                                    },
                                    "projection_sha256": {"gate": None, "up": None, "down": None},
                                }
                            },
                        }
                    )
                )
                msha = pub_id.build_manifest(path, mode=mode)
                manifest = json.loads((path / "publication-manifest.json").read_text())
                self.assertEqual(manifest["publication_mode"], mode)
                self.assertEqual(manifest["publication_inventory"]["nonexpert_count"], 2)
                if mode == "production":
                    self.assertIsNone(manifest["files"]["model.safetensors"]["sha256"])
                else:
                    self.assertIsNotNone(manifest["files"]["model.safetensors"]["sha256"])
                self.assertEqual(pub_id.validate_manifest(path), (1, msha))

                # F3b: drop a non-router non-expert tensor -> rejected in BOTH audit and production!
                save_file(
                    {"model.layers.0.mlp.gate.weight": torch.zeros((2, 4), dtype=torch.bfloat16)},
                    str(path / "model.safetensors"),
                )
                with self.assertRaises(ValueError):
                    pub_id.validate_manifest(path)


class Phase2SupervisorLivenessTests(unittest.TestCase):
    def test_d4_sigkill_worker_detected_under_1s_and_kills_group(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            # Spawn a tiny live parent sleeper (representing SGLang server group) and a sacrificial TP worker
            parent = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(30)", "--served-model-name", "owned-d4-test"],
                start_new_session=True,
            )
            worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
            try:
                (folder / "launch.json").write_text(json.dumps({"name": "owned-d4-test"}))
                (folder / "tp-worker-rank1.pid").write_text(
                    json.dumps({"rank": 1, "pid": worker.pid, "pgid": parent.pid})
                )
                stop = threading.Event()
                t = threading.Thread(target=monitor_publication_failure, args=(folder, parent.pid, stop), daemon=True)
                t.start()
                time.sleep(0.15)
                t_kill = time.monotonic()
                os.kill(worker.pid, signal.SIGKILL)
                worker.wait(timeout=2)
                parent.wait(timeout=3)
                elapsed = time.monotonic() - t_kill
                t.join(timeout=2)
                self.assertLessEqual(elapsed, 1.0, f"SIGKILL fail-stop took {elapsed:.3f}s (> 1.0s)")
                sup = json.loads((folder / "failure-supervisor.json").read_text())
                self.assertEqual(sup["signal"], "SIGKILL")
                self.assertEqual(sup["dead_workers"][0]["pid"], worker.pid)
            finally:
                stop.set()
                for proc in (worker, parent):
                    if proc.poll() is None:
                        try:
                            os.kill(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        proc.wait(timeout=2)


if __name__ == "__main__":
    unittest.main()
