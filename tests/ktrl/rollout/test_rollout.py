import json
from pathlib import Path
import tempfile
import unittest

from ktrl.workers.rollout.sglang.smoke import validate_response, verify_replays, wait_ready


class RolloutEvidenceTest(unittest.TestCase):
    def test_publication_fault_targets_rank_zero_and_restores_environment(self):
        import os
        from ktrl.checks.publication_check import _publication_fault
        from ktrl.weights.receiver.serving import _fault_matches

        keys = ("KTRL_PUB_FAULT_STAGE", "KTRL_PUB_FAULT_RANK")
        prior = [os.environ.get(k) for k in keys]
        with self.assertRaisesRegex(RuntimeError, "test teardown"):
            with _publication_fault():
                self.assertTrue(_fault_matches("after_gpu_load", 0))
                self.assertFalse(_fault_matches("after_gpu_load", 1))
                raise RuntimeError("test teardown")
        self.assertEqual([os.environ.get(k) for k in keys], prior)

    def test_publication_worker_resolves_its_own_phase_hooks(self):
        import os
        from importlib.machinery import PathFinder
        from ktrl.trainer.controller.processes import environment

        runtime = dict(cuda_visible_devices=None, library_paths=[], rollout_pythonpath=[])
        with tempfile.TemporaryDirectory() as folder:
            paths = environment(Path(folder), False, runtime)["PYTHONPATH"].split(os.pathsep)
        worker = Path(paths[0])
        self.assertTrue((worker / "sitecustomize.py").is_file())
        hooks = PathFinder.find_spec("phase_hooks", paths)
        self.assertIsNotNone(hooks)
        self.assertEqual(Path(hooks.origin), worker / "phase_hooks.py")

    def test_cold_start_checks_identity_then_opens_control_loop_without_generation(self):
        calls = []
        expected = {"served_model_name": "dedicated", "skip_server_warmup": True}

        class ColdServer:
            def call(self, path, data=None, **kwargs):
                calls.append(path)
                if path == "/v1/models":
                    return {"data": [{"id": "dedicated"}]}
                if path == "/open_session":
                    return data["session_id"]
                if path == "/server_info":
                    return expected

        with tempfile.TemporaryDirectory() as folder:
            wait_ready(ColdServer(), lambda: True, expected, Path(folder))
        self.assertEqual(calls, ["/v1/models", "/open_session", "/close_session", "/server_info"])

    def test_graph_eligibility_alone_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "phase-TP0.json"
            trace = {"rank": 0, "uuid": "gpu0", "pid": 1, "replays": 1, "rows": [
                {"index": 0, "phase": "EXTEND", "tokens": 3},
                {"index": 1, "phase": "DECODE", "tokens": 1, "graph_eligible": True,
                 "graph_replayed": False, "stream_ms": 1.0},
            ]}
            path.write_text(json.dumps(trace))
            with self.assertRaisesRegex(ValueError, "Graph replay"):
                verify_replays(path.parent, 1, 3, 2)
            trace["rows"][1]["graph_replayed"] = True
            path.write_text(json.dumps(trace))
            self.assertEqual(verify_replays(path.parent, 1, 3, 2)[0]["decode_replay_batches"], 1)
            with self.assertRaisesRegex(ValueError, "Missing TP rank"):
                verify_replays(path.parent, 2, 3, 2)

    def test_response_must_match_request_and_native_token_count(self):
        payload = {"rid": "r1", "input_ids": [4], "sampling_params": {"max_new_tokens": 2}}
        response = {"output_ids": [5, 6], "meta_info": {
            "id": "r1", "prompt_tokens": 1, "completion_tokens": 2, "finish_reason": {"type": "length"},
        }}
        self.assertEqual(validate_response(payload, response), [5, 6])
        response["meta_info"]["id"] = "other"
        with self.assertRaisesRegex(ValueError, "match"):
            validate_response(payload, response)
        response["meta_info"].update(id="r1", completion_tokens=1)
        with self.assertRaisesRegex(ValueError, "count"):
            validate_response(payload, response)


class PublicationReceiptTest(unittest.TestCase):
    def setUp(self):
        from ktrl.trainer.controller.publication import wait_publication_receipts

        self.wait = wait_publication_receipts
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.checkpoint = self.root / "checkpoint-4"
        self.paths = [self.root / f"published-v4-rank{i}.json" for i in range(8)]
        self.proofs = [dict(rank=i, version=str(self.checkpoint), actor_step=4, manifest_sha256="abc")
                       for i in range(8)]
        for path, proof in zip(self.paths, self.proofs):
            path.write_text(json.dumps(proof))

    def read(self, timeout=1.0):
        return self.wait(self.root, 4, 8, self.checkpoint, "abc", timeout=timeout)

    def test_ready_receipts_need_no_wait(self):
        self.assertEqual(self.read(timeout=0), self.proofs)

    def test_late_nonzero_rank_atomic_rename(self):
        from unittest.mock import patch

        path = self.paths[1]
        pending = path.rename(self.root / "pending")
        with patch("ktrl.trainer.controller.publication.time.sleep", side_effect=lambda _: pending.rename(path)) as sleep:
            self.assertEqual(self.read(), self.proofs)
            sleep.assert_called_once()

    def test_timeout_names_missing_rank_and_version(self):
        self.paths[7].rename(self.root / "published-v3-rank7.json")
        with self.assertRaisesRegex(TimeoutError, "published-v4-rank7"):
            self.read(timeout=0)

    def test_missing_ranks_share_one_deadline(self):
        from unittest.mock import patch

        pending = self.paths[1].rename(self.root / "pending")
        self.paths[2].unlink()
        with patch("ktrl.trainer.controller.publication.time.monotonic", side_effect=[10, 10.5, 11.1]), \
             patch("ktrl.trainer.controller.publication.time.sleep", side_effect=lambda _: pending.rename(self.paths[1])):
            with self.assertRaisesRegex(TimeoutError, "rank2"):
                self.read()

    def test_malformed_receipt_fails_immediately(self):
        self.paths[1].write_bytes(b"{")
        with self.assertRaises(json.JSONDecodeError):
            self.read(timeout=0)

    def test_wrong_identity_is_never_retried(self):
        for field in self.proofs[1]:
            with self.subTest(field=field):
                self.paths[1].write_text(json.dumps(dict(self.proofs[1], **{field: "wrong"})))
                with self.assertRaisesRegex(RuntimeError, field):
                    self.read(timeout=0)
