"""Portable config/parallel lifetime and read-only benchmark integration tests."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from ktrl.weights.publication_hash import projection_digests, resolve_hash_workers
from ktrl.checks.benchmark.benchmark_hash import probe, recommend, candidate_workers
from ktrl.workers.engine.fsdp.config import plan_actor


class HashConfigurationTests(unittest.TestCase):
    def test_public_yaml_cli_resolves_and_records_override(self):
        from configs.test_dry_run import DryRunTest
        fixture = DryRunTest('test_duplicate_keys_and_missing_metadata')
        fixture.setUp()
        try:
            fixture.config['actor_rollout_ref']['actor']['publication'] = {'producer_hash_workers': 12}
            with patch.dict(os.environ, {}, clear=True):
                result = fixture.invoke('--dry-run')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)['actor']['publication']['producer_hash_workers'], 12)
            with patch.dict(os.environ, {'KTRL_PUBLICATION_HASH_WORKERS': '4'}):
                result = fixture.invoke('--dry-run')
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)['actor']['publication']['producer_hash_workers'], 4)
        finally:
            fixture.doCleanups()

    def test_yaml_env_default_and_explicit_rank_value(self):
        placement = {'gpu': {'count': 0}}
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(plan_actor({}, placement)['publication']['producer_hash_workers'], 1)
            configured = {'publication': {'producer_hash_workers': 12}}
            self.assertEqual(plan_actor(configured, placement)['publication']['producer_hash_workers'], 12)
        with patch.dict(os.environ, {'KTRL_PUBLICATION_HASH_WORKERS': '4'}, clear=True):
            planned = plan_actor(configured, placement)['publication']
            self.assertEqual(planned['producer_hash_workers'], 4)
            self.assertEqual(planned['producer_hash_workers_source'], 'environment')

    def test_bad_values_fail_before_runtime(self):
        for value in (0, -1, True, 1.5, 'auto', '8', None, 257):
            with self.subTest(value=value), patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ValueError):
                    plan_actor({'publication': {'producer_hash_workers': value}}, {'gpu': {'count': 0}})
        for raw in ('', 'auto', '0', '-1', '1.5', '2560'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                resolve_hash_workers(environ={'KTRL_PUBLICATION_HASH_WORKERS': raw})
        with self.assertRaises(ValueError):
            plan_actor({'publication': {'typo': 8}}, {'gpu': {'count': 0}})

    def test_threads_above_eight_hash_same_original_objects(self):
        values = [(str(i), bytes([i])*65537) for i in range(19)]
        identities = {key: id(value) for key, value in values}
        def digest(key, value):
            self.assertEqual(id(value), identities[key])
            return hashlib.sha256(value).hexdigest()
        expected = projection_digests(values, digest, 1, with_key=True)
        for workers in (2, 4, 8, 12, 16):
            self.assertEqual(projection_digests(values, digest, workers, with_key=True), expected)

    def test_hash_failure_joins_all_readers(self):
        active, lock = set(), threading.Lock()
        def digest(value):
            with lock:
                active.add(value)
            try:
                if value == 2:
                    raise RuntimeError('bad projection')
                return hashlib.sha256(bytes([value])*32768).hexdigest()
            finally:
                with lock:
                    active.remove(value)
        with self.assertRaisesRegex(RuntimeError, 'bad projection'):
            projection_digests(enumerate(range(20)), digest, 12)
        self.assertFalse(active)
        for workers in (1, 4):
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                projection_digests([('x', b'a'), ('x', b'b')], hashlib.sha256, workers)

    def test_recommend_fewer_threads_within_five_percent(self):
        self.assertEqual(recommend([{'workers': 2, 'median_seconds': 1.04},
                                    {'workers': 4, 'median_seconds': 1.0}]), 2)
        with patch('ktrl.checks.benchmark.benchmark_hash.available_cpus', return_value=24):
            self.assertEqual(candidate_workers(32), [1, 2, 4, 8, 16, 24])

    def test_readonly_probe_and_cli_no_model_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            # File ranges, not tensor deserialization: a real nonuniform binary fixture.
            payload = bytes(range(256))*8192
            weight = folder/'model.safetensors'
            weight.write_bytes(payload)
            before = weight.stat()
            result = probe([weight], sample_bytes=2**20, block_bytes=65536,
                           candidates=[1, 2, 4], repeats=2, budget_seconds=10)
            self.assertEqual(result['status'], 'complete')
            self.assertEqual(result['sampled_bytes'], 2**20)
            self.assertTrue(result['all_sample_digests_match'])
            self.assertEqual(weight.read_bytes(), payload)
            self.assertEqual(weight.stat().st_mtime_ns, before.st_mtime_ns)
            # No Torch/Transformers/Accelerate import or GPU dependency allowed.
            script = '''import sys,runpy
class Guard:
 def find_spec(self, name, *args):
  if name.split('.')[0] in ('torch','transformers','accelerate','kt_kernel'):
   raise AssertionError('runtime import: '+name)
sys.meta_path.insert(0,Guard())
runpy.run_module('ktrl.checks.benchmark.benchmark_hash',run_name='__main__')'''
            report = folder/'report.json'
            command = [sys.executable, '-B', '-c', script, '--model-dir', directory,
                       '--out', str(report), '--workers', '1', '2', '--sample-mib', '1',
                       '--block-mib', '1', '--repeats', '1']
            cli = subprocess.run(command, cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True)
            self.assertEqual(cli.returncode, 0, cli.stderr)
            self.assertTrue(json.loads(report.read_text())['all_sample_digests_match'])
            second = subprocess.run(command, cwd=Path(__file__).resolve().parents[3], capture_output=True, text=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertIn('already exists', second.stderr)

    def test_budget_or_insufficient_ranges_does_not_recommend(self):
        with tempfile.TemporaryDirectory() as directory:
            weight = Path(directory)/'w'
            weight.write_bytes(b'x'*65536)
            result = probe([weight], sample_bytes=65536, block_bytes=65536,
                           candidates=[1, 4], budget_seconds=10)
            self.assertEqual(result['status'], 'inconclusive')
            self.assertIsNone(result['recommended_workers'])
            result = probe([weight], sample_bytes=65536, block_bytes=4096,
                           candidates=[1, 2], budget_seconds=1e-12)
            self.assertEqual(result['completed_rounds'], 0)
            self.assertIsNone(result['recommended_workers'])
