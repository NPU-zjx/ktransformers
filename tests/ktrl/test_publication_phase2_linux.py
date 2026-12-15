"""Real Linux shared-memory publication tests, gated until P0/P1 finishes."""
import hashlib
import json
import os
from pathlib import Path
import socket
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from ktrl.weights import projection_stream as ps


@unittest.skipUnless(os.path.isdir('/dev/shm') and hasattr(os, 'O_NOFOLLOW'), 'Linux shared memory required')
class LinuxProjectionTests(unittest.TestCase):
    def wrappers(self):
        return [SimpleNamespace(layer_idx=layer, wrapper=SimpleNamespace(**{
            name+'_proj_buf': torch.nn.Parameter(torch.arange(128*32*32, dtype=torch.float32)
                                                 .reshape(128, 32, 32).bfloat16()+layer,
                                                 requires_grad=False)
            for name in ps.NAMES})) for layer in range(2)]

    def test_serial_parallel_real_server_receiver_and_full_hash_parity(self):
        wrappers = self.wrappers()
        previous = None
        with tempfile.TemporaryDirectory() as tmp:
            for workers in (1, 2, 4, 8):
                path = Path(tmp) / str(workers)
                receiver = None
                with mock.patch.dict(os.environ, {'KTRL_PUBLICATION_HASH_WORKERS': str(workers)}):
                    index = ps.export_projection_index(wrappers, path, workers)
                try:
                    checksums = {key: row['projection_sha256'] for key, row in index['layers'].items()}
                    if previous is not None:
                        self.assertEqual(checksums, previous)
                    previous = checksums
                    receiver = ps.ProjectionReceiver(index)
                    for wrapper in wrappers:
                        for projection, name in enumerate(ps.NAMES):
                            value = receiver.get(str(wrapper.layer_idx), projection)
                            self.assertTrue(torch.equal(value, getattr(wrapper.wrapper, name+'_proj_buf')))
                            del value
                            receiver.ack()
                    receiver.finish()
                    receiver = None
                    ps.wait_projection_export(path)
                    self.assertFalse(Path(index['slot']).exists())
                    self.assertFalse(Path(index['socket']).exists())
                finally:
                    if receiver is not None:
                        receiver.close()
                    ps.cancel_projection_export(path)

    def test_single_byte_changed_after_source_digest_is_rejected(self):
        wrappers = self.wrappers()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'tampered'
            with mock.patch.dict(os.environ, {'KTRL_PUBLICATION_HASH_WORKERS': '4'}):
                index = ps.export_projection_index(wrappers, path, 2)
            receiver = None
            try:
                with torch.no_grad():
                    wrappers[0].wrapper.gate_proj_buf.view(torch.uint8).flatten()[0] ^= 1
                receiver = ps.ProjectionReceiver(index)
                with self.assertRaisesRegex(RuntimeError, 'content SHA256 mismatch'):
                    receiver.get('0', 0)
            finally:
                if receiver is not None:
                    receiver.close()
                ps.cancel_projection_export(path)
            self.assertFalse(Path(index['slot']).exists())
            self.assertFalse(Path(index['socket']).exists())

    def test_multislot_parity_tamper_validation_and_ownership(self):
        wrappers = self.wrappers()
        with mock.patch.dict(os.environ, {'KTRL_PUBLICATION_STREAM_SLOTS': '1'}):
            with tempfile.TemporaryDirectory() as tmp:
                base_idx = ps.export_projection_index(wrappers, Path(tmp) / 'base', 1)
                expected_checksums = {k: v['projection_sha256'] for k, v in base_idx['layers'].items()}
                ps.cancel_projection_export(Path(tmp) / 'base')

        with tempfile.TemporaryDirectory() as tmp:
            for slots in (2, 3, 4):
                path = Path(tmp) / f'slots_{slots}'
                receiver = None
                env = {
                    'KTRL_PUBLICATION_HASH_WORKERS': '4',
                    'KTRL_PUBLICATION_STREAM_SLOTS': str(slots),
                    'KTRL_PUBLICATION_CONSUMER_HASH_WORKERS': str(slots),
                }
                with mock.patch.dict(os.environ, env):
                    index = ps.export_projection_index(wrappers, path, 2 + slots)
                try:
                    self.assertEqual(index['slot_count'], slots)
                    self.assertEqual(index['transfer_budget_bytes'], slots * index['slot_bytes'])
                    self.assertEqual({k: v['projection_sha256'] for k, v in index['layers'].items()}, expected_checksums)
                    receiver = ps.ProjectionReceiver(index)
                    for wrapper in wrappers:
                        for projection, name in enumerate(ps.NAMES):
                            value = receiver.get(str(wrapper.layer_idx), projection)
                            self.assertTrue(torch.equal(value, getattr(wrapper.wrapper, name + '_proj_buf')))
                            del value
                            receiver.ack()
                    receiver.finish()
                    receiver = None
                    ps.wait_projection_export(path)
                    self.assertFalse(Path(index['slot']).exists())
                    self.assertFalse(Path(index['socket']).exists())
                    self.assertFalse([t for t in threading.enumerate() if t.name.startswith('ktrl-consumer-hash')])
                finally:
                    if receiver is not None:
                        receiver.close()
                    ps.cancel_projection_export(path)

            # Multi-slot trace spans must never violate parent bounds across layer boundaries.
            from ktrl.weights.publication_trace import publication_span
            trace_dir = Path(tmp) / 'trace_k3'
            tpath = Path(tmp) / 'traced_slots_3'
            receiver = None
            tenv = {
                'KTRL_PUBLICATION_HASH_WORKERS': '4',
                'KTRL_PUBLICATION_STREAM_SLOTS': '3',
                'KTRL_PUBLICATION_CONSUMER_HASH_WORKERS': '3',
                'KTRL_PUBLICATION_TRACE_DIR': str(trace_dir),
            }
            with mock.patch.dict(os.environ, tenv):
                tidx = ps.export_projection_index(wrappers, tpath, 77)
                try:
                    receiver = ps.ProjectionReceiver(tidx)
                    with publication_span('expert_load_total', version=77):
                        for wrapper in wrappers:
                            with publication_span('native_projection_layer'):
                                for projection, name in enumerate(ps.NAMES):
                                    value = receiver.get(str(wrapper.layer_idx), projection)
                                    self.assertTrue(torch.equal(value, getattr(wrapper.wrapper, name + '_proj_buf')))
                                    del value
                                    receiver.ack()
                    receiver.finish()
                    receiver = None
                    ps.wait_projection_export(tpath)
                finally:
                    if receiver is not None:
                        receiver.close()
                    ps.cancel_projection_export(tpath)
            trecords = [json.loads(line) for p in trace_dir.glob('publication-*.jsonl') for line in p.read_text().splitlines() if line.strip()]
            by_id = {r['event_id']: r for r in trecords}
            self.assertGreater(len(trecords), 0)
            for r in trecords:
                self.assertEqual(r['status'], 'complete')
                pid = r.get('parent_id')
                if pid is not None:
                    self.assertIn(pid, by_id)
                    self.assertGreaterEqual(r['start_ns'], by_id[pid]['start_ns'])
                    self.assertLessEqual(r['end_ns'], by_id[pid]['end_ns'])

            # Tamper at start (seq=0), middle (seq=2), and end (seq=5) under multi-slot.
            for target_layer, target_proj_idx, target_attr in (
                ('0', 0, 'gate_proj_buf'),
                ('0', 2, 'down_proj_buf'),
                ('1', 2, 'down_proj_buf'),
            ):
                twrappers = self.wrappers()
                path = Path(tmp) / f'tamper_{target_layer}_{target_proj_idx}'
                env = {'KTRL_PUBLICATION_HASH_WORKERS': '4', 'KTRL_PUBLICATION_STREAM_SLOTS': '3'}
                with mock.patch.dict(os.environ, env):
                    index = ps.export_projection_index(twrappers, path, 9)
                receiver = None
                try:
                    with torch.no_grad():
                        getattr(twrappers[int(target_layer)].wrapper, target_attr).view(torch.uint8).flatten()[17] ^= 1
                    receiver = ps.ProjectionReceiver(index)
                    with self.assertRaisesRegex(RuntimeError, 'content SHA256 mismatch'):
                        for w in twrappers:
                            for p in range(3):
                                v = receiver.get(str(w.layer_idx), p)
                                del v
                                receiver.ack()
                finally:
                    if receiver is not None:
                        receiver.close()
                    ps.cancel_projection_export(path)
                self.assertFalse(Path(index['slot']).exists())
                self.assertFalse(Path(index['socket']).exists())
                self.assertFalse([t for t in threading.enumerate() if t.name.startswith('ktrl-consumer-hash')])

            # Producer must reject duplicate fill into an un-ACKed slot.
            ow_path = Path(tmp) / 'overwrite'
            with mock.patch.dict(os.environ, {'KTRL_PUBLICATION_STREAM_SLOTS': '2'}):
                idx = ps.export_projection_index(wrappers, ow_path, 1)
            try:
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                    conn.connect(idx['socket'])
                    stream = conn.makefile('rwb')
                    ps.send(stream, dict(op='hello', version=1, nonce=idx['nonce']))
                    hello = ps.receive(stream)
                    self.assertEqual(hello, dict(op='hello', version=1, slot_count=2))
                    row0_bytes = 128 * 32 * 32 * 2
                    ps.send(stream, dict(op='fill', sequence=0, slot=0, layer='0', projection=0, bytes=row0_bytes))
                    self.assertEqual(ps.receive(stream), dict(op='ready', sequence=0, slot=0, bytes=row0_bytes))
                    ps.send(stream, dict(op='fill', sequence=1, slot=0, layer='0', projection=1, bytes=row0_bytes))
                    stream.close()
                with self.assertRaisesRegex(RuntimeError, 'still owned by un-ACKed transfer'):
                    ps.wait_projection_export(ow_path)
            finally:
                ps.cancel_projection_export(ow_path)

        # Invalid slot/worker combinations rejected.
        for bad_env in (
            {'KTRL_PUBLICATION_STREAM_SLOTS': '0'},
            {'KTRL_PUBLICATION_STREAM_SLOTS': '5'},
            {'KTRL_PUBLICATION_STREAM_SLOTS': '1', 'KTRL_PUBLICATION_CONSUMER_HASH_WORKERS': '2'},
        ):
            with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, bad_env):
                with self.assertRaises(ValueError):
                    ps.export_projection_index(wrappers, Path(tmp) / 'bad', 1)


if __name__ == '__main__':
    unittest.main()
