import hashlib
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest import mock

from ktrl.weights.publication_hash import projection_digests
from ktrl.weights.publication_sync import BoundedSync, merge_ranges, subtract_ranges
from ktrl.weights.publication_trace import publication_span, trace_errors


class ProjectionHashTests(unittest.TestCase):
    def test_parallel_matches_serial_without_copy(self):
        values = [(str(i), memoryview(bytes([i]) * 8193)) for i in range(17)]
        digest = lambda value: hashlib.sha256(value).hexdigest()
        expected = projection_digests(values, digest, 1)
        for workers in (2, 4, 8):
            self.assertEqual(projection_digests(values, digest, workers), expected)

    def test_worker_failure_waits_for_all_readers(self):
        active = set()
        lock = threading.Lock()

        def digest(value):
            with lock:
                active.add(value)
            try:
                if value == 1:
                    raise RuntimeError('injected hash failure')
                time.sleep(0.01)
                return str(value)
            finally:
                with lock:
                    active.remove(value)

        with self.assertRaisesRegex(RuntimeError, 'injected hash'):
            projection_digests([(i, i) for i in range(10)], digest, 4)
        self.assertFalse(active)
        self.assertFalse([t for t in threading.enumerate() if t.name.startswith('ktrl-publication-hash')])

    def test_invalid_workers_and_duplicate_keys(self):
        for workers in (0, 257, True, 1.5):
            with self.assertRaises(ValueError):
                projection_digests([], str, workers)
        for workers in (1, 4):
            with self.assertRaises(ValueError):
                projection_digests([('same', 1), ('same', 2)], str, workers)


class SyncTests(unittest.TestCase):
    def setUp(self):
        self.sync = mock.patch('ktrl.weights.publication_sync.os.fdatasync', create=True).start()
        self.fsync = mock.patch('ktrl.weights.publication_sync.os.fsync').start()
        self.advise = mock.patch('ktrl.weights.publication_sync.os.posix_fadvise', create=True).start()
        self.advice_flag = mock.patch('ktrl.weights.publication_sync.os.POSIX_FADV_DONTNEED', 4, create=True).start()
        self.addCleanup(mock.patch.stopall)

    def test_nonmonotonic_writes_never_advise_unwritten_holes(self):
        writer = BoundedSync(17, 8192, page_bytes=4096)
        writer.record_write(0, 4096)
        writer.record_write(8192, 4096)
        writer.maybe_sync()
        ranges = [(call.args[1], call.args[2]) for call in self.advise.call_args_list]
        self.assertEqual(ranges, [(0, 4096), (8192, 4096)])
        with self.assertRaisesRegex(RuntimeError, 'unwritten holes'):
            writer.finish(12288)
        self.fsync.assert_not_called()
        writer.record_write(4096, 4096)
        writer.finish(12288)
        self.assertEqual(writer.written, [(0, 12288)])

    def test_partial_page_rewrite_and_tail(self):
        writer = BoundedSync(17, 1, page_bytes=4096)
        writer.record_write(0, 100)
        writer.maybe_sync()
        self.advise.assert_not_called()
        writer.record_write(100, 8092)
        writer.maybe_sync()
        self.assertEqual(writer.advised, [(0, 8192)])
        self.advise.reset_mock()
        writer.record_write(4100, 10)
        writer.maybe_sync()
        self.advise.assert_called_once_with(17, 4096, 4096, 4)
        writer.record_write(8192, 31)
        writer.finish(8223)
        self.assertEqual(self.advise.call_args.args, (17, 0, 0, 4))

    def test_threshold_and_sync_failure_do_not_falsely_mark_clean(self):
        writer = BoundedSync(17, 8192, page_bytes=4096)
        writer.record_write(0, 4096)
        writer.maybe_sync()
        self.sync.assert_not_called()
        writer.record_write(4096, 4096)
        self.sync.side_effect = OSError('injected EIO')
        with self.assertRaises(OSError):
            writer.maybe_sync()
        self.assertEqual(writer.pending_bytes, 8192)
        self.assertEqual(writer.advised, [])
        self.advise.assert_not_called()

    def test_reclaim_disabled_still_syncs(self):
        writer = BoundedSync(17, 1, reclaim=False, page_bytes=4096)
        writer.record_write(0, 4)
        writer.maybe_sync()
        writer.finish(4)
        self.sync.assert_called_once()
        self.fsync.assert_called_once()
        self.advise.assert_not_called()

    def test_ranges(self):
        self.assertEqual(merge_ranges([(8, 12), (0, 4), (4, 8)]), [(0, 12)])
        self.assertEqual(subtract_ranges([(0, 12)], [(2, 4), (8, 10)]), [(0, 2), (4, 8), (10, 12)])


class TraceTests(unittest.TestCase):
    def test_nested_and_failed_events_and_worker_parent(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {'KTRL_PUBLICATION_TRACE_DIR': tmp}):
            def digest(value):
                with publication_span('hash-child', bytes=len(value)):
                    return hashlib.sha256(value).hexdigest()
            with publication_span('parent'):
                projection_digests([(0, b'abc'), (1, b'def')], digest, 2)
                with self.assertRaises(ValueError):
                    with publication_span('failed'):
                        raise ValueError('injected')
            records = [json.loads(line) for p in Path(tmp).glob('*.jsonl') for line in p.read_text().splitlines()]
        self.assertEqual(len(records), 4)
        parent = next(r for r in records if r['name'] == 'parent')
        for row in records:
            self.assertGreaterEqual(row['end_ns'], row['start_ns'])
            if row is not parent:
                self.assertEqual(row['parent_id'], parent['event_id'])
        self.assertEqual(next(r for r in records if r['name'] == 'failed')['status'], 'failed')

    def test_trace_failure_preserves_original_exception(self):
        before = trace_errors()
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / 'file'
            bad.write_text('not a directory')
            with mock.patch.dict(os.environ, {'KTRL_PUBLICATION_TRACE_DIR': str(bad)}), mock.patch('sys.stderr'):
                with self.assertRaisesRegex(ValueError, 'original'):
                    with publication_span('failure'):
                        raise ValueError('original')
        self.assertEqual(trace_errors(), before+1)


if __name__ == '__main__':
    unittest.main()
