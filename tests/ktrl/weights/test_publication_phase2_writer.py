"""Portable byte-level integration; mocks rank transport and POSIX-only syscalls.

Not a substitute for the real multi-process Gloo/NCCL/Linux gates.
"""
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

try:
    from safetensors.torch import load_file as reference_load_file
except ImportError:
    reference_load_file = None

from ktrl.workers.engine.fsdp.actor.bounded_model_save import save_bounded_model


def read_tensors(path):
    """Independent minimal reader for test F32/BF16/I64 fixture payloads.

    Linux integration also uses the installed safetensors reference reader.
    """
    raw = Path(path).read_bytes()
    header_size = struct.unpack('<Q', raw[:8])[0]
    metadata = json.loads(raw[8:8+header_size])
    payload = raw[8+header_size:]
    dtypes = {'F32': torch.float32, 'BF16': torch.bfloat16, 'I64': torch.int64}
    tensors = {}
    for name, record in metadata.items():
        if name == '__metadata__':
            continue
        start, end = record['data_offsets']
        dtype = dtypes[record['dtype']]
        value = (torch.frombuffer(bytearray(payload[start:end]), dtype=dtype).clone()
                 if start != end else torch.empty(0, dtype=dtype))
        tensors[name] = value.reshape(record['shape'])
    return tensors


class Shard:
    dim = 0


class FakeShard(torch.Tensor):
    @staticmethod
    def __new__(cls, full, local):
        result = torch.Tensor._make_subclass(cls, full, False)
        result.local_value = local
        result.placements = [Shard()]
        result.device_mesh = SimpleNamespace(mesh=torch.tensor([0, 1]))
        return result

    def to_local(self):
        return self.local_value


class WriterIntegrationTests(unittest.TestCase):
    def setUp(self):
        from ktrl.workers.engine.fsdp.actor import bounded_model_save as module
        self.module = module
        mock.patch.object(module.dist, 'get_rank', return_value=0).start()
        mock.patch.object(module.dist, 'get_world_size', return_value=2).start()
        mock.patch.object(module.dist, 'broadcast_object_list').start()

        def all_gather(values, description):
            values[:] = [description, description]

        mock.patch.object(module.dist, 'all_gather_object', side_effect=all_gather).start()
        self.sync = mock.patch.object(module.os, 'fdatasync', create=True).start()
        mock.patch.object(module.os, 'sysconf', return_value=4096, create=True).start()
        mock.patch.object(module.os, 'posix_fadvise', create=True).start()
        mock.patch.object(module.os, 'POSIX_FADV_DONTNEED', 4, create=True).start()
        mock.patch.object(module.os, 'O_DIRECTORY', 0, create=True).start()
        original_open = os.open

        def open_file_or_test_directory(path, flags, *args, **kwargs):
            if Path(path).is_dir():
                # Windows cannot open a directory fd; durability is a Linux gate.
                return original_open(Path(path) / 'model.safetensors', os.O_RDWR)
            return original_open(path, flags, *args, **kwargs)

        mock.patch.object(module.os, 'open', side_effect=open_file_or_test_directory).start()

        def pwrite(fd, data, offset):
            # Deliberate short writes exercise the actual retry loop.
            os.lseek(fd, offset, os.SEEK_SET)
            return os.write(fd, data[:max(1, min(7, len(data)))])

        mock.patch.object(module.os, 'pwrite', side_effect=pwrite, create=True).start()
        self.addCleanup(mock.patch.stopall)

    def save(self, directory, *, optimized, wire):
        original = torch.arange(35, dtype=torch.float32).reshape(7, 5) / 17
        weight = FakeShard(original, original[:4].clone())
        bias = torch.tensor([1, 2, 3], dtype=torch.bfloat16)
        values = dict(weight=weight, bias=bias, counter=torch.tensor(43),
                      empty=torch.empty(0, dtype=torch.float32))
        model = SimpleNamespace(state_dict=lambda **kwargs: values,
                                named_parameters=lambda: iter([('weight', weight), ('bias', bias)]))
        cursor = [0]

        def gather(send, gather_list, dst):
            gather_list[0].copy_(send)
            remote = original[4:].flatten().to(send.dtype)
            chunk = remote[cursor[0]:cursor[0]+send.numel()]
            gather_list[1].zero_()
            gather_list[1][:chunk.numel()].copy_(chunk)
            cursor[0] += send.numel()

        with mock.patch.object(self.module.dist, 'gather', side_effect=gather), mock.patch.dict(
            os.environ, {'KTRL_PUBLICATION_SYNC_BYTES': '128' if optimized else '0',
                         'KTRL_PUBLICATION_REUSE_STAGING': '1' if optimized else '0'}):
            report = save_bounded_model(model, directory, rank_chunk_bytes=32, wire_bf16=wire)
        return report, original

    def test_wire_and_original_dtype_byte_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for wire in (False, True):
                old = root / ('old-' + str(wire))
                new = root / ('new-' + str(wire))
                self.save(old, optimized=False, wire=wire)
                report, original = self.save(new, optimized=True, wire=wire)
                baseline = (old / 'model.safetensors').read_bytes()
                candidate = (new / 'model.safetensors').read_bytes()
                self.assertEqual(hashlib.sha256(baseline).digest(), hashlib.sha256(candidate).digest())
                loaded = read_tensors(new / 'model.safetensors')
                if reference_load_file is not None:
                    reference = reference_load_file(str(new / 'model.safetensors'))
                    self.assertEqual(set(reference), set(loaded))
                    for key in loaded:
                        self.assertEqual(reference[key].dtype, loaded[key].dtype)
                        self.assertTrue(torch.equal(reference[key], loaded[key]))
                self.assertTrue(torch.equal(loaded['weight'], original.bfloat16() if wire else original))
                self.assertEqual(loaded['counter'].item(), 43)
                self.assertEqual(loaded['empty'].numel(), 0)
                self.assertTrue(report['reused_staging'])
                self.assertFalse(list(new.glob('*.tmp')))

    def test_sync_failure_removes_only_own_unpublished_temp(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / 'failed'
            directory.mkdir()
            sentinel = directory / 'unrelated.tmp'
            sentinel.write_text('keep')
            self.sync.side_effect = OSError('injected sync EIO')
            with self.assertRaisesRegex(RuntimeError, 'injected sync EIO'):
                self.save(directory, optimized=True, wire=True)
            self.assertEqual(sentinel.read_text(), 'keep')
            self.assertFalse((directory / 'model.safetensors').exists())
            self.assertEqual(list(directory.glob('*.tmp')), [sentinel])


if __name__ == '__main__':
    unittest.main()
