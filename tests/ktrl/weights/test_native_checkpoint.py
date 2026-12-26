"""Validate native checkpoint publication on CPU without launching a service."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file

from ktrl.weights.receiver.gpu_projection import publish_native_checkpoint


class NativeCheckpointTest(unittest.TestCase):
    def test_tp_publication_and_missing_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shards = {}
            for i, key in enumerate(("gate_proj", "up_proj", "down_proj")):
                dims = (3, 4, 16) if i == 2 else (3, 16, 4)
                shards[key] = (torch.arange(192).reshape(dims) + 300 * i).bfloat16()
            file = root / "layer.safetensors"
            save_file(shards, file)
            meta = dict(file=file.name, size_bytes=file.stat().st_size,
                        shapes={k: list(t.shape) for k, t in shards.items()})
            ck = SimpleNamespace(path=root, index={"layers": {"5": meta}})
            for rank in range(8):
                module = SimpleNamespace(layer_id=5, w13_weight=torch.zeros(3, 4, 4, dtype=torch.bfloat16),
                                         w2_weight=torch.zeros(3, 4, 2, dtype=torch.bfloat16))

                def load(entries):
                    for name, tensor in entries:
                        _, _, layer, _, _, expert, proj, _ = name.split(".")
                        self.assertEqual(layer, "5")
                        if proj == "down_proj":
                            module.w2_weight[int(expert)].copy_(tensor.chunk(8, 1)[rank])
                        else:
                            part = ("gate_proj", "up_proj").index(proj)
                            module.w13_weight[int(expert)].chunk(2, 0)[part].copy_(tensor.chunk(8, 0)[rank])

                args = ([(module, None)], ck, rank, 8)
                self.assertEqual(publish_native_checkpoint(*args, load), (3, 144))
                module.w2_weight.zero_()
                with self.assertRaisesRegex(RuntimeError, "GPU checkpoint mismatch"):
                    publish_native_checkpoint(*args, lambda entries: None)
            with self.assertRaisesRegex(ValueError, "native GPU experts"):
                publish_native_checkpoint([(module, object())], ck, 0, 8, load)
            meta["size_bytes"] += 1
            with self.assertRaisesRegex(ValueError, "Invalid native expert"):
                publish_native_checkpoint(*args, load)
