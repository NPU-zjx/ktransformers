import json
from pathlib import Path
import tempfile
import unittest

import torch
import torch.nn as nn
import torch.utils.checkpoint as cp

from ktrl.workers.engine.fsdp.diagnostics.train_breakdown import TrainBreakdownProfiler


class _MockAttn(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(self, hidden_states=None, **_kwargs):
        return self.proj(hidden_states), None


class _MockMLP(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc = nn.Linear(dim, dim, bias=False)

    def forward(self, hidden_states):
        return self.fc(torch.relu(hidden_states))


class _MockDecoderLayer(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = _MockAttn(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _MockMLP(dim)

    def forward(self, hidden_states):
        res = hidden_states
        h = self.norm1(hidden_states)
        h, _ = self.self_attn(hidden_states=h, use_cache=False)
        hidden_states = res + h
        res = hidden_states
        h = self.norm2(hidden_states)
        hidden_states = res + self.mlp(h)
        return hidden_states


class _MockModel(nn.Module):
    def __init__(self, layers=3, dim=8):
        super().__init__()
        self.embed = nn.Embedding(32, dim)
        self.layers = nn.ModuleList([_MockDecoderLayer(dim) for _ in range(layers)])
        self.head = nn.Linear(dim, 16, bias=False)

    def forward(self, ids, use_checkpoint=True):
        h = self.embed(ids)
        for layer in self.layers:
            if use_checkpoint:
                h = cp.checkpoint(layer, h, use_reentrant=False)
            else:
                h = layer(h)
        return self.head(h)


class TrainBreakdownTests(unittest.TestCase):
    def test_bit_exact_gradients_and_recompute_breakdown(self):
        torch.manual_seed(7)
        ref = _MockModel(layers=3, dim=8)
        probe = _MockModel(layers=3, dim=8)
        probe.load_state_dict(ref.state_dict())

        ids = torch.tensor([[1, 5, 9, 12]])
        profiler = TrainBreakdownProfiler(probe)
        self.assertEqual(profiler.layer_count, 3)

        # Forward outside profiler phase (e.g. old_logp freeze) must record zero hooks.
        with torch.no_grad():
            probe(ids, use_checkpoint=False)
        self.assertEqual(profiler.state.records['forward']['attention'], [])

        ref_loss = ref(ids, use_checkpoint=True).square().mean()
        ref_loss.backward()

        profiler.begin_forward(uid='u0', optimizer_step=0, ppo_epoch=0, minibatch=0)
        out = probe(ids, use_checkpoint=True)
        profiler.end_forward()
        loss = out.square().mean()
        self.assertTrue(torch.equal(loss.detach(), ref_loss.detach()))

        profiler.begin_backward()
        loss.backward()

        with tempfile.TemporaryDirectory() as tmp:
            jsonl = Path(tmp) / 'train-breakdown-rank0.jsonl'
            rec = profiler.end_backward_and_record(jsonl, rank=0, microbatch=1)
            opt = profiler.record_optimizer_step(
                jsonl, rank=0, optimizer_step=1, start_ns=100, end_ns=350, grad_norm=0.42
            )
            lines = [json.loads(line) for line in jsonl.read_text(encoding='utf-8').splitlines()]

        self.assertEqual(len(lines), 2)
        self.assertEqual(rec['entry_type'], 'microbatch')
        self.assertEqual(opt['entry_type'], 'optimizer')
        self.assertAlmostEqual(opt['optimizer_wall_s'], 250 / 1e9)
        self.assertEqual(rec['unclosed_forward_hooks'], 0)
        self.assertEqual(rec['unclosed_backward_hooks'], 0)

        for stage in ('forward', 'backward_recompute', 'backward_grad'):
            for kind in ('attention', 'moe'):
                bucket = rec['stages'][stage][kind]
                self.assertEqual(bucket['calls'], 3, (stage, kind))
                self.assertGreaterEqual(bucket['wall_sum_s'], bucket['wall_union_s'])
                self.assertGreater(bucket['wall_union_s'], 0.0)

        for (n1, p1), (n2, p2) in zip(ref.named_parameters(), probe.named_parameters()):
            self.assertEqual(n1, n2)
            self.assertTrue(torch.equal(p1.grad, p2.grad), f'Gradient mismatch on {n1}')

        profiler.remove()


if __name__ == '__main__':
    unittest.main()
