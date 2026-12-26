"""Pure-CPU unit tests for Phase 4 K4-0 multi-turn integration (T1, T2, T3, chunked logprob, observer)."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

from collections import namedtuple

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from ktrl.trainer.algorithm.grpo import outcome_advantages, policy_loss_sum
from ktrl.trainer.multiturn.chunked_logprob import ChunkedLinearTokenLogProbs, compute_chunked_response_logprobs
from ktrl.trainer.multiturn.continuous_token import (
    QwenContinuousTokenBuilder,
    ct_merge_assistant_token,
    ct_merge_context_msg,
)
from ktrl.trainer.multiturn.observer import (
    ALLOCATOR_OBSERVER_EXPECTED_SHA256,
    emit_observer_config,
    load_allocator_observer_module,
    require_formal_observer_level,
)


def _reference_contract_grpo_loss(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantage: torch.Tensor,
    mask: torch.Tensor,
    *,
    clip_low: float = 0.2,
    clip_high: float = 0.2,
    dual_clip: float = 3.0,
) -> torch.Tensor:
    """Hand-written pure-torch FP32 reference matching p0b-formal-v1.1 contract."""
    m = mask.bool()
    if not m.any():
        return (logp.float() * 0.0).sum()
    lp = logp.float()[m]
    olp = old_logp.detach().float()[m]
    adv = advantage.float().expand_as(logp)[m]
    ratio = torch.exp(torch.clamp(lp - olp, min=-20.0, max=20.0))
    pg1 = -adv * ratio
    pg2 = -adv * torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
    pg_clip = torch.maximum(pg1, pg2)
    pg_dual = torch.where(adv < 0.0, torch.minimum(pg_clip, -adv * dual_clip), pg_clip)
    return pg_dual.sum()


_Output = namedtuple("_Output", "logits")  # A pytree, so that FSDP2 can hook the root output like a HF ModelOutput.


class _TinyCausalLM(torch.nn.Module):
    """The attributes compute_chunked_response_logprobs relies on. 53 rows split unevenly over two ranks."""

    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(53, 16)
        self.model.norm = torch.nn.LayerNorm(16)
        self.lm_head = torch.nn.Linear(16, 53, bias=False)

    def forward(self, input_ids, use_cache=False, logits_to_keep=None):
        hidden = self.model.norm(self.model.embed_tokens(input_ids))
        return _Output(self.lm_head(hidden if logits_to_keep is None else hidden[:, logits_to_keep]))


def _fsdp2_gradient_worker(rank: int, directory: str) -> None:
    """Every rank holds different samples, so a missing cross-rank sum cannot cancel out."""
    from torch.distributed.fsdp import fully_shard
    from torch.distributed.tensor import init_device_mesh

    dist.init_process_group("gloo", init_method=f"file://{directory}/rendezvous", rank=rank, world_size=2)
    try:
        torch.manual_seed(7)
        reference, model = _TinyCausalLM(), _TinyCausalLM()
        model.load_state_dict(reference.state_dict())
        batches = [(torch.randint(0, 53, (1, 24 + 9 * r)), 11 + 6 * r) for r in range(2)]
        weights = [torch.randn(n) for _, n in batches]
        temperature = 0.7

        dense = []
        for (ids, n), weight in zip(batches, weights):
            logp = (reference(ids).logits[0, -n - 1:-1] / temperature).log_softmax(-1)
            dense.append((logp.gather(1, ids[0, -n:, None]).squeeze(1) * weight).sum())
        torch.stack(dense).mean().backward()  # FSDP2 averages over ranks.

        # As in the Actor. The default keeps root weights unsharded and never reaches the DTensor branch.
        fully_shard(model, mesh=init_device_mesh("cpu", (2,)), reshard_after_forward=True)
        ids, n = batches[rank]
        logp = compute_chunked_response_logprobs(model, ids, n, chunk_size=5, temperature=temperature)
        assert hasattr(model.lm_head.weight, "full_tensor"), "lm_head must be sharded again after the forward"
        (logp * weights[rank]).sum().backward()
        wanted = dict(reference.named_parameters())
        for name, parameter in model.named_parameters():
            torch.testing.assert_close(parameter.grad.full_tensor(), wanted[name].grad, atol=1e-6, rtol=1e-5,
                                       msg=lambda text, name=name: f"rank {rank} {name}: {text}")
    finally:
        dist.destroy_process_group()


class TestP4K0Multiturn(unittest.TestCase):
    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "Gloo is required")
    def test_two_rank_fsdp2_gradients_match_dense_reference(self):
        """lm_head.weight is read outside the module forward, so its gradient must be summed over ranks explicitly."""
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(_fsdp2_gradient_worker, args=(directory,), nprocs=2, join=True)

    def test_t3_grpo_loss_formula_matches_contract_fp32(self):
        """T3: synthetic tensor check covering dual-clip, zero-advantage, variable masks, clip_high=0.2."""
        torch.manual_seed(20261213)
        scenarios = [
            # Mixed positive/negative/zero advantages, variable masks, extreme ratios triggering dual-clip
            (64, 1.5, torch.arange(64) % 3 != 0, 0.2, 0.2, 3.0),
            (64, -1.5, torch.arange(64) % 2 == 0, 0.2, 0.2, 3.0),
            (64, 0.0, torch.ones(64, dtype=torch.bool), 0.2, 0.2, 3.0),
            (17, -2.0, torch.tensor([True, False] * 8 + [True]), 0.2, 0.2, 3.0),
            (32, 0.75, torch.zeros(32, dtype=torch.bool), 0.2, 0.2, 3.0),
        ]
        for length, adv_val, mask, cl, ch, dc in scenarios:
            old = torch.randn(length, dtype=torch.float32) * 2.0 - 3.0
            # Include large positive and negative log-ratio shifts to hit upper clip, lower clip, and dual clip (3.0)
            shift = torch.linspace(-2.5, 2.5, length, dtype=torch.float32)
            lp1 = (old + shift).clone().detach().requires_grad_(True)
            lp2 = (old + shift).clone().detach().requires_grad_(True)
            adv = torch.tensor(adv_val, dtype=torch.float32)

            got = policy_loss_sum(lp1, old, adv, mask, clip_low=cl, clip_high=ch, dual_clip=dc)
            ref = _reference_contract_grpo_loss(lp2, old, adv, mask, clip_low=cl, clip_high=ch, dual_clip=dc)

            denom = max(1.0, abs(float(ref.item())))
            rel_err = abs(float(got.item()) - float(ref.item())) / denom
            self.assertLessEqual(rel_err, 1e-6, f"loss mismatch: got={got.item()}, ref={ref.item()}, rel={rel_err}")

            got.backward()
            ref.backward()
            torch.testing.assert_close(lp1.grad, lp2.grad, atol=1e-6, rtol=1e-6)
            self.assertEqual(int(lp1.grad[~mask].count_nonzero().item()), 0)

        # Verify clip_high=0.2 differs from default 0.28 when ratio=1.24 and adv>0!
        old = torch.tensor([-2.0], dtype=torch.float32)
        lp = torch.tensor([-2.0 + float(torch.log(torch.tensor(1.24)))], dtype=torch.float32)
        adv = torch.tensor(1.0, dtype=torch.float32)
        m = torch.tensor([True])
        l_020 = policy_loss_sum(lp, old, adv, m, clip_low=0.2, clip_high=0.2, dual_clip=3.0).item()
        l_028 = policy_loss_sum(lp, old, adv, m, clip_low=0.2, clip_high=0.28, dual_clip=3.0).item()
        self.assertAlmostEqual(l_020, -1.20, places=5)
        self.assertAlmostEqual(l_028, -1.24, places=5)

    def test_t3_global_token_mean_multi_sequence_variable_masks(self):
        """Verify global token-mean across multiple sequences with different masked token counts."""
        torch.manual_seed(7)
        seqs = [
            (torch.randn(20, requires_grad=True), torch.randn(20), torch.tensor(0.8), torch.arange(20) < 7),
            (torch.randn(35, requires_grad=True), torch.randn(35), torch.tensor(-1.2), (torch.arange(35) % 4) == 0),
            (torch.randn(15, requires_grad=True), torch.randn(15), torch.tensor(0.0), torch.ones(15, dtype=torch.bool)),
            (torch.randn(28, requires_grad=True), torch.randn(28), torch.tensor(0.4), (torch.arange(28) % 3) != 0),
        ]
        total_masked = sum(int(m.sum().item()) for _, _, _, m in seqs)
        total_got = sum(
            policy_loss_sum(lp, olp, adv, m, clip_low=0.2, clip_high=0.2, dual_clip=3.0)
            for lp, olp, adv, m in seqs
        ) / total_masked
        total_ref = sum(
            _reference_contract_grpo_loss(lp.detach(), olp, adv, m, clip_low=0.2, clip_high=0.2, dual_clip=3.0)
            for lp, olp, adv, m in seqs
        ) / total_masked
        rel_err = abs(float(total_got.item()) - float(total_ref.item())) / max(1.0, abs(float(total_ref.item())))
        self.assertLessEqual(rel_err, 1e-6)

    def test_chunked_linear_logprobs_matches_dense_forward_and_backward(self):
        """ChunkedLinearTokenLogProbs forward + backward matches dense F.linear + log_softmax."""
        torch.manual_seed(42)
        t_len, hidden_dim, vocab_size = 317, 64, 521
        h1 = torch.randn(t_len, hidden_dim, dtype=torch.float32, requires_grad=True)
        w1 = torch.randn(vocab_size, hidden_dim, dtype=torch.float32, requires_grad=True)
        h2 = h1.detach().clone().requires_grad_(True)
        w2 = w1.detach().clone().requires_grad_(True)
        labels = torch.randint(0, vocab_size, (t_len,), dtype=torch.long)
        mask = (torch.arange(t_len) % 5) != 0
        old = torch.randn(t_len, dtype=torch.float32) - 4.0
        adv = torch.tensor(-0.75, dtype=torch.float32)

        got_lp = ChunkedLinearTokenLogProbs.apply(h1, w1, labels, 100, 1.0)
        dense_logits = torch.nn.functional.linear(h2, w2)
        ref_lp = dense_logits.log_softmax(-1).gather(1, labels[:, None]).squeeze(1)

        torch.testing.assert_close(got_lp, ref_lp, atol=1e-5, rtol=1e-5)

        loss_got = policy_loss_sum(got_lp, old, adv, mask, clip_low=0.2, clip_high=0.2, dual_clip=3.0) / mask.sum()
        loss_ref = policy_loss_sum(ref_lp, old, adv, mask, clip_low=0.2, clip_high=0.2, dual_clip=3.0) / mask.sum()
        loss_got.backward()
        loss_ref.backward()

        torch.testing.assert_close(h1.grad, h2.grad, atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(w1.grad, w2.grad, atol=1e-5, rtol=1e-4)
        self.assertEqual(int(h1.grad[~mask].count_nonzero().item()), 0)

    def test_observer_fail_closed_and_config_emission(self):
        """Observer fails closed when SEVENTASK_OBSERVER_LEVEL != formal and emits veRL-compatible JSONL."""
        old_level = os.environ.pop("SEVENTASK_OBSERVER_LEVEL", None)
        try:
            with self.assertRaises(RuntimeError):
                require_formal_observer_level()
            os.environ["SEVENTASK_OBSERVER_LEVEL"] = "audit"
            with self.assertRaises(RuntimeError):
                require_formal_observer_level()
            os.environ["SEVENTASK_OBSERVER_LEVEL"] = "formal"
            self.assertEqual(require_formal_observer_level(), "formal")
            with tempfile.TemporaryDirectory() as tmp:
                p = emit_observer_config(Path(tmp), role="driver", client_semaphore_cap=32)
                rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["observer_level"], "formal")
                self.assertIs(rows[0]["collective_audit_dispatch_mode"], False)
                self.assertEqual(rows[0]["client_semaphore_cap"], 32)
                self.assertIs(rows[0]["heavy_profiler"], False)
        finally:
            if old_level is None:
                os.environ.pop("SEVENTASK_OBSERVER_LEVEL", None)
            else:
                os.environ["SEVENTASK_OBSERVER_LEVEL"] = old_level


if __name__ == "__main__":
    unittest.main()
