import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import torch

from ktrl.trainer.algorithm.rollout_correction import (
    aggregate_drift, correction, drift_stats, freeze_response, loss_terms, rejection_plan, rejection_rules,
)


class RolloutCorrectionTest(unittest.TestCase):
    def test_mask_and_global_stats(self):
        a = torch.tensor([-0.2, -30., -1., -2.])
        b = torch.tensor([-0.1, 0., -1.1, -2.5])
        m = torch.tensor([True, False, True, True])
        events = [drift_stats(x, y, z) for x, y, z in zip(a.chunk(2), b.chunk(2), m.chunk(2))]
        stats = aggregate_drift(events)
        self.assertEqual(stats["rollout_diff_tokens"], 3)
        self.assertAlmostEqual(stats["token_mean_abs_actor_rollout_logp_diff"], 0.7/3)
        diff = (a[m].exp() - b[m].exp()).abs()
        for key in ("mean", "max", "std"):
            self.assertAlmostEqual(stats["training/rollout_probs_diff_" + key], getattr(diff, key)().item())

    def test_skip_old_actor_and_do_not_report_zero(self):
        compute, event = Mock(), Mock()
        row = dict(uid="a", rollout_logprobs=[-1., -2.])
        old = freeze_response(row, torch.arange(2), compute, dict(bypass_mode=True), event)
        compute.assert_not_called()
        event.assert_not_called()
        self.assertEqual(old.tolist(), row["rollout_logprobs"])

    def test_weight_mask_and_detach(self):
        old = torch.tensor([-1., -40., -2.], requires_grad=True)
        b = torch.tensor([-2., 0., -2.], requires_grad=True)
        m = torch.tensor([True, False, True])
        for mode, last in (("sequence", 2.), ("token", 1.)):
            weights, mask = correction(old, b, m, dict(rollout_is=mode, rollout_is_threshold=2.))
            self.assertFalse(weights.requires_grad)
            self.assertEqual(weights.tolist(), [2., 0., last])
            self.assertTrue(torch.equal(m, mask))

    def test_rejected_tokens_removed_from_minibatch_denominator(self):
        config = dict(rollout_is=None, rollout_rs="token_k1", rollout_rs_threshold=2)
        rows = [dict(uid=str(i), rollout_logprobs=[-1., -1.]) for i in range(2)]
        data = SimpleNamespace(rows=rows, entries=[(0,0,0,4),(1,0,0,4)])
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            torch.save(torch.tensor([-10., -1.]), d/"0.pt")
            torch.save(torch.tensor([-8., -9.]), d/"1.pt")
            counts, masks = rejection_plan(data, d, config)
            trainer = SimpleNamespace(rollout_correction=config, rs_counts=counts, rs_masks=masks)
            x = dict(uid="1", ppo_epoch=0, minibatch=0, loss_tokens=4)
            _, mask, denom = loss_terms(trainer, x, torch.zeros(2), torch.ones(2, dtype=torch.bool))
            self.assertEqual(denom, 1)
            self.assertEqual(mask.sum().item(), 0)
            torch.save(torch.tensor([-10., -9.]), d/"0.pt")
            with self.assertRaisesRegex(ValueError, "whole PPO"):
                rejection_plan(data, d, config)

    def test_resolved_clip_applies_to_rollout_ratio(self):
        from ktrl.trainer.algorithm.grpo import clip_options, policy_loss_sum
        # A positive-advantage ratio of 1.24 clips at 1.20 but not at 1.28.
        for high, expected in ((0.20, 0.), (0.28, -1.24)):
            plan = dict(algorithm_params=dict(clip_ratio_low=0.2, clip_ratio_high=high, clip_ratio_c=3.))
            old = torch.tensor([-1.])
            current = (old + torch.tensor(1.24).log()).requires_grad_()
            loss = policy_loss_sum(current, old, torch.tensor(1.), torch.tensor([True]), **clip_options(plan))
            loss.backward()
            self.assertAlmostEqual(current.grad.item(), expected, places=6)

    def test_invalid_rejection_settings(self):
        for mode, threshold in (("token_k1", None), ("seq_max_k1", 2), ("token_k3", "0.5_2"),
                                ("token_k2", -1), ("token_k1", 0.2), (None, 2)):
            with self.assertRaises(ValueError):
                rejection_rules(mode, threshold)
