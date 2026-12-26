"""Fixed Actor batches shared by single-turn and multi-turn training."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from ktrl.workers.engine.fsdp.actor.actor_batch import FixedRows, collate, validate_rows


PLAN = dict(
    actor=dict(minibatch_responses=2, ppo_epochs=2, shuffle=True, data_loader_seed=5, world_size=2),
    gradient_accumulation_steps=1,
    inputs=dict(responses_per_update=4, max_response_tokens=6, context_length=9),
)


def make_rows(masks=None):
    rows = [dict(uid=f"u{i}", prompt=[1, 2, 3], response=list(range(10, 13 + i)), advantage=i - 1.5,
                 rollout_logprobs=[-0.5] * (3 + i), policy_version="v0") for i in range(4)]
    for row, mask in zip(rows, masks or []):
        row["response_mask"] = mask
    return rows


class ActorBatchTest(unittest.TestCase):
    MASKS = [[1, 0, 1], [0, 0, 0, 1], [1, 1, 1, 1, 1], [0, 1, 0, 1, 0, 1]]

    def load(self, rows, *, valid=None, tamper=False):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder, raw = Path(temp.name), json.dumps(rows).encode()
        if valid is None:
            valid = sum(sum(r.get("response_mask", [1] * len(r["response"]))) for r in rows)
        (folder / "fixed-rows.json").write_bytes(raw + b" " * tamper)
        (folder / "batch-audit.json").write_text(json.dumps(dict(
            fixed_sha256=hashlib.sha256(raw).hexdigest(), valid_response_tokens=valid)), encoding="utf-8")
        return FixedRows(folder)

    def test_missing_mask_equals_full_mask(self):
        plain, full = self.load(make_rows()), self.load(make_rows([[1] * (3 + i) for i in range(4)]))
        self.assertEqual(plain.valid_tokens, full.valid_tokens)
        for data in (plain, full):
            data.configure(PLAN, 2)
        self.assertEqual(plain.entries, full.entries)
        self.assertEqual(len(plain), 8)
        for a, b in zip(map(collate, ([row] for row in plain)), map(collate, ([row] for row in full))):
            self.assertEqual(a.keys(), b.keys())
            for key in a:
                same = torch.equal(a[key], b[key]) if isinstance(a[key], torch.Tensor) else a[key] == b[key]
                self.assertTrue(same, key)

    def test_loss_tokens_count_only_trained_tokens(self):
        data = self.load(make_rows(self.MASKS))
        self.assertEqual(data.valid_tokens, 2 + 1 + 5 + 3)
        data.configure(PLAN)
        trained = {f"u{i}": sum(mask) for i, mask in enumerate(self.MASKS)}
        for start in range(0, len(data), 2):
            pair = [data[start], data[start + 1]]
            self.assertEqual({row["loss_tokens"] for row in pair}, {sum(trained[row["uid"]] for row in pair)})
        batch = collate([data[0]])
        self.assertEqual(batch["response_mask"].dtype, torch.bool)
        self.assertEqual(int(batch["response_mask"].sum()), trained[batch["uid"]])
        self.assertEqual(batch["input_ids"].shape, (1, 3 + batch["response_length"]))

    def test_seed_changes_with_the_round(self):
        data, orders = self.load(make_rows()), []
        for index in range(1, 7):
            data.configure(PLAN, index)
            orders.append(tuple(entry[0] for entry in data.entries))
        self.assertGreater(len(set(orders)), 1)
        self.assertEqual(orders[1][:4], orders[0][4:])  # Seeds are data_loader_seed + round - 1 + epoch.

    def test_changed_or_miscounted_batch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "changed since"):
            self.load(make_rows(), tamper=True)
        with self.assertRaisesRegex(AssertionError, "audit"):
            self.load(make_rows(self.MASKS), valid=18)

    def test_invalid_masks_are_rejected(self):
        validate_rows(self.load(make_rows(self.MASKS)), PLAN)
        with self.assertRaisesRegex(ValueError, "response_mask length"):
            collate([dict(make_rows()[0], response_mask=[1])])
        for mask in ([1, 1], [2, 0, 0]):
            with self.subTest(mask=mask), self.assertRaises(AssertionError):
                validate_rows(self.load(make_rows([mask])), PLAN)

    def test_minibatch_without_trained_tokens_is_rejected(self):
        data = self.load(make_rows([[0] * (3 + i) for i in range(4)]))
        with self.assertRaisesRegex(ValueError, "no trained tokens"):
            data.configure(PLAN)


if __name__ == "__main__":
    unittest.main()
