"""Fixed rollout batches for the Actor, shared by single-turn and multi-turn training.

Rows may carry a response_mask (1 = trained token). A row without one trains on every response token.
"""
import hashlib
import json
import random

import torch
from torch.utils.data import Dataset


def trained_tokens(row):
    """Response tokens that enter the loss: all of them unless a response_mask says otherwise."""
    return sum(int(m) for m in row["response_mask"]) if "response_mask" in row else len(row["response"])


def schedule(rows, minibatch_responses, epochs, *, shuffle=False, seed=42):
    if not rows or len(rows) % minibatch_responses:
        raise ValueError("Rollout batch must contain whole PPO minibatches")
    result = []
    for epoch in range(epochs):
        order = list(range(len(rows)))
        if shuffle:
            random.Random(seed + epoch).shuffle(order)
        for mini, start in enumerate(range(0, len(order), minibatch_responses)):
            indices = order[start:start + minibatch_responses]
            tokens = sum(trained_tokens(rows[i]) for i in indices)
            if tokens <= 0:
                raise ValueError("Response minibatch has no trained tokens")
            result.extend((i, epoch, mini, tokens) for i in indices)
    return result


class FixedRows(Dataset):
    def __init__(self, folder):
        audit = json.loads((folder / "batch-audit.json").read_text(encoding="utf-8"))
        raw = (folder / "fixed-rows.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != audit["fixed_sha256"]:
            raise ValueError("fixed batch changed since the GRPO audit")
        self.rows = json.loads(raw)
        self.valid_tokens = sum(trained_tokens(row) for row in self.rows)
        assert self.valid_tokens == audit["valid_response_tokens"], (
            f"valid_tokens={self.valid_tokens} != audit={audit['valid_response_tokens']}"
        )

    def configure(self, plan, round_index=1):
        self.entries = schedule(
            self.rows,
            plan["actor"]["minibatch_responses"],
            plan["actor"]["ppo_epochs"],
            shuffle=plan["actor"]["shuffle"],
            seed=plan["actor"]["data_loader_seed"] + round_index - 1,
        )

    def __len__(self):
        return len(self.entries) if hasattr(self, "entries") else len(self.rows)

    def __getitem__(self, index):
        if not hasattr(self, "entries"):
            return self.rows[index]
        i, epoch, mini, tokens = self.entries[index]
        return dict(self.rows[i], ppo_epoch=epoch, minibatch=mini, loss_tokens=tokens)


def collate(rows):
    row, = rows
    response = row["response"]
    mask = row.get("response_mask")
    if mask is None:
        mask = [1] * len(response)
    if len(mask) != len(response):
        raise ValueError(f"response_mask length {len(mask)} != response length {len(response)}")
    return {
        "input_ids": torch.tensor([row["prompt"] + response], dtype=torch.long),
        "advantage": torch.tensor(row["advantage"], dtype=torch.float32),
        "response_length": len(response),
        "response_mask": torch.tensor(mask, dtype=torch.bool),
        "uid": row["uid"],
        "rollout_logprobs": torch.tensor(row.get("rollout_logprobs", []), dtype=torch.float32),
        "policy_version": row.get("policy_version"),
        "loss_tokens": row.get("loss_tokens"),
        "ppo_epoch": row.get("ppo_epoch"),
        "minibatch": row.get("minibatch"),
    }


def validate_rows(dataset, plan):
    assert len(dataset.rows) == plan["inputs"]["responses_per_update"]
    assert plan["actor"]["minibatch_responses"] // plan["actor"]["world_size"] == plan["gradient_accumulation_steps"]
    for row in dataset.rows:
        n = len(row["response"])
        assert 0 < n <= plan["inputs"]["max_response_tokens"]
        assert len(row["prompt"]) + n <= plan["inputs"]["context_length"]
        if "response_mask" in row:
            assert len(row["response_mask"]) == n
            assert all(m in (0, 1) for m in row["response_mask"])
