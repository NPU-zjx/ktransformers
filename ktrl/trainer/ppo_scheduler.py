"""Advance the constant LR schedule once per rollout update, as veRL does."""
from torch.optim.lr_scheduler import LambdaLR


def warmup_factor(rollout, warmup_steps):
    """Linear warmup over whole rollouts, reaching the full LR at rollout `warmup_steps`.

    veRL starts at exactly zero. That would spend a rollout on a no-op update and fail
    the check that a published policy differs from the previous one, so start above zero.
    """
    return 1. if rollout >= warmup_steps else (rollout + 1) / (warmup_steps + 1)


class RolloutScheduler(LambdaLR):
    def __init__(self, optimizer, optimizer_steps_per_rollout, warmup_steps=0):
        self.optimizer_steps_per_rollout = optimizer_steps_per_rollout
        self.optimizer_calls = 0
        self.initializing = True
        super().__init__(optimizer, lambda rollout: warmup_factor(rollout, warmup_steps))
        self.initializing = False

    def step(self, epoch=None):
        if self.initializing:
            return super().step(epoch)
        self.optimizer_calls += 1
        if self.optimizer_calls % self.optimizer_steps_per_rollout == 0:
            return super().step(epoch)
