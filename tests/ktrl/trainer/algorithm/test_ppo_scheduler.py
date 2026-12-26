import unittest
import torch
from ktrl.trainer.algorithm.ppo_scheduler import RolloutScheduler

class SchedulerTest(unittest.TestCase):
    def test_tick_once_per_rollout_and_resume(self):
        p=torch.nn.Parameter(torch.ones(1))
        o=torch.optim.AdamW([p],lr=1e-6)
        s=RolloutScheduler(o,4)
        for i in range(4):
            p.grad=torch.ones(1);o.step();s.step()
            self.assertEqual(s.last_epoch,(i+1)//4)
        state=s.state_dict()
        other=RolloutScheduler(o,4);other.load_state_dict(state)
        for i in range(4):
            p.grad=torch.ones(1);o.step();other.step()
        self.assertEqual(other.last_epoch,2)
        self.assertEqual(other.optimizer_calls,8)

    def test_warmup_counts_rollouts_and_survives_resume(self):
        p=torch.nn.Parameter(torch.ones(1))
        def build():
            o=torch.optim.AdamW([p],lr=1.)
            return o,RolloutScheduler(o,2,warmup_steps=3)
        def rollout(o,s):
            used=[]
            for _ in range(2):
                used.append(o.param_groups[0]["lr"]);p.grad=torch.ones(1);o.step();s.step()
            return used
        o,s=build()
        self.assertEqual([rollout(o,s) for _ in range(2)],[[.25]*2,[.5]*2])
        resumed,other=build()
        resumed.load_state_dict(o.state_dict());other.load_state_dict(s.state_dict())
        self.assertEqual([rollout(resumed,other) for _ in range(3)],[[.75]*2,[1.]*2,[1.]*2])
