"""Run with torchrun --standalone --nproc_per_node=2 tests/ktrl/engine/memory/test_gradient_parking.py."""
import os
from types import SimpleNamespace
import unittest

import torch
import torch.distributed as dist

from ktrl.workers.engine.fsdp.optim.gradient_accumulation import GradientAccumulationTrainerMixin


class Driver:
    def get_batch_samples(self, samples):
        return samples, None

    def training_step(self, model, inputs, num_items=None):
        loss = model(inputs["x"]).float().square().mean()
        loss.backward()
        return loss.detach()


class Trainer(GradientAccumulationTrainerMixin, Driver):
    def __init__(self, dtype, mode):
        self.gradient_accumulation_dtype = str(dtype).split(".")[-1]
        self.args = SimpleNamespace(accelerator_config=SimpleNamespace(
            gradient_accumulation_kwargs={"sync_each_batch": True}))
        self.accelerator = SimpleNamespace(is_fsdp2=True, sync_gradients=True)
        self.events = []
        cfg = {} if mode == "off" else dict(gradient_parking=dict(
            enabled=True, overlap=mode == "overlap", min_sequence_length=8, chunk_size_mb=1))
        self.evidence = SimpleNamespace(plan={"actor": cfg}, event=self.event)

    def event(self, phase, **kw):
        self.events.append(dict(phase=phase, **kw))


class TestLookahead(unittest.TestCase):
    def test_only_before_long_and_inside_update(self):
        for mode in ("off", "sync", "overlap"):
            t = Trainer(torch.float32, mode)
            samples = [{"input_ids": torch.zeros(1, n)} for n in (8, 1, 8, 9)]
            batch, _ = t.get_batch_samples(samples)
            targets = [i for i, row in enumerate(batch) if row.get("_park_for_next")]
            self.assertEqual(targets, [1, 2] if mode == "overlap" else [])


@unittest.skipUnless(torch.cuda.is_available() and "LOCAL_RANK" in os.environ, "run under torchrun on CUDA")
class TestShards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")

    @classmethod
    def tearDownClass(cls):
        dist.destroy_process_group()

    def _train(self, dtype, mode):
        from torch.distributed.fsdp import fully_shard
        torch.manual_seed(7)
        model = torch.nn.Sequential(torch.nn.Linear(1536, 1536), torch.nn.GELU(),
                                    torch.nn.Linear(1536, 128)).to(device="cuda", dtype=dtype)
        fully_shard(model[0])
        fully_shard(model)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
        trainer = Trainer(dtype, mode)
        torch.manual_seed(123 + dist.get_rank())
        states = []
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            inputs = [dict(input_ids=torch.zeros(1, n), x=torch.randn(n, 1536, device="cuda", dtype=dtype))
                      for n in (4, 9, 8, 6)]
            batches, _ = trainer.get_batch_samples(inputs)
            for batch in batches:
                trainer.training_step(model, batch)
                states.extend(p.grad.to_local().detach().cpu() for p in model.parameters())
            opt.step()
            for p in model.parameters():
                for slot in (p, opt.state[p]["exp_avg"], opt.state[p]["exp_avg_sq"]):
                    states.append(slot.to_local().detach().cpu())
        joins = [e for e in trainer.events if e["phase"] == "gradient_rejoin"]
        self.assertEqual(len(joins), 0 if mode == "off" else 4)
        if mode == "overlap":
            print("overlap", dtype, dist.get_rank(), [(e.get("prefetched"), e.get("in_backward"))
                                                      for e in trainer.events], flush=True)
        return states

    def test_missing_gradient_and_stale_copy(self):
        from ktrl.workers.engine.fsdp.memory.gradient_parking import GradientParking

        for mode in ("sync", "overlap"):
            trainer = Trainer(torch.float32, mode)
            parking = GradientParking(trainer.evidence.plan["actor"]["gradient_parking"])
            model = torch.nn.Linear(16, 16, device="cuda")

            def backward(model, inputs, num_items):
                loss = model.weight.sum()
                if inputs["bias"]:
                    loss = loss + model.bias.sum()
                loss.backward()
                return loss.detach()

            parking.run(backward, model, dict(input_ids=torch.empty(1, 2), bias=True),
                        None, trainer.event, next_long=True)
            # A changed tensor must not silently reuse a stale prefetched copy.
            model.weight.grad.add_(2)
            parking.run(backward, model, dict(input_ids=torch.empty(1, 8), bias=False),
                        None, trainer.event)
            self.assertTrue(torch.equal(model.weight.grad, torch.full_like(model.weight, 4)))
            self.assertTrue(torch.equal(model.bias.grad, torch.ones_like(model.bias)))
            self.assertEqual(trainer.events[-2]["prefetched"], int(mode == "overlap"))
            self.assertEqual(trainer.events[-1]["shards"], 2)
            self.assertFalse(parking.prefetched)

    def test_failed_backward_discards_prefetched_shards(self):
        from ktrl.workers.engine.fsdp.memory.gradient_parking import GradientParking

        model = torch.nn.Linear(16, 16, device="cuda")
        cfg = Trainer(torch.float32, "overlap").evidence.plan["actor"]["gradient_parking"]
        parking = GradientParking(cfg)
        batch = {"input_ids": torch.zeros(1, 4)}
        def event(*args, **kwargs):
            pass

        failure = RuntimeError("injected after first prefetch")

        def fail(model, inputs, num_items):
            model.weight.sum().backward()
            self.assertIn(model.weight, parking.prefetched)
            raise failure

        with self.assertRaises(RuntimeError) as caught:
            parking.run(fail, model, batch, None, event, next_long=True)
        self.assertIs(caught.exception, failure)
        self.assertFalse(parking.prefetched)
        for p in model.parameters():
            self.assertFalse(p._post_accumulate_grad_hooks)

        # Discard the failed step. A fresh accumulation must not see its data.
        model.zero_grad(set_to_none=True)

        def backward(model, inputs, num_items):
            (model.weight.sum() * 3).backward()

        parking.run(backward, model, {"input_ids": torch.zeros(1, 8)}, None, event)
        self.assertTrue(torch.equal(model.weight.grad, torch.full_like(model.weight, 3)))

    def test_different_thresholds_per_rank(self):
        # One rank parks, another bypasses. The collective order must not change.
        from torch.distributed.fsdp import fully_shard
        for mode in ("sync", "overlap"):
            trainer = Trainer(torch.float32, mode)
            model = torch.nn.Linear(32, 32, device="cuda", bias=False)
            fully_shard(model)
            lengths = [2, 9 if dist.get_rank() == 0 else 3]
            inputs = [dict(input_ids=torch.empty(1, n), x=torch.ones(n, 32, device="cuda"))
                      for n in lengths]
            expected = []
            for sample in inputs:
                model.zero_grad(set_to_none=True)
                Driver().training_step(model, sample)
                expected.append(model.weight.grad.to_local().clone())
            model.zero_grad(set_to_none=True)
            for sample in trainer.get_batch_samples(inputs)[0]:
                trainer.training_step(model, sample)
            self.assertTrue(torch.equal(model.weight.grad.to_local(), expected[0] + expected[1]))
            self.assertEqual(len(trainer.events), 2 if dist.get_rank() == 0 else 0)

    def test_shards_and_adam(self):
        for dtype in (torch.bfloat16, torch.float32):
            ref = self._train(dtype, "off")
            for mode in ("sync", "overlap"):
                actual = self._train(dtype, mode)
                self.assertEqual(len(actual), len(ref))
                for i, (got, expected) in enumerate(zip(actual, ref)):
                    self.assertTrue(torch.equal(got, expected), (dtype, mode, i))
                print("exact", dtype, mode, "rank", dist.get_rank(), len(actual), flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
