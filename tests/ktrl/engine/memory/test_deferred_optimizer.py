"""Run with torchrun --standalone --nproc_per_node=1 tests/ktrl/engine/memory/test_deferred_optimizer.py (or 2)."""
import gc
import os
import unittest

import torch
import torch.distributed as dist

from ktrl.trainer.resume import verify_optimizer_state
from ktrl.workers.engine.fsdp.memory.residency import GPUStateParking, local_tensor
from ktrl.workers.engine.fsdp.optim.master_adamw import MasterAdamW


# shard dtype, persistent FP32 master, Adam m/v dtype
PRECISION = {
    "bf16": (torch.bfloat16, False, torch.bfloat16),
    "bf16_master": (torch.bfloat16, True, torch.float32),
    "fp32": (torch.float32, True, torch.float32),
}


def slots(optimizer):
    return [v for state in optimizer.state.values() for v in state.values()
            if torch.is_tensor(v) and v.device.type == "cuda"]


def storage_bytes(tensors):
    return [local_tensor(t).untyped_storage().nbytes() for t in tensors]


@unittest.skipUnless(torch.cuda.is_available() and "LOCAL_RANK" in os.environ, "run under torchrun on CUDA")
class TestDeferredOptimizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")

    @classmethod
    def tearDownClass(cls):
        dist.destroy_process_group()

    def _build(self, precision):
        from torch.distributed.fsdp import fully_shard

        dtype, master, moments = PRECISION[precision]
        torch.manual_seed(7)
        model = torch.nn.Sequential(torch.nn.Linear(1024, 1024), torch.nn.GELU(),
                                    torch.nn.Linear(1024, 128)).to(device="cuda", dtype=dtype)
        fully_shard(model[0])
        fully_shard(model)
        optimizer = MasterAdamW(model.parameters(), lr=1e-3, gpu_keep_fp32_master=master, gpu_adam_state_dtype=moments)
        return model, optimizer, dtype

    def _backward(self, model, dtype, gradients=None):
        def step(model, inputs, num_items):
            model(inputs["x"]).float().square().mean().backward()

        for index in range(3):
            inputs = dict(input_ids=torch.zeros(1, 4), x=torch.randn(4, 1024, device="cuda", dtype=dtype))
            if gradients is None:
                step(model, inputs, None)
            else:
                gradients.run(step, model, inputs, None, lambda *a, **k: None, next_long=index < 2)

    def _train(self, precision, slab, defer, gradients=None):
        """Three rollout rounds with two optimizer steps each, in the Actor's call order."""
        gc.collect()
        base = torch.cuda.memory_allocated()
        model, optimizer, dtype = self._build(precision)
        parking = GPUStateParking(slab_bytes=slab, defer_optimizer=defer)
        torch.manual_seed(123 + dist.get_rank())
        values, allocated, moved = [], [], []
        for round_index in range(3):
            if round_index:
                parking.restore()
                # The Actor checks the step of every slot here, before the Adam values return.
                verify_optimizer_state(
                    optimizer=optimizer, samples=dict(model.named_parameters()), step=2 * round_index,
                    scheduler_epoch=round_index, plan=dict(actor=dict(optimizer_steps_per_rollout=2)))
            parking.park_optimizer(optimizer)
            for step in range(2):
                self._backward(model, dtype, gradients)
                torch.cuda.synchronize()
                allocated.append(torch.cuda.memory_allocated() - base)
                state = slots(optimizer)
                self.assertEqual(bool(state), bool(round_index or step))
                self.assertEqual(any(storage_bytes(state)), bool(state) and not defer)
                restored = parking.restore_optimizer()
                self.assertEqual(restored is not None, defer and bool(state))
                self.assertTrue(all(storage_bytes(state)))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if step == 0:
                    parking.park_optimizer(optimizer)
            for tensor in list(model.parameters()) + slots(optimizer):
                values.append(local_tensor(tensor).detach().cpu().clone())
            moved.append(parking.park(model, optimizer))
            self.assertFalse(any(storage_bytes(list(model.parameters()) + slots(optimizer))))
        parking.restore()
        parking.restore_optimizer()
        for expected, tensor in zip(values[-len(values) // 3:], list(model.parameters()) + slots(optimizer)):
            self.assertTrue(torch.equal(expected, local_tensor(tensor).detach().cpu()))
        return values, allocated, moved

    def test_exact_and_lower_backward_memory(self):
        for precision in PRECISION:
            for slab in (0, 2**20):
                with self.subTest(precision=precision, slab=slab):
                    reference, high, before = self._train(precision, slab, False)
                    actual, low, after = self._train(precision, slab, True)
                    self.assertEqual(len(reference), len(actual))
                    for i, (expected, got) in enumerate(zip(reference, actual)):
                        self.assertTrue(torch.equal(expected, got), (precision, slab, i))
                    # Same bytes leave CUDA for rollout. Only the return moment changes.
                    self.assertEqual([m["bytes"] for m in before], [m["bytes"] for m in after])
                    self.assertEqual([m["storages"] for m in before], [m["storages"] for m in after])
                    state = after[0]["optimizer_bytes"]
                    self.assertGreater(state, 0)
                    for x, y in zip(high[1:], low[1:]):
                        self.assertGreaterEqual(x - y, state)
                    print("exact", precision, slab, "rank", dist.get_rank(), "saved", high[-1] - low[-1], flush=True)

    def test_exact_with_gradient_parking(self):
        from ktrl.workers.engine.fsdp.memory.gradient_parking import GradientParking

        for precision in PRECISION:
            for overlap in (False, True):
                with self.subTest(precision=precision, overlap=overlap):
                    reference, _, _ = self._train(precision, 0, False)
                    gradients = GradientParking(dict(min_sequence_length=1, overlap=overlap, chunk_size_mb=1))
                    actual, _, _ = self._train(precision, 0, True, gradients)
                    self.assertEqual(len(reference), len(actual))
                    for i, (expected, got) in enumerate(zip(reference, actual)):
                        self.assertTrue(torch.equal(expected, got), (precision, overlap, i))
                    print("exact with gradient parking", precision, overlap, "rank", dist.get_rank(), flush=True)

    def test_step_and_second_park_are_refused_while_parked(self):
        for precision in PRECISION:
            with self.subTest(precision=precision):
                model, optimizer, dtype = self._build(precision)
                parking = GPUStateParking(defer_optimizer=True)
                self.assertIsNone(parking.park_optimizer(optimizer))
                self.assertIsNone(parking.restore_optimizer())
                self._backward(model, dtype)
                optimizer.step()
                expected = [local_tensor(t).detach().cpu().clone() for t in list(model.parameters()) + slots(optimizer)]
                self.assertGreater(parking.park_optimizer(optimizer)["bytes"], 0)
                self.assertIsNone(parking.park_optimizer(optimizer))
                with self.assertRaisesRegex(RuntimeError, "parked on CPU"):
                    optimizer.step()
                with self.assertRaisesRegex(RuntimeError, "already parked"):
                    parking.park(model, optimizer)
                parking.restore_optimizer()
                for value, tensor in zip(expected, list(model.parameters()) + slots(optimizer)):
                    self.assertTrue(torch.equal(value, local_tensor(tensor).detach().cpu()))

    def test_default_restores_everything_at_once(self):
        model, optimizer, dtype = self._build("bf16")
        self._backward(model, dtype)
        optimizer.step()
        parking = GPUStateParking()
        self.assertIsNone(parking.park_optimizer(optimizer))
        self.assertNotIn("optimizer_bytes", parking.park(model, optimizer))
        parking.restore()
        self.assertTrue(all(storage_bytes(list(model.parameters()) + slots(optimizer))))
        self.assertIsNone(parking.restore_optimizer())


if __name__ == "__main__":
    unittest.main(verbosity=2)
