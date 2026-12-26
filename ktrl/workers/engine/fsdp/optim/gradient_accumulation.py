"""Observe native GPU FSDP2 and KT CPU gradient accumulation."""
import torch


class GradientAccumulationTrainerMixin:
    def _parking_config(self):
        evidence = getattr(self, "evidence", None)
        return evidence.plan["actor"].get("gradient_parking") if evidence is not None else None

    def get_batch_samples(self, *args, **kwargs):
        samples, num_items = super().get_batch_samples(*args, **kwargs)
        cfg = self._parking_config()
        if cfg and cfg["overlap"]:
            # Only look within this optimizer step. The trainer has already
            # fetched these samples, so the sampler and its cursor do not move.
            for current, following in zip(samples, samples[1:]):
                if following["input_ids"].shape[-1] >= cfg["min_sequence_length"]:
                    current["_park_for_next"] = True
        return samples, num_items

    def training_step(self, model, inputs, num_items_in_batch=None):
        dtype = getattr(torch, self.gradient_accumulation_dtype)
        config = self.args.accelerator_config.gradient_accumulation_kwargs or {}
        if not self.accelerator.is_fsdp2 or not config.get("sync_each_batch", False):
            raise RuntimeError("Native shard accumulation requires FSDP2 and sync_each_batch=True")
        parking = self._parking_config()
        if parking:
            if not hasattr(self, "_gradient_parking"):
                from ktrl.workers.engine.fsdp.memory.gradient_parking import GradientParking
                self._gradient_parking = GradientParking(parking)
            loss = self._gradient_parking.run(
                super().training_step, model, inputs, num_items_in_batch, self.evidence.event,
                next_long=inputs.pop("_park_for_next", False),
            )
        else:
            loss = super().training_step(model, inputs, num_items_in_batch)
        counts = {"gpu": 0, "cpu_expert": 0}
        local_bytes = 0
        for p in model.parameters():
            if not p.requires_grad or p.device.type != "cuda":
                continue
            if not hasattr(p, "to_local") or p.dtype != dtype:
                raise RuntimeError(f"Expected native FSDP2 GPU parameter shards in {dtype}")
            if p.grad is not None:
                if p.grad.dtype != dtype:
                    raise RuntimeError(f"GPU accumulated gradient is {p.grad.dtype}, expected {dtype}")
                counts["gpu"] += 1
                local_bytes += p.grad.to_local().numel() * p.grad.element_size()
        for p in getattr(self, "_kt_rank_local_optimizer_parameters", ()):
            if p.grad is not None:
                if p.grad.device.type != "cpu" or p.grad.dtype != torch.bfloat16:
                    raise RuntimeError("Expected BF16 CPU expert accumulated gradient")
                counts["cpu_expert"] += 1
        if not counts["gpu"]:
            raise RuntimeError("No reduced FSDP2 GPU gradients")
        self.on_gradient_accumulation(dict(gpu_dtype=str(dtype), cpu_expert_dtype=(
            "torch.bfloat16" if counts["cpu_expert"] else None), counts=counts,
            gpu_local_bytes=local_bytes, optimizer_boundary=self.accelerator.sync_gradients))
        return loss

    def on_gradient_accumulation(self, snapshot):
        """Optional observer for live gradients at the microbatch boundary."""
