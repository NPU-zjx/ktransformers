"""Temporarily move already accumulated FSDP2 gradients off CUDA for long microbatches."""
from contextlib import ExitStack
from time import perf_counter

import torch

from .residency import local_tensor


class GradientParking:
    """One rank, one device. Only the reduced local CUDA shards are moved.

    A lookahead copy never detaches a live gradient. It is consumed only at the
    next microbatch boundary, after checking both storage identity and version.
    Never let parked state cross a clipping or optimizer boundary.
    """

    def __init__(self, config):
        self.threshold = config["min_sequence_length"]
        self.overlap = config["overlap"]
        self.chunk_bytes = config["chunk_size_mb"] * 1024**2
        self.stream = None
        self.prefetched = {}

    @staticmethod
    def _key(p):
        g = local_tensor(p.grad)
        return id(p.grad), g.data_ptr(), g._version, g.shape, g.dtype

    @torch.no_grad()
    def _save(self, p):
        g = local_tensor(p.grad)
        if not g.is_contiguous():
            raise RuntimeError("Gradient parking requires contiguous local gradient shards")
        if not self.overlap:
            return g.cpu()
        if self.stream is None:
            self.stream = torch.cuda.Stream(device=g.device)
        host = torch.empty_like(g, device="cpu", pin_memory=True)
        self.stream.wait_stream(torch.cuda.current_stream(g.device))
        with torch.cuda.stream(self.stream):
            host.copy_(g, non_blocking=True)
            g.record_stream(self.stream)
        return host

    @torch.no_grad()
    def _prefetch(self, p):
        # The sharded-parameter post-accumulation hook runs on the FSDP
        # reduction stream. Keep the GPU gradient intact until the next call.
        if p.grad is not None:
            self.prefetched[p] = (self._key(p), self._save(p))

    @torch.no_grad()
    def _park(self, params):
        saved = {}
        hits = 0
        for p in params:
            if p.grad is None:
                continue
            cached = self.prefetched.pop(p, None)
            if cached is not None and cached[0] == self._key(p):
                saved[p] = cached[1]
                hits += 1
            else:
                saved[p] = self._save(p)
            p.grad = None
        self.prefetched.clear()
        return saved, hits

    def run(self, step, model, inputs, num_items, event, *, next_long=False):
        length = inputs["input_ids"].shape[-1]
        active = length >= self.threshold
        if not active and not next_long:
            self.prefetched.clear()
            return step(model, inputs, num_items)
        params = [p for p in model.parameters() if p.requires_grad and p.is_cuda]
        started = perf_counter()
        saved, hits = self._park(params) if active else ({}, 0)
        self.prefetched.clear()
        total = sum(g.nbytes for g in saved.values())
        if saved:
            event("gradient_park", uid=inputs.get("uid"), length=length, overlap=self.overlap,
                  cpu_bytes=total, shards=len(saved), prefetched=hits,
                  host_submit_s=perf_counter() - started)
        merge = _Merge(self.stream, self.chunk_bytes)
        with ExitStack() as stack:
            if self.overlap:
                # On consecutive long inputs, do not hold two CPU snapshots.
                # The next microbatch will use the ordinary entry copy.
                if saved:
                    def ready(p):
                        old = saved.pop(p, None)
                        if old is not None:
                            merge.add(p, old)

                    for p in saved:
                        stack.callback(p.register_post_accumulate_grad_hook(ready).remove)
                elif next_long:
                    for p in params:
                        stack.callback(p.register_post_accumulate_grad_hook(self._prefetch).remove)
            try:
                loss = step(model, inputs, num_items)
            except BaseException:
                # A failed backward may already have queued a partial snapshot.
                self.prefetched.clear()
                raise
        if total:
            tail = perf_counter()
            streamed = merge.count
            # Also covers backends that did not call a sharded gradient hook
            # and parameters unused by the current microbatch.
            for p, old in saved.items():
                merge.add(p, old)
            merge.finish()
            event("gradient_rejoin", uid=inputs.get("uid"), cpu_bytes=total, shards=merge.count,
                  in_backward=streamed, host_tail_s=perf_counter() - tail)
        return loss


class _Merge:
    """Double-buffer H2D copies and merge on the gradient's producer stream."""

    def __init__(self, stream, chunk_bytes):
        self.stream = stream
        self.chunk_bytes = chunk_bytes
        self.slots = []
        self.count = 0
        self.index = 0
        self.free = [None, None]

    @torch.no_grad()
    def add(self, p, old):
        self.count += 1
        missing = p.grad is None
        if missing:
            p.grad = torch.empty_like(p)
        grad = local_tensor(p.grad)
        if old.shape != grad.shape or old.dtype != grad.dtype or not grad.is_contiguous():
            raise RuntimeError("Gradient shard layout changed during parking")
        if missing:
            if self.stream is not None:
                torch.cuda.current_stream(grad.device).wait_stream(self.stream)
            grad.copy_(old, non_blocking=self.stream is not None)
            return
        n = self.chunk_bytes // old.element_size()
        for dst, src in zip(grad.view(-1).split(n), old.view(-1).split(n)):
            if self.stream is None:
                dst.add_(src.to(grad.device))
                continue
            compute = torch.cuda.current_stream(grad.device)
            slot = self.index % 2
            self.index += 1
            with torch.cuda.stream(self.stream):
                if not self.slots:
                    self.slots = [torch.empty(n, device=grad.device, dtype=grad.dtype) for _ in range(2)]
                if self.free[slot] is not None:
                    self.stream.wait_event(self.free[slot])
                buf = self.slots[slot][:src.numel()]
                buf.copy_(src, non_blocking=True)
                ready = self.stream.record_event()
            compute.wait_event(ready)
            dst.add_(buf)
            buf.record_stream(compute)
            self.free[slot] = compute.record_event()

    def finish(self):
        for event in self.free:
            if event is not None:
                torch.cuda.current_stream().wait_event(event)
