# Parking accumulated gradients between microbatches

Use this option when a long input fits as the first microbatch, but runs out
of GPU memory after previous microbatches have left reduced gradients on CUDA.
Parking is disabled by default. Setting `enabled: true` alone parks before every
microbatch that has accumulated gradients, with overlapped copies.

```yaml
actor_rollout_ref:
  actor:
    gradient_parking:
      enabled: true
      # Defaults once enabled:
      # overlap: true
      # min_sequence_length: 1
      # chunk_size_mb: 16
```

- `enabled` defaults to `false`. `overlap` follows `enabled`, so copies are
  asynchronous unless `overlap: false` selects the synchronous control.
  `overlap: true` without `enabled: true` is rejected.
- Length is the local `input_ids.shape[-1]`, including any padding, independent
  of the number of tokens included in the loss. The threshold is inclusive and
  defaults to 1, which covers every microbatch. A higher threshold saves copies
  but leaves accumulated gradients on CUDA for shorter inputs, which can then
  run out of memory themselves.
- `chunk_size_mb` sets the return transfer chunk in MiB (1–256, default 16).
  Overlap uses two CUDA staging buffers. Budget host RAM for one local gradient
  shard set per active rank, plus allocator overhead. Pinned memory may stay
  cached after the merge.

## Ordering and scope

This option is for KTRL FSDP2, with reduction on every microbatch. When a long
microbatch has existing CUDA gradients, their local shards move to CPU before
forward. The new backward computes fresh gradients. The two contributions are
added in the configured accumulation dtype before clipping and AdamW. CPU
experts, optimizer state and master weights stay on their original paths.
A first microbatch with no history has nothing to evict. GAS=1 normally has
no benefit. Each rank can trigger independently.

With overlap enabled, the preceding backward starts copying ready shards to
pinned CPU memory on a separate CUDA stream when the next input in the same
update is long. GPU references are dropped at the microbatch boundary. During
the next backward, ready shards are merged on their producer stream, with
CUDA events protecting staging buffer reuse. If a sharded hook did not run
or a snapshot was invalidated, copying or merging falls back to the boundary.
Consecutive long inputs avoid two simultaneous snapshots. An unused parameter
receives its previous gradient unchanged.

This differs from FSDP2 CPU offload, which also places parameter shards and
optimizer states on CPU. Parking targets live allocation during long backward
passes. It may have no effect on reserved memory or the overall device peak.
PCIe traffic and pinned allocations may increase runtime.

## Verification

Run from the repository root with a CUDA-enabled PyTorch installation.

```sh
PYTHONPATH=. torchrun --standalone --nproc_per_node=2 tests/ktrl/engine/memory/test_gradient_parking.py
```

Per-rank Actor events pair `gradient_park` and `gradient_rejoin` by UID.
Check matching byte and shard counts. `prefetched` counts reused copies,
and `in_backward` counts merges issued before backward returned. The host
entry and tail times exclude work inside backward. They do not measure GPU
overlap or end-to-end speedup.
