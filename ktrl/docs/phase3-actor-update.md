# Phase3 CPU Actor update options

KTRL's FSDP2 Actor can select a CPU AdamW backend, set stage-local CPU thread
counts, reuse a bounded gradient conversion buffer, and select audit coverage.
FP32 CPU master weights and Adam moments remain FP32. GPU shards retain the
existing optimizer path. No Transformers-KT or Accelerate-KT changes are required.

## Configuration

The measured sapphire1 candidate used:

```yaml
actor_rollout_ref:
  actor:
    update_optimization:
      clip_threads: 16
      optimizer_threads: 16
      cpu_optimizer_backend: torch_fused
      reuse_grad_cast_buffer: true
      clip_audit_mode: sampled
      compute_copy_audit_mode: sampled
      audit_sample_elements: 64
      profile_update: true
```

These are opt-in settings. Without the new block, clipping keeps ambient
PyTorch threads, optimizer threads follow `kt_num_threads`, the CPU backend is
`torch_unfused`, buffer reuse is disabled, both audits are `full`, and update
profiling is disabled. Thread counts should be measured on the target machine;
16 is the measured choice for this run, not a universal recommendation.

`sampled` retains structural checks, the native joint gradient norm/clipping
path, and deterministic sampled verification. It is not full-element independent
verification. Checkpoint load and BF16 compute restoration retain their existing
full checks. Use `full` audits for strict diagnostics. Changing audit mode does
not lower master or moment precision.

`torch_fused` is checked with a small CPU probe during optimizer construction.
Unsupported environments fail rather than silently falling back. The first
implementation still converts each BF16 gradient to FP32 before the fused
update and copies the FP32 master back to the BF16 compute buffer. It does not
pass mixed BF16 gradients and FP32 optimizer states directly to the fused op.

## Measured scope and limitations

The paired experiment `phase3-update-a01-{r0,f}` ran on sapphire1 with four
RTX 4090 GPUs, Qwen3-30B-A3B, three complete online rounds and six optimizer
updates per arm. Both arms retained the same Phase1 memory and Phase2 publication
optimizations. The source snapshot matches the eight implementation/test files
in this change.

- Actor update stages over three rounds: 4467.140719 -> 2167.452304 seconds,
  saving 2299.688415 seconds (51.480098%, 2.061010x).
- Complete controller wall time: 7467.325709 -> 5120.748735 seconds,
  saving 2346.576974 seconds (31.424597%). Generated output lengths differed;
  this is an observed online result, not an identical-token causal estimate.
- Warm updates 2-6, rank0: clip_outer 293.555342 -> 84.297964 seconds;
  optimizer_step_total 151.548457 -> 10.043587 seconds. These are separate
  update subphases, not the complete Actor stage.
- Fixed-trajectory warm step2 clip + optimizer: approximately 252.66 -> 49.74
  seconds. The reported sampled master difference was 1.223e-7; sampled BF16
  after-update values matched. This is not proof of every full-model state value
  or arbitrary long-run numerical equivalence.
- Linux L0 regression: 126 tests, zero failures/errors/skips.

The run is not an unqualified acceptance PASS:

- Trained-Actor Rollout TTFT P95: 1483.5052 -> 2152.856892 ms (+45.12%).
- Rollout cgroup residence median: 442.011435 -> 458.246253 GiB (+16.234818).
- Rollout sampled peak: 442.154701 -> 461.117477 GiB (+18.962776).
- Whole-record sampled cgroup peak: 607.131081 -> 619.762074 GiB (+12.630993).
- Rollout output throughput was approximately unchanged (52.611 -> 52.686
  tokens/s). The memory composition and latency changes require further audit;
  this document does not assign them entirely to page cache or call them noise.

Evidence resides in the SixTask workspace under
`profiling/phase3-actor-update-20261201/` and
`optimize/phase3-actor-update-20261201/execution-results/`.
