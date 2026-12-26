# Keeping optimizer state on CPU until the optimizer step

`offload_gpu_state_during_rollout` moves GPU parameters and optimizer state to CPU
while rollout runs, and normally returns both when the Actor resumes. Optimizer
state is not read until `optimizer.step()`, yet it occupies CUDA during every
backward pass. This option returns it only when the step needs it.

```yaml
actor_rollout_ref:
  actor:
    offload_gpu_state_during_rollout: true
    defer_optimizer_restore: true   # default false
```

It requires `offload_gpu_state_during_rollout: true` and can be combined with
[gradient parking](gradient-parking.md).

## Order within one update

1. Parameters return to CUDA. Optimizer state stays in pinned CPU memory.
2. Old log-probabilities and all microbatches of the step run.
3. After clipping, optimizer state returns to CUDA and `optimizer.step()` runs.
4. If the rollout has more optimizer steps, the state is parked again.
   After the last step, publication and rollout parking proceed as before.

With one optimizer step per rollout, this moves the same bytes at a different
time. Each further step adds one round trip. The single-turn Actor also adds one
round trip per rollout, because it audits Adam values when a round begins.

## Scope

- State means every CUDA tensor in the optimizer: Adam m/v, and the FP32 master
  if `precision.gpu.keep_fp32_master` stores one beside BF16 shards. With
  `gradient_accumulation_dtype: float32` the FP32 shard is the parameter itself
  and is not deferred. CPU expert state never moves.
- There is no optimizer state before the first step, so a new run saves nothing
  until its second step. A resumed run parks the loaded state immediately.
- The whole state returns at once. Parameters, gradients and optimizer state must
  fit on CUDA together at the step. The peak can move there when an FP32 master
  and FP32 m/v are kept.
- `MasterAdamW.step()` raises an error if its state is still parked.

## Measured on Qwen3-30B-A3B

One RTX 4090 D, 16 microbatches, a 30,346-token trajectory second, BF16 GPU
parameters, gradients and Adam, no GPU FP32 master, gradient parking on in both runs.
Second update, GiB. One run each.

| | Restore at round start | Deferred |
| --- | ---: | ---: |
| Peak allocated while training | 20.08 | 14.34 |
| Peak reserved | 21.78 | 17.73 |
| Peak card memory, 1 Hz samples | 23.51 | 19.50 |
| Training time | 513.5 s | 515.4 s |

Every microbatch dropped by 5.74 GiB, the size of the Adam state. Returning it took 0.25 s.

Both runs used the code of KTRL1.9.0.3. The deferred run was repeated on KTRL1.9.0.9 plus
this change: every microbatch had the same peak, and training took 513.2 s.

## Verification

```sh
PYTHONPATH=. torchrun --standalone --nproc_per_node=2 tests/ktrl/engine/memory/test_deferred_optimizer.py
```

The Actor writes `optimizer_state_parked` and `optimizer_state_restored` events
with byte counts and durations. Multi-turn phase timings add
`optimizer_restore_s`, which is not part of `optimizer_step_s`.
