# 新旧路径对照（2026-12-26）

`ktrl/` 按功能分了子目录。只搬了位置并改了导入路径，文件名和其余代码都没变。旧脚本要配合新代码运行时，按下表改导入路径；配合自己的旧代码副本时不用改。

| 原来在 | 现在在 | 模块 |
|---|---|---|
| `ktrl.workers.engine.fsdp` | `ktrl.workers.engine.fsdp.actor` | `actor_batch`、`actor_rounds`、`actor_setup`、`actor_trainer`、`logprob`、`restore`、`bounded_model_save` |
| `ktrl.workers.engine.fsdp` | `ktrl.workers.engine.fsdp.memory` | `residency`、`cpu_residency`、`gradient_parking` |
| `ktrl.workers.engine.fsdp` | `ktrl.workers.engine.fsdp.optim` | `joint_clip`、`gradient_accumulation` |
| `ktrl.trainer` | `ktrl.workers.engine.fsdp.optim` | `master_adamw`、`cpu_thread_scope` |
| `ktrl.trainer` | `ktrl.trainer.algorithm` | `grpo`、`rollout_correction`、`ppo_scheduler` |
| `ktrl.trainer` | `ktrl.trainer.reward` | `math_reward`、`qa_reward`、`sql_reward` |
| `ktrl.weights` | `ktrl.weights.receiver` | `serving`、`checkpoint`、`gpu_projection`、`graph_reuse`、`expert_verify`、`forward_trace` |
| `ktrl.checks` | `ktrl.checks.gradient` | `accumulation_check`、`clip_check`、`joint_clip_check`、`scale_check`、`gradient_probe`、`probe_fsdp2_bf16_accum`、`verify_bf16_accumulation` |
| `ktrl.checks` | `ktrl.checks.benchmark` | `benchmark_actor_update`、`benchmark_hash` |

例如 `from ktrl.trainer.grpo import policy_loss_sum` 改为 `from ktrl.trainer.algorithm.grpo import policy_loss_sum`。

没有移动的常用入口：`ktrl.trainer.online_native`、`ktrl.trainer.multiturn.actor_entry`、`ktrl.workers.engine.fsdp.actor_update`、`ktrl.configs.recipe`、`ktrl.trainer.precision_gate`。

代码位置变了，源码摘要也会变，已有的 `precision-gate.json` 需要重新生成。
