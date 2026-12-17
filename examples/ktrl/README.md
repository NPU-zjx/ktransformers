# KTRL 配方

KTRL 已实测跑通多轮在线 RL，没有两轮上限。当前正式验收进度和恢复证据见[运行快照](../../ktrl/docs/multi-round-status.md)；历史两轮测试不代表当前功能限制。

[qwen36_35b_grpo.yaml](qwen36_35b_grpo.yaml) 配置 Qwen3.6-35B-A3B、KT-SGLang TP8、HF/FSDP2 Actor 八 rank、每批 8 题 × 4 答、GAS4 和 8192 回答 token 上限。Actor 和 rollout 的路由专家均在 CPU。

在仓库根目录预览配方。将模型和数据路径设为实际环境的路径。

```bash
python3 -B -m ktrl run --config examples/ktrl/qwen36_35b_grpo.yaml --dry-run
```

`trainer.steps` 是从训练集消费的批数，CLI 的 `--steps` 可以覆盖它。全量 13,376 行用 1,672 批，optimizer_schedule_steps 应至少为批数乘以每批优化器更新次数。在线命令、运行环境及验收证据见 [KTRL README](../../ktrl/README.md)。

actor.ppo_mini_batch_size 默认等于 prompts_per_step，ppo_epochs 默认1。若8题×4答、mini=4、epochs=2，则每轮4次优化器更新，8rank下GAS应为2；若mini=8、epochs=2，则每轮2次更新，GAS仍为4。不要把GAS当作优化器更新次数。

## 长时间驻留的多卡 Rollout

多次发布权重会反复捕获 CUDA Graph。部分 SGLang 版本的 custom all-reduce 会持续注册图内地址，最终可能报 `Rank data buffer is overflowed`。长训时建议在已有的 `rollout` 下加入这一项。

```yaml
actor_rollout_ref:
  rollout:
    disable_custom_all_reduce: true
```

`true` 通过 SGLang 的 `--disable-custom-all-reduce` 切换到 NCCL，保留 CUDA Graph 和发布后的重新捕获。省略此项沿用原有行为，显式 `false` 要求服务端保持开关关闭。启动时核对 `server-info.json` 中的 `disable_custom_all_reduce` 和 `disable_cuda_graph`。切换通信实现可能影响耗时和数值舍入，做性能对照时请记录实际配置。

## Qwen3-30B-A3B 配方

- HotpotQA 配方使用输入2560、输出1024、总上下文3584，8题×4答，minibatch4题，ppo_epochs1，TP8/FSDP2八rank，GAS2。
- [SynSQL 配方](qwen3_30b_synsql_grpo.yaml) 使用输入6144、输出2048、总上下文8192；数据格式与SQL奖励见 [SynSQL.md](SynSQL.md)。该示例默认八rank/GAS2。已有四卡在线运行将 TP/world_size 改为4、GAS改为4，使用实际模型和数据库路径。
- 已有30B SynSQL四卡6批/5有效轮/10更新验证，具体精度和运行范围见 [KTRL README](../../ktrl/README.md)。配方默认值与具体实验覆盖应分别核对。
