# KTRL

KTRL 在 KT 原生推理和微调能力上实现同步在线 GRPO。`ktrl run` 由同一个控制器驱动 KT-SGLang rollout、奖励和优势计算、FSDP2 Actor 更新及权重发布。

## 目录

训练主流程从 `python -m ktrl run` 进入 `trainer/online_native.py`，由它启动 `workers/` 里的生成和训练进程，再用 `weights/` 把新权重发布给生成服务。`checks/` 只供手动检查，训练不会用到。2026-12-26 起按功能分了子目录，旧位置见[新旧路径对照](docs/module-moves.md)。各目录的 `__init__.py` 是 Python 的包标记，只写一句目录说明。

### `ktrl/`

| 文件 | 作用 |
|---|---|
| `__main__.py` | 命令行入口：`python -m ktrl run` 训练，`python -m ktrl rollout` 只生成一次 |

### `configs/`：读配置

| 文件 | 作用 |
|---|---|
| `recipe.py` | 把 YAML 配方解析成完整的运行计划 |
| `placement.py` | 决定每层多少专家放 GPU、多少放 CPU |
| `fields.py` | 字段类型和取值范围的检查函数 |

### `trainer/`：控制整个训练流程

| 文件 | 作用 |
|---|---|
| `online_native.py` | 主控制器：逐轮生成、打分、更新、发布，每步一个方法 |
| `online.py` | 启动主控制器，以及写 JSON 和记录阶段的小函数 |
| `online_batch.py` | 选题，给回答打分，写出训练批次 |
| `extension.py` | 加载配方里指定的外部 Python 文件 |
| `resume.py` | 断点续训前的核对 |
| `precision_gate.py` | 可选门槛：核对源码、配方和验收证据没有变 |
| `metrics.py` | 汇总每轮的奖励、loss 和训推差异 |
| `service_ports.py` | 给生成服务选端口 |

### `trainer/controller/`：主控制器用到的工具

| 文件 | 作用 |
|---|---|
| `processes.py` | 启动和停止子进程，检查 GPU 是否被别人占用，记录资源 |
| `service.py` | 启动、监视、排空和停止生成服务 |
| `publication.py` | 核对发布回执，通知 Actor 释放副本，清理旧权重，归档 |

### `trainer/algorithm/`：GRPO 算法

| 文件 | 作用 |
|---|---|
| `grpo.py` | GRPO 优势、PPO 裁剪 loss、采样温度 |
| `rollout_correction.py` | 训推概率差异的统计、重要性权重和拒绝采样 |
| `ppo_scheduler.py` | 学习率调度和预热 |

### `trainer/reward/`：奖励函数

| 文件 | 作用 |
|---|---|
| `math_reward.py` | 数学题奖励 |
| `qa_reward.py` | HotpotQA 问答奖励 |
| `sql_reward.py` | SQL 执行奖励 |
| `custom_reward.py` | 调用配方里指定的打分函数 |

### `trainer/multiturn/`：多轮环境训练

| 文件 | 作用 |
|---|---|
| `actor_entry.py` | 多轮 Actor 的启动入口，另加计时和 HF 导出 |
| `rollout.py` | 和环境交互、生成多轮回答并打分 |
| `environment.py` | 环境要提供的成员，以及按配方选择环境 |
| `seventask.py` | 接入 SevenTask 的 ALFWorld、ScienceWorld、EnvScaler |
| `continuous_token.py` | 把多轮对话拼成连续的 token 和 mask，移植自 veRL |
| `chunked_logprob.py` | 分块计算长序列的 token 概率 |
| `observer.py` | 显存采样和运行配置记录 |
| `hf_export.py` | 导出标准 HuggingFace 权重 |

### `workers/engine/fsdp/`：Actor 的入口和选项

| 文件 | 作用 |
|---|---|
| `actor_update.py` | 单轮 Actor 的启动入口，另加参数抽样、探针和裁剪审计 |
| `config.py` | 解析 Actor 的精度、显存和放置选项 |
| `hot_experts.py` | 训练时临时放到 GPU 的热专家 |

### `workers/engine/fsdp/actor/`：Actor 的训练流程

| 文件 | 作用 |
|---|---|
| `actor_setup.py` | 两种 Actor 共用的启动过程：进程组、首个批次、模型和训练器 |
| `actor_rounds.py` | 两种 Actor 共用的常驻流程：导出、让出显存、等待发布、恢复、进入下一轮 |
| `actor_trainer.py` | 单轮和多轮共用的训练器：loss、优化器、裁剪、检查点 |
| `actor_batch.py` | 批次的读取、校验、分批和拼接 |
| `logprob.py` | 由完整 logits 计算 token 概率 |
| `bounded_model_save.py` | 限制内存占用的模型权重导出 |
| `restore.py` | 读回完整检查点并核对，不训练 |

### `workers/engine/fsdp/memory/`：让出和恢复显存、内存

| 文件 | 作用 |
|---|---|
| `gradient_parking.py` | 长微批期间把已累积的梯度暂时移出显存 |
| `residency.py` | 生成阶段把 GPU 训练状态移到 CPU |
| `cpu_residency.py` | 生成阶段释放 CPU 端的梯度和专家权重，训练前恢复 |

### `workers/engine/fsdp/optim/`：优化器、裁剪和梯度累积

| 文件 | 作用 |
|---|---|
| `master_adamw.py` | 可保留 FP32 主权重的 AdamW |
| `cpu_thread_scope.py` | 临时设置 CPU 线程数 |
| `gradient_accumulation.py` | 每个微批后核对累积梯度 |
| `joint_clip.py` | GPU 参数和 CPU 专家按同一个范数裁剪 |

### `workers/engine/fsdp/diagnostics/`：Actor 的审计和计时

| 文件 | 作用 |
|---|---|
| `gradient_audit.py` | 核对 loss 缩放和裁剪结果 |
| `update_profile.py` | 裁剪和优化器各步骤的耗时 |
| `train_breakdown.py` | 每个微批里注意力和专家层的耗时 |

### `workers/rollout/sglang/`：生成

| 文件 | 作用 |
|---|---|
| `config.py` | 解析生成服务的选项 |
| `smoke.py` | 请求生成服务的客户端，以及 `ktrl rollout` 的单次生成检查 |

### `workers/rollout/sglang/publication_worker/`：注入生成服务进程

| 文件 | 作用 |
|---|---|
| `sitecustomize.py` | 生成服务启动时由 Python 自动加载，装上权重发布等钩子 |

### `weights/`：把新权重发布给生成服务

| 文件 | 作用 |
|---|---|
| `projection_stream.py` | Actor 一侧：逐层传出 CPU 专家 |
| `packed_projection.py` | 从打包存放的权重里取出单个专家 |
| `nonexpert_shm.py` | 用共享内存传非专家权重 |
| `identity.py` | 每次发布的清单和校验 |
| `publication_hash.py` | 多线程计算权重哈希 |
| `publication_sync.py` | 分段写盘并回收页缓存 |
| `publication_trace.py` | 可选：发布各步骤的耗时 |

### `weights/receiver/`：发布时生成服务一侧的接收和加载

| 文件 | 作用 |
|---|---|
| `serving.py` | 入口 `install()`：服务启动时替换 SGLang 和 KT 的加载、推理函数 |
| `state.py` | 各钩子和每次发布共用的状态：当前策略版本、是否暂停请求 |
| `preflight.py` | 发布前的只读检查：清单、版本、结构，所有 rank 一致才继续 |
| `publication.py` | 一次发布：写入新权重，核对所有 rank，再切换到新策略 |
| `cpu_idle.py` | 服务空闲时释放 CPU 专家，把内存让给 Actor |
| `faults.py` | 仅测试用：按环境变量制造发布故障，默认关闭 |
| `gpu_projection.py` | 把专家写入生成服务的 GPU 位置 |
| `checkpoint.py` | 从检查点读专家权重，交给推理加载器 |
| `expert_verify.py` | 核对生成服务里的 CPU 专家与检查点一致 |
| `graph_reuse.py` | 原地换权重时确认 CUDA Graph 还能用 |
| `forward_trace.py` | 可选：固定提示词的前向记录 |

### `checks/`：手动检查

用 `python -m ktrl.checks.<文件名>` 运行，子目录里的加上目录名，例如 `python -m ktrl.checks.gradient.clip_check`。多卡的用 `torchrun --module`。

| 文件 | 作用 |
|---|---|
| `layer_check.py` | 单层专家反向的数值检查 |
| `verify_actor_residency.py` | 训练状态移出再移回后是否一致 |
| `publication_check.py` | 真实服务上的权重发布和故障恢复 |
| `fixed_batch.py` | 冻结回放输入，核对记录的优势 |

### `checks/gradient/`：梯度、累积和裁剪的检查

| 文件 | 作用 |
|---|---|
| `gradient_probe.py` | 全模型 KT 与纯 GPU 的梯度对照，不更新参数 |
| `joint_clip_check.py` | 联合裁剪的完整验收 |
| `clip_check.py` | 两卡裁剪范数是否精确 |
| `scale_check.py` | loss 除以累积步数是否正确 |
| `accumulation_check.py` | FP32 梯度累积是否正确 |
| `verify_bf16_accumulation.py` | BF16 梯度累积、裁剪、更新和恢复 |
| `probe_fsdp2_bf16_accum.py` | FSDP2 的 BF16 规约行为 |

### `checks/benchmark/`：性能测试

| 文件 | 作用 |
|---|---|
| `benchmark_actor_update.py` | CPU 上的裁剪和优化器性能 |
| `benchmark_hash.py` | 权重哈希该用多少线程 |

## 当前状态（2026-11-27）

Qwen3-30B-A3B 的同步在线 GRPO 已在四卡 RTX 4090 D 上完成 6 个在线批次，其中 5 个非零优势有效轮、10 次优化器更新，最终发布 v10。生成、SQL 奖励、整批冻结 old logp、minibatch 更新和权重发布由控制器自动串联。Actor 与优化器跨轮保留，rollout 阶段通过 parking 将 GPU 训练状态转移至 CPU，训练前恢复。

本次发布包含 Qwen3Moe、SynSQL 执行奖励、BF16 分片梯度累积、rollout 阶段释放 Actor 训练状态显存、AMX 专家权重缓冲释放修复及 profiling。85 项 Linux 离线回归通过。历史 35B 多轮及 checkpoint 恢复记录见 [运行证据](docs/multi-round-status.md)。上述运行结果证明已验证配置的在线执行能力，长期学习效果、奖励可靠性和训推数值一致性仍待独立验收。

四项主要修改及验收边界见 [KTRL 1.1.0 发布说明](docs/release-1.1.0.md)。

开发与发布采用 [本机主仓库流程](docs/local-primary-workflow.md)。正式性能数据应注明模型、卡数、实际 token 数、精度和运行 ID。

## 多轮如何自动接续

1. [在线控制器](trainer/online_native.py) 从 base 策略 `v0` 启动 KT-SGLang，从配置指定的训练 Parquet 按 seed 打乱行号，每轮按配方取下一批题并现场生成回答。每个选中的数据行只消费一次。数据本身的重复题按原始行保留。
2. [批次构造](trainer/online_batch.py) 直接读取服务返回的回答 token ID，按 data_source 计算数学、QA 或 SQL 奖励，或调用[配方里的打分函数](../examples/ktrl/README.md#打分函数)，再算组内 GRPO 优势。固定回答回放属于独立的 Actor 验证入口。
3. 控制器等 rollout 排空并释放其显存，再把当轮批次交给 [FSDP2 Actor](workers/engine/fsdp/actor_update.py)。Actor 默认在整批更新前一次性计算并固定所有回答的 old logp，然后按 ppo_mini_batch_size 和 ppo_epochs 循环；每个 minibatch 按 GAS 完成反向、CPU/GPU 联合梯度裁剪和一次 AdamW 更新。所有 epoch 共享同一份只读 old logp。常驻模式在同一次 Trainer 调用中保留模型、优化器和调度器。
4. Actor 完成本轮所有 minibatch/epoch 后导出一次模型权重。控制器恢复 rollout，通过[权重发布](weights/receiver/serving.py)将 CPU 专家直接加载到 CPU，并由原生 TP 加载器更新 GPU 参数。发布核对权重清单和每个 TP rank 的版本，重捕获 CUDA Graph。下一批用已发布的策略生成。整个批次优势均为零时记录并跳过优化器更新，策略版本保持不变。

默认沿用训练与推理的共享策略，路由专家都在 CPU。Qwen3 MoE BF16 另支持训练专家在 CPU、推理专家按层分配到 GPU 和 CPU 的静态配置。以下片段用于已有的流式发布配方，删除顶层的 `expert_placement.gpu_experts_per_layer`，保留其余训练参数。

```yaml
actor_rollout_ref:
  actor:
    kt_num_gpu_experts: 0
    kt_threadpool_count: 1
    exclusive_cpu_packed_weights: true
    retire_cpu_gradients_during_rollout: true
    stream_cpu_expert_publication: true
  rollout:
    kt_num_gpu_experts: 64  # Qwen3-30B-A3B 每层可选整数 0 到 128
    kt_expert_placement_strategy: uniform
trainer:
  save_freq: 0
```

使用 `--resident-actor`。非零预算要求未重排的 BF16 权重、静态放置及流式发布，不支持训练断点恢复或在更新中保存完整训练检查点。本次适配沿用 KTRL 基线 ad7d0a8 的 kt-kernel。使用 `uniform` 时，每层前 N 个专家放在 GPU，其余留在 CPU。例如 N=64 时 GPU 接收 ID 0–63，CPU 接收 64–127。Actor 的 CPU 专家布局保持不变。

需要按频率放置时，将上例中的 rollout 配置替换为以下片段。只在 rollout 中指定预算，移除顶层共享数量。

```yaml
actor_rollout_ref:
  rollout:
    kt_num_gpu_experts: 64  # 全模型平均每层的预算
    kt_expert_placement_strategy: frequency
    init_expert_location: ./calibration.pt
```

`frequency` 只用于部分 GPU 预算。Qwen3-30B-A3B 的配置范围为 1 到 127，端点 0 和 128 使用 `uniform`。准备独立校准样本，用同一模型的 KT-SGLang 记录器生成可信的 `.pt` 字典，`logical_count` 为非负 int32 或 int64 张量，形状为 `[采样数, 48, 128]`。文件相对于 YAML 解析，最大 256 MiB。可先沿第 0 维求和并保留该维度。各层都需要有效统计，非零的层和专家组合数不能小于 GPU 总预算。

KT 原生函数在全部层中选出 48 × 64 个专家，每层的数量和 ID 可以不同。KTRL 在冷启动与每次发布时校验映射，按逻辑 ID 调用原生加载器。在 `service/published-v*-rank*.json` 的 `frequency_layout.gpu_ids` 中查看各层编号，`gpu_experts_per_layer` 表示平均预算。统计文件必须保持不变。该模式不启用在线动态换入换出。

发布时仅 rank 0 持有 Actor 的连接。各 TP rank 把共享槽内的专家张量按标准检查点名称交给 SGLang 的 `model.load_weights`。SGLang 负责 GPU 映射、TP 切分和写入。KTRL 逐位回读分片。混合布局下，rank 0 还会暂存本层 gate 和 up，借用最后一个 down 槽位，交由 KT 的 `NativeMoEWrapper.load_weights` 同步加载，再抽验 CPU 专家前向结果。Qwen3-30B-A3B 的 gate 和 up 暂存区在一次发布内跨层复用，同步加载和抽验完成后才覆盖，发布结束后释放引用。两份暂存共 768 MiB，另有原生加载器和验证过程的内存开销。所有 rank 消费完成才归还槽位，全部验证通过才发布新版本。

默认 CPU 路径的保存和恢复行为如下。

常驻模式每轮导出模型供推理发布，导出大小取决于模型；35B 历史约70.86 GiB。多轮运行在确认新版发布后仅移除本次运行被替代的权重分片，保留发布清单、日志和压缩的原始生成证据。trainer.save_freq（0 表示关闭）指定每隔多少个已更新的 RL 轮次保存完整状态；其余轮次只导出模型。--resume-from 指向已成功发布、带 ktrl-resume.json 的完整 checkpoint，恢复时使用新的输出目录。模型、数据、优化器/PPO 配置必须匹配，trainer.steps 表示整个数据计划的批数。trainer.keep_full_checkpoints 默认保留本次运行最新 1 个完整 checkpoint，只在较新完整状态成功发布后删除过期二进制；JSON、日志保留。旧运行及恢复来源目录不自动删除。保存时需预留新旧完整状态同时存在的磁盘空间。完整 checkpoint 恢复已在真实 GPU 上执行：从 checkpoint-20 恢复后继续完成第 11–19 个有更新的 RL 轮次；详见下方证据快照。

**单独复制检查点续训**。将已成功发布的完整 `checkpoint-N/` 目录整体复制到新位置，用原配方、可访问的模型和数据、新输出目录启动。无需复制旧的 `round-*/actor/update-rank*.json`。仅导出的模型权重或已清退的检查点无法续训。

```bash
python -m ktrl run --config recipe.yaml --output-dir new-run --resume-from /data/checkpoint-16
```

单轮任务的 Actor 默认检查训练步数、学习率调度进度和 Adam 状态。若需逐点复核原训练记录，在已有的 `trainer` 配置下加 `resume_audit: true`（默认 `false`）。此时保留原目录结构 `actor/trainer/checkpoint-N/` 和 `actor/update-rank*.json`，任一 rank 的记录缺失或抽查值不符都会报错。多轮环境 Actor 不提供该日志审计选项。

每个 rank 的 `resume-rank*.json` 记录 `audit_source`。普通磁盘恢复为 `none`，外部日志审计为 `update_log`，同一常驻 Actor 跨轮使用内存样本核对为 `memory`。

## 入口与环境

在单台 Linux GPU 主机上，按仓库的 KT 安装说明准备支持 KT 的 PyTorch、Transformers、Accelerate 和原生 SGLang 环境，安装 PyYAML 与 PyArrow，并初始化锁定的 `third_party/sglang` 子模块。Actor 已有 Qwen3.5 MoE 历史运行和 Qwen3Moe 30B SynSQL 在线运行证据。


复制[示例配方](../examples/ktrl/qwen36_35b_grpo.yaml)，替换 `actor_rollout_ref.model.path` 和 `data.train_file`。模型目录需有 `config.json` 和本地权重。Parquet 需有聊天格式的 `prompt`、`data_source=math_dapo` 及 `reward_model.ground_truth`。路径支持绝对路径或相对配方目录。

```bash
python3 -B -m ktrl run --config ./my-recipe.yaml --dry-run
```

`trainer.steps` 或 `--steps` 指定要消费的批次数。每个 PPO minibatch 的回答数须等于 Actor rank 数 × GAS（每 rank 每微批一条回答）。actor.ppo_mini_batch_size 按 prompt 数配置，与 veRL 当前同步入口一致，实际乘以 responses_per_prompt；必须整除 prompts_per_step。每轮优化器次数 = prompts_per_step / ppo_mini_batch_size × ppo_epochs。trainer.optimizer_schedule_steps 需覆盖所有优化器更新；常数学习率调度器按 veRL 的轮末节奏推进。TP、Actor rank 数、题数、每题回答数和长度上限均从配方读取。两步以上默认启用常驻 Actor。

`runtime.python` 默认使用当前解释器。`runtime.actor_pythonpath`、`runtime.rollout_pythonpath` 和 `runtime.library_paths` 可追加用户自己的依赖目录。`runtime.cuda_visible_devices` 可指定 GPU，缺省继承环境。`runtime.export_min_free_gib` 可设定导出前的剩余磁盘下限。实验室可显式设置 `runtime.require_precision_gate: true`，用配方旁的验收文件锁定源码与证据。公共配方默认关闭此门槛。

```bash
python3 -B -m ktrl run --config ./my-recipe.yaml --output-dir ./runs/rl-a01
```

## Actor 精度

对齐实验在 `actor_rollout_ref.actor` 显式设置以下字段。

```yaml
reduce_dtype: bfloat16
gradient_accumulation_dtype: bfloat16
precision:
  gpu:
    keep_fp32_master: true
    adam_state_dtype: float32
  cpu_expert:
    keep_fp32_master: true
    adam_state_dtype: float32
```

- GPU 计算用 BF16。已有的 `reduce_dtype` 控制规约，`gradient_accumulation_dtype` 控制跨微批 GPU 累积，两者缺省为 FP32。CPU 专家继续使用 KT 的 BF16 梯度缓冲。
- 每个微批由 FSDP2 规约，直接在与参数分片同 dtype 的梯度上累积。BF16 累积模式保留 BF16 模型参数分片，AdamW 用最多 262144 元素一块的 FP32 更新工作区。启用 GPU master 会另外持有一份分片 FP32 权重。FP32 累积模式直接更新 FP32 参数分片。
- 两端默认保留 FP32 master 和 FP32 m/v。关闭 master 后，每步的 FP32 权重更新结果舍入回 BF16，可能丢失小更新。BF16 m/v 同样在每步写回时舍入，更新运算仍为 FP32。
- GPU FP32 累积要求保留 FP32 权重分片。CPU 专家开启 `retire_actor_bf16_compute_copy` 要求 CPU 专家保留 FP32 master 和 FP32 Adam m/v。KT 的释放预检会验证这三份状态。配置解析会拒绝冲突组合。
- 完整检查点须保持相同的权重和 Adam 状态布局。旧 BF16 累积实现的 GPU FP32 权重存在模型参数中，与新版 BF16 模型参数及独立 FP32 master 的检查点布局不同。现有模型权重可用于初始化新训练。恢复优化器须用与检查点匹配的布局。

各 rank 的 `gpu_gradient_accumulation` 事件记录每个微批实际观察到的 GPU 及 CPU 专家梯度 dtype。更新记录包含实际 master 和 m/v dtype。跨框架精度对齐还需对 KT native SFT 与 veRL 采集对应证据。

## Actor 激活重算

Actor 激活重算通过 `actor_rollout_ref.actor.activation_recompute` 设置，GPU 与 CPU 专家默认为 `true`。示例可直接合并到训练配置。

```yaml
actor_rollout_ref:
  actor:
    activation_recompute:
      gpu: true         # true | false
      cpu_expert: true  # true | false
```

两侧都开启时，GPU 与 CPU 专家都重算。仅 GPU 开启时，CPU 专家保留激活，并在 GPU 重算时复用首次前向的 CPU 输出。两侧都关闭时，保留两侧需要的激活。当前 KT 后端要求 CPU 专家重算依赖 GPU checkpointing，关闭 CPU 专家重算则要求所有 routed experts 在 CPU。旧检查点缺少该字段时按原行为视为两侧开启。

## Actor 临时 GPU 热专家

单机多卡全量训练可选 `actor_rollout_ref.actor.hot_experts_per_layer`。省略或整数 `0` 关闭，正整数指定每层全卡合计的上限，`auto` 让 KT 按每层每个微批的全局路由负载和成本模型选择数量。固定档与自动档均要求 `kt_full_weight_storage: packed`、单线程池、双重算、训练侧 `kt_num_gpu_experts: 0`。推理常驻专家另配。

长轨迹可再设 `hot_expert_token_window`，例如 `10240`，默认 `0` 关闭。打开后，前向由每张卡搬入入选专家的权重，只算自己的 token；反向每次最多读入这么多行，不再一次读入所有卡的 token。显存峰值随之降低，数值与关闭时只差 BF16 舍入。短轨迹搬权重可能更慢。

诊断对照可在 Actor 设置 `hot_expert_control: true` 并保持 `hot_experts_per_layer: 0`，通过同一共享内存和调度路径运行纯 CPU 专家。默认关闭此对照。

`KT_PACKED_HOT_IMPL` 默认为 `auto`，检测到 `transform_selected_experts` 时使用 KT 线程池并行转换选中的专家，旧扩展使用 Python。指定 `native` 要求新扩展，`python` 用于同一二进制下复核。此开关与热专家数量的 `auto` 独立。累积临时区仅保留一组入选专家的单个 BF16 投影。

自动档为单层全部专家预留共享 CPU 暂存空间，按需转换入选专家。上游默认系数来自 5090，未单独建模串行解包、梯度合并和 PCIe 竞争。请先通过固定轨迹回放验证收益。启用 `KT_GPU_EXPERTS_TIMING_DIR` 时，rank 0 另记 `packed_load` 的路由数、分配表和权重转换耗时，以及 `packed_merge` 的梯度合并耗时。

## 证据与验收

当前多轮正式运行及 checkpoint 恢复证据见[正式多轮运行证据快照](docs/multi-round-status.md)。以下两轮数据仅是早期版本的历史验收，不代表当前轮数或功能上限。

2026-11-09，`rl-resident-a04` 控制器退出 0，两轮在线优化器更新为 `[1, 2]`。第二轮生成用 `v1`，八个 Actor rank 与优化器对象跨轮保持一致，第二轮反向前 204 个参数和优化器状态抽样位置逐值一致。最终用 `v2` 生成 32 token，八个 rollout rank 均有实际 CUDA Graph 回放。两轮端到端约 73 分 32 秒。

上述两轮是 KTRL1.0.1 的历史验收。新运行的 `accepted.json` 记录实际优化器更新数，`data-cursor.json` 记录消耗批数，`prompt-provenance.json` 记录数据哈希和原始行号顺序。每轮另保留阶段耗时、Actor 跨轮检查、发布证明及显存采样。生成速度、缓存命中和是否用了 CUDA Graph 看 SGLang 自己写的 `service/server.log`。

训推偏差默认只记录。单轮与多轮均使用生成 token 汇总绝对 logp 差和选中 token 的概率差，排除环境反馈。详见[实现](trainer/algorithm/rollout_correction.py)和[配置](../examples/ktrl/README.md)。默认由 Actor 重算 old logp。开启旁路后，直接使用 rollout 概率作 PPO 分母，跳过冻结阶段的额外 Actor 前向。此时没有独立的两端概率，差异指标不可用。单轮更新后诊断也以 rollout 为参考。使用 Actor 重算时可选择 token 或 sequence 重要性权重及拒绝规则，均需单独评估训练效果。运行 `python3 -B -m ktrl.trainer.metrics "$RUN_DIR"` 可汇总已完成批次的指标。[离线回归](../tests/ktrl/README.md)

## 当前变更验收状态

35B 历史正式运行采用整批冻结 old logp、ppo_epochs=2、每轮两次优化器更新；已完成多轮在线执行和完整 checkpoint 恢复接续。当前正式配置每个 epoch 只有一个 minibatch，因此这条长跑不能单独证明所有多 minibatch 配置。source.json 保存实际仓库路径、HEAD、工作树状态和 Python 源码摘要，launch.json 保存各子进程环境。运行中源码变化会阻止后续轮次，避免混用版本。配置中未实现的 ref/critic=true 会直接报错；不宣称支持参考模型 KL、奖励模型、多机或异步训练。

metrics.jsonl 自动记录已完成/跳过批次的奖励、回答正确率、长度、零信号比例、loss、梯度和训推差异。actor/optimizer-steps/ 保留每次优化器更新的证据，events-rank*.jsonl 记录各 minibatch 的 ratio 与实际 clip 比例。ratio=1 或 clip 比例0不是报错，不能为了触发clip伪造旧概率或修改奖励。
