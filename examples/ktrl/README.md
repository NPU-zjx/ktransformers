# KTRL 配方

KTRL 已实测跑通多轮在线 RL，没有两轮上限。当前正式验收进度和恢复证据见[运行快照](../../ktrl/docs/multi-round-status.md)；历史两轮测试不代表当前功能限制。

[qwen36_35b_grpo.yaml](qwen36_35b_grpo.yaml) 配置 Qwen3.6-35B-A3B、KT-SGLang TP8、HF/FSDP2 Actor 八 rank、每批 8 题 × 4 答、GAS4 和 8192 回答 token 上限。Actor 和 rollout 的路由专家均在 CPU。

在仓库根目录预览配方。将模型和数据路径设为实际环境的路径。

```bash
python3 -B -m ktrl run --config examples/ktrl/qwen36_35b_grpo.yaml --dry-run
```

`trainer.steps` 是从训练集消费的批数，CLI 的 `--steps` 可以覆盖它。全量 13,376 行用 1,672 批，optimizer_schedule_steps 应至少为批数乘以每批优化器更新次数。在线命令、运行环境及验收证据见 [KTRL README](../../ktrl/README.md)。

actor.ppo_mini_batch_size 默认等于 prompts_per_step，ppo_epochs 默认1。若8题×4答、mini=4、epochs=2，则每轮4次优化器更新，8rank下GAS应为2；若mini=8、epochs=2，则每轮2次更新，GAS仍为4。不要把GAS当作优化器更新次数。

## 采样、优势与优化器参数

以下字段单轮和多轮均生效，省略时取这里的默认值。非法值在 dry-run 阶段报错。

```yaml
algorithm:
  norm_adv_by_std_in_grpo: true  # false 只减组内均值，不除以标准差
actor_rollout_ref:
  rollout:
    temperature: 1.0  # 必须大于 0，Actor 用同一温度计算 logp
    top_p: 1.0
    top_k: -1  # -1 关闭
    enable_thinking: true  # 传给 tokenizer 的聊天模板
  actor:
    weight_decay: 0.01
    betas: [0.9, 0.999]
    clip_grad: 1.0  # 必须大于 0
    warmup_steps: 0
```

- `warmup_steps` 按 rollout 轮数计。设为 N 时，第 k 轮（从 0 计）的学习率系数为 (k+1)/(N+1)，第 N 轮起为 1。veRL 的首轮系数为 0，KTRL 要求每次发布的策略有变化，因此首轮取非零值。
- `top_p` 小于 1 或启用 `top_k` 时，Actor 仍按完整词表归一化计算 logp，与截断后的采样分布不同。

## 打分函数

单轮训练用 `reward.name` 选择打分方式。多轮训练由环境给奖励，不能写 `reward`。

| `reward.name` | 能打分的 `data_source` |
|---|---|
| `auto`（默认） | `math_dapo`、`hotpotqa` |
| `sql_execution` | 上面两种，加上 `synsql`。其他字段见 [SynSQL.md](SynSQL.md) |
| `custom` | 任意，由自己写的函数打分 |

启动服务前会逐行检查要用的数据，遇到不能打分的 `data_source` 或没有答案的行就报错并给出行号。

自己的打分函数写在一个 Python 文件里，不用改 `ktrl/`：

```yaml
reward:
  name: custom
  path: my_reward.py  # 相对路径以配方所在目录为准
  function: compute_score
  kwargs: {bonus: 0.1}  # 可选，传给函数
```

```python
def compute_score(data_source, solution_str, ground_truth, extra_info=None, bonus=0.0):
    return 1.0 + bonus if ground_truth in solution_str else 0.0
```

函数按 veRL 的 `custom_reward_function` 的方式调用，同一个文件两边都能用，veRL 里对应的字段是 `path`、`name`、`reward_kwargs`。需要注意：

- 数据是 parquet，每行要有 `prompt` 和 `reward_model.ground_truth`。`data_source` 和 `extra_info` 可选，没有时分别是 `None` 和空字典。veRL 会往 `extra_info` 里加 `num_turns` 等字段，KTRL 不加。
- 返回一个数，或带 `score` 的字典。字典的其他内容写入 `rewards.json` 的 `info`，要能转成 JSON。
- 函数出错、返回 NaN 或无穷大时停止训练，并给出数据行号。
- 逐条执行，没有超时，不支持 `async` 函数。每轮在新进程里运行，全局变量不会保留到下一轮。
- `data.overlong_buffer_tokens` 大于 0 时，过长的惩罚仍会加到得分上。`metrics.jsonl` 的 `answer_accuracy` 是得分大于 0 的比例。
- 训练中途改动这个文件会停止训练。它引用的其他文件不检查，所在目录要写进 `runtime.actor_pythonpath`。

## 多轮环境训练的 `multiturn` 字段

不写 `environment` 时，使用 SevenTask 的 ALFWorld、ScienceWorld、EnvScaler。每条数据用哪个环境，由数据行的 `extra_info.benchmark_task` 决定。配方里的 `task` 不会切换环境，只用来核对。

| 字段 | 作用 |
|---|---|
| `enabled` | 打开多轮训练 |
| `environment` | 可选，[接入自己的环境](#接入自己的环境)。写了它，下面标有 SevenTask 的字段就不能再写 |
| `task` | SevenTask：数据所属的环境名。启动服务前逐行核对，不一致就报错 |
| `start_index` | SevenTask，可选。数据文件第一行在原任务池中的序号，与数据的 `extra_info.index` 核对。不会跳过数据 |
| `split` | SevenTask，可选的说明文字，不影响运行。数据实际的 split 记录在 `prompt-provenance.json` |
| `shared_tasks_dir`、`bundle`、`bridge_python` | SevenTask：环境代码、环境数据和启动环境用的解释器 |
| `client_semaphore_cap` | 同时进行的生成请求上限，默认 32，最大 1024。小于 `max_running_requests` 会报错，后者默认等于每步的局数 |
| `observer_level` | 只能是 `formal`，可以不写 |
| `disable_kt_phase_profile` | 目前只能是 `true`，多轮不记录 KT 分阶段耗时 |
| `formal_observer_dir` | 可选，SevenTask 的显存记录工具所在目录。写了它，就要设置环境变量 `SEVENTASK_OBSERVER_LEVEL=formal` |
| `trace_dir`、`verify_param_change` | 可选的逐回合记录和参数变化检查 |

`rollout.enable_thinking: false` 时，模型直接输出的内容就是动作。为 `true` 时，动作取 `</think>` 之后的内容，没有写完思考的回合不执行动作。

### 接入自己的环境

写一个类，在配方里填它的路径和名字，不用改 `ktrl/`。完整例子是 [guess_number.py](guess_number.py)。

```yaml
multiturn:
  enabled: true
  environment:
    path: guess_number.py  # 相对路径以配方所在目录为准
    name: GuessNumber
    kwargs: {turns: 8}  # 可选，传给类的构造函数
```

训练数据是 JSON Lines 或 parquet，按文件顺序使用。每行要有 `prompt`，`extra_info` 可选，两者会原样传给环境：

```json
{"prompt": [{"role": "user", "content": "Guess my number between 1 and 100."}], "extra_info": {"target": 37}}
```

每局新建一个对象，要提供的成员见 [environment.py](../../ktrl/trainer/multiturn/environment.py)。需要注意：

- `step(action)` 每次往 `messages` 末尾追加一条 assistant 消息和至少一条回复，不能改前面的内容。`action` 为 `None` 表示思考没有写完。
- 不同的局在不同线程里同时运行，环境最多用 32 个线程（CPU 少于 28 核时是核数加 4），和生成请求分开。占用 CPU 多的环境请放到单独的进程。
- 任何一局出错（环境抛异常、推理服务断开、返回的 token 与概率对不上）都会停止训练，这一轮不更新权重，报错里写明是哪一局。模型给出无效动作不算出错，请在 `step` 里回复它，不要抛异常。长时间训练请设置 `trainer.save_freq`，出错后从最近的检查点续跑。
- 环境文件的 SHA256 写入 `resolved-plan.json`，训练中途改动这个文件会停止训练。它引用的其他文件不检查，同目录的模块也不会自动加入搜索路径，需要时设置 `PYTHONPATH`。

## 长时间驻留的多卡 Rollout

多次发布权重会反复捕获 CUDA Graph。部分 SGLang 版本的 custom all-reduce 会持续注册图内地址，最终可能报 `Rank data buffer is overflowed`。长训时建议在已有的 `rollout` 下加入这一项。

```yaml
actor_rollout_ref:
  rollout:
    disable_custom_all_reduce: true
```

`true` 通过 SGLang 的 `--disable-custom-all-reduce` 切换到 NCCL，保留 CUDA Graph，发布后默认重新捕获。省略此项沿用原有行为，显式 `false` 要求服务端保持开关关闭。启动时核对 `server-info.json` 中的 `disable_custom_all_reduce` 和 `disable_cuda_graph`。切换通信实现可能影响耗时和数值舍入，做性能对照时请记录实际配置。

### 原生全 GPU 推理的 CUDA Graph 复用

将以下配置合并到启用全部 GPU 专家的 Qwen3 MoE BF16 配方。默认关闭复用。仅在服务端启用 CUDA Graph 时使用。

```yaml
actor_rollout_ref:
  rollout:
    native_gpu_moe: true
    reuse_cuda_graph: true
    disable_custom_all_reduce: true  # 独立的通信选项，当前复测使用 NCCL
```

`reuse_cuda_graph: true` 由服务在睡眠唤醒和原地更新前后核对图、参数和缓冲区。地址或布局变化会阻断发布。完整检查点恢复仍重新捕获一次。通信后端单独配置。

### 发布与训推概率

下列字段合并到原配方同名节点。默认在 Actor 重算 old logp，记录有效生成 token 上的概率差，训练损失不做修正。

```yaml
actor_rollout_ref:
  rollout:
    calculate_log_probs: true  # false 关闭 rollout 逐 token 概率采集
algorithm:
  rollout_correction:
    bypass_mode: false  # true 直接使用 rollout logp，跳过 old logp 前向
    rollout_is: null  # null | token | sequence
    rollout_is_threshold: 2.0
    rollout_rs: null  # 例如 token_k1，启用时同时设置 rollout_rs_threshold
    rollout_rs_threshold: null
```

- 旁路、IS 和 RS 都要求启用概率采集。旁路与两项修正互斥。旁路下没有独立的 Actor 旧概率，指标缺失有明确含义。
- IS 使用 π_old/μ，支持单一正上限。RS 只改变训练掩码，整批均被拒绝时停止更新。例如 `rollout_rs: token_k1` 配 `rollout_rs_threshold: 2.0` 保留比率在 [0.5, 2] 内的 token。可组合逗号分隔的规则。支持 token、seq_sum、seq_mean 的 k1/k2/k3 及 seq_max 的 k2/k3。
- 通过 `metrics.jsonl` 的 `rollout_diff_tokens`、`token_mean_abs_actor_rollout_logp_diff` 及 `training/rollout_probs_diff_mean` 查看统计。概率差与 logp 差单位不同。

## Actor 热专家反向传输重叠

在已使用 [Actor 临时 GPU 热专家](../../ktrl/README.md#actor-临时-gpu-热专家) 的单机多卡配方里，可以在 `actor_rollout_ref.actor` 下设置以下字段。保留原有的 packed 存储、单线程池和双重算配置。

```yaml
hot_experts_per_layer: 128
hot_expert_token_window: 20480
hot_expert_backward_overlap: true
```

`hot_expert_backward_overlap` 默认关闭，开启时要求正的窗口大小，专家预算支持固定正整数或 `auto`。反向预读下一窗的输入与输出梯度，同时计算当前窗并回写上一窗的输入梯度。单窗口仍串行。双缓冲会占用额外显存，建议保持窗口不变，仅切换重叠开关做对照。开关不改变前向、专家归属、梯度合并或 rollout。请使用与此配置配套的 kt-kernel Python 源码。

## Qwen3-30B-A3B 配方

- HotpotQA 配方使用输入2560、输出1024、总上下文3584，8题×4答，minibatch4题，ppo_epochs1，TP8/FSDP2八rank，GAS2。
- [SynSQL 配方](qwen3_30b_synsql_grpo.yaml) 使用输入6144、输出2048、总上下文8192；数据格式与SQL奖励见 [SynSQL.md](SynSQL.md)。该示例默认八rank/GAS2。已有四卡在线运行将 TP/world_size 改为4、GAS改为4，使用实际模型和数据库路径。
- 已有30B SynSQL四卡6批/5有效轮/10更新验证，具体精度和运行范围见 [KTRL README](../../ktrl/README.md)。配方默认值与具体实验覆盖应分别核对。
