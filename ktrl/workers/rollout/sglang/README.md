# KT-SGLang rollout

KTRL 的 [在线控制器](../../../trainer/online_native.py) 启动仓库随附的 KT-SGLang，按当前策略版本提交 prompt token 和采样参数，读取回答 token、结束原因和逐 token logp。每批生成结束后排空服务，休眠以释放显存；Actor 更新后恢复服务、发布权重并确认 CUDA Graph 回放。[KT 原生参数](../../../../third_party/sglang/python/sglang/srt/server_args.py)

KTRL 默认共享 CPU 专家放置。Qwen3 MoE BF16 可移除共享数量，单独配置 `actor_rollout_ref.rollout.kt_num_gpu_experts`，Actor 仍为 0。详见[在线配方](../../../README.md)；`uniform` 使用原生 `generate_uniform_masks`，`frequency` 通过 `init_expert_location` 加载独立校准统计，复用 KT 的 `generate_gpu_experts_masks`。发布时，GPU 读取各层实际选中的逻辑 ID，CPU 只抽验其余专家。生成侧关闭动态迁移和临时全层 GPU prefill。[KT 专家实现](../../../../third_party/sglang/python/sglang/srt/layers/moe/kt_ep_wrapper.py)

`ktrl rollout` 是独立的单请求诊断。将 prompt token ID 写成 JSON 数组，运行 `python3 -m ktrl rollout --config ./my-recipe.yaml --prompt-file ./prompt-ids.json --output-dir ./runs/rollout-a01`。在线训练从 `ktrl run` 进入，见 [KTRL README](../../../README.md)。
