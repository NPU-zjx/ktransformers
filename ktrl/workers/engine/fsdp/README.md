# HF/FSDP2 + KT Actor

KTRL 将训练批次交给 Actor，Actor 复用 HF、PyTorch FSDP2 和 KT 已有的微调能力。`config.py` 解析 FSDP2、rank 数、训练精度及专家放置。路由专家由 KT 在 CPU 上管理，attention、router 和共享路径等参数由 GPU 侧 FSDP2 管理。[KT 模型加载](../../../../kt-kernel/python/sft/wrapper.py)

Actor 和 rollout 使用同一个逐层专家放置。Actor 复用 KT SFT 的 `KTMoEFunction.backward` 和已绑定的专家优化器梯度路径；多 rank 的输入梯度与路由权重梯度按原路径返回。KTRL 连接 GRPO loss，核验有效 token 归一化、累积、裁剪和 owner 更新。发布阶段只传新参数，并按 CPU 专家和 GPU 参数的归属分别记传输字节。真实驻留和数值由 M2 验收。[KT 参数接口](../../../../kt-kernel/python/sft/lora.py) · [KT autograd](../../../../kt-kernel/python/sft/autograd.py)

[actor_update.py](actor_update.py) 把 GRPO 的 token loss 交给支持 KT 的 Transformers Trainer。常驻模式在每次更新后导出模型权重并等待控制器发来新批次。进入下一次反向前逐 rank 核验参数和 Adam 状态接续。固定批和单层对照是独立的诊断入口。

单轮入口 `actor_update.py` 和多轮入口 [actor_entry.py](../../../trainer/multiturn/actor_entry.py) 共用 `actor/` 里的五个模块：[actor_batch.py](actor/actor_batch.py) 读取和校验批次；[logprob.py](actor/logprob.py) 计算单轮和梯度诊断用的 token 概率，多轮用分块的 [chunked_logprob.py](../../../trainer/multiturn/chunked_logprob.py)；[actor_setup.py](actor/actor_setup.py) 负责启动，包括进程组、模型加载和训练参数；[actor_rounds.py](actor/actor_rounds.py) 负责常驻流程，包括导出权重、让出显存、等待发布、核对控制器消息的轮次和版本、恢复状态和进入下一轮；[actor_trainer.py](actor/actor_trainer.py) 是唯一的训练器实现，包括 loss、优化器、调度、裁剪、检查点和冻结旧概率。两个入口只提供各自的概率计算、轮次检查和只读的观察钩子，钩子不得修改 loss、mask 或梯度。
