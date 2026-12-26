# 配置发送端权重 SHA256 线程数

本配置只控制发送端完整投影 SHA256，不改变接收端线程、共享槽数量、AMX 线程或任何校验覆盖。正式运行不自动测速或动态调参。

在现有训练 YAML 中加入：

```yaml
actor_rollout_ref:
  actor:
    publication:
      producer_hash_workers: 4
```

保持原有其它字段，使用原启动命令，例如 `python -m ktrl run --config recipe.yaml ...`。
未配置时为1。当前允许1–256整数（256为防止误输入的资源保护上限，不是推荐值），不再限定为8。过多线程可能竞争CPU/内存带宽。实际解析结果在运行计划/manifest的 `actor.publication` 中；发布索引也记录 `producer_hash_workers`。

临时覆盖 YAML：

```bash
KTRL_PUBLICATION_HASH_WORKERS=8 python -m ktrl run --config recipe.yaml ...
```

优先级：**环境变量 > YAML > 默认1**。显式无效YAML即使被环境覆盖也会报错，避免隐藏配置错误。分布式/容器启动时变量必须传入实际Actor进程（如Docker的 `-e`、现有launcher的环境白名单）；可通过各进程运行计划核对。删除环境变量才能恢复使用YAML，不将字符串 `auto` 当作线程数。

## 独立短测速（在训练前、空闲机器运行）

在仓库根目录，使用真实模型目录：

```bash
python -m ktrl.checks.benchmark.benchmark_hash \
  --model-dir /path/to/Qwen3-30B-A3B \
  --max-workers 16 \
  --sample-mib 512 --block-mib 32 \
  --repeats 2 --budget-seconds 30 \
  --out /path/to/new-hash-workers-report.json
```

脚本只读模型目录直属的 `*.safetensors` 文件，不导入Torch/模型、不使用GPU、不写模型。默认抽样512MiB，先预读后测速，含只读mmap页面及文件缓存开销；不会加载完整模型或复制一份权重。候选按当前CPU affinity限制，默认1/2/4/8/16（CPU不足时截断）；`--max-workers 32` 可扩展候选，`--workers 1 2 4 8 12` 可明确指定。

每轮轮换正反顺序，比较相同区间SHA并检查文件size/mtime/inode前后一致。权重文件必须保持不变，不应与checkpoint写入并发。预算是软时限：预读/在途hash安全结束后才退出，不强行终止读线程；磁盘慢时可能超过30秒。

在最快耗时的5%以内选更少线程，报告机器/CPU、样本字节与区间数、各档重复耗时、建议YAML。没有足够样本或未完成全部重复时标记 `inconclusive`，不输出推荐值。报告不覆盖已有文件，不自动改训练YAML。

这是**文件抽样、暖页条件下的哈希吞吐建议**，不是完整投影发布测速，不反映已加载Tensor的NUMA放置，也不证明端到端发布更快。将推荐值写入YAML后，用同校验的完整固定源发布短测复核；正式配对冻结数值，不每轮重新测速。实际权重校验始终重新计算全部投影SHA256，抽样校验结果不参与生产校验。
