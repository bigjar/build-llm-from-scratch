# 第 11 章：混合精度、显存优化与分布式训练（DDP / FSDP）

> **本章配套源码**：[src/wang_llm/training/distributed.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/distributed.py) · [src/wang_llm/training/checkpoint.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/checkpoint.py) · [src/wang_llm/training/trainer.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/trainer.py)

---

## 11.1 自动混合精度（AMP）：`bf16` vs `fp16` vs `fp32`

混合精度通过把大矩阵乘法放到 16 位 Tensor Core 执行、同时将主权重与归约保留在 `fp32`，实现 **2×–3× 吞吐加速**与近半激活显存节省：

| 精度 | 指数位 / 尾数位 | 动态范围 | 是否需要 `GradScaler` | 适用设备 |
| :--- | :--- | :--- | :--- | :--- |
| **`bf16`** | 8 / 7 | 与 `fp32` 相同（不易溢出） | **不需要** | NVIDIA Ampere+（RTX 30/40、A100、H100）**首选** |
| **`fp16`** | 5 / 10 | 较窄（最大 65504，易下溢） | **必须开启** | 老架构 GPU（V100、T4） |
| **`fp32`** | 8 / 23 | 完整精度 | 不需要 | CPU 与 Apple Silicon MPS 小规模调试最稳 |

在 [distributed.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/distributed.py) 中，`dtype: auto` 会自动探测硬件能力并选出最安全高效的默认精度；只有 `CUDA + fp16` 组合才激活 `torch.amp.GradScaler("cuda")`。

---

## 11.2 显存优化三板斧

当模型尺寸或上下文长度撞上单卡显存上限时，有三大核心工具可以立即释放显存：

### 1. 梯度累积（Gradient Accumulation）

大语言模型训练通常需要较大的全局批次（如 0.5M–4M tokens/step）才能稳定收敛。单卡装不下大 `batch_size` 时，可将一次更新拆为 $K$ 个 `micro_step`，累加梯度后再执行一次 `optimizer.step()`：

$$\text{全局有效 Token 数} = \text{world\_size} \times \text{batch\_size} \times \text{grad\_accum\_steps} \times \text{seq\_len}$$

**多卡 DDP 性能关键点**：前 $K - 1$ 个微步必须包在 `model.no_sync()` 上下文中，避免每次微步都触发昂贵的跨卡 `AllReduce` 通信，只在最后一个微步同步一次梯度！

### 2. 激活重计算（Gradient Checkpointing）

反向传播默认需要缓存所有 $L$ 层的中间激活值。开启 `grad_checkpointing: true` 后，前向只保存每个 `TransformerBlock` 的输入，反向传播到该层时再临时重算一次前向——用约 **25%–33% 的额外计算时间**换取 **60%–75% 的激活显存下降**。

### 3. `torch.compile` 算子融合

在 CUDA 环境下开启 `compile: true`，PyTorch Inductor 会把 RMSNorm、RoPE、SwiGLU 等大量小算子融合为单一 Triton Kernel，减少显存往返读写，吞吐常可再涨 15%–30%。

---

## 11.3 从单卡到多卡集群：DDP 与 FSDP

```mermaid
flowchart LR
    subgraph DDP["DDP (数据并行)"]
        G0["GPU 0: 完整权重 + 完整优化器"]
        G1["GPU 1: 完整权重 + 完整优化器"]
        G0 <-->|"仅同步梯度 AllReduce"| G1
    end
    subgraph FSDP["FSDP (完全分片数据并行)"]
        F0["GPU 0: 1/N 权重 + 1/N 梯度 + 1/N 优化器"]
        F1["GPU 1: 1/N 权重 + 1/N 梯度 + 1/N 优化器"]
        F0 <-->|"按层 AllGather / ReduceScatter"| F1
    end
```

- **DDP（DistributedDataParallel）**：每张卡持有完整模型与优化器副本，只切分数据。通信最少、速度最快，适合 **单卡放得下静态状态**的模型（如 25M–500M，或 80GB A100 上的 1B）。
- **FSDP（FullyShardedDataParallel）**：将模型权重、梯度与优化器状态全部切分到 $N$ 张卡上（ZeRO-3 思想），前向/反向执行到某层 `TransformerBlock` 时再按需 `AllGather` 收集完整权重，算完立刻释放。单卡静态显存降至 $1/N$，轻松在 4×4090 或 8×A100 上训 1.5B–7B+ 模型。

在 `wang-llm` 中，无需改一行代码，只需用 `torchrun` 拉起并指定 `distributed_strategy: ddp | fsdp`：

```bash
uv run torchrun --standalone --nproc_per_node=8 scripts/pretrain.py \
  --model-config configs/model/1.5b.yaml \
  --train-config configs/train/pretrain_1.5b_fsdp.yaml
```

---

## 11.4 工程健壮性：原子断点续训与训练可观测性

长时间训练一定会遇到机器抢占、断电或磁盘满载，训练引擎必须把**崩溃恢复**作为一等公民：

1. **原子写入与轮转（[checkpoint.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/checkpoint.py)）**：先写入隐藏临时文件 `.step_0001000.pt.tmp`，落盘成功后再原子 `rename` 覆盖目标文件，同时维护 `latest.pt`、`best.pt`，并自动清理超出 `keep_last_n` 的历史快照防止撑爆硬盘。
2. **完整状态恢复 vs 权重初始化解耦**：
   - `--resume-from`：同时恢复模型权重、优化器动量状态、Scheduler 步数与 `best_val_loss`，用于中断续训；
   - `--init-from`：仅加载模型权重（重置优化器与步数），用于 Pretrain → SFT → DPO / GRPO 跨阶段衔接。
3. **关键监控指标**：每个日志步同步输出到控制台、`metrics.jsonl` 及可选的 TensorBoard / Weights & Biases：
   - `train/loss` 与 `val/ppl`（验证集困惑度 $\exp(\text{val\_loss})$）
   - `train/grad_norm`（正常预训练应稳定在 `0.5–1.5`，持续飙升意味着学习率过大或出现脏数据）
   - `perf/tok/s`（有效全局吞吐）
   - `train/mtp_loss` 与 `moe/max_load_ratio`（前沿架构专属健康指标）
