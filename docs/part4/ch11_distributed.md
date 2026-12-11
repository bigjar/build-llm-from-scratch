# 第 11 章：混合精度、显存优化与分布式训练（DDP / FSDP）

> **本章配套源码**：[src/wang_llm/training/distributed.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/distributed.py) · [src/wang_llm/training/checkpoint.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/checkpoint.py) · [src/wang_llm/training/trainer.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/trainer.py)

---

## 引子：从 Mac 笔记本无缝开上 8 卡 A100 的秘诀

很多研究者都有过这种痛苦经历：在自己电脑上写了一套跑得飞起的 PyTorch 单卡代码，等到终于申请到一台 8 卡 A100 服务器，结果为了适配多卡、混合精度、防 OOM 和断电续训，把整套代码重写了一遍，还顺手引入了 5 个新 Bug！

真正优秀的训练框架应该做到**“一套代码、零修改跨硬件迁移”**：
- 在 MacBook 上自动走 `mps`（`fp32`）；
- 在单张 RTX 4090 上自动切 `cuda` + `bf16`；
- 在 8 卡云端节点上只需把 `python` 换成 `torchrun --nproc_per_node=8`，瞬间变身 DDP 或 FSDP 分布式训练集群！

本章我们把支撑这套优雅抽象的四大工业基石全部拆开：**自动混合精度、显存三板斧、DDP vs FSDP 分布式原理、以及原子级断点续训与可观测性**。

---

## 11.1 混合精度（AMP）：为什么 `bf16` 是现代炼丹的绝对救星？

同样是 16 位浮点数（2 字节），`fp16` 和 `bf16` 的内部比特分配决定了完全不同的命运：

```text
fp32 (32 bit): [1 符号] [ 8 指数位 ] [       23 尾数位       ]   最大 ~3.4e38
fp16 (16 bit): [1 符号] [ 5 指数位 ] [   10 尾数位   ]           最大  65,504（极易溢出！）
bf16 (16 bit): [1 符号] [ 8 指数位 ] [ 7 尾数位 ]                最大 ~3.4e38（和 fp32 同量程！）
```

看到差距了吗？
- **`fp16`** 的指数位只有 5 位，最大值区区 `65,504`、最小正数也极易下溢成 `0`。因此在 `fp16` 下训练必须套一层 **`GradScaler`**——反向前先把 Loss 放大几千倍防止小梯度下溢，更新前再缩回来，一旦发现溢出还要跳过这一步！
- **`bf16`（Brain Float 16）** 干脆照抄 `fp32` 的 8 位指数，只截短了尾数精度——深度学习对小数点后第 5 位一点都不敏感，但对动态范围极其敏感！结果 `bf16` **既享受 2×–3× 的 Tensor Core 加速与显存减半，又彻底不需要 `GradScaler`**！

在 [distributed.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/distributed.py) 中，配置 `dtype: auto` 会自动帮你选出最稳妥的组合：

| 硬件环境 | `dtype: auto` 自动选择 | 是否开启 `GradScaler` |
| :--- | :--- | :--- |
| NVIDIA Ampere+（RTX 30/40、A100、H100） | **`bfloat16`** | 否 |
| 老款 NVIDIA GPU（V100 / T4） | **`float16`** | **自动开启** |
| Apple Silicon MPS / CPU | **`float32`** | 否 |

---

## 11.2 显存告急怎么办？工程三板斧

即使开了 `bf16`，把 `seq_len` 拉到 4096 或把模型放大到 1.5B，显存依然很容易亮红灯。这时候立刻亮出三板斧：

### 第一斧：梯度累积（Gradient Accumulation）+ `no_sync()`

大语言模型需要较大的全局 Batch Size（比如每次更新看 50 万个 Tokens）梯度才平滑，但单张卡一次只能塞下 `batch_size = 2`。

梯度累积的思路像**“蚂蚁搬家，凑够一车再发车”**：连续跑 $K$ 个小批次（`micro_step`），每次把损失除以 $K$ 后 `.backward()`（梯度自动累加到 `.grad` 上），攒满 $K$ 次后再统一执行一次 `optimizer.step()`！

$$\text{全局有效 Tokens/Step} = \text{world\_size} \times \text{batch\_size} \times \text{grad\_accum\_steps} \times \text{seq\_len}$$

!!! warning "多卡 DDP 必踩的性能陷阱：忘加 `model.no_sync()`！"
    在 DDP 多卡模式下，默认**每一次** `.backward()` 都会触发跨卡全量梯度同步（AllReduce）！如果你累积 8 个微步却没包 `no_sync()`，就会白白多做 **7 次完全无意义的跨卡网络通信**！  
    看 [trainer.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/trainer.py) 的标准写法——前 $K-1$ 个微步统统静默本地累加，只在最后 1 个微步同步：
    ```python
    is_last_micro = (micro_step == self.cfg.grad_accum_steps - 1)
    sync_ctx = (
        contextlib.nullcontext()
        if (is_last_micro or not hasattr(self.model, "no_sync"))
        else self.model.no_sync()
    )
    with sync_ctx:
        with self.dist_ctx.autocast():
            loss, extra, n_tokens = self.compute_loss(batch)
            scaled_loss = loss / self.cfg.grad_accum_steps
        self.scaler.scale(scaled_loss).backward()
    ```

### 第二斧：激活重计算（Gradient Checkpointing）

反向传播求导时，默认要把前向算出的每一层中间张量（几十 GB！）全留在显存里。开启 `grad_checkpointing: true` 后，前向每算完一层 `TransformerBlock` 就把中间细节全扔掉，只留一个入口输入；等反向传播退回到这一层时，再临时花一点算力重算一遍前向！

**性价比极其划算**：只多花 ~25% 的计算时间，却能立省 **60%–75% 的激活显存**，直接把能塞下的上下文长度翻两三倍！

### 第三斧：`torch.compile` 算子融合

在 CUDA 下打开 `compile: true`，PyTorch 会自动把 RMSNorm、RoPE、SwiGLU 里几十个零碎的小算子焊成几个极速 Triton Kernel，大幅减少 HBM 显存搬运，白捡 15%–30% 吞吐。

---

## 11.3 单卡不够？DDP 与 FSDP 的分工哲学

当 1 张卡装不下或算得太慢，就需要把多张 GPU 拧成一股绳：

```mermaid
flowchart LR
    subgraph DDP["DDP（每人带一套完整教材，分工做不同试卷）"]
        D0["GPU 0<br/>完整权重 + 完整优化器<br/>数据片 0"]
        D1["GPU 1<br/>完整权重 + 完整优化器<br/>数据片 1"]
        D0 <-->|"每步同步一次梯度 AllReduce"| D1
    end
    subgraph FSDP["FSDP（把厚教材拆成 8 册每人管 1 册，讲到哪章借哪章）"]
        F0["GPU 0<br/>1/N 权重 + 1/N 梯度 + 1/N 优化器"]
        F1["GPU 1<br/>1/N 权重 + 1/N 梯度 + 1/N 优化器"]
        F0 <-->|"按层 AllGather 借权重 / ReduceScatter 还梯度"| F1
    end
```

- **什么时候选 DDP？** 只要单张卡放得下模型的静态状态（例如 24GB 显卡训 125M–500M，或 80GB A100 训 1B），无脑选 **DDP**——通信最少、吞吐最高。
- **什么时候切 FSDP？** 一旦单卡静态状态逼近显存上限（比如 4×4090 训 1.5B，或 8×A100 训 7B+），立刻把配置里的 `distributed_strategy` 从 `ddp` 改成 `fsdp`！我们在 `wrap_model_distributed` 中按 `TransformerBlock` 粒度自动切分包装，8 张卡直接把单卡静态显存砍成原来的 **1/8**！

并且记住一个极易踩的分布式数据坑：**多卡环境下 `DistributedSampler` 每个 Epoch 必须调用 `sampler.set_epoch(epoch)`**，否则每一轮打乱出来的样本顺序完全一样，多卡等于白训重复数据！

---

## 11.4 生产级工程底线：原子断点续训与实时监控

跑过 3 天以上长训的人都懂那种绝望——训到第 70 小时机器突然重启，重启后发现 `latest.pt` 正在写到一半损坏了，三天算力瞬间归零！

为此，[checkpoint.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/checkpoint.py) 严守三条铁律：

1. **原子落盘（Write-then-Rename）**：永远先写入隐藏临时文件 `.step_0005000.pt.tmp`，全部刷盘成功后再用 POSIX 原子操作 `tmp_path.replace(step_path)` 一瞬间替换——哪怕在写入中途拔电源，旧的 `latest.pt` 和 `best.pt` 依然完好无损！
2. **自动轮转防爆盘**：一个 1.5B 模型的完整 Checkpoint（含优化器状态）高达 ~20 GB；`keep_last_n: 3` 自动保留最近 3 份步数快照 + 独立备份的 `best.pt`，绝不把硬盘塞满。
3. **`--resume-from` 与 `--init-from` 彻底分家**：
   - 预训练中途断电续跑：用 `--resume-from checkpoints/pretrain/latest.pt`，原样恢复模型、优化器动量、Scheduler 步数与 `best_val_loss`，无缝接上；
   - 预训练结束切入 SFT / DPO / GRPO：用 `--init-from`，只继承模型权重，优化器和学习率清零重新出发！

---

## 11.5 本章动手挑战与思考题

1. **亲测原子断点续训**：先跑 15 步预训练，再用 `--resume-from` 从第 15 步续跑到第 30 步，检查 `metrics.jsonl` 里的 `train/lr` 是否严丝合缝地延续了第 15 步的曲线（或者直接跑 `uv run pytest tests/test_smoke_e2e.py` 看完整自动化验证）。
2. **思考题**：为什么在开启 `GradScaler`（`CUDA + fp16`）时，必须先调用 `scaler.unscale_(optimizer)`，**之后**才能调用 `clip_grad_norm_(model.parameters(), max_norm=1.0)`？顺序颠倒会发生什么？

??? tip "参考答案与思路提示"
    因为 `GradScaler` 在反向传播前把 Loss 放大了 $S$ 倍（比如 $65536\times$），此时所有梯度也是放大后的 $S \cdot g$！如果你忘了先 `unscale_`，梯度裁剪会把放大后的梯度暴力砍到 `1.0`，等后续 `scaler.step()` 再除以 $S$ 时，真实梯度只剩下 $1/65536$，模型瞬间几乎停止学习！

---

至此，我们已经拥有了一台能从 MacBook 一直扩展到多卡集群的工业级预训练引擎。但基座模型现在还只是个“博学的续写机”——下一篇，让我们进入最能赋予模型“灵魂与思考力”的第五篇：[第 12 章：监督微调（SFT）与精确 Loss Mask](../part5/ch12_sft.md)！
