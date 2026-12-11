# 第 10 章：优化器与学习率调度——AdamW、Muon 与 WSD

> **本章配套源码**：[src/wang_llm/training/optimizer.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/optimizer.py)

---

## 10.1 经典基线：参数分组 AdamW

AdamW 是过去多年大语言模型预训练的绝对主力。与传统 L2 正则化不同，AdamW 将权重衰减（Weight Decay）与自适应梯度步长**解耦**：

$$\theta_{t} = (1 - \eta_t \lambda)\theta_{t-1} - \eta_t \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

在 LLM 工程中，有三条必须遵守的 AdamW 黄金细节：

1. **按维度分组做 Weight Decay**：
   - `param.ndim >= 2`（线性投影矩阵、词嵌入）：施加 `weight_decay`（如 `0.1`）；
   - `param.ndim < 2`（RMSNorm 缩放向量、偏置）：`weight_decay = 0.0`（衰减归一化缩放系数会直接破坏特征尺度）。
2. **`beta2 = 0.95` 而非默认 `0.999`**：大模型梯度分布随训练阶段快速漂移，更短的二阶矩窗口（`0.95`）能更快响应梯度方差变化，显著减少 Loss Spike。
3. **CUDA Fused Kernel**：在 NVIDIA GPU 上自动启用 `AdamW(..., fused=True)`，把所有参数更新融合为少量 CUDA Kernel，显著降低 Python 调度开销。

---

## 10.2 Muon 优化器：让 2D 权重矩阵沿正交方向高效更新

AdamW 把神经网络里的每个标量参数当成彼此独立的数字去归一化，却忽略了一个本质事实：**Transformer 隐藏层里的权重都是 2D 线性变换矩阵**。

观察训练中矩阵梯度 $\mathbf{G} \in \mathbb{R}^{m \times n}$ 的奇异值分布会发现，少数几个主奇异方向往往支配了整个更新量，导致大量隐空间维度学习极其缓慢。

**Muon（MomentUm Orthogonalized by Newton-Schulz）**的核心思想极其直接：对 Nesterov 动量缓冲 $\mathbf{M}_t$ 做近似**极分解（Polar Decomposition）**，将其全部非零奇异值拉平为 $1$：

$$\text{Orth}(\mathbf{M}_t) = \mathbf{U} \mathbf{V}^\top, \qquad \text{其中 } \mathbf{M}_t = \mathbf{U} \mathbf{\Sigma} \mathbf{V}^\top$$

直接做 SVD 分解太慢，Muon 改用仅需矩阵乘法的 **5 步五次牛顿-舒尔茨（Newton-Schulz）迭代**在 GPU 上高速逼近 $\mathbf{U}\mathbf{V}^\top$：

$$\mathbf{X}_0 = \frac{\mathbf{M}_t}{\|\mathbf{M}_t\|_F + \epsilon}, \qquad \mathbf{X}_{k+1} = a \mathbf{X}_k + \left(b (\mathbf{X}_k \mathbf{X}_k^\top) + c (\mathbf{X}_k \mathbf{X}_k^\top)^2\right) \mathbf{X}_k$$

采用优化五次系数 $(a, b, c) = (3.4445, -4.7750, 2.0315)$，只需 5 步即可在 `bf16` / `fp32` 下高效收敛，在同等算力预算下往往比 AdamW 节省 30%–50% 训练步数。

### 混合路由与 RMS 对齐缩放（Moonlight 配方）

在大模型规模化落地 Muon 时，有两个必须注意的工程要点：

1. **并非所有参数都适合 Muon**：词嵌入 `tok_embeddings`、输出头 `lm_head`、Engram 查表 `engram.tables` 以及 1D 归一化权重没有真正的双线性矩阵结构，必须路由给 **AdamW**；只有隐藏层 2D 权重矩阵使用 **Muon**。
2. **RMS 对齐缩放**：不同层的矩阵形状 $(m, n)$ 不同，正交矩阵的均方根值随维度变化。乘以维度对齐系数 $0.2 \sqrt{\max(m, n)}$ 后，Muon 更新步长的 RMS 与 AdamW 保持同一量级，无需为每层单独调学习率，且可以安全复用 AdamW 的 `weight_decay`：

```python
update = zeropower_via_newtonschulz5(g + momentum * buf, steps=5)
scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
if wd != 0.0:
    p.mul_(1.0 - lr * wd)
p.add_(update, alpha=-lr * scale)
```

在 [optimizer.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/optimizer.py) 中，我们将混合优化器封装为标准 `torch.optim.Optimizer` 子类 `MuonAdamW`，使其天然兼容 `GradScaler`、任意 LR Scheduler 与断点保存恢复。

---

## 10.3 学习率调度：从 Cosine Decay 到 WSD

### Cosine Warmup 的工程局限

传统的 Warmup + Cosine Decay 要求在启动训练前就**彻底锁死总步数 `max_steps`**。如果你训完 50B tokens 后想再续训 50B tokens，余弦曲线已经降到底部，强行拉高学习率会导致 Loss 剧烈震荡。

### WSD（Warmup-Stable-Decay）调度器

现代大规模持续预训练普遍转向三段式 **WSD** 调度：

```mermaid
flowchart LR
    W["1. Warmup 阶段<br/>0 -> max_lr (线性爬坡)"] --> S["2. Stable 平台期<br/>恒定 max_lr (可随时延长/续训)"]
    S --> D["3. Decay 退火期<br/>max_lr -> min_lr (1-sqrt 或 Cosine)<br/>配合切换高质量教材/代码数据"]
```

1. **Warmup**：线性升温，防止初始随机梯度冲毁权重。
2. **Stable**：长期保持峰值学习率平台，在平台期任意节点保存的 Checkpoint 都可以随时拉长继续训练。
3. **Decay（退火 / Mid-training）**：在最后约 10%–15% 步数内用 $1 - \sqrt{p}$（或余弦）平滑退火至 `min_lr`，同时把数据配比切换为高密度教材、代码与长上下文语料——实验表明退火阶段往往能一口气把验证集 Loss 再砸下一个台阶！

---

## 10.4 如何在配置中一键切换

在 `configs/train/pretrain_2026.yaml` 中，只需两行配置即可开启 Muon + WSD：

```yaml
optimizer: muon
learning_rate: 1.0e-3
muon_lr: 2.0e-3
lr_scheduler: wsd
wsd_decay_type: 1-sqrt
```

通过统一的 `initial_lr` 比例缩放机制，Scheduler 会按相同比例同步缩放 Muon 参数组与 AdamW 参数组的学习率。
