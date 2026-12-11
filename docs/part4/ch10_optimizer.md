# 第 10 章：优化器与学习率调度——AdamW、Muon 与 WSD

> **本章配套源码**：[src/wang_llm/training/optimizer.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/optimizer.py) · [configs/train/pretrain_2026.yaml](https://github.com/bigjar/wang-llm/blob/main/configs/train/pretrain_2026.yaml)

---

## 引子：换个优化器，真的能凭空省下 40% 显卡电费吗？

在深度学习圈子里，过去将近十年有一个几乎无人挑战的默认共识：“预训练大模型？无脑 `AdamW + Cosine Decay` 就完事了！”

直到近两年，两股新风把这套铁律狠狠撕开了一道口子：

1. **优化器革命（Muon）**：大家突然意识到，AdamW 把一个 $4096 \times 4096$ 的权重矩阵拆成 1,677 万个互不相干的小数各自调步长，压根没利用“它是二维线性变换矩阵”的几何结构！改用基于 **Newton-Schulz 正交化**的 Muon 后，同等算力预算下收敛速度直接快了 **1.5×–2×**；
2. **调度器革命（WSD）**：传统的 Cosine Decay 逼着你在开训第一天就写死总步数 `max_steps`——训到一半老板突然批了双倍预算想接着训？对不起，余弦学习率已经掉到谷底，强行续训全线崩溃！而三段式 **WSD（Warmup-Stable-Decay）** 让你想训多久训多久，最后随时优雅着陆退火。

这一章，我们把 **AdamW 的魔鬼细节、Muon 的正交化魔法、以及 WSD 的退火艺术** 全部讲透并落地成可直接切换的纯 PyTorch 代码。

---

## 10.1 先把 AdamW 用对：90% 的人漏掉的三颗螺丝

即便在今天，Embedding、输出头和 1D 归一化层依然离不了 AdamW。但默认直接写 `torch.optim.AdamW(model.parameters())` 往往会埋下三个隐患：

1. **绝不能给 RMSNorm 和 Bias 加 Weight Decay！**  
   权重衰减 $\theta \leftarrow (1 - \eta\lambda)\theta$ 本意是防止大矩阵过拟合；但 `RMSNorm.weight` 是一个初始化为全 `1.0` 的 1D 缩放向量，如果你不断把它往 `0` 拽，整层信号尺度会越缩越小！正确做法是按维度分组：`param.ndim >= 2` 施加 `weight_decay=0.1`，`param.ndim < 2` 严格设为 `0.0`。
2. **把 `beta2` 从默认 `0.999` 降到 `0.95`**：  
   二阶矩 $v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$ 记录梯度方差的历史记忆。`0.999` 相当于记住过去 1,000 步——大模型训练中一旦某步突然遇到脏数据产生梯度尖峰，老记忆反应太慢就会酿成 Loss Spike！改成 `0.95`（只记最近 ~20 步）后，优化器反应敏捷得多，训练稳如老狗。
3. **CUDA 下开启 `fused=True`**：  
   原生 Python 循环逐张量更新几百个参数会触发几百次小 CUDA Kernel 启动；开启 `fused=True` 直接合并成融合算子，白嫖 5%–10% 整体吞吐。

---

## 10.2 Muon 优化器：让矩阵梯度的所有方向“齐步走”

### 为什么 AdamW 在 2D 矩阵上其实有点“偏科”？

把某层权重矩阵 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 的动量梯度 $\mathbf{M}$ 做一次奇异值分解（SVD）：$\mathbf{M} = \mathbf{U} \mathbf{\Sigma} \mathbf{V}^\top$。

你会发现一个惊人现象：**梯度的奇异值极其贫富不均**！前 1–2 个主奇异值大得惊人（对应最高频词和最粗粒度的模式），而剩下几百个奇异值微弱得几乎听不见（对应精细语法与长尾逻辑）。于是每走一步，网络都在疯狂重复更新那 1–2 个最吵的方向，其余几百个维度爬得像蜗牛！

**Muon 的核心直觉无比爽快**：既然奇异值贫富悬殊，那就干脆把所有非零奇异值**全部拉平成 `1`**！

$$\text{Orth}(\mathbf{M}) = \mathbf{U} \mathbf{I} \mathbf{V}^\top = \mathbf{U} \mathbf{V}^\top$$

每个正交特征方向瞬间获得完全平等的步长——矩阵更新不再“偏科”，几百个隐空间维度齐头并进！

### 不用昂贵 SVD：5 步纯矩阵乘法的 Newton-Schulz 魔法

真在每步训练对几百个大矩阵跑 SVD 会把 GPU 慢死。Muon 借用了数值线性代数里的神技——**5 步五次 Newton-Schulz 迭代**，全程只用 GPU 最擅长的矩阵乘法（GEMM）就能飞速逼近 $\mathbf{U}\mathbf{V}^\top$：

$$\mathbf{X}_0 = \frac{\mathbf{M}}{\|\mathbf{M}\|_F + \epsilon}, \qquad \mathbf{X}_{k+1} = a \mathbf{X}_k + \Big(b (\mathbf{X}_k \mathbf{X}_k^\top) + c (\mathbf{X}_k \mathbf{X}_k^\top)^2\Big)\mathbf{X}_k$$

配合经过精心优化的五次多项式系数 $(a, b, c) = (3.4445, -4.7750, 2.0315)$，仅仅迭代 **5 步**，原本分散在 $(0, 1]$ 之间的所有奇异值就被齐刷刷地压进 $[0.85, 1.15]$ 附近！

```python
def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    work_dtype = torch.bfloat16 if g.device.type == "cuda" else torch.float32
    x = g.to(dtype=work_dtype)

    # 保证“行数 <= 列数”，这样 x @ x.T 是更小的方阵，计算更快！
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.T

    x = x / (x.norm() + eps)
    for _ in range(steps):
        a_mat = x @ x.T
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x

    return (x.T if transposed else x).to(dtype=g.dtype)
```

### 规模化落地的两招点睛之笔（Moonlight 配方）

要把 Muon 真正用稳，必须补上两块拼图（详见 [optimizer.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/optimizer.py) 的 `MuonAdamW`）：

1. **混合参数路由（Hybrid Routing）**：
   - **走 Muon**：所有隐藏层 2D 权重矩阵（`q/k/v/o_proj`, `gate/up/down_proj`, MoE 专家权重, mHC 投影等）；
   - **走 AdamW**：`tok_embeddings`、`lm_head`、`engram.tables`（稀疏查表类）和所有 1D Norm 权重。
2. **RMS 对齐缩放 + 解耦权重衰减**：
   一个 $m \times n$ 的正交矩阵，其元素的均方根值约等于 $\frac{1}{\sqrt{\max(m, n)}}$——矩阵越大，单元素更新越小。乘上对齐系数 $0.2 \cdot \sqrt{\max(m, n)}$ 后，不同形状层的更新 RMS 统统对齐到与 AdamW 一致的 `~0.2`，再叠加上解耦 Weight Decay，从此再也不用为 Muon 费劲调参！

---

## 10.3 学习率调度：从“定死终点”的 Cosine 到“随时着陆”的 WSD

如果把预训练比作开飞机：

- **Cosine Decay**：起飞前必须精确报备飞行里程（比如飞 1,000 公里）。一路慢慢往下滑翔，到了第 1,000 公里刚好贴地。缺点是**毫无弹性**——万一飞到 800 公里觉得数据还没吃够，想改飞 2,000 公里，飞机已经快着陆了，根本拉不起来！
- **WSD（Warmup-Stable-Decay）**：彻底把“巡航”和“降落”拆开！

```mermaid
flowchart LR
    W["1. Warmup 起飞爬坡<br/>0 → max_lr (线性升温)"] --> S["2. Stable 高空巡航<br/>恒定 max_lr<br/>(随时保存 Checkpoint，想续飞多久就飞多久!)"]
    S --> D["3. Decay 优雅降落（退火）<br/>最后 10–15% 步数 1-sqrt 退火至 min_lr<br/>同时切入高密度教材 / 代码语料！"]
```

### 为什么退火期（Decay / Mid-training）是训出好模型的“作弊码”？

高空巡航（Stable 阶段）时，较高的恒定学习率让模型在广袤的 Loss 地形里大步探索；等到最后 10%–15% 步数开启 $1 - \sqrt{p}$ 快速退火时，配合把数据配比切换成**精挑细选的高质量教材、代码与长文**——模型就像落入深邃盆地的滚珠，验证集 Loss 往往在最后这 10% 步数里断崖式暴跌！

看看我们在 `WSDScheduler` 里的实现——所有参数组按各自的 `initial_lr` 等比例缩放，所以 `Muon` 组（如 `muon_lr = 2e-3`）和 `AdamW` 组（如 `learning_rate = 1e-3`）会完美步调一致地升温、巡航、退火：

```python
def get_multiplier(self, step: int | None = None) -> float:
    s = self.current_step if step is None else step
    if self.warmup_steps > 0 and s < self.warmup_steps:
        return float(s + 1) / float(self.warmup_steps)
    if s < self.decay_start or self.decay_steps == 0:
        return 1.0
    if s >= self.max_steps:
        return self.min_ratio
    progress = float(s - self.decay_start) / float(self.decay_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress)) if self.decay_type == "cosine" else (1.0 - math.sqrt(progress))
    return self.min_ratio + coeff * (1.0 - self.min_ratio)
```

---

## 10.4 本章动手挑战与思考题

1. **同台竞技实验（AdamW vs Muon）**：用同一个随机种子（`seed=42`），分别运行 200 步 `scripts/pretrain.py --optimizer adamw` 和 `--optimizer muon --lr-scheduler wsd`，对比两者的验证集 Loss 曲线——亲眼看看 Muon 在小规模语料上快了多少步！
2. **思考题**：为什么 Newton-Schulz 迭代里在第一步必须先算 `x = x / (x.norm() + eps)`？如果不做这一步归一化直接迭代会怎样？

??? tip "参考答案与思路提示"
    五次多项式 $f(\sigma) = a\sigma + b\sigma^3 + c\sigma^5$ 只在区间 $\sigma \in (0, 1]$ 内收敛到 $1$！如果某个奇异值 $> 1.2$，五次方 $c\sigma^5$ 会让矩阵在 2 步内直接爆炸成 `inf`！除以 Frobenius 范数 $\|\mathbf{M}\|_F = \sqrt{\sum \sigma_i^2}$ 可以严格保证最大奇异值 $\sigma_{\max} \le 1$，让 5 步迭代稳稳落入收敛域！

---

优化器和学习率已经调校到最佳状态。接下来，我们看看如何把这套训练循环装上混合精度、显存压缩与多卡分布式涡轮增压器：[第 11 章：混合精度、显存优化与分布式训练（DDP / FSDP）](ch11_distributed.md)。
