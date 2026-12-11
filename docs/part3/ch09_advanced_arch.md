# 第 9 章：残差、记忆与稀疏注意力进阶——mHC、Engram 与动态稀疏注意力

> **本章配套源码**：[src/wang_llm/model/mhc.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/mhc.py) · [src/wang_llm/model/engram.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/engram.py) · [src/wang_llm/model/dsa.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/dsa.py) · [tests/test_deepseek_v4.py](https://github.com/bigjar/wang-llm/blob/main/tests/test_deepseek_v4.py)

---

## 引子：当 Transformer 撞上三堵物理高墙

走到第 8 章，我们已经拥有了一套非常能打的现代 MoE + MTP 架构。但如果你把视野拉向更深层、更大知识容量、百万级超长上下文，标准 Transformer 会依次撞上三堵极其顽固的物理墙：

1. **残差单车道堵车**：无论你把层数堆到 32 层还是 128 层，层与层之间传递信息的管道永远只有**一根单车道**（$\mathbf{x} \in \mathbb{R}^C$）。有人试过拓宽成 4 车道自由混流（超连接 Hyper-Connections），结果车流量越混越大，跑到第 20 层直接信号爆炸翻车！
2. **拿火箭引擎去背电话号码**：大模型每读到“莎士比亚”、“贝多芬第九交响曲”、“`torch.nn.functional`”，都要在早期层消耗大量昂贵的 FFN/MoE 算力，只为反复重构这些死记硬背的静态词组——就像让一位数学教授每次做题前都要重新推一遍九九乘法表。
3. **注意力二次方高墙**：输入拉到 10 万甚至 100 万 Token 时，每个词都要回头看前面所有 100 万个词，哪怕用上 FlashAttention，计算量 $O(L^2)$ 依然会把显卡烤焦。

本章的三个主角——**mHC**、**Engram** 和 **DSA**——正是分别精准拆掉这三堵墙的手术刀。更好玩的是，我们将把它们全部放进一个 33M 的 [nano_v4.yaml](https://github.com/bigjar/wang-llm/blob/main/configs/model/nano_v4.yaml) 里，让你在 Mac 笔记本上就能亲手跑通并验证它们与 KV-Cache 的**浮点级严格等价**！

---

## 9.1 mHC：给多车道立交桥加上“水量守恒定律”

### 为什么普通超连接会炸，而 mHC 稳如泰山？

标准残差连接只有 1 条流：$\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}(\mathbf{x}_l)$。  
超连接把每个 Token 的隐状态拓宽成 **$n$ 条并行残差流** $\mathbf{x}_l \in \mathbb{R}^{n \times C}$（比如 $n = 4$ 条独立车道）：

$$\mathbf{x}_{l+1} = \underbrace{\mathbf{H}_{\text{res}}^{(l)} \mathbf{x}_l}_{\text{4 条车道互相混流}} \;+\; \underbrace{\left(\mathbf{H}_{\text{post}}^{(l)}\right)^\top \mathcal{F}\!\left(\mathbf{H}_{\text{pre}}^{(l)} \mathbf{x}_l\right)}_{\text{汇入子层算完再分发回 4 车道}}$$

问题出在 $\mathbf{H}_{\text{res}}^{(l)} \in \mathbb{R}^{n \times n}$：如果这个 $4 \times 4$ 混流矩阵不受约束，假设它每层不小心把信号放大 `1.2` 倍，60 层连乘下来就是 $1.2^{60} \approx \mathbf{56,347}$ 倍——训练必崩无疑！

**mHC（Manifold-Constrained Hyper-Connections，流形约束超连接）**的解法宛如数学艺术品：**强迫每一层的 $\mathbf{H}_{\text{res}}$ 必须是一个双随机矩阵（Doubly Stochastic Matrix，落在 Birkhoff 多面体上）**：

- 矩阵里每个元素都 $\ge 0$；
- **每一行之和 $= 1$**（每条输出车道都是输入车道的凸加权平均，不会凭空造水）；
- **每一列之和 $= 1$**（每条输入车道的水量 100% 守恒地分配下去，不会凭空消失）。

根据线性代数定理，任何双随机矩阵的谱范数严格满足 **$\|\mathbf{H}_{\text{res}}\|_2 \le 1$**，而且**任意多层双随机矩阵连乘，结果依然是双随机矩阵**！无论模型堆到 100 层还是 1000 层，总信号能量绝对守恒、绝不爆炸！

### 手算一遍 Sinkhorn-Knopp 投影（$2 \times 2$ 迷你演练）

怎么把神经网络吐出的任意 $n \times n$ 原始打分矩阵 $\tilde{\mathbf{H}}$，优雅地投影成双随机矩阵？用 **Sinkhorn-Knopp 算法**——不断交替做“行归一化”和“列归一化”！

假设 $2 \times 2$ 正数矩阵 $\mathbf{M}^{(0)} = \begin{pmatrix} 4 & 1 \\ 2 & 2 \end{pmatrix}$：
1. **行归一化**（每行除以行和）：第 1 行除以 `5`，第 2 行除以 `4` → $\begin{pmatrix} 0.80 & 0.20 \\ 0.50 & 0.50 \end{pmatrix}$
2. **列归一化**（每列除以列和）：第 1 列除以 `1.30`，第 2 列除以 `0.70` → $\begin{pmatrix} 0.615 & 0.286 \\ 0.385 & 0.714 \end{pmatrix}$
3. 重复 10–20 轮，瞬间收敛到 $\begin{pmatrix} 0.667 & 0.333 \\ 0.333 & 0.667 \end{pmatrix}$——行和全为 `1.000`，列和全为 `1.000`！

### 工程实战避坑：为什么必须用 Log-Space 实现？

一开始我们在写 `sinkhorn_knopp` 时用线性域的 `m = exp(logits); m /= m.sum()`，结果在单元测试中遇到大方差随机矩阵时发生了浮点下溢导致行和偏离 `1.0`！

改成 **对数空间（Log-Space）`logsumexp` 迭代**后，数值稳定性瞬间拉满，完全告别下溢与 `clamp` 畸变（见 [src/wang_llm/model/mhc.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/mhc.py)）：

```python
def sinkhorn_knopp(logits: torch.Tensor, num_iters: int = 20) -> torch.Tensor:
    log_m = logits.float()
    for _ in range(num_iters):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)  # 行归一化
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)  # 列归一化
    return torch.exp(log_m).to(dtype=logits.dtype)
```

再加上静态偏置 `b_res` 对角初始化为 `+2.0`、非对角 `-2.0`（开局近似单位矩阵 $\mathbf{I}$），以及非负的 $\mathbf{H}_{\text{pre}} = \sigma(\cdot)$、$\mathbf{H}_{\text{post}} = 2\sigma(\cdot)$，mHC 就能无缝替换任何标准残差块。

---

## 9.2 Engram：给大模型配一本 $O(1)$“开卷小抄词典”

第 7 章的 MoE 叫**条件计算**（动态选专家算），而 **Engram** 补上了另一半拼图——**条件记忆（Conditional Memory）**：把不需要推理的静态 N-gram 词组知识，放进一组 $O(1)$ 查表就能拿到的超大哈希嵌入表里，直接把主干层的宝贵算力解放出来做真正的逻辑推理！

```mermaid
flowchart LR
    Tok["最近 N 个 Token ID<br/>(x_{t-2}, x_{t-1}, x_t)"] --> Hash["多头素数 Multiplicative-XOR 哈希"]
    Hash --> Lookup["O(1) 素数表查表 E_{n,k}"]
    Lookup --> Cat["拼接记忆向量 e_t"]
    Cat --> KV["k_t = RMSNorm(W_k e_t)<br/>v_t = W_v e_t"]
    H["当前主干隐状态 h_t"] --> Gate["上下文门控<br/>alpha = sigmoid(h_t · k_t / sqrt(d))"]
    KV --> Gate
    Gate --> Mod["过滤后记忆 m_t = alpha * v_t"]
    Mod --> Conv["因果深度可分离 Conv1d + SiLU"]
    Conv --> Out(("+ 注入主干"))
    Mod --> Out
```

它的精妙之处在于三道层层递进的防线：

1. **多头不同素数表抗碰撞**：比如同时查 2-gram `(x_{t-1}, x_t)` 和 3-gram `(x_{t-2}, x_{t-1}, x_t)`，每个阶数开 $K = 4$ 个独立哈希头，且每张表取互不相同的**素数长度**（如 `4093, 4099, 4111, 4127...`），把两个无关词组撞进同一个桶的概率压到极低。
2. **上下文门控（防“小抄抄错题”）**：万一发生哈希碰撞，或者遇到一词多义（比如“苹果”在水果语境和科技语境含义截然不同）怎么办？用当前带有全局语境的隐状态 $\mathbf{h}_t$ 与记忆键 $\mathbf{k}_t$ 做点积过 Sigmoid：
   $$\alpha_t = \sigma\!\left(\frac{\langle \text{RMSNorm}(\mathbf{h}_t),\ \text{RMSNorm}(\mathbf{W}_k \mathbf{e}_t) \rangle}{\sqrt{d}}\right)$$
   如果查出来的静态记忆和当前上下文风马牛不相及，$\alpha_t \to 0$ 一键静音，绝不乱插嘴！
3. **因果深度可分离 `Conv1d`**：对门控后的记忆序列做局部短窗平滑（`kernel_size=4`，严格左填充防泄露未来）。

!!! important "魔鬼工程细节：Engram 如何做到 KV-Cache 比特级等价？"
    训练时整个序列一口气算完，但推理 Decode 时每次只输入 **1 个新 Token**！如果没有前 `max_ngram - 1` 个历史 Token，你怎么拼 3-gram 哈希？没有前 `kernel_size - 1` 帧记忆状态，因果 `Conv1d` 怎么接着卷？  
    我们在 [cache.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/cache.py) 里只加了两个极轻量的尾部缓存字段：`recent_token_ids`（最后 2 个 Token ID）和 `engram_conv_states`（最后 3 帧 Conv 状态）。实测验证：**mHC + Engram + MoE 全开时，KV-Cache 逐步解码与全量前向的最大误差低至 `1.49e-7`（纯 float32 浮点舍入精度）！**

---

## 9.3 DSA：给长上下文注意力装上“图书索引卡”

当上下文拉到几万甚至百万 Token 时，每个词其实只和前面极少数关键位置真正相关。**DSA（DeepSeek Sparse Attention）**在正式做昂贵的 GQA 注意力之前，先派一个极轻量的 **Lightning Indexer（闪电索引器）**快速扫一遍历史，挑出最重要的 Top-$K$ 个位置：

$$I_{t, s} = \sum_{j=1}^{H_{\text{idx}}} w_{t, j} \cdot \text{ReLU}\!\left( \mathbf{q}_{t, j}^{\text{idx}} \cdot \mathbf{k}_{s}^{\text{idx}} \right)$$

为什么它叫“闪电”？因为索引器头数少（如 4 头）、维度小（如 32 维）、所有头共享同一个 `k_idx`，而且激活函数是极快的 `ReLU`！算出打分后，只把得分最高的 Top-$K$ 个历史键标为 `True`，其余全部屏蔽，把主注意力的复杂度从 $O(L^2)$ 压成 $O(L \cdot K)$。

### 我们在写单测时亲手踩过的一个真实彩蛋！

在 [tests/test_deepseek_v4.py](https://github.com/bigjar/wang-llm/blob/main/tests/test_deepseek_v4.py) 验证“开启 DSA 后的 KV-Cache 与全量前向等价性”时，我们第一次跑居然报了 `max_diff = 2.04e-3`！排查 30 秒就抓住了元凶：

- 刚随机初始化时，约一半的 $\mathbf{q} \cdot \mathbf{k} < 0$，过完 `ReLU` 全部变成**并列 `0.0`**；
- 当多个历史位置并列 `0.0` 时，`torch.topk` 在全量矩阵 `[B, 14, 14]` 和单步切片 `[B, 1, 14]` 上因 `1e-7` 浮点尾差，可能把并列零分挑出不同的索引！

解决方案既优雅又有物理意义——在 `scores` 上叠加一个**与序列长度无关的微小近邻决胜偏置**：

```python
k_pos_tie = torch.arange(kv_len, device=device, dtype=torch.float32)
scores = scores + (1e-5 / max(self.max_position_embeddings, 1)) * k_pos_tie.view(1, 1, kv_len)
```

平局时确定性地优先关注更近的上下文，且同一位置 $s$ 的偏置值在 Prefill 和 Decode 阶段严格恒定——加完这 2 行，全栈 V4（mHC + Engram + DSA + QK-Norm + MoE）的 KV-Cache 等价测试瞬间全绿！

---

## 9.4 本章动手挑战与思考题

1. **在你的笔记本上亲手跑通全栈 V4 模型**：
   ```bash
   uv run pytest tests/test_deepseek_v4.py
   ```
   然后用 [configs/model/nano_v4.yaml](https://github.com/bigjar/wang-llm/blob/main/configs/model/nano_v4.yaml) 配合 `pretrain_2026.yaml` 跑 20 步，感受 mHC + Engram + DSA + MoE + MTP 齐飞的顺畅感！
2. **思考题**：在第 10 章引入 Muon 优化器（专门对 2D 线性矩阵做正交化更新）时，Engram 里的哈希查表权重 `engram.tables.*.weight` 明明也是 2D 张量 `[M, head_dim]`，为什么我们必须把它排除出 Muon、改交给 AdamW？

??? tip "参考答案与思路提示"
    `engram.tables` 和 `tok_embeddings` 一样是**稀疏行查表（Lookup Table）**，每步只有被哈希命中的少数几行有非零梯度，它不是作用于整个向量空间的线性变换矩阵；强行对稀疏查表矩阵做 Newton-Schulz 正交化会把大量未命中的零行搅成稠密噪声，彻底毁掉记忆表！在 [optimizer.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/optimizer.py) 中，我们已明确把 `tok_embeddings`、`lm_head` 和 `engram.tables` 统一路由给 AdamW。

---

至此，从经典底座到最前沿架构的每一块积木都已就位。接下来进入第四篇，我们要打造一台动力澎湃的训练引擎——先看如何用更聪明的优化器把有限算力榨出双倍效率：[第 10 章：优化器与学习率调度——AdamW、Muon 与 WSD](../part4/ch10_optimizer.md)。
