# 第 5 章：旋转位置编码（RoPE）与长上下文基础

> **本章配套源码**：[src/wang_llm/model/rope.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/rope.py)

---

## 5.1 为什么注意力需要位置编码？

自注意力机制的核心运算 $\text{softmax}(QK^\top / \sqrt{d_k})V$ 本身是**置换等变（Permutation Equivariant）**的：如果不注入位置信息，“狗咬人”和“人咬狗”在注意力眼里完全一样。

位置编码经历了三代演进：

1. **绝对位置编码（Sinusoidal / Learned Positional Embedding）**：在输入 Embedding 上直接相加位置向量。缺陷明显——无法自然泛化到超出训练长度的序列，且无法显式表达两个词之间的“相对距离”。
2. **加性相对位置偏置（ALiBi / T5 Bias）**：直接修改注意力分数矩阵，但需要定制注意力核，不利于与原生 FlashAttention 融合。
3. **旋转位置编码（RoPE, Su et al. 2021）**：现代几乎所有主流大语言模型的标准选择——**用绝对位置操作，自然推导出纯相对位置的内积性质**，且完全兼容 FlashAttention 与 KV-Cache。

---

## 5.2 RoPE 的数学直觉与精确推导

把 Query 或 Key 向量（维度 $d$ 为偶数）两两分组，视为 $d/2$ 个二维复平面向量。对位于位置 $m$ 的二维分量 $(x_1, x_2)$，施加角度为 $m\theta_i$ 的二维旋转矩阵：

$$\mathbf{R}_{m, i} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix} = \begin{pmatrix} x_1 \cos(m\theta_i) - x_2 \sin(m\theta_i) \\ x_1 \sin(m\theta_i) + x_2 \cos(m\theta_i) \end{pmatrix}$$

其中不同维度通道的角频率呈几何级数衰减：

$$\theta_i = \text{base}^{-2i / d}, \quad i \in \{0, 1, \dots, d/2 - 1\}$$

- 低索引维度（$i$ 小）频率高，捕捉**局部相邻词序**；
- 高索引维度（$i$ 大）频率低，捕捉**长距离语义跨度**。

最美妙的性质发生在计算位置 $m$ 的 Query 与位置 $n$ 的 Key 的内积时：

$$(\mathbf{R}_m \mathbf{q})^\top (\mathbf{R}_n \mathbf{k}) = \mathbf{q}^\top (\mathbf{R}_m^\top \mathbf{R}_n) \mathbf{k} = \mathbf{q}^\top \mathbf{R}_{n - m} \mathbf{k}$$

旋转矩阵的正交性让绝对位置 $m, n$ 自动抵消，注意力打分**仅依赖于相对距离 $(n - m)$**！

---

## 5.3 `rotate_half` 布局与 HuggingFace 生态兼容

在实际代码实现中，二维配对有两种等价排列方式：

- **交错排列（Interleaved）**：将 $(x_0, x_1), (x_2, x_3), \dots$ 配对（原始论文写法）。
- **前后半段配对（`rotate_half`）**：将 $(x_0, x_{d/2}), (x_1, x_{d/2+1}), \dots$ 配对（HuggingFace `Llama` / `Qwen` 标准布局）。

两者在数学上完全等价（只是维度通道的固定置换），但**强烈推荐采用 `rotate_half` 布局**——因为这样你的权重可以直接 1:1 无损导出给 `transformers`、`vLLM` 和 `llama.cpp`，无需任何权重重排：

```python
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin):
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
```

对应的频率表预计算（含动态超长自动扩展，避免推理长度超过预设时报错）：

```python
inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
t = torch.arange(seq_len, device=inv_freq.device, dtype=torch.float32)
freqs = torch.outer(t, inv_freq)
emb = torch.cat((freqs, freqs), dim=-1)   # [seq_len, head_dim]
cos_cached, sin_cached = emb.cos(), emb.sin()
```

---

## 5.4 长上下文扩展的基石：`rope_theta` 与动态位置 ID

1. **提高基频（ABF / RoPE Base Scaling）**：
   早期模型使用 `rope_theta = 10,000`，当上下文超过 4K–8K 时高频通道旋转过快导致长程衰减失真。现代长上下文模型（Llama-3、Qwen2.5/3 等）普遍将 `rope_theta` 调高至 `100,000`、`500,000` 甚至 `1,000,000`，大幅拉长最大波长，为 32K–1M 长文本外推（如 YaRN / NTK-aware 插值）打下基础。
2. **显式传入 `position_ids` 的两大核心场景**：
   - **KV-Cache 增量解码**：当缓存中已有 `past_len` 个历史 Token 时，新生成的单个 Token 必须使用 `position_ids = past_len`（而不是 `0`！），否则生成立刻崩坏。
   - **跨文档隔离 Packing**：同一窗口拼了多篇文档时，每篇文档的 `position_ids` 从 `0` 重新计数（见第 3 章），让 RoPE 相对距离严格保持在文档内部。

!!! danger "最隐蔽的 RoPE 精度陷阱"
    `inv_freq` 与 `cos/sin` 预计算必须在 **`float32`** 中完成，只有在最后查表输出时才 `.to(dtype=x.dtype)`。如果直接在 `bf16` 下算高频三角函数，长位置（如 $m > 2048$）的角度精度会严重塌陷。
