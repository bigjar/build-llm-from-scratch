# 第 5 章：旋转位置编码（RoPE）与长上下文基础

> **本章配套源码**：[src/wang_llm/model/rope.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/rope.py) · [tests/test_kv_cache.py](https://github.com/bigjar/wang-llm/blob/main/tests/test_kv_cache.py)

---

## 引子：“武松打虎”和“虎打武松”，注意力居然分不清？

先做一个思想实验。假设我们把刚才第 4 章的主干接上标准自注意力，**不加任何位置编码**，然后把这两句话送进去：

- 句子 A：`武松` `打` `虎`
- 句子 B：`虎` `打` `武松`

算一下“打”这个词分别对其他词的注意力分数：$\text{score}(\text{打}, \text{武松}) = \mathbf{q}_{\text{打}} \cdot \mathbf{k}_{\text{武松}}$，$\text{score}(\text{打}, \text{虎}) = \mathbf{q}_{\text{打}} \cdot \mathbf{k}_{\text{虎}}$。

惊人的事实出现了：**在两个句子里，内积值一模一样！** 自注意力天生是一个“词袋集合运算”（置换等变）——你把句子里的词随便打乱顺序，每个词算出来的输出只是跟着挪了个位置，数值完全不变！

要想让 Transformer 分清谁打了谁，必须给每个 Token 刻上位置印记。历史上涌现过三种方案：
1. **绝对位置编码（GPT-2 / BERT）**：给第 $m$ 个位置直接加上一个可学习向量 $\mathbf{p}_m$。缺点很扎心：训的时候最大长度 1024，推理到了第 1025 个词根本没有 $\mathbf{p}_{1025}$，直接傻眼；而且两词内积里混杂着一堆跟相对距离无关的交叉项。
2. **相对位置偏置（ALiBi / T5）**：直接在注意力分数矩阵上减一个距离惩罚。虽然能外推，但需要定制注意力算子，跟标准 FlashAttention 融合起来非常别扭。
3. **旋转位置编码（RoPE, Rotary Position Embedding）**：苏剑林提出的天才设计，如今几乎一统大模型江湖——**只旋转每个词的 Query 和 Key，不改注意力算子，却自然推导出“内积只取决于两词相对距离”的数学奇迹！**

---

## 5.1 时钟指针类比：30 秒秒懂 RoPE 的直觉

忘掉复杂公式，想象你手头有一块**神奇的多指针手表**，上面有 $d/2$ 根指针（比如 `head_dim = 64`，就有 32 根指针）：

- **第 0 根指针（秒针）**：每前进 1 个 Token，猛转一大格（约 $57^\circ$），对相邻词序极度敏感；
- **第 15 根指针（分针）**：每前进 1 个 Token，转一小格，负责衡量几十个词以内的短语距离；
- **第 31 根指针（时针）**：每前进 1 个 Token，几乎纹丝不动（转 $0.006^\circ$），哪怕隔了几千个词，它也能分辨出谁在前、谁在后！

现在，假设“武松”站在位置 $m = 2$，“老虎”站在位置 $n = 5$：
- 我们把“武松”的向量旋转 $2$ 格；
- 把“老虎”的向量旋转 $5$ 格。

请问两根指针之间的**夹角**是多少？**永远是 $5 - 2 = 3$ 格！**  
就算把整段故事整体往后搬到第 1002 个词和第 1005 个词，两个向量各自多转了 1000 格，但它们之间的夹角依然是 $1005 - 1002 = 3$ 格——内积（模长乘以夹角余弦）**纹丝不动**！

---

## 5.2 数学推导与迷你手算

把 $d$ 维向量切分成 $d/2$ 组二维平面坐标 $(x_1, x_2)$。对第 $i$ 组二维坐标在位置 $m$ 处施加旋转角 $\alpha = m\theta_i$ 的二维正交旋转矩阵：

$$\mathbf{R}_{m, i} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix} = \begin{pmatrix} \cos(m\theta_i) & -\sin(m\theta_i) \\ \sin(m\theta_i) & \cos(m\theta_i) \end{pmatrix} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix} = \begin{pmatrix} x_1 \cos(m\theta_i) - x_2 \sin(m\theta_i) \\ x_1 \sin(m\theta_i) + x_2 \cos(m\theta_i) \end{pmatrix}$$

其中每组“指针”的角速度呈几何级数递减：

$$\theta_i = \text{base}^{-2i / d}, \qquad i = 0, 1, \dots, \frac{d}{2}-1$$

### 为什么内积自动变成纯相对位置？

利用旋转矩阵的正交性 $\mathbf{R}_m^\top = \mathbf{R}_{-m}$ 与群乘法性质 $\mathbf{R}_{-m}\mathbf{R}_n = \mathbf{R}_{n-m}$：

$$(\mathbf{R}_m \mathbf{q})^\top (\mathbf{R}_n \mathbf{k}) = \mathbf{q}^\top \mathbf{R}_m^\top \mathbf{R}_n \mathbf{k} = \mathbf{q}^\top \mathbf{R}_{n - m} \mathbf{k}$$

绝对位置 $m$ 和 $n$ 奇迹般地相减抵消，只剩下相对位移 $n - m$！

### 拿具体数字验算一遍（$d=2, \theta = \frac{\pi}{2}$）

设 $\mathbf{q} = (1, 0)$、$\mathbf{k} = (1, 0)$，每走一步旋转 $90^\circ$：
- **情况 A**：$q$ 在位置 $m=1$（转 $90^\circ \to (0, 1)$），$k$ 在位置 $n=2$（转 $180^\circ \to (-1, 0)$），内积 $= 0\times(-1) + 1\times 0 = \mathbf{0}$；
- **情况 B**：整句话往后挪 1 格，$q$ 在 $m=2$（转 $180^\circ \to (-1, 0)$），$k$ 在 $n=3$（转 $270^\circ \to (0, -1)$），内积 $= (-1)\times 0 + 0\times(-1) = \mathbf{0}$！
- **如果 $q$ 和 $k$ 重合**（$m=n=2$），两者都转 $180^\circ$ 成 $(-1, 0)$，内积 $= (-1)(-1) + 0 = \mathbf{1}$！

不管句子出现在文章第 1 行还是第 500 行，相同相对距离的两个词算出来的注意力亲和度**完全一致**。

---

## 5.3 代码实现：为什么选 `rotate_half` 布局？

写 RoPE 代码时有一个新手常踩的生态大坑：把 $d$ 维向量两两配对，有两种写法：
- **交错配对**：$(x_0, x_1), (x_2, x_3), \dots$（原始论文写法，需要 `view(..., -1, 2)` 切片）；
- **前后半段配对（`rotate_half`）**：$(x_0, x_{d/2}), (x_1, x_{d/2+1}), \dots$（**HuggingFace Llama / Qwen 统一标准**）。

数学上两种配对只是维度顺序的固定置换，训练效果完全等价；但采用 `rotate_half` 不仅在 GPU 上访存更连续，还能让你在第 15 章导出权重给 `transformers` / `vLLM` / `llama.cpp` 时**零权重转换、比特级对齐**！

看看 [src/wang_llm/model/rope.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/rope.py) 的完整实现：

```python
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """把向量前后两半切开，变成 [-x2, x1]，正好对应旋转公式里的 sin 项！"""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_pos_emb(q, k, cos, sin):
    # q * cos + [-q2, q1] * sin == [q1*cos - q2*sin, q2*cos + q1*sin]
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
```

再看频率表的预计算与自动扩容：

```python
class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_position_embeddings: int = 2048, theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_position_embeddings)

    def _build_cache(self, seq_len: int) -> None:
        self.max_seq_len_cached = seq_len
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)         # [seq_len, head_dim/2]
        emb = torch.cat((freqs, freqs), dim=-1)       # [seq_len, head_dim] 前后半段共享同一组角频率
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype):
        max_pos = int(position_ids.max().item()) + 1
        if max_pos > self.max_seq_len_cached:
            self._build_cache(max_pos)                # 遇到超长输入动态扩容，永不越界崩溃
        cos = self.cos_cached[position_ids].unsqueeze(1).to(dtype=dtype)
        sin = self.sin_cached[position_ids].unsqueeze(1).to(dtype=dtype)
        return cos, sin
```

注意三个极其考究的工程细节：
1. **`persistent=False`**：`cos_cached` 和 `sin_cached` 是确定性三角函数表，没必要存进 `.pt` Checkpoint 浪费磁盘空间，每次加载模型时按 `rope_theta` 自动重算即可。
2. **`float32` 算三角函数**：千万别在 `bf16` 下算 `cos(10000 * inv_freq)`，大位置角度精度会糊成马赛克；只在最后查表返回时才 `.to(dtype=dtype)`。
3. **支持任意 2D `position_ids`**：形状 `[B, T]`，让 KV-Cache 增量解码（`position_ids = [[past_len]]`）和跨文档 Packing（每篇文档从 `0` 重置）一套代码通吃！

---

## 5.4 长上下文的秘密钥匙：`rope_theta` 扩频

你会发现我们不同预设配置里的 `rope_theta` 在一路飙升：
- `nano.yaml`（1K 上下文）：`10,000`
- `small.yaml` / `medium.yaml`（2K 上下文）：`100,000`
- `1b.yaml` / `1.5b.yaml`（4K+ 上下文）：`500,000` / `1,000,000`

为什么现代长上下文模型动辄把基频调大 50–100 倍（业界称 **ABF, Adjusted Base Frequency**）？回到时钟类比就一秒明白：**基频 `theta` 越大，慢指针转得越慢、波长越长**。当上下文从 2K 拉到 128K 时，调大 `rope_theta` 能防止高维指针在长距离上转完一整圈后发生“相位混叠”（把相距 6 万个词误认成相邻词），让模型在几万字的长文里依然保持敏锐的长程定位能力。

---

## 5.5 本章动手挑战与思考题

1. **验证相对位置不变性**：写 5 行 Python 调用 `RotaryEmbedding` 和 `apply_rotary_pos_emb`，分别计算 `(m=5, n=12)` 和 `(m=105, n=112)` 时旋转后的 $\mathbf{q} \cdot \mathbf{k}$，检查两者误差是否在 `1e-5` 以内。
2. **思考题（KV-Cache 致命坑）**：在 KV-Cache 缓存里，我们应该缓存 **施加 RoPE 之前的 $K$**，还是 **施加 RoPE 之后的 $K$**？如果存错了会发生什么？

??? tip "参考答案与思路提示"
    **应该缓存施加 RoPE 之后的 $K$！** 历史第 $s$ 个 Token 的绝对位置 $s$ 永远不会改变，把旋转后的 $\mathbf{R}_s \mathbf{k}_s$ 存进缓存后，未来每一步解码都直接拿来用，零重复旋转开销。相反，如果你在增量解码时忘了把新 Token 的 `position_ids` 设为 `past_len`（误设成了 `0`），就会让新 Query 错误地和第 0 个词重合，生成立刻彻底乱套！

---

有了主干和旋转坐标，接下来我们把整个 Transformer 最核心的引擎组装起来：[第 6 章：现代注意力机制——GQA、QK-Norm 与 FlashAttention](ch06_attention.md)。
