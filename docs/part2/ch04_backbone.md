# 第 4 章：主干演进——Pre-Norm RMSNorm、SwiGLU 与残差初始化

> **本章配套源码**：[src/wang_llm/model/norm.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/norm.py) · [src/wang_llm/model/mlp.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/mlp.py) · [src/wang_llm/model/transformer.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/transformer.py)

---

## 4.1 从原始 Transformer 到现代 Decoder-Only 主干

2017 年的《Attention Is All You Need》采用的是 Encoder-Decoder 架构、Post-Norm LayerNorm、绝对正弦位置编码与 ReLU FFN。而现代主流大语言模型（Llama、Qwen、DeepSeek、Gemma 等）高度收敛到了 **Pre-Norm Decoder-Only** 结构：

```mermaid
flowchart TD
    X["输入隐状态 x"] --> N1["RMSNorm"]
    N1 --> Attn["Grouped-Query Attention (+ RoPE / QK-Norm)"]
    X --> Add1(("+"))
    Attn --> Add1
    Add1 --> H["中间隐状态 h"]
    H --> N2["RMSNorm"]
    N2 --> MLP["SwiGLU FFN"]
    H --> Add2(("+"))
    MLP --> Add2
    Add2 --> Out["下一层输出"]
```

这一套演进背后的每一处改动，都有扎实的数值与计算动机。

---

## 4.2 Pre-Norm 与 RMSNorm

### 为什么 Pre-Norm 取代了 Post-Norm？

- **Post-Norm**：$x_{l+1} = \text{Norm}(x_l + \mathcal{F}(x_l))$。梯度回传时每一层都要穿过一次 Norm 的雅可比矩阵，层数超过 24 层后极易在训练初期出现梯度爆炸或消失，必须配合极长的 Warmup。
- **Pre-Norm**：$x_{l+1} = x_l + \mathcal{F}(\text{Norm}(x_l))$。存在一条贯穿第 $0$ 层到第 $L$ 层的**无阻断恒等残差高速公路**，反向传播时梯度可以直接沿残差支路回传到底层，深层网络开箱即稳。

### 为什么用 RMSNorm 取代 LayerNorm？

标准 LayerNorm 同时做了“去均值（re-centering）”与“缩方差（re-scaling）”。研究发现，真正稳定深层训练的是**缩放不变性**而非去均值。去掉均值计算后即得到 **RMSNorm（Root Mean Square Layer Normalization）**：

$$\text{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}} \odot \mathbf{g}$$

其中 $\mathbf{g} \in \mathbb{R}^d$ 为可学习缩放向量（全 1 初始化）。相比 LayerNorm，RMSNorm 少一次均值归约、无偏置项，算子耗时减少约 15–30%，且精度丝毫不降。

**关键数值细节**：在 `bf16` / `fp16` 混合精度下，平方和极易溢出或丢精度，因此必须在 `float32` 下完成均方根计算再转回输入精度：

```python
class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_fp32 = x.float()
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * inv_rms).to(input_dtype) * self.weight
```

---

## 4.3 SwiGLU 门控前馈网络

标准 Transformer 的前馈网络是两层全连接：$\text{FFN}(x) = W_2 \cdot \text{GELU}(W_1 x)$，中间维度通常为 $4d$。现代 LLM 普遍采用 **SwiGLU（Swish-Gated Linear Unit）**：

$$\text{SwiGLU}(\mathbf{x}) = \mathbf{W}_{\text{down}} \Big( \text{SiLU}(\mathbf{W}_{\text{gate}} \mathbf{x}) \odot (\mathbf{W}_{\text{up}} \mathbf{x}) \Big)$$

其中 $\text{SiLU}(z) = z \cdot \sigma(z)$。由于包含 3 个投影矩阵（`gate_proj`、`up_proj`、`down_proj`），为了与传统 $4d$ FFN 保持近似相同的参数量与计算量（$3 \times d \times d_{\text{ff}} \approx 2 \times d \times 4d$），中间维度通常取：

$$d_{\text{ff}} \approx \frac{8}{3} d \quad \text{（并向上对齐至 64 或 256 的倍数以适配 Tensor Core）}$$

门控乘积让网络能够根据当前 Token 的语义动态开启或关闭特定特征通道，在同等参数量下持续优于 ReLU 与 GELU。

```python
class SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))
```

---

## 4.4 残差初始化缩放与权重共享

### 深层残差方差控制

每一层都有 Attention 和 MLP 两条残差支路叠加到主干上。经过 $L$ 层共 $2L$ 次残差相加后，如果不做缩放，主干隐状态的方差会随深度线性膨胀 $\text{Var}(x_L) \propto 2L$。

标准工程解法（沿用自 GPT-2 / Llama）：所有线性层默认用 $\mathcal{N}(0, 0.02^2)$ 初始化，但将**直接汇入残差流的输出投影层**（`attn.o_proj` 和 `mlp.down_proj`）的标准差额外缩小 $\frac{1}{\sqrt{2L}}$：

$$\sigma_{\text{resid}} = \frac{0.02}{\sqrt{2L}}$$

### Weight Tying（词嵌入与输出头权重共享）

输入词嵌入矩阵 `tok_embeddings.weight` 和输出分类头 `lm_head.weight` 形状同为 $[V, d]$。

- **小模型（$\le 500\text{M}$）**：建议开启 `tie_word_embeddings=True`（`self.lm_head.weight = self.tok_embeddings.weight`），可节省 15%–30% 参数与显存，且语义空间对齐更快。
- **大模型（$\ge 1\text{B}$）**：解绑通常能带来略优的最终 Loss，因为“输入表征”与“下一词概率投影”在容量充足时存在轻微非对称性。

---

## 4.5 精确参数量核算

在 [tests/test_model.py](https://github.com/bigjar/wang-llm/blob/main/tests/test_model.py) 中，我们要求解析公式 `config.estimate_num_params()` 与 PyTorch 实际统计 `model.num_parameters()` **精确到个位相等**。这是检查模型是否存在隐蔽多算/漏算层、或者共享权重被重复统计的最佳自检手段。
