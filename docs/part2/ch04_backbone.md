# 第 4 章：主干演进——Pre-Norm RMSNorm、SwiGLU 与残差初始化

> **本章配套源码**：[src/wang_llm/model/norm.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/norm.py) · [src/wang_llm/model/mlp.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/mlp.py) · [src/wang_llm/model/transformer.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/transformer.py)

---

## 引子：为什么今天的 LLM 长得和 2017 年论文不太一样？

如果你对照 2017 年《Attention Is All You Need》的原图和今天开源界主流的大语言模型（Llama、Qwen、DeepSeek、Gemma），会发现一个耐人寻味的现象：**大骨架还是 Transformer，但每一块关键零件几乎全被悄悄换了一遍**！

| 零件位置 | 2017 原始 Transformer | 现代主流 LLM 标配 | 换掉它的真正原因 |
| :--- | :--- | :--- | :--- |
| 整体结构 | Encoder-Decoder | **Decoder-Only** | 统一所有任务为自回归生成，扩展律最简洁高效 |
| 归一化位置 | Post-Norm | **Pre-Norm** | 打通贯穿深层的梯度高速公路，不再动不动发散 |
| 归一化算子 | LayerNorm | **RMSNorm** | 省去减均值与 Bias，快 15–30% 且精度无损 |
| 前馈网络 | ReLU / GELU 两层 MLP | **SwiGLU 三矩阵门控** | 动态开关特征通道，同等参数表达力完胜 |
| 线性层偏置 | 带 `bias=True` | **几乎全员 `bias=False`** | 减少显存读写、提升训练稳定性且方便张量并行 |

这一章我们就像机械师拆发动机一样，逐个拆开 **Pre-Norm RMSNorm、SwiGLU、残差缩放初始化和 Weight Tying**，看看每一颗螺丝为什么非得这么拧。

---

## 4.1 Pre-Norm 为什么拯救了深层 Transformer？

把一个 32 层 Transformer 的残差流想象成一条纵贯南北的高速公路：

- **Post-Norm（老写法）**：$x_{l+1} = \text{Norm}(x_l + \mathcal{F}(x_l))$  
  归一化卡在**主干道正中央**，相当于每开 1 公里就设一个收费站。前向看着规整，反向传播时梯度从第 32 层往第 1 层回传，必须连续穿过 32 个 Norm 的雅可比矩阵，信号一层层畸变，稍微调大一点学习率，底层梯度直接炸掉或消失。
- **Pre-Norm（现代标配）**：$x_{l+1} = x_l + \mathcal{F}(\text{Norm}(x_l))$  
  归一化挪到了**匝道口**——主干道上干干净净只有加法！把 32 层展开来看：
  $$x_L = x_0 + \sum_{l=0}^{L-1} \mathcal{F}_l(\text{Norm}(x_l))$$
  反向求导时，$\frac{\partial x_L}{\partial x_0} = \mathbf{I} + \cdots$，存在一条直达第 0 层的**无阻断恒等梯度高速路**！哪怕堆到 80 层、不用极长的 Warmup，也能稳稳起步。

```mermaid
flowchart TD
    X["残差主干 x (高速公路)"] --> N1["匝道入口: RMSNorm"]
    N1 --> Attn["GQA 注意力 (+ RoPE / QK-Norm)"]
    X --> Add1(("+"))
    Attn --> Add1
    Add1 --> H["更新后的主干 h"]
    H --> N2["匝道入口: RMSNorm"]
    N2 --> MLP["SwiGLU 门控前馈网络"]
    H --> Add2(("+"))
    MLP --> Add2
    Add2 --> Out["送入下一层 TransformerBlock"]
```

---

## 4.2 RMSNorm：砍掉“去均值”，又快又稳

标准 LayerNorm 干了两件事：先算均值 $\mu$ 把向量平移到中心（Re-centering），再算标准差 $\sigma$ 把向量长度拉回单位尺度（Re-scaling）。

后来研究者做了一个大胆的消融实验：**如果只保留缩放长度、干脆不算均值呢？** 结果令人意外——收敛曲线几乎重合，甚至更稳，还省掉了一整次全维度的归约计算与一个可学习偏置！这就是 **RMSNorm（Root Mean Square Layer Normalization）**：

$$\text{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\text{RMS}(\mathbf{x})} \odot \mathbf{g}, \qquad \text{RMS}(\mathbf{x}) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}$$

### 手算一个小例子感受一下

假设单个 Token 的 4 维向量是 $\mathbf{x} = [3, -4, 0, 0]$，缩放参数 $\mathbf{g} = [1, 1, 1, 1]$，$\epsilon \approx 0$：

1. 算平方均值：$\frac{3^2 + (-4)^2 + 0 + 0}{4} = \frac{25}{4} = 6.25$；
2. 开根号得 $\text{RMS} = \sqrt{6.25} = 2.5$；
3. 每个分量除以 `2.5`：$\hat{\mathbf{x}} = [1.2, -1.6, 0, 0]$。

注意观察：它的均方根现在严格等于 $\sqrt{(1.44 + 2.56)/4} = 1.0$——无论前一层传过来的向量模长膨胀到 `100` 还是缩水到 `0.01`，过完 RMSNorm 统统被驯服成健康、统一的数值尺度！

### 源码里的关键数值护栏（[norm.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/norm.py)）

```python
class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        x_fp32 = x.float()  # ⚠️ 必须在 fp32 下算平方和！
        inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * inv_rms).to(input_dtype) * self.weight
```

!!! warning "为什么一定要先 `x.float()`？"
    在 `fp16` 下最大值只有 `65504`，一个幅度 300 的异常激活值一平方就是 `90000`——直接溢出成 `inf`，紧接着 `rsqrt(inf) = 0`，梯度瞬间归零或变 `NaN`！升级到 `fp32` 算完再转回 `input_dtype`，几乎不耗时却能救你无数次命。

---

## 4.3 SwiGLU：给前馈网络装上“智能阀门”

如果说 Attention 是让不同位置的词互相串门、交换信息，那么 **FFN（前馈网络）** 就是每个词关起门来独立消化知识、调用记忆的“思考室”——通常占去一个稠密模型 **2/3 的参数量**！

老式两层 MLP 的做法是“升维 → 拍扁负数（ReLU/GELU）→ 降维”：
$$\text{FFN}_{\text{old}}(\mathbf{x}) = \mathbf{W}_2 \, \text{GELU}(\mathbf{W}_1 \mathbf{x})$$

而现代标配 **SwiGLU** 引入了**门控机制（Gating）**：把输入同时送进两条平行的线性支路——一条是“内容通道”（`up_proj`），另一条是“阀门通道”（`gate_proj` 过平滑的 `SiLU` 激活）——两条支路逐元素相乘后再投影回原维度：

$$\text{SwiGLU}(\mathbf{x}) = \mathbf{W}_{\text{down}} \Big( \underbrace{\text{SiLU}(\mathbf{W}_{\text{gate}} \mathbf{x})}_{\text{动态阀门}} \odot \underbrace{(\mathbf{W}_{\text{up}} \mathbf{x})}_{\text{候选特征}} \Big)$$

其中 $\text{SiLU}(z) = z \cdot \sigma(z) = \frac{z}{1 + e^{-z}}$。你可以把它理解成**给大脑里的几千条知识神经元各装了一个可调节亮度的调光开关**——看到“写 Python 代码”的上下文，代码相关的通道阀门大开，古诗词通道阀门调暗；看到“写唐诗”，立刻反向切换。

### 为什么 `intermediate_size` 常常是个奇怪的数字（如 `1408`、`2048`、`8960`）？

老式 MLP 有 2 个矩阵，宽为 $4d$，总参数 $2 \times d \times 4d = 8d^2$。  
SwiGLU 有 **3 个矩阵**，为了保持总参数量依然约等于 $8d^2$，令 $3 \times d \times d_{\text{ff}} = 8d^2$，解得：

$$d_{\text{ff}} = \frac{8}{3} d \approx 2.67 d$$

再向上取整到 **64 或 256 的倍数**（迎合 GPU Tensor Core 的矩阵分块大小）：
- `nano.yaml`（$d=512$）：$512 \times 8/3 = 1365.3 \to$ 对齐 64 得 **`1408`**；
- `1b.yaml`（$d=2048$）：$2048 \times 8/3 = 5461.3 \to$ 对齐 256 得 **`5632`**。

核心实现在 [src/wang_llm/model/mlp.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/mlp.py) 中干净得只有 10 行：

```python
class SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        return self.dropout(out)
```

---

## 4.4 两个隐蔽却致命的细节：残差初始化缩放 & Weight Tying

### 细节 1：为什么输出投影要除以 $\sqrt{2L}$？

刚才我们夸赞了 Pre-Norm 有一条加法高速公路：$x_L = x_0 + \sum_{l=0}^{L-1} (\text{Attn}_l + \text{MLP}_l)$。

但在第 0 步刚随机初始化时，每层都有 2 条相互独立的随机残差加进主干，经过 $L$ 层共叠加 $2L$ 次！根据概率论“独立随机变量相加方差叠加”：
$$\text{Var}(x_L) \approx \text{Var}(x_0) + 2L \cdot \sigma^2$$

如果堆了 32 层（$2L = 64$），主干信号的方差到顶层已经膨胀了 **64 倍**，标准差扩大 8 倍！解决办法非常巧妙（见 [transformer.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/transformer.py) `_apply_residual_scaling`）：

所有线性层默认用 $\mathcal{N}(0, 0.02^2)$ 初始化，唯独把**直接汇入主干的出口投影**（`attn.o_proj` 和 `mlp.down_proj`）的标准差缩小 $\frac{1}{\sqrt{2L}}$：

$$\sigma_{\text{out}} = \frac{0.02}{\sqrt{2L}}$$

这样 $2L$ 次叠加的方差和正好被 $\frac{1}{2L}$ 抵消，无论模型是 6 层还是 80 层，前向信号与初始 Loss 始终稳如泰山！

### 细节 2：Weight Tying（词嵌入与分类头“一物两用”）

输入时，模型查表 `tok_embeddings`（形状 $[V, d]$）把词 ID 变成向量；输出时，模型乘以 `lm_head`（形状 $[V, d]$）把向量投影回 $V$ 个词的打分。两者本质上都在描述“每个词在 $d$ 维语义空间里的坐标”！

共享权重（`self.lm_head.weight = self.tok_embeddings.weight`）在 PyTorch 里只要一行指针赋值：
- **小模型（$\le 500\text{M}$）强烈推荐开启**：白省 15%–35% 参数和显存，而且词向量收到双向梯度，早期收敛更快；
- **大模型（$\ge 1\text{B}$）通常解绑**：容量足够大时，让“读入语义”和“预测输出”各司其职，最终困惑度会略低一点。

---

## 4.5 本章动手挑战与思考题

1. **验证精确参数量**：打开 [tests/test_model.py](https://github.com/bigjar/wang-llm/blob/main/tests/test_model.py)，运行 `uv run pytest tests/test_model.py`，看看它如何校验 `tied` 与 `untied` 两种模式下的解析参数量，以及如何验证每个参数都收到了有限梯度。
2. **思考题**：如果开启了 `tie_word_embeddings=True`，在写自定义优化器（比如第 10 章的 `MuonAdamW`）遍历 `model.named_parameters()` 时，如果不做 `id(param)` 去重会发生什么灾难？

??? tip "参考答案与思路提示"
    `named_parameters()` 默认会去重，但如果你手动收集模块属性或遍历 `state_dict`，同一个张量被放进两个 `param_groups` 会直接触发 PyTorch 报错 `ValueError: some parameters appear in more than one parameter group`；因此在我们的 `num_parameters()` 和 `build_optimizer()` 中统一维护了 `seen: set[int]` 做指针级去重。

---

主干骨架已经搭好，但现在它还是个“分不清词序的脸盲”——下一章，我们来给它装上现代大模型最精妙的定位系统：[第 5 章：旋转位置编码（RoPE）与长上下文基础](ch05_rope.md)。
