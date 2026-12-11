# 第 6 章：现代注意力机制——GQA、QK-Norm 与 FlashAttention

> **本章配套源码**：[src/wang_llm/model/attention.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/attention.py) · [src/wang_llm/model/transformer.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/transformer.py)

---

## 引子：为什么大家都在魔改 Attention？

如果把 Transformer 比作一辆 F1 赛车，前馈网络（MLP）是提供持续动力的发动机，**Self-Attention 就是决定方向盘有多灵敏的转向与信息调度系统**。

然而，经典多头注意力（MHA）在走向大参数、深网络和长上下文时，接连暴露了三个让人头疼的瓶颈：

1. **推理太吃显存**：每个 Query 头配一套独立的 Key 和 Value，并发一高、上下文一长，光是存历史 KV-Cache 就把 80GB 显卡吃干抹净；
2. **训练爱发脾气**：层数一深、学习率一高，点积 $Q K^\top$ 动不动爆出极大值，Softmax 塌缩成 one-hot，Loss 突然一飞冲天；
3. **显存带宽成木桶**：朴素实现要把 $[B, H, T, T]$ 的注意力矩阵反复写入显存再读出来，$T = 4096$ 时光是一个中间矩阵就吃掉几 GB 显存，算力全浪费在搬运数据上。

现代注意力机制用一套干净利落的“组合拳”把这三个问题一网打尽：**GQA + QK-Norm + FlashAttention（SDPA）**。

---

## 6.1 GQA（分组查询注意力）：8 个厨师共享 2 本菜谱

回忆一下推理时的 KV-Cache 显存账本：每生成一段长度为 $T$ 的对话，缓存所有 $L$ 层的 Key 和 Value 需要占用的字节数是：

$$\text{KV-Cache} = 2 \times L \times B \times T \times H_{\text{kv}} \times d_{\text{head}} \times \text{sizeof(dtype)}$$

注意公式里的关键因子 **$H_{\text{kv}}$（Key/Value 头数）**！

在标准 **MHA** 里，如果模型有 32 个 Query 头，就必须老老实实存 32 份 Key 和 32 份 Value——就像厨房里 32 个厨师每人独占一本厚厚的全套菜谱，台面瞬间摆不下。

研究者先试了最激进的 **MQA（Multi-Query Attention）**：32 个厨师全凑在一起看 **1 本**菜谱（$H_{\text{kv}} = 1$）。显存确实骤降 32 倍，但厨师们互相挤得太厉害，模型质量出现可感知的下滑，训练也偶发不稳定。

于是折中大师 **GQA（Grouped-Query Attention）** 登场了：把 32 个 Query 头分成 4–8 组，**每组 4–6 个 Query 头共享 1 份 Key 和 Value**（比如我们 `nano.yaml` 是 8 个 Q 头共享 2 个 KV 头，`1.5b.yaml` 是 12 个 Q 头共享 2 个 KV 头）：

```mermaid
flowchart LR
    subgraph MHA["MHA (1:1)"]
        Q1["Q0..Q7"] --- KV1["K0..K7, V0..V7 (8份缓存)"]
    end
    subgraph GQA["GQA (4:1 现代标配)"]
        Q2["Q0..Q3"] --- KV2a["K0, V0"]
        Q3["Q4..Q7"] --- KV2b["K1, V1 (仅2份缓存, 省75%!)"]
    end
    subgraph MQA["MQA (8:1)"]
        Q4["Q0..Q7"] --- KV3["K0, V0 (1份缓存)"]
    end
```

实测结果极其甜美：**GQA 几乎保留了 MHA 99% 以上的建模质量，却把推理 KV-Cache 显存与带宽直接砍掉 4–6 倍！**

在代码里实现 GQA 只需要一个零拷贝广播函数 `repeat_kv`（把 $K, V$ 沿组维度 `expand` 再 `reshape`，不分配真实副本直到算子消费）：

```python
def repeat_kv(x: torch.Tensor, num_groups: int) -> torch.Tensor:
    if num_groups == 1:
        return x
    bsz, num_kv_heads, seq_len, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(bsz, num_kv_heads, num_groups, seq_len, head_dim)
        .reshape(bsz, num_kv_heads * num_groups, seq_len, head_dim)
    )
```

---

## 6.2 QK-Norm：给注意力点积装上“限速器”

如果你自己从零训过超过 20 层的模型，大概率见过最让人血压飙升的曲线：**前 5,000 步 Loss 降得像教科书一样顺滑，突然第 5,001 步 `grad_norm` 飙到 `1000`，Loss 垂直起飞，再也救不回来！**

扒开梯度尸检，罪魁祸首往往是 **Attention Logit Explosion（注意力熵坍缩）**：
- 训练中，某几个头的 $Q$ 和 $K$ 权重不断长大，导致点积 $\frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d}}$ 动辄飚到 `+50` 以上；
- 喂进 $\text{softmax}$ 之后，权重分布瞬间坍缩成极端的 `[0.999999, 0.000001, ...]`，梯度几乎为零或剧烈震荡。

怎么根治？现代架构（Qwen3、Gemma-2/3 等）给出的药方简单到像在开玩笑——**QK-Norm**：在施加 RoPE 之前，把每个注意力头的 $Q$ 和 $K$ 各自过一遍 `RMSNorm(head_dim)`！

$$\hat{\mathbf{q}}_h = \text{RMSNorm}(\mathbf{q}_h), \qquad \hat{\mathbf{k}}_h = \text{RMSNorm}(\mathbf{k}_h)$$

```python
if self.q_norm is not None and self.k_norm is not None:
    q = self.q_norm(q)   # [B, H_q,  T, head_dim]
    k = self.k_norm(k)   # [B, H_kv, T, head_dim]
q, k = apply_rotary_pos_emb(q, k, cos, sin)
```

每层只多花了 `2 * head_dim`（仅仅 128–256 个！）参数，却像给引擎装了物理限速器，把 $Q, K$ 向量牢牢约束在超球面附近，点积再也爆不起来！开启 `use_qk_norm: true` 后，你可以放心大胆地把学习率往上推（尤其搭配第 10 章的 Muon 优化器时如虎添翼）。

---

## 6.3 FlashAttention（SDPA）：把“仓库”搬到“书桌”上算

为什么朴素写法 `softmax(q @ k.T / sqrt(d)) @ v` 慢且爆显存？

把 GPU 想象成一间办公室：
- **HBM（显存，比如 80GB）**是走廊尽头的**大仓库**——空间大，但走一趟极慢；
- **SRAM（片上缓存，约 20MB）**是你面前的**书桌**——桌面小，但伸手就能拿到，速度比大仓库快 **10 倍以上**！

朴素注意力每次计算都要先把巨大的 $T \times T$ 打分矩阵搬回大仓库（写 HBM），再搬回书桌做 Softmax、再搬回大仓库，再搬回书桌乘以 $V$……显卡里上万个计算核心 90% 的时间都在发呆等快递！

**FlashAttention** 用巧妙的**分块计算（Tiling）+ 在线 Softmax（Online Softmax）**，把 $Q, K, V$ 切成刚好能摆满书桌的小块，一口气在 SRAM 里算完最终输出，**压根不把 $T \times T$ 矩阵写回大仓库**！不仅显存复杂度从 $O(T^2)$ 暴降到 $O(T)$，训练速度还白赚 2–4 倍！

在 PyTorch 2.2+ 中，不需要手写晦涩的 CUDA C++，调用原生 `F.scaled_dot_product_attention`（SDPA）就会自动按硬件分派最优内核：

```python
attn_out = F.scaled_dot_product_attention(
    q, k, v,
    attn_mask=attn_mask,
    dropout_p=self.attention_dropout if self.training else 0.0,
    is_causal=is_causal if attn_mask is None else False,
)
```

---

## 6.4 魔鬼在细节里：四种注意力掩码路径与防 NaN 护栏

很多自研框架在“预训练（无 Padding）”时跑得好好的，一到“SFT / DPO（有 Padding）”或“KV-Cache 推理”就开始出诡异的 `NaN` 或乱码，问题十有八九出在**注意力掩码**上！

在 [transformer.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/transformer.py) 的 `_build_attention_mask` 中，我们精细划分了四条路径：

| 运行场景 | 传入参数 | 掩码策略 | 性能特点 |
| :--- | :--- | :--- | :--- |
| **1. 标准预训练 / Prefill** | `attention_mask=None, doc_ids=None, past_len=0` | `attn_mask=None, is_causal=True` | 直通最快的原生 FlashAttention 核 |
| **2. 单 Token KV-Cache Decode** | `q_len=1, past_len>0, mask=None` | `attn_mask=None, is_causal=False` | 零掩码最快路径（单个新词看全部历史） |
| **3. SFT / DPO 带 Padding** | `attention_mask: [B, kv_len]` | 4D 布尔掩码 `causal & key_valid` | 彻底屏蔽 `<|pad|>` 位置 |
| **4. 跨文档隔离 Packing** | `doc_ids: [B, q_len]` | 叠加 `doc_ids[:,:,None] == doc_ids[:,None,:]` | 形成严格块对角掩码，跨文档零泄露 |

### 防 NaN 护栏：拯救“全 False 行”

想象一个左填充批次（比如 Batch 推理时短句前面补了 3 个 `<|pad|>`）：
`input_ids = [<PAD>, <PAD>, <PAD>, 你, 好]`，对应的 `key_valid = [0, 0, 0, 1, 1]`。

算第 0 个 `<PAD>` 位置的注意力时，因果掩码只允许它看第 0 位，而 `key_valid[0] == 0`——结果整行布尔掩码全是 `False`！交给 Softmax 后变成 `softmax([-inf, -inf, -inf, -inf, -inf])` → **`0 / 0 = NaN`！** 哪怕这个 `<PAD>` 在 Loss 里被 `-100` 忽略了，反向传播时 `0 * NaN` 在 IEEE 754 浮点数标准里依然等于 **`NaN`**，一瞬间毒死整个模型！

我们的 3 行安全护栏彻底封死了这个幽灵 Bug：

```python
empty_rows = ~combined.any(dim=-1, keepdim=True)
if empty_rows.any():
    diag = (k_pos == q_pos).unsqueeze(0).unsqueeze(0)
    combined = torch.where(empty_rows, diag, combined)
```

一旦发现某一行全空，立刻只点亮它对角线上的自己（`j == i`），Softmax 输出变成干净的 `1.0`，既不影响任何有效 Token，又彻底告别神秘 NaN！

---

## 6.5 本章动手挑战与思考题

1. **实测 Padding 不变性与跨文档零泄露**：运行下面两条测试，亲眼看看如何用严格断言把注意力 Bug 关进笼子：
   ```bash
   uv run pytest tests/test_model.py -k padding_invariance
   uv run pytest tests/test_frontier.py -k document_boundary_isolation
   ```
2. **思考题**：为什么在 `GroupedQueryAttention` 中，我们把 `kv_cache.update(layer_idx, k, v)` 放在 `repeat_kv` **之前**，而不是之后？

??? tip "参考答案与思路提示"
    如果放在 `repeat_kv` 之后，缓存里存的就是被复制膨胀后的 `H_q` 份 KV，GQA 辛辛苦苦省下来的 75% 显存瞬间白费！放在 `repeat_kv` 之前，缓存里永远只存紧凑的 `H_kv` 份 KV，这才是 GQA 省显存的真正落地位置。

---

至此，你已经亲手造出了一台完全对齐现代标准的稠密大语言模型引擎（Llama-3 / Qwen3 级别）。但如果我们不想只靠“暴力堆大矩阵”来换智能呢？下一篇，我们将迈入更迷人的结构创新领域——先从 [第 7 章：混合专家模型（MoE）与无辅助损失负载均衡](../part3/ch07_moe.md) 开始！
