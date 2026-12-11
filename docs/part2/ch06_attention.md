# 第 6 章：现代注意力机制——GQA、QK-Norm 与 FlashAttention

> **本章配套源码**：[src/wang_llm/model/attention.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/attention.py)

---

## 6.1 从 MHA 到 MQA 再到 GQA：突破推理内存墙

标准多头注意力（MHA）为每个 Query 头配备独立的 Key 头和 Value 头。在自回归推理阶段，为了避免重复计算历史 Token，需要把所有层的 $K, V$ 缓存在显存里（KV-Cache），其显存占用为：

$$\text{KV-Cache 字节数} = 2 \times L \times B \times T \times H_{\text{kv}} \times d_{\text{head}} \times \text{sizeof(dtype)}$$

在长上下文大批量并发服务时，KV-Cache 迅速成为最大内存瓶颈。解决之道是让多个 Query 头**共享**同一组 KV 头：

| 注意力变体 | $H_{\text{kv}}$ 设置 | KV-Cache 压缩比 | 表达能力与工程评价 |
| :--- | :--- | :--- | :--- |
| **MHA**（Multi-Head） | $H_{\text{kv}} = H_q$ | $1\times$ | 表达力满格，但推理显存与带宽开销最大 |
| **MQA**（Multi-Query） | $H_{\text{kv}} = 1$ | $H_q\times$ | 极致省显存，但质量略有损失且训练偶发不稳 |
| **GQA**（Grouped-Query） | $1 < H_{\text{kv}} < H_q$ | $(H_q / H_{\text{kv}})\times$ | **现代标配**：如 12 个 Q 头共享 2–4 个 KV 头，质量几乎无损，KV-Cache 暴降 3–6 倍 |

在代码层面，只需在送入注意力算子前，将 $K, V$ 按分组数 `num_kv_groups = H_q // H_kv` 零拷贝广播（`expand` + `reshape`）：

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

## 6.2 QK-Norm：根治深层高学习率下的注意力爆炸

在大模型训练中，一种极其经典的发散现象是 **Attention Logit 爆炸（Entropy Collapse）**：某些层的 $Q$ 和 $K$ 模长持续增长，导致点积 $Q K^\top / \sqrt{d}$ 出现极大值，经过 Softmax 后几乎变成 one-hot，梯度消失或 Loss 瞬间飙升。

现代架构（如 Qwen3、Gemma-2/3 等）给出的解法简洁得令人惊叹——**QK-Norm**：在施加 RoPE 之前，对每个头的 Query 和 Key 分别过一层 `RMSNorm(head_dim)`：

$$\hat{\mathbf{q}}_{h} = \text{RMSNorm}(\mathbf{q}_h), \qquad \hat{\mathbf{k}}_{h} = \text{RMSNorm}(\mathbf{k}_h)$$

```python
if self.q_norm is not None and self.k_norm is not None:
    q = self.q_norm(q)
    k = self.k_norm(k)
q, k = apply_rotary_pos_emb(q, k, cos, sin)
```

仅需增加每层 `2 * head_dim` 个参数（几乎为零开销），就把点积上界牢牢锁在可控范围内，让模型可以安全使用更大的学习率（尤其搭配第 10 章的 Muon 优化器时效果显著）。

---

## 6.3 FlashAttention 与 PyTorch 原生 SDPA

朴素注意力实现会显式物化 $[B, H, T, T]$ 的注意力矩阵写入显存（HBM），显存占用为 $O(T^2)$，且受限于 HBM 读写带宽。

**FlashAttention** 通过分块（Tiling）与在线 Softmax（Online Softmax），将注意力计算全部保留在 GPU 极高速的片上 SRAM 中完成，显存复杂度降至 $O(T)$，训练吞吐提升 2–4 倍。

在 PyTorch 2.2+ 中，调用 `F.scaled_dot_product_attention`（SDPA）即可自动分派最优底层内核（CUDA 下自动触发 FlashAttention-2 / Memory-Efficient Attention，Apple Silicon MPS 与 CPU 同样无缝兼容）：

```python
attn_out = F.scaled_dot_product_attention(
    q, k, v,
    attn_mask=attn_mask,
    dropout_p=self.attention_dropout if self.training else 0.0,
    is_causal=is_causal if attn_mask is None else False,
)
```

---

## 6.4 注意力掩码的四种路径与防 NaN 护栏

为了同时兼顾**极限性能**与**复杂掩码正确性**，[transformer.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/transformer.py) 的 `_build_attention_mask` 区分了四种情形：

1. **标准预训练 / Prefill（无 Padding 无 Packing）**：`attn_mask=None, is_causal=True`，直通最快的原生 FlashAttention 融合路径。
2. **KV-Cache 单步 Decode（`q_len=1, past_len>0`）**：`attn_mask=None, is_causal=False`，新 Token 合法地关注全部历史与自身，同样走零掩码最快路径。
3. **带 Padding 的 SFT / DPO 批次**：构造 4D 布尔掩码 `causal & key_valid`，屏蔽右侧（或左侧）`<|pad|>` 位置。
4. **跨文档隔离 Packing（传入 `doc_ids`）**：叠加 `doc_ids[:, :, None] == doc_ids[:, None, :]`，阻断不同文档间的所有注意力路径。

!!! warning "工程防坑：全 False 行导致的 Softmax NaN"
    在左填充（Left-Padding）或异常空掩码下，某个被填充的 Query 行可能所有 Key 位置都为 `False`，此时 `softmax(-inf, ..., -inf)` 会立刻产生 `NaN` 并污染整个 Batch 梯度！  
    **解决护栏**：检测 `empty_rows = ~combined.any(dim=-1, keepdim=True)`，对全空行强制开启对角线自身位置（因为该位置在 `labels` 中已被标为 `-100` 忽略，开启对角线既不影响任何有效 Token，又彻底消灭 NaN）。

---

## 本章验证实验

在 [tests/test_model.py](https://github.com/bigjar/wang-llm/blob/main/tests/test_model.py) 与 [tests/test_frontier.py](https://github.com/bigjar/wang-llm/blob/main/tests/test_frontier.py) 中，我们用两个严格测试锁定注意力模块的正确性：

- **Padding 不变性测试**：随机篡改 Padding 区域的 Token ID，非 Padding 位置输出的 Logits 必须丝毫不变（误差 `< 1e-6`）。
- **跨文档零泄露测试**：将文档 A 和文档 B 拼在同一序列并传入 `doc_ids`，无论怎么改写文档 A，文档 B 的输出 Logits 都必须与单独推理文档 B 的结果完全一致（误差 `< 1e-5`）。
