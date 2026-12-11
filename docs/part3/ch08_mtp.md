# 第 8 章：多 Token 预测（MTP）

> **本章配套源码**：[src/wang_llm/model/transformer.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/transformer.py)（`MTPModule`）

---

## 8.1 为什么 Next-Token Prediction 还不够高效？

标准自回归语言模型在每个位置 $t$ 只预测**紧邻的下一个 Token** $x_{t+1}$（Next-Token Prediction, NTP）。这带来两个隐性限制：

1. **监督信号偏短视**：模型只需把精力集中在局部平滑衔接上，缺少“提前规划未来 2–3 步语境”的直接梯度压力。
2. **数据利用率未榨干**：同样读入一段文本，如果在每个位置 $t$ 既预测 $x_{t+1}$，又用轻量的辅助模块顺带预测 $x_{t+2}, \dots, x_{t+D}$，相当于在不增加数据量的前提下，把每条训练样本的密集监督信号放大了！

---

## 8.2 序列级联 MTP 架构设计

早期多 Token 预测采用多个彼此独立的并行输出头，但彼此独立预测容易忽略 $x_{t+1}$ 与 $x_{t+2}$ 之间的强条件依赖。现代主流设计采用**顺序级联式 MTP（Sequential Multi-Token Prediction）**，保留完整的因果链：

```mermaid
flowchart LR
    subgraph Main["主干模型 (深度 k=0)"]
        H0["主干隐状态 h_t^(0)"] --> LM0["共享 RMSNorm + lm_head"]
        LM0 --> P1["预测 x_{t+1} (Main Loss)"]
    end

    subgraph MTP1["MTP 模块 (深度 k=1)"]
        H0 --> HN["RMSNorm(h_t^(0))"]
        E1["RMSNorm(Emb(x_{t+1}))"] --> Cat["Concat [2d] -> Linear [d]"]
        HN --> Cat
        Cat --> Blk1["1 层 TransformerBlock"]
        Blk1 --> H1["h_t^(1)"]
        H1 --> LM1["共享 RMSNorm + lm_head"]
        LM1 --> P2["预测 x_{t+2} (MTP Loss)"]
    end
```

在深度 $k \in \{1, \dots, D-1\}$ 处，MTP 模块执行三步极简运算：

1. **状态与真实未来嵌入融合**：将上一深度的隐状态 $\mathbf{h}_t^{(k-1)}$ 与真实第 $t+k$ 个 Token 的词嵌入 $\mathbf{e}_{t+k}$ 各自做 RMSNorm，拼接后通过线性矩阵 $\mathbf{W}_{\text{proj}} \in \mathbb{R}^{d \times 2d}$ 压回 $d$ 维：
   $$\mathbf{u}_t^{(k)} = \mathbf{W}_{\text{proj}} \Big[ \text{RMSNorm}(\mathbf{h}_t^{(k-1)}) \;\|\; \text{RMSNorm}(\mathbf{e}_{t+k}) \Big]$$
2. **单层 Transformer 编码**：通过 1 层轻量 `TransformerBlock` 提取序列依赖，得到 $\mathbf{h}_t^{(k)}$。
3. **共享词表输出头**：直接复用主干模型的 `self.norm` 与 `self.lm_head` 计算交叉熵损失 $\mathcal{L}_{\text{MTP}}^{(k)}$，预测目标为 $x_{t+k+1}$。

最终训练目标将主损失与 MTP 辅助损失加权相加（默认 $\lambda = 0.3$）：

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{main}} + \frac{\lambda}{D - 1} \sum_{k=1}^{D-1} \mathcal{L}_{\text{MTP}}^{(k)}$$

---

## 8.3 精确的切片对齐与跨文档掩码

实现 MTP 时最容易出错的是**时间维度的切片偏移**。假设输入序列长度为 $T$，深度为 $k$（从 1 开始），则有效长度 `cur_len = T - k`：

- `h_slice = prev_h[:, :cur_len, :]`（位置 $0 \dots T-k-1$）
- `next_emb = tok_embeds[:, k : k + cur_len, :]`（位置 $k \dots T-1$）
- `logits_k[:, :-1, :]` 对应预测目标 `labels[:, k + 1 : k + cur_len]`（共 $T - k - 1$ 个预测位置）

**跨文档 Packing 时的关键保护**：如果同时开启了第 3 章的 `doc_ids` 文档隔离，在计算深度 $k$ 的损失前，必须检查当前位置与 $k+1$ 步后的目标位置是否属于同一篇文档，否则强行预测下一篇无关文档的 Token 会污染梯度：

```python
target_k = labels[:, k + 1 : k + cur_len].contiguous()
if doc_ids is not None:
    same_doc_k = doc_ids[:, : cur_len - 1] == doc_ids[:, k + 1 : k + cur_len]
    target_k = torch.where(same_doc_k, target_k, torch.full_like(target_k, -100))
```

---

## 8.4 推理零开销与投机解码潜能

MTP 带来一项极其诱人的红利：**推理阶段可以完全丢弃 MTP 模块**（零显存、零延迟开销），白赚预训练阶段更丰富的表征增益；也可以在部署阶段保留 `MTPModule`，将其作为天然的**投机解码（Speculative Decoding）草稿头**——单次前向一口气猜出 2–3 个候选 Token，再由主干并行一次验证，实现无损的 1.5×–2× 解码加速。
