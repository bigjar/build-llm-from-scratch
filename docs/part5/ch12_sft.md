# 第 12 章：监督微调（SFT）与精确 Loss Mask

> **本章配套源码**：[src/wang_llm/data/sft_dataset.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/data/sft_dataset.py) · [scripts/sft.py](https://github.com/bigjar/wang-llm/blob/main/scripts/sft.py)

---

## 12.1 预训练之后，模型还缺什么？

预训练完的基座模型已经读过海量文本，但如果你问它“请用三句话介绍量子计算”，它可能会接着补全“1. 请用五句话介绍相对论；2. 请用两句话介绍黑洞……”——因为它只学会了**续写互联网文本分布**，还不知道自己是“正在回答问题的助手”。

**监督微调（Supervised Fine-Tuning, SFT）**使用高质量的指令/多轮对话数据，在较低学习率（通常为预训练峰值的 $1/10$ 到 $1/20$）下微调数个 Epoch，激活基座已有的知识，教会它**格式、角色边界、指令遵循与适时结束**。

---

## 12.2 精确 Assistant-Only Loss Mask

SFT 最核心的机制是**损失掩码（Loss Mask）**：一段多轮对话中，`system` 提示词、`user` 提问以及 `<|im_start|>assistant\n` 角色标记都不应该计算梯度——我们只希望模型学会生成 `assistant` 的回复以及结尾的 `<|im_end|>`。

数学上，对于长度 $T$ 的对话序列，设 $\mathcal{A} \subseteq \{1, \dots, T-1\}$ 为所有属于助手回复（含 `<|im_end|>`）的 Token 位置集合，SFT 损失为：

$$\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{|\mathcal{A}|} \sum_{t \in \mathcal{A}} \log P_\theta(x_t \mid x_{<t})$$

在 PyTorch `F.cross_entropy(..., ignore_index=-100)` 中，只需把非助手位置的 `labels` 全部置为 `-100`。回忆第 2 章的逐轮编码对齐方式：

| 序列片段 | `input_ids` | `labels` | 是否产生梯度 |
| :--- | :--- | :--- | :--- |
| `<|im_start|>user\n你好<|im_end|>\n` | 真实 ID | 全 `-100` | 否 |
| `<|im_start|>assistant\n` | 真实 ID | 全 `-100` | 否 |
| `你好！有什么可以帮你？<|im_end|>\n` | 真实 ID | 真实 ID | **是** |
| `<|pad|><|pad|>` | `pad_token_id` | 全 `-100` | 否 |

此外，`WangLLMForCausalLM.forward` 内部执行标准 1-step 位移（`logits[:, :-1]` 预测 `labels[:, 1:]`），因此 `labels` 与 `input_ids` 保持 1:1 位置对齐，使得最后一个 `\n`（位于 `<|im_start|>assistant\n` 结尾）恰好负责预测助手回复的第一个 Token。

---

## 12.3 多格式统一与文档隔离 Sequence Packing

开源 SFT 数据集格式五花八门（ChatML `messages`、ShareGPT `conversations`、Alpaca `instruction/input/output`、`prompt/response`）。[sft_dataset.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/data/sft_dataset.py) 的 `normalize_sft_record` 将所有常见格式自动归一为标准 `messages` 列表。

### 为什么 SFT 特别需要带 `doc_ids` 的 Packing？

SFT 对话往往很短（平均 100–300 tokens），如果按 `seq_len=2048` 一条样本占一行，超过 80% 的算力都在白算 `<|pad|>`！

开启 `pack_sequences: true` 后，`SFTDataset._pack` 会贪心将多条短对话拼入同一序列，同时同步生成每条对话专属的 `doc_ids`（`[0,0,...,1,1,...,2,2]`）：

```python
for ids, labs in samples:
    if len(cur_ids) + len(ids) > seq_len and cur_ids:
        packed.append((cur_ids, cur_labels, cur_doc_ids))
        cur_ids, cur_labels, cur_doc_ids, doc_counter = [], [], [], 0
    cur_ids.extend(ids)
    cur_labels.extend(labs)
    cur_doc_ids.extend([doc_counter] * len(ids))
    doc_counter += 1
```

这样既把有效 Token 利用率拉到 95%+，又通过第 6 章的块对角注意力掩码与 RoPE 重置，确保拼在一起的多条独立对话**互不可见、零串联污染**。

---

## 12.4 工程实战注意事项

1. **防遗忘与过拟合**：SFT 数据量远小于预训练，学习率切忌过高（常用 `1e-5`–`5e-5`，小模型可放宽至 `1e-4`–`2e-4`），训练 1–3 个 Epoch 即可，密切观察验证集 Loss 是否反翘。
2. **动态 Padding 对齐**：`SFTCollator` 按当前 Batch 的最大长度动态右填充，并向上对齐至 `8` 的倍数，兼顾低 Padding 浪费与 GPU Tensor Core 内存对齐。
3. **空样本过滤**：若某条样本被 `seq_len` 截断后已经不含任何有效助手 Token（`labels[1:]` 全为 `-100`），必须在构造 Dataset 时直接过滤掉，否则 `cross_entropy` 会返回 `NaN`！
