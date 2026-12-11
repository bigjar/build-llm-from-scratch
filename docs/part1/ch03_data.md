# 第 3 章：预训练数据工程——清洗、流式分片与跨文档隔离

> **本章配套源码**：[src/wang_llm/data/preprocess.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/data/preprocess.py) · [src/wang_llm/data/pretrain_dataset.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/data/pretrain_dataset.py)

---

## 3.1 为什么数据决定了模型能力的上限？

在大语言模型领域有一句共识：**架构决定下限，数据决定上限**。在真实预训练工程中，数据管线必须同时解决三个硬问题：

1. **吞吐与内存瓶颈**：训练期绝不能实时做 CPU 分词，也不能把 100GB 语料全塞进内存。
2. **数据泄露**：训练集与验证集必须在**文档级别**切分，不能把同一篇文章劈成两半放进 train 和 val。
3. **跨文档注意力污染**：把多篇短文章拼进同一个固定长度窗口（如 `seq_len=2048`）时，如果不做隔离，后一篇文章会错误地 attend 到前一篇毫不相干的文章，且位置编码也不从 `0` 开始。

---

## 3.2 零拷贝二进制 Memmap 与流式多 Shard 管线

预训练阶段最经典高效的存储格式是**扁平二进制整数数组**（`uint16` 当词表 $\le 65,535$，否则 `uint32`），每篇文档末尾追加一个 `<|eos|>` Token。

### 为什么用 `np.memmap`？

- **零拷贝按需加载**：操作系统通过虚拟内存页表按需把磁盘上的切片映射进内存，读取 50GB 的 Token 文件仅占极少常驻 RAM。
- **O(1) 随机切片**：第 `idx` 条样本就是 `[idx * seq_len : (idx + 1) * seq_len]`。

### 流式多 Shard 应对 10B+ Tokens

当语料达到数十 GB（例如训练 1.5B 模型需要 30B+ tokens ≈ 60GB `uint16`）时，如果在内存中维护一个巨型 Python `list[int]` 再一次性写文件，内存会直接炸掉。

为此，我们在 [preprocess.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/data/preprocess.py) 中实现了 `_StreamingShardWriter`：每攒满 `shard_size_tokens`（如 1 亿 tokens = 200MB）就立刻落盘一个 `train_00000.bin` 分片并清空缓冲区，最后输出一份 `train_manifest.json` 索引清单：

```mermaid
flowchart LR
    Raw["原始 JSONL / TXT 流"] --> Clean["清洗 + SHA-1 去重"]
    Clean --> BPE["BPE 分词 + 末尾追加 EOS"]
    BPE --> Split{"文档级 Train/Val 划分"}
    Split --> S0["train_00000.bin (200MB)"]
    Split --> S1["train_00001.bin (200MB)"]
    Split --> SN["train_0000N.bin + train_manifest.json"]
    Split --> V0["val_00000.bin + val_manifest.json"]
```

训练期通过 `ShardedMemmapDataset` 配合二分查找（`bisect.bisect_right`）把所有分片无缝映射为一个连续数据集，同时支持 `MemmapMixtureDataset` 按配比混合多源语料（如 60% 通用网页 + 25% 代码 + 15% 百科教材）。

---

## 3.3 跨文档边界隔离（Document-Boundary Isolation）

假设 `seq_len = 8`，一条切片中恰好拼了两篇短文档（`EOS` 标记文档结束）：

```text
Token:      [ A,   B,   C,  EOS,   D,   E,  EOS,   F ]
doc_ids:    [ 0,   0,   0,   0,    1,   1,   1,    2 ]
pos_ids:    [ 0,   1,   2,   3,    0,   1,   2,    0 ]
labels:     [ A,   B,   C,  EOS, -100,  E,  EOS, -100 ]
```

观察上面这 4 行，藏着现代大模型预训练的 **3 个关键细节**：

1. **`doc_ids` 生成规则**：只要前一个位置是 `eos_token_id`，当前位置就是新文档的起点，`doc_ids = np.cumsum(is_new_doc)`。
2. **注意力块对角掩码**：在自注意力中，位置 $i$ 只能看到满足 $j \le i \land \text{doc\_ids}[i] == \text{doc\_ids}[j]$ 的历史位置 $j$，彻底杜绝文档 1 偷看文档 0。
3. **重置 RoPE 位置与屏蔽跨文档目标**：
   - 每个新文档的 `position_ids` 都从 `0` 重新计数，让模型始终在正确的相对位置分布上学习；
   - 将新文档的首个 Token 在 `labels` 中设为 `-100`，避免模型被强迫从上一篇文档的 `EOS` 去预测下一篇随机文档的开头。

```python
def _build_doc_isolated_sample(chunk: np.ndarray, eos_token_id: int):
    seq_len = len(chunk)
    is_new_doc = np.zeros(seq_len, dtype=np.int64)
    if seq_len > 1:
        is_new_doc[1:] = (chunk[:-1] == eos_token_id).astype(np.int64)
    doc_ids = np.cumsum(is_new_doc)

    input_ids = torch.from_numpy(chunk)
    labels = input_ids.clone()
    labels[torch.from_numpy(is_new_doc.astype(bool))] = -100
    return {"input_ids": input_ids, "labels": labels, "doc_ids": torch.from_numpy(doc_ids)}
```

---

## 3.4 动手实践

```bash
# 流式生成每 1000 万 tokens 一个分片的数据集
uv run python scripts/prepare_data.py \
  --input data/raw/pretrain_bilingual.jsonl \
  --tokenizer data/tokenizer \
  --output-dir data/processed_sharded \
  --shard-size-tokens 10000000

# 预训练时一键开启文档边界隔离
uv run python scripts/pretrain.py \
  --model-config configs/model/nano.yaml \
  --train-config configs/train/pretrain_2026.yaml \
  --train-data data/processed_sharded/train_manifest.json \
  --isolate-documents
```

!!! note "小贴士：何时需要开启 `isolate_documents`？"
    当语料包含大量短文档（如对话、问答、短新闻）且 `seq_len` 较大（2048–4096）时，一个窗口内往往塞了 5–10 篇不相关文档，开启 `isolate_documents` 能明显提升长上下文纯净度与推理连贯性。
