# 第 15 章：高效推理、评测与生态部署

> **本章配套源码**：[src/wang_llm/model/cache.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/cache.py) · [src/wang_llm/inference/generator.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/inference/generator.py) · [src/wang_llm/inference/server.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/inference/server.py) · [src/wang_llm/eval/export_hf.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/eval/export_hf.py)

---

## 引子：为什么没开 KV-Cache 的推理慢得像挤牙膏？

模型千辛万苦训完了，到了和它聊天的激动时刻。最朴素的生成循环写法看起来只有 5 行：

```python
for _ in range(256):
    logits = model(input_ids).logits          # 每次把整段历史重新算一遍！
    next_id = sample(logits[:, -1, :])
    input_ids = torch.cat([input_ids, next_id], dim=1)
```

跑 10 个词觉得挺快，一生成 1,000 个词，风扇开始狂啸、速度越吐越慢！算一下总计算量就明白了：生成第 $t$ 个词要重算前面 $t$ 个词的注意力（$O(t^2)$），生成 $N$ 个词累加起来是 $\sum_{t=1}^N O(t^2) = \mathbf{O(N^3)}$——这就像每写完一个新字，都要把前面写过的整本小说重新抄一遍！

但回忆一下因果掩码的铁律：**历史 Token 永远只能看它之前的词，根本看不见未来的新词！** 所以第 1 步算出来的“第 0..9 个词的 Key 和 Value”，在生成第 10、11、……、1000 个词时**一丁点都不会变**！

把它们存起来复用，就是大模型推理提速几十倍的灵魂——**KV-Cache**。

---

## 15.1 Prefill 与 Decode：静态 KV-Cache 的工程精髓

引入 KV-Cache 后，一次完整的对话生成自然劈成性格迥异的两个阶段：

```mermaid
flowchart LR
    subgraph Prefill["阶段一：Prefill (预填充 · 计算密集)"]
        P["完整 Prompt [1, L_p]"] --> M1["并行一次前向"]
        M1 --> C1["写入 KVCache[:, :, 0:L_p, :]"]
        M1 --> T1["吐出第 1 个新词"]
    end
    subgraph Decode["阶段二：Decode (增量解码 · 访存密集)"]
        T1 --> M2["仅输入单 Token [1, 1]"]
        M2 --> C2["原地追加写入 KVCache[:, :, t:t+1, :]"]
        C2 --> M2
    end
```

1. **Prefill（首字延迟 TTFT）**：一口气并行吃掉整个 Prompt（例如 500 个词），把所有层的 $K, V$ 写进缓存，吐出第 1 个新 Token。
2. **Decode（吐字速度 TPS）**：此后每一步只喂进 **1 个新 Token**（shape `[1, 1]`），只算这 1 个词的 $Q, K, V$，追加到缓存末尾，再跟全历史 $K, V$ 做一次极轻量的向量-矩阵注意力！

### 为什么选“预分配静态 Buffer”，不用 `torch.cat`？

新手版 KV-Cache 喜欢每步写 `k_cache = torch.cat([k_cache, new_k], dim=2)`。每吐 1 个字就向显存申请一块新数组、把几百 MB 历史数据整体搬家一次，产生大量内存碎片与带宽浪费。

在 [src/wang_llm/model/cache.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/cache.py) 中，我们按 `max_seq_len` 一次性预分配好每层的静态张量，并用**每层独立游标 `layer_seq_lens[layer_idx]`** 原地切片写入：

```python
def update(self, layer_idx: int, k: torch.Tensor, v: torch.Tensor):
    new_tokens = k.shape[2]
    start = self.layer_seq_lens[layer_idx]
    end = start + new_tokens
    k_buf, v_buf = self.k_cache[layer_idx], self.v_cache[layer_idx]
    k_buf[:, :, start:end, :] = k.to(dtype=k_buf.dtype)
    v_buf[:, :, start:end, :] = v.to(dtype=v_buf.dtype)
    self.layer_seq_lens[layer_idx] = end
    return k_buf[:, :, :end, :], v_buf[:, :, :end, :]
```

**为什么要给每一层设独立游标，而不是一个全局 `self.seq_len`？**  
因为如果只用一个全局游标，第 0 层更新完把游标加 1，第 1 层再进来就会误把写入位置错后 1 格！每层各自管自己的游标，`cache.seq_len` 只读第 0 层的进度，彻底杜绝跨层错位。实测在 Apple M2 Pro 上，25M 模型开启静态 KV-Cache 后解码速度直接飙到 **150–240 tokens/sec**！

---

## 15.2 采样策略：如何让模型既不呆板、也不胡言乱语？

拿到最后一步长度为 $V$ 的原始打分（Logits）后，直接 `argmax`（贪心解码）虽然最稳，但模型很快就会陷入无聊的“我是人工智能。我是人工智能。我是人工智能……”死循环！

[src/wang_llm/inference/generator.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/inference/generator.py) 的 `sample_next_token` 严格按工业标准四步流水线筛选下一个词：

1. **Repetition Penalty（重复惩罚，默认 `1.1`）**：对已经说过的词打折——正打分除以 `1.1`，负打分乘以 `1.1`（注意负分要**乘**不是除，才能让它更负！），温和地鼓励模型换词推进话题。
2. **Temperature（温度 $\tau$）**：`logits = logits / temperature`。
   - $\tau = 0$：纯确定性 Greedy（做数学题、写代码首选）；
   - $\tau \in [0.6, 0.8]$：日常聊天黄金区间；
   - $\tau > 1.2$：概率分布趋平，模型开始放飞自我甚至胡言乱语。
3. **Top-$k$ 截断（如 `50`）**：直接把排名 50 名开外的几万个生僻词全设为 $-\infty$，杜绝抽中离谱长尾词。
4. **Top-$p$（Nucleus 核采样，如 `0.9`）**：按概率从高到低累加，只要累计概率超过 90% 就果断砍掉尾巴！当模型对下一个词极有把握时（比如 `"床前明月"` 后面 `"光"` 占 98%），Top-$p$ 自动只保留 1 个词；当语境开放时（比如 `"今天晚上吃"`），Top-$p$ 自动放宽到几十个候选，比死板的 Top-$k$ 聪明得多！

---

## 15.3 一键上线：PPL 评测、终端流式对话与 OpenAI 兼容 API

训练完一个模型，三行命令分别完成**客观打分、本地畅聊和接入生态前端**：

```bash
# 1. 验证集困惑度（Perplexity）客观打分
uv run python scripts/eval.py \
  --checkpoint checkpoints/demo_pretrain/latest.pt \
  --data data/processed/val.bin

# 2. 终端多轮流式对话（内置 UTF-8 断字节防乱码缓冲）
uv run python scripts/chat.py \
  --checkpoint checkpoints/demo_dpo/latest.pt \
  --tokenizer data/tokenizer --mode cli

# 3. 启动 OpenAI 兼容 HTTP API（支持 SSE 流式 /v1/chat/completions）
uv sync --extra serve
uv run python scripts/chat.py \
  --checkpoint checkpoints/demo_dpo/latest.pt \
  --tokenizer data/tokenizer --mode api --port 8000
```

API 启动后，直接用官方 `openai` Python SDK 就能无缝调用你亲手从零炼出的大模型：

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")
resp = client.chat.completions.create(
    model="wang-llm-nano",
    messages=[{"role": "user", "content": "你好，介绍一下你自己"}],
    stream=True,
)
for chunk in resp:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

---

## 15.4 无损导出 HuggingFace：无缝对接 `vLLM` 与 `llama.cpp`

自己手写的框架最怕变成“信息孤岛”——训好的权重只能自己玩，接不上开源生态。

因为我们从第 4 章起就严格遵守了标准 RMSNorm、SwiGLU、GQA 与 `rotate_half` RoPE 布局，[src/wang_llm/eval/export_hf.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/eval/export_hf.py) 只需做一次干净的键名映射，就能把你的 `.pt` 权重无损导出为 `model.safetensors` + `config.json`：

- 标准稠密模型（`use_qk_norm: false`）→ 自动导出为 **`LlamaForCausalLM`**；
- 开启 QK-Norm 的稠密模型（如 `1.5b.yaml`）→ 自动包含 `q_norm.weight`/`k_norm.weight` 并导出为 **`Qwen3ForCausalLM`**！

```bash
uv run python scripts/export_hf.py \
  --checkpoint checkpoints/dpo/latest.pt \
  --tokenizer data/tokenizer \
  --output-dir outputs/wang-llm-hf
```

导出的文件夹可以直接交给：
- **`transformers.AutoModelForCausalLM.from_pretrained("outputs/wang-llm-hf")`**；
- **`lm-evaluation-harness`** 跑 MMLU / C-Eval / GSM8K 权威榜单；
- **`vLLM` / `SGLang`** 做高并发生产级 PagedAttention 服务；
- **`llama.cpp`** 量化成 4-bit GGUF，塞进手机和笔记本离线狂飙！

---

## 写在最后：从今天起，大语言模型对你再无秘密

合上这最后一章，回头看看你走过的路：

从 UTF-8 字节拼乐高般的 BPE 分词器，到零拷贝多 Shard 与跨文档隔离；从 RMSNorm、SwiGLU、RoPE、GQA、QK-Norm，到无辅助损失 MoE、MTP、mHC 流形超连接、Engram 条件记忆与 DSA 闪电索引器；从 Muon 正交化优化器与 WSD 退火，到 DDP/FSDP 分布式训练；再到 SFT 精确 Mask、DPO 闭式对齐、GRPO 自主思考推理与 KV-Cache 极速部署……

曾经隔着毛玻璃的“黑魔法盒”，如今每一行数学、每一颗螺丝、每一次梯度流动都在你眼皮底下清清楚楚。接下来，去换上你感兴趣的领域语料、大胆魔改一层新结构、跑出属于你的第一条优雅下降的 Loss 曲线吧——**属于你的大语言模型之旅，现在才刚刚开始！**
