# 第 15 章：高效推理、评测与生态部署

> **本章配套源码**：[src/wang_llm/model/cache.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/cache.py) · [src/wang_llm/inference/generator.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/inference/generator.py) · [src/wang_llm/inference/server.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/inference/server.py) · [src/wang_llm/eval/export_hf.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/eval/export_hf.py)

---

## 15.1 自回归推理的两个阶段与静态 KV-Cache

如果每生成一个新 Token 都把完整历史 `[prompt + generated]` 重新喂给模型，生成 $N$ 个 Token 的总计算量将是 $O(N^3)$（注意力 $O(N^2)$ 乘以 $N$ 步）！

利用因果掩码的单向性（历史 Token 的 $K, V$ 永远不会受未来 Token 影响），推理自然拆分为两个阶段：

1. **Prefill（预填充）**：一次性并行计算整个 Prompt（长度 $L_p$），将每层的 $K, V$ 写入 `KVCache`，输出第一个新 Token（计算密集型）。
2. **Decode（增量解码）**：此后每步只输入 **1 个新 Token**（shape `[B, 1]`），仅计算新 Token 的 $Q, K, V$，把新的 $K, V$ 追加到 `KVCache` 末尾，再与完整历史 KV 做注意力（访存密集型）。

### 为什么用预分配静态 Buffer？

相比每步 `torch.cat([past_k, new_k], dim=2)` 反复拷贝内存，我们在 [cache.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/cache.py) 中按 `max_seq_len` 一次性预分配张量，并用每层独立游标 `layer_seq_lens[layer_idx]` 原地切片写入：

```python
k_buf[:, :, start:end, :] = k.to(dtype=k_buf.dtype)
v_buf[:, :, start:end, :] = v.to(dtype=v_buf.dtype)
self.layer_seq_lens[layer_idx] = end
return k_buf[:, :, :end, :], v_buf[:, :, :end, :]
```

同时，当开启第 9 章的 **Engram** 或 **DSA** 时，`KVCache` 还会自动同步维护 `recent_token_ids`、`engram_conv_states` 和 `dsa_k_cache`，确保整套前沿架构依然满足**缓存解码与全量前向数学等价**（见 [tests/test_kv_cache.py](https://github.com/bigjar/wang-llm/blob/main/tests/test_kv_cache.py) 与 [tests/test_deepseek_v4.py](https://github.com/bigjar/wang-llm/blob/main/tests/test_deepseek_v4.py)）。

---

## 15.2 解码采样策略组合

拿到最后一步的 Logits $\mathbf{z} \in \mathbb{R}^V$ 后，[generator.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/inference/generator.py) 按标准顺序执行四步采样过滤：

1. **Repetition Penalty（重复惩罚）**：对已出现过的 Token，正 Logit 除以惩罚系数 $\theta > 1$、负 Logit 乘以 $\theta$，有效防止小模型陷入“复读机死循环”。
2. **Temperature Scaling**：$\mathbf{z} \leftarrow \mathbf{z} / \tau$。$\tau = 0$ 退化为确定性 Greedy 解码；$\tau \in [0.6, 0.9]$ 兼顾流畅与多样性。
3. **Top-$k$ 过滤**：只保留概率最高的前 $k$ 个候选，其余置 $-\infty$。
4. **Top-$p$（Nucleus）过滤**：按概率降序累加，截断累积概率超过 $p$（如 `0.9`）的长尾噪声 Token，再从剩余分布中 `torch.multinomial` 采样。

---

## 15.3 流式 CLI、OpenAI 兼容 API 与 PPL 评测

框架开箱提供三种交互与评测入口：

```bash
# 1. 验证集困惑度（Perplexity）评测
uv run python scripts/eval.py \
  --checkpoint checkpoints/demo_pretrain/latest.pt \
  --data data/processed/val.bin

# 2. 终端流式对话（支持 /reset 与 /exit）
uv run python scripts/chat.py \
  --checkpoint checkpoints/demo_dpo/latest.pt \
  --tokenizer data/tokenizer --mode cli

# 3. 启动 OpenAI 兼容 HTTP 服务（支持 SSE 流式 /v1/chat/completions）
uv run python scripts/chat.py \
  --checkpoint checkpoints/demo_dpo/latest.pt \
  --tokenizer data/tokenizer --mode api --port 8000
```

启动 API 后，任何兼容 OpenAI SDK 的前端（如 Open WebUI、ChatBox 或 Python `openai` 客户端）都可以直接把 `base_url` 指到 `http://127.0.0.1:8000/v1` 与你亲手训练的模型对话。

---

## 15.4 无损导出 HuggingFace 生态（对接 `vLLM` / `llama.cpp`）

因为本书从第 4–6 章就严格遵循了业界标准的 RMSNorm、SwiGLU、GQA 与 `rotate_half` RoPE 布局，[export_hf.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/eval/export_hf.py) 可以直接把训练好的 `.pt` 权重重命名为 `model.safetensors` 并生成标准 `config.json`：

- 未开启 QK-Norm 的稠密模型 → 自动导出为 **`LlamaForCausalLM`**；
- 开启 QK-Norm 的稠密模型（如 `1.5b.yaml`）→ 自动映射 `q_norm`/`k_norm` 并导出为 **`Qwen3ForCausalLM`**！

```bash
uv run python scripts/export_hf.py \
  --checkpoint checkpoints/dpo/latest.pt \
  --tokenizer data/tokenizer \
  --output-dir outputs/wang-llm-hf
```

导出目录可直接被 `transformers.AutoModelForCausalLM.from_pretrained` 加载，接入 `lm-evaluation-harness` 跑权威基准，或用 `llama.cpp` 量化成 GGUF 在手机和笔记本上离线极速运行。

---

## 全书结语

至此，你已经从第一行字节分词器出发，一步步走过了现代大语言模型的完整旅程——理解了每一行数学公式背后的工程取舍，也拥有了一套干净、透明、可扩展的纯 PyTorch 全链路代码库。接下来，就轮到你换上自己的语料与创意，去训练真正属于你的大语言模型了！
