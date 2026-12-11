# 第 1 章：大语言模型全景与最小可运行闭环

> **本章配套源码**：[wang-llm](https://github.com/bigjar/wang-llm) · [configs/model/](https://github.com/bigjar/wang-llm/tree/main/configs/model) · [scripts/download_data.py](https://github.com/bigjar/wang-llm/blob/main/scripts/download_data.py)

---

## 1.1 一个现代大语言模型是如何炼成的？

许多人把“训练大模型”想象成一个黑箱命令，但剥去外壳，一个现代大语言模型（LLM）的诞生由五个清晰、解耦的阶段串联而成：

```mermaid
flowchart TD
    Raw["原始多源语料<br/>(网页 / 百科 / 教材 / 代码)"] --> Tok["1. 分词器训练<br/>Byte-level BPE"]
    Tok --> Data["2. 数据预处理与打包<br/>清洗 / 去重 / Memmap 分片"]
    Data --> PT["3. 预训练 (Pre-training)<br/>海量无监督 Next-Token Prediction"]
    PT --> SFT["4. 监督微调 (SFT)<br/>学会多轮对话与指令遵循"]
    SFT --> Align["5. 对齐与强化学习 (DPO / GRPO)<br/>人类偏好对齐 & 思维链推理涌现"]
    Align --> Serve["6. 推理与部署<br/>KV-Cache / OpenAI API / HF 导出"]
```

每个阶段解决一个截然不同的问题：

1. **预训练（Pre-training）**：消耗 95% 以上的总算力。模型在海量文本上做自回归预测——给定前文 $(x_1, \dots, x_{t-1})$，最大化下一个 Token $x_t$ 的对数似然：
   $$\mathcal{L}_{\text{PT}}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log P_\theta(x_t \mid x_{<t})$$
   这个阶段赋予模型语言语法、世界知识、代码能力与通用表征，但此时的基座模型只是一个“强力续写机”，还不会礼貌地回答问题。
2. **监督微调（SFT）**：用高质量多轮对话数据教模型理解角色边界（`system` / `user` / `assistant`）和停止时机，且**仅对助手回复计算损失**。
3. **偏好对齐（DPO）**：通过成对的 `(chosen, rejected)` 回复，让模型学会区分“好回答”与“敷衍/有害回答”。
4. **可验证奖励强化学习（GRPO / RLVR）**：针对数学、代码等有客观标准答案的任务，让模型在线采样多条推理路径，依据自动验证器奖励自主演化出 `<|think|>` 深度思考能力。

---

## 1.2 算力、显存与 Scaling Laws 账本

动手写第一行代码前，必须建立清晰的**物理量级直觉**，否则极容易在显存或算力上盲目踩坑。

### 计算量估算公式

对于拥有 $N$ 个非嵌入参数的稠密 Transformer，在 $D$ 个 Token 上完成一次前向 + 反向传播所需的浮点运算量近似为：

$$C \approx 6 N D \quad \text{(FLOPs)}$$

- 前向传播每个参数参与约 $2$ 次浮点运算（一次乘法 + 一次加法），即 $2ND$；
- 反向传播需同时计算对激活的梯度（$2ND$）和对权重的梯度（$2ND$），合共 $4ND$；
- 若开启 Gradient Checkpointing（重计算激活），则约为 $8ND$。

### 训练期显存占用估算

在标准 `bf16` 混合精度 + `AdamW` 训练下，单个参数在显存中的静态开销约为 **16–18 字节**：

| 组件 | 精度 | 每参数字节数 | 1.5B 模型占用 |
| :--- | :--- | :--- | :--- |
| 模型权重（工作副本） | `bf16` | 2 B | 3.0 GB |
| 梯度（Gradients） | `bf16` / `fp32` | 2–4 B | 3.0–6.0 GB |
| AdamW 主权重（Master Weights） | `fp32` | 4 B | 6.0 GB |
| AdamW 一阶矩 $m$ + 二阶矩 $v$ | `fp32` | 8 B | 12.0 GB |
| **静态状态合计** | — | **16–18 B** | **24–27 GB** |

再加上前向激活值（Activations，随 `batch_size` 与 `seq_len` 线性甚至二次增长），即可准确判断某个规模能否在当前硬件上跑起：

| 预设档位 | 参数量 | Chinchilla 参考 Token 量（$20N$） | 最低可行硬件 |
| :--- | :--- | :--- | :--- |
| `nano` | ~25M | 0.5B（调试仅需几 MB） | Mac Apple Silicon（16GB 统一内存）/ CPU |
| `small` | ~125M | 2.5B–10B | 单张 RTX 4090 (24GB) |
| `medium` | ~500M | 10B–30B | 单张 A100 (80GB) / 4×4090 |
| `1.5b` | ~1.5B | 30B–100B+ | 单机 8×A100 / 8×H100（FSDP） |

!!! tip "工程黄金法则：先在小模型上验证正确性"
    永远不要直接租 8 卡 H100 跑未经验证的代码。一套架构或数据管线的绝大多数 Bug（如 RoPE 错位、Loss Mask 错移、KV-Cache 不一致）都能在 `nano`（25M）甚至 0.5M 的微型模型上用几秒钟暴露出来。

---

## 1.3 10 分钟跑通最小端到端闭环

本书配套的 [wang-llm](https://github.com/bigjar/wang-llm) 采用纯 PyTorch 模块化设计，自动适配 `CUDA`、`Apple Silicon MPS` 与 `CPU`。你可以立即在本机跑通一轮真实的中英双语小规模全流程：

```bash
# 1. 克隆并安装环境（推荐 uv）
git clone https://github.com/bigjar/wang-llm.git
cd wang-llm
uv sync --extra dev

# 2. 流式拉取紧凑开源中英子集（约 17MB：MiniMind 中文 + TinyStories 英文）
uv run python scripts/download_data.py \
  --zh-pretrain-mb 8 --en-pretrain-mb 4 --sft-mb 4 --dpo-mb 1

# 3. 训练 16K 词表 Byte-level BPE 分词器，并打包 Memmap 二进制分片
uv run python scripts/train_tokenizer.py \
  --input data/raw/pretrain_bilingual.jsonl --output-dir data/tokenizer --vocab-size 16384
uv run python scripts/prepare_data.py \
  --input data/raw/pretrain_bilingual.jsonl --tokenizer data/tokenizer --output-dir data/processed

# 4. 在 Mac MPS / GPU 上完成预训练 → SFT → DPO 演练
uv run python scripts/pretrain.py \
  --model-config configs/model/nano.yaml --train-config configs/train/demo_mps_pretrain.yaml
uv run python scripts/sft.py --train-config configs/train/demo_mps_sft.yaml
uv run python scripts/dpo.py --train-config configs/train/demo_mps_dpo.yaml

# 5. 流式交互对话
uv run python scripts/chat.py \
  --checkpoint checkpoints/demo_dpo/latest.pt --tokenizer data/tokenizer --mode cli
```

在 Apple M2 Pro (16GB) 上，上述 25.3M `nano` 模型的实测参考结果如下：

- **预训练**（400 steps，每步 4,096 tokens，耗时 2m30s，吞吐 ~12,400 tok/s）：验证集 Loss 从初始 `9.78`（理论随机值 $\ln 16384 \approx 9.70$）平稳降至 `5.58`，已能续写通顺的英文故事片段。
- **SFT + DPO**（共耗时 <1 分钟）：模型学会 ChatML 边界与 `<|im_end|>` 停止符，KV-Cache 推理速度可达 `147–242 tok/s`。

---

## 本章小结

我们建立了大语言模型全生命周期的鸟瞰图、量化了算力与显存账本，并跑通了第一个端到端实验。从下一章开始，我们将逐层拆解每一个组件的数学原理与纯 PyTorch 实现——先从文本进入神经网络的第一道大门 **Tokenizer** 讲起。
