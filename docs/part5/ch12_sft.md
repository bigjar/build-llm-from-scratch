# 第 12 章：监督微调（SFT）与精确 Loss Mask

> **本章配套源码**：[src/wang_llm/data/sft_dataset.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/data/sft_dataset.py) · [scripts/sft.py](https://github.com/bigjar/wang-llm/blob/main/scripts/sft.py)

---

## 引子：为什么预训练模型像个“博学但听不懂人话的书呆子”？

历经千辛万苦把基座模型预训练完毕，你兴冲冲地打开终端，发去第一句问候：

> `请用三句话介绍一下什么是黑洞。`

结果这位读完半个互联网的学霸，一本正经地给你续写出了一段让你哭笑不得的文字：

> `请用三句话介绍一下什么是虫洞。请用三句话介绍一下什么是白洞。评分标准：每答对一题得 5 分……`

别慌，你的模型一点都没坏！它只是太敬业了——在预训练语料里，它见过成千上万份包含这类题干的试卷和问答集，所以它忠实地把你的问题当成“试卷第一题”，热心地帮你补完了第二题和第三题！

**监督微调（Supervised Fine-Tuning, SFT）** 做的事情，不是往模型脑子里硬灌新知识（知识 99% 都已在预训练阶段学完），而是做一次立竿见影的 **“格式唤醒与岗前培训”**：告诉它“从今天起，看到 `<|im_start|>user` 是别人在向你提问；看到 `<|im_start|>assistant` 轮到你作答；答完立刻输出 `<|im_end|>` 礼貌闭嘴！”

---

## 12.1 精确 Assistant-Only Loss Mask：为什么绝不能算 User 的 Loss？

很多人初写 SFT 时会问：“直接把整段对话当成普通文本再做一次语言模型预测不行吗？干嘛费劲写 Loss Mask？”

**后果非常现实**：如果对 `user` 提问也算交叉熵损失，模型就会花一半的宝贵容量去背诵“用户会怎么问问题”（包括用户打错的字、啰嗦的背景铺垫、甚至千奇百怪的 Prompt 模板）。更糟的是，推理时模型动不动自己脑补起用户的下一句提问！

SFT 的黄金铁律是：**只对助手回复的每一个 Token（外加结尾停止符 `<|im_end|>`）计算损失**，其余所有位置在 `labels` 里一律标为 `-100`（`F.cross_entropy` 的默认 `ignore_index`）：

$$\mathcal{L}_{\text{SFT}}(\theta) = -\frac{1}{|\mathcal{A}|} \sum_{t \in \mathcal{A}} \log P_\theta(x_t \mid x_{<t})$$

### 手算一遍 1-Step Shift 对齐（消灭 SFT 头号 Bug！）

看下面这条迷你单轮对话（假设每个方括号代表 1 个 Token）：

```text
下标 t:      0            1       2     3       4          5            6          7      8       9
input_ids: [<|im_start|>, user,  \n,  你好, <|im_end|>, <|im_start|>, assistant,  \n,   你好!, <|im_end|>]
labels:    [   -100,      -100, -100, -100,   -100,       -100,         -100,    -100,  你好!, <|im_end|>]
```

现在送进 `WangLLMForCausalLM.forward()`，内部执行标准的 1 步左移对齐：
- `shift_logits = logits[:, :-1]`（位置 `0..8`）
- `shift_labels = labels[:, 1:]`（位置 `1..9`）

逐格检查最后两步的预测对：
- **位置 7**（模型刚读完 `<|im_start|>assistant\n` 的换行符 `\n`）→ `logits[7]` 负责预测 `labels[8]` = **`你好!`**（监督生效！）
- **位置 8**（模型刚吐出 `你好!`）→ `logits[8]` 负责预测 `labels[9]` = **`<|im_end|>`**（学会停嘴，监督生效！）
- **位置 0..6** → 对应的 `shift_labels` 全是 `-100`，**零梯度回传**！

这个 1:1 位置对齐设计干净无比——你永远不需要在 Dataset 里手动做切片错位，模型前向统一负责 Shift，Pretrain / SFT / DPO / GRPO 四阶段完全同构！

---

## 12.2 吃遍天下开源格式 + 跨对话隔离 Sequence Packing

### 1. 万能格式适配器

现实中的开源 SFT 数据集格式堪称“战国七雄”：OpenAI/ChatML 的 `{"messages": [...]}`、ShareGPT/MiniMind 的 `{"conversations": [...]}`（里面有时叫 `from/value`，有时叫 `role/content`！）、Alpaca 的 `{"instruction": ..., "input": ..., "output": ...}`。

[sft_dataset.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/data/sft_dataset.py) 里的 `normalize_sft_record` 帮你把这四种主流 Schema 统一翻译成干净的 `[{"role": ..., "content": ...}]`，拿来开源 JSONL 就能直接训，不再为写清洗脚本掉头发。

### 2. 带 `doc_ids` 的 Sequence Packing：算力利用率从 20% 拉到 95%

打开真实的中文 SFT 对话统计一下长度分布，你会大吃一惊：超过 70% 的对话只有 **80–250 个 Tokens**！如果按 `seq_len = 2048` 一条对话占一行、后面全塞 `<|pad|>`，你租来的昂贵显卡有 **85% 的时间都在给空气做矩阵乘法**！

开启 `pack_sequences: true` 后，`SFTDataset._pack` 像玩俄罗斯方块一样，贪心把多条短对话塞进同一个 `seq_len` 窗口，**同时为每条对话打上独立的 `doc_ids` 标签**：

```python
for ids, labs in samples:
    if len(cur_ids) + len(ids) > seq_len and cur_ids:
        packed.append((cur_ids, cur_labels, cur_doc_ids))
        cur_ids, cur_labels, cur_doc_ids, doc_counter = [], [], [], 0
    cur_ids.extend(ids)
    cur_labels.extend(labs)
    cur_doc_ids.extend([doc_counter] * len(ids))   # 每条独立对话独占一个门牌号！
    doc_counter += 1
```

随后 `SFTCollator` 把 `doc_ids` 原样透传给模型（第 6 章的块对角掩码 + 第 5 章的 RoPE 位置重置自动生效）。结果是**吞吐暴涨 3–5 倍，且拼在一起的多条对话之间零跨对话注意力泄露**！

---

## 12.3 SFT 实战避坑清单

1. **学习率要比预训练小一个数量级**：预训练权重里已经辛辛苦苦存好了世界知识，SFT 如果还用 `1e-3` 的猛药，几百步就能把基座的通用能力洗成“灾难性遗忘（Catastrophic Forgetting）”。常规建议：`1e-5`–`5e-5`（极小模型 `nano` 可用 `1e-4`–`2e-4`）。
2. **宁缺毋滥，1 万条精品胜过 100 万条垃圾**：SFT 阶段数据质量决定一切——几百条格式脏、自相矛盾的对话就能把模型说话风格带偏。
3. **动态右填充 + 8 的倍数对齐**：在 `SFTCollator` 中按当前 Batch 最长序列动态补齐（而不是死板补到 2048），并向上对齐到 `8` 的倍数（`pad_to_multiple_of=8`）吃满 GPU Tensor Core 带宽。
4. **必滤“无有效助手 Token”样本**：若超长 Prompt 被 `seq_len` 截断导致整条样本的 `labels[1:]` 全是 `-100`，必须直接丢弃，否则一进 `cross_entropy` 立马 `NaN`。

---

## 12.4 本章动手挑战与思考题

1. **对比 Packing 前后的有效样本数**：在你的 `data/sft/train.jsonl`（1,853 条真实对话）上分别用 `pack_sequences=False` 和 `pack_sequences=True`（`seq_len=512`）实例化 `SFTDataset`，打印 `len(ds)`，看看一个 Epoch 的步数缩短了几倍！
2. **思考题**：如果一段多轮对话有 3 轮（User 1 → Assistant 1 → User 2 → Assistant 2 → User 3 → Assistant 3），我们的 `encode_chat_for_sft` 会对哪几轮计算 Loss？这样做相比“只算最后一轮”有什么好处？

??? tip "参考答案与思路提示"
    1. 1,853 条平均长度 ~150 Tokens 的对话打包进 `seq_len=512` 后，总样本数通常会压缩到约 550–650 条——同样跑完 1 个完整 Epoch，训练耗时直接减少 **65% 以上**！
    2. 我们的实现会同时监督 **Assistant 1、Assistant 2、Assistant 3 全部三轮回复**（每轮的 User 和头部均掩码为 `-100`）。好处显而易见：单次前向就能把 3 轮的监督信号全部吃干抹净，数据效率是“拆成 3 条单轮样本只算最后一轮”的 3 倍，且天然学会长程多轮上下文衔接！

---

经过 SFT，模型终于学会了像助手一样规范作答。但怎样让它分辨“敷衍回答”与“真正有帮助的高质量回答”？下一章，我们进入优雅得像魔法一样的偏好对齐算法：[第 13 章：人类偏好对齐（DPO）](ch13_dpo.md)。
