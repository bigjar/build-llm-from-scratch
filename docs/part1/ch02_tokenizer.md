# 第 2 章：分词器从零实现——Byte-level BPE 与对话协议

> **本章配套源码**：[src/wang_llm/tokenizer/train_bpe.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/tokenizer/train_bpe.py) · [src/wang_llm/tokenizer/wrapper.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/tokenizer/wrapper.py)

---

## 2.1 为什么现代 LLM 都用 Byte-level BPE？

神经网络只能处理数字张量，而人类语言是变长的 Unicode 字符串。分词器（Tokenizer）的核心使命，就是在**词表大小 $V$** 与**序列压缩率**之间取得最优平衡：

- **按词切分（Word-level）**：词表轻松突破百万，Embedding 矩阵参数爆炸，且遇到生僻词、代码变量名或拼写错误就会变成 `<unk>`（OOV 未知词）。
- **按字符切分（Char-level）**：词表极小，但序列长度暴涨 3–5 倍，自注意力计算量 $O(L^2)$ 激增 10–25 倍。
- **Byte-level BPE（字节级字节对编码）**：以 UTF-8 的 **256 个基础字节**作为不可分割的原子词表，然后在语料上迭代合并出现频率最高的相邻 Token 对，直到达到目标词表大小 $V$。

Byte-level BPE 具备三个工程上无可替代的优点：

1. **零 `<unk>`（永无 OOV）**：任意中英文、Emoji、数学符号、代码甚至生僻 UTF-8 字符都能无损回退到字节序列并精确还原。
2. **中英代码通吃**：高频中文词组、英文词根和代码缩进都能被合并为单个 Token，显著缩短上下文长度。
3. **流式解码可控**：需注意单个中文字符在未合并时可能横跨 3 个 UTF-8 字节，流式输出时要缓存不完整的 UTF-8 尾部（检测替换字符 `\ufffd`）。

---

## 2.2 词表大小的工程权衡

词表大小 $V$ 会直接影响 Embedding 矩阵参数量 $V \times d_{\text{model}}$ 以及输出头 `lm_head` 的计算开销：

- **小模型（25M–125M）**：推荐 `16,384` 或 `32,768`。若给 25M 模型强塞 150K 大词表，光 Embedding 就会吃掉 70% 以上的参数，留给 Transformer 推理层的容量所剩无几。
- **中大模型（1B–7B+）**：推荐 `32,768`–`65,536`（甚至 128K+），提升中文和代码压缩率，让同样 `seq_len` 窗口装下更多有效信息。

---

## 2.3 特殊 Token 与 ChatML 对话协议

为了让同一个模型在预训练、SFT 对话和推理强化学习阶段使用统一的边界语义，我们在训练 BPE 之初就将特殊 Token 锁定在固定 ID 上：

```python
BOS_TOKEN = "<|bos|>"            # id 0: 序列起始（可选）
EOS_TOKEN = "<|eos|>"            # id 1: 文档结束符（预训练切分与推理停止）
PAD_TOKEN = "<|pad|>"            # id 2: 批处理填充符
IM_START_TOKEN = "<|im_start|>"  # id 3: ChatML 轮次开始
IM_END_TOKEN = "<|im_end|>"      # id 4: ChatML 轮次结束
THINK_START_TOKEN = "<|think|>"  # id 5: 思维链推理起始（RLVR / GRPO 使用）
THINK_END_TOKEN = "</|think|>"   # id 6: 思维链推理结束
```

多轮对话采用业界最简洁通用的 **ChatML** 格式渲染：

```text
<|im_start|>system
你是一个有帮助的助手。<|im_end|>
<|im_start|>user
什么是 RoPE？<|im_end|>
<|im_start|>assistant
RoPE 是旋转位置编码，通过复数旋转注入相对位置信息。<|im_end|>
```

---

## 2.4 核心代码拆解

### 1. 流式训练 Byte-level BPE

借助 Rust 实现的 `tokenizers` 底层，即使面对数 GB 语料也能通过 `train_from_iterator` 流式训练而不撑爆内存：

```python
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

tokenizer = Tokenizer(models.BPE(byte_fallback=False))
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()
tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

trainer = trainers.BpeTrainer(
    vocab_size=vocab_size,
    min_frequency=min_frequency,
    special_tokens=SPECIAL_TOKENS,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
)
tokenizer.train_from_iterator(iter_texts_from_paths(input_paths), trainer=trainer)
```

### 2. 逐轮精确构造 SFT Loss Mask（零字符串匹配误差）

很多初学者在写 SFT 数据集时，会先把整段对话拼成一个大字符串再统一 `encode`，然后靠搜索 `<|im_start|>assistant\n` 子序列来打 Loss Mask。这种做法极易因为 BPE 边界合并而错位 1 个 Token！

更稳健的做法是**按角色逐段编码，同步构造 `input_ids` 和 `labels`**：

```python
def encode_chat_for_sft(self, messages, max_length=None):
    input_ids, labels = [], []
    for msg in messages:
        role, content = msg["role"].strip(), msg["content"]
        header_ids = self.encode(f"{IM_START_TOKEN}{role}\n")
        body_ids = self.encode(f"{content}{IM_END_TOKEN}\n")

        # 角色头部一律不计算损失
        input_ids.extend(header_ids)
        labels.extend([-100] * len(header_ids))

        # 仅 assistant 回复内容及其结尾 <|im_end|> 参与交叉熵损失
        input_ids.extend(body_ids)
        if role == "assistant":
            labels.extend(body_ids)
        else:
            labels.extend([-100] * len(body_ids))
    return input_ids[:max_length], labels[:max_length]
```

!!! warning "为什么必须把 `<|im_end|>` 放进 `labels` 里监督？"
    如果忘记监督助手回复末尾的 `<|im_end|>`，模型在推理时就永远学不会主动停下来，会一直胡言乱语直到撞上 `max_new_tokens` 上限！

---

## 2.5 单元测试与工程踩坑

验证分词器是否健康，只需跑通两条硬核断言（见 [tests/test_data.py](https://github.com/bigjar/wang-llm/blob/main/tests/test_data.py)）：

1. **无损往返断言**：`tok.decode(tok.encode(text), skip_special_tokens=True) == text` 对中英文、代码、标点全部成立。
2. **Mask 泄露断言**：把 `labels != -100` 的 Token 解码出来，确认其中**完整包含**所有 `assistant` 回复，且**绝不包含**任何 `system` 或 `user` 文本。

| 常见坑点 | 症状 | 解决方案 |
| :--- | :--- | :--- |
| `add_prefix_space=True` 误开 | 开头莫名多出空格，中英文拼接失真 | ByteLevel 设 `add_prefix_space=False` |
| 特殊 Token ID 漂移 | `ModelConfig` 的 `eos_token_id` 与词表不一致 | 固定 `SPECIAL_TOKENS` 顺序并保存 `tokenizer_meta.json` |
| 流式输出中文乱码 `` | 单个汉字的 3 字节被拆成两次输出 | 解码层检测尾部 `\ufffd`，暂缓输出直至字节完整 |
