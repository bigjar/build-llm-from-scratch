# 第 2 章：分词器从零实现——Byte-level BPE 与对话协议

> **本章配套源码**：[src/wang_llm/tokenizer/train_bpe.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/tokenizer/train_bpe.py) · [src/wang_llm/tokenizer/wrapper.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/tokenizer/wrapper.py) · [tests/test_data.py](https://github.com/bigjar/wang-llm/blob/main/tests/test_data.py)

---

## 引子：为什么大模型连 “strawberry 里有几个 r” 都曾答错？

有一个在网上流传甚广的经典段子：早期的顶尖大模型能写出漂亮的快速排序、能通过律师资格考试，却经常把 `"strawberry"` 里 `r` 的数量数错成 2 个。

它当然不是“笨”，而是因为它**根本没看到字母 `s-t-r-a-w-b-e-r-r-y`**！在它的眼睛里，单词 `"strawberry"` 被分词器切成了一两块整数编号，比如 `[496, 675, 15717]`（对应 `"st"`, `"raw"`, `"berry"`）。让一个只看到三个编号的神经网络去数里面藏着几个字母 `r`，就像把一份英文菜谱翻译成三个神秘电报码后让你数原文有几个字母 `e` 一样别扭。

**Tokenizer（分词器）是人类语言进入神经网络的第一道“翻译官”，也是最容易被忽视、却直接决定模型上限与中英文效率的隐形底座。**

本章我们将亲手拆解 Byte-level BPE 的全部原理，拿纸笔手算一遍合并过程，并设计一套严丝合缝的 ChatML 对话协议与 Loss Mask 编码器。

---

## 2.1 三条路线的博弈：为什么最终胜出的是 Byte-level BPE？

假设你现在要把一句话 `"你好, Transformer!"` 变成一串整数送进神经网络，你会怎么切？历史上大家尝试过三条路：

### 路线 1：按词切分（Word-level）——“字典太厚，还总查不到词”
英语按空格切、中文用 `jieba` 切。听起来很自然，但一上真实互联网语料就崩盘：
- 英文有 `run / running / ran / runner`，代码里有 `compute_sequence_logprobs`，网络热词每天都在造新词；
- 词表轻松飙破 100 万，光 Embedding 矩阵就会把显存吃光；
- 哪怕词表再大，遇到拼写错误或生僻人名还是得退化成 `<unk>`（未知词）——信息直接永久丢失！

### 路线 2：按字符切分（Char-level）——“省了字典，炸了显卡”
按单个字母/汉字切分，词表虽然小了，但一句 50 个词的英文会被拉长成 250 个字符。别忘了标准自注意力的复杂度是 $O(L^2)$——序列拉长 5 倍，注意力计算量直接暴涨 **25 倍**！而且一个汉字的语义比一个英文字母浓得多，字符级切分还会导致中英文信息密度严重失衡。

### 路线 3：Byte-level BPE（字节级子词切分）——“积木大师”
**Byte-level BPE** 取了两者的最大公约数，思路像极了玩乐高积木：

1. **底座永远只有 256 块原子积木**：任意文本先按 UTF-8 编码成原始字节流（每个字节取值 `0..255`）。因为世界上所有 Unicode 字符（中文、英文、代码、数学公式、Emoji 甚至火星文）都能表示为 UTF-8 字节，所以**永远不会出现 `<unk>`**！
2. **把高频相邻积木粘成大积木**：在语料库里反复统计“哪两块相邻积木一起出现的次数最多”，把它们粘成一块新积木放进词表，不断重复，直到词表数量达到目标值 $V$（比如 `16,384` 或 `32,768`）。

---

## 2.2 手算演练：5 分钟看懂 BPE 怎么“粘积木”

别只背定义，我们拿一个极小的 4 词玩具语料手算一遍 BPE 合并过程：

假设语料里只有这几个词（括号内为出现频次）：
- `l o w` (5 次)
- `l o w e r` (2 次)
- `n e w e s t` (6 次)
- `w i d e s t` (3 次)

**第 1 轮统计相邻对频次**：
- `(e, s)` 出现在 `newest`(6) + `widest`(3) = **9 次**（冠军！）
- `(s, t)` 出现在 `newest`(6) + `widest`(3) = **9 次**
- `(l, o)` = 7 次，`(o, w)` = 7 次

把冠军 `(e, s)` 粘成新 Token `es`，语料变成：
- `l o w` (5)，`l o w e r` (2)，`n e w es t` (6)，`w i d es t` (3)

**第 2 轮统计**：`(es, t)` 出现 **9 次**（冠军！）→ 粘成 `est`！  
**第 3 轮统计**：`(l, o)` 出现 **7 次** → 粘成 `lo`；接着 `(lo, w)` → 粘成 `low`！

看到了吗？经过几轮合并后：
- 常见词根（`low`、`est`）变成了**单个 Token**，序列大幅变短；
- 就算将来测试时遇到语料里**从未出现过**的新词 `"lowest"`，BPE 也能自动按已有积木把它拆成 `["low", "est"]`——既认识词根又认识最高级后缀，语义丝毫不丢！

### 中文在 Byte-level BPE 里是怎么玩的？

在 UTF-8 中，每个常用汉字占 **3 个字节**，比如：
- `"你"` = `[0xE4, 0xBD, 0xA0]`
- `"好"` = `[0xE5, 0xA5, 0xBD]`

BPE 刚开始时把 `"你好"` 看成 6 个字节；随着训练推进，高频汉字的 3 个字节会被迅速粘成 1 个 Token（`"你"`、`"好"`），更高频的双字词（`"你好"`、`"模型"`、`"人工智能"`）甚至会被进一步粘成 **1 个整词 Token**！

!!! tip "词表大小 $V$ 怎么选？记住这条经验线"
    - **25M–125M 小模型**：推荐 `16,384` 或 `32,768`。如果给 25M 模型配 150K 超大词表，光 Embedding 就会吃掉超过 75% 的参数量，属于典型的“头重脚轻”。
    - **500M–7B+ 中大模型**：推荐 `32,768`–`65,536`（甚至 `128K`），换取更高的中文与代码压缩率——同样 `seq_len=2048` 的窗口，大词表能多装 30% 以上的有效正文！

---

## 2.3 特殊 Token 与 ChatML：给模型制定“交通信号灯”

如果说普通 Token 是句子里的汉字和单词，那么 **Special Tokens（特殊 Token）** 就是训练和推理流程里的**交通信号灯**——它们永远不会被 BPE 拆碎，也不会和普通正文粘在一起。

在 [src/wang_llm/tokenizer/wrapper.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/tokenizer/wrapper.py) 中，我们在训练 BPE 之初就把 7 个特殊 Token 钉死在词表最前面的 0–6 号位置：

```python
SPECIAL_TOKENS: list[str] = [
    "<|bos|>",      # id 0: 序列起始（Begin of Sequence）
    "<|eos|>",      # id 1: 文档结束（End of Sequence，预训练切分边界）
    "<|pad|>",      # id 2: 批处理填充占位符
    "<|im_start|>", # id 3: ChatML 对话轮次开始
    "<|im_end|>",   # id 4: ChatML 对话轮次结束（对话停止信号！）
    "<|think|>",    # id 5: 思维链开始（第 14 章 GRPO 推理强化学习用）
    "</|think|>",   # id 6: 思维链结束
]
```

为什么这么设计？因为这套 ID 贯穿了整本书的五个阶段：
- **预训练阶段**：每篇文档末尾拼一个 `<|eos|>`（id `1`），第 3 章的数据管线靠它切分文档边界；
- **SFT / DPO 阶段**：用 ChatML 协议把任意多轮对话包装成统一格式：
  ```text
  <|im_start|>system
  你是一个有帮助的助手。<|im_end|>
  <|im_start|>user
  什么是 RoPE？<|im_end|>
  <|im_start|>assistant
  RoPE 是旋转位置编码。<|im_end|>
  ```
- **GRPO 推理阶段**：直接激活早已预留好的 `<|think|>` 和 `</|think|>`，无需扩词表、无需重新初始化 Embedding！

---

## 2.4 源码精讲：避开两个最坑人的分词陷阱

### 1. 流式训练 BPE（[train_bpe.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/tokenizer/train_bpe.py)）

自己用纯 Python 写 BPE 训练循环能跑通几 MB 小玩具，但面对几 GB 真实语料会慢到天荒地老。工程上最佳平衡是调用 Rust 编写的 `tokenizers` 原语（依然完全透明可控，没有任何模型黑盒）：

```python
tokenizer = Tokenizer(models.BPE(byte_fallback=False))
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()
tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

trainer = trainers.BpeTrainer(
    vocab_size=vocab_size,
    min_frequency=min_frequency,
    special_tokens=SPECIAL_TOKENS,
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    show_progress=True,
)
# 流式生成器喂入，几 GB 语料也不会把内存撑爆
tokenizer.train_from_iterator(iter_texts_from_paths(input_paths), trainer=trainer)
```

注意一行极易忽略的参数：**`add_prefix_space=False`**。很多早期 GPT-2 脚本默认开着 `True`，它会在每个字符串开头强行塞一个空格，导致中英文拼接和逐轮编码时处处错位！关闭后字符串编码才真正干净可逆。

### 2. 陷阱二：SFT Loss Mask 的“1-Token 错位惨案”

写 SFT 数据集时，很多人图省事会这样写：先把整段多轮对话拼成一大段字符串统一 `encode`，再用子数组搜索 `<|im_start|>assistant\n` 来打 `-100` 掩码。

**千万别这么干！** 万一用户消息里恰好也写了 `"<|im_start|>assistant"` 字符串（Prompt 注入测试里满大街都是），或者 `\n` 和下一个字被 BPE 粘成了同一个 Token，你的 Loss Mask 会瞬间全线错位！

我们的解法干脆利落——**按轮次分段编码，同步追加 `input_ids` 和 `labels`**（见 [wrapper.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/tokenizer/wrapper.py)）：

```python
def encode_chat_for_sft(self, messages, max_length=None):
    input_ids, labels = [], []
    for msg in messages:
        role = msg["role"].strip()
        content = msg["content"]
        header_ids = self.encode(f"{IM_START_TOKEN}{role}\n")
        body_ids = self.encode(f"{content}{IM_END_TOKEN}\n")

        # 角色标签头一律不算 Loss
        input_ids.extend(header_ids)
        labels.extend([-100] * len(header_ids))

        # 只有 assistant 的正文 + 结尾 <|im_end|>\n 参与监督！
        input_ids.extend(body_ids)
        if role == "assistant":
            labels.extend(body_ids)
        else:
            labels.extend([-100] * len(body_ids))

    if max_length is not None:
        input_ids, labels = input_ids[:max_length], labels[:max_length]
    return input_ids, labels
```

!!! danger "血泪教训：为什么 `<|im_end|>` 必须在 `body_ids` 里被监督？"
    假设你一不小心把 `<|im_end|>` 放进了 `-100` 屏蔽区，会发生什么？  
    模型在 SFT 里学了一万轮，**从来没有收到过一次“说完话要输出 `<|im_end|>`”的梯度**！上线后只要你问它一句“你好”，它回答完“你好！请问有什么可以帮你？”之后根本停不下来，会自己精神分裂地接着编造 `user: ... assistant: ...` 直到撞碎 `max_new_tokens`！

### 3. 陷阱三：流式输出中文时的 `` 乱码

在使用 Byte-level BPE 做流式对话（第 15 章）时，如果模型对某个生僻汉字还没合并成单 Token，而是分 3 步吐出 3 个 UTF-8 字节——你在第 1 步直接 `decode([byte1])` 会打印出一个刺眼的替换符 ``（`\ufffd`）！

我们的流式解码器 `_stream_decoded` 用了一个极优雅的 4 行缓冲技巧：不断累积已生成的 ID 全量解码，如果解码结果以 `\ufffd` 结尾，说明多字节 UTF-8 还没凑齐，**先憋着不吐，等下一两个字节到齐凑出完整汉字再增量输出**！

---

## 2.5 本章动手挑战与思考题

1. **实测压缩率**：用我们在第 1 章训好的 16K 分词器分别编码一句中文和一句英文，算一算平均每个汉字占多少个 Token、每个英文单词占多少个 Token？
   ```bash
   uv run python -c "
   from wang_llm.tokenizer import WangTokenizer
   tok = WangTokenizer.from_file('data/tokenizer')
   for s in ['大语言模型通过预测下一个词来学习世界知识。', 'Large language models learn world knowledge by predicting the next token.']:
       ids = tok.encode(s)
       print(f'len_chars={len(s):2d} | len_tokens={len(ids):2d} | ratio={len(s)/len(ids):.2f} chars/tok')
   "
   ```
2. **思考题**：如果一段 SFT 对话被 `max_length=256` 截断，恰好全部 256 个 Token 都落在了超长的 `user` 提问里，导致 `labels` 全是 `-100`，直接送进 `F.cross_entropy` 会发生什么？

??? tip "参考答案与思路提示"
    1. 在 16K 双语小词表上，中文常见词压缩率约 `1.1–1.5 汉字/Token`，英文约 `3.5–4.5 字符/Token`；当你把词表放大到 `32K–64K` 并在更大中文语料上训练后，中文压缩率会提升到 `1.6–2.0 汉字/Token`，相当于免费扩大了上下文窗口！
    2. 当一个 Batch 中所有目标位置都是 `ignore_index=-100` 时，`F.cross_entropy` 的有效分母为 `0`，会直接返回 **`NaN`** 并瞬间炸毁整次训练！因此我们在第 12 章的 `SFTDataset` 初始化时会严格过滤：`if any(t != -100 for t in labels[1:]):` 才保留该样本。
