# 第 3 章：预训练数据工程——清洗、流式分片与跨文档隔离

> **本章配套源码**：[src/wang_llm/data/preprocess.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/data/preprocess.py) · [src/wang_llm/data/pretrain_dataset.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/data/pretrain_dataset.py) · [src/wang_llm/data/download.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/data/download.py)

---

## 引子：别让价值百万的 GPU 傻等硬盘读 JSON

刚入行的新手写预训练 `DataLoader`，最自然的第一反应往往是：

> “我把原始 `.jsonl` 文件打开，每次 `__getitem__` 读一行文本，现场调 `tokenizer.encode()`，凑够长度喂给 GPU 不就行了吗？”

如果你真的这么干，很快就会收获一份惨不忍睹的监控画面：**GPU 利用率在 5% 和 100% 之间反复横跳，CPU 风扇狂转，80% 的时间显卡都在空转等数据！** 更致命的是，当语料从 10 MB 涨到 100 GB（300 亿 Tokens）时，Python `list` 光是把所有行读进内存就会直接把 128 GB 内存条干穿。

大语言模型的数据管线不是“配角”，而是决定训练吞吐与最终智商上限的**大动脉**。本章我们亲手解决三个工程硬骨头：

1. **零拷贝二进制存储（Memmap）+ 流式多 Shard**：让 100 GB 语料只占几 MB 内存，GPU 永远吃得饱；
2. **多源配比混合（Data Mixture）**：灵活控制网页、百科、代码、英文语料的黄金比例；
3. **跨文档边界隔离（Document-Boundary Isolation）**：彻底消灭“不同文章拼在同一窗口里互相串戏”的隐蔽污染。

---

## 3.1 从 JSONL 到零拷贝 `np.memmap`：把磁盘变成超大数组

### 第一步：离线清洗与去重（Garbage In, Garbage Out）

预训练语料里充满各种噪音——空白行、两三个字的残句、爬虫重复抓取的同一条网页广告。如果同一篇垃圾文章重复出现 500 次，模型就会把它背得滚瓜烂熟，既浪费算力又在推理时变成复读机。

在 [preprocess.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/data/preprocess.py) 中，每条文档进入分词前都先过三道安检：
1. 统一换行符（`\r\n` → `\n`）并去除首尾空白；
2. 过滤过短文本（`len(text) < min_chars`）；
3. 精确去重：对文本计算 20 字节的 `SHA-1` 摘要存入哈希集合（比直接存原文省 50 倍内存；在 TB 级工业语料上可进一步叠加 MinHash LSH 近似去重）。

### 第二步：文档级切分，严防“作弊式”验证集泄露

**千万不要先把所有文章拼成一个大文件，再切最后 5% 当验证集！** 如果一篇长教程前半段在 `train.bin`、后半段在 `val.bin`，或者同一网页的重复片段同时掉进两边，你的验证集 PPL 会虚低得非常好看，上线实测却一塌糊涂。

正确做法是在**文档粒度**做随机分流：整篇文章要么进训练集，要么进验证集，并在每篇文档末尾追加一个 `<|eos|>` Token。

### 第三步：为什么用 `uint16` 二进制 + `np.memmap`？

把分词后的整数 ID 直接按紧凑二进制落盘：
- 当词表大小 $V \le 65,535$ 时，每个 Token 只需 **`uint16`（2 字节）**；300 亿 Tokens 也只占 60 GB 磁盘空间（比 JSONL 文本小 5–8 倍）！
- 当词表 $> 65,535$（比如 128K 词表）时，自动切换为 `uint32`（4 字节），并把 `dtype`、`vocab_size`、`eos_token_id` 记在旁边的 `.meta.json` 里防止读错字节序。

训练时，用 `np.memmap(bin_path, dtype=dtype, mode="r")` 打开文件。`memmap` 的魔力在于**操作系统虚拟内存映射**——它压根不把 60 GB 文件读进物理内存，而是等你访问 `data[start : start + seq_len]` 时，由内核按 4KB 内存页精准零拷贝加载！

---

## 3.2 面向百亿 Token 的流式多 Shard 架构

单文件 `.bin` 在几十 MB 到几个 GB 时很顺手，但当你要预处理 50 GB 原始语料时，如果在 Python 里写 `train_tokens.extend(ids)` 攒成一个巨型列表再 `tofile()`，还没写完内存就 OOM 了。

我们在 [preprocess.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/data/preprocess.py) 中引入了 **流式分片写入器（`_StreamingShardWriter`）**——原理像给货车装集装箱：

```mermaid
flowchart LR
    Stream["原始文本流 (数十 GB)"] --> Buf["内存缓冲区<br/>(上限 shard_size_tokens)"]
    Buf -->|"攒满 1 亿 Tokens<br/>立刻落盘并清空"| S0["train_00000.bin (200MB)"]
    Buf --> S1["train_00001.bin (200MB)"]
    Buf --> SN["train_0000N.bin"]
    S0 & S1 & SN --> Manifest["train_manifest.json<br/>(全局索引清单)"]
```

- 无论语料是 1 GB 还是 1 TB，预处理程序的峰值内存始终锁定在 **1 个分片的大小**（例如每 1 亿 Tokens 落盘一次，仅占几百 MB 内存）！
- 读取端使用 [ShardedMemmapDataset](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/data/pretrain_dataset.py)：它同时兼容**单个 `.bin` 文件**、**`train_manifest.json` 清单**和**分片目录**。拿到全局样本下标 `idx` 后，通过 `bisect.bisect_right` 在 $O(\log K)$ 时间内定位到具体分片并零拷贝切片！

### 多源语料配比混合（`MemmapMixtureDataset`）

真实预训练绝不是只喂单一语料，而是像调鸡尾酒一样混合多路来源（比如 55% 通用网页 + 25% 代码 + 15% 教材百科 + 5% 数学）。

`MemmapMixtureDataset` 允许直接配置权重列表 `[(web_bin, 0.55), (code_bin, 0.25), (wiki_bin, 0.20)]`，按确定性随机种子生成索引映射，让你无需重新打包磁盘文件就能随时调整语料配比（在进入第 10 章的 **WSD 退火阶段** 切换高质量配比时极其方便！）。

---

## 3.3 跨文档边界隔离：别让两篇风马牛不相及的文章“串戏”

这是从“玩具框架”迈向“现代工业级框架”的分水岭之一。

假设你的预训练窗口是 `seq_len = 8`，而二进制流里依次躺着三篇短文章：
- 文档 0：*《红楼梦》片段* `[贾, 宝, 玉, <EOS>]`
- 文档 1：*Python 快速排序* `[def, sort, <EOS>]`
- 文档 2：*今日天气预报* `[今, ...]`

传统粗暴切片把它们原样塞进同一个序列 `[贾, 宝, 玉, <EOS>, def, sort, <EOS>, 今]`，然后直接丢给标准因果自注意力。仔细想想，此时发生了两件很荒谬的事：

1. **跨文档注意力污染**：模型读到 `sort` 时，不仅能看到 `def`，还能越过 `<EOS>` 看到前面八竿子打不着的“贾宝玉”！更糟的是，`def` 的 RoPE 位置编号是 `4` 而不是 `0`，模型被迫把一篇全新代码文件的第一行当成文章中间段落来理解。
2. **荒谬的跨界预测惩罚**：在位置 3（`<EOS>`），模型被要求预测位置 4（`def`）——可是上一篇《红楼梦》结束后，下一篇随机抽到什么文章根本不可预测！强迫模型去猜这个不可预测的边界，只会注入纯噪声梯度。

### 手算一遍我们的三步隔离方案

给这个 8-Token 窗口做一次“边界手术”，只需要 6 行 NumPy 代码：

```text
索引位置 t:   0      1      2       3        4       5       6        7
input_ids: [ 贾,    宝,    玉,   <EOS>,    def,   sort,  <EOS>,     今   ]
is_new:    [  0,     0,     0,      0,       1,      0,      0,       1   ]
doc_ids:   [  0,     0,     0,      0,       1,      1,      1,       2   ]
pos_ids:   [  0,     1,     2,      3,       0,      1,      2,       0   ]
labels:    [ 贾,    宝,    玉,   <EOS>,   -100,   sort,  <EOS>,    -100  ]
```

看这 4 行新生成的张量，每一处都严丝合缝：
- **`is_new`**：只要前一个 Token 是 `<EOS>`，当前位置就是新文档的起点；
- **`doc_ids = cumsum(is_new)`**：给每篇文档贴上专属门牌号（`0`, `1`, `2`）。第 6 章的注意力模块会把因果掩码和 `doc_ids[i] == doc_ids[j]` 做逻辑与，形成**块对角注意力矩阵**——`def` 和 `sort` 彻底看不见“贾宝玉”；
- **`pos_ids`**：每个新文档的 RoPE 位置从 `0` 重新起跑；
- **`labels`**：新文档的第一个词（索引 4 的 `def` 和索引 7 的 `今`）标为 `-100`，这样 `<EOS>` 位置不再背锅去预测下一篇随机文档的开头！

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

## 3.4 彩蛋：如何在不下载数 GB 文件的情况下拉取开源子集？

个人学习或快速做消融实验时，HuggingFace 上一个预训练 JSONL 动辄 1–10 GB，全量下载太费时间。

在 [src/wang_llm/data/download.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/data/download.py) 中，我们用了一个小巧的工程技巧：**多偏移 HTTP `Range` 分片采样**。通过向远端文件发送 `Range: bytes=start-end` 请求，直接从 1.2GB 文件的 4 个均匀位置各抽 2MB 切片，丢弃首尾可能截断的残行，再配合指数退避重试——十几秒就能拿到一份分布均匀、主题多样的中英双语微缩数据集！

---

## 3.5 本章动手挑战与思考题

1. **动手实验（多 Shard 切换）**：用 `--shard-size-tokens 500000` 重新打包第 1 章下载的语料，观察输出目录里生成了几个 `.bin` 文件和 `train_manifest.json`，然后直接把 `train_manifest.json` 传给 `scripts/pretrain.py --isolate-documents` 跑 20 步。
2. **思考题**：假设文档 0 只有 1 个 Token 紧跟 `<EOS>`（即 `[A, <EOS>, B, C]`），在开启 `isolate_documents=True` 后，整个序列里有哪些位置会被真正计入交叉熵损失？

??? tip "参考答案与思路提示"
    1. 约 257 万 Tokens 按每片 50 万切分，会生成 6 个分片（`train_00000.bin` 到 `train_00005.bin`）和 1 份 `train_manifest.json`，`ShardedMemmapDataset` 会自动无缝挂载所有分片。
    2. `labels` 为 `[A, <EOS>, -100, C]`。在模型内部位移 1 格后：`logits[0]`（输入 `A`）预测 `labels[1]`（`<EOS>`，有效！）；`logits[1]`（输入 `<EOS>`）预测 `labels[2]`（`-100`，被屏蔽！）；`logits[2]`（输入 `B`）预测 `labels[3]`（`C`，有效！）。文档边界切得干干净净。

---

数据流水线已经彻底打通，原始文本如今已经化作高速、零泄露的整数张量流。下一篇，我们将正式掀开神经网络的引擎盖——走进 [第 4 章：主干演进——Pre-Norm RMSNorm、SwiGLU 与残差初始化](../part2/ch04_backbone.md)！
