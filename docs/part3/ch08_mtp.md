# 第 8 章：多 Token 预测（MTP）

> **本章配套源码**：[src/wang_llm/model/transformer.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/transformer.py)（`MTPModule`）

---

## 引子：只看下一步的棋手，下不过提前想三步的棋手

标准语言模型训练（Next-Token Prediction）有一个很像“近视眼下象棋”的特点：站在位置 $t$，它这辈子只被考核一件事——**猜紧挨着的下一个词 $x_{t+1}$**。

可真实写文章、写代码时，人类大脑从来不是“蹦一个字想一个字”。当你写下 `for i in` 的瞬间，你的大脑其实已经提前规划好了后面连续好几个词：`range(len(items)):`！如果训练目标逼着模型在每个位置不仅要猜对 $x_{t+1}$，还要把主干隐状态提前整理得足够有前瞻性，好让后面的轻量模块能顺藤摸瓜猜出 $x_{t+2}$ 甚至 $x_{t+3}$——这就相当于**在不花一分钱多买训练语料的前提下，凭空给主干网络加上了一套更密集、更有远见的监督信号！**

这就是 **MTP（Multi-Token Prediction，多 Token 预测）**。

---

## 8.1 从“各自乱猜”到“顺序级联因果链”

早期的多 Token 预测做法比较粗暴：在主干顶层并排挂 $D$ 个彼此独立的线性头，头 1 猜 $x_{t+1}$，头 2 猜 $x_{t+2}$。但这种“并行盲猜”有个致命缺陷——猜 $x_{t+2}$ 的时候压根不知道刚才 $x_{t+1}$ 到底选了哪个词！好比猜“我今天吃了___，觉得很___”，如果前面选的是“辣椒”，后面大概率是“辣”；如果选的是“冰淇淋”，后面大概率是“冰”。不告知 $x_{t+1}$，强行让头 2 直接猜 $x_{t+2}$ 只会糊成一锅粥。

现代 **顺序级联式 MTP** 极其聪明地把因果链原封不动地保留了下来：

```mermaid
flowchart LR
    subgraph Main["主干主路 (深度 0)"]
        H0["主干隐状态 h_t^(0)"] --> LM0["共享 RMSNorm + lm_head"]
        LM0 --> P1["预测 x_{t+1}<br/>(Main Loss)"]
    end

    subgraph MTP1["MTP 模块 (深度 k=1)"]
        H0 --> N1["RMSNorm(h_t^(0))"]
        E1["RMSNorm(Emb(x_{t+1}))<br/>注入真实下一词嵌入!"] --> Cat["拼接 [2d] → Linear [d]"]
        N1 --> Cat
        Cat --> Blk["1 层轻量 TransformerBlock"]
        Blk --> H1["h_t^(1)"]
        H1 --> LM1["共享 RMSNorm + lm_head"]
        LM1 --> P2["预测 x_{t+2}<br/>(MTP Loss)"]
    end
```

看清楚深度 $k = 1$ 的模块到底干了三件什么事：

1. **拿真实下一步线索“接力”**：把主干位置 $t$ 的隐状态 $\mathbf{h}_t^{(0)}$，与真实第 $t+1$ 个词的嵌入 $\mathbf{e}_{t+1}$ 各自过一遍 RMSNorm，拼成 $2d$ 维向量，再用线性投影 $\mathbf{W}_{\text{proj}} \in \mathbb{R}^{d \times 2d}$ 压回 $d$ 维：
   $$\mathbf{u}_t^{(1)} = \mathbf{W}_{\text{proj}} \Big[ \text{RMSNorm}(\mathbf{h}_t^{(0)}) \;\|\; \text{RMSNorm}(\mathbf{e}_{t+1}) \Big]$$
2. **过 1 层 TransformerBlock 消化融合**：算出下一深度的隐状态 $\mathbf{h}_t^{(1)}$。
3. **复用主干的 `norm` 和 `lm_head` 预测 $x_{t+2}$**：不新开庞大词表头，几乎不额外增加参数，然后把平均 MTP 损失以权重 $\lambda$（默认 `0.3`）加进总损失：
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{main}} + \frac{\lambda}{D - 1} \sum_{k=1}^{D-1} \mathcal{L}_{\text{MTP}}^{(k)}$$

---

## 8.2 手算索引对齐：消灭 MTP 最臭名昭著的 Off-by-One Bug

写 MTP 代码时，90% 的人第一次都会在切片索引上栽跟头（错位 1 格直接把答案泄给模型，Loss 瞬间降到 `0.001` 以为自己发明了 AGI！）。

我们拿一条长度 $T = 6$ 的迷你序列 `[A, B, C, D, E, F]`（下标 `0, 1, 2, 3, 4, 5`）把每一步对齐表死死钉在纸上：

- **主干（$k=0$）**：
  - `logits[:, :-1]`（位置 `0..4`）分别预测 `labels[:, 1:]`（`[B, C, D, E, F]`），共 5 个预测。
- **MTP 深度 $k = 1$**（`cur_len = T - 1 = 5`）：
  - `h_slice = h^(0)[:, 0:5]`（对应已读 `[A], [A,B], [A..C], [A..D], [A..E]`）
  - `next_emb = emb[:, 1:6]`（注入 `[B, C, D, E, F]`）
  - 融合后第 `0` 位已经看到了 `A` 和 `B`，所以它应该预测 **`C`**（下标 `2`）！
  - 第 `3` 位看到了 `A..D` 和 `E`，所以它应该预测 **`F`**（下标 `5`）！
  - 第 `4` 位看到了 `A..E` 和 `F`，后面已经没词可猜了，所以取 `logits_1[:, :-1]`（长度 4），精准对齐目标 `labels[:, 2:6]`（`[C, D, E, F]`）！

推广到任意深度 $k \ge 1$，规律无比工整：
- 有效切片长度：`cur_len = q_len - k`
- 输入拼接：`prev_h[:, :cur_len]` 与 `tok_embeds[:, k : k + cur_len]`
- 预测与标签：`logits_k[:, :-1]` 对齐 `labels[:, k + 1 : k + cur_len]`！

### 别忘了跨文档 Packing 时的额外防护！

如果你同时开启了第 3 章的 `doc_ids` 文档隔离，假设序列 `[A, B, <EOS>, C, D, E]` 里 `doc_ids = [0, 0, 0, 1, 1, 1]`。在 $k=1$ 时，位置 `1`（属于文档 0）的 $k+1$ 步目标恰好跨界落在了下标 `3`（文档 1 的 `C`）！必须用一行布尔判断把它干净屏蔽：

```python
target_k = labels[:, k + 1 : k + cur_len].contiguous()
if doc_ids is not None:
    same_doc_k = doc_ids[:, : cur_len - 1] == doc_ids[:, k + 1 : k + cur_len]
    target_k = torch.where(same_doc_k, target_k, torch.full_like(target_k, -100))
```

---

## 8.3 买一送二的隐藏红利：推理零开销 & 投机解码

MTP 在工程上最让人欲罢不能的地方在于“**训练时白赚质量，推理时任君选择**”：

1. **零开销模式（默认）**：上线推理时直接把 `mtp_modules` 丢掉！主干模型本身已经因为训练期的多步前瞻梯度变得更聪明，推理延迟和显存**一分钱都没多花**。
2. **投机解码加速模式（Speculative Decoding）**：也可以把 `mtp_modules` 留下来当免费的“草稿员”——主干吐出 $x_{t+1}$ 后，顺手把 $(h_t, \text{emb}(x_{t+1}))$ 塞进 1 层 `MTPModule` 一瞬间猜出草稿 $x_{t+2}$，下一步主干一次前向并行验证两个词，验收通过就等于**一次前向吐出 2 个 Token**，解码速度直接翻倍且数学上 100% 无损！

---

## 8.4 本章动手挑战与思考题

1. **观察 MTP 训练信号**：打开 [configs/model/nano_2026.yaml](https://github.com/bigjar/wang-llm/blob/main/configs/model/nano_2026.yaml)，里面已经配置了 `mtp_num_predict: 2`。试着跑 30 步预训练，观察终端日志里同时打印出的 `train/loss` 和 `train/mtp_loss`——猜猜谁的数值更大？
2. **思考题**：为什么 `MTPModule` 内部复用主干的 `self.lm_head`，而不是给每个 MTP 深度新开一个独立的 `[d, V]` 输出头？

??? tip "参考答案与思路提示"
    1. `train/mtp_loss` 略高于主任务的单步交叉熵（因为往前猜更远的词天然不确定性略大），并且随着训练推进同步平稳下降；`train/loss = main_loss + 0.3 * mtp_loss`。
    2. 词表输出头 `[d, V]` 在大词表下非常吃参数（比如 64K 词表 × 1536 维 ≈ 1 亿参数）。共享 `lm_head` 不仅零额外词表参数，更强迫 MTP 隐空间与主干隐空间严格对齐在同一个语义坐标系里！

---

下一章，我们将迎来全书架构部分最硬核也最令人拍案叫绝的一章——亲手拆解并实现突破深层残差、静态记忆与超长上下文三大物理高墙的三把利剑：[第 9 章：残差、记忆与稀疏注意力进阶——mHC、Engram 与动态稀疏注意力](ch09_advanced_arch.md)。
