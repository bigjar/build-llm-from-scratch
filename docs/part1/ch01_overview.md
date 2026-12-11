# 第 1 章：大语言模型全景与最小可运行闭环

> **本章配套源码**：[wang-llm](https://github.com/bigjar/wang-llm) · [configs/model/nano.yaml](https://github.com/bigjar/wang-llm/blob/main/configs/model/nano.yaml) · [scripts/download_data.py](https://github.com/bigjar/wang-llm/blob/main/scripts/download_data.py)

---

## 引子：150 秒里发生的“奇迹”

想象一下这个画面：你刚刚在自己的笔记本电脑上敲下几行 Python，用 `torch.randn` 生成了 **2,530 万个毫无意义的随机小数**。把这团数字堆成 6 层 Transformer，然后客气地问它一句：

> `Once upon a time, there was a little ...`

此时它的回答大概是一串电子胡话：`杽;;_9aQ 科技//??`——因为它此刻连“英文字母后面通常跟着什么”都不知道，对 16,384 个词表里的每个词几乎一视同仁。

接着，你喂给它仅仅 12 MB 的中英开源语料，让它在本机 Apple Silicon GPU 上闷头学了 **2 分 30 秒**。再次抛出同一个开头，它突然以每秒 147 个 Token 的速度吐出了这样一段话：

> *Once upon a time, there was a little girl named Tom. One day, Spot saw a big dog. He wanted to play with his house. They were happy and had lots of fun. The bird said, "No, I want to go together. It's mom is sorry. I'm very sad." Tim wanted to share her room for him.*

虽然逻辑还像三岁小孩讲睡前故事（小女孩居然叫 Tom，小鸟还会说话），但它**从零学会了英文语法、标点引号、故事节奏和角色互动**——没有借用任何一行外部预训练权重，每一个参数都是你亲手从随机数炼出来的！

这 150 秒里到底发生了什么？为什么同样的底层原理，放大 1,000 倍数据与算力后，就能写代码、做奥数、分析财报？

本章我们不急着一头扎进矩阵推导，而是先做三件最能建立全局手感的事：

1. **走一遍大模型炼丹厂的四个核心车间**，搞懂 Pre-training、SFT、DPO、GRPO 各自到底在干什么；
2. **用小学四则运算算清三笔硬账**（参数账、显存账、算力时间账），从此对“25M / 125M / 1.5B / 千亿模型”心里有底；
3. **亲手在本机跑通一次完整的最小闭环**，并像老司机一样逐行读懂真实的训练日志。

---

## 1.1 一个大语言模型的“四段成长史”

把一个大语言模型想象成一名刚出生、最终要成为全能工程师的学徒，它的成长正好经历四个风格迥异的阶段：

```mermaid
flowchart TD
    Raw["原始多源语料<br/>网页 / 百科 / 教材 / 代码"] --> Tok["0. 识字：Tokenizer<br/>把字符串切成整数 ID 序列"]
    Tok --> PT["1. 十年寒窗刷图书馆：Pre-training<br/>海量无监督预测下一个词 → 获得知识与语言能力"]
    PT --> SFT["2. 岗前话术培训：SFT<br/>多轮对话示范 + 精确 Loss Mask → 学会按指令回答并适时闭嘴"]
    SFT --> DPO["3. 品味与审美校准：DPO<br/>成对好坏回答对比 → 变得更有帮助、更克制、少胡说"]
    DPO --> GRPO["4. 奥赛刷题集训：GRPO / RLVR<br/>可验证奖励在线探索 → 自主涌现长思维链推理能力"]
    GRPO --> Serve["5. 持证上岗：KV-Cache 推理与部署<br/>流式对话 / OpenAI API / 导出开源生态"]
```

### 阶段一：预训练（Pre-training）——靠“猜下一个词”压缩人类知识

预训练吞掉了整个项目 **95% 以上**的算力，但它的训练目标简单到令人难以置信——**Next-Token Prediction（预测下一个词）**。

给模型看一串长度为 $T$ 的文本 Token $(x_1, x_2, \dots, x_T)$，要求它在每个位置 $t$ 根据已经看过的前文 $x_{<t}$，给出词表中 $V$ 个候选词的概率分布，并最大化真实下一个词 $x_t$ 的对数概率：

$$\mathcal{L}_{\text{PT}}(\theta) = -\frac{1}{T} \sum_{t=1}^{T} \log P_\theta(x_t \mid x_1, x_2, \dots, x_{t-1})$$

很多人第一次看到这个公式会疑惑：“**光靠做文字接龙，怎么可能产生智能？**”

仔细想想一个真实填空题就豁然开朗了：

- 想猜对“*爱因斯坦于 1879 年出生在德国的* `____`”，模型必须把历史事实压缩进权重；
- 想猜对“*小明有 15 个苹果，给了小红 7 个，又买了 4 个，现在他有* `____`”，模型必须在内部隐状态里学会做减法和加法；
- 想猜对一段 Python 函数里 `return` 后面的变量名，模型必须追踪跨越多行的作用域与数据流。

为了把几十亿甚至几万亿次“猜下一个词”的平均误差压到最低，神经网络被迫在内部构建出语法树、世界知识图谱和抽象推理回路。**预测下一个词只是表象，压缩世界规律才是实质。**

### 阶段二：监督微调（SFT）——把“续写狂魔”驯化成助手

预训练刚结束的基座模型（Base Model）虽然满腹经纶，但你拿它当聊天机器人，效果会非常离谱。比如你输入：

> `请告诉我中国的首都是哪里？`

基座模型很可能会接着补全：

> `请告诉我日本的首都是哪里？请告诉我法国的首都是哪里？答案：1. 北京 2. 东京 3. 巴黎`

它没坏！在它读过的互联网语料里，问句后面经常跟着一整套地理选择题。它不知道自己是“助手”，也不知道该在回答完“北京”后立刻停下来。

**SFT（Supervised Fine-Tuning）**用高质量的多轮对话语料做“岗前培训”：用特殊标记 `<|im_start|>user`、`<|im_start|>assistant`、`<|im_end|>` 明确划清角色边界，并且通过 **Loss Mask** 规定——**只对助手回复的内容和结尾停止符计算梯度**，用户的提问一概不算分（第 12 章详拆）。只需要预训练千分之一级别的算力，就能把基座沉睡的知识“唤醒”成听话的对话助手。

### 阶段三：人类偏好对齐（DPO）——教会它“好回答”的审美

SFT 之后的模型已经能正常对话了，但在面对开放性问题时，两个语法都完美、事实也没错的回答，在人类眼里体验可能天差地别——一个敷衍敷衍就结束，另一个条理清晰、直击要害。

**DPO（Direct Preference Optimization）**直接给模型看成对的 `(好回答 chosen, 差回答 rejected)`，通过拉大好回答相对差回答的对数概率差距（同时用冻结的参考模型防止它跑偏说胡话），以极低的工程复杂度完成偏好对齐（第 13 章详拆）。

### 阶段四：可验证奖励强化学习（GRPO / RLVR）——突破人类示范上限

SFT 和 DPO 再强，本质上还是“照着标准答案抄作业”。到了数学证明、算法竞赛、复杂编程这类难题上，人类写不出足够多高质量的思考过程。

**GRPO / RLVR** 换了种思路：只要一道题有**程序可自动判对错的标准答案**（比如数学题最终算出的数字、代码能否跑通单元测试），就让模型针对同一道题一口气尝试生成 $G$ 条不同的思考路径（放在 `<|think|>...</|think|>` 里）。算对了给高分奖励，算错了给负优势惩罚——模型在成千上万次试错中，会自己摸索出“分步拆解、自我验算、发现不对马上回头”的深度推理习惯（第 14 章详拆）。

---

## 1.2 动手前先算三笔硬账：参数、显存与时间

在真正写代码之前，一名合格的 LLM 工程师必须会做“餐巾纸估算”（Back-of-the-Envelope Estimation）。算清楚这三笔账，你就再也不会被“1.5B”、“70B”、“1T”这些数字唬住，也不会莫名其妙把显存撑爆。

### 第一笔账：一个 25M 模型的参数到底藏在哪？

打开我们仓库里的 [configs/model/nano.yaml](https://github.com/bigjar/wang-llm/blob/main/configs/model/nano.yaml)，它只有寥寥十几行数字：

```yaml
name: wang-llm-nano
vocab_size: 16384           # 词表大小 V：能认识 16,384 个子词/字节
hidden_size: 512            # 隐状态宽度 d：每个 Token 用 512 维向量表示
intermediate_size: 1408     # SwiGLU 中间层宽度（约为 8/3 * 512 并对齐 64）
num_hidden_layers: 6        # 堆叠 6 层 TransformerBlock
num_attention_heads: 8      # Query 头数 H_q = 8（每头维度 head_dim = 512/8 = 64）
num_key_value_heads: 2      # Key/Value 头数 H_kv = 2（GQA 4:1 共享，省 75% KV-Cache）
max_position_embeddings: 1024
tie_word_embeddings: true   # 词嵌入与输出层共享权重，立省 839 万参数！
```

让我们拿计算器逐项核对它的精确参数量（记住现代架构的线性层都不带 `bias`）：

1. **词嵌入层（`tok_embeddings`）**：$V \times d = 16384 \times 512 = 8,388,608$。因为开启了权重共享，输出头 `lm_head` 不占额外参数（$0$）。
2. **单层 GQA 注意力（4 个投影矩阵）**：
   - `q_proj`：$512 \times 512 = 262,144$
   - `k_proj`：$512 \times (2 \times 64) = 65,536$
   - `v_proj`：$512 \times (2 \times 64) = 65,536$
   - `o_proj`：$512 \times 512 = 262,144$
   - 合计：$655,360$
3. **单层 SwiGLU 前馈网络（3 个投影矩阵）**：
   - `gate_proj` + `up_proj` + `down_proj` = $3 \times 512 \times 1408 = 2,162,688$
4. **单层两个 RMSNorm**：$2 \times 512 = 1,024$
5. **汇总 6 层 + 最终 RMSNorm**：
   $$8,388,608 + 6 \times (655,360 + 2,162,688 + 1,024) + 512 = \mathbf{25,301,504} \approx \mathbf{25.30\text{M}}$$

你可以立刻在终端验证：`WangLLMForCausalLM.from_config_yaml("configs/model/nano.yaml").num_parameters()` 输出的数字**分毫不差就是 `25,301,504`**！这就是“透明框架”带来的掌控感——每一个参数从哪来、占多少，你全都知道。

### 第二笔账：为什么 3GB 的 1.5B 模型，在 16GB 电脑上居然训不动？

这是几乎所有新手踩过的第一个大坑：“1.5B 参数用半精度（2 字节）存也就 **3 GB** 呀，我的 16GB MacBook 或 24GB 显卡怎么一跑训练就 OOM（显存溢出）了？”

把模型想象成一家餐厅，**推理（Inference）**只是把菜谱摆在桌上照着炒菜（只需 3 GB 权重 + 一点 KV-Cache），而**训练（Training）**等于一边炒菜、一边给每道菜写改进批注、还要翻看过去一百次的改进历史！

在标准的 `bf16` 混合精度 + `AdamW` 训练下，**每 1 个参数都要在显存里占 16–18 字节的静态车位**：

| 显存里的“住户” | 为什么需要它？ | 精度 | 每参数字节 | 1.5B 模型占用 |
| :--- | :--- | :--- | :--- | :--- |
| **工作权重** | 前向/反向高速矩阵乘法用 | `bf16` | 2 B | 3.0 GB |
| **梯度** | 反向传播算出的参数更新方向 | `bf16` / `fp32` | 2–4 B | 3.0–6.0 GB |
| **主权重（Master）** | 防止极小学习率更新在 `bf16` 下被舍入吞掉 | `fp32` | 4 B | 6.0 GB |
| **AdamW 一阶矩 $m$** | 记录历史梯度的指数移动平均（动量） | `fp32` | 4 B | 6.0 GB |
| **AdamW 二阶矩 $v$** | 记录历史梯度平方的移动平均（自适应步长） | `fp32` | 4 B | 6.0 GB |
| **静态状态总计** | **还没算数据批次的中间激活值！** | — | **16–18 B** | **24–27 GB** |

再叠加上前向传播为了反向求导而缓存的**中间激活值（Activations，通常再吃 3–10 GB）**，训一个 1.5B 模型至少需要 **28–32 GB** 显存起步。这就是为什么 16GB 笔记本上跑 25M–100M 游刃有余，而 1.5B 全量从零预训练则需要上云端多卡 GPU（用第 11 章的 FSDP 把 27 GB 状态切分到多张卡上）。

### 第三笔账：训练要跑多久？记住万能公式 $C \approx 6ND$

想知道给一个 $N$ 参数模型喂 $D$ 个 Token 需要多少浮点运算量（FLOPs），记住这个大语言模型界最著名的近似公式：

$$C \approx 6 N D$$

这个系数 `6` 一点都不神秘，掰手指就能算出来：
- **前向传播（$2ND$）**：每个 Token 经过每个权重参数时，做 1 次乘法 + 1 次加法 = $2$ 次浮点运算；
- **反向传播（$4ND$）**：根据链式法则，每一层线性变换 $Y = XW$ 求梯度需要做两次同等规模的矩阵乘——一次算对输入激活的梯度 $\nabla X = \nabla Y \cdot W^\top$（$2ND$），一次算对权重的梯度 $\nabla W = X^\top \cdot \nabla Y$（$2ND$）；
- 两者相加正好是 $2ND + 4ND = 6ND$！（如果开启 Gradient Checkpointing 省显存，反向前多算一遍前向，系数变成 $8ND$。）

拿两笔真账感受一下量级：

- **本地演练（`nano` 25M，训 1.64M tokens）**：$C \approx 6 \times 2.5 \times 10^7 \times 1.64 \times 10^6 \approx 2.46 \times 10^{14}$ FLOPs。在 Apple M2 Pro 的 MPS 上，**2 分 30 秒**搞定！
- **严肃 1.5B（按 Chinchilla 下限 $D = 20N = 30\text{B}$ tokens）**：$C \approx 6 \times 1.5 \times 10^9 \times 3 \times 10^{10} = 2.7 \times 10^{20}$ FLOPs。一张 A100 80GB 的 `bf16` 峰值算力是 $312\text{ TFLOPS}$，按实际 40% 有效利用率（MFU）算约 $1.25 \times 10^{14}\text{ FLOP/s}$：
  - **1× A100 80GB**：$\frac{2.7 \times 10^{20}}{1.25 \times 10^{14}} \approx 2.16 \times 10^6\text{ 秒} \approx \mathbf{25\text{ 天}}$
  - **8× A100 80GB**：约 **3 天**
  - **8× H100 80GB**：约 **1 天**

| 预设档位 | 参数量 | 建议预训练数据量 | 推荐硬件 | 适合定位 |
| :--- | :--- | :--- | :--- | :--- |
| **`nano`** | ~25M | 2M–500M tokens | Mac Apple Silicon (16GB) / CPU | 几分钟验证全流程、魔改架构 |
| **`small`** | ~125M | 3B–10B tokens | 单张 RTX 4090 (24GB) | 个人百元预算训出流畅对话小模型 |
| **`medium`** | ~500M | 15B–30B tokens | 单张 A100 或 4×4090 | 具备实用问答与摘要能力 |
| **`1.5b`** | ~1.51B | 30B–100B+ tokens | 8×A100 / 8×H100 (FSDP) | 工业级多卡分布式实战 |

---

## 1.3 走进 `wang-llm`：没有神秘代码的全栈骨架

很多开源框架动辄几万行抽象类，光找“前向传播在哪一行”就要跳十几个文件。在 [bigjar/wang-llm](https://github.com/bigjar/wang-llm) 中，我们坚持**扁平、直白、每个文件只干一件事**：

```text
wang-llm/
├── configs/
│   ├── model/         # 模型蓝图：nano / nano_v4 / small / medium / 1b / 1.5b
│   └── train/         # 训练配方：pretrain / sft / dpo / grpo / demo_mps_*
├── src/wang_llm/
│   ├── tokenizer/     # 第 2 章：Byte-level BPE 训练与 ChatML 精确 Mask
│   ├── data/          # 第 3、12、13 章：下载器、流式多 Shard、SFT/DPO 数据集
│   ├── model/         # 第 4–9 章：RMSNorm / RoPE / GQA / QK-Norm / MoE / MTP / mHC / Engram / DSA / KVCache
│   ├── training/      # 第 10、11、14 章：Muon / WSD / DDP / FSDP / Trainer / DPO / GRPO / Checkpoint
│   ├── inference/     # 第 15 章：KV-Cache 流式生成、CLI 对话与 OpenAI 兼容 API
│   └── eval/          # 第 15 章：PPL 评测与 HuggingFace (Llama/Qwen3) 无损导出
├── scripts/           # 10 个一键命令行入口
└── tests/             # 30 项秒级自动化单测（本书附录 A 详讲）
```

整套框架的所有核心源码加起来只有 20 多个短小精悍的模块——你在本书后面读到的每一章，都能在上面精准对号入座。

---

## 1.4 动手实验：10 分钟点亮你的第一个大模型

纸上得来终觉浅，现在就打开终端，亲手把全流程跑一遍！下面所有命令在 Mac Apple Silicon（MPS）、Linux NVIDIA GPU 乃至纯 CPU 上都能直接运行。

### Step 1：拉取代码与安装依赖

```bash
git clone https://github.com/bigjar/wang-llm.git
cd wang-llm
uv sync --extra dev
uv run pytest    # 先跑 30 项单测，3-4 秒全绿说明环境彻底就绪！
```

### Step 2：流式下载 17 MB 开源中英小语料

不需要傻等下载几个 GB 的全量文件，`scripts/download_data.py` 会通过 HTTP Range 从多个均匀偏移位置流式截取 MiniMind 中文语料与 TinyStories 英文故事（国内环境可加上 `--hf-endpoint https://hf-mirror.com`）：

```bash
uv run python scripts/download_data.py \
  --zh-pretrain-mb 8 --en-pretrain-mb 4 --sft-mb 4 --dpo-mb 1
```

### Step 3：训练 16K 双语分词器并打包二进制分片

```bash
uv run python scripts/train_tokenizer.py \
  --input data/raw/pretrain_bilingual.jsonl \
  --output-dir data/tokenizer \
  --vocab-size 16384

uv run python scripts/prepare_data.py \
  --input data/raw/pretrain_bilingual.jsonl \
  --tokenizer data/tokenizer \
  --output-dir data/processed \
  --val-ratio 0.05
```

短短 5 秒钟后，你会得到 `data/processed/train.bin`（约 **257 万 Tokens**）和 `val.bin`（约 **12.8 万 Tokens**）。

### Step 4：启动预训练 → SFT → DPO 三连击

```bash
# 1. 从零预训练（400 步，Apple M2 Pro 约 2m30s）
uv run python scripts/pretrain.py \
  --model-config configs/model/nano.yaml \
  --train-config configs/train/demo_mps_pretrain.yaml

# 2. 监督微调 SFT（150 步，约 35s）
uv run python scripts/sft.py --train-config configs/train/demo_mps_sft.yaml

# 3. 偏好对齐 DPO（30 步，约 18s）
uv run python scripts/dpo.py --train-config configs/train/demo_mps_dpo.yaml
```

### Step 5：像老司机一样读懂你的训练日志

下面是在 Apple M2 Pro (16GB) 上跑出的**真实终端日志**——别只扫一眼数字，每一行都藏着极其关键的健康密码：

```text
Starting PRETRAIN | model=wang-llm-nano (25.30M params) | device=mps | dtype=torch.float32
[pretrain] step      1 | train/loss=9.7829 | train/lr=3.33e-05 | train/grad_norm=5.7072 | perf/tok/s=2157.6
[pretrain] step     25 | train/loss=7.5902 | train/lr=8.33e-04 | train/grad_norm=5.0810 | perf/tok/s=12767.9
[eval]     step    100 | val/loss=6.5449   | val/ppl=695.7203
[eval]     step    200 | val/loss=5.9905   | val/ppl=399.6161
[eval]     step    300 | val/loss=5.6935   | val/ppl=296.9307
[eval]     step    400 | val/loss=5.5772   | val/ppl=264.3367
```

学会看懂这 **4 个黄金诊断信号**，你就已经超越了 80% 的初学者：

1. **为什么第 1 步 Loss 是 `9.7829`？**  
   刚随机初始化时，模型对词表里 16,384 个词的预测概率都接近均匀分布 $1/16384$，理论初始交叉熵应该是：
   $$-\ln\!\left(\frac{1}{16384}\right) = \ln(16384) \approx \mathbf{9.704}$$
   实测 `9.7829` 与理论值完美吻合！**牢记这个口诀**：以后不管训多大的模型，如果第 1 步 Loss 远偏离 $\ln(V)$（比如变成 `2.1` 或 `45.0`），立刻按 `Ctrl+C`——一定是初始化尺度、标签位移或词表大小写错了！
2. **为什么第 1 步吞吐才 `2,157 tok/s`，第 25 步就飙到 `12,767 tok/s`？**  
   第一步包含了 GPU / MPS 算子首次编译与显存池分配的冷启动开销；从第二步起进入稳态，吞吐直接翻 6 倍。
3. **`grad_norm` 从 `5.7` 平稳降到 `0.65–0.79`**：  
   说明模型迅速学会了最显而易见的词频分布，随后进入温和、健康的语义学习阶段，没有梯度爆炸或震荡。
4. **DPO 阶段第 1 步为什么恰好是 `train/loss = 0.6931`？**  
   因为初始化时策略模型和参考模型一模一样，好坏回答的对数概率差为 $0$，代入 DPO 公式正好是 $-\log \sigma(0) = \ln 2 \approx \mathbf{0.6931}$！跑完 30 步后 `train/loss` 降到 `0.6356`，验证集 `reward_margin` 转为正值 `+0.0388`，说明偏好对齐真实生效了。

### Step 6：和你的模型聊两句

```bash
uv run python scripts/chat.py \
  --checkpoint checkpoints/demo_dpo/latest.pt \
  --tokenizer data/tokenizer \
  --mode cli
```

此时你会观察到一个非常有意思的现象：仅仅训了 2.5 分钟（164 万 Tokens），模型的英文 TinyStories 续写已经非常连贯，而中文对话虽然学会了 Markdown 列表排版和 `<|im_end|>` 正确停止，内容却还比较跳脱。原因很简单——**儿童故事的词汇和句式高度集中，几百万 Token 就能初见成效；而开放域中文百科与问答的知识面宽出两个数量级**，需要把语料放大到几百 MB、步数拉长到数千至数万步才能真正流利对答。

---

## 1.5 本章动手挑战与思考题

别光看，动手改两行配置试试看，直觉会瞬间拉满：

1. **实验一（权重共享的威力）**：把 `configs/model/nano.yaml` 里的 `tie_word_embeddings` 临时改成 `false`，重新计算参数量。模型暴涨了多少参数？为什么小模型尤其喜欢开启权重共享？
2. **实验二（亲眼目睹训练发散）**：把 `demo_mps_pretrain.yaml` 的 `learning_rate` 暴力调大 20 倍（改成 `2.0e-2`），跑 50 步观察 `train/grad_norm` 和 `train/loss` 的变化曲线——记下“Loss 爆炸”长什么样，以后真遇到就能一眼认出。
3. **思考题**：如果把词表大小从 `16,384` 扩大到 `65,536`，第 1 步预训练的理论初始 Loss 应该是多少？

??? tip "参考答案与思路提示"
    1. 取消权重共享后，输出头 `lm_head` 需独立保存一套 $16384 \times 512 = 8,388,608$（约 8.39M）参数，模型总参数会从 25.30M 直接暴涨到 **33.69M**（暴涨 33%，却没增加任何一层推理深度）。
    2. 过大的学习率会让 `grad_norm` 剧烈抖动飙升，Loss 先停滞在 `~7–8` 甚至猛然抬头或变成 `NaN`；这也是第 6 章引入 **QK-Norm**、第 10 章引入 **Warmup + 梯度裁剪** 的直接动机。
    3. 理论初始 Loss 为 $\ln(65536) \approx \mathbf{11.0904}$。

---

现在，全貌已经了然于胸。从 [第 2 章：分词器从零实现——Byte-level BPE 与对话协议](ch02_tokenizer.md) 开始，我们将逐一拆开引擎盖里的每一颗核心齿轮。
