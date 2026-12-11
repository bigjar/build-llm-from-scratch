# 附录 B：从个人设备到多卡集群的算力估算与训练清单

看完 15 章原理，最常被问到的现实问题是：**“我手里只有一台笔记本 / 几百块云算力预算，到底该训多大的模型？真想上云训 1.5B 又该怎么配？”**

本附录给你一份直接能照抄落地的真实硬件、数据与成本参考账本。

---

## B.1 四档真实落地路线（从 0 元到严肃 1B+）

| 落地档位 | 选用模型配置 | 建议预训练数据量 | 推荐硬件 | 预估耗时 | 你能收获什么？ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. 零成本本地尝鲜** | `nano.yaml` (~25M)<br/>`nano_v4.yaml` (~33M) | 2M – 50M tokens | Mac Apple Silicon（16GB 统一内存 MPS） | 3 分钟 – 2 小时 | 彻底吃透全链路代码、魔改架构、看着 Loss 下降并跑通英文故事续写与对话格式 |
| **2. 个人最香性价比** | `small.yaml` (~125M) | 3B – 10B tokens | 单张 RTX 4090 (24GB，云租约 ¥1.5–2/时) | 1 – 3 天 | **百元级预算**，从随机权重炼出一个能流畅中英对话、懂常识的小模型！ |
| **3. 实用垂直小模型** | `medium.yaml` (~500M) | 15B – 30B tokens | 单张 A100 80GB 或 4×RTX 4090 | 2 – 5 天 | 具备扎实的指令遵循、文本摘要、简单代码或特定行业问答能力 |
| **4. 工业级 1B+ 实战** | `1.5b.yaml` (~1.51B) | 30B – 100B+ tokens | 8×A100 80GB / 8×H100（FSDP） | 1 – 3 天 | 完整掌握多卡 FSDP、流式百亿分片、Muon+WSD 退火与 GRPO 推理训练 |

!!! tip "给个人开发者的真心建议"
    如果你的目标是“花最少钱，亲眼见证自己从零训出一个真的能顺畅聊天的中文模型”，**强烈推荐档位 2（单张 RTX 4090 训 `small.yaml` 125M 模型，喂 5B–10B 高质量中英混合语料）**！不到一顿聚餐的显卡租金，就能体验到亲手把一团噪声养大的巨大成就感。

---

## B.2 云端 8 卡从零训 1.5B 一键核对清单

当你租好一台 8×A100 / 8×H100 节点，准备用 `wang-llm` 发起严肃的 1.5B 训练时，按下面 6 步逐项打勾即可零事故起飞：

- [ ] **1. 高速本地 NVMe 盘就位**  
  千万别把几十 GB 的 Memmap 分片放在慢速共享网盘（NFS / OSS 挂载）上，务必拷贝到节点本地 NVMe SSD，然后安装完整监控依赖：
  ```bash
  uv sync --extra logging --extra serve
  ```
- [ ] **2. 流式多 Shard 预处理（恒定低内存）**  
  30B tokens 对应约 60 GB `uint16` 二进制文件，必须开启 `--shard-size-tokens 100000000`（每 1 亿 tokens 一个 200MB 分片）：
  ```bash
  uv run python scripts/prepare_data.py \
    --input /nvme/data/raw_corpus/ \
    --tokenizer /nvme/data/tokenizer \
    --output-dir /nvme/data/processed \
    --shard-size-tokens 100000000
  ```
- [ ] **3. 核对全局有效 Batch Size 与总 Token 数**  
  查看 [configs/train/pretrain_1.5b_fsdp.yaml](https://github.com/bigjar/wang-llm/blob/main/configs/train/pretrain_1.5b_fsdp.yaml)：
  $$\text{Tokens/Step} = 8\text{ GPUs} \times 2\text{ batch} \times 8\text{ accum} \times 4096\text{ seq\_len} = 524,288\text{ tokens/step}$$
  跑满 `max_steps: 60000` 精确吃下 **31.46B tokens**（达到 Chinchilla 1.5B 基线）。
- [ ] **4. 确认四大提速省显存开关全开**  
  `dtype: bf16`、`compile: true`、`grad_checkpointing: true`、`distributed_strategy: fsdp`、`isolate_documents: true`。
- [ ] **5. `torchrun` 一键拉起并打开 WandB 盯盘**  
  ```bash
  uv run torchrun --standalone --nproc_per_node=8 scripts/pretrain.py \
    --model-config configs/model/1.5b.yaml \
    --train-config configs/train/pretrain_1.5b_fsdp.yaml
  ```
  前 50 步重点确认：Step 1 Loss $\approx \ln(65536) = 11.09$、`grad_norm` 稳在 `0.5–1.5`、8 张 GPU 利用率均 $> 90\%$。
- [ ] **6. 退火 → 后训练 → 导出上线**  
  在 WSD 最后 15% 步数切入高质量教材/代码混合配比完成退火，随后依次衔接：
  `scripts/sft.py`（唤醒多轮对话）→ `scripts/dpo.py`（偏好校准）→ `scripts/grpo.py`（激活 `<|think|>` 推理链）→ `scripts/export_hf.py`（一键导出为 `Qwen3ForCausalLM` 接入 `vLLM` / `llama.cpp`）。
