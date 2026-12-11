# 附录 B：从个人设备到多卡集群的算力估算与训练清单

本附录给出一份可以直接照抄落地的**硬件选型、数据量级、成本估算与上云训练清单**，帮助你把本书与 `wang-llm` 从笔记本平滑推进到真实的大规模训练。

---

## B.1 四档实战路线对照表

| 路线 | 模型配置 | 建议预训练 Token 量 | 推荐硬件 | 预计预训练耗时 | 适合目标 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **本地快速验证** | `nano.yaml` (~25M)<br/>`nano_v4.yaml` (~33M) | 2M–50M tokens | Mac Apple Silicon（16GB+ MPS） | 3 分钟 – 2 小时 | 跑通全链路、魔改架构、验证 Loss 趋势 |
| **个人最高性价比** | `small.yaml` (~125M) | 3B–10B tokens | 单张 RTX 4090 (24GB) | 1 – 3 天 | 百元预算内训出能流畅中英对话的专属小模型 |
| **实用小模型** | `medium.yaml` (~500M) | 15B–30B tokens | 单张 A100 80GB 或 4×4090 | 2 – 5 天 | 具备良好指令遵循、摘要与垂直领域问答能力 |
| **严肃 1B+ 实战** | `1.5b.yaml` (~1.51B) | 30B–100B tokens | 8×A100 80GB / 8×H100（FSDP） | 1 – 3 天 | 完整体验多卡 FSDP + 流式分片 + WSD 退火工业级工程 |

---

## B.2 云端 8 卡训练 1.5B 一键检查清单

当你准备在云端 8×A100 / 8×H100 节点上用 `wang-llm` 从零启动 1.5B 训练时，按以下 6 步核对：

1. **环境与高速盘**：确认数据与 Checkpoint 放在高速本地 NVMe SSD（而非慢速网络挂载盘），执行 `uv sync --extra logging`。
2. **流式多 Shard 数据准备**：
   ```bash
   uv run python scripts/prepare_data.py \
     --input /nvme/data/raw_corpus/ \
     --tokenizer /nvme/data/tokenizer \
     --output-dir /nvme/data/processed \
     --shard-size-tokens 100000000
   ```
3. **核对全局有效 Batch Size**：
   在 [configs/train/pretrain_1.5b_fsdp.yaml](https://github.com/bigjar/wang-llm/blob/main/configs/train/pretrain_1.5b_fsdp.yaml) 中：
   $$\text{Tokens/Step} = 8 \text{ GPUs} \times 2 \text{ micro\_batch} \times 8 \text{ grad\_accum} \times 4096 \text{ seq\_len} = 524,288 \text{ tokens/step}$$
   训练 60,000 步即精确覆盖 **31.46B tokens**。
4. **开启全套显存与吞吐加速**：确认配置中 `dtype: bf16`、`compile: true`、`grad_checkpointing: true`、`distributed_strategy: fsdp`、`isolate_documents: true` 均已启用。
5. **用 `torchrun` 拉起并接入 WandB**：
   ```bash
   uv run torchrun --standalone --nproc_per_node=8 scripts/pretrain.py \
     --model-config configs/model/1.5b.yaml \
     --train-config configs/train/pretrain_1.5b_fsdp.yaml
   ```
6. **两阶段退火（Mid-training）**：在 WSD 平台期结束前（最后约 10%–15% 步数），切换高密度教材、代码与长上下文混合数据，并走完 `1-sqrt` 退火曲线，随后依次衔接 `scripts/sft.py` → `scripts/dpo.py` / `scripts/grpo.py` → `scripts/export_hf.py` 上线部署。
