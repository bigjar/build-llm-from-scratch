# 《从 0 到 1 构建大语言模型：原理、架构与全链路工程实践》

> *Building a Large Language Model from Scratch: Principles, Architectures, and End-to-End Engineering*

[![Deploy Book](https://github.com/bigjar/build-llm-from-scratch/actions/workflows/deploy.yml/badge.svg)](https://github.com/bigjar/build-llm-from-scratch/actions/workflows/deploy.yml)

本书是一本**代码驱动、公式透明、端到端可复现**的大语言模型开源电子书，系统讲解如何用纯 PyTorch 从零搭建、训练、对齐并部署一个现代大语言模型。

- **在线阅读（GitHub Pages）**：https://bigjar.github.io/build-llm-from-scratch/
- **配套全栈源码仓库（`wang-llm`）**：https://github.com/bigjar/wang-llm

## 全书结构

- **第一篇：全局认知与数据基石**（第 1–3 章）：LLM 生命周期、Byte-level BPE 与 ChatML、流式分片与跨文档隔离 Packing
- **第二篇：现代 Transformer 核心架构**（第 4–6 章）：RMSNorm / SwiGLU、RoPE、GQA / QK-Norm / FlashAttention
- **第三篇：稀疏化、记忆与连接结构进阶**（第 7–9 章）：无辅助损失 MoE、MTP、mHC / Engram / DSA 稀疏注意力
- **第四篇：预训练引擎与规模化**（第 10–11 章）：AdamW / Muon / WSD、混合精度、Gradient Checkpointing 与 DDP / FSDP
- **第五篇：后训练对齐、推理强化学习与部署**（第 12–15 章）：SFT Loss Mask、DPO、GRPO / RLVR 思维链、KV-Cache 与 HuggingFace 导出
- **附录 A & B**：单元测试驱动排坑手册、个人设备到多卡集群算力与成本账本

## 本地预览电子书

```bash
pip install -r requirements.txt
mkdocs serve
```

浏览器打开 `http://127.0.0.1:8000` 即可实时预览。
