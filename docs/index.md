# 从 0 到 1 构建大语言模型：原理、架构与全链路工程实践

> **一本真正用纯 PyTorch 从零手搓现代大语言模型的开源工程书。**  
> 配套全栈可运行源码仓库：[bigjar/wang-llm](https://github.com/bigjar/wang-llm)

---

## 为什么写这本书？

市面上的大语言模型教程往往走向两个极端：要么停留在调用高层 API（如 `transformers.Trainer`）的“调包指南”，隐藏了所有底层细节；要么仍停留在早期的 GPT-2 教学骨架，与今天真实生产级模型的架构、优化器和后训练范式存在巨大代差。

本书试图走第三条路：**用最简洁透明的纯 PyTorch 代码，亲手实现一套贯穿现代 LLM 全生命周期的完整系统**——从原始语料的 Byte-level BPE 分词、流式分片与跨文档隔离，到现代 Decoder-Only 主干（RMSNorm / RoPE / GQA / QK-Norm / SwiGLU），再到细粒度无辅助损失 MoE、多 Token 预测（MTP）、流形约束超连接（mHC）、条件记忆（Engram）与动态稀疏注意力（DSA），配合 Muon + WSD 训练引擎，最终走完 SFT、DPO、GRPO 推理强化学习以及 KV-Cache 流式推理与生态导出。

全书每一个公式、每一张架构图，都直接对应 [wang-llm](https://github.com/bigjar/wang-llm) 中经过自动化单元测试验证的真实代码。

---

## 全链路知识地图

```mermaid
flowchart LR
    D["第一篇：数据与分词<br/>BPE / ChatML / Shards"] --> B["第二篇：现代主干<br/>RMSNorm / RoPE / GQA / QK-Norm"]
    B --> A["第三篇：结构进阶<br/>MoE / MTP / mHC / Engram / DSA"]
    A --> T["第四篇：预训练引擎<br/>AdamW / Muon / WSD / FSDP"]
    T --> P["第五篇：后训练与部署<br/>SFT / DPO / GRPO / KV-Cache"]
```

---

## 读者画像与前置要求

- **适合读者**：希望真正吃透大语言模型底层原理与训练工程的算法工程师、研究生、全栈开发者和开源爱好者。
- **前置知识**：熟悉 Python、基础 PyTorch（张量操作、`nn.Module`、自动求导）和基本微积分/线性代数即可。
- **硬件门槛**：
  - **学习与全链路验证**：一台普通笔记本（Mac Apple Silicon MPS 或 CPU）即可在几分钟内跑通本书所有实验与 30 项单元测试。
  - **严肃实战训练**：同一套代码可直接通过 `torchrun` 无缝迁移至单卡 RTX 4090 或多卡 A100/H100 集群。

---

## 阅读路线建议

| 目标 | 推荐阅读顺序 |
| :--- | :--- |
| **快速跑通最小闭环** | 第 1 章 → 第 2–3 章 → 第 4–6 章 → 第 12 章 → 第 15 章 |
| **吃透大模型前沿架构** | 第 4–6 章 → 第 7 章（MoE）→ 第 8 章（MTP）→ 第 9 章（mHC / Engram / DSA） |
| **攻克预训练工程与提效** | 第 3 章 → 第 10 章（Muon / WSD）→ 第 11 章（分布式与显存）→ 附录 A & B |
| **专攻对齐与推理强化学习** | 第 12 章（SFT）→ 第 13 章（DPO）→ 第 14 章（GRPO / RLVR） |

准备好了吗？翻开 [第 1 章：大语言模型全景与最小可运行闭环](part1/ch01_overview.md)，开始亲手打造属于你的大语言模型。
