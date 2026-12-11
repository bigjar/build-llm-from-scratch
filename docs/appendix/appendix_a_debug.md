# 附录 A：单元测试驱动的 LLM 排坑手册

做大语言模型工程，最可怕的从来不是“程序报错直接退出”，而是**程序一路欢快地跑完 50 小时，Loss 也在稳步下降，结果训完一测才发现里面藏着个静默 Bug——几千元 GPU 算力打了水漂！**

真正成熟的 LLM 工程师靠的不是“肉眼祈祷”，而是**把每一个历史血泪坑都固化成秒级自动单测**。在 `wang-llm` 仓库里，执行 `uv run pytest` 只需 **3–4 秒** 就能把 30 项硬核防线全部过一遍。不管你魔改了任何一行代码，上卡开训前务必对照这份排坑清单过一遍！

---

## A.1 大模型十大“静默杀手”与对应测试防线

| 编号 | 隐蔽 Bug | 真实翻车症状 | 我们的秒级测试防线 |
| :--- | :--- | :--- | :--- |
| **1** | **词表/参数量错配** | 以为开了权重共享其实没共享，或改了 YAML 没传进去 | `model.num_parameters() == config.estimate_num_params()` 精确到个位相等（[test_model.py](https://github.com/bigjar/wang-llm/blob/main/tests/test_model.py)） |
| **2** | **SFT Loss Mask 错位 1 格** | 模型学会复读用户问题，或说完话永远不吐 `<\|im_end\|>` | 仅解码 `labels != -100` 区域，强断言**只含助手内容+停止符、零用户文本**（[test_data.py](https://github.com/bigjar/wang-llm/blob/main/tests/test_data.py)） |
| **3** | **KV-Cache 与全量前向有偏差** | 预训练 PPL 极佳，一开对话推理就开始胡言乱语 | 对比全量前向 vs Prefill+逐步 Decode vs 分块 Prefill，强断言最大误差 `< 1e-5`（[test_kv_cache.py](https://github.com/bigjar/wang-llm/blob/main/tests/test_kv_cache.py)） |
| **4** | **Packing 跨文档泄露** | 长上下文微调后模型答非所问、把上一题内容串进下一题 | 疯狂篡改文档 0 的所有 Token，强断言文档 1 的输出 Logits 与单独推理完全一致（[test_frontier.py](https://github.com/bigjar/wang-llm/blob/main/tests/test_frontier.py)） |
| **5** | **Padding 引发 Softmax `NaN`** | 预训练稳如泰山，一进 SFT/DPO 跑 3 步全 Batch 变 `NaN` | 构造带 Padding 批次并篡改 Pad ID，验证有效位不变且无任何 NaN（[test_model.py](https://github.com/bigjar/wang-llm/blob/main/tests/test_model.py)） |
| **6** | **Gradient Checkpointing 梯度错位** | 开了省显存开关后收敛莫名变差 | 对比开关 Checkpointing 两次反向传播的**每一层参数梯度**（[test_model.py](https://github.com/bigjar/wang-llm/blob/main/tests/test_model.py)） |
| **7** | **DPO 参考模型未冻结 / Mask 错** | DPO 第 1 步 Loss 不等于 $\ln 2 \approx 0.6931$ | 校验 `policy == ref` 时初始 Loss 严格为 `0.6931`、训练后 `reward_margin > 0`（[test_smoke_e2e.py](https://github.com/bigjar/wang-llm/blob/main/tests/test_smoke_e2e.py)） |
| **8** | **MoE 路由坍缩或偏置失效** | 所有 Token 挤向 1 个专家，其余专家荒废 | 人为将 `expert_bias` 拉偏至 `[2, -2, -2, -2]`，断言前向后过载专家偏置下降、欠载上升（[test_frontier.py](https://github.com/bigjar/wang-llm/blob/main/tests/test_frontier.py)） |
| **9** | **mHC 矩阵非双随机 / 数值下溢** | 深层训练突然激活爆炸 | 校验 `sinkhorn_knopp` 行列和均为 `1.0`、最大奇异值 $\le 1.001$（[test_deepseek_v4.py](https://github.com/bigjar/wang-llm/blob/main/tests/test_deepseek_v4.py)） |
| **10** | **断点续训状态丢失** | Resume 后学习率重头 Warmup、Loss 剧烈跳变 | 跑 15 步存盘再 Resume 到 20 步，校验步数与历史记录严丝合缝（[test_smoke_e2e.py](https://github.com/bigjar/wang-llm/blob/main/tests/test_smoke_e2e.py)） |

---

## A.2 黄金调试三步法（遇到任何异常照着排查）

1. **第 1 步：看第 1 步的理论锚点**
   - 预训练 Step 1 Loss 必须紧贴 **$\ln(V)$**（16K 词表 ≈ `9.70`，32K ≈ `10.37`，64K ≈ `11.09`）；
   - DPO Step 1 Loss 必须严格等于 **$\ln(2) \approx 0.6931$**；
   - GRPO Step 1 的 `grpo/kl` 必须接近 **`0.0000`**。
   只要第一步锚点不对，马上停手，99% 是数据标签、初始化或 Mask 写错了！
2. **第 2 步：微型过拟合测试（Overfit-One-Batch）**
   拿区区 2–4 条样本，关掉 Dropout，用较大 LR 跑 30 步——正常模型一定能把 Loss 一路压到接近 `0.0` 并逐字背出样本。如果连 4 条样本都背不下来，说明梯度链路断了或者标签位移反了，绝对不要上全量数据！
3. **第 3 步：全链路 30 秒冒烟闭环**
   跑一次 `uv run pytest tests/test_smoke_e2e.py`——它会在临时目录里把 **BPE 分词 → Memmap → 预训练 → 断点续训 → SFT → DPO → PPL 评测 → KV-Cache 对话 → HF 导出** 全部真跑一遍，3 秒全绿，安心上云！
