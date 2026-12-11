# 附录 A：单元测试驱动的 LLM 排坑手册

大语言模型训练最痛苦的不是“程序报错崩溃”，而是**程序没报错、Loss 也在降，但里面藏着一个静默 Bug，烧了几千元 GPU 算力后才发现模型废了**。

在 `wang-llm` 中，我们将所有高频致命坑全部写成了秒级可跑的自动化单元测试（`uv run pytest`，共 30 项，耗时不到 4 秒）。无论你魔改了任何模块，提交或上云前务必跑通这份检查清单：

---

## 高频致命 Bug 与对应测试防线

| 编号 | 常见隐蔽 Bug | 典型症状 | 单元测试验证方法 |
| :--- | :--- | :--- | :--- |
| **1** | **词表/参数量错配** | 共享权重被重复建层，或配置修改未生效 | 断言 `model.num_parameters() == config.estimate_num_params()`（`test_model.py`） |
| **2** | **SFT Loss Mask 错位 1 个 Token** | 模型学会复读用户问题，或永远不吐 `<|im_end|>` | 解码 `labels != -100` 区域，验证仅含助手文本且含终止符（`test_data.py`） |
| **3** | **KV-Cache 与全量前向不一致** | 预训练 Loss 很好，但推理胡言乱语 | 对比 `model(x)` 与 Prefill + 逐步 Decode 的输出 Logits，误差须 `< 1e-5`（`test_kv_cache.py` / `test_deepseek_v4.py`） |
| **4** | **Packing 跨文档泄露** | 长上下文微调后模型答非所问、串题 | 篡改文档 0 的 Token，断言文档 1 的输出 Logits 丝毫不变（`test_frontier.py`） |
| **5** | **Padding 引发 Softmax NaN** | SFT / DPO 跑几步突然全 batch `loss=nan` | 构造带 Padding 的 Batch 并篡改 Pad ID，验证有效位不变且无 NaN（`test_model.py`） |
| **6** | **Gradient Checkpointing 梯度错位** | 开省显存模式后收敛明显变差 | 对比开关 Checkpointing 两次反向传播的每层参数梯度（`test_model.py`） |
| **7** | **DPO 参考模型未冻结或 Mask 错** | 第 1 步 DPO Loss 不等于 $\ln 2 \approx 0.6931$ | 断言初始 `policy == ref` 时 `loss ≈ 0.6931`、`kl ≈ 0`（`test_smoke_e2e.py`） |
| **8** | **MoE 路由坍缩或偏置不更新** | `moe/max_load_ratio` 飙升至 `num_experts` | 人为拉偏 `expert_bias`，断言前向后过载专家偏置自动下调（`test_frontier.py`） |
| **9** | **mHC 混合矩阵非双随机** | 深度加大后激活爆炸 | 断言 `sinkhorn_knopp` 行列和均为 `1.0`、最大奇异值 $\le 1.001$（`test_deepseek_v4.py`） |
| **10** | **断点续训状态丢失** | Resume 后 Loss 突跳、学习率重新 Warmup | 跑 15 步存盘再 Resume 到 20 步，验证步数与 LR 曲线严丝合缝（`test_smoke_e2e.py`） |

---

## 黄金第一法则：微型过拟合测试（Overfit-One-Batch）

当你实现了一个全新的模型结构、损失函数或优化器时，第一步永远是**拿 2–4 条样本，关闭 Dropout，用较大 LR 跑 20–50 步**：

- 如果连 4 条样本都无法把 Loss 压到接近 `0.0`，说明梯度流、标签位移或优化器一定存在结构性 Bug，**绝对不要上大数据集**！
- 只有当过拟合测试、KV-Cache 等价性测试与全链路冒烟测试（`tests/test_smoke_e2e.py`）全绿后，才值得把代码推上多卡 GPU 集群。
