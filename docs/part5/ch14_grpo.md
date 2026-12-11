# 第 14 章：可验证奖励强化学习（GRPO / RLVR）与思维链推理

> **本章配套源码**：[src/wang_llm/training/grpo.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/grpo.py) · [src/wang_llm/training/losses.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/losses.py) · [scripts/grpo.py](https://github.com/bigjar/wang-llm/blob/main/scripts/grpo.py)

---

## 14.1 从“模仿人类”到“自主探索推理”：RLVR 的范式跃迁

SFT 和 DPO 本质上都是**离线模仿学习**——模型最多学到标注数据里的解题思路，受限于人类示范的天花板。

对于数学计算、代码编写、逻辑谜题等**存在客观可验证标准答案**的领域，我们可以彻底抛弃昂贵的神经网络奖励模型，改用确定性的**程序验证器（Verifiable Reward）**（例如检查 `\boxed{}` 答案是否正确、跑通单元测试）直接驱动在线强化学习——这就是 **RLVR（Reinforcement Learning with Verifiable Rewards）**。

---

## 14.2 GRPO：去掉 Critic 的轻量级组相对策略优化

传统 PPO 需要训练一个与策略模型同等大小的价值网络（Critic）来估计基线优势 $A_t$，显存直接翻倍。**GRPO（Group Relative Policy Optimization）**用一个极其聪明的采样技巧彻底砍掉了 Critic：

```mermaid
flowchart LR
    Q["输入题目 q"] --> Rollout["在线 KV-Cache 组采样 G 条回复<br/>{o_1, o_2, ..., o_G}"]
    Rollout --> Verify["可验证奖励打分<br/>(答案正确 + think 格式)"]
    Verify --> Adv["组内相对优势归一化<br/>A_i = (r_i - mean) / (std + eps)"]
    Adv --> Loss["Token 级 PPO-Clip + 无偏 Schulman KL"]
    Ref["冻结参考策略 pi_ref"] --> Loss
    Loss --> Update["更新策略模型 pi_theta"]
```

### 核心数学公式

对每道题目 $q$，用当前策略 $\pi_{\theta_{\text{old}}}$ 采样一组 $G$ 条回复 $\{o_1, \dots, o_G\}$，由验证器打分得到标量奖励 $\{r_1, \dots, r_G\}$：

1. **组内相对优势（Group-Relative Advantage）**：
   $$A_i = \frac{r_i - \text{mean}(r_1, \dots, r_G)}{\text{std}(r_1, \dots, r_G) + \epsilon}$$
   在同一组回复中，答对或推理更规范的轨迹获得正优势（强化），答错的轨迹获得负优势（抑制）。
2. **Token 级 PPO-Clip 目标与无偏 KL 惩罚**：
   $$\mathcal{J}_{\text{GRPO}}(\theta) = \frac{1}{\sum_{i} |o_i|} \sum_{i=1}^{G} \sum_{t=1}^{|o_i|} \left[ \min\!\left( \rho_{i,t} A_i,\ \text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon) A_i \right) - \beta \, \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \right]$$
   其中重要性采样比 $\rho_{i,t} = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q, o_{i,<t})}$。
3. **Schulman 无偏非负 KL 估计量**：
   直接用 $\log \pi_\theta - \log \pi_{\text{ref}}$ 估计 KL 散度在单样本上可能为负，方差大；现代 GRPO 统一采用严格非负且无偏的 $k_3$ 估计量：
   $$\mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1 \ge 0$$

---

## 14.3 可插拔验证器与 `<|think|>` 思维链激励

在 [grpo.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/grpo.py) 中，奖励验证器解耦为极简协议 `RewardVerifier.score(completion, ground_truth) -> (reward, info)`，内置三种开箱即用实现：

- **`MathFormatVerifier`**：
  - 精确答案分（`+1.0`）：依次提取 `\boxed{...}`、`#### ...` 或末尾数值，归一化比较（如 `5.0 == 5`、`1,000 == 1000`）；
  - 思考格式分（`+0.2`）：检测回复是否包含合法的 `<|think|>...</|think|>` 推理块（使用第 2 章预留的特殊 Token）。
- **`ExactMatchVerifier`**：剥离 `<|think|>` 块后做严格字符串匹配，适合选择题、结构化抽取。
- **`CallableVerifier`**：一行接入自定义 Python 规则或代码沙箱执行器。

---

## 14.4 工程实战要点

1. **防全对/全错零方差**：当组内 $G$ 条回复得分完全相同时，$\text{std} = 0$，优势 $A_i = 0$，该题不产生策略梯度（仅保留轻微 KL 锚定），不会引发除零 NaN。因此题库难度分布应保持适中（让模型“偶尔做对、偶尔做错”）。
2. **冷启动（Cold-Start SFT）**：纯预训练基座直接跑 GRPO 很难碰巧猜对复杂数学题。最佳实践是先用几百到几千条带 `<|think|>...</|think|>` 格式的高质量推理示范做一轮轻量冷启动 SFT，再切入 `scripts/grpo.py` 放开探索。
3. **关键监控曲线**：同时观察 `grpo/accuracy`（正确率）、`grpo/avg_len`（平均思维链长度是否自然拉长）以及 `grpo/kl`（防止策略偏离参考模型过远导致语言崩坏）。
