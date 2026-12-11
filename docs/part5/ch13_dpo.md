# 第 13 章：人类偏好对齐（DPO）

> **本章配套源码**：[src/wang_llm/training/losses.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/losses.py) · [src/wang_llm/data/dpo_dataset.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/data/dpo_dataset.py) · [scripts/dpo.py](https://github.com/bigjar/wang-llm/blob/main/scripts/dpo.py)

---

## 13.1 从 RLHF/PPO 到 DPO 的直觉

SFT 只能教模型“像某个标准答案那样说话”，却很难精确区分**两个语法都通顺的回答中，哪一个更有帮助、更诚实、更符合人类偏好**。

经典的 RLHF 流程需要三步：先训练一个独立的奖励模型（Reward Model），再用 PPO 强化学习同时维护 4 个模型（Actor、Critic、Reward、Reference），工程复杂度与显存开销极高。

**DPO（Direct Preference Optimization, Rafailov et al. 2023）**发现：在 KL 散度约束下的最优策略 $\pi^*$ 与隐式奖励函数之间存在精确的**闭式解析关系**：

$$r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

将这一闭式解代入 Bradley-Terry 人类偏好模型 $P(y_w \succ y_l \mid x) = \sigma(r(x, y_w) - r(x, y_l))$ 后，难以计算的配分函数 $\log Z(x)$ **完美消去**！于是直接得到了无需奖励模型、无需强化学习采样的纯监督风格损失函数：

$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \left( \beta \left( \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right) \right]$$

其中：
- $y_w$（chosen）为更受偏好的回复，$y_l$（rejected）为较差回复；
- $\pi_{\text{ref}}$ 为冻结的 SFT 初始参考模型（`requires_grad=False`）；
- $\beta$（常用 `0.1`）控制策略偏离参考模型的惩罚力度：$\beta$ 越大越保守，越小越激进。

---

## 13.2 核心代码拆解

### 1. 仅统计回复部分的序列对数概率

与 SFT 一样，Prompt 部分的 Token 在 `chosen_labels` 和 `rejected_labels` 中均标记为 `-100`，只对助手回复 Token 的对数概率求和：

```python
def compute_sequence_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    safe_labels = shift_labels.clamp(min=0)

    log_probs = F.log_softmax(shift_logits, dim=-1)
    per_token_logps = torch.gather(log_probs, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    return (per_token_logps * valid_mask).sum(dim=-1)
```

### 2. DPO 损失与隐式奖励诊断

```python
def dpo_loss(
    policy_chosen_logps, policy_rejected_logps,
    ref_chosen_logps, ref_rejected_logps,
    beta: float = 0.1, label_smoothing: float = 0.0,
):
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = beta * (pi_logratios - ref_logratios)

    losses = (
        -(1.0 - label_smoothing) * F.logsigmoid(logits)
        - label_smoothing * F.logsigmoid(-logits)
    )
    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
    return losses.mean(), {
        "dpo/reward_margin": float((chosen_rewards - rejected_rewards).mean().item()),
        "dpo/reward_acc": float((chosen_rewards > rejected_rewards).float().mean().item()),
    }
```

---

## 13.3 训练健康度诊断指南

在运行 `scripts/dpo.py` 时，重点观察三个黄金信号：

1. **第 1 步 `train/loss` 必须严格等于 $\ln 2 \approx 0.6931$**：因为初始化时 $\pi_\theta \equiv \pi_{\text{ref}}$，所有 `logits == 0`，$-\log \sigma(0) = \ln 2$。若第 1 步明显偏离 `0.6931`，说明参考模型未正确拷贝或 Mask 实现有误！
2. **`dpo/reward_margin` 稳定转正且验证集 `reward_acc > 50%`**：说明模型真正拉开了好坏回答的相对对数概率差距。
3. **警惕 `chosen_reward` 同步大幅下跌**：DPO 常见退化现象是模型同时降低 chosen 和 rejected 的概率（只是 rejected 降得更快），导致生成变怪。解决手段包括：使用极小学习率（`1e-6`–`1e-5`）、只训 1 个 Epoch、或开启轻微 `dpo_label_smoothing`（如 `0.05`）。
