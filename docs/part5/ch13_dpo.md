# 第 13 章：人类偏好对齐（DPO）

> **本章配套源码**：[src/wang_llm/training/losses.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/losses.py) · [src/wang_llm/data/dpo_dataset.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/data/dpo_dataset.py) · [src/wang_llm/training/trainer.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/trainer.py)

---

## 引子：为什么 RLHF 曾经让无数小团队望而却步？

SFT 教模型“模仿标准答案”，但它有一个天生的盲区：**SFT 只教“应该说什么”，从没明确教过“什么话千万别说”**。面对同一个问题，模型可能偶尔吐出胡编乱造的幻觉、或者敷衍地回一句“我不知道”——因为从纯语言概率来看，这些差回答依然语法通顺！

早期 OpenAI 解决这个问题的路线叫 **RLHF（基于人类反馈的强化学习）**：
1. 先雇人给成对回答打分，单独训练一个 **Reward Model（奖励模型）**；
2. 再用 **PPO** 算法同时在显存里塞进 **4 个大模型**（正在训的 Actor、估计价值的 Critic、打分的 Reward、防跑偏的 Reference）反复采样、算优势、调超参……

这套流程不仅显存直接翻 4 倍，调起参来更是玄学拉满，小团队几乎玩不转。

2023 年底，斯坦福团队发表的 **DPO（Direct Preference Optimization）** 像一道闪电划破夜空：他们用三行微积分证明——**根本不需要单独训 Reward Model，也不需要 PPO 采样！一个纯监督风格的闭式损失函数，就能在数学上严格等价于 KL 约束下的 RLHF！**

---

## 13.1 三步看懂 DPO 背后的数学魔术

先看 RLHF 真正想优化的目标函数：找到一个策略 $\pi$，既让奖励 $r(x, y)$ 尽可能高，又别偏离初始 SFT 参考模型 $\pi_{\text{ref}}$ 太远（用 KL 散度拉住缰绳，系数 $\beta$）：

$$\max_{\pi} \; \mathbb{E}_{x, y \sim \pi} \big[ r(x, y) \big] - \beta \, \mathbb{D}_{\text{KL}}\!\big(\pi(y \mid x) \,\|\, \pi_{\text{ref}}(y \mid x)\big)$$

**魔术第 1 步（求出最优解的闭式形态）**：对上述目标求变分极值，最优策略 $\pi^*$ 竟然可以直接写成解析公式：

$$\pi^*(y \mid x) = \frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right)$$

**魔术第 2 步（反解出隐式奖励 $r$）**：把两边取对数移项，你会发现**模型本身就暗藏着自己的奖励函数**！

$$r(x, y) = \beta \log \frac{\pi^*(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

**魔术第 3 步（代入偏好模型，难算的 $Z(x)$ 奇迹般抵消！）**：在 Bradley-Terry 人类偏好模型中，好回答 $y_w$（chosen）胜过差回答 $y_l$（rejected）的概率只取决于两者的**奖励差** $r(x, y_w) - r(x, y_l)$！因为两者的输入 $x$ 完全相同，那个本来算不出来的配分函数 $\beta \log Z(x)$ 一减直接灰飞烟灭！

于是诞生了简洁到令人发指的 **DPO 损失函数**：

$$\mathcal{L}_{\text{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l)} \left[ \log \sigma \!\left( \beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} \right) \right]$$

### 用人话翻译一下这个公式的梯度

DPO 的梯度在每一步同时干两件极其直观的事：
- **拉高**好回答 $y_w$ 相对于参考模型的对数概率；
- **压低**差回答 $y_l$ 相对于参考模型的对数概率；
- 而且**“当模型已经把差回答排在好回答前面（犯大错）时，惩罚权重自动放大；当模型早就分清好坏时，权重自动缩小！”**——这正是为什么 DPO 比简单做负样本梯度上升稳健百倍的深层原因！

---

## 13.2 手算一个小例子 + 源码逐行拆解

在进入代码前，先用具体数字验算一个极其重要的**出厂校准点**：

> **第 1 步刚刚开始训练时，因为 `ref_model = copy.deepcopy(model)`，此时 $\pi_\theta \equiv \pi_{\text{ref}}$！**
> 代入公式：
> - $\log \frac{\pi_\theta(y_w)}{\pi_{\text{ref}}(y_w)} = 0$，隐式 `chosen_reward = 0.0`
> - $\log \frac{\pi_\theta(y_l)}{\pi_{\text{ref}}(y_l)} = 0$，隐式 `rejected_reward = 0.0`
> - 括号内 `logits = 0.0` → 损失 $= -\log \sigma(0) = -\log(0.5) = \ln 2 \approx \mathbf{0.6931}$！

回忆第 1 章我们在 Apple M2 Pro 上跑 `scripts/dpo.py` 的真实第 1 行日志：
```text
[dpo] step  1 | train/loss=0.6931 | dpo/chosen_reward=0.0000 | dpo/rejected_reward=0.0000 | dpo/reward_margin=0.0000
```
**小数点后四位一模一样！** 这比任何打印语句都更有力地证明：你的参考模型拷贝、Prompt Mask 和对数概率聚合全部正确无误。

再看 [src/wang_llm/training/losses.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/losses.py) 中的核心实现：

```python
def compute_sequence_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].float()  # ⚠️ 必须在 fp32 下算 log_softmax！
    shift_labels = labels[:, 1:]

    valid_mask = shift_labels != -100         # 只统计助手回复 Token，Prompt 和 Pad 全屏蔽
    safe_labels = shift_labels.clamp(min=0)   # 避免 gather 索引遇到 -100 越界报错

    log_probs = F.log_softmax(shift_logits, dim=-1)
    per_token_logps = torch.gather(log_probs, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    return (per_token_logps * valid_mask).sum(dim=-1)   # [batch_size]


def dpo_loss(
    policy_chosen_logps, policy_rejected_logps,
    ref_chosen_logps, ref_rejected_logps,
    beta: float = 0.1, label_smoothing: float = 0.0,
):
    pi_logratios = policy_chosen_logps - policy_rejected_logps
    ref_logratios = ref_chosen_logps - ref_rejected_logps
    logits = beta * (pi_logratios - ref_logratios)

    # 支持 cDPO 标签平滑（当人工标注偏好有噪声时非常管用）
    losses = (
        -(1.0 - label_smoothing) * F.logsigmoid(logits)
        - label_smoothing * F.logsigmoid(-logits)
    )
    with torch.no_grad():
        chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
        rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
        margin = (chosen_rewards - rejected_rewards).mean().item()
        acc = (chosen_rewards > rejected_rewards).float().mean().item()
    return losses.mean(), {
        "dpo/chosen_reward": float(chosen_rewards.mean().item()),
        "dpo/rejected_reward": float(rejected_rewards.mean().item()),
        "dpo/reward_margin": float(margin),
        "dpo/reward_acc": float(acc),
    }
```

---

## 13.3 实战排坑：DPO 最常见的“双降退化”现象

跑完 DPO 后一定要盯着 `chosen_reward` 和 `rejected_reward` 这两个指标看！

很多人在 DPO 训练中会发现一个诡异现象：`reward_margin`（两者之差）越拉越大、Loss 掉到 `0.1`，但一聊天发现模型反而变傻了！回头一看日志：
- `chosen_reward = -3.5`
- `rejected_reward = -9.8`

两者虽然拉开了 `+6.3` 的差距，但**连好回答的对数概率都在暴跌**！原因在于 DPO 只看相对差值，模型找到了“偷懒捷径”——疯狂压低所有长句的概率，只要差回答压得比好回答更狠，Loss 照样猛降！

**三招预防 DPO 退化**：
1. **极小学习率 + 极短步数**：DPO 学习率通常只有 SFT 的 `1/5`–`1/10`（常用 `1e-6`–`5e-6`），最多跑 1 个 Epoch，见好就收；
2. **调大 $\beta$ 勒紧缰绳**：默认 `dpo_beta = 0.1`，如果发现 `chosen_reward` 跌得太狠，适当升到 `0.2`–`0.5`；
3. **开启轻量 `dpo_label_smoothing: 0.05`**：告诉模型“人类偏好标注可能有 5% 的主观误差”，防止模型为了把 `logits` 推向 $+\infty$ 而过度扭曲概率分布。

---

## 13.4 本章动手挑战与思考题

1. **观察 $\beta$ 对对齐力度的影响**：在 `configs/train/demo_mps_dpo.yaml` 上分别用 `--dpo-beta 0.05` 和 `--dpo-beta 0.5` 各跑 30 步，对比验证集上的 `val/dpo/reward_margin` 和 `val/dpo/chosen_reward`。
2. **思考题**：为什么 `DPOTrainer` 里每一步要对 `ref_model` 做前向计算（消耗额外算力），如果追求极致训练速度，有没有办法在进入 DPO 训练循环前彻底省掉 `ref_model` 的显存和前向算力？

??? tip "参考答案与思路提示"
    **完全可以！** 因为 `ref_model` 在整个 DPO 期间全程冻结不动，所以对于固定的离线偏好数据集，你可以在训练开始前用 `ref_model` 一次性离线扫一遍数据集，把每条样本的标量 `(ref_chosen_logp, ref_rejected_logp)` 提前算好存进磁盘！这样正式 DPO 训练时显存里只需要放 **1 个模型**，显存直接省一半、速度翻近一倍！

---

DPO 让模型学会了人类审美，但它依然受限于“离线静态数据”。如果想让模型在数学、编程等硬核推理领域真正**超越人类标注示范、自主涌现深度思考**，就轮到全书后训练的压轴大戏登场了：[第 14 章：可验证奖励强化学习（GRPO / RLVR）与思维链推理](ch14_grpo.md)。
