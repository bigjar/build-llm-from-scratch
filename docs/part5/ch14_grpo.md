# 第 14 章：可验证奖励强化学习（GRPO / RLVR）与思维链推理

> **本章配套源码**：[src/wang_llm/training/grpo.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/grpo.py) · [src/wang_llm/training/losses.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/losses.py) · [scripts/grpo.py](https://github.com/bigjar/wang-llm/blob/main/scripts/grpo.py)

---

## 引子：从“背参考答案”到“自己打草稿顿悟”

想象你在准备数学竞赛。
- **SFT** 像是老师把 1,000 道题的标准解答发给你背诵；
- **DPO** 像是老师给你看两份作业说“左边写得比右边工整”；
- **RLVR（可验证奖励强化学习）** 则是直接把你关进自习室，发你一摞只附带最终答案的竞赛题库——**不管你草稿纸上怎么写、绕多少弯、自我推翻重算几次，只要最后算出的 `\boxed{}` 答案和标准答案一致，就奖励 `+1.0` 分！**

这正是现代推理模型（Reasoning Models）的核心秘密：**一旦奖励信号不再来自昂贵且容易被钻空子（Reward Hacking）的神经网络裁判，而是来自数学判题器、代码单元测试这些铁面无私的客观验证器，模型在强化学习的驱动下，竟然会自发涌现出“拆解步骤 → 尝试解法 → 发现不对 → 顿悟回头验算”的长思维链（Chain-of-Thought）能力！**

---

## 14.1 GRPO：用“班内排名”干掉最吃显存的 Critic 网络

经典强化学习算法 **PPO** 在 LLM 上一直有个让人肉疼的负担：为了知道某次回答“比平均水平好多少”（即**优势值 Advantage $A_t$**），它必须额外训练一个和策略模型一样庞大的 **Critic（价值网络）**——显存瞬间翻倍，还极难训稳。

**GRPO（Group Relative Policy Optimization，组相对策略优化）** 用一个拍案叫绝的直觉彻底砍掉了 Critic：**想知道一个学生这次考得好不好，干嘛花大价钱雇专职算命先生预测他的期望分？直接让他把同一套题独立做 $G$ 遍（比如 $G = 4$ 或 $8$），拿这 $G$ 份答卷的均值和标准差当标尺不就行了！**

```mermaid
flowchart LR
    Q["一道数学/推理题 q"] --> Roll["用 KV-Cache 在线采样 G 条回复<br/>o_1, o_2, ..., o_G"]
    Roll --> Ver["铁面验证器打分<br/>(最终答案 + think 格式)"]
    Ver --> Norm["组内相对归一化<br/>A_i = (r_i - mean) / (std + eps)"]
    Norm --> Loss["Token 级 PPO-Clip 损失<br/>+ 无偏非负 Schulman KL"]
    Ref["冻结参考模型 pi_ref"] --> Loss
    Loss --> Opt["反向更新策略模型 pi_theta"]
```

### 手算一遍组内相对优势（$G = 4$）

假设题目是“计算 $17 \times 24$”（标准答案 `408`），模型在线采样了 4 条草稿与回复：

| 轨迹 | 模型生成内容摘要 | 答案分 | `<\|think\|>` 格式分 | 总奖励 $r_i$ | 组内相对优势 $A_i$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| $o_1$ | `<\|think\|>17*20=340, 17*4=68, 340+68=408</\|think\|> \boxed{408}` | `+1.0` | `+0.2` | **`1.2`** | **`+1.18`**（强力强化！） |
| $o_2$ | `直接算得 \boxed{408}`（没写思考过程） | `+1.0` | `0.0` | **`1.0`** | **`+0.79`**（正向鼓励） |
| $o_3$ | `<\|think\|>17*24=398</\|think\|> \boxed{398}` | `0.0` | `+0.2` | **`0.2`** | **`-0.79`**（抑制错误推理） |
| $o_4$ | `大概是 400 吧` | `0.0` | `0.0` | **`0.0`** | **`-1.18`**（重拳抑制！） |

均值 $\mu = 0.6$，标准差 $\sigma \approx 0.51$，优势值 $A_i = \frac{r_i - \mu}{\sigma + 10^{-6}}$ 一目了然：写清思考过程且算对的 $o_1$ 拿到最高正梯度，胡猜的 $o_4$ 拿到最重负梯度！**完全不需要 Critic 网络！**

---

## 14.2 Token 级 PPO-Clip 与 Schulman 无偏 KL 惩罚

算出每条轨迹的标量优势 $A_i$ 后，把它广播到该回复生成的每一个 Token $t$ 上，代入 GRPO 核心损失函数（见 [losses.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/losses.py)）：

$$\mathcal{L}_{\text{GRPO}}(\theta) = -\frac{1}{\sum_{i=1}^G |o_i|} \sum_{i=1}^{G} \sum_{t=1}^{|o_i|} \Big[ \min\!\big(\rho_{i,t} A_i,\ \text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon) A_i\big) - \beta \, \mathbb{D}_{\text{KL}}(\pi_\theta \| \pi_{\text{ref}}) \Big]$$

这里面有两个堪称教科书级的细节：

1. **为什么需要重要性采样裁剪（PPO-Clip）？**  
   $\rho_{i,t} = \exp(\log \pi_\theta - \log \pi_{\text{old}})$ 衡量策略相对于采样那一刻的变化幅度。如果一步更新迈得太大（$\rho$ 跑出 $[1-\varepsilon, 1+\varepsilon]$，默认 $[0.8, 1.2]$），`clip` 立刻截断多余收益，防止策略在某道幸运题上过猛更新导致崩溃。
2. **为什么不用朴素 KL，而用 Schulman $k_3$ 无偏估计量？**  
   直接写 $\log \pi_\theta - \log \pi_{\text{ref}}$ 在单个 Token 上经常变成**负数**，方差极大、甚至会反向激励模型胡乱漂移！而 Schulman 提出的三阶估计量：
   $$k_3 = \frac{\pi_{\text{ref}}}{\pi_\theta} - \log \frac{\pi_{\text{ref}}}{\pi_\theta} - 1 = e^{\Delta} - \Delta - 1 \quad (\Delta = \log \pi_{\text{ref}} - \log \pi_\theta)$$
   利用初等不等式 $e^x \ge 1 + x$，可以一眼看出它**在每一个单样本、每一个 Token 上都严格 $\ge 0$，且数学期望严格等于真实 KL 散度**！

```python
def grpo_loss(policy_logps, old_logps, ref_logps, valid_mask, advantages, clip_eps=0.2, kl_coef=0.04):
    mask_f = valid_mask.float()
    denom = mask_f.sum().clamp(min=1.0)

    log_ratio = (policy_logps - old_logps).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    adv = advantages.unsqueeze(-1)

    surr1 = ratio * adv
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv
    pg_loss = -torch.min(surr1, surr2)

    # Schulman 无偏严格非负 KL 估计量
    ref_log_diff = (ref_logps - policy_logps).clamp(-20.0, 20.0)
    per_token_kl = torch.exp(ref_log_diff) - ref_log_diff - 1.0

    total_loss = ((pg_loss + kl_coef * per_token_kl) * mask_f).sum() / denom
    return total_loss, {
        "grpo/kl": float(((per_token_kl * mask_f).sum() / denom).item()),
        "grpo/clip_frac": float((((ratio - 1.0).abs() > clip_eps).float() * mask_f).sum().item() / denom.item()),
    }
```

---

## 14.3 可插拔验证器设计：激活 `<|think|>` 思维链

我们在 [src/wang_llm/training/grpo.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/training/grpo.py) 里把判题逻辑抽象成一个极简协议 `RewardVerifier`，只要实现 `score(completion, ground_truth) -> (reward, info)`，就能把 GRPO 无缝拓展到任何领域：

- **`MathFormatVerifier`（内置）**：依次支持 `\boxed{...}`、`#### ...`（GSM8K 格式）与末尾数值抽取，自动规整 `408.0 == 408`、`1,000 == 1000`；同时用正则检查是否完整包裹了第 2 章预留的 `<|think|>...</|think|>` 思考块并给予格式加分。
- **`ExactMatchVerifier`（内置）**：自动剥离 `<|think|>` 推理草稿后对比最终答案，适合知识问答与结构化提取。
- **`CallableVerifier`（扩展钩子）**：传进一个 Python 函数即可对接代码沙箱（跑 `pytest` 通过就给 `+1.0`）或 SQL 执行校验！

---

## 14.4 跑 GRPO 必知的三个实战经验

1. **先做轻量“冷启动 SFT”再开 GRPO**：如果一个从未见过 `<|think|>` 的小模型直接上 GRPO，可能连采 100 次全答错（组内奖励全是 `0.0`，方差为 `0`，学不到任何东西！）。先拿几百条带思维链的示范数据做一小轮 SFT 热身，让模型初始正确率有 10%–30%，GRPO 立刻就能起飞！
2. **题目难度要“跳一跳够得着”**：全对（全 `1.2`）或全错（全 `0.0`）的题目组内相对优势全为 `0`，对策略提升贡献最小；过滤掉太简单和完全无解的题，把算力集中在“偶尔对、偶尔错”的黄金难度区，提分最快。
3. **盯紧 `grpo/avg_len` 和 `grpo/kl`**：健康的 RLVR 训练里，你会惊喜地看到平均回复长度（思考步数）和正确率 `grpo/accuracy` 携手爬升；如果 `grpo/kl` 失控飙升，说明模型开始钻格式漏洞或退化成乱码，应立即适当调大 `grpo_kl_coef`。

---

## 14.5 本章动手挑战与思考题

1. **跑通端到端 GRPO 测试**：执行 `uv run pytest tests/test_frontier.py -k grpo`，观察在线 KV-Cache 组采样、验证器打分、KL 归零断言与策略更新全过程。
2. **思考题**：为什么在 `GRPOTrainer._rollout_group` 里，解码采样结果时必须传 `skip_special_tokens=False` 给 `tokenizer.decode`？如果错传成 `True` 会发生什么？

??? tip "参考答案与思路提示"
    `<|think|>` 和 `</|think|>` 是我们在第 2 章注册的 **Special Tokens**！如果解码时传了 `skip_special_tokens=True`，它们会被悄悄剥离掉，导致 `MathFormatVerifier` 永远匹配不到 `<|think|>...</|think|>`，格式奖励永远是 `0.0`！

---

模型如今已经历了从识字、博学、对话、对齐到自主思考的完整蜕变。最后一章，我们让它以飞一般的速度跑起来，接入 OpenAI 客户端并导出给全世界的开源推理引擎：[第 15 章：高效推理、评测与生态部署](ch15_inference.md)！
