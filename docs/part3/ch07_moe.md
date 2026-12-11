# 第 7 章：混合专家模型（MoE）与无辅助损失负载均衡

> **本章配套源码**：[src/wang_llm/model/moe.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/moe.py)

---

## 7.1 为什么走向稀疏激活（Conditional Computation）？

在稠密（Dense）Transformer 中，每生成一个 Token 都要激活 **100% 的参数**——模型容量（总参数量 $N_{\text{total}}$）和每次前向的计算量（FLOPs）被死死绑在一起。

**混合专家模型（Mixture-of-Experts, MoE）**打破了这种耦合：把每一层的单一庞大 SwiGLU FFN 替换为 $E$ 个较小的专家网络 $\{ \text{FFN}_1, \dots, \text{FFN}_E \}$，对每个 Token 仅动态路由激活其中的 **Top-$K$** 个专家（$K \ll E$）。这样就能以小模型的计算成本，换取大模型的知识容量。

---

## 7.2 细粒度专家与共享专家（Shared + Routed Experts）

早期 MoE（如 Mixtral 8×7B）采用“粗粒度 8 选 2”，但容易出现不同专家重复学习通用语法知识的冗余浪费。现代细粒度 MoE 架构引入了两项核心改进：

1. **细粒度拆分（Fine-Grained Experts）**：把每个专家的中间维度切得更小，同时增加专家数量与激活数，组合空间从 $\binom{8}{2}=28$ 指数级暴增到数千上万种专业化组合。
2. **常驻共享专家（Shared Experts）**：额外设置 $N_s$ 个**对所有 Token 永远激活**的共享专家，专门吸收跨领域通用语言知识，让路由专家可以极致专注于垂直特征。

前向公式为：

$$\mathbf{y}_t = \sum_{j=1}^{N_s} \text{FFN}^{\text{shared}}_j(\mathbf{x}_t) + \sum_{i \in \text{TopK}(\mathbf{s}_t, K)} g_{t,i} \cdot \text{FFN}^{\text{routed}}_i(\mathbf{x}_t)$$

```mermaid
flowchart LR
    X["Token 隐状态 x_t"] --> Gate["Router Gate + expert_bias"]
    Gate --> TopK["Top-K 稀疏选择"]
    X --> Shared["Shared Expert (常驻激活)"]
    X --> E1["Routed Expert 1"]
    X --> E2["Routed Expert 2"]
    X --> EN["Routed Expert E"]
    TopK -.->|"加权路由 g_i"| E1
    TopK -.->|"加权路由 g_i"| E2
    Shared --> Sum(("+"))
    E1 --> Sum
    E2 --> Sum
    Sum --> Y["MoE 层输出 y_t"]
```

---

## 7.3 路由坍缩与无辅助损失负载均衡（Aux-Loss-Free）

MoE 训练最大的噩梦是**路由坍缩（Routing Collapse）**：少数“热门专家”早早收到更多梯度变得更强，路由器越发偏向它们，最终 90% 的 Token 都挤向 1–2 个专家，其余专家彻底荒废，多卡训练时还会引发严重的计算木桶效应。

### 传统解法的痛点：辅助均衡损失（Auxiliary Load-Balancing Loss）

过去通常在总损失里加一项惩罚 $\mathcal{L} = \mathcal{L}_{\text{LM}} + \alpha \mathcal{L}_{\text{aux}}$ 强迫路由均匀。但 $\alpha$ 极难调参：
- $\alpha$ 太小，依然坍缩；
- $\alpha$ 太大，路由梯度直接与语言建模梯度对抗，模型性能明显下降。

### 现代解法：无辅助损失动态偏置均衡（Aux-Loss-Free Load Balancing）

核心思想极其优雅：**把“选谁”和“怎么加权”解耦**。为每个专家维护一个**不参与反向传播的动态偏置向量** $\mathbf{b} \in \mathbb{R}^E$：

1. **亲和度打分（Sigmoid）**：$s_{t,i} = \sigma(\mathbf{w}_i^\top \mathbf{x}_t)$
2. **带偏置的 Top-K 选择**：$\mathcal{I}_t = \text{TopK}(s_{t,i} + b_i,\ K)$
3. **无偏置的门控权重**：输出融合时**只用原始无偏亲和度**归一化，不把 $b_i$ 带入输出：
   $$g_{t,i} = \frac{s_{t,i}}{\sum_{j \in \mathcal{I}_t} s_{t,j}}, \quad i \in \mathcal{I}_t$$
4. **训练步末动态更新偏置**（在 `torch.no_grad()` 下）：统计当前批次各专家的负载占比 $p_i$，与均匀目标 $1/E$ 对比：
   $$b_i \leftarrow b_i + \gamma \cdot \text{sign}\left(\frac{1}{E} - p_i\right)$$
   - 过载专家（$p_i > 1/E$）偏置降低 $-\gamma$，下一轮变难被选中；
   - 欠载专家（$p_i < 1/E$）偏置升高 $+\gamma$，下一轮更容易分到流量。

**全程零辅助梯度污染**，主任务语言建模 Loss 与负载均衡完美和平共处！

---

## 7.4 核心纯 PyTorch 实现

```python
class DeepSeekMoE(nn.Module):
    @torch.no_grad()
    def _update_expert_bias(self, topk_indices: torch.Tensor) -> None:
        counts = torch.bincount(topk_indices.reshape(-1), minlength=self.num_experts).float()
        loads = counts / counts.sum().clamp(min=1.0)
        self.last_expert_loads = loads.detach().cpu()
        if self.training and self.bias_update_speed > 0.0:
            delta = torch.sign((1.0 / self.num_experts) - loads)
            self.expert_bias.add_(self.bias_update_speed * delta)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hidden = x.shape
        x_flat = x.view(-1, hidden)

        scores = torch.sigmoid(self.gate(x_flat).float())
        _, topk_indices = torch.topk(scores + self.expert_bias.unsqueeze(0), k=self.top_k, dim=-1)
        topk_weights = torch.gather(scores, dim=-1, index=topk_indices)
        topk_weights = (topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)).to(x.dtype)

        self._update_expert_bias(topk_indices)

        routed_out = torch.zeros_like(x_flat)
        for expert_idx, expert in enumerate(self.experts):
            token_mask, slot_idx = torch.where(topk_indices == expert_idx)
            if token_mask.numel() == 0:
                continue
            out = expert(x_flat.index_select(0, token_mask))
            routed_out.index_add_(0, token_mask, out * topk_weights[token_mask, slot_idx].unsqueeze(-1))

        for shared in self.shared_experts:
            routed_out = routed_out + shared(x_flat)
        return routed_out.view(bsz, seq_len, hidden)
```

---

## 7.5 监控指标与单元测试

在训练日志中，我们实时追踪 `moe/max_load_ratio`（最繁忙专家负载 / 理想均匀负载 $1/E$）：
- 理想值接近 `1.0`；若长期 $> 2.0$，说明 `moe_bias_update_speed`（$\gamma$）过小，需适当调大（常见范围 `1e-4`–`1e-2`）。
- 在 [tests/test_frontier.py](https://github.com/bigjar/wang-llm/blob/main/tests/test_frontier.py) 中，我们人为将 `expert_bias` 设为严重失衡的 `[2.0, -2.0, -2.0, -2.0]`，前向传播后断言过载专家 0 的偏置严格下降、欠载专家偏置严格上升。
