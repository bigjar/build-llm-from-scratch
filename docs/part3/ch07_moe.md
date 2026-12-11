# 第 7 章：混合专家模型（MoE）与无辅助损失负载均衡

> **本章配套源码**：[src/wang_llm/model/moe.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/moe.py) · [configs/model/nano_2026.yaml](https://github.com/bigjar/wang-llm/blob/main/configs/model/nano_2026.yaml)

---

## 引子：看个感冒，有必要把全院 100 位专家全叫来会诊吗？

在前面第 4–6 章搭建的稠密（Dense）Transformer 里，有一个听起来极其“浪费”的设定：**每生成哪怕一个标点符号“，”，模型都要把全部参数从头到尾算一遍！**

这就像去医院看个普通感冒，结果医院把心外科、骨科、神经科、皮肤科、眼科全部 100 位主任医师统统拉进诊室一起会诊——诊费贵得离谱（FLOPs 爆炸），速度慢如蜗牛。

能不能像一家现代三甲医院那样分工？**大厅里坐着 1 位导诊台分诊员（Router），看一眼当前这个词（症状），立刻精准分流给最对口的 2 位专科医生（Routed Experts），再配 1 位常驻全科医生（Shared Expert）托底！**

这就是 **混合专家模型（Mixture-of-Experts, MoE）**——它首次把**“脑容量（总参数量）”**和**“思考开销（每次激活参数量）”**彻底解耦，让你用一个小模型的推理成本，拥有一个大模型的知识储备。

---

## 7.1 细粒度拆分 + 共享专家：为什么比早期 MoE 强出一截？

早期经典 MoE（如 Mixtral 8×7B）采用“粗粒度 8 选 2”：每层放 8 个大专家，每个 Token 选 2 个。但工程实践中很快暴露出一个尴尬现象——**所有 8 个专家都被迫背诵同一份基础语法**（因为无论分到哪个专家，都要处理主谓宾和标点），宝贵的稀疏容量被严重重复浪费！

现代细粒度 MoE 架构用两招妙手完美破局：

1. **把大专家切细（Fine-Grained Experts）**：把 1 个宽专家拆成多个窄专家，同时成比例增加激活数量（例如从“8 选 2”变成“64 选 8”或“256 选 8”）。总计算量一模一样，但专家的组合方式从 $\binom{8}{2} = 28$ 种指数级暴增到数亿种，专业化分工细腻得多！
2. **增设常驻共享专家（Shared Experts）**：专门留出 $N_s$ 个**永不休假、对所有 Token 永远激活**的全科专家，统一把“主谓宾、常用词、通用格式”全部包圆。这样一来，其余专科路由专家就能彻底解放双手，各自钻研代码、数学、古文、医学等垂直技能！

整层的前向公式干净利落：

$$\mathbf{y}_t = \underbrace{\sum_{j=1}^{N_s} \text{FFN}^{\text{shared}}_j(\mathbf{x}_t)}_{\text{全科托底}} \;+\; \underbrace{\sum_{i \in \mathcal{I}_t} g_{t, i} \cdot \text{FFN}^{\text{routed}}_i(\mathbf{x}_t)}_{\text{Top-K 专科会诊}}$$

```mermaid
flowchart LR
    X["Token 隐状态 x_t"] --> Gate["导诊分诊员: sigmoid(W_g x_t) + b"]
    Gate --> TopK["选出 Top-K 专科专家"]
    X --> Shared["Shared Expert<br/>(全科医生: 永远激活)"]
    X --> E1["Expert 1 (代码)"]
    X --> E2["Expert 2 (数学)"]
    X --> E3["Expert 3 (文学)"]
    X --> E4["Expert 4 (百科)"]
    TopK -.->|"无偏权重 g_1"| E1
    TopK -.->|"无偏权重 g_2"| E2
    Shared --> Add(("+"))
    E1 --> Add
    E2 --> Add
    Add --> Y["MoE 层输出 y_t"]
```

---

## 7.2 路由坍缩与“无辅助损失负载均衡”的神来之笔

MoE 训练史上最经典的灾难叫 **路由坍缩（Routing Collapse）**——一个典型的马太效应：

> 训练第 10 步，Expert 1 碰巧运气好分到了 40% 的 Token → 收到更多梯度，进步最快 → 分诊员觉得“Expert 1 最好用”，于是第 50 步分给它 75% 的 Token → 第 200 步 98% 的 Token 全堵在 Expert 1 门口，其余专家彻底“失业瘫痪”！

### 传统解法的死结：辅助均衡损失（Aux Loss）

过去十年的标准补丁是在总损失里强塞一项均衡惩罚：$\mathcal{L} = \mathcal{L}_{\text{LM}} + \alpha \mathcal{L}_{\text{aux}}$。如果 Expert 1 太忙，就给路由器扣分。

这听起来合理，但实战调过的人都知道有多痛苦——**它就像医院院长规定“每个科室每天接诊人数必须完全相等，否则扣医生奖金”**：
- 罚款系数 $\alpha$ 小了，还是堵在热门专家门口；
- $\alpha$ 大了，分诊员为了不被罚款，故意把代码题硬塞给古文专家，**直接把语言建模的主 Loss 拉崩**！

### 优雅破局：把“选谁”和“给多少权重”彻底分开！

无辅助损失负载均衡（Auxiliary-Loss-Free Load Balancing）用一个小学加减法级别的巧思，终结了这个困扰 MoE 十年的老大难：

给每个专家维护一个**不参与梯度反传的动态排班偏置** $b_i$（初始全为 `0`）：

1. **算真实亲和度**（用 Sigmoid 而非 Softmax，避免专家之间零和竞争）：
   $$s_{t, i} = \sigma(\mathbf{w}_i^\top \mathbf{x}_t)$$
2. **带着排班偏置 $b_i$ 选 Top-K**：
   $$\mathcal{I}_t = \text{TopK}(s_{t, i} + b_i,\ K)$$
3. **融合输出时，丢掉 $b_i$，只用纯洁的原始亲和度 $s_{t, i}$ 归一化加权**：
   $$g_{t, i} = \frac{s_{t, i}}{\sum_{j \in \mathcal{I}_t} s_{t, j}}$$
4. **每步前向后（在 `torch.no_grad()` 下），按实际负载轻轻拨一下 $b_i$**：
   $$b_i \leftarrow b_i + \gamma \cdot \text{sign}\!\left(\frac{1}{E} - p_i\right)$$

### 拿 4 个专家手算一遍！

假设有 $E = 4$ 个专家（理想均匀负载是 $1/4 = 0.25$），步长 $\gamma = 0.01$。当前这一批 Token 统计下来负载是：
- Expert 0：`p_0 = 0.55`（太忙了！$0.25 - 0.55 < 0$ → $b_0 \leftarrow b_0 - 0.01$，下次门槛变高！）
- Expert 1：`p_1 = 0.25`（刚刚好！$0.25 - 0.25 = 0$ → $b_1$ 不变）
- Expert 2：`p_2 = 0.12`（太闲了！$0.25 - 0.12 > 0$ → $b_2 \leftarrow b_2 + 0.01$，下次更容易中选！）
- Expert 3：`p_3 = 0.08`（太闲了！→ $b_3 \leftarrow b_3 + 0.01$）

因为整个过程**没有往总 Loss 里加任何一项辅助损失**，反向传播的每一滴梯度都 100% 服务于预测下一个 Token，而经过几十步微调后，各专家的负载又自动丝滑地收敛到均衡！

---

## 7.3 源码逐行拆解（[src/wang_llm/model/moe.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/moe.py)）

```python
class DeepSeekMoE(nn.Module):
    @torch.no_grad()
    def _update_expert_bias(self, topk_indices: torch.Tensor) -> None:
        flat_idx = topk_indices.reshape(-1)
        counts = torch.bincount(flat_idx, minlength=self.num_experts).float()
        loads = counts / counts.sum().clamp(min=1.0)
        self.last_expert_loads = loads.detach().cpu()

        # 仅在训练态更新动态偏置；推理态冻结 expert_bias 保持确定性！
        if self.training and self.bias_update_speed > 0.0:
            target = 1.0 / self.num_experts
            self.expert_bias.add_(self.bias_update_speed * torch.sign(target - loads))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hidden = x.shape
        x_flat = x.view(-1, hidden)

        # 1. 在 fp32 下计算 Sigmoid 亲和度与带偏置的 Top-K 路由
        scores = torch.sigmoid(self.gate(x_flat).float())
        _, topk_indices = torch.topk(scores + self.expert_bias.unsqueeze(0), k=self.top_k, dim=-1)

        # 2. 用无偏置 scores 归一化作为专家融合权重
        topk_weights = torch.gather(scores, dim=-1, index=topk_indices)
        topk_weights = (topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)).to(x.dtype)

        self._update_expert_bias(topk_indices)

        # 3. 按专家分组稀疏派发（只计算被选中的 Token）
        routed_out = torch.zeros_like(x_flat)
        for expert_idx, expert in enumerate(self.experts):
            token_mask, slot_idx = torch.where(topk_indices == expert_idx)
            if token_mask.numel() == 0:
                continue
            out = expert(x_flat.index_select(0, token_mask))
            routed_out.index_add_(0, token_mask, out * topk_weights[token_mask, slot_idx].unsqueeze(-1))

        # 4. 叠加常驻共享专家
        for shared in self.shared_experts:
            routed_out = routed_out + shared(x_flat)
        return routed_out.view(bsz, seq_len, hidden)
```

!!! tip "如何监控你的 MoE 健不健康？"
    `Trainer` 会在每步自动记录 `moe/max_load_ratio`（最忙专家负载 ÷ 理想均匀负载 $1/E$）。
    - `1.0` 是完美均匀，`1.05–1.3` 都非常健康；
    - 如果它一路飙向 `2.0+` 甚至逼近 $E$，说明 `moe_bias_update_speed`（$\gamma$）设得太小，或者学习率太大把路由器打飞了。

---

## 7.4 本章动手挑战与思考题

1. **亲手测试自均衡机制**：运行 `uv run pytest tests/test_frontier.py -k deepseek_moe`，看看测试如何人为制造 `[2.0, -2.0, -2.0, -2.0]` 的极端路由失衡，再验证 `expert_bias` 自动反向纠正。
2. **思考题**：为什么我们在 `forward` 里把 `expert_bias` 注册为 `register_buffer`（而不是 `nn.Parameter`）？如果错写成 `nn.Parameter` 会发生什么？

??? tip "参考答案与思路提示"
    注册为 `register_buffer` 有两个妙处：第一，它不会被 `optimizer`（AdamW / Muon）当成可学习权重施加梯度更新或 Weight Decay，完全交由无辅助损失规则独立调控；第二，它会自动跟随 `model.to(device)` 迁移到 GPU/MPS，并自动存进 `state_dict()` 随 Checkpoint 一起保存和恢复！

---

稀疏专家帮我们把模型“脑容量”放大了数倍。但训练数据本身的信息量，我们真的榨干了吗？下一章，我们来看一个极其聪明的训练增效器：[第 8 章：多 Token 预测（MTP）](ch08_mtp.md)。
