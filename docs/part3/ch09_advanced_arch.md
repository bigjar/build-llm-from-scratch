# 第 9 章：残差、记忆与稀疏注意力进阶——mHC、Engram 与动态稀疏注意力

> **本章配套源码**：[src/wang_llm/model/mhc.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/mhc.py) · [src/wang_llm/model/engram.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/engram.py) · [src/wang_llm/model/dsa.py](https://github.com/bigjar/wang-llm/blob/main/src/wang_llm/model/dsa.py)

传统 Transformer 在走向更深层、更大知识容量、百万级超长上下文时，会依次撞上三堵物理高墙：

1. **残差流带宽瓶颈**：所有信息被迫挤在单一残差通道 $\mathbf{x} \in \mathbb{R}^C$ 中，拓宽通道（超连接）又会导致深层信号爆炸。
2. **算力浪费在死记硬背**：模型消耗大量早期 FFN/MoE 算力，只为反复重构“人名、地名、固定短语”这类静态查表知识。
3. **注意力二次方复杂度**：序列拉长到十万甚至百万 Token 时，稠密全注意力 $O(L^2)$ 算力与显存双双失控。

本章逐一拆解针对这三大瓶颈的三项前沿架构创新：**mHC**、**Engram** 与 **DSA**。

---

## 9.1 mHC：流形约束超连接（Manifold-Constrained Hyper-Connections）

### 动机与核心公式

标准残差连接 $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}(\mathbf{x}_l)$ 只有 $1$ 条残差流。超连接（Hyper-Connections）将隐状态拓宽为 $n$ 条并行残差流 $\mathbf{x}_l \in \mathbb{R}^{n \times C}$（如 $n=4$），每一层用可学习矩阵灵活混洗各条流：

$$\mathbf{x}_{l+1} = \mathbf{H}_{\text{res}}^{(l)} \mathbf{x}_l + \left(\mathbf{H}_{\text{post}}^{(l)}\right)^\top \mathcal{F}\!\left(\mathbf{H}_{\text{pre}}^{(l)} \mathbf{x}_l\right)$$

但如果对 $\mathbf{H}_{\text{res}}^{(l)} \in \mathbb{R}^{n \times n}$ 不加约束，跨几十层连乘 $\prod_l \mathbf{H}_{\text{res}}^{(l)}$ 会引发指数级信号放大或衰减，训练迅速崩溃。

**mHC 的神来之笔**：利用 **Sinkhorn-Knopp 投影**，将 $\mathbf{H}_{\text{res}}^{(l)}$ 严格约束在 **Birkhoff 多面体**（所有**双随机矩阵**的集合）上：

- 所有元素非负：$H_{ij} \ge 0$
- 每一行之和为 1：$\sum_j H_{ij} = 1$
- 每一列之和为 1：$\sum_i H_{ij} = 1$

根据 Birkhoff-von Neumann 定理，任意双随机矩阵的谱范数严格满足 $\|\mathbf{H}_{\text{res}}\|_2 \le 1$，且任意多层双随机矩阵的乘积依然是双随机矩阵（**组合封闭性**）！这意味着信号在跨越上百层时，总能量永远不会爆炸。

### 数值稳定的 Log-Space Sinkhorn-Knopp 实现

在线性域直接做 `exp` 再反复除行列和，遇到大方差 Logits 极易浮点下溢。改在**对数空间（Log-Space）**使用 `logsumexp` 交替归一化，既无下溢又保持光滑可导：

```python
def sinkhorn_knopp(logits: torch.Tensor, num_iters: int = 20) -> torch.Tensor:
    log_m = logits.float()
    for _ in range(num_iters):
        log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
        log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
    return torch.exp(log_m).to(dtype=logits.dtype)
```

对于进入和离开子层的聚合/分发权重，则通过非负 Sigmoid 约束保持温和缩放：

$$\mathbf{H}_{\text{pre}} = \sigma(\tilde{\mathbf{H}}_{\text{pre}}), \qquad \mathbf{H}_{\text{post}} = 2 \cdot \sigma(\tilde{\mathbf{H}}_{\text{post}})$$

并将 $\tilde{\mathbf{H}}_{\text{res}}$ 的静态偏置初始化为强对角阵（对角 `+2.0`、非对角 `-2.0`），确保第 0 步近似恒等残差，开局丝滑稳定。

---

## 9.2 Engram：基于 $O(1)$ 查表的条件记忆模块

MoE 实现了**条件计算（Conditional Computation）**，而 **Engram** 开辟了另一条稀疏维度——**条件记忆（Conditional Memory）**：给神经网络装上一块 $O(1)$ 时间复杂度的 N-gram 哈希查表记忆体，把静态实体与词组知识从前馈网络中卸载出去。

```mermaid
flowchart LR
    Tok["输入 Token 序列 x_{t-n+1..t}"] --> Hash["多头素数 Multiplicative-XOR 哈希"]
    Hash --> Tables["素数嵌入表 E_{n,k} (O(1) 查表)"]
    Tables --> Cat["拼接记忆向量 e_t"]
    Cat --> WK["k_t = RMSNorm(W_k e_t)"]
    Cat --> WV["v_t = W_v e_t"]
    H["当前隐状态 h_t"] --> Gate["上下文门控 alpha = sigmoid(h_t · k_t / sqrt(d))"]
    WK --> Gate
    Gate --> Mul["m_t = alpha * v_t"]
    WV --> Mul
    Mul --> Conv["因果深度可分离 Conv1d + SiLU"]
    Conv --> Add(("+ 注入主干"))
    Mul --> Add
```

三个关键设计细节：

1. **多头素数表抗冲突**：对每个 N-gram 阶数 $n \in \{2, \dots, N_{\max}\}$ 配备 $K$ 个独立哈希头，每张表使用互不相同的素数大小 $M_{n,k}$，大幅降低哈希碰撞。
2. **上下文感知门控（Context-Aware Gating）**：静态查表难免遇到一词多义或哈希冲突。通过当前隐状态 $\mathbf{h}_t$ 与记忆键 $\mathbf{k}_t$ 的归一化内积计算门控 $\alpha_t = \sigma(\langle \tilde{\mathbf{h}}_t, \mathbf{k}_t \rangle / \sqrt{d})$——如果查出来的记忆与当前语境矛盾，$\alpha_t \to 0$ 自动静音，绝不污染残差流。
3. **与 KV-Cache 增量解码严格等价**：自回归每次只吐 1 个新 Token，为了保证 Engram 增量解码与全量前向**比特级一致**，我们在 `KVCache` 中额外记录两份极轻量的尾部状态：
   - 最近 $N_{\max}-1$ 个历史 Token ID（用于精确拼出 N-gram 后缀）；
   - 深度可分离因果 `Conv1d` 的最后 `kernel_size - 1` 帧缓冲。

---

## 9.3 DSA：基于 Lightning Indexer 的动态稀疏注意力

面对长上下文，与其让每个 Query 盲目关注所有历史 Token，不如先用一个**极轻量的打分器**快速圈出最重要的 Top-$K$ 个历史位置，再只对这 $K$ 个位置做精细注意力。

**Lightning Indexer** 对位置 $t$ 的 Query 与历史位置 $s \le t$ 的 Key 计算相关性得分：

$$I_{t, s} = \sum_{j=1}^{H_{\text{idx}}} w_{t, j} \cdot \text{ReLU}\!\left( \mathbf{q}_{t, j}^{\text{idx}} \cdot \mathbf{k}_{s}^{\text{idx}} \right)$$

其中索引器头数 $H_{\text{idx}}$ 与维度 $d_{\text{idx}}$ 都很小（例如 $4 \times 32$），且 Key 跨头共享（MQA 风格），计算代价极低。随后：

1. 在严格满足因果掩码、Padding 掩码及 `doc_ids` 文档隔离的前提下，选出得分最高的 Top-$K$ 个历史位置；
2. 始终保留对角线自身位置防止空行 NaN；
3. **工程细节——确定性近邻决胜偏置**：由于 ReLU 截断可能产生大量并列 `0.0` 分数，加上一个与序列长度无关的微小近邻偏置 $\frac{10^{-5}}{L_{\max}} \cdot s$，既保证平局时优先看更近的上下文，又让全量前向与 KV-Cache 逐步解码选出的 Top-$K$ 集合完全一致！

---

## 9.4 全家桶实测与单元测试

在 [configs/model/nano_v4.yaml](https://github.com/bigjar/wang-llm/blob/main/configs/model/nano_v4.yaml) 中，我们把 **mHC + Engram + DSA + QK-Norm + MoE + MTP** 全部集成到一个仅 33.49M 参数的模型里，你可以在普通 Mac（MPS）或 CPU 上直接跑通：

```bash
uv run pytest tests/test_deepseek_v4.py
```

测试套件严格验证了 6 项核心不变量：
- Sinkhorn-Knopp 输出矩阵的行列和均为 `1.0` 且谱范数 $\le 1.0$；
- 解析参数量公式与 PyTorch 实际参数量精确相等；
- **全栈 V4 开启时的 KV-Cache 增量解码与全量前向误差 `< 1e-4`**；
- 跨文档 Packing 时 Engram N-gram 与 DSA 掩码零跨文档泄露；
- 配合 Muon + WSD 稳定收敛。
