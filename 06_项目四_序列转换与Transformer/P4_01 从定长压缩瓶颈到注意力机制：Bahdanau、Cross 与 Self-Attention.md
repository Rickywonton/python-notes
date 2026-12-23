---
title: "P4_01 从定长压缩瓶颈到注意力机制：Bahdanau、Cross 与 Self-Attention"
stage: 模块六 · 项目四：序列转换与 Transformer
tags: [序列转换, 注意力机制, Bahdanau, ScaledDotProduct, CrossAttention, SelfAttention]
prerequisites:
  - "[[P3_04 过拟合、Dropout 与视觉归一化：BN、IN、GN 的统计轴与模式切换]]"
course_ref: zh/ch9-attention-and-transformer/ch9.1-ch9.3
---

# P4_01 从定长压缩瓶颈到注意力机制：Bahdanau、Cross 与 Self-Attention

> [!note] 项目四 · 第 1 / 3 篇
> [[P3_04 过拟合、Dropout 与视觉归一化：BN、IN、GN 的统计轴与模式切换]] ← [[00 总览与学习地图]] → [[P4_02 多头视图变换、位置编码与序列归一化：LayerNorm、RMSNorm 统一视角]]
> 配套索引：[[98 原课索引与实验出处]] ｜ [[99 术语与概念速查词典]]

## 开场问题 · 当输入变成不定长的投篮事件流

在项目三，模型处理的是固定尺寸的图像，局部卷积核靠空间邻接关系就能提取笔画。现在任务换成**纯序列转换**：输入一段长度不固定的投篮事件流，例如 `["2pt", "miss", "3pt", "2pt", "3pt"]`，要求模型输出过滤掉 `"miss"` 后的命中序列 `["2pt", "3pt", "2pt", "3pt"]`。

若仍沿用“先整段压缩为一个固定长度向量，再根据这个向量输出答案”的思路，会立刻遇到信息瓶颈。本篇从这个瓶颈出发，逐步推导出动态检索机制（注意力），并区分 `Cross-Attention` 与 `Self-Attention`。

| 要解决的问题 | 本篇核心结论 | 对应小节 |
| --- | --- | --- |
| 整段序列压成单个定长向量为什么会丢细节？ | 不同序列会撞到同一个摘要，所有输出位置只能读同一份静态向量 | 第 1 节 |
| 怎样让每个输出位置按当前需要动态回看源序列？ | 计算查询与每个源位置的匹配分，经 Softmax 归一化后做加权求和（Bahdanau） | 第 2 节 |
| 换成矩阵点积计算 `Q / K / V` 后，维度变大会出什么问题？ | 点积方差随 $d_k$ 线性膨胀，导致 Softmax 饱和、梯度趋零；须除以 $\sqrt{d_k}$ | 第 3 节 |
| 源序列与目标序列之间，和同一条序列内部，怎么复用同一公式？ | `Q` 与 `K/V` 异源是 `Cross-Attention`；同源是 `Self-Attention` | 第 4 节 |

---

## 1　定长压缩瓶颈：总分相同，历史已经丢失

先运行项目四的开场 Demo。假设我们只把整段投篮事件流压成一个固定标量（总得分），再尝试回答**“第 1 次命中是几分球”**。下面的列表推导式 `[e for e in events if e != "miss"]` 只是**任务生成器 / 标准答案（oracle）**，用来演示正确答案确实不同；后续的神经网络只能看到 `(input, target)` 配对样本，必须自己学会过滤规律。

```python
score_map = {"2pt": 2, "3pt": 3, "miss": 0}
seq_a = ["2pt", "miss", "3pt", "2pt", "3pt"]
seq_b = ["3pt", "3pt", "2pt", "2pt", "miss"]

for name, events in (("seq_a", seq_a), ("seq_b", seq_b)):
    total_score = sum(score_map[e] for e in events)
    hits_only = [e for e in events if e != "miss"]
    print(name, "| total:", total_score, "| hits:", hits_only)
```

```text
seq_a | total: 10 | hits: ['2pt', '3pt', '2pt', '3pt']
seq_b | total: 10 | hits: ['3pt', '3pt', '2pt', '2pt']
```

两条序列的长度都是 5，压缩后的定长摘要都是 `10`，但它们对应的**第 1 次命中**一个是 `'2pt'`、一个是 `'3pt'`（整条命中序列也完全不同）。即使把标量换成固定长度的向量（例如 64 维均值池化或 RNN 最后一个隐藏状态），只要序列长度可以无限增长，**定长容器就必然丢掉“哪一步发生了什么”的细粒度对齐信息**。

在序列转换任务中，另一个直接痛点是：不同输出步骤关心不同的源位置。输出第 1 个命中事件时，解码器需要看源序列第 1 步；输出第 2 个命中事件时，需要跳过 `"miss"` 直接去看第 3 步。如果编码器只交给解码器一个固定上下文向量 $c$，解码器在每一步读到的都是同一份压缩副本。

---

## 2　Bahdanau 注意力：随查询动态加权求和

解决定长瓶颈的直接办法是：**不丢弃源序列每个位置的表示**。编码器保留全部 $T_{\text{src}}$ 个位置的特征向量 $H = [h_1, h_2, \dots, h_{T_{\text{src}}}]$。解码器在第 $t$ 步拿着当前状态（查询）$q_t$，临时给所有源位置打分，再按分数权重做加权平均。

这就是 **Bahdanau（加性）注意力**的核心三步：

1. **打分（Alignment Score）**：对每个源位置 $s \in \{1, \dots, T_{\text{src}}\}$，计算当前查询 $q_t$ 与源向量 $h_s$ 的匹配分
   $$e_{t,s} = v^\top \tanh(W_q q_t + W_k h_s)$$
   - $q_t \in \mathbb{R}^{d_q}$：解码器当前查询向量
   - $h_s \in \mathbb{R}^{d_k}$：源序列第 $s$ 个位置的向量
   - $W_q \in \mathbb{R}^{d_a \times d_q}$、$W_k \in \mathbb{R}^{d_a \times d_k}$、$v \in \mathbb{R}^{d_a}$：可学习参数，$d_a$ 是对齐隐藏维
2. **归一化为权重（Attention Weights）**：沿源序列维度 $s$ 做 Softmax
   $$\alpha_{t,s} = \frac{\exp(e_{t,s})}{\sum_{j=1}^{T_{\text{src}}} \exp(e_{t,j})}, \quad \sum_{s=1}^{T_{\text{src}}} \alpha_{t,s} = 1$$
3. **动态上下文向量（Context Vector）**：按权重对源向量加权求和
   $$c_t = \sum_{s=1}^{T_{\text{src}}} \alpha_{t,s} h_s$$

### 手算一个极小例子

假设有 3 个源位置向量 $h_1=[1, 0]$、$h_2=[0, 0]$、$h_3=[0, 1]$（可粗略对应 `"2pt"`, `"miss"`, `"3pt"`）。某一步打分得到 $e_t = [2, -2, 0]$：
- $\exp(e_t) \approx [7.3891, 0.1353, 1.0000]$，分母和 $\approx 8.5244$
- 归一化权重 $\alpha_t \approx [0.8668, 0.0159, 0.1173]$
- 上下文向量 $c_t = 0.8668 \cdot [1, 0] + 0.0159 \cdot [0, 0] + 0.1173 \cdot [0, 1] \approx [0.8668, 0.1173]$

位置 1 分数最高，因此 $c_t$ 主要保留了 $h_1$ 的信息；换一步查询改变 $e_t$ 后，$c_t$ 会立刻切换到新的源位置。下面用纯 PyTorch 张量实现 Bahdanau 注意力并核对上述手算值。

```python
import torch

def bahdanau_attention(q, keys, values, W_q, W_k, v):
    # q: (D_q,), keys: (T_src, D_k), values: (T_src, D_v)
    # W_q: (D_a, D_q), W_k: (D_a, D_k), v: (D_a,)
    energy = torch.tanh(keys @ W_k.T + q @ W_q.T)  # (T_src, D_a)
    scores = energy @ v                             # (T_src,)
    weights = torch.softmax(scores, dim=0)          # (T_src,)
    context = weights @ values                      # (D_v,)
    return context, weights

h = torch.tensor([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]], dtype=torch.float64)
# 手动构造一组让 scores 精确等于 [2, -2, 0] 的投影（仅作演示）
raw_scores = torch.tensor([2.0, -2.0, 0.0], dtype=torch.float64)
w = torch.softmax(raw_scores, dim=0)
print("manual scores -> weights:", [round(x, 4) for x in w.tolist()])
print("weight sum:", round(w.sum().item(), 6))
print("manual context:", [round(x, 4) for x in (w @ h).tolist()])

torch.manual_seed(0)
W_q = torch.randn(4, 2, dtype=torch.float64)
W_k = torch.randn(4, 2, dtype=torch.float64)
v = torch.randn(4, dtype=torch.float64)
q1 = torch.tensor([1.0, 0.0], dtype=torch.float64)
q2 = torch.tensor([0.0, 1.0], dtype=torch.float64)

c1, w1 = bahdanau_attention(q1, h, h, W_q, W_k, v)
c2, w2 = bahdanau_attention(q2, h, h, W_q, W_k, v)
print("q1 weights:", [round(x, 4) for x in w1.tolist()], "| c1:", [round(x, 4) for x in c1.tolist()])
print("q2 weights:", [round(x, 4) for x in w2.tolist()], "| c2:", [round(x, 4) for x in c2.tolist()])
```

```text
manual scores -> weights: [0.8668, 0.0159, 0.1173]
weight sum: 1.0
manual context: [0.8668, 0.1173]
q1 weights: [0.7967, 0.1409, 0.0624] | c1: [0.7967, 0.0624]
q2 weights: [0.7346, 0.1587, 0.1067] | c2: [0.7346, 0.1067]
```

> [!question]- 思考 · 如果某次训练中注意力权重对所有源位置始终相等，动态检索退化成什么？
> 当 $\alpha_{t,s} = 1/T_{\text{src}}$ 时，$c_t = \frac{1}{T_{\text{src}}}\sum_s h_s$，也就是退化为**定长均值池化**。所有输出步骤都会读到同一份平均向量，动态检索能力完全消失。

---

## 3　从加性打分到 `Q / K / V` 缩放点积注意力

Bahdanau 用 `tanh` 逐对计算打分，难以直接压成一次高效矩阵乘法。Transformer 将其改写为更简洁的三角色投影与点积打分：

- **Query（`Q`，查询）**：“我现在想找什么信息？” 形状 `(..., T_q, d_k)`
- **Key（`K`，键）**：“每个位置贴着什么标签供检索？” 形状 `(..., T_k, d_k)`
- **Value（`V`，值）**：“一旦匹配上，这个位置提供什么内容？” 形状 `(..., T_k, d_v)`

三者由输入通过三个独立的线性投影矩阵 $W_Q, W_K, W_V$ 生成。打分、归一化与加权求和合并为一条矩阵公式（**Scaled Dot-Product Attention**）：

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V$$

### 为什么要除以 $\sqrt{d_k}$？（回扣 `P1_04` 点积尺度）

回想 `P1_04` 的点积定义 $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$。若 $q_i$ 和 $k_i$ 相互独立、均值均为 `0`、方差均为 `1`，那么每一项乘积 $q_i k_i$ 的均值为 `0`、方差为 `1`。把 $d_k$ 个独立同分布项相加后：

$$\operatorname{Var}(q \cdot k) = \sum_{i=1}^{d_k} \operatorname{Var}(q_i k_i) = d_k, \qquad \operatorname{Std}(q \cdot k) = \sqrt{d_k}$$

当特征维 $d_k$ 很大（例如 `64` 或 `512`）时，未缩放的点积标准差会膨胀到 `8` 或 `22.6`。这些极大或极小的分数进入 Softmax 后，最大项的概率被推到接近 `1.0`，其余项接近 `0.0`。Softmax 的局部导数是 $p_i(1-p_i)$，一旦进入这种饱和区，**反向传播梯度会迅速趋近于零**。

除以 $\sqrt{d_k}$ 后，点积方差被精确拉回 `1`，无论 $d_k$ 取多大。下面用代码实测 $d_k \in \{4, 64, 512\}$ 的差异。

```python
import math
import torch

torch.manual_seed(42)
T = 8
for d_k in (4, 64, 512):
    q = torch.randn(1, d_k, dtype=torch.float64)
    k = torch.randn(T, d_k, dtype=torch.float64)

    raw = (q @ k.T).squeeze(0)
    scaled = raw / math.sqrt(d_k)

    # 测量 Softmax 输出对输入分数的雅可比对角线均值 p*(1-p) 作为梯度流通指标
    p_raw = torch.softmax(raw, dim=0)
    p_scaled = torch.softmax(scaled, dim=0)
    grad_raw = (p_raw * (1.0 - p_raw)).mean().item()
    grad_scaled = (p_scaled * (1.0 - p_scaled)).mean().item()

    print(
        f"d_k={d_k:3d} | raw std={raw.std().item():5.2f}, max_p={p_raw.max().item():.4f}, mean p(1-p)={grad_raw:.6f}"
        f" | scaled std={scaled.std().item():4.2f}, max_p={p_scaled.max().item():.4f}, mean p(1-p)={grad_scaled:.6f}"
    )
```

```text
d_k=  4 | raw std= 0.40, max_p=0.2605, mean p(1-p)=0.106180 | scaled std=0.20, max_p=0.1843, mean p(1-p)=0.108707
d_k= 64 | raw std= 3.43, max_p=0.9585, mean p(1-p)=0.010083 | scaled std=0.43, max_p=0.2389, mean p(1-p)=0.106729
d_k=512 | raw std=20.79, max_p=1.0000, mean p(1-p)=0.000000 | scaled std=0.92, max_p=0.4119, mean p(1-p)=0.094406
```

结果非常直接：`d_k=512` 时，未缩放点积标准差达 `20.79`，`max_p` 直接顶到 `1.0000`，梯度指标掉到 `0.000000`；除以 $\sqrt{d_k}$ 后，无论 `d_k=64` 还是 `512`，标准差始终稳定在 `~0.43–0.92`，`max_p` 保持在 `0.24–0.41`，梯度保持通畅。

> [!tip]- 随堂动手 · 先预测 → 改一行代码 → 看输出 → 解释原因
> 在上面实验里，把 `scaled = raw / math.sqrt(d_k)` 这一行分别想象（或动手）改成两种极端：
> 1. **去掉缩放**：`scaled = raw`
> 2. **过度缩放**：`scaled = raw / d_k`
>
> **先预测**：当 `d_k = 512` 时，`std`、`max_p` 和梯度流通指标 `mean p(1-p)` 会分别往哪边跑？
>
> **对照结果与原因**：
> - 去掉 `/ math.sqrt(d_k)`（即上面 `raw` 列）：`d_k=512` 时 `std=20.79`、`max_p=1.0000`、`mean p(1-p)=0.000000`。方差随 $d_k$ 线性膨胀，分数冲进 Softmax 饱和区，导数几乎归零。
> - 改成 `/ d_k`：`d_k=512` 时实测 `std=0.0406`、`max_p=0.1340`、`mean p(1-p)=0.109352`。方差被压缩成 $1/d_k$，所有分数挤在 `0` 附近，分布退化为接近均匀分布（`1/8 = 0.125`），失去了区分度。
> - 只有除以 $\sqrt{d_k}$ 才能把方差精确拉回 `1`，既不饱和也不压平。

### 手写 Scaled Dot-Product Attention 并与 PyTorch 对齐

在 `CPU + float64` 下，将手写版本与官方 `torch.nn.functional.scaled_dot_product_attention` 共享完全相同的 `Q, K, V` 张量进行数值对齐。

```python
import math
import torch
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, V):
    # Q: (B, T_q, D_k), K: (B, T_k, D_k), V: (B, T_k, D_v)
    d_k = Q.size(-1)
    scores = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k)  # (B, T_q, T_k)
    weights = torch.softmax(scores, dim=-1)               # (B, T_q, T_k)
    out = weights @ V                                     # (B, T_q, D_v)
    return out, weights

torch.manual_seed(7)
Q = torch.randn(2, 3, 8, dtype=torch.float64)
K = torch.randn(2, 5, 8, dtype=torch.float64)
V = torch.randn(2, 5, 6, dtype=torch.float64)

out_mine, weights = scaled_dot_product_attention(Q, K, V)
out_ref = F.scaled_dot_product_attention(Q, K, V)

print("scores/weights shape:", tuple(weights.shape))
print("out shape:", tuple(out_mine.shape))
print("max abs diff:", f"{(out_mine - out_ref).abs().max().item():.2e}")
```

```text
scores/weights shape: (2, 3, 5)
out shape: (2, 3, 6)
max abs diff: 2.22e-16
```

两者最大绝对误差为 `2.22e-16`，达到 `float64` 机器精度级一致。

---

## 4　区分 Cross-Attention 与 Self-Attention

同一套 `scaled_dot_product_attention` 函数，只因 `Q` 和 `K/V` 的来源不同，就分化出两种关键用法：

| 对比项 | Cross-Attention（交叉注意力） | Self-Attention（自注意力） |
| --- | --- | --- |
| `Q` 的来源 | 目标序列（解码器） | 当前序列自身 |
| `K` 与 `V` 的来源 | 源序列（编码器） | 与 `Q` 同一条序列 |
| 注意力分数矩阵形状 | `(T_tgt, T_src)`（可非方阵） | `(T, T)`（必为方阵） |
| 信息流向 | 目标位置跨序列检索源位置 | 序列内部任意两位置一步直连 |
| 典型位置 | Encoder-Decoder 解码器中间层 | Encoder 层、Decoder 因果层、GPT |

下面用投篮事件流模拟这两种调用：源序列有 5 个事件 `["2pt", "miss", "3pt", "2pt", "3pt"]`，目标查询只有 2 个位置（代表“要找第 1、第 2 个命中事件”）。

```python
import math
import torch

def scaled_dot_product_attention(Q, K, V):
    scores = (Q @ K.transpose(-2, -1)) / math.sqrt(Q.size(-1))
    weights = torch.softmax(scores, dim=-1)
    return weights @ V, weights

torch.manual_seed(1)
d_model = 4
d_k = 4
# 构造源序列表示 (T_src=5, D=4) 与目标查询表示 (T_tgt=2, D=4)
src = torch.randn(5, d_model, dtype=torch.float64)
tgt = torch.randn(2, d_model, dtype=torch.float64)

W_q = torch.randn(d_k, d_model, dtype=torch.float64)
W_k = torch.randn(d_k, d_model, dtype=torch.float64)
W_v = torch.randn(d_k, d_model, dtype=torch.float64)

# Cross-Attention: Q 来自 tgt, K/V 来自 src
out_cross, w_cross = scaled_dot_product_attention(tgt @ W_q.T, src @ W_k.T, src @ W_v.T)
# Self-Attention: Q, K, V 全来自 src
out_self, w_self = scaled_dot_product_attention(src @ W_q.T, src @ W_k.T, src @ W_v.T)

print("Cross weights shape:", tuple(w_cross.shape), "| out shape:", tuple(out_cross.shape))
print("Cross row sums:", [round(x, 6) for x in w_cross.sum(dim=-1).tolist()])
print("Self  weights shape:", tuple(w_self.shape), "| out shape:", tuple(out_self.shape))
print("Self  row sums:", [round(x, 6) for x in w_self.sum(dim=-1).tolist()])
```

```text
Cross weights shape: (2, 5) | out shape: (2, 4)
Cross row sums: [1.0, 1.0]
Self  weights shape: (5, 5) | out shape: (5, 4)
Self  row sums: [1.0, 1.0, 1.0, 1.0, 1.0]
```

在 `Cross-Attention` 中，注意力矩阵形状为 `(2, 5)`，每一行对应 1 个目标位置在 5 个源事件上的概率分布；在 `Self-Attention` 中，矩阵形状为 `(5, 5)`，每个投篮事件都能直接看到序列里的其他所有事件，路径长度恒为 1。

> [!question]- 思考 · 若把 Self-Attention 中 `V` 换成另一段序列的特征，而 `Q/K` 仍来自原序列，它还算纯粹的 Self-Attention 吗？
> 不算。此时“用什么内容聚合输出”已经依赖外部序列，信息流发生跨序列读取，在结构上更接近非典型的 Cross-Attention。标准 Self-Attention 要求 `Q/K/V` 由同一输入序列投影得到。

---

## 5　留给下篇的问题与自检

现在我们能用单个注意力头动态检索源序列或关联内部上下文，但立刻出现三个新问题：
1. 单个注意力头只能学一套匹配视角，怎样同时从多个子空间并行检索？
2. `Self-Attention` 只看内容相似度，如果把两个投篮事件对调位置，它能分辨顺序吗？
3. 堆叠多层注意力块时，变长序列的激活分布漂移不能再靠 `BatchNorm` 稳定，该用什么归一化？

这正是下一篇 [[P4_02 多头视图变换、位置编码与序列归一化：LayerNorm、RMSNorm 统一视角]] 要解决的问题。

> [!question]- 自检 1 · 为什么 Bahdanau 注意力要按源序列维度 `T_src` 做 Softmax，而不是按特征维 `D`？
> Softmax 的作用是把“每个目标查询对所有源位置的匹配分”归一化成一组和为 1 的检索权重，随后用于对源向量 $h_s$ 加权求和。如果沿特征维 `D` 做 Softmax，就变成了对单个向量内部的特征维度归一化，无法表达“关注哪个位置”。

> [!question]- 自检 2 · `Q` 形状为 `(B, 3, 16)`、`K` 形状为 `(B, 7, 16)`、`V` 形状为 `(B, 7, 32)`，注意力分数矩阵和输出张量的形状各是什么？
> 分数矩阵 `Q @ K.transpose(-2, -1)` 形状为 `(B, 3, 7)`；输出 `weights @ V` 形状为 `(B, 3, 32)`。输出长度跟随 `Q` 的 `T_q=3`，输出特征维跟随 `V` 的 `D_v=32`。

> [!question]- 自检 3 · 如果 `d_k=64` 时忘记除以 $\sqrt{d_k}$，前向仍能正常运行，为什么训练可能卡住？
> 高维点积方差膨胀到 `64`（标准差 `8`），未缩放分数进入 Softmax 后容易出现接近 `[1, 0, 0, ...]` 的饱和分布。Softmax 在饱和区的梯度 $p(1-p)$ 接近 `0`，反向传播信号无法有效更新 `W_Q` 和 `W_K`。

> [!question]- 自检 4 · 仅看 `W_Q, W_K, W_V` 矩阵本身，能判断某个注意力层是 Cross-Attention 还是 Self-Attention 吗？
> 不能。两者参数定义完全相同，区分它们取决于前向调用时传入的 `Q` 与 `K, V` 是否来自同一条输入序列。

---

[[P3_04 过拟合、Dropout 与视觉归一化：BN、IN、GN 的统计轴与模式切换]] ← [[00 总览与学习地图]] → [[P4_02 多头视图变换、位置编码与序列归一化：LayerNorm、RMSNorm 统一视角]]
配套索引：[[98 原课索引与实验出处]] ｜ [[99 术语与概念速查词典]]
