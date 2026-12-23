---
title: "P4_02 多头视图变换、位置编码与序列归一化：LayerNorm、RMSNorm 统一视角"
stage: 模块六 · 项目四：序列转换与 Transformer
tags: [MultiHeadAttention, 视图变换, 位置编码, LayerNorm, RMSNorm, 归一化统一视角]
prerequisites:
  - "[[P4_01 从定长压缩瓶颈到注意力机制：Bahdanau、Cross 与 Self-Attention]]"
course_ref: zh/ch9-attention-and-transformer/ch9.4-ch9.6, zh/ch6-regularization-and-normalization/ch6.4,ch6.7-ch6.9
---

# P4_02 多头视图变换、位置编码与序列归一化：LayerNorm、RMSNorm 统一视角

> [!note] 项目四 · 第 2 / 3 篇
> [[P4_01 从定长压缩瓶颈到注意力机制：Bahdanau、Cross 与 Self-Attention]] ← [[00 总览与学习地图]] → [[P4_03 因果掩码、Encoder-Decoder 与 Transformer 三大架构]]
> 配套索引：[[98 原课索引与实验出处]] ｜ [[99 术语与概念速查词典]]

## 承接上篇 · 把单头注意力组装成深层序列块

上一篇我们用缩放点积注意力完成了动态检索，但还留着三个具体缺口，它们分别对应本篇要引入的组件：

| 上篇遗留缺口 | 本篇引入方案 | 对应小节 |
| --- | --- | --- |
| 单组 `Q/K/V` 只有一套关注视角 | **Multi-Head Attention**：将总维 $D$ 拆成 $H$ 个并行头，理解 `view/transpose/contiguous` 变换 | 第 1 节 |
| 无位置编码的 Self-Attention 交换词序后输出只是同步对调 | **Positional Encoding**：正弦位置编码与可学习位置嵌入 | 第 2 节 |
| 变长含 `<PAD>` 序列不能使用跨样本 `BatchNorm` | **LayerNorm / RMSNorm**：沿最后一维 `D` 独立归一化，并用总表统一 BN/LN/IN/GN/RMSNorm | 第 3 节 |
| 多层堆叠后梯度与表达能力不足 | **残差连接 + FFN**：组装 Pre-Norm Transformer Encoder Block | 第 4 节 |

---

## 1　多头注意力（Multi-Head Attention）与 Stride 视图变换

在投篮事件流里，某个位置可能同时需要两类信息：第 1 个视角关注“相邻上一步是不是 `miss`”，第 2 个视角关注“最近一次 `3pt` 在哪里”。**多头注意力**并不把总计算量乘以 $H$，而是把隐藏维 $D$ 均分为 $H$ 份，每头维度 $d_k = D / H$，各自独立做一次缩放点积注意力，最后拼回 $D$ 维并过一次输出投影 $W_O$：

$$\operatorname{MHA}(X) = \operatorname{Concat}(\text{head}_1, \dots, \text{head}_H) W_O, \quad \text{head}_i = \operatorname{Attention}(XW_Q^{(i)}, XW_K^{(i)}, XW_V^{(i)})$$

工程上不循环 $H$ 次，而是先一次性投影出 `(B, T, D)`，再通过视图变换把 `H` 拆到批维度旁边，让一次矩阵乘并行算完所有头。

### 逐行追踪 `shape`、`stride()` 与 `.contiguous()` 报错（回扣 `P1_04`）

标准变换链条是：
`view(B, T, H, d_k) -> transpose(1, 2) -> matmul -> transpose(1, 2) -> contiguous() -> view(B, T, D)`

下面运行代码打印每一步的 `shape`、`stride()` 和 `is_contiguous()`，并亲自复现删掉 `.contiguous()` 时触发的 `RuntimeError`。

```python
import math
import torch

B, T, D, H = 2, 5, 8, 2
d_k = D // H

torch.manual_seed(0)
q_proj = torch.randn(B, T, D)
k_proj = torch.randn(B, T, D)
v_proj = torch.randn(B, T, D)

q = q_proj.view(B, T, H, d_k)
print("1. view(B,T,H,d_k)  :", tuple(q.shape), "| stride:", q.stride(), "| contiguous:", q.is_contiguous())

q_t = q.transpose(1, 2)
k_t = k_proj.view(B, T, H, d_k).transpose(1, 2)
v_t = v_proj.view(B, T, H, d_k).transpose(1, 2)
print("2. transpose(1,2)   :", tuple(q_t.shape), "| stride:", q_t.stride(), "| contiguous:", q_t.is_contiguous())

scores = (q_t @ k_t.transpose(-2, -1)) / math.sqrt(d_k)
weights = torch.softmax(scores, dim=-1)
ctx = weights @ v_t
print("3. after matmul     :", tuple(ctx.shape), "| stride:", ctx.stride(), "| contiguous:", ctx.is_contiguous())

ctx_back = ctx.transpose(1, 2)
print("4. transpose(1,2)   :", tuple(ctx_back.shape), "| stride:", ctx_back.stride(), "| contiguous:", ctx_back.is_contiguous())

try:
    _ = ctx_back.view(B, T, D)
except RuntimeError as err:
    print("5. view without contiguous -> RuntimeError:", str(err).splitlines()[0])

ctx_merged = ctx_back.contiguous().view(B, T, D)
print("6. contiguous+view  :", tuple(ctx_merged.shape), "| stride:", ctx_merged.stride(), "| contiguous:", ctx_merged.is_contiguous())
```

```text
1. view(B,T,H,d_k)  : (2, 5, 2, 4) | stride: (40, 8, 4, 1) | contiguous: True
2. transpose(1,2)   : (2, 2, 5, 4) | stride: (40, 4, 8, 1) | contiguous: False
3. after matmul     : (2, 2, 5, 4) | stride: (40, 20, 4, 1) | contiguous: True
4. transpose(1,2)   : (2, 5, 2, 4) | stride: (40, 4, 20, 1) | contiguous: False
5. view without contiguous -> RuntimeError: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.
6. contiguous+view  : (2, 5, 8) | stride: (40, 8, 1) | contiguous: True
```

关键点在第 4 步：执行 `transpose(1, 2)` 后，张量的步幅从 `(40, 20, 4, 1)` 变成 `(40, 4, 20, 1)`，底层物理内存里原本属于不同头的相邻元素被隔开了。`view()` 要求不拷贝内存直接重塑形状，必须满足步幅连续，因此直接调用抛出 `RuntimeError`；`.contiguous()` 按新顺序重新拷贝出一份连续存储后，`.view(B, T, D)` 才能合并 `H * d_k`。

### 手写 `MiniMultiHeadAttention` 并与 PyTorch 对齐

```python
import math
import torch
import torch.nn as nn

class MiniMultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, q_in, k_in, v_in):
        B, T_q, _ = q_in.shape
        T_k = k_in.shape[1]
        Q = self.W_q(q_in).view(B, T_q, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(k_in).view(B, T_k, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(v_in).view(B, T_k, self.n_heads, self.d_k).transpose(1, 2)
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)
        weights = torch.softmax(scores, dim=-1)
        out = (weights @ V).transpose(1, 2).contiguous().view(B, T_q, self.d_model)
        return self.W_o(out)

torch.manual_seed(3)
B, T, D, H = 2, 5, 8, 2
x = torch.randn(B, T, D, dtype=torch.float64)

mine = MiniMultiHeadAttention(D, H).double()
ref = nn.MultiheadAttention(D, H, batch_first=True).double()

# 共享完全相同的权重与偏置（nn.MultiheadAttention 将 Q/K/V 拼在 in_proj_* 中）
with torch.no_grad():
    ref.in_proj_weight.copy_(torch.cat([mine.W_q.weight, mine.W_k.weight, mine.W_v.weight], dim=0))
    ref.in_proj_bias.copy_(torch.cat([mine.W_q.bias, mine.W_k.bias, mine.W_v.bias], dim=0))
    ref.out_proj.weight.copy_(mine.W_o.weight)
    ref.out_proj.bias.copy_(mine.W_o.bias)

y_mine = mine(x, x, x)
y_ref, _ = ref(x, x, x, need_weights=False)
print("out shape:", tuple(y_mine.shape))
print("max abs diff:", f"{(y_mine - y_ref).abs().max().item():.2e}")
```

```text
out shape: (2, 5, 8)
max abs diff: 1.11e-16
```

> [!question]- 思考 · 把隐藏维 `D` 拆成 `H` 个头后，投影矩阵 `W_q, W_k, W_v, W_o` 的总参数量增加了吗？
> 没有增加。每个头的维度是 $d_k = D/H$，合起来仍是一个 `(D, D)` 线性层。多头改变的是**子空间拆分方式与打分粒度**，而不是参数总量。

---

## 2　置换等变性与位置编码（Positional Encoding）

Self-Attention 只通过点积比较内容相似度，运算里没有任何“第几个位置”的索引。因此，在没有位置编码且没有掩码时，它满足**置换等变性（Permutation Equivariance）**：把输入序列中第 1 个和第 3 个投篮事件互换，输出结果仅仅把第 1 行和第 3 行互换，每个事件得到的向量数值本身丝毫不变。

先用代码实测这一性质，再加入正弦位置编码验证顺序感知恢复：

```python
import math
import torch

def self_attn_no_pos(x, W_q, W_k, W_v):
    Q, K, V = x @ W_q.T, x @ W_k.T, x @ W_v.T
    scores = (Q @ K.T) / math.sqrt(Q.size(-1))
    return torch.softmax(scores, dim=-1) @ V

def sinusoidal_pos_encoding(seq_len, d_model, dtype=torch.float64):
    pos = torch.arange(seq_len, dtype=dtype).unsqueeze(1)             # (T, 1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=dtype) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(seq_len, d_model, dtype=dtype)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe

torch.manual_seed(9)
T, D = 4, 8
x = torch.randn(T, D, dtype=torch.float64)
W_q = torch.randn(D, D, dtype=torch.float64)
W_k = torch.randn(D, D, dtype=torch.float64)
W_v = torch.randn(D, D, dtype=torch.float64)

# 交换位置 1 和 3（0-based）
perm = [0, 3, 2, 1]
y1 = self_attn_no_pos(x, W_q, W_k, W_v)
y2 = self_attn_no_pos(x[perm], W_q, W_k, W_v)
print("no-pos diff after swapping output back:", f"{(y1[perm] - y2).abs().max().item():.2e}")

# 加入正弦位置编码后再交换输入
pe = sinusoidal_pos_encoding(T, D)
yp1 = self_attn_no_pos(x + pe, W_q, W_k, W_v)
yp2 = self_attn_no_pos(x[perm] + pe, W_q, W_k, W_v)
print("with-pos diff after swapping output back:", f"{(yp1[perm] - yp2).abs().max().item():.4f}")
```

```text
no-pos diff after swapping output back: 4.44e-16
with-pos diff after swapping output back: 3.8953
```

无位置编码时，交换后的输出和原输出按同样方式重排，最大差为 `4.44e-16`——模型完全无法区分 `["2pt", "miss", "3pt"]` 和 `["3pt", "miss", "2pt"]`。加上位置编码后，差值跃升至 `3.8953`，同一事件出现在不同位置会携带不同的坐标特征。

两种最常见的位置编码方式：
- **正弦/余弦位置编码（Sinusoidal PE）**：无须训练参数，按不同频率交替填写 $PE_{(pos,2i)} = \sin(pos/10000^{2i/d})$ 与 $PE_{(pos,2i+1)} = \cos(pos/10000^{2i/d})$，相对位移 $k$ 对应的编码可表示为线性旋转变换。
- **可学习位置嵌入（Learned Positional Embedding）**：直接用 `nn.Embedding(max_len, d_model)` 给每个位置查表一个可训练向量（下一篇以及项目五 MiniGPT 中常用）。

> [!tip]- 随堂动手 · 先预测 → 改一行代码 → 看输出 → 解释原因
> 回到上面的置换等变性实验，把这一行：
> ```python
> yp2 = self_attn_no_pos(x[perm] + pe, W_q, W_k, W_v)
> ```
> 改成：
> ```python
> yp2 = self_attn_no_pos(x[perm] + pe[perm], W_q, W_k, W_v)
> ```
> **先预测**：`(yp1[perm] - yp2).abs().max()` 还是 `3.8953`，还是会变回接近 `0`？
>
> **对照结果与原因**：实测差值立刻掉回 **`1.78e-15`**（浮点误差级为 `0`）。原因在于 Self-Attention 本身对 token 顺序盲视，它能打破置换等变性，**前提是位置编码按“当前槽位坐标 `pe`”相加，而不是跟着内容一起被重排**。如果把 `(x + pe)` 整体打乱，每个 token 只是背着原来的“身份证号”换了座位，自注意力依然分不出谁先谁后。

---

## 3　序列归一化：`LayerNorm`、`RMSNorm` 与五种归一化统一视角

在项目三 `P3_04` 中，我们用 `BatchNorm` 稳定卷积网络的通道尺度。进入变长序列任务后，同一个批（batch）内往往需要把短序列右侧补 `<PAD>` 对齐长度。如果继续用 `BatchNorm` 跨 `(B, T)` 计算统计量，就会出现严重问题：**同一条有效样本的输出，会被批内其他样本的长度或 `<PAD>` 数值改变**。

下面用代码对比 `BatchNorm1d` 与 `LayerNorm`：保持样本 0 完全不变，只修改样本 1 在补齐位置的值。

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
x_a = torch.randn(2, 4, 6)  # (B=2, T=4, D=6)
x_b = x_a.clone()
x_b[1, 3, :] += 50.0        # 仅修改批内另一条样本的 padding 位置

bn = nn.BatchNorm1d(num_features=6)
bn.train()
ln = nn.LayerNorm(normalized_shape=6)

# BatchNorm1d 期望输入为 (B, D, T)
y_bn_a = bn(x_a.transpose(1, 2)).transpose(1, 2)
y_bn_b = bn(x_b.transpose(1, 2)).transpose(1, 2)
y_ln_a = ln(x_a)
y_ln_b = ln(x_b)

print("BatchNorm sample-0 max diff:", f"{(y_bn_a[0] - y_bn_b[0]).abs().max().item():.4f}")
print("LayerNorm sample-0 max diff:", f"{(y_ln_a[0] - y_ln_b[0]).abs().max().item():.2e}")
```

```text
BatchNorm sample-0 max diff: 1.9108
LayerNorm sample-0 max diff: 0.00e+00
```

仅仅改动批里另一条样本的补齐位，`BatchNorm` 就让样本 0 的输出漂移了 `1.9108`；而 `LayerNorm` 沿每个 token 自己的最后一维 `D` 独立计算统计量，样本 0 受到的影响精确为 `0.00e+00`。

### 手写 `LayerNorm` 与 `RMSNorm` 并与 PyTorch 对齐

- **LayerNorm**（`Ch6.4`）：对每个位置的特征向量 $x \in \mathbb{R}^D$ 减均值、除标准差，再用可学习缩放 $\gamma$ 和平移 $\beta$ 恢复表达能力：
  $$\operatorname{LN}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta, \quad \mu = \frac{1}{D}\sum_{i=1}^D x_i,\ \sigma^2 = \frac{1}{D}\sum_{i=1}^D (x_i - \mu)^2$$
- **RMSNorm**（`Ch6.7`）：观察到重新缩放比平移更关键，省去减均值和 $\beta$，只除以均方根（Root Mean Square），计算更轻量：
  $$\operatorname{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{D}\sum_{i=1}^D x_i^2 + \epsilon}} \odot \gamma$$

```python
import torch
import torch.nn as nn

def my_layer_norm(x, weight, bias, eps=1e-5):
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)
    return (x - mean) / torch.sqrt(var + eps) * weight + bias

def my_rms_norm(x, weight, eps=1e-5):
    rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x / rms) * weight

torch.manual_seed(5)
x = torch.randn(2, 4, 8, dtype=torch.float64)
gamma = torch.randn(8, dtype=torch.float64)
beta = torch.randn(8, dtype=torch.float64)

ln_ref = nn.LayerNorm(8, eps=1e-5).double()
rms_ref = nn.RMSNorm(8, eps=1e-5).double()
with torch.no_grad():
    ln_ref.weight.copy_(gamma)
    ln_ref.bias.copy_(beta)
    rms_ref.weight.copy_(gamma)

ln_diff = (my_layer_norm(x, gamma, beta) - ln_ref(x)).abs().max().item()
rms_diff = (my_rms_norm(x, gamma) - rms_ref(x)).abs().max().item()
print("LayerNorm max abs diff:", f"{ln_diff:.2e}")
print("RMSNorm   max abs diff:", f"{rms_diff:.2e}")
```

```text
LayerNorm max abs diff: 4.44e-16
RMSNorm   max abs diff: 1.11e-16
```

### 统计轴总表：五种归一化统一视角（收束 `Ch6.8`）

项目三介绍了面向视觉的 BN、IN、GN，本篇补齐面向序列与大模型的 LN、RMSNorm。五种归一化的本质区别只有一个：**各自在哪些轴上求统计量**。

| 归一化 | 常见输入形状 | 统计归约轴（对谁求均值/方差） | 依赖 Batch？ | 是否减均值？ | 维护 `running_*` Buffer？ | `train/eval` 行为差异 | 典型场景 |
| --- | --- | --- | :---: | :---: | :---: | :---: | --- |
| **BatchNorm (BN)** | `(B, C, H, W)` | `(B, H, W)`（每个通道跨批跨空间） | 是 | 是 | 是 | 训练用批统计，评估用滑动统计 | 大批量 CNN 图像分类 |
| **InstanceNorm (IN)** | `(B, C, H, W)` | `(H, W)`（单图单通道内部） | 否 | 是 | 否 | 无差异 | 图像风格迁移 |
| **GroupNorm (GN)** | `(B, C, H, W)` | `(C/G, H, W)`（单图内每组通道） | 否 | 是 | 否 | 无差异 | 小批量目标检测、分割 |
| **LayerNorm (LN)** | `(B, T, D)` | `(D,)`（单样本单位置全部特征） | 否 | 是 | 否 | 无差异 | Transformer、BERT、GPT-2 |
| **RMSNorm** | `(B, T, D)` | `(D,)`（仅算均方根，无均值） | 否 | 否 | 否 | 无差异 | Llama / Qwen 等现代大模型 |

> [!question]- 思考 · 把模型中的 `BatchNorm` 换成 `LayerNorm` 后，`model.eval()` 还会改变归一化层的计算逻辑吗？
> 不会。`LayerNorm`（以及 `IN`、`GN`、`RMSNorm`）不跨样本统计，也不维护 `running_mean` / `running_var`。评估期仍需调用 `model.eval()`，原因在于关闭 `Dropout` 等其他依赖模式的层。

---

## 4　残差连接、FFN 与 Pre-Norm Transformer Encoder Block

把多头自注意力、序列归一化、两层前馈网络（FFN）和残差连接组合在一起，就得到了标准 **Pre-Norm Transformer Encoder Block**。每个子层外都包裹着：

$$x_{\text{out}} = x + \operatorname{SubLayer}(\operatorname{Norm}(x))$$

- **残差连接（Residual Connection）**：加法操作在反向传播时将梯度直接以权重 `1` 传回输入端，缓解深层堆叠时的梯度消失；同时强制要求 `SubLayer` 的输入与输出维度完全一致（均为 `d_model`）。
- **Pre-Norm vs Post-Norm**：先归一化再进子层（Pre-Norm）能保持残差主干不被缩放，深层网络梯度流更稳定，现代大模型普遍采用 Pre-Norm（可选用 `LayerNorm` 或 `RMSNorm`）。
- **位置前馈网络（FFN）**：独立作用在每个 token 位置上的两层 MLP（`d_model -> d_ff -> d_model`），通常将中间维度放大到 `2–4` 倍以增强非线性变换能力。

```python
import math
import torch
import torch.nn as nn

class MiniMultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, T, D = x.shape
        Q = self.W_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)
        out = (torch.softmax(scores, dim=-1) @ V).transpose(1, 2).contiguous().view(B, T, D)
        return self.W_o(out)

class EncoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MiniMultiHeadAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x

torch.manual_seed(11)
block = EncoderBlock(d_model=16, n_heads=4, d_ff=32)
x = torch.randn(2, 5, 16, requires_grad=True)
out = block(x)
out.sum().backward()
print("out shape:", tuple(out.shape))
print("input grad finite:", bool(torch.isfinite(x.grad).all().item()))
print("input grad norm:", round(x.grad.norm().item(), 4))
```

```text
out shape: (2, 5, 16)
input grad finite: True
input grad norm: 12.9372
```

---

## 5　留给下篇的问题与自检

现在我们已经搭好了双向编码的 `EncoderBlock`，能够并行读取整条投篮事件流并提取带位置感知的全局上下文。但到了解码器一侧，问题变了：生成目标序列时，训练阶段已知整条正确答案，希望能一次前向并行计算所有位置；可同时又绝对不能让第 2 个位置偷看到第 4 个位置的未来答案。

下一篇 [[P4_03 因果掩码、Encoder-Decoder 与 Transformer 三大架构]] 将引入**因果掩码（Causal Mask）**，在本地 CPU 上实训完整微型 `Encoder-Decoder` 完成投篮事件流转换。

> [!question]- 自检 1 · 在多头注意力的视图变换中，哪一步导致 `is_contiguous()` 变为 `False`？为什么后续必须调用 `.contiguous()`？
> 执行 `transpose(1, 2)` 交换 `T` 和 `H` 两个维度后，张量元数据里的 `stride` 被重排，逻辑相邻元素在物理内存中不再连续，因此 `is_contiguous()` 为 `False`。随后的 `view(B, T, D)` 要求不拷贝内存直接合并相邻维度，必须先用 `.contiguous()` 重新排布物理存储。

> [!question]- 自检 2 · 不加位置编码的自注意力网络能区分 `["2pt", "3pt"]` 和 `["3pt", "2pt"]` 吗？
> 不能。无位置编码、无掩码的自注意力满足置换等变性，交换输入顺序只会让对应位置的输出同步交换，模型无法感知绝对或相对词序。

> [!question]- 自检 3 · 对比 `LayerNorm` 与 `RMSNorm`，`RMSNorm` 省去了哪两项操作/参数？
> 省去了**减去均值**的计算以及对应的可学习平移偏置 **$\beta$**，只计算均方根做缩放并乘以可学习参数 $\gamma$。

> [!question]- 自检 4 · 残差连接 `x + SubLayer(Norm(x))` 对 `SubLayer` 的输入输出形状有什么硬性约束？
> 必须完全一致（均为 `(B, T, d_model)`），否则无法逐元素相加。若某层想改变维度，必须先加一个线性投影把残差支路也映射到同一维度。

---

[[P4_01 从定长压缩瓶颈到注意力机制：Bahdanau、Cross 与 Self-Attention]] ← [[00 总览与学习地图]] → [[P4_03 因果掩码、Encoder-Decoder 与 Transformer 三大架构]]
配套索引：[[98 原课索引与实验出处]] ｜ [[99 术语与概念速查词典]]
