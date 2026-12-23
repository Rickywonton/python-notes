---
title: "P3_01 为什么图像不用 MLP：卷积运算、通道机制与手写 Conv2d"
stage: 模块五 · 项目三 卷积识别与训练诊断
tags: [CNN, 卷积, Conv2d, 通道, 权重共享, im2col]
prerequisites:
  - "[[P2_04 痛点重构（下）：优化器、断点续训、PyTorch 对齐与实战]]"
course_ref: zh/ch5-cnn/ch5.1-ch5.3
---

# P3_01 为什么图像不用 MLP：卷积运算、通道机制与手写 Conv2d

> [!note] 项目三 · 第 1 / 4 篇
> [[P2_04 痛点重构（下）：优化器、断点续训、PyTorch 对齐与实战]] ← [[00 总览与学习地图|学习地图]] → [[P3_02 池化、LeNet 与同预算对照实验：CNN 到底赢在哪里]]

## 承接上篇与本篇问题拆解

项目二已经搭通完整的 MLP 训练、验证与断点续训系统，但在测试阶段暴露了一个结构性缺陷：同一笔画向右平移一格后，固定像素位置的线性权重得分骤降。需要澄清的是，把二维图像展平成一维向量本身在数学上是**可逆的重排**，并不会销毁像素数值或邻接信息；朴素 MLP 真正的结构性弱点在于 `nn.Linear` 缺乏**局部连接**与**跨位置权重共享**——每个绝对像素坐标都绑定了自己独立的权重，笔画右移一格就会撞上从未见过的权重。

| 要解决的问题 | 核心切入点 | 验收标准 |
| --- | --- | --- |
| 同一竖线右移一格，固定权重为何失分？ | 对比固定点积与滑动共享规则，量化 `Conv2d` 与等效 `Linear` 的参数量 | 算出两者精确参数量差距，说清局部感受野与权重共享的作用 |
| 多通道图像与多卷积核怎么对齐形状？ | 从 4D 张量 `(B, C, H, W)` 推导出输出尺寸公式与跨通道求和加偏置规则 | 手算一个 2 通道 3×3 卷积输出值，确认偏置只加一次 |
| 怎样确认自己理解了底层计算？ | 纯索引循环手写多通道 `my_conv2d`，并用 `unfold` 观察 `im2col` 矩阵乘 | 与 `nn.Conv2d` 共享同一份 `float64` 权重，最大误差 `< 1e-12` |

---

## 1　竖线右移一格：固定权重为何失分，滑动规则为何找回

把一张 3×3 黑白图按行拉平为 9 个数。竖线在中间时，像素为 `[0, 1, 0, 0, 1, 0, 0, 1, 0]`；向右平移一格后，像素变为 `[0, 0, 1, 0, 0, 1, 0, 0, 1]`。先运行下面这段对比代码：

```python
w = [0, 1, 0, 0, 1, 0, 0, 1, 0]
center = [0, 1, 0, 0, 1, 0, 0, 1, 0]
right = [0, 0, 1, 0, 0, 1, 0, 0, 1]

for name, image in (("center", center), ("right", right)):
    fixed = sum(x * a for x, a in zip(image, w))
    by_col = [sum(image[c::3]) for c in range(3)]
    print(f"{name:6s} | fixed={fixed} | by_col={by_col} | max={max(by_col)}")
```

```text
center | fixed=3 | by_col=[0, 3, 0] | max=3
right  | fixed=0 | by_col=[0, 0, 3] | max=3
```

`fixed` 把权重绑定在绝对索引 `1, 4, 7` 上。竖线刚移到索引 `2, 5, 8`，固定权重就从 `3` 掉到 `0`。而 `by_col` 在每一列上复用同一条规则“把这一列的 3 个像素相加”，无论竖线出现在第几列，峰值都保持 `3`。

把“同一条规则在不同空间位置重复计算”推广到二维图像，就是卷积层的两个核心假设：

- **局部连接（Local Connectivity）**：判断边缘、角点、竖线只需要观察局部小窗口（例如 $3\times 3$），不必每个输出神经元都连向整张图。
- **权重共享（Weight Sharing）**：同一组小窗口权重在整张图像上滑动复用。左上角检测竖线的核，也会原封不动地去右下角检测竖线。

### 参数量差距到底有多大？

假设输入是一张 `3 × 32 × 32` 的彩色图像（3 个通道，高 32，宽 32），希望得到 `16 × 32 × 32` 的特征图。如果用 `Linear` 层直接映射展平后的 `3072` 维到 `16384` 维，再对比 `Conv2d(3, 16, kernel_size=3, padding=1)`：

```python
import torch
import torch.nn as nn

conv = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
fc = nn.Linear(in_features=3 * 32 * 32, out_features=16 * 32 * 32)

conv_params = sum(p.numel() for p in conv.parameters())
fc_params = sum(p.numel() for p in fc.parameters())

print(f"Conv2d params: {conv_params:,}")
print(f"Linear params: {fc_params:,}")
print(f"Ratio (Linear / Conv2d): {fc_params / conv_params:,.2f}x")
```

```text
Conv2d params: 448
Linear params: 50,348,032
Ratio (Linear / Conv2d): 112,384.00x
```

`Conv2d` 的参数量与图像高宽 $H, W$ **完全无关**：$16 \times (3 \times 3 \times 3) + 16 = 448$。等效 `Linear` 的参数量则是 $3072 \times 16384 + 16384 = 50{,}348{,}032$，相差超过 11 万倍。如果图像分辨率升到 `224 × 224`，`Linear` 仅一层就会占满几十 GB 显存，而同一个 `3 × 3` 卷积核依然只有 448 个参数。

> [!question]- 思考 · 如果把 `Conv2d` 的 `padding` 改成 `0`，它的参数量会变吗？
> 不会。`padding` 只改变输入四周补零的圈数，从而改变输出特征图的高和宽，不改变卷积核形状 `(C_out, C_in, K_h, K_w)` 和偏置形状 `(C_out,)`，参数量仍然是 `448`。

---

## 2　4D 张量、输出尺寸公式与多通道乘加规则

在 PyTorch 视觉模型中，图像特征和卷积核统一使用 4D 张量表示：

| 张量 | 形状约定 | 维度含义 |
| --- | --- | --- |
| 输入特征图 `x` | `(B, C_in, H_in, W_in)` | 批量大小 `B`、输入通道数 `C_in`、高 `H_in`、宽 `W_in` |
| 卷积核权重 `weight` | `(C_out, C_in, K_h, K_w)` | 输出通道数（核个数）`C_out`、输入通道数 `C_in`、核高 `K_h`、核宽 `K_w` |
| 偏置 `bias` | `(C_out,)` | 每个输出通道对应 1 个标量偏置 |
| 输出特征图 `out` | `(B, C_out, H_out, W_out)` | 每个输出通道是一张二维特征响应图 |

### 输出尺寸公式推导

设输入高度为 $H_{\text{in}}$，上下各补 $p$ 圈零（`padding=p`），补零后有效高度为 $H_{\text{in}} + 2p$。卷积核高度为 $k$，每次移动步幅为 $s$（`stride=s`）。

核的起始位置在 $0$ 时覆盖 $[0, k-1]$；向右/向下移动 $t$ 次后覆盖 $[t \cdot s,\, t \cdot s + k - 1]$。只要末尾索引不超过补零后的最大索引 $H_{\text{in}} + 2p - 1$，窗口就合法：

$$
t \cdot s + k - 1 \le H_{\text{in}} + 2p - 1 \implies t \le \frac{H_{\text{in}} + 2p - k}{s}
$$

由于 $t$ 从 $0$ 开始取整数，合法位置总数就是：

$$
H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2p - k}{s} \right\rfloor + 1
$$

宽度 $W_{\text{out}}$ 同理。向下取整 $\lfloor \cdot \rfloor$ 意味着：当末尾剩余像素不够放下一个完整核时，多余像素会被丢弃。

```python
import torch
import torch.nn as nn

cases = [
    (5, 3, 0, 1),   # 无补零，步幅 1
    (5, 3, 1, 1),   # 同尺寸 (same) 卷积
    (6, 3, 0, 2),   # 不能整除，触发向下取整
    (32, 5, 2, 2),  # 步幅 2 下采样
]

for h_in, k, p, s in cases:
    formula = (h_in + 2 * p - k) // s + 1
    x = torch.zeros(1, 1, h_in, h_in)
    y = nn.Conv2d(1, 1, kernel_size=k, padding=p, stride=s)(x)
    print(f"H={h_in:2d}, k={k}, p={p}, s={s} | formula={formula:2d} | actual={y.shape[2]:2d}")
```

```text
H= 5, k=3, p=0, s=1 | formula= 3 | actual= 3
H= 5, k=3, p=1, s=1 | formula= 5 | actual= 5
H= 6, k=3, p=0, s=2 | formula= 2 | actual= 2
H=32, k=5, p=2, s=2 | formula=16 | actual=16
```

### 多输入通道：跨通道乘加求和，再统一加一次偏置

初学者最容易混淆的地方在于：输入有 `C_in` 个通道时，输出并不是 `C_in × C_out` 张图，而是恰好 `C_out` 张图。计算单个输出位置 $(b, c_{\text{out}}, i, j)$ 时：

$$
\text{out}[b, c_{\text{out}}, i, j] = \text{bias}[c_{\text{out}}] + \sum_{c_{\text{in}}=0}^{C_{\text{in}}-1} \sum_{u=0}^{K_h-1} \sum_{v=0}^{K_w-1} x_{\text{pad}}[b, c_{\text{in}}, i \cdot s + u,\, j \cdot s + v] \cdot W[c_{\text{out}}, c_{\text{in}}, u, v]
$$

关键细节有两条：
1. **输入通道维是被求和消掉的**：一个输出通道对应的卷积核是三维块 `(C_in, K_h, K_w)`，它同时看所有输入通道，把乘积全部累加进同一个标量。
2. **偏置只加一次**：`bias[c_out]` 在所有输入通道之和算完后统一加上，而不是每个输入通道各加一次。

先手算一个极小例子：`C_in = 2, C_out = 1, K = 2×2, p = 0, s = 1`，输入高宽也是 `2×2`，所以输出只有 `1×1` 一个数。
- 通道 0 输入 `[[1, 2], [3, 4]]`，对应核 `[[1, 0], [0, 1]]`，乘加得 $1\times1 + 2\times0 + 3\times0 + 4\times1 = 5$。
- 通道 1 输入 `[[1, 1], [1, 1]]`，对应核 `[[2, -1], [0, 3]]`，乘加得 $2 - 1 + 0 + 3 = 4$。
- 偏置 `bias = [10]`。
- 跨通道合并后只加一次偏置：$5 + 4 + 10 = 19$。

> [!question]- 思考 · 若 `x` 的形状是 `(4, 3, 28, 28)`，经 `nn.Conv2d(3, 8, kernel_size=3, padding=1)` 后，权重张量的元素总数与输出张量形状各是多少？
> 权重形状为 `(8, 3, 3, 3)`，元素总数 $8 \times 3 \times 3 \times 3 = 216$（另加 8 个偏置共 224 个参数）；输出形状为 `(4, 8, 28, 28)`。输入通道 `3` 被求和消去，输出通道由核的个数 `8` 决定。

---

## 3　纯索引循环手写多通道 `my_conv2d` 并与 PyTorch 对齐

下面用纯张量索引循环实现多通道 `my_conv2d`，明确支持 `stride`、`padding` 与 `bias`。为了做高精度数值对齐，统一使用 CPU + `float64`，并把 `nn.Conv2d` 的同一份 `weight` 和 `bias` 直接传入 `my_conv2d`。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def my_conv2d(x, weight, bias=None, stride=1, padding=0):
    b_size, c_in, h_in, w_in = x.shape
    c_out, w_c_in, k_h, k_w = weight.shape
    assert c_in == w_c_in, "in_channels mismatch"

    if padding > 0:
        x_pad = torch.zeros(
            (b_size, c_in, h_in + 2 * padding, w_in + 2 * padding),
            dtype=x.dtype,
            device=x.device,
        )
        x_pad[:, :, padding : padding + h_in, padding : padding + w_in] = x
    else:
        x_pad = x

    h_out = (h_in + 2 * padding - k_h) // stride + 1
    w_out = (w_in + 2 * padding - k_w) // stride + 1
    out = torch.zeros((b_size, c_out, h_out, w_out), dtype=x.dtype, device=x.device)

    for b in range(b_size):
        for co in range(c_out):
            for i in range(h_out):
                h_start = i * stride
                for j in range(w_out):
                    w_start = j * stride
                    acc = torch.zeros((), dtype=x.dtype, device=x.device)
                    for ci in range(c_in):
                        patch = x_pad[b, ci, h_start : h_start + k_h, w_start : w_start + k_w]
                        acc = acc + (patch * weight[co, ci]).sum()
                    if bias is not None:
                        acc = acc + bias[co]
                    out[b, co, i, j] = acc
    return out

torch.manual_seed(0)
x = torch.randn(2, 3, 7, 6, dtype=torch.float64)
conv = nn.Conv2d(3, 4, kernel_size=(3, 2), stride=2, padding=1, bias=True).double()

with torch.no_grad():
    y_ref = conv(x)
    y_my = my_conv2d(x, conv.weight, conv.bias, stride=2, padding=1)

max_err = (y_ref - y_my).abs().max().item()
print(f"output shape: {tuple(y_my.shape)}")
print(f"max abs error: {max_err:.3e}")
print(f"pass (< 1e-12): {max_err < 1e-12}")
```

```text
output shape: (2, 4, 4, 4)
max abs error: 4.441e-16
pass (< 1e-12): True
```

最大绝对误差为 `4.441e-16`，处于 `float64` 浮点舍入噪声量级，证明循环里的补零、步幅、跨通道累加和单次偏置与 `nn.Conv2d` 完全等价。

> [!tip]- 随堂动手 · 先预测 → 改一行 → 看输出 → 解释原因
> **实验目标**：验证 `padding` 对输出形状与对齐误差的影响。
> 1. **先预测**：把上面测试代码里 `nn.Conv2d` 与 `my_conv2d` 两处的 `padding=1` 都改成 `padding=0`（其余 `x=(2, 3, 7, 6)`、`kernel_size=(3, 2)`、`stride=2` 不变），输出形状会从 `(2, 4, 4, 4)` 变成什么？参数量会变吗？
> 2. **改一行**：将两处 `padding=1` 改为 `padding=0` 后重跑脚本。
> 3. **看输出**：输出形状变为 `(2, 4, 3, 3)`，最大绝对误差仍 `< 1e-12`（`float64` 舍入量级），参数量保持不变。
> 4. **解释原因**：按公式 $H_{\text{out}} = \lfloor(7 + 0 - 3)/2\rfloor + 1 = 3$、$W_{\text{out}} = \lfloor(6 + 0 - 2)/2\rfloor + 1 = 3$；`padding` 只改变输入外围补零圈数，不改变卷积核 `(C_out, C_in, K_h, K_w)` 与偏置 `(C_out,)` 的尺寸。

顺带核对一下我们刚才手算的 2 通道例子：

```python
import torch

x = torch.tensor(
    [[[[1.0, 2.0], [3.0, 4.0]], [[1.0, 1.0], [1.0, 1.0]]]],
    dtype=torch.float64,
)
w = torch.tensor(
    [[[[1.0, 0.0], [0.0, 1.0]], [[2.0, -1.0], [0.0, 3.0]]]],
    dtype=torch.float64,
)
b = torch.tensor([10.0], dtype=torch.float64)

y = torch.nn.functional.conv2d(x, w, b)
print("manual check shape:", tuple(y.shape), "value:", y.item())
```

```text
manual check shape: (1, 1, 1, 1) value: 19.0
```

> [!note] 工程补充：真实框架为何不用多层 Python 循环？
> 四层嵌套循环直观但极慢。底层算子通常采用 **`im2col`**（把每个滑动窗口拉成一列，拼接成大矩阵）再调用高度优化的矩阵乘法（GEMM），或使用 Winograd/FFT 等算法。在 PyTorch 中，`F.unfold` 就实现了 `im2col` 展开。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(1)
x = torch.randn(2, 3, 7, 6, dtype=torch.float64)
conv = nn.Conv2d(3, 4, kernel_size=3, stride=1, padding=1, bias=True).double()

with torch.no_grad():
    y_ref = conv(x)
    # cols 形状: (B, C_in * K_h * K_w, L), 其中 L = H_out * W_out
    cols = F.unfold(x, kernel_size=3, padding=1, stride=1)
    w_mat = conv.weight.view(4, -1)  # (C_out, C_in * K_h * K_w)
    y_mat = w_mat @ cols + conv.bias.view(1, -1, 1)
    y_im2col = y_mat.view(2, 4, 7, 6)

print("unfold cols shape:", tuple(cols.shape))
print("im2col max abs error:", f"{(y_ref - y_im2col).abs().max().item():.3e}")
```

```text
unfold cols shape: (2, 27, 42)
im2col max abs error: 4.441e-16
```

> [!question]- 思考 · 对比 `nn.Conv2d` 与 `im2col` 展开后的 `cols`，`L = 42` 与 `27` 分别代表什么？
> `27 = 3 × 3 × 3` 是单个滑动窗口跨 3 个输入通道展平后的元素数；`42 = 7 × 6` 是输出特征图上的空间位置总数 `H_out × W_out`。展开后，整批卷积一次矩阵乘法就能算完。

---

## 4　篇末自检题

> [!question]- 自检 1 · 把灰度图 `1 × 28 × 28` 送入 `nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=0)`，输出形状与参数量各是多少？
> 输出高宽为 $\lfloor(28 + 0 - 5)/1\rfloor + 1 = 24$，形状是 `(B, 6, 24, 24)`。权重参数 $6 \times 1 \times 5 \times 5 = 150$，偏置参数 `6`，总计 `156` 个参数。

> [!question]- 自检 2 · 如果在手写 `my_conv2d` 时误把 `if bias is not None: acc = acc + bias[co]` 放进 `for ci in range(c_in):` 循环内，结果会偏离多少？
> 当 `c_in > 1` 时，偏置会被重复加上 `c_in` 次，输出比正确值多出 `(c_in - 1) * bias[co]`。

> [!question]- 自检 3 · 数学意义上的“卷积”会先把核翻转 180°，而 PyTorch `nn.Conv2d` 实际做的是不翻转的互相关（Cross-Correlation）。这对可学习权重有什么影响？
> 没有任何表达能力损失。因为卷积核的每个权重都是训练学出来的，不翻转和翻转 180° 只相差一组索引映射，优化器会直接学出对应方向的参数。

> [!question]- 自检 4 · 为什么说卷积层具有“平移等变性”而不是“平移不变性”？
> 输入中的竖线向右移 1 格，特征图里的竖线响应峰也跟着向右移 1 格，这叫**平移等变**（输出随输入同步平移）。想要整张图的分类结果在目标小幅平移后保持不变，还需要后续的池化下采样或全局汇聚层来逐步压缩空间坐标。

---

## 本篇收束与下文衔接

本篇从“竖线右移一格”的失分现象出发，量化了 `Conv2d` 与等效 `Linear` 的参数量差异（448 vs 50,348,032），推导了 4D 输出尺寸公式与跨通道求和单次加偏置规则，并用纯索引循环与 `im2col` 两种方式将误差对齐到 `4.441e-16`。

但卷积层默认保留了较大的空间分辨率（如 `32×32` 或 `28×28`）。下一步需要解决三个问题：怎样通过池化压缩特征图、经典的 `LeNet` 如何从 4D 特征图一路接入分类头、以及在**相同训练预算**下 CNN 相比 MLP 到底赢在哪里。

---

[[P2_04 痛点重构（下）：优化器、断点续训、PyTorch 对齐与实战]] ← [[00 总览与学习地图|学习地图]] → [[P3_02 池化、LeNet 与同预算对照实验：CNN 到底赢在哪里]] ｜ [[98 原课索引与实验出处]] ｜ [[99 术语与概念速查词典]]
