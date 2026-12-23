---
title: "P1_04 从单数到批量矩阵、张量底层内存与 MiniTensor 对齐"
stage: 模块三 · 项目一：投篮机学会计分
tags: [线性代数, 张量, Storage, Stride, 广播, Dispatcher, MiniTensor]
prerequisites:
  - "[[P1_03 手写标量自动微分引擎与 PyTorch Autograd 对照]]"
course_ref: zh/ch2-pytorch-basics/ch2.0-ch2.2
---

# P1_04 从单数到批量矩阵、张量底层内存与 MiniTensor 对齐

> [!note] 项目一 · 第 4 / 4 篇
> [[P1_03 手写标量自动微分引擎与 PyTorch Autograd 对照]] ← [[00 总览与学习地图|学习地图]] → [[P2_01 线性坍缩、ReLU 与稳定交叉熵：让模型学会弯折边界]]
> 配套索引：[[98 原课索引与实验出处]] ｜ [[99 术语与概念速查词典]]

上一篇 [[P1_03 手写标量自动微分引擎与 PyTorch Autograd 对照]] 的标量 `Value` 一次只能算 1 个数字。现实中的投篮记录不止一个特征：一名球员既有两分球命中数、三分球命中数，也有罚球命中数；一场比赛还要同时给多名球员、按多套评分规则计算得分。如果还用标量循环一个一个算，既写得繁琐又跑得极慢。

本篇完成三件事：从零补齐批量计算所需的线性代数、掀开 PyTorch `Tensor` 的物理内存与算子分发机制、把 `Value` 升级为张量版 **`MicroTorch v0.2`（`MiniTensor`）** 并与 PyTorch `float64` 数值对齐到 `< 1e-12`。

## 本篇目标与问题拆解

| 要解决的问题 | 核心结论 | 检验方式 |
| --- | --- | --- |
| 多特征多样本怎么用数组组织？ | 区分数学特征维数与数组阶数 `ndim`，严防 `(3,)`、`(1,3)`、`(3,1)` 混淆 | 打印 `ndim` 与 `shape` |
| 如何把多项特征算成总分并只比较方向？ | 点积算加权总分；L2 范数 + 余弦相似度严格证明负梯度 $\cos\alpha=-1$ | 实测负梯度余弦值等于 `-1.0` |
| 多人多规则如何一次算完？量纲不同怎么办？ | 矩阵乘法推出 $Y = XW^\top + b$；按列标准化（防常数列除零，验证沿用训练统计量） | 手算并验证形状与标准化 |
| 一维物理内存如何零拷贝转置与广播？ | `untyped_storage()` + `shape`/`stride`/`offset`；`dtype`/`device`/Dispatcher 路由 | 实测 `flat_idx`、`view` 报错、`stride=0` 与 `_version` |
| 标量 `Value` 升级张量 `MiniTensor` 多了啥？ | 新增广播逆操作 `_unbroadcast` 与 2D 矩阵反传公式 | 共享 `float64` 数组与 PyTorch 误差 `< 1e-12` |

## 1　数组维度：`ndim`、`shape` 与特征维数

初学者最容易把两个“维度”混为一谈：
- **张量阶数（`ndim`）**：这个数组有几根下标轴（标量 `0`、向量 `1`、矩阵 `2`、更高维叫张量）；
- **特征维数**：一条样本向量里有几个特征数字（例如两分、三分、罚球共 3 个特征）。

同时务必分清 `(3,)`（一维向量）、`(1, 3)`（1 行 3 列的二维行向量）和 `(3, 1)`（3 行 1 列的二维列向量），它们的 `shape` 与后续广播行为完全不同。

```python
import numpy as np

s = np.array(5.0)                     # 0D 标量
v1 = np.array([4.0, 2.0, 1.0])        # 1D 向量，特征维数=3
v_row = np.array([[4.0, 2.0, 1.0]])   # 2D 行矩阵
v_col = np.array([[4.0], [2.0], [1.0]]) # 2D 列矩阵

for name, arr in [("s", s), ("v1", v1), ("v_row", v_row), ("v_col", v_col)]:
    print(f"{name:5s} | ndim={arr.ndim} | shape={arr.shape}")
```

```text
s     | ndim=0 | shape=()
v1    | ndim=1 | shape=(3,)
v_row | ndim=2 | shape=(1, 3)
v_col | ndim=2 | shape=(3, 1)
```

## 2　点积、L2 范数与余弦相似度（回扣 `P1_02` 负梯度证明）

假设一位球员命中 `[4 个两分, 2 个三分, 1 个罚球]`，记为向量 $\mathbf{x} = [4, 2, 1]$；评分规则为 `[2, 3, 1]`，记为权重向量 $\mathbf{w} = [2, 3, 1]$。把对应位置相乘再相加，就是**点积（Dot Product）**：

$$\mathbf{x} \cdot \mathbf{w} = \sum_{i} x_i w_i = 4 \times 2 + 2 \times 3 + 1 \times 1 = 15$$

点积既包含“长度（大小）”又包含“方向夹角”。定义向量的 **L2 范数（长度）** 为 $\|\mathbf{a}\|_2 = \sqrt{\sum_i a_i^2}$，**余弦相似度**剥离掉长度，只度量两向量夹角 $\alpha$ 的方向一致性：

$$\cos \alpha = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|_2 \, \|\mathbf{b}\|_2} \in [-1, 1]$$

当 $\cos\alpha = 1$ 时同向，当 $\cos\alpha = 0$ 时垂直，当 $\cos\alpha = -1$ 时完全反向。

### 补齐 `P1_02` 的严格证明：为什么负梯度是下降最陡的方向？

对任意长度固定为 $\varepsilon > 0$ 的微小步长向量 $\Delta \boldsymbol{\theta}$（即 $\|\Delta\boldsymbol{\theta}\|_2 = \varepsilon$），一阶变化量为点积：

$$\Delta L \approx \nabla L \cdot \Delta \boldsymbol{\theta} = \|\nabla L\|_2 \, \varepsilon \, \cos \alpha$$

由于 $\|\nabla L\|_2$ 与 $\varepsilon$ 都为正，想让 $\Delta L$ 尽可能负（下降最快），只需让 $\cos \alpha$ 取最小值 **`-1`**，也就是让 $\Delta \boldsymbol{\theta}$ **指向 $-\nabla L$ 的方向**。

```python
import numpy as np

x = np.array([4.0, 2.0, 1.0])
w = np.array([2.0, 3.0, 1.0])
dot_xw = float(np.dot(x, w))

# 验证负梯度方向 cos(alpha) = -1
grad = np.array([3.0, -4.0])
step_neg = -0.1 * grad
step_orth = np.array([4.0, 3.0]) * 0.1
step_pos = 0.1 * grad

def cos_sim(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

print(f"点积 x·w = {dot_xw:.1f}")
print(f"cos(grad, -0.1*grad) = {cos_sim(grad, step_neg):.6f}")
print(f"cos(grad, orth)      = {cos_sim(grad, step_orth):.6f}")
print(f"cos(grad, +0.1*grad) = {cos_sim(grad, step_pos):.6f}")
```

```text
点积 x·w = 15.0
cos(grad, -0.1*grad) = -1.000000
cos(grad, orth)      = 0.000000
cos(grad, +0.1*grad) = 1.000000
```

## 3　矩阵乘法、$Y = XW^\top + b$ 与按列标准化

当有 `B=2` 名球员（按行存成矩阵 $X$，形状 `(B, D_in)`），以及 `D_out=2` 套独立计分规则（每行存一套规则的权重，构成矩阵 $W$，形状 `(D_out, D_in)`）：

- **矩阵乘法 `@`**：要求左侧列数等于右侧行数（内维度对齐），`(m, k) @ (k, n) -> (m, n)`；一般不满足交换律（`A @ B != B @ A`）。
- 为让 `X` 形状 `(B, D_in)` 与 `W` 形状 `(D_out, D_in)` 的内维度对齐，必须把 `W` 转置成 `W.T`（形状 `(D_in, D_out)`），于是得到深度学习中最常见的线性层公式：

$$Y = X W^\top + b \qquad \text{形状: } (B, D_{\text{in}}) @ (D_{\text{in}}, D_{\text{out}}) + (D_{\text{out}},) \to (B, D_{\text{out}})$$

### 跑代码前先手算一个格子

拿下面示例里的第 1 位球员 `X_train[0] = [4, 2, 100]`：
- **规则 1（`Y[0, 0]`）**：权重 `W[0] = [2, 3, 0]`、偏置 `b[0] = 0`。对应相乘再相加再加偏置：`4×2 + 2×3 + 100×0 + 0 = 14.0`。
- **轮到你填规则 2（`Y[0, 1]`）**：权重 `W[1] = [1, 1, 0]`、偏置 `b[1] = 0.5`，算出 `4×1 + 2×1 + 100×0 + 0.5 = ?`（下面运行输出的第一行会揭晓答案 `[14., 6.5]`）。
- **广播预测**：如果只把 `b[1]` 改大 `1.0`（`b[0]` 不变），输出矩阵 `Y` 里的哪些格子会跟着加 `1.0`？（答案：**第 2 整列 `Y[:, 1]`**，即所有样本的规则 2 得分——这就是下面要讲的广播。）

### 按列标准化（防量纲失衡与防数据泄漏）

如果第 1 列特征是“命中次数（1~10）”，第 2 列特征是“比赛时长毫秒数（10000~60000）”，两列尺度相差几千倍会让损失地形变得极度狭长、梯度下降震荡难收敛。通常按**每一列特征**做标准化（`axis=0, keepdims=True`）：

$$X_{\text{norm}} = \frac{X - \mu_{\text{train}}}{\sigma_{\text{train}}}$$

两个工程纪律：
1. 若某列所有样本取值完全相同（常数列，`std == 0`），直接除以 `std` 会得到 `NaN`，必须把该列分母替换成 `1.0`；
2. **验证集必须沿用训练集的 `mean` 和 `std`**，绝不能用验证集自己重新算统计量（否则既破坏同尺度约定又泄露分布信息）。

```python
import numpy as np

X_train = np.array([
    [4.0, 2.0, 100.0],
    [2.0, 1.0, 100.0],
    [6.0, 3.0, 100.0],
])
X_val = np.array([[5.0, 2.5, 100.0]])

W = np.array([
    [2.0, 3.0, 0.0],   # 规则1：常规得分
    [1.0, 1.0, 0.0],   # 规则2：总命中数
])
b = np.array([0.0, 0.5])

Y = X_train @ W.T + b
print(f"Y shape={Y.shape}\n{Y}")

mean = X_train.mean(axis=0, keepdims=True)
std = X_train.std(axis=0, keepdims=True)
safe_std = np.where(std == 0.0, 1.0, std)
X_train_norm = (X_train - mean) / safe_std
X_val_norm = (X_val - mean) / safe_std
print(f"训练集标准化均值={X_train_norm.mean(axis=0).round(3).tolist()}")
print(f"验证集标准化结果={X_val_norm.round(3).tolist()}")
```

```text
Y shape=(3, 2)
[[14.   6.5]
 [ 7.   3.5]
 [21.   9.5]]
训练集标准化均值=[0.0, 0.0, 0.0]
验证集标准化结果=[[0.612, 0.612, 0.0]]
```

## 4　掀开 PyTorch Tensor 底层：Storage、Stride、广播与 Dispatcher

物理内存永远只是一维连续长条（PyTorch 中叫 **`untyped_storage()`**）。多维张量之所以能做**零拷贝**切片、转置和广播，全靠挂在头部的三个元数据：`shape`、`stride`（步幅）与 `storage_offset`（起始偏移）。

任意逻辑下标 `(i_0, i_1, ...)` 对应到一维物理内存的公式是：

$$\text{flat\_idx} = \text{offset} + \sum_{k} i_k \cdot \text{stride}_k$$

```python
import torch

x = torch.arange(6).reshape(2, 3)
xt = x.transpose(0, 1)

print(f"x  shape={tuple(x.shape)} stride={x.stride()} contiguous={x.is_contiguous()}")
print(f"xt shape={tuple(xt.shape)} stride={xt.stride()} contiguous={xt.is_contiguous()}")
print(f"共享同一 Storage: {x.untyped_storage().data_ptr() == xt.untyped_storage().data_ptr()}")

# 手算 xt[2, 1] 对应的物理位置
flat_idx = xt.storage_offset() + 2 * xt.stride(0) + 1 * xt.stride(1)
print(f"xt[2, 1]={xt[2, 1].item()} | flat_idx={flat_idx} | storage读值={x.reshape(-1)[flat_idx].item()}")

# view 要求目标形状与当前 size 和 stride 兼容（并不严格要求 is_contiguous()==True）；reshape 必要时自动拷贝
try:
    xt.view(-1)
except RuntimeError as err:
    print(f"xt.view(-1) 报错: {str(err).splitlines()[0]}")
flat_copy = xt.contiguous().view(-1)
print(f"contiguous().view(-1) -> {flat_copy.tolist()} | reshape -> {xt.reshape(-1).tolist()}")

# 反例：非连续张量只要 stride 兼容，view(-1) 依然成功
s = torch.arange(12).reshape(3, 4)[:, ::2]
print(f"s shape={tuple(s.shape)} stride={s.stride()} contiguous={s.is_contiguous()} | s.view(-1)={s.view(-1).tolist()}")
```

```text
x  shape=(2, 3) stride=(3, 1) contiguous=True
xt shape=(3, 2) stride=(1, 3) contiguous=False
共享同一 Storage: True
xt[2, 1]=5 | flat_idx=5 | storage读值=5
xt.view(-1) 报错: view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces). Use .reshape(...) instead.
contiguous().view(-1) -> [0, 3, 1, 4, 2, 5] | reshape -> [0, 3, 1, 4, 2, 5]
s shape=(3, 2) stride=(4, 2) contiguous=False | s.view(-1)=[0, 2, 4, 6, 8, 10]
```

### 广播三规则与 `stride=0`

当两个张量形状不同但要逐元素运算时（例如 `(B, D_out) + (D_out,)`），PyTorch 按三条规则从**最右侧轴**对齐：
1. 若某一方阶数较短，在它的**左侧**补长度 `1`；
2. 每一对对齐的轴，要么长度相等，要么其中一方为 `1`；
3. 长度为 `1` 的轴会被逻辑上“拉伸”到另一方的长度——底层只需把该轴的 **`stride` 设为 `0`**，完全不复制内存。

### 原地操作（in-place）的两大陷阱

1. **共享存储污染**：切片或转置视图和原张量共用同一块内存，对视图做 `mul_()`、`add_()` 会连带篡改原张量；
2. **`_version` 破坏计算图**：带下划线 `_` 的原地修改会递增张量的版本号 `_version`。如果 Autograd 反向传播依赖该张量的前向旧值，PyTorch 会直接抛错拦住静默算错。

```python
import torch

mat = torch.ones(2, 3)
bias = torch.tensor([10.0, 20.0, 30.0])
expanded = bias.expand_as(mat)
print(f"广播 expanded.stride={expanded.stride()} 共享内存={expanded.untyped_storage().data_ptr() == bias.untyped_storage().data_ptr()}")

# 陷阱 1：原地修改视图污染原张量
base = torch.tensor([1.0, 2.0, 3.0, 4.0])
v = base[1:3]
v.mul_(10.0)
print(f"共享污染后 base={base.tolist()}")

# 陷阱 2：原地修改破坏 Autograd 所需前向值
t = torch.tensor([2.0, 3.0], requires_grad=True)
y = t * t
print(f"修改前 _version={t._version}")
with torch.no_grad():
    t.add_(1.0)
print(f"修改后 _version={t._version}")
try:
    y.sum().backward()
except RuntimeError as err:
    print(f"原地破坏计算图报错: {str(err).splitlines()[0]}")
```

```text
广播 expanded.stride=(0, 1) 共享内存=True
共享污染后 base=[1.0, 20.0, 30.0, 4.0]
修改前 _version=0
修改后 _version=1
原地破坏计算图报错: one of the variables needed for gradient computation has been modified by an inplace operation: [torch.FloatTensor [2]] is at version 1; expected version 0 instead. Hint: enable anomaly detection to find the operation that failed to compute its gradient, with torch.autograd.set_detect_anomaly(True, check_nan=False).
```

> [!tip]- 选读 · `dtype`、`device` 与 Dispatcher 分发心智模型
> 当你写下 `c = a + b` 时，PyTorch 会先经过**分发器（Dispatcher）**检查张量上的“调度键”：
> - **`Autograd` 层**：若任一输入 `requires_grad=True` 且当前处于梯度模式，先拦截记录 `grad_fn`，再向下层分发；
> - **`device` 后端**：按 `cpu`、`cuda` 等设备路由到对应硬件的底层内核（本机为 CPU，无 CUDA GPU，GPU 并行内核仅作概念说明）；
> - **`dtype` 分支**：按 `float32`、`float64`、`int64`、`bfloat16` 等数据类型选择对应算术指令。
>
> 这套“同一套 Python API + 按键路由底层内核”的设计，让 PyTorch 既用起来像 NumPy，又能无缝接入自动微分与 GPU 加速。

> [!question]- 思考 1 · 为什么 `torch.tensor([1.0, 2.0])` 默认 `dtype` 通常是 `float32`，而做精确数值对齐实验时我们统一改成 `float64`？
> `float32` 只有约 7 位有效十进制数字，多步矩阵乘加后舍入误差在 `1e-6` 量级；`float64` 有约 15~16 位有效数字，能把公式实现的误差检验压到 `< 1e-12`，一眼区分“浮点尾数噪声”和“公式写反了”。

## 5　`MicroTorch v0.2`：张量版 `MiniTensor` 与 PyTorch `float64` 对齐

把上一篇的标量 `Value` 升级为张量版 `MiniTensor`，核心只新增两道反向难题：

1. **广播逆操作 `_unbroadcast(grad, target_shape)`**：前向把一个偏置 `(D,)` 拉伸成 `(B, D)` 相当于把同一份梯度复制了 `B` 份；反向传播时必须**把前向拉伸复制出来的维度重新求和压缩回 `target_shape`**。
2. **2D 矩阵乘法反传（先按单元素链式法则推，再用形状做验算）**：
   不要靠“凑形状”猜公式——形状相同但变量写错时，维度检查根本拦不住。先盯住**单个权重元素**推导：以行规则线性层 $Y = X W^\top$ 为例（$X:(B, D_{\text{in}}),\ W:(D_{\text{out}}, D_{\text{in}}),\ Y:(B, D_{\text{out}})$），单个元素 $W_{j,k}$（第 $j$ 条规则的第 $k$ 个特征权重）只参与第 $j$ 列输出 $Y_{i,j} = \sum_r X_{i,r} W_{j,r}$，且同时被全部 $B$ 个样本用到。按多路径累加的链式法则：
   $$\frac{\partial L}{\partial W_{j,k}} = \sum_{i=0}^{B-1} \frac{\partial L}{\partial Y_{i,j}} \frac{\partial Y_{i,j}}{\partial W_{j,k}} = \sum_{i=0}^{B-1} \left(\frac{\partial L}{\partial Y}\right)_{i,j} X_{i,k} = \left[\left(\frac{\partial L}{\partial Y}\right)^\top X\right]_{j,k}$$
   推广到一般矩阵乘 $C = A @ B$（其中 $A:(m,k),\ B:(k,n),\ C:(m,n)$），同样逐元素求偏导后再拼回矩阵形式，并用形状做快速复核：
   $$\frac{\partial L}{\partial A} = \frac{\partial L}{\partial C} @ B^\top \quad (m,n)@(n,k)\to(m,k)$$
   $$\frac{\partial L}{\partial B} = A^\top @ \frac{\partial L}{\partial C} \quad (k,m)@(m,n)\to(k,n)$$

   注意后续项目二会出现的两种权重布局约定：
   - **列规则布局** $Y = X W$（`P2_02` 的 `NumpyLinear`）：$\frac{\partial L}{\partial W} = X^\top \frac{\partial L}{\partial Y}$；
   - **行规则布局** $Y = X W^\top$（PyTorch `nn.Linear` 与本篇 `MiniTensor`）：$\frac{\partial L}{\partial W} = \left(\frac{\partial L}{\partial Y}\right)^\top X$。

下面直接写出完整 `MiniTensor`（仍保持纯线性与基本算术，不提前引入 `ReLU`），并与 PyTorch `float64` 共享**同一份 NumPy 初始数组**核验前向损失与全部梯度误差 `< 1e-12`：

```python
import numpy as np
import torch

def _unbroadcast(grad, target_shape):
    out = np.asarray(grad, dtype=np.float64)
    # 1. 消去左侧新增的维度
    while out.ndim > len(target_shape):
        out = out.sum(axis=0)
    # 2. 压缩原长度为 1、前向被广播拉伸的维度
    for axis, (g_dim, t_dim) in enumerate(zip(out.shape, target_shape)):
        if t_dim == 1 and g_dim > 1:
            out = out.sum(axis=axis, keepdims=True)
    return out

def _acc(t, g):
    if not t.requires_grad:
        return
    g = np.asarray(g, dtype=np.float64)
    t.grad = g.copy() if t.grad is None else t.grad + g

class MiniTensor:
    def __init__(self, data, requires_grad=False, _children=()):
        self.data = np.array(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad = None
        self._prev = set(_children)
        self._backward = lambda: None

    def _wrap(self, other):
        return other if isinstance(other, MiniTensor) else MiniTensor(other, requires_grad=False)

    def __add__(self, other):
        other = self._wrap(other)
        ng = self.requires_grad or other.requires_grad
        out = MiniTensor(self.data + other.data, ng, (self, other) if ng else ())
        if ng:
            def _bw():
                _acc(self, _unbroadcast(out.grad, self.data.shape))
                _acc(other, _unbroadcast(out.grad, other.data.shape))
            out._backward = _bw
        return out

    def __sub__(self, other):
        other = self._wrap(other)
        ng = self.requires_grad or other.requires_grad
        out = MiniTensor(self.data - other.data, ng, (self, other) if ng else ())
        if ng:
            def _bw():
                _acc(self, _unbroadcast(out.grad, self.data.shape))
                _acc(other, _unbroadcast(-out.grad, other.data.shape))
            out._backward = _bw
        return out

    def __mul__(self, other):
        other = self._wrap(other)
        ng = self.requires_grad or other.requires_grad
        out = MiniTensor(self.data * other.data, ng, (self, other) if ng else ())
        if ng:
            def _bw():
                _acc(self, _unbroadcast(out.grad * other.data, self.data.shape))
                _acc(other, _unbroadcast(out.grad * self.data, other.data.shape))
            out._backward = _bw
        return out

    def __matmul__(self, other):
        other = self._wrap(other)
        ng = self.requires_grad or other.requires_grad
        out = MiniTensor(self.data @ other.data, ng, (self, other) if ng else ())
        if ng:
            def _bw():
                _acc(self, out.grad @ other.data.T)
                _acc(other, self.data.T @ out.grad)
            out._backward = _bw
        return out

    def sum(self):
        ng = self.requires_grad
        out = MiniTensor(self.data.sum(), ng, (self,) if ng else ())
        if ng:
            def _bw():
                _acc(self, np.ones_like(self.data) * out.grad)
            out._backward = _bw
        return out

    def mean(self):
        ng = self.requires_grad
        out = MiniTensor(self.data.mean(), ng, (self,) if ng else ())
        if ng:
            def _bw():
                scale = out.grad / float(self.data.size)
                _acc(self, np.ones_like(self.data) * scale)
            out._backward = _bw
        return out

    @property
    def T(self):
        ng = self.requires_grad
        out = MiniTensor(self.data.T, ng, (self,) if ng else ())
        if ng:
            def _bw():
                _acc(self, out.grad.T)
            out._backward = _bw
        return out

    def backward(self):
        topo, visited = [], set()
        def build(n):
            if n not in visited:
                visited.add(n)
                for c in n._prev:
                    build(c)
                topo.append(n)
        build(self)
        self.grad = np.ones_like(self.data, dtype=np.float64)
        for n in reversed(topo):
            n._backward()

# 共享同一份 float64 初始数组
rng = np.random.default_rng(7)
X_np = rng.normal(size=(4, 3))
W_np = rng.normal(size=(2, 3))
b_np = rng.normal(size=(2,))
Y_np = rng.normal(size=(4, 2))

# MiniTensor 前向与反向
Xm, Wm, bm = MiniTensor(X_np, True), MiniTensor(W_np, True), MiniTensor(b_np, True)
diff_m = Xm @ Wm.T + bm - Y_np
loss_m = (diff_m * diff_m).mean()
loss_m.backward()

# PyTorch float64 前向与反向
Xt = torch.tensor(X_np, dtype=torch.float64, requires_grad=True)
Wt = torch.tensor(W_np, dtype=torch.float64, requires_grad=True)
bt = torch.tensor(b_np, dtype=torch.float64, requires_grad=True)
Yt = torch.tensor(Y_np, dtype=torch.float64)
diff_t = Xt @ Wt.T + bt - Yt
loss_t = (diff_t * diff_t).mean()
loss_t.backward()

diffs = {
    "loss": abs(float(loss_m.data) - float(loss_t.detach())),
    "dX": float(np.max(np.abs(Xm.grad - Xt.grad.numpy()))),
    "dW": float(np.max(np.abs(Wm.grad - Wt.grad.numpy()))),
    "db": float(np.max(np.abs(bm.grad - bt.grad.numpy()))),
}
for k, v in diffs.items():
    print(f"{k:4s} max_diff={v:.3e} | <1e-12: {v < 1e-12}")
```

```text
loss max_diff=4.441e-16 | <1e-12: True
dX   max_diff=2.220e-16 | <1e-12: True
dW   max_diff=1.110e-16 | <1e-12: True
db   max_diff=0.000e+00 | <1e-12: True
```

四项数值误差全部远低于 `1e-12`，说明我们手写的广播归约、转置反传、矩阵乘法反传和拓扑逆序引擎在数学上与 PyTorch 完全等价。

> [!example]- 随堂动手 · 先预测 → 改一行 → 看输出 → 解释原因（`_unbroadcast` 用 `sum` 还是 `mean`）
> 1. **先预测**：上面 `_unbroadcast` 里用 `out = out.sum(axis=0)` 把 `(4, 2)` 压回 `(2,)`。若把它改成 `out = out.mean(axis=0)`，`loss`、`dX`、`dW` 会变吗？`db` 的 `max_diff` 还是 `0.000e+00` 吗？
> 2. **改一行**：将 `_unbroadcast` 里的 `out = out.sum(axis=0)` 改为 `out = out.mean(axis=0)` 并重新运行。
> 3. **看输出**：`loss`、`dX`、`dW` 的误差完全不变（仍在 `1e-16` 量级），但 `db` 的 `max_diff` 从 `0.000e+00` 暴涨到 **`1.329e+00`（`<1e-12: False`）**。
> 4. **解释原因**：最终损失里的 `.mean()` 已经把 `1/(4*2)` 乘进了 `out.grad`；偏置 `b[j]` 在前向同时加到了 `4` 个样本上，反向是 4 条路径汇合累加（`+=`），必须做 `sum`。改成 `mean` 等于多除了一次 `4`，算出的 `bm.grad` 只有真实梯度的 1/4。

## 6　对应原课位置

| 本篇内容 | 原课 `zh` 对应小节 | 工程定位 |
| --- | --- | --- |
| Storage、Stride、广播、原地陷阱与 Dispatcher | 补齐 `Ch2.0` | 排查张量形状、视图与原地报错 |
| 向量、点积、矩阵乘法与 $Y=XW^\top+b$ | `Ch3.4` 矩阵前导 | 为线性层与MLP打下代数地基 |
| 张量版 `MiniTensor` 自动微分对齐 | `Ch2.1`–`Ch2.2` 张量化 | 打通标量到批量矩阵的自动微分 |

## 7　自检题

> [!question]- 自检 1 · 若张量 `t` 的 `shape=(2, 3)`、`stride=(3, 1)`、`offset=0`，转置后 `tt = t.transpose(0, 1)` 的 `shape`、`stride` 和 `is_contiguous()` 分别是什么？
> `shape=(3, 2)`，`stride=(1, 3)`，`is_contiguous()=False`。转置不搬运物理内存，只交换元数据里的 `shape` 和 `stride`。

> [!question]- 自检 2 · 为什么验证集做标准化时必须沿用训练集的 `mean` 和 `std`，而不是重新算一份？
> 模型权重是在训练集尺度下学到的；如果验证集用自己的统计量缩放，同一个原始值在训练和验证阶段会变成不同数值，既破坏尺度一致性又造成数据分布泄漏。

> [!question]- 自检 3 · 若两个张量形状为 `(4, 1, 3)` 与 `(1, 5, 3)`，它们能否广播相加？结果形状是什么？
> 能。逐轴从右对齐：`3==3`、`1` 可拉伸到 `5`、`4` 可拉伸到 `1`（由右方 `1` 拉伸到 `4`）。结果形状为 `(4, 5, 3)`。

> [!question]- 自检 4 · 已知 $C = A @ B$，其中 `A` 形状 `(8, 5)`、`B` 形状 `(5, 3)`。反向收到 `dC` 形状 `(8, 3)`，写出 `dA` 与 `dB` 的表达式与形状。
> `dA = dC @ B.T`，形状 `(8, 3) @ (3, 5) = (8, 5)`；`dB = A.T @ dC`，形状 `(5, 8) @ (8, 3) = (5, 3)`。

## 本篇收束与下文衔接

至此项目一「投篮机学会计分」全部闭环：我们从写死规则出发，建立了损失函数、导数与梯度下降，手写了标量版 `Value` 和张量版 `MiniTensor` 并与 PyTorch `float64` 对齐到 `< 1e-12`，还掀开了 PyTorch Tensor 的 `Storage`/`Stride`/Dispatcher 底层。

**留给下一篇的问题**：批量打分与自动求导都就绪了。如果把每列输出从“计分项”换成“候选数字得分”，就能把打分器变成图像分类器——但多叠几层纯线性打分，真的能分清复杂图案吗？进入项目二 [[P2_01 线性坍缩、ReLU 与稳定交叉熵：让模型学会弯折边界]]，并同时收束项目一留下的“负分截断零梯度”伏笔。

---

[[P1_03 手写标量自动微分引擎与 PyTorch Autograd 对照]] ← [[00 总览与学习地图|学习地图]] → [[P2_01 线性坍缩、ReLU 与稳定交叉熵：让模型学会弯折边界]]
