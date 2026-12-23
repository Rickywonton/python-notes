---
title: "P2_01 线性坍缩、ReLU 与稳定交叉熵：让模型学会弯折边界"
stage: 模块四 · 项目二 手写数字识别与训练系统
tags: [MLP, 线性坍缩, ReLU, DeadReLU, Softmax, 交叉熵, 数值稳定性, Ch3]
prerequisites:
  - "[[P1_04 从单数到批量矩阵、张量底层内存与 MiniTensor 对齐]]"
course_ref: zh/ch3-multi-layer-perceptron/ch3.1-ch3.3
---

# P2_01 线性坍缩、ReLU 与稳定交叉熵：让模型学会弯折边界

> [!note] 项目二 · 第 1 / 4 篇
> [[P1_04 从单数到批量矩阵、张量底层内存与 MiniTensor 对齐]] ← [[00 总览与学习地图|学习地图]] → [[P2_02 纯 NumPy 两层 MLP、中心差分体检与裸张量训练痛点]]

> [!info] 配套导航
> - **原课对应**：`Ch3.1`–`Ch3.3`（详见 [[98 原课索引与实验出处]]）
> - **术语速查**：[[99 术语与概念速查词典]]
> - **选做拓展**：原仓库旧关卡 `stage2_dl_bridge/lab09_numpy_mlp_and_gradcheck.py`（主线阅读无需跳出本页）

## 开场 Demo：9 格数字模板的平移失误

在 [[P1_04 从单数到批量矩阵、张量底层内存与 MiniTensor 对齐]] 中，我们已经实现了批量矩阵打分 $Y = XW^\top + b$ 和张量级自动微分。现在把每列输出从“投篮机计分项”换成“候选数字得分”，先用一个手写的 9 格（3×3 像素展平）模板打分器区分数字 `1` 和 `7`：

```python
patterns = {
    1: [0, 1, 0, 0, 1, 0, 0, 1, 0],
    7: [1, 1, 1, 0, 0, 1, 0, 0, 1],
}

def classify(pixels):
    scores = {d: sum(x * w for x, w in zip(pixels, ws)) for d, ws in patterns.items()}
    return scores, max(scores, key=scores.get)

print("center 1:", classify(patterns[1]))
print("normal 7:", classify(patterns[7]))
print("shift  1:", classify([0, 0, 1, 0, 0, 1, 0, 0, 1]))
```

```text
center 1: ({1: 3, 7: 1}, 1)
normal 7: ({1: 1, 7: 5}, 7)
shift  1: ({1: 0, 7: 3}, 7)
```

把数字 `1` 的竖线向右平移一格后，模板打分器把它判成了 `7`（得分 `7: 3 > 1: 0`）。这暴露了两件事：
1. **固定像素位置模板对平移敏感**：这个空间结构问题留给**项目三（卷积神经网络）**专门解决。
2. **手工写死权重无法适应复杂分布**：项目二先解决更基础的问题——**让模型从数据里学会非线性分类边界**，并搭起一套严谨可复现的训练系统。

## 本篇目标与问题拆解

| 要解决的小问题 | 对应小节 | 解决后得到什么 |
| :--- | :--- | :--- |
| 多叠几层纯线性层，能不能分开 XOR 四象限？ | 1. 线性坍缩与 XOR 实证 | 用矩阵结合律与实验证明纯线性堆叠等价于单层 |
| 怎样用最小代价给决策边界引入折角？ | 2. ReLU 与 Dead ReLU | 掌握 `ReLU` 前后向机制，收束项目一 `Method` 伏笔 |
| 为什么分类不能把类别号当连续值算 MSE？ | 3. logits 与稳定交叉熵 | 复现 `exp(1000)` 溢出，推导减行最大值与 `log_probs` |
| Softmax 与交叉熵合在一起，对 `logits` 的梯度有多简洁？ | 4. 联合梯度推导与误用警示 | 推出 $(P - Y_{\text{onehot}})/B$，明确 `CrossEntropyLoss` 前不加 Softmax |

---

## 1　为什么多层纯线性堆叠无法弯折边界

**本节要解决的问题**：单层线性打分 $Y = XW + b$ 只能画一条直线（高维下是超平面）。如果把两层甚至更多层线性变换首尾相连，模型能不能学会弯曲或折角的分类边界？

设输入批次 $X \in \mathbb{R}^{B \times D_{\text{in}}}$，第一层权重 $W_1 \in \mathbb{R}^{D_{\text{in}} \times D_{\text{hid}}}$、偏置 $b_1 \in \mathbb{R}^{D_{\text{hid}}}$，第二层权重 $W_2 \in \mathbb{R}^{D_{\text{hid}} \times D_{\text{out}}}$、偏置 $b_2 \in \mathbb{R}^{D_{\text{out}}}$。中间不加任何非线性函数时，两层输出为：

$$
Y = (X W_1 + b_1) W_2 + b_2 = X (W_1 W_2) + (b_1 W_2 + b_2) = X W_{\text{eq}} + b_{\text{eq}}
$$

根据矩阵乘法结合律，$W_{\text{eq}} = W_1 W_2 \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$，$b_{\text{eq}} = b_1 W_2 + b_2 \in \mathbb{R}^{D_{\text{out}}}$。无论串联 2 层还是 100 层纯线性层，最终都**坍缩**为一个等效单层线性模型。下面用双精度 NumPy 直接核对：

```python
import numpy as np

rng = np.random.default_rng(0)
X = rng.normal(size=(4, 3))
W1 = rng.normal(size=(3, 5))
b1 = rng.normal(size=(5,))
W2 = rng.normal(size=(5, 2))
b2 = rng.normal(size=(2,))

Y_two = (X @ W1 + b1) @ W2 + b2
W_eq = W1 @ W2
b_eq = b1 @ W2 + b2
Y_one = X @ W_eq + b_eq

print("Y_two shape:", Y_two.shape, "| Y_one shape:", Y_one.shape)
print("max abs diff:", f"{np.max(np.abs(Y_two - Y_one)):.2e}")
```

```text
Y_two shape: (4, 2) | Y_one shape: (4, 2)
max abs diff: 8.88e-16
```

`Y_two` 与 `Y_one` 的最大绝对误差只有 `8.88e-16`，处于 IEEE 754 `float64` 舍入误差量级。

### 在 XOR 四象限上实证线性坍缩

考虑经典的二维异或（XOR）分类任务：四个样本分布在四个象限，同号象限（第一、第三）为类别 `0`，异号象限（第二、第四）为类别 `1`：

```text
  x2
   ^
  +1 |  (class 1)   |   (class 0)
     |  (-1, +1)    |   (+1, +1)
  ---+--------------+-------------> x1
  -1 |  (class 0)   |   (class 1)
     |  (-1, -1)    |   (+1, -1)
```

任何一条直线都无法同时把 `(+1,+1), (-1,-1)` 放在一侧，把 `(-1,+1), (+1,-1)` 放在另一侧。下面的实验用 PyTorch 训练一个“两层纯线性网络”（中间没有激活函数），观察它在 XOR 四象限上的表现：

```python
import torch

torch.manual_seed(42)
X = torch.tensor([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
y = torch.tensor([0, 1, 1, 0])

model = torch.nn.Sequential(
    torch.nn.Linear(2, 8),
    torch.nn.Linear(8, 2),
)
opt = torch.optim.SGD(model.parameters(), lr=0.1)
criterion = torch.nn.CrossEntropyLoss()

for _ in range(300):
    opt.zero_grad()
    loss = criterion(model(X), y)
    loss.backward()
    opt.step()

with torch.no_grad():
    logits = model(X)
    preds = logits.argmax(dim=1)
    acc = (preds == y).float().mean().item()
print("loss:", f"{criterion(logits, y).item():.4f}", "| preds:", preds.tolist(), "| acc:", acc)
```

```text
loss: 0.6931 | preds: [0, 0, 0, 1] | acc: 0.25
```

即使隐藏层给了 8 个神经元并训练 300 步，损失仍停在 `0.6931`（等于 $\ln 2$，即对四个样本几乎均匀猜测），准确率只有 `0.25`（且由于四个 `logits` 非常接近，极小的浮点波动就能让预测翻盘）。原因是这两层线性层在数学上合并成了一层直线判别器。

> [!question]- 思考 · 如果把上面的 `Linear(2, 8)` 换成 `Linear(2, 1000)` 再接 `Linear(1000, 2)`，XOR 准确率能超过 0.5 吗？
> 不能。只要中间没有非线性函数，$(X W_1 + b_1) W_2 + b_2$ 仍然严格等于 $X(W_1 W_2) + (b_1 W_2 + b_2)$。参数再多，等效矩阵 $W_{\text{eq}}$ 的形状仍是 `(2, 2)`，表达能力不会超过单层线性模型。

---

## 2　引入 ReLU：用最小代价给边界加上折角

**本节要解决的问题**：既然矩阵连乘会坍缩，怎样在相邻线性层之间插入一个简单操作，让模型能把平面折出角度？

最常用的激活函数是 **ReLU（Rectified Linear Unit，修正线性单元）**：

$$
\text{ReLU}(x) = \max(0, x) = \begin{cases} x, & x > 0 \\ 0, & x \le 0 \end{cases}
$$

它的局部导数规则同样简洁（工程中约定 $x = 0$ 处次梯度取 `0`）：

$$
\frac{d\,\text{ReLU}(x)}{dx} = \begin{cases} 1, & x > 0 \\ 0, & x \le 0 \end{cases}
$$

前向计算只需把负数截断为 `0`；反向传播只需记住前向时哪些位置大于 `0`（布尔掩码 `mask = x > 0`），把上游传回的梯度 `dout` 原样放行或清零：`dx = dout * mask`。

### 用手工权重验证 ReLU 如何折叠 XOR

只要把两层线性层之间加上 `ReLU`，就可以把四个角折叠成线性可分的点。例如令第一层有两个神经元分别提取 $x_1 + x_2$ 和 $-x_1 - x_2$，或提取同号/异号响应：

- 设 $h_1 = \text{ReLU}(x_1 + x_2 - 1)$：仅在 `(+1, +1)` 处大于 `0`（等于 `1`）。
- 设 $h_2 = \text{ReLU}(-x_1 - x_2 - 1)$：仅在 `(-1, -1)` 处大于 `0`（等于 `1`）。
- 于是类别 `0` 的两个点都满足 $h_1 + h_2 = 1$，类别 `1` 的两个点都满足 $h_1 + h_2 = 0$。第二层只需一条直线即可完全分开。

```python
import numpy as np

X = np.array([[-1.0, -1.0], [-1.0, 1.0], [1.0, -1.0], [1.0, 1.0]])
W1 = np.array([[1.0, -1.0], [1.0, -1.0]])
b1 = np.array([-1.0, -1.0])

H_linear = X @ W1 + b1
H_relu = np.maximum(0.0, H_linear)

# 第二层按 h1 + h2 是否大于 0.5 区分 class 0 和 class 1
W2 = np.array([[1.0, -1.0], [1.0, -1.0]])
b2 = np.array([-0.5, 0.5])
logits = H_relu @ W2 + b2
preds = logits.argmax(axis=1)

print("H_relu:\n", H_relu)
print("preds:", preds.tolist())
```

```text
H_relu:
 [[0. 1.]
 [0. 0.]
 [0. 0.]
 [1. 0.]]
preds: [0, 1, 1, 0]
```

### 收束项目一的伏笔：Dead ReLU（负区截断零梯度）

还记得在项目一 `P1_01` 中，我们把你投篮机 `Method` 里的最低零分截断（`y if y >= 0 else 0`）暂时拿掉了吗？当时留下的伏笔现在正式收束：**`y if y >= 0 else 0` 就是 ReLU**。

当某层线性输出对当前**所有样本**都落在负半轴（$z \le 0$）时，ReLU 前向恒输出 `0`，反向掩码恒为 `0`。链式法则乘上这个 `0` 后，该神经元的权重与偏置梯度全部变成 `0`，参数永远不再更新——这一现象称为 **Dead ReLU（神经元死亡）**。

```python
import torch

x = torch.tensor([-2.0, -1.0, 1.0, 3.0], requires_grad=True)
y = torch.relu(x)
loss = y.sum()
loss.backward()

print("x:   ", x.detach().tolist())
print("y:   ", y.detach().tolist())
print("grad:", x.grad.tolist())
```

```text
x:    [-2.0, -1.0, 1.0, 3.0]
y:    [0.0, 0.0, 1.0, 3.0]
grad: [0.0, 0.0, 1.0, 1.0]
```

如果把 `P1_01` 的投篮机一开始就带入负分截断且初始参数落在全负区间，梯度会从第一步就归零，学习彻底停摆。这正是项目一先用纯线性 $wx+b$ 起步、把 ReLU 放到本项目正式登场的工程原因。

> [!question]- 思考 · 当某神经元在一次参数更新中因为学习率过大而被推到对所有训练样本都输出 `-5.0` 时，后续只用小学习率继续训练，它还能自己恢复吗？
> 不能。只要所有样本的线性输出仍小于 `0`，ReLU 的反向掩码就始终为 `0`，该神经元收到的梯度恒为 `0`，参数保持冻结。工程中通常通过控制学习率、合理初始化（如 He 初始化），或改用负区有小斜率的 Leaky ReLU / GELU 来缓解这一问题。

---

## 3　分类任务为何不能用 MSE：logits 与数值稳定的交叉熵

**本节要解决的问题**：解决非线性折角后，接下来要定义分类任务的损失函数。为什么不直接把数字类别 `0, 1, ..., 9` 当作连续目标值去算均方误差（MSE）？

### 为何不能对类别编号做 MSE

类别编号只是互不相关的标签名。若把 `0, 1, 2, ..., 9` 放进 MSE 公式 $( \hat{y} - y )^2$：
1. **错误引入序数距离**：把 `0` 猜成 `9` 的惩罚是 `(9-0)^2 = 81`，把 `0` 猜成 `1` 的惩罚只有 `1`，但图像里数字 `0` 与 `9` 的相似程度并不一定比 `0` 与 `1` 差 81 倍。
2. **错误鼓励取均值**：当一张模糊图片有 50% 概率是 `0`、50% 概率是 `8` 时，MSE 的最优输出是它们的平均值 `4`，而 `4` 根本不是候选答案。

正确的做法是让模型对 $C$ 个类别各输出一个未归一化的实数得分，称为 **`logits`**，记作向量 $z = (z_0, z_1, \dots, z_{C-1}) \in \mathbb{R}^C$（批处理时矩阵 $Z \in \mathbb{R}^{B \times C}$）。

### 从 `logits` 到概率分布与交叉熵

用 **Softmax** 函数把任意实数 `logits` 映射成总和为 `1`、每项都在 $(0, 1)$ 之间的概率分布：

$$
p_k = \text{Softmax}(z)_k = \frac{e^{z_k}}{\sum_{j=0}^{C-1} e^{z_j}}
$$

假设该样本的真实类别编号为 $y \in \{0, \dots, C-1\}$。**多分类交叉熵（Cross-Entropy）** 只关心模型给**真实类别**分配了多高的概率，取负对数作为损失：

$$
L = -\log p_y
$$

- 当 $p_y \to 1$（模型很有把握且猜对），$L \to 0$。
- 当 $p_y \to 0$（模型给正确答案极低概率），$L \to +\infty$，惩罚急剧增大。

**手算一例**：设单样本 `logits` 为 $z = [2.0, 1.0, 0.0]$，真实类别 $y = 0$。
1. $e^{2.0} \approx 7.3891$，$e^{1.0} \approx 2.7183$，$e^{0.0} = 1.0000$，分母总和 $S \approx 11.1073$。
2. 概率 $p_0 \approx 7.3891 / 11.1073 \approx 0.6652$。
3. 损失 $L = -\log(0.6652) \approx 0.4076$。

### 复现 `exp(1000)` 溢出与减最大值平移不变性

直接按公式写 `np.exp(logits)` 在遇到大数值时会立刻崩溃。在 `float64` 中，`exp(710)` 就已经上溢为 `inf`，进而产生 `inf / inf = nan`：

```python
import numpy as np

logits = np.array([[1000.0, 1001.0, 999.0]])
with np.errstate(over="ignore", invalid="ignore"):
    exp_vals = np.exp(logits)
    naive_probs = exp_vals / exp_vals.sum(axis=1, keepdims=True)
print("naive_exp:  ", exp_vals)
print("naive_probs:", naive_probs)
```

```text
naive_exp:   [[inf inf inf]]
naive_probs: [[nan nan nan]]
```

Softmax 拥有一个关键代数性质——**平移不变性**：给同一行的每个 logit 同时减去任意常数 $m$，分子分母会同时乘上 $e^{-m}$ 并约掉：

$$
\frac{e^{z_k - m}}{\sum_{j} e^{z_j - m}} = \frac{e^{-m} e^{z_k}}{e^{-m} \sum_{j} e^{z_j}} = \frac{e^{z_k}}{\sum_{j} e^{z_j}}
$$

工程实现中令 $m = \max_j z_j$（每行各自的最大值），于是 `shifted = z - m` 的所有元素都 $\le 0$：
1. 最大元素 `shifted` 恰好为 `0`，`exp(0) = 1`，彻底消除指数上溢。
2. **进一步避免 `log(0)` 下溢**：即使某个非最大类别对应的 `exp(shifted)` 下溢成 `0.0`，直接算 `-np.log(probs)` 也会得到 `inf`。因此应当先算对数概率 `log_probs`：

$$
\log p_k = \log\left(\frac{e^{z_k - m}}{\sum_j e^{z_j - m}}\right) = (z_k - m) - \log\left(\sum_j e^{z_j - m}\right)
$$

因为分母 `sum_exp` 至少包含 `exp(0) = 1`，`sum_exp >= 1.0` 恒成立，所以 `np.log(sum_exp)` 永远不会触发 `log(0)`！下面的代码把朴素版、稳定版和 PyTorch 官方实现放到一起对比：

```python
import numpy as np
import torch
import torch.nn.functional as F

logits_np = np.array([[1000.0, 1001.0, 999.0], [2.0, 1.0, -1000.0]], dtype=np.float64)
targets_np = np.array([2, 2], dtype=np.int64)

shifted = logits_np - logits_np.max(axis=1, keepdims=True)
exp_vals = np.exp(shifted)
sum_exp = exp_vals.sum(axis=1, keepdims=True)
probs = exp_vals / sum_exp
log_probs = shifted - np.log(sum_exp)

loss_via_log_probs = -log_probs[np.arange(2), targets_np].mean()
with np.errstate(divide="ignore"):
    loss_via_log_of_probs = -np.log(probs[np.arange(2), targets_np]).mean()

loss_torch = F.cross_entropy(
    torch.tensor(logits_np), torch.tensor(targets_np)
).item()

print("probs[1, 2] (underflow):", probs[1, 2])
print("via -log(probs):        ", loss_via_log_of_probs)
print("via log_probs:          ", f"{loss_via_log_probs:.12f}")
print("PyTorch cross_entropy:  ", f"{loss_torch:.12f}")
print("abs diff:               ", f"{abs(loss_via_log_probs - loss_torch):.2e}")
```

```text
probs[1, 2] (underflow): 0.0
via -log(probs):         inf
via log_probs:           502.360433825981
PyTorch cross_entropy:   502.360433825981
abs diff:                0.00e+00
```

> [!tip] 随堂动手 · 先预测 → 改一行代码 → 看输出 → 解释原因
> 1. **改一行**：在上面代码块里，把第 318 行的 `shifted = logits_np - logits_np.max(axis=1, keepdims=True)` 临时改成 `shifted = logits_np`。
> 2. **先预测**：去掉“减每行最大值”后，`loss_via_log_probs` 和 `abs diff` 会变成什么？
> 3. **再看输出与原因**：
>    > [!question]- 展开对照输出与原因
>    > `shifted = logits_np` 会让第一行的 `exp(1000)` 上溢成 `inf`，`sum_exp` 变成 `inf`，`np.log(sum_exp)` 变成 `inf`，最终 `loss_via_log_probs` 与 `abs diff` 双双变成 **`inf`**，且 `probs[0]` 变成 `[nan nan nan]`。而保留减最大值后，`shifted <= 0` 保证最大项 `exp(0) = 1.0`，从根本上消除了指数上溢。

> [!question]- 思考 · 在 `logits = [2.0, 1.0, -1000.0]` 这一行，为什么 `-log(probs[1, 2])` 会算出 `inf`，而 `log_probs[1, 2]` 却能精确算出 `-1002.313...`？
> 因为 `probs[1, 2]` 先经过了 `exp(-1002)`，结果在 `float64` 中下溢归零，再取 `log(0)` 就变成 `-inf`；而 `log_probs` 的写法直接保留了线性项 `shifted = -1002.0`，只对 `sum_exp`（至少为 `1.0`）取对数，绕开了先指数下溢再取对数的路径。

---

## 4　推导 Softmax + Cross-Entropy 联合梯度

**本节要解决的问题**：如果先算 Softmax 再算 Cross-Entropy，分别求导并相乘会得到复杂的 Jacobian 矩阵。把两者合并对 `logits` 直接求导，结果会简并成什么？

先看单个样本（批大小 $B = 1$），设真实类别为 $y$，分母 $S = \sum_j e^{z_j}$，则损失函数可以展开为：

$$
L = -\log p_y = -\log\left(\frac{e^{z_y}}{S}\right) = -z_y + \log\left(\sum_j e^{z_j}\right)
$$

对任意第 $k$ 个 logit $z_k$ 求偏导：
- 第二项的导数为：$\frac{\partial}{\partial z_k}\log\left(\sum_j e^{z_j}\right) = \frac{e^{z_k}}{\sum_j e^{z_j}} = p_k$。
- 第一项 $-z_y$ 的导数：仅当 $k = y$ 时为 $-1$，当 $k \neq y$ 时为 $0$。

合并两种情况：

$$
\frac{\partial L}{\partial z_k} = \begin{cases} p_k - 1, & k = y \\ p_k, & k \neq y \end{cases} = p_k - \mathbb{1}[k = y]
$$

扩展到批大小为 $B$ 且对批内损失取平均（`mean`）时，每个样本的梯度再除以 $B$，矩阵形式为：

$$
\frac{\partial L}{\partial Z} = \frac{P - Y_{\text{onehot}}}{B}
$$

其中 $P \in \mathbb{R}^{B \times C}$ 是 Softmax 概率矩阵，$Y_{\text{onehot}} \in \mathbb{R}^{B \times C}$ 是真实类别的独热编码矩阵（每行仅真实类别列为 `1`，其余为 `0`）。直观含义很明确：**预测概率越接近真实独热分布，梯度越接近 0；在真实类别列上，若预测概率不足 `1`，梯度为负，梯度下降会推高该 logit**。

下面在 `float64` 下验证该联合公式与 PyTorch Autograd 的一致性：

```python
import numpy as np
import torch
import torch.nn.functional as F

rng = np.random.default_rng(42)
logits_np = rng.normal(size=(4, 5))
targets_np = np.array([1, 0, 4, 2], dtype=np.int64)

# 手写联合前向与反向
shifted = logits_np - logits_np.max(axis=1, keepdims=True)
exp_vals = np.exp(shifted)
probs = exp_vals / exp_vals.sum(axis=1, keepdims=True)
B = logits_np.shape[0]
dlogits_manual = probs.copy()
dlogits_manual[np.arange(B), targets_np] -= 1.0
dlogits_manual /= B

# PyTorch Autograd 对照
logits_t = torch.tensor(logits_np, dtype=torch.float64, requires_grad=True)
targets_t = torch.tensor(targets_np, dtype=torch.long)
loss_t = F.cross_entropy(logits_t, targets_t)
loss_t.backward()

max_diff = np.max(np.abs(dlogits_manual - logits_t.grad.numpy()))
print("dlogits shape:", dlogits_manual.shape)
print("max abs diff: ", f"{max_diff:.2e}")
```

```text
dlogits shape: (4, 5)
max abs diff:  2.78e-17
```

最大绝对误差仅为 `2.78e-17`，与双精度机器精度一致。

### 常见误用：`nn.CrossEntropyLoss` 前绝不能再加 `Softmax`

PyTorch 的 `nn.CrossEntropyLoss`（以及 `F.cross_entropy`）内部已经包含了 `LogSoftmax + NLLLoss`。如果模型 `forward()` 末尾又手动套了一层 `Softmax`，就会把概率值当作 `logits` 再做一次 Softmax，造成双重压平：

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([[8.0, 0.0, 0.0]])
target = torch.tensor([0])

correct_loss = F.cross_entropy(logits, target)
wrong_loss = F.cross_entropy(F.softmax(logits, dim=1), target)

print("correct loss (raw logits):    ", f"{correct_loss.item():.6f}")
print("wrong loss   (double softmax):", f"{wrong_loss.item():.6f}")
```

```text
correct loss (raw logits):     0.000671
wrong loss   (double softmax): 0.551871
```

模型明明给出了 `8.0 vs 0.0` 的高置信度正确预测，误加 `Softmax` 却把损失抬高到了 `0.551871`（哪怕预测概率变成 `[1.0, 0.0, 0.0]`，再做一次 Softmax 后的最低可能损失也高达 $-\log\frac{e^1}{e^1+2e^0} \approx 0.5514$）。工程上记住一条铁律：**分类模型 `forward()` 直接返回未归一化的 `logits`；训练时交给 `nn.CrossEntropyLoss`，推理需要概率时再显式调用 `torch.softmax(logits, dim=-1)`**。

---

## 自检题

> [!question]- 自检 1 · 为什么“给两层线性网络增加更多隐藏神经元”不能提升它对非线性数据的拟合能力？
> 由矩阵乘法结合律，$(XW_1 + b_1)W_2 + b_2 = X(W_1 W_2) + (b_1 W_2 + b_2)$。无论隐藏层维度 $D_{\text{hid}}$ 设多大，乘积 $W_1 W_2$ 的形状始终是 `(D_in, D_out)`，整个网络在数学上仍等价于单层线性变换。

> [!question]- 自检 2 · `SoftmaxCrossEntropy` 的稳定实现里，减去每行最大值 $m$ 已经防住了 `exp` 上溢，为什么还要专门写 `log_probs = shifted - np.log(sum_exp)`？
> 因为某一行中远小于最大值的类别经过 `exp(shifted)` 后仍可能下溢成 `0.0`。如果先除出 `probs` 再取 `np.log(probs)`，就会触发 `log(0)` 得到 `-inf` 或 `nan`；改写为 `shifted - np.log(sum_exp)` 后，`sum_exp` 至少包含最大值项 `exp(0) = 1.0`，从根本上消除了 `log(0)`。

> [!question]- 自检 3 · 已知批大小 `B = 4`，某样本 `logits` 经过 Softmax 得到的概率为 `[0.2, 0.7, 0.1]`，真实类别编号为 `1`，则该样本对应行的 `dlogits` 是多少？
> 真实类别列减 `1` 后再除以 `B = 4`：`[(0.2 - 0)/4, (0.7 - 1)/4, (0.1 - 0)/4] = [0.05, -0.075, 0.025]`。

> [!question]- 自检 4 · 为什么使用 `nn.CrossEntropyLoss` 时，模型预测非常准确（概率接近 `[1, 0, 0]`）却依然看到损失卡在 `0.5514` 左右降不下去？
> 极有可能是在模型 `forward()` 末尾多写了一层 `Softmax`。输入给 `CrossEntropyLoss` 的向量若为独热近似 `[1, 0, 0]`，经过内部再次 Softmax 后最大概率只有 $e^1 / (e^1 + 2e^0) \approx 0.5761$，负对数损失恰好下界卡在 `0.5514`。

---

## 本篇收束与下文衔接

本篇完成了从线性打分到非线性分类器的核心组件准备：
- 证明了多层纯线性层会因结合律坍缩，并在 XOR 四象限上复现了损失停在 `0.6931`、无法有效分类的现象。
- 引入了 `ReLU` 激活函数打破线性坍缩，并正式收束了项目一 `Method` 留下的负区截断零梯度（Dead ReLU）伏笔。
- 推导了数值稳定的 `Softmax + Cross-Entropy`（减行最大值 + `log_probs`）及其联合梯度 $(P - Y_{\text{onehot}})/B$，明确了 `nn.CrossEntropyLoss` 前不加 `Softmax` 的约束。

下一篇 [[P2_02 纯 NumPy 两层 MLP、中心差分体检与裸张量训练痛点]] 将把 `Linear`、`ReLU` 与 `SoftmaxCrossEntropy` 组装成纯 NumPy 两层 MLP，用中心差分数值梯度检查把四组参数误差压到 `< 1e-10`，随后切换到只用裸 `torch.Tensor` 的训练循环，亲眼暴露四大工程痛点。

---

[[P1_04 从单数到批量矩阵、张量底层内存与 MiniTensor 对齐]] ← [[00 总览与学习地图|学习地图]] → [[P2_02 纯 NumPy 两层 MLP、中心差分体检与裸张量训练痛点]]
