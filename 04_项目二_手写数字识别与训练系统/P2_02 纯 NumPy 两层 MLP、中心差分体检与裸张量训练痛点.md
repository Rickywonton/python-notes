---
title: "P2_02 纯 NumPy 两层 MLP、中心差分体检与裸张量训练痛点"
stage: 模块四 · 项目二 手写数字识别与训练系统
tags: [MLP, NumPy手写, 反向传播, 梯度检查, 中心差分, 裸张量痛点, Ch3]
prerequisites:
  - "[[P2_01 线性坍缩、ReLU 与稳定交叉熵：让模型学会弯折边界]]"
course_ref: zh/ch3-multi-layer-perceptron/ch3.4-ch3.7
---

# P2_02 纯 NumPy 两层 MLP、中心差分体检与裸张量训练痛点

> [!note] 项目二 · 第 2 / 4 篇
> [[P2_01 线性坍缩、ReLU 与稳定交叉熵：让模型学会弯折边界]] ← [[00 总览与学习地图|学习地图]] → [[P2_03 痛点重构（上）：手写 Dataset、DataLoader 与 nn.Module 容器]]

> [!info] 配套导航
> - **原课对应**：`Ch3.4`–`Ch3.7`（详见 [[98 原课索引与实验出处]]）
> - **术语速查**：[[99 术语与概念速查词典]]
> - **选做拓展**：原仓库旧关卡 `stage2_dl_bridge/lab09_numpy_mlp_and_gradcheck.py`（主线阅读无需跳出本页）

## 本篇目标与问题拆解

[[P2_01 线性坍缩、ReLU 与稳定交叉熵：让模型学会弯折边界]] 准备好了 `ReLU` 和数值稳定的 `Softmax + Cross-Entropy`。但是，把两层网络串起来手写反向传播时，写反一个转置或把 `sum` 写成 `mean`，程序仍可能静默跑通而训练效果异常。本篇先用纯 NumPy 实现并验证两层 MLP，再把同一网络改写成只用裸 `torch.Tensor` 的训练循环，亲眼暴露四大工程痛点。

| 要解决的小问题 | 对应小节 | 解决后得到什么 |
| :--- | :--- | :--- |
| `NumpyLinear` 的 `dW`、`db`、`dx` 怎么严格推导？ | 1. 线性层反向三公式推导 | 用单元素求导 + 形状锁定推出三公式，明晰与 PyTorch 的转置对应 |
| 两层 MLP 前后向形状怎么流动，为何要 `.copy()`？ | 2. 组装纯 NumPy 两层 MLP | 逐行追踪 `_cache_x`、`_mask`、`_probs` 与缓存保护 |
| 怎么证明手写反向传播没有推导或代码错误？ | 3. 泰勒展开与中心差分体检 | 实现 `numerical_gradient`，把四组参数误差验到 `< 1e-10` |
| 不用 `nn`/`optim`/`DataLoader` 训练有多容易出错？ | 4. Jeremy Howard 痛点起步 | 用裸 `torch.Tensor` 跑通小型分类任务，暴露四大工程痛点 |

---

## 1　从单元素求和推导 `NumpyLinear` 反向三公式

**本节要解决的问题**：沿用原课 `Ch3.4` 与本篇 `NumpyLinear` 的行向量约定 $Y = XW + b$（与 [[P1_04 从单数到批量矩阵、张量底层内存与 MiniTensor 对齐]] 中 $Y = XW^\top + b$ 的单元素/矩阵乘反传推导同源，区别仅在于权重是否转置存储），其中：
- 输入 $X \in \mathbb{R}^{B \times D_{\text{in}}}$（批大小 $B$，输入特征数 $D_{\text{in}}$）
- 权重 $W \in \mathbb{R}^{D_{\text{in}} \times D_{\text{out}}}$
- 偏置 $b \in \mathbb{R}^{D_{\text{out}}}$（广播加到每一行样本）
- 输出 $Y \in \mathbb{R}^{B \times D_{\text{out}}}$
- 上游梯度 `dout` $= \frac{\partial L}{\partial Y} \in \mathbb{R}^{B \times D_{\text{out}}}$

### 1.1 单元素展开

把矩阵乘法与广播加法按单个元素写开：

$$
Y_{i, j} = \sum_{k=0}^{D_{\text{in}}-1} X_{i, k} W_{k, j} + b_j
$$

其中 $i$ 遍历样本（$0 \le i < B$），$k$ 遍历输入维度（$0 \le k < D_{\text{in}}$），$j$ 遍历输出维度（$0 \le j < D_{\text{out}}$）。根据多路径链式法则，一个参数或输入会影响的所有 $Y_{i, j}$ 的梯度必须全部累加：

1. **对权重 $W_{k, j}$ 求导**：$W_{k, j}$ 出现在所有样本 $i$ 的第 $j$ 列输出里，每次系数为 $X_{i, k}$：
   $$\frac{\partial L}{\partial W_{k, j}} = \sum_{i=0}^{B-1} X_{i, k} \frac{\partial L}{\partial Y_{i, j}} = (X^\top \text{dout})_{k, j} \implies \text{dW} = X^\top @ \text{dout}$$
2. **对偏置 $b_j$ 求导**：$b_j$ 通过广播被加到所有样本 $i$ 的第 $j$ 列，每次系数为 `1`：
   $$\frac{\partial L}{\partial b_j} = \sum_{i=0}^{B-1} 1 \cdot \frac{\partial L}{\partial Y_{i, j}} = \sum_{i=0}^{B-1} \text{dout}_{i, j} \implies \text{db} = \text{dout}.\text{sum}(\text{axis}=0)$$
3. **对输入 $X_{i, k}$ 求导**：$X_{i, k}$ 参与第 $i$ 个样本的所有输出列 $j$，每次系数为 $W_{k, j}$：
   $$\frac{\partial L}{\partial X_{i, k}} = \sum_{j=0}^{D_{\text{out}}-1} \frac{\partial L}{\partial Y_{i, j}} W_{k, j} = (\text{dout}\, W^\top)_{i, k} \implies \text{dx} = \text{dout} @ W^\top$$

### 1.2 形状锁定速查与两个高频坑

- **形状锁定**：`dW` 必须与 `W` 同形 `(D_in, D_out)`，只有 `(D_in, B) @ (B, D_out)` 能对齐；`dx` 必须与 `X` 同形 `(B, D_in)`，只有 `(B, D_out) @ (D_out, D_in)` 能对齐。
- **为何 `db` 必须用 `sum(axis=0)` 而不是 `mean(axis=0)`**：在批平均损失中，除以批大小 $B$ 已经在损失函数 `SoftmaxCrossEntropy.backward()` 的 `dlogits /= B` 中执行过一次了。如果在 `NumpyLinear.backward()` 里再做 `mean(axis=0)`，偏置梯度就会被多除以一次 $B$。
- **与 PyTorch `nn.Linear` 的布局对应**：`NumpyLinear` 按 $Y = XW + b$ 存权重 `(D_in, D_out)`；PyTorch 的 `nn.Linear` 按 $Y = XW_{\text{torch}}^\top + b$ 存权重 `(D_out, D_in)`。因此跨实现拷贝权重和比较梯度时必须做转置：$W_{\text{torch}} = W_{\text{np}}^\top$。

> [!question]- 思考 · 如果前向阶段不保存 `self._cache_x`，`NumpyLinear.backward(dout)` 还能算出 `dW`、`db` 和 `dx` 吗？
> 可以算出 `db` 和 `dx`（它们分别只依赖 `dout` 以及 `dout` 与 `self.W`），但无法算出 `dW`，因为 `dW = self._cache_x.T @ dout` 必须读取前向时的输入矩阵 `X`。

---

## 2　组装纯 NumPy 两层 MLP 与缓存保护

**本节要解决的问题**：将 `NumpyLinear`、`NumpyReLU` 和 `SoftmaxCrossEntropy` 串成 `Linear -> ReLU -> Linear`，逐行确认形状与每层缓存。

```mermaid
flowchart LR
    X["X: (B, D_in)"] --> FC1["fc1: NumpyLinear (缓存 _cache_x=X)"]
    FC1 -->|"h: (B, D_hid)"| RELU["relu: NumpyReLU (缓存 _mask=h>0)"]
    RELU -->|"a: (B, D_hid)"| FC2["fc2: NumpyLinear (缓存 _cache_x=a)"]
    FC2 -->|"logits: (B, C)"| SCE["SoftmaxCrossEntropy (缓存 _probs, _targets)"]
    SCE -->|"loss: float"| L["标量损失 L"]

    L -.->|"dlogits: (B, C)"| FC2
    FC2 -.->|"da: (B, D_hid)"| RELU
    RELU -.->|"dh: (B, D_hid)"| FC1
    FC1 -.->|"dx: (B, D_in)"| X
```

### 为什么 `SoftmaxCrossEntropy.backward()` 必须 `.copy()`

在计算 `dlogits` 时，我们需要把每行真实类别的概率减去 `1` 再除以 `B`。如果不写 `dlogits = self._probs.copy()` 而直接原地修改 `self._probs`，那么连续调用两次 `backward()` 时，第二次读到的 `_probs` 已经被第一次破坏（真实类别已被减掉 `1` 且整体已被除以 `B`），结果立刻错误。

下面运行完整可复用的纯 NumPy 两层 MLP 前后向，并验证连续两次调用 `criterion.backward()` 输出完全一致：

```python
import numpy as np

class NumpyLinear:
    """约定 Y = X @ W + b。"""
    def __init__(self, in_features, out_features, seed=None):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, np.sqrt(2.0 / in_features), size=(in_features, out_features)).astype(np.float64)
        self.b = np.zeros((out_features,), dtype=np.float64)
        self.dW = None
        self.db = None
        self._cache_x = None

    def forward(self, x):
        self._cache_x = np.asarray(x, dtype=np.float64)
        return self._cache_x @ self.W + self.b

    def backward(self, dout):
        dout_arr = np.asarray(dout, dtype=np.float64)
        self.dW = self._cache_x.T @ dout_arr
        self.db = dout_arr.sum(axis=0)
        return dout_arr @ self.W.T

class NumpyReLU:
    def __init__(self):
        self._mask = None

    def forward(self, x):
        x_arr = np.asarray(x, dtype=np.float64)
        self._mask = x_arr > 0
        return np.maximum(0.0, x_arr)

    def backward(self, dout):
        return np.asarray(dout, dtype=np.float64) * self._mask

class SoftmaxCrossEntropy:
    def __init__(self):
        self._probs = None
        self._targets = None

    def forward(self, logits, targets):
        logits_arr = np.asarray(logits, dtype=np.float64)
        targets_arr = np.asarray(targets, dtype=np.int64)
        shifted = logits_arr - logits_arr.max(axis=1, keepdims=True)
        exp_vals = np.exp(shifted)
        sum_exp = exp_vals.sum(axis=1, keepdims=True)
        log_probs = shifted - np.log(sum_exp)
        self._probs = exp_vals / sum_exp
        self._targets = targets_arr
        return float(-log_probs[np.arange(logits_arr.shape[0]), targets_arr].mean())

    def backward(self):
        B = self._probs.shape[0]
        dlogits = self._probs.copy()
        dlogits[np.arange(B), self._targets] -= 1.0
        dlogits /= B
        return dlogits

rng = np.random.default_rng(7)
X = rng.normal(size=(5, 4))
y = np.array([0, 2, 1, 2, 0], dtype=np.int64)

fc1 = NumpyLinear(4, 6, seed=42)
relu = NumpyReLU()
fc2 = NumpyLinear(6, 3, seed=43)
criterion = SoftmaxCrossEntropy()

h = fc1.forward(X)
a = relu.forward(h)
logits = fc2.forward(a)
loss = criterion.forward(logits, y)

dlogits_1 = criterion.backward()
dlogits_2 = criterion.backward()
da = fc2.backward(dlogits_1)
dh = relu.backward(da)
dx = fc1.backward(dh)

print("shapes -> h:", h.shape, "a:", a.shape, "logits:", logits.shape)
print("grad   -> dW1:", fc1.dW.shape, "db1:", fc1.db.shape, "dW2:", fc2.dW.shape, "db2:", fc2.db.shape)
print("dx shape:", dx.shape, "| repeat backward diff:", f"{np.max(np.abs(dlogits_1 - dlogits_2)):.2e}")
print("loss:", f"{loss:.6f}")
```

```text
shapes -> h: (5, 6) a: (5, 6) logits: (5, 3)
grad   -> dW1: (4, 6) db1: (6,) dW2: (6, 3) db2: (3,)
dx shape: (5, 4) | repeat backward diff: 0.00e+00
loss: 1.178685
```

> [!question]- 思考 · 如果把 `SoftmaxCrossEntropy.backward()` 里的 `self._probs.copy()` 删掉，改成直接操作 `self._probs`，第一次反向传播的结果会错吗？
> 第一次反向传播得到的 `dlogits` 本身是对的，但 `self._probs` 已被原地改坏。一旦外部代码再次调用 `backward()` 或读取 `_probs` 做概率统计，就会拿到已经被减去 `1` 且除以 `B` 的脏数据。

---

## 3　泰勒展开与中心差分数值梯度体检

**本节要解决的问题**：手写反向公式即使形状全对，也可能漏了转置、系数或负号。如何用只依赖前向 `forward()` 的数值方法，给每一组解析梯度做独立体检？

### 3.1 单边差分 $O(\varepsilon)$ 与中心差分 $O(\varepsilon^2)$

对一元光滑函数 $f(x)$ 在点 $x$ 处做泰勒展开：

$$
f(x + \varepsilon) = f(x) + f'(x)\varepsilon + \frac{1}{2} f''(x)\varepsilon^2 + \frac{1}{6} f'''(x)\varepsilon^3 + \cdots
$$
$$
f(x - \varepsilon) = f(x) - f'(x)\varepsilon + \frac{1}{2} f''(x)\varepsilon^2 - \frac{1}{6} f'''(x)\varepsilon^3 + \cdots
$$

- **单边差分**：只用第一式移项得 $\frac{f(x + \varepsilon) - f(x)}{\varepsilon} = f'(x) + \frac{1}{2} f''(x)\varepsilon + \cdots$，截断误差为 **$O(\varepsilon)$**。
- **中心差分**：两式相减，二阶项 $\frac{1}{2}f''(x)\varepsilon^2$ 正好抵消：
  $$\frac{f(x + \varepsilon) - f(x - \varepsilon)}{2\varepsilon} = f'(x) + \frac{1}{6} f'''(x)\varepsilon^2 + \cdots$$
  截断误差骤降为 **$O(\varepsilon^2)$**。当 $\varepsilon = 10^{-5}$ 时，$O(\varepsilon)$ 是 $10^{-5}$，而 $O(\varepsilon^2)$ 是 $10^{-10}$。

### 3.2 实现 `numerical_gradient` 的三个工程约束

1. **必须恢复原值**：逐个元素加减 $\varepsilon$ 测完后，立即写回 `param[idx] = old_val`，否则后续元素的扰动会叠加在已经被污染的参数上。
2. **使用 `float64` 精度**：`float32` 只有约 7 位有效十进制数字，当 $\varepsilon = 10^{-5}$ 时 `loss_plus - loss_minus` 会发生严重的有效数字抵消。
3. **避开 ReLU 的 `0` 折点**：ReLU 在 $x = 0$ 处不可导。若某样本恰好令 `fc1` 的输出落在 $(-\varepsilon, +\varepsilon)$ 区间内，中心差分左右两点会跨过折点，算出半边斜率 `0.5` 而解析梯度为 `0` 或 `1`。

下面的脚本把 `NumpyTwoLayerMLP` 的四组参数（`fc1.W`, `fc1.b`, `fc2.W`, `fc2.b`）全部做中心差分体检，并与单边差分误差对比：

```python
import numpy as np

class NumpyLinear:
    def __init__(self, in_features, out_features, seed=None):
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, np.sqrt(2.0 / in_features), size=(in_features, out_features)).astype(np.float64)
        self.b = np.zeros((out_features,), dtype=np.float64)
        self.dW = None
        self.db = None
        self._cache_x = None

    def forward(self, x):
        self._cache_x = np.asarray(x, dtype=np.float64)
        return self._cache_x @ self.W + self.b

    def backward(self, dout):
        dout_arr = np.asarray(dout, dtype=np.float64)
        self.dW = self._cache_x.T @ dout_arr
        self.db = dout_arr.sum(axis=0)
        return dout_arr @ self.W.T

class NumpyReLU:
    def __init__(self):
        self._mask = None

    def forward(self, x):
        x_arr = np.asarray(x, dtype=np.float64)
        self._mask = x_arr > 0
        return np.maximum(0.0, x_arr)

    def backward(self, dout):
        return np.asarray(dout, dtype=np.float64) * self._mask

class SoftmaxCrossEntropy:
    def __init__(self):
        self._probs = None
        self._targets = None

    def forward(self, logits, targets):
        logits_arr = np.asarray(logits, dtype=np.float64)
        targets_arr = np.asarray(targets, dtype=np.int64)
        shifted = logits_arr - logits_arr.max(axis=1, keepdims=True)
        exp_vals = np.exp(shifted)
        sum_exp = exp_vals.sum(axis=1, keepdims=True)
        log_probs = shifted - np.log(sum_exp)
        self._probs = exp_vals / sum_exp
        self._targets = targets_arr
        return float(-log_probs[np.arange(logits_arr.shape[0]), targets_arr].mean())

    def backward(self):
        B = self._probs.shape[0]
        dlogits = self._probs.copy()
        dlogits[np.arange(B), self._targets] -= 1.0
        dlogits /= B
        return dlogits

class NumpyTwoLayerMLP:
    def __init__(self, in_dim, hidden_dim, num_classes, seed=42):
        self.fc1 = NumpyLinear(in_dim, hidden_dim, seed=seed)
        self.relu = NumpyReLU()
        self.fc2 = NumpyLinear(hidden_dim, num_classes, seed=seed + 1)

    def forward(self, x):
        return self.fc2.forward(self.relu.forward(self.fc1.forward(x)))

    def backward(self, dlogits):
        return self.fc1.backward(self.relu.backward(self.fc2.backward(dlogits)))

def numerical_gradient(loss_fn, param, eps=1e-5, mode="central"):
    grad = np.zeros_like(param, dtype=np.float64)
    for idx in np.ndindex(param.shape):
        old_val = float(param[idx])
        if mode == "central":
            param[idx] = old_val + eps
            loss_plus = float(loss_fn())
            param[idx] = old_val - eps
            loss_minus = float(loss_fn())
            grad[idx] = (loss_plus - loss_minus) / (2.0 * eps)
        else:
            base = float(loss_fn())
            param[idx] = old_val + eps
            loss_plus = float(loss_fn())
            grad[idx] = (loss_plus - base) / eps
        param[idx] = old_val
    return grad

rng = np.random.default_rng(7)
X = rng.normal(size=(5, 4))
X = np.where(np.abs(X) < 0.1, 0.25, X)
y = np.array([0, 2, 1, 2, 0], dtype=np.int64)

mlp = NumpyTwoLayerMLP(in_dim=4, hidden_dim=6, num_classes=3, seed=42)
criterion = SoftmaxCrossEntropy()

loss = criterion.forward(mlp.forward(X), y)
mlp.backward(criterion.backward())

def eval_loss():
    return criterion.forward(mlp.forward(X), y)

# 确认隐层预激活没有贴近 ReLU 0 折点
min_abs_h = np.min(np.abs(mlp.fc1.forward(X)))
print(f"min |fc1(X)| = {min_abs_h:.4f} (far from 0 kink)")

for name, param, ana_grad in [
    ("fc1.W", mlp.fc1.W, mlp.fc1.dW),
    ("fc1.b", mlp.fc1.b, mlp.fc1.db),
    ("fc2.W", mlp.fc2.W, mlp.fc2.dW),
    ("fc2.b", mlp.fc2.b, mlp.fc2.db),
]:
    g_one = numerical_gradient(eval_loss, param, eps=1e-5, mode="one_sided")
    g_cen = numerical_gradient(eval_loss, param, eps=1e-5, mode="central")
    err_one = np.max(np.abs(ana_grad - g_one))
    err_cen = np.max(np.abs(ana_grad - g_cen))
    print(f"[{name}] one-sided={err_one:.2e} | central={err_cen:.2e}")
```

```text
min |fc1(X)| = 0.0406 (far from 0 kink)
[fc1.W] one-sided=1.23e-06 | central=9.78e-12
[fc1.b] one-sided=1.48e-06 | central=1.09e-11
[fc2.W] one-sided=1.46e-06 | central=1.12e-11
[fc2.b] one-sided=1.14e-06 | central=7.40e-12
```

四组参数的单边差分误差都在 `1e-6` 量级，而中心差分误差全部压到了 `1e-11` 量级（严格 `< 1e-10`）。

> [!tip] 随堂动手 · 先预测 → 改一行代码 → 看输出 → 解释原因
> 1. **改一行**：在上面代码块 `NumpyLinear.backward` 中，把 `self.db = dout_arr.sum(axis=0)` 临时改成 `self.db = dout_arr.mean(axis=0)`。
> 2. **先预测**：四组参数里哪些误差会爆掉，哪些依然是 `~1e-11`？
> 3. **再看输出与原因**：
>    > [!question]- 展开对照输出与原因
>    > ```text
>    > [fc1.W] broken central=9.78e-12
>    > [fc1.b] broken central=8.91e-02
>    > [fc2.W] broken central=1.12e-11
>    > [fc2.b] broken central=3.84e-02
>    > ```
>    > 只有偏置项 `fc1.b` 和 `fc2.b` 的误差瞬间从 `~1e-11` 飙升到 `1e-2` 量级，`dW` 不受影响。因为上游 `dlogits` 已经除以批大小 `B=5`，`db` 再做一次 `mean(axis=0)` 等于把偏置梯度多除了 `5` 倍，中心差分体检能立刻抓出这个静默错误。

> [!question]- 思考 · 为什么不直接把中心差分 `numerical_gradient` 当作正式训练时的求导工具？
> 因为它极其缓慢。如果网络有 100 万个参数，计算一次数值梯度就需要执行 200 万次前向传播；而反向传播只需一次前向加一次反向即可同时算出全部参数的精确梯度。数值梯度检查只用于上线前的单元测试与排错。

---

## 4　Jeremy Howard 痛点起步：只用裸 `torch.Tensor` 写训练循环

**本节要解决的问题**：接下来进入 PyTorch。按照 *What is torch.nn really?* 的教学思路，我们先**不用** `nn.Module`、`optim.SGD`、`TensorDataset` 和 `DataLoader`，只用裸 `torch.Tensor` + `Autograd` 在一个小型离线 3×5 像素数字分类数据集（类别 `0..4`，100 条训练 + 25 条验证；注：真实 28×28 MNIST 需额外加载 `torchvision` 数据文件）上把同一两层 MLP 训练起来，亲眼看清手写样板代码的 4 大工程痛点。

```python
import torch
import torch.nn.functional as F

# 构造离线 3x5 像素数字模板（0..4），加随机噪声生成小型分类数据集
templates = torch.tensor([
    [1,1,1, 1,0,1, 1,0,1, 1,0,1, 1,1,1],  # 0
    [0,1,0, 1,1,0, 0,1,0, 0,1,0, 1,1,1],  # 1
    [1,1,1, 0,0,1, 1,1,1, 1,0,0, 1,1,1],  # 2
    [1,1,1, 0,0,1, 1,1,1, 0,0,1, 1,1,1],  # 3
    [1,0,1, 1,0,1, 1,1,1, 0,0,1, 0,0,1],  # 4
], dtype=torch.float32)

g = torch.Generator().manual_seed(42)
def make_split(n_per_class):
    xs, ys = [], []
    for c in range(5):
        base = templates[c].repeat(n_per_class, 1)
        noise = torch.randn(base.shape, generator=g) * 0.25
        xs.append(base + noise)
        ys.append(torch.full((n_per_class,), c, dtype=torch.long))
    return torch.cat(xs, dim=0), torch.cat(ys, dim=0)

X_train, y_train = make_split(20)  # (100, 15)
X_val, y_val = make_split(5)       # (25, 15)

# 裸参数：全部散落在全局作用域
W1 = (torch.randn(15, 16, generator=g) * (2.0 / 15) ** 0.5).requires_grad_()
b1 = torch.zeros(16, requires_grad=True)
W2 = (torch.randn(16, 5, generator=g) * (2.0 / 16) ** 0.5).requires_grad_()
b2 = torch.zeros(5, requires_grad=True)

def forward(x):
    h = torch.relu(x @ W1 + b1)
    return h @ W2 + b2

lr = 0.2
batch_size = 32  # 100 / 32 = 3 批满批 + 1 个仅 4 条的尾批

for epoch in range(1, 21):
    # 痛点 1：手动洗牌必须同步索引 X 和 y，否则立刻拆散配对
    perm = torch.randperm(len(X_train), generator=g)
    X_shuf, y_shuf = X_train[perm], y_train[perm]

    batch_losses = []
    total_loss_weighted = 0.0
    for start in range(0, len(X_shuf), batch_size):
        xb = X_shuf[start : start + batch_size]
        yb = y_shuf[start : start + batch_size]

        logits = forward(xb)
        loss = F.cross_entropy(logits, yb)
        loss.backward()

        # 痛点 3：必须手动列出所有参数原地更新与清零
        with torch.no_grad():
            for p in (W1, b1, W2, b2):
                p -= lr * p.grad
                p.grad.zero_()

        batch_losses.append(loss.item())
        total_loss_weighted += loss.item() * len(xb)

    if epoch in (1, 10, 20):
        # 痛点 2：验证时若漏写 torch.no_grad()，会白建计算图浪费内存
        with torch.no_grad():
            val_logits = forward(X_val)
            val_acc = (val_logits.argmax(dim=1) == y_val).float().mean().item()
        naive_mean = sum(batch_losses) / len(batch_losses)
        exact_mean = total_loss_weighted / len(X_train)
        print(
            f"ep={epoch:2d} | naive_loss={naive_mean:.4f} exact_loss={exact_mean:.4f} "
            f"| val_acc={val_acc:.2f}"
        )
```

```text
ep= 1 | naive_loss=1.5195 exact_loss=1.5598 | val_acc=0.56
ep=10 | naive_loss=0.3215 exact_loss=0.3312 | val_acc=0.84
ep=20 | naive_loss=0.0860 exact_loss=0.1026 | val_acc=1.00
```

短短 20 轮，这个裸张量两层 MLP 就把 3×5 数字验证集准确率拉到了 `1.00`。但一旦把这段脚本往真实工程里扩，以下 **4 大工程痛点** 会立刻显现：

| 痛点 | 裸张量写法里的具体事故 | 对应下一阶段重构组件 |
| :--- | :--- | :--- |
| **1. 数据批处理与洗牌易错** | 手动写 `perm` 和 `range(0, N, batch_size)`：一旦只洗牌 `X` 忘了 `y` 就拆散标签；写错结束边界就漏掉尾批（本例第 4 批只有 `4` 条样本）。 | `MiniDataset` / `MiniDataLoader`（`P2_03`） |
| **2. 散落权重与模式失控** | `W1, b1, W2, b2` 散落在全局作用域；加一层就要改多处元组。验证时漏写 `torch.no_grad()` 会白建计算图。 | `MiniModule` / `Parameter` / `Buffer`（`P2_03`） |
| **3. 手动更新漏参 & 尾批平均失真** | 每个参数都要手动 `p -= lr * p.grad` 和 `p.grad.zero_()`，漏一个就出错；直接平均每批 `loss`（`naive_loss`）会高估小尾批权重，与按样本数加权的 `exact_loss` 偏差明显（如 `ep=1` 差了 `0.0403`）。 | `MiniSGD` / `MiniAdam` & 规范训练循环（`P2_04`） |
| **4. 断电重启续训分叉** | 只保存裸权重张量 `(W1, b1, W2, b2)` 时，一旦换成带状态优化器（动量/Adam）或需对齐随机洗牌顺序，重启后训练轨迹立刻分叉。 | 完整 Checkpoint 保存与恢复（`P2_04`） |

> [!question]- 思考 · 上面裸张量训练中，`ep=1` 的 `naive_loss` 是 `1.5195`，而 `exact_loss` 是 `1.5598`。为什么两者不一样？
> 因为 `100` 条样本按 `batch_size=32` 切分成 `32, 32, 32, 4` 共 4 个批次。`naive_loss` 直接把 4 个批均损失相加除以 `4`，让只有 `4` 条样本的尾批占了 `25%` 的权重（实际上它只占 `4%`）；`exact_loss` 先乘回各自批大小 `len(xb)` 再除以总样本数 `100`，才是整轮训练集的真实平均损失。

---

## 自检题

> [!question]- 自检 1 · 在 `NumpyLinear`（约定 $Y = XW + b$）中，如果误把 `db = dout.sum(axis=0)` 写成了 `db = dout.mean(axis=0)`，梯度检查还能通过吗？
> 不能（除非批大小 `B == 1`）。因为上游 `dlogits` 已经除以了 `B`，`db` 再做一次 `mean(axis=0)` 会把偏置梯度额外缩小 `B` 倍，数值梯度与解析梯度会相差整整 `B` 倍。

> [!question]- 自检 2 · 如果把原课 `Ch3.4` 与本篇 `NumpyLinear` 的权重（形状 `(D_in, D_out)`）直接原样拷贝给 PyTorch 的 `nn.Linear(D_in, D_out)` 而不转置，会发生什么？
> `nn.Linear` 内部期望的权重形状是 `(D_out, D_in)`（计算 `x @ weight.T + bias`）。当 `D_in != D_out` 时会直接触发形状不匹配报错；更危险的是当 `D_in == D_out`（方阵）时不会报错，但前向和反向数值全错。

> [!question]- 自检 3 · 用中心差分做梯度检查时，为什么要强调“每改完一个元素必须立刻恢复 `param[idx] = old_val`”？
> 如果不恢复，参数会一直停留在 `old_val - eps` 上。不仅后续所有元素都是在被偏移过的参数点上求导，而且最后调用 `eval_loss` 时整张网络的参数都已经偏离了初始位置。

> [!question]- 自检 4 · 为什么在 `P2_02` 末尾要先用裸 `torch.Tensor` 费劲地写一遍训练循环，再在 `P2_03` 引入 `Dataset`/`DataLoader`/`nn.Module`？
> 只有亲手踩过“洗牌拆散配对、散落权重漏更新、尾批平均失真、续训状态丢失”这四个坑，才能看清 PyTorch 每个抽象到底在解决什么具体问题，而不是把框架接口当成死记硬背的模板。

---

## 本篇收束与下文衔接

本篇完成了纯 NumPy 与裸张量两个关键里程碑：
- 严格推导了 `NumpyLinear` 的 `dW`、`db`（`sum` 而非 `mean`）和 `dx` 三公式，明确了与 PyTorch `X@W.T+b` 的转置对应。
- 组装了纯 NumPy 两层 MLP，说明了 `SoftmaxCrossEntropy.backward()` 必须 `.copy()` 保护缓存，并通过泰勒展开与中心差分体检将四组参数误差压到 `~1e-10`。
- 按 Jeremy Howard 痛点起步思路用裸 `torch.Tensor` 跑通了小型数字分类任务，完整暴露了数据流、模型容器、优化更新与断点续训 4 大工程痛点。

下一篇 [[P2_03 痛点重构（上）：手写 Dataset、DataLoader 与 nn.Module 容器]] 将先解决前两大痛点：手写 `MicroTorch` 版 `MiniDataset`/`MiniDataLoader` 与树形 `MiniModule`/`Parameter`/`Buffer`，再逐项对照 PyTorch 官方实现。

---

[[P2_01 线性坍缩、ReLU 与稳定交叉熵：让模型学会弯折边界]] ← [[00 总览与学习地图|学习地图]] → [[P2_03 痛点重构（上）：手写 Dataset、DataLoader 与 nn.Module 容器]]
