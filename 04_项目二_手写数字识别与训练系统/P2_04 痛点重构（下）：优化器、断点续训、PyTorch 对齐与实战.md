---
title: "P2_04 痛点重构（下）：优化器、断点续训、PyTorch 对齐与实战"
stage: 模块四 · 项目二：手写数字识别与训练系统
tags: [MicroTorch, SGD, Adam, Checkpoint, ParityCheck, XOR, 手写数字]
prerequisites:
  - "[[P2_03 痛点重构（上）：手写 Dataset、DataLoader 与 nn.Module 容器]]"
course_ref: zh/ch2-pytorch/ch2.5-ch2.8, zh/ch3-mlp/ch3.8-ch3.9
---

# P2_04 痛点重构（下）：优化器、断点续训、PyTorch 对齐与实战

> [!note] 项目二 · 第 4 / 4 篇
> [[P2_03 痛点重构（上）：手写 Dataset、DataLoader 与 nn.Module 容器]] ← [[00 总览与学习地图|学习地图]] → [[P3_01 为什么图像不用 MLP：卷积运算、通道机制与手写 Conv2d]]

## 承接上篇与本篇问题拆解

上一篇 `P2_03` 已经把数据流与模型容器重构完成。本篇补齐最后两个痛点——**优化器/训练循环**与**断点续训**，先用纯手写 `MicroTorch` 跑通一次端到端自动微分与手动更新闭环，再切换到 PyTorch 逐项对齐、跑通 XOR 与离线合成手写数字实战，并在文末完成断点续训 RNG 状态的页内动手实验。

| 阶段 | 要回答的问题 | 关键机制 / 验收标准 |
| --- | --- | --- |
| 痛点三（优化器与训练循环） | 优化器没有接收 `model`，为何仍能修改模型权重？ | 堆内存引用共享、`list(params)` 固化生成器、`with torch.no_grad():` 原地更新；手写 `MiniSGD` / `MiniAdam` 对齐 PyTorch `< 1e-12` |
| 训练/验证循环规范 | 为什么不能漏 `zero_grad()`、直接累加 `loss` 张量或对批次均值做简单平均？ | `zero_grad -> backward -> step`、`loss.item()` 防计算图泄漏、按样本数加权平均、参数组 |
| 痛点四（Checkpoint） | 为什么只保存 `model.state_dict()` 续训会在第一步更新后立刻分叉？ | 保存 `epoch + model + optimizer + history`、状态深拷贝、`weights_only=True` |
| 跨实现对齐与实战 | 如何确认纯 NumPy 手写反传与 PyTorch 自动微分零差异？ | 共享 `float64` 数组 + `W.T` 转置 + `no_grad().copy_()`，6 项误差 `~1e-16`；记录平移错例交给项目三 |

## 1　痛点三（优化器）：引用共享、`MiniSGD` 与 `MiniAdam`

### 1.1 先用纯手写 MicroTorch 跑通一次完整闭环

在切回 PyTorch 优化器之前，先把 [[P1_04 从单数到批量矩阵、张量底层内存与 MiniTensor 对齐]] 的 `MiniTensor`、[[P2_03 痛点重构（上）：手写 Dataset、DataLoader 与 nn.Module 容器]] 的 `MiniModule`/`MiniParameter`，以及一步手动 SGD 更新（`p.data -= lr * p.grad` 并清零 `p.grad = None`）串成完整闭环。沿用投篮机单条记录：`x = [[4.0]]`、`y = [[8.0]]`，初始 `w = [[2.0]]`、`b = [-2.0]`，学习率 `lr = 0.01`。

> [!tip] 随堂动手 · 先遮住输出猜一猜
> 首次前向预测值为 `4.0 * 2.0 - 2.0 = 6.0`（小于真实值 `8.0`）。先遮住更新后的数字，猜执行一次手动 SGD 更新后，下一次预测会**大于还是小于 `6`**，再运行验证。

```python
import numpy as np
import torch
import torch.nn as nn


def _unbroadcast(grad, target_shape):
    out = np.asarray(grad, dtype=np.float64)
    while out.ndim > len(target_shape):
        out = out.sum(axis=0)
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
        self.data = np.array(data, dtype=np.float64, copy=True)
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

    def mean(self):
        ng = self.requires_grad
        out = MiniTensor(self.data.mean(), ng, (self,) if ng else ())
        if ng:
            def _bw():
                _acc(self, np.ones_like(self.data) * (out.grad / float(self.data.size)))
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


class MiniParameter(MiniTensor):
    def __init__(self, data) -> None:
        super().__init__(data, requires_grad=True)


class MiniModule:
    def __init__(self) -> None:
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_modules", {})

    def __setattr__(self, name, value) -> None:
        if isinstance(value, MiniParameter):
            self._parameters[name] = value
        elif isinstance(value, MiniModule):
            self._modules[name] = value
        object.__setattr__(self, name, value)

    def parameters(self):
        yield from self._parameters.values()
        for m in self._modules.values():
            yield from m.parameters()

    def __call__(self, *args):
        return self.forward(*args)


class MiniLinear(MiniModule):
    def __init__(self, w_init, b_init) -> None:
        super().__init__()
        self.weight = MiniParameter(w_init)
        self.bias = MiniParameter(b_init)

    def forward(self, x):
        x_t = x if isinstance(x, MiniTensor) else MiniTensor(x, requires_grad=False)
        return x_t @ self.weight.T + self.bias


# 1. 纯手写 MicroTorch 前向 -> 反传 -> 手动更新
x_np = np.array([[4.0]])
y_np = np.array([[8.0]])
lr = 0.01

model_m = MiniLinear([[2.0]], [-2.0])
params_m = list(model_m.parameters())
for p in params_m:
    p.grad = None
pred_0 = model_m(x_np)
loss_0 = ((pred_0 - y_np) * (pred_0 - y_np)).mean()
loss_0.backward()
dw_m, db_m = float(model_m.weight.grad[0, 0]), float(model_m.bias.grad[0])
for p in params_m:
    p.data -= lr * p.grad
    p.grad = None
pred_1 = model_m(x_np)
loss_1 = ((pred_1 - y_np) * (pred_1 - y_np)).mean()

# 2. PyTorch float64 对照
pt_lin = nn.Linear(1, 1).double()
with torch.no_grad():
    pt_lin.weight.copy_(torch.tensor([[2.0]], dtype=torch.float64))
    pt_lin.bias.copy_(torch.tensor([-2.0], dtype=torch.float64))
opt_pt = torch.optim.SGD(pt_lin.parameters(), lr=lr)
opt_pt.zero_grad()
pt_loss_0 = ((pt_lin(torch.tensor(x_np)) - torch.tensor(y_np)) ** 2).mean()
pt_loss_0.backward()
dw_pt, db_pt = float(pt_lin.weight.grad[0, 0]), float(pt_lin.bias.grad[0])
opt_pt.step()

grad_err = max(abs(dw_m - dw_pt), abs(db_m - db_pt))
param_err = max(
    abs(float(model_m.weight.data[0, 0] - pt_lin.weight.item())),
    abs(float(model_m.bias.data[0] - pt_lin.bias.item())),
)
print(f"step 0: pred={float(pred_0.data[0, 0]):.1f}, loss={float(loss_0.data):.1f}, dw={dw_m:.1f}, db={db_m:.1f}")
print(f"step 1: pred={float(pred_1.data[0, 0]):.2f}, loss={float(loss_1.data):.4f}")
print(f"max diff vs PyTorch SGD (grad={grad_err:.3e}, param={param_err:.3e})")
```

```text
step 0: pred=6.0, loss=4.0, dw=-16.0, db=-4.0
step 1: pred=6.68, loss=1.7424
max diff vs PyTorch SGD (grad=0.000e+00, param=0.000e+00)
```

到这里，你已经用纯手写 MicroTorch 从头跑通了「参数登记 → 自动微分前向/反传 → 原地更新」整条闭环；下面为了直接对接真实工程训练与 `torch.optim`，我们切换到 PyTorch 张量编写 `MiniSGD` 与 `MiniAdam` 并与官方实现逐项对齐。

### 1.2 切换到 PyTorch：`MiniSGD` 与 `MiniAdam`

调用 `optimizer = MiniSGD(model.parameters(), lr=0.1)` 时，优化器并没有拿到 `model` 本身，却能在 `optimizer.step()` 后直接改变 `model.weight` 的数值。原因在于 **Python 对象与堆内存引用共享**（回扣 `P01`）：

1. **`model.parameters()` 是生成器**，遍历一次就会耗尽。优化器构造函数必须立刻执行 `self.params = list(params)` 把所有参数张量引用固化成列表。
2. 列表里存的是与模型属性**同一个张量对象**的引用（`optimizer.params[0] is model.weight` 为 `True`）。
3. `step()` 必须在 `with torch.no_grad():` 下执行**原地修改**（如 `p.sub_(...)`）。如果写成 `p = p - lr * p.grad`，只是让局部变量 `p` 指向了新张量，模型里的权重纹丝不动。

下面手写支持基础动量的 `MiniSGD`，以及带一阶矩 $m_t$、二阶矩 $v_t$ 与偏差修正 $1-\beta^t$ 的 `MiniAdam`（完整优化器谱系与 AdamW/调度器将在 `P3_03` 展开）：

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2
$$
$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \quad p \leftarrow p - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}
$$

其中 $\eta$ 为学习率（`lr`），$g_t$ 为当前步梯度，$\beta_1,\beta_2$ 为滑动衰减系数（默认 `0.9, 0.999`），$\varepsilon$ 为防除零小常数（默认 `1e-8`）。

```python
import torch


class MiniSGD:
    def __init__(self, params, lr: float = 1e-2, momentum: float = 0.0) -> None:
        self.params = list(params)
        self.lr = float(lr)
        self.momentum = float(momentum)
        self.state: dict[int, dict[str, torch.Tensor]] = {}

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

    def step(self) -> None:
        with torch.no_grad():
            for idx, p in enumerate(self.params):
                if p.grad is None:
                    continue
                if self.momentum != 0.0:
                    st = self.state.setdefault(idx, {})
                    if "velocity" not in st:
                        st["velocity"] = torch.zeros_like(p)
                    v = st["velocity"]
                    v.mul_(self.momentum).add_(p.grad)
                    p.sub_(self.lr * v)
                else:
                    p.sub_(self.lr * p.grad)


class MiniAdam:
    def __init__(self, params, lr: float = 1e-3, betas=(0.9, 0.999), eps: float = 1e-8) -> None:
        self.params = list(params)
        self.lr = float(lr)
        self.betas = (float(betas[0]), float(betas[1]))
        self.eps = float(eps)
        self.state: dict[int, dict[str, object]] = {}

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

    def step(self) -> None:
        beta1, beta2 = self.betas
        with torch.no_grad():
            for idx, p in enumerate(self.params):
                if p.grad is None:
                    continue
                st = self.state.setdefault(idx, {})
                if len(st) == 0:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p)
                    st["exp_avg_sq"] = torch.zeros_like(p)
                st["step"] = int(st["step"]) + 1
                t = int(st["step"])
                m = st["exp_avg"]
                v = st["exp_avg_sq"]
                m.mul_(beta1).add_(p.grad, alpha=1.0 - beta1)
                v.mul_(beta2).addcmul_(p.grad, p.grad, value=1.0 - beta2)
                m_hat = m / (1.0 - beta1**t)
                v_hat = v / (1.0 - beta2**t)
                p.sub_(self.lr * m_hat / (v_hat.sqrt() + self.eps))


torch.manual_seed(0)
w_init = torch.randn(4, 3, dtype=torch.float64)
x = torch.randn(5, 4, dtype=torch.float64)
target = torch.randn(5, 3, dtype=torch.float64)

# 1. 验证引用共享与生成器固化
m = torch.nn.Linear(4, 3, dtype=torch.float64)
gen = m.parameters()
opt_check = MiniSGD(gen, lr=0.1)
print("generator exhausted after list(params):", list(gen))
print("shares same tensor object:", opt_check.params[0] is m.weight)

# 2. 对齐 MiniSGD vs torch.optim.SGD (含 momentum=0.9)
w_mini = w_init.clone().requires_grad_(True)
w_pt = w_init.clone().requires_grad_(True)
opt_mini = MiniSGD([w_mini], lr=0.05, momentum=0.9)
opt_pt = torch.optim.SGD([w_pt], lr=0.05, momentum=0.9)
for _ in range(5):
    opt_mini.zero_grad()
    ((x @ w_mini - target) ** 2).mean().backward()
    opt_mini.step()
    opt_pt.zero_grad()
    ((x @ w_pt - target) ** 2).mean().backward()
    opt_pt.step()
print(f"MiniSGD vs torch.optim.SGD max diff: {(w_mini - w_pt).abs().max().item():.3e}")

# 3. 对齐 MiniAdam vs torch.optim.Adam
w_mini = w_init.clone().requires_grad_(True)
w_pt = w_init.clone().requires_grad_(True)
opt_mini = MiniAdam([w_mini], lr=0.05, betas=(0.9, 0.999), eps=1e-8)
opt_pt = torch.optim.Adam([w_pt], lr=0.05, betas=(0.9, 0.999), eps=1e-8)
for _ in range(5):
    opt_mini.zero_grad()
    ((x @ w_mini - target) ** 2).mean().backward()
    opt_mini.step()
    opt_pt.zero_grad()
    ((x @ w_pt - target) ** 2).mean().backward()
    opt_pt.step()
print(f"MiniAdam vs torch.optim.Adam max diff: {(w_mini - w_pt).abs().max().item():.3e}")
```

```text
generator exhausted after list(params): []
shares same tensor object: True
MiniSGD vs torch.optim.SGD max diff: 1.110e-16
MiniAdam vs torch.optim.Adam max diff: 2.776e-17
```

> [!question]- 思考 · 如果在 `step()` 里把 `p.sub_(self.lr * p.grad)` 改成 `p = p - self.lr * p.grad`，模型参数会发生什么？
> 模型参数完全不会变化。`p = ...` 只是新建了一个张量并让循环变量 `p` 重新指向它，原模型中保存的参数张量对象仍在原来的内存位置且数值未改；必须使用原地方法（如 `sub_`）才能改写模型持有的张量。

## 2　严谨训练循环：`zero_grad -> backward -> step`、`loss.item()` 与样本加权平均

标准单步训练顺序固定为三步：`optimizer.zero_grad()` → `loss.backward()` → `optimizer.step()`。另外三条工程纪律直接影响内存与统计准确性：

1. **累计日志损失时必须写 `loss.item()`**：`loss` 是连着整张计算图的标量张量。若写 `total_loss += loss`，Python 会把每一批的计算图都挂在 `total_loss` 后面无法释放，造成内存持续上涨。`.item()` 只取出纯 Python `float`。
2. **按样本数加权平均**：当总样本数 `N` 不能被 `batch_size` 整除时，最后一个尾批样本数较少。如果直接把各批平均损失相加再除以批数，尾批每条样本的权重会被放大。正确写法是 `total_loss += loss.item() * batch_n`，循环结束再除以 `total_samples`。
3. **参数组（Parameter Groups）**：PyTorch 优化器允许把不同层放进不同字典，各自设置独立学习率（例如主干 `lr=1e-3`、分类头 `lr=1e-2`）。

```python
import torch

# 1. 演示尾批样本加权 vs 简单批平均的偏差
batch_losses = [1.0, 1.0, 4.0]
batch_sizes = [4, 4, 2]
naive_mean = sum(batch_losses) / len(batch_losses)
weighted_mean = sum(l * n for l, n in zip(batch_losses, batch_sizes)) / sum(batch_sizes)
print(f"naive batch mean   = {naive_mean:.4f}")
print(f"sample-weighted    = {weighted_mean:.4f}")

# 2. 演示 PyTorch param_groups 分组学习率
model = torch.nn.Sequential(
    torch.nn.Linear(2, 2, bias=False),
    torch.nn.Linear(2, 1, bias=False),
)
with torch.no_grad():
    model[0].weight.fill_(1.0)
    model[1].weight.fill_(1.0)

optimizer = torch.optim.SGD(
    [
        {"params": model[0].parameters(), "lr": 0.01},
        {"params": model[1].parameters(), "lr": 0.10},
    ]
)
x = torch.ones(1, 2)
optimizer.zero_grad()
model(x).sum().backward()
optimizer.step()
print("layer0 lr=0.01 delta:", round(float(1.0 - model[0].weight[0, 0]), 4))
print("layer1 lr=0.10 delta:", round(float(1.0 - model[1].weight[0, 0]), 4))
```

```text
naive batch mean   = 2.0000
sample-weighted    = 1.6000
layer0 lr=0.01 delta: 0.01
layer1 lr=0.10 delta: 0.2
```

> [!question]- 思考 · 当 `N=10`、`batch_size=4` 时，为什么“各批平均损失再除以批数 `3`”会偏高？
> 三个批次各有 `4、4、2` 条样本。简单除以 `3` 让尾批 2 条样本占了 `1/3` 权重（相当于每条样本权重 `1/6`），而前 8 条样本每条权重只有 `1/12`。按 `loss.item() * batch_n` 累计后再除以总样本数 `10`，每条样本权重才严格相等。

## 3　痛点四（Checkpoint 断点续训）：为什么仅存模型权重会分叉

训练中途断电或需要分段续训时，只保存 `model.state_dict()` 够吗？对于带状态优化器（如 `SGD(momentum>0)`、`Adam`），**不够**。因为优化器的 `velocity` / `exp_avg` / `exp_avg_sq` / `step` 决定下一步走多大、往哪走。

下面的实测在 `tempfile.TemporaryDirectory()` 中运行（不往仓库残留 `.pt` 文件）：先用 `Adam` 连续训练 `5` 步存盘，再分别比较：

- **仅恢复 `model.state_dict()`**：重建新优化器（内部 `step=0`，矩估计全零）。
- **完整 Checkpoint（`epoch + model + optimizer + history`）**：连同优化器状态一并恢复，加载时明确传入 `weights_only=True` 防止反序列化执行恶意代码。

```python
from pathlib import Path
import tempfile
import torch
import torch.nn as nn


def make_data():
    torch.manual_seed(7)
    x = torch.randn(32, 4, dtype=torch.float64)
    y = torch.randint(0, 3, (32,))
    return x, y


def build_model_and_opt():
    torch.manual_seed(42)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).double()
    opt = torch.optim.Adam(model.parameters(), lr=0.05)
    return model, opt


def one_step(model, opt, x, y, criterion):
    opt.zero_grad()
    loss = criterion(model(x), y)
    loss.backward()
    opt.step()
    return float(loss.item())


x, y = make_data()
criterion = nn.CrossEntropyLoss()

# 基准：连续训练 8 步
m_ref, o_ref = build_model_and_opt()
for _ in range(5):
    one_step(m_ref, o_ref, x, y, criterion)

with tempfile.TemporaryDirectory() as tmpdir:
    ckpt_dir = Path(tmpdir)
    torch.save(m_ref.state_dict(), ckpt_dir / "model_only.pt")
    torch.save(
        {
            "epoch": 5,
            "model_state_dict": m_ref.state_dict(),
            "optimizer_state_dict": o_ref.state_dict(),
            "history": [],
        },
        ckpt_dir / "full.pt",
    )

    # 基准继续走第 6、7、8 步
    ref_losses = [one_step(m_ref, o_ref, x, y, criterion) for _ in range(3)]

    # 方案 A：仅恢复模型权重
    m_partial, o_partial = build_model_and_opt()
    m_partial.load_state_dict(torch.load(ckpt_dir / "model_only.pt", weights_only=True))
    with torch.no_grad():
        pred_diff_before = (m_partial(x) - m_ref(x)).abs().max().item()
    # 先重新比较存盘当下（未走第 6 步）的预测
    m_snap, _ = build_model_and_opt()
    m_snap.load_state_dict(torch.load(ckpt_dir / "model_only.pt", weights_only=True))
    m_full, o_full = build_model_and_opt()
    ckpt = torch.load(ckpt_dir / "full.pt", weights_only=True)
    m_full.load_state_dict(ckpt["model_state_dict"])
    o_full.load_state_dict(ckpt["optimizer_state_dict"])
    with torch.no_grad():
        print(f"step-0 pred diff (partial vs full): {(m_partial(x) - m_full(x)).abs().max().item():.3e}")

    partial_losses = [one_step(m_partial, o_partial, x, y, criterion) for _ in range(3)]
    full_losses = [one_step(m_full, o_full, x, y, criterion) for _ in range(3)]

    print(f"ref losses    : {[round(v, 6) for v in ref_losses]}")
    print(f"partial losses: {[round(v, 6) for v in partial_losses]}")
    print(f"full losses   : {[round(v, 6) for v in full_losses]}")
    print(f"after 3 steps weight diff (partial vs ref): {max((a - b).abs().max().item() for a, b in zip(m_partial.parameters(), m_ref.parameters())):.3e}")
    print(f"after 3 steps weight diff (full    vs ref): {max((a - b).abs().max().item() for a, b in zip(m_full.parameters(), m_ref.parameters())):.3e}")
```

```text
step-0 pred diff (partial vs full): 0.000e+00
ref losses    : [0.963281, 0.946393, 0.93037]
partial losses: [0.963281, 0.936105, 0.912705]
full losses   : [0.963281, 0.946393, 0.93037]
after 3 steps weight diff (partial vs ref): 2.074e-01
after 3 steps weight diff (full    vs ref): 0.000e+00
```

可以看到：加载完成当刻，两套方案对同一输入给出的预测差值为 `0.000e+00`；但只要再走一步更新，仅恢复模型权重的分支立刻与连续训练分叉，而完整 Checkpoint 在全部 3 步后仍与连续训练精确一致。另外，手写 `MiniSGD`/`MiniAdam` 导出 `state_dict()` 时必须对状态张量执行 `.detach().clone()` 深拷贝，防止后续训练原地修改已导出的字典。

> [!question]- 思考 · 如果使用不带动量的普通 `SGD(lr=0.1, momentum=0.0)` 与 `Adam` 各自只保存 `model.state_dict()`，哪一个在续训第一步就会分叉？
> `Adam` 会立刻分叉，因为它依赖内部维护的 `step`、`exp_avg`、`exp_avg_sq`；普通无动量 `SGD` 的 `state` 为空字典，单步更新只依赖当前梯度与固定学习率，所以不会因丢失优化器状态而分叉（但仍建议统一保存完整 Checkpoint 以记录 `epoch` 与 `history`）。

## 4　跨实现数值对齐（Parity Check）：NumPy vs PyTorch `.double()`

把 `P2_02` 的纯 NumPy 手写 MLP 迁移到 PyTorch 时，必须共享同一份 `float64` 数组做逐项对照，攻克三个常见偏差源：

1. **权重转置（`W.T`）**：纯 NumPy 约定 `X @ W + b`（`W` 形状 `(D_in, D_out)`），而 `nn.Linear` 约定 `X @ W.T + b`（`weight` 形状 `(D_out, D_in)`）。拷贝权重与比对梯度时都必须同步 `.T`。
2. **安全拷贝权重**：写入 `nn.Linear.weight` 时必须在 `with torch.no_grad():` 下调用 `.copy_(...)`，避免把初始化操作记进计算图。
3. **精度匹配（`float64` vs `float32`）**：PyTorch `nn.Linear` 默认 `float32`（约 7 位有效数字，误差 `~1e-7`），NumPy 默认 `float64`（约 15–17 位有效数字，误差 `~1e-16`）。做精确对齐时务必调用 `.double()`。

```python
import numpy as np
import torch
import torch.nn as nn


class PyTorchTwoLayerMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.relu(self.fc1(x)))


def copy_numpy_weights_to_pytorch(pt_model, W1, b1, W2, b2) -> None:
    dtype = pt_model.fc1.weight.dtype
    device = pt_model.fc1.weight.device
    with torch.no_grad():
        pt_model.fc1.weight.copy_(torch.as_tensor(W1.T, dtype=dtype, device=device))
        pt_model.fc1.bias.copy_(torch.as_tensor(b1, dtype=dtype, device=device))
        pt_model.fc2.weight.copy_(torch.as_tensor(W2.T, dtype=dtype, device=device))
        pt_model.fc2.bias.copy_(torch.as_tensor(b2, dtype=dtype, device=device))


def check_parity(X, y, W1, b1, W2, b2, use_double: bool = True) -> dict[str, float]:
    B = X.shape[0]
    H = X @ W1 + b1
    A = np.maximum(0.0, H)
    logits_np = A @ W2 + b2
    shifted = logits_np - logits_np.max(axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    sum_exp = exp_vals.sum(axis=1, keepdims=True)
    log_probs = shifted - np.log(sum_exp)
    probs = exp_vals / sum_exp
    loss_np = float(-log_probs[np.arange(B), y].mean())

    dlogits = probs.copy()
    dlogits[np.arange(B), y] -= 1.0
    dlogits /= B
    dW2_np = A.T @ dlogits
    db2_np = dlogits.sum(axis=0)
    dH = (dlogits @ W2.T) * (H > 0)
    dW1_np = X.T @ dH
    db1_np = dH.sum(axis=0)

    pt_model = PyTorchTwoLayerMLP(W1.shape[0], W1.shape[1], W2.shape[1])
    if use_double:
        pt_model = pt_model.double()
    copy_numpy_weights_to_pytorch(pt_model, W1, b1, W2, b2)

    dtype = torch.float64 if use_double else torch.float32
    logits_pt = pt_model(torch.tensor(X, dtype=dtype))
    loss_pt = nn.CrossEntropyLoss()(logits_pt, torch.tensor(y, dtype=torch.long))
    pt_model.zero_grad()
    loss_pt.backward()

    return {
        "logits_diff": float(np.max(np.abs(logits_np - logits_pt.detach().numpy()))),
        "loss_diff": float(abs(loss_np - float(loss_pt.item()))),
        "dW1_diff": float(np.max(np.abs(dW1_np - pt_model.fc1.weight.grad.numpy().T))),
        "db1_diff": float(np.max(np.abs(db1_np - pt_model.fc1.bias.grad.numpy()))),
        "dW2_diff": float(np.max(np.abs(dW2_np - pt_model.fc2.weight.grad.numpy().T))),
        "db2_diff": float(np.max(np.abs(db2_np - pt_model.fc2.bias.grad.numpy()))),
    }


rng = np.random.default_rng(7)
X_demo = np.where(np.abs(rng.normal(size=(8, 4))) < 0.1, 0.25, rng.normal(size=(8, 4)))
y_demo = np.array([0, 2, 1, 2, 0, 1, 0, 2], dtype=np.int64)
W1 = rng.normal(0.0, np.sqrt(2.0 / 4), size=(4, 6))
b1 = rng.normal(0.0, 0.1, size=(6,))
W2 = rng.normal(0.0, np.sqrt(2.0 / 6), size=(6, 3))
b2 = rng.normal(0.0, 0.1, size=(3,))

print("[float64] 六项逐项误差:")
for k, v in check_parity(X_demo, y_demo, W1, b1, W2, b2, use_double=True).items():
    print(f"  {k:12s} = {v:.3e}")

print("[float32] 六项逐项误差:")
for k, v in check_parity(X_demo, y_demo, W1, b1, W2, b2, use_double=False).items():
    print(f"  {k:12s} = {v:.3e}")
```

```text
[float64] 六项逐项误差:
  logits_diff  = 4.441e-16
  loss_diff    = 0.000e+00
  dW1_diff     = 2.776e-17
  db1_diff     = 1.388e-17
  dW2_diff     = 5.551e-17
  db2_diff     = 2.776e-17
[float32] 六项逐项误差:
  logits_diff  = 3.866e-07
  loss_diff    = 1.223e-08
  dW1_diff     = 3.479e-08
  db1_diff     = 2.593e-08
  dW2_diff     = 2.745e-08
  db2_diff     = 1.219e-08
```

## 5　实战：XOR 四象限与离线合成手写数字分类（含平移错例留档）

下面用同一套 `PyTorchTwoLayerMLP` 完成两项离线可复跑的实战：

1. **XOR 四象限分类**：对比单层线性分类器（受限于线性可分，准确率停在 50%）与两层 ReLU MLP（准确率 100%）。
2. **离线合成 8×8 手写数字分类（0、1、2、3）**：不依赖联网下载，用 8×8 像素模板加随机噪声生成训练集与居中测试集，再构造**整体向右平移 1 格**的测试集，记录平移错例交给项目三解决。

```python
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class TwoLayerMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# --- 实验 A: XOR 四象限 ---
rng = np.random.default_rng(42)
pts, lbls = [], []
for sx, sy, cls in [(1, 1, 0), (-1, -1, 0), (1, -1, 1), (-1, 1, 1)]:
    q = rng.uniform(0.25, 2.0, size=(50, 2))
    q[:, 0] *= sx
    q[:, 1] *= sy
    pts.append(q)
    lbls.append(np.full(50, cls, dtype=np.int64))
X_xor = torch.tensor(np.vstack(pts), dtype=torch.float32)
y_xor = torch.tensor(np.concatenate(lbls), dtype=torch.long)

for name, model in [("Linear(2,2)", nn.Linear(2, 2)), ("MLP(2,16,2)", TwoLayerMLP(2, 16, 2))]:
    torch.manual_seed(42)
    opt = torch.optim.SGD(model.parameters(), lr=0.2)
    crit = nn.CrossEntropyLoss()
    for _ in range(120):
        opt.zero_grad()
        crit(model(X_xor), y_xor).backward()
        opt.step()
    with torch.no_grad():
        acc = (model(X_xor).argmax(dim=1) == y_xor).float().mean().item()
    print(f"XOR {name:12s} accuracy = {acc * 100:.1f}%")

# --- 实验 B: 离线合成 8x8 数字分类与平移测试 ---
TEMPLATES = {
    0: np.array([
        [0,0,1,1,1,0,0,0],
        [0,1,0,0,0,1,0,0],
        [0,1,0,0,0,1,0,0],
        [0,1,0,0,0,1,0,0],
        [0,1,0,0,0,1,0,0],
        [0,1,0,0,0,1,0,0],
        [0,0,1,1,1,0,0,0],
        [0,0,0,0,0,0,0,0],
    ], dtype=np.float32),
    1: np.array([
        [0,0,0,1,0,0,0,0],
        [0,0,1,1,0,0,0,0],
        [0,0,0,1,0,0,0,0],
        [0,0,0,1,0,0,0,0],
        [0,0,0,1,0,0,0,0],
        [0,0,0,1,0,0,0,0],
        [0,0,1,1,1,0,0,0],
        [0,0,0,0,0,0,0,0],
    ], dtype=np.float32),
    2: np.array([
        [0,0,1,1,1,0,0,0],
        [0,1,0,0,0,1,0,0],
        [0,0,0,0,0,1,0,0],
        [0,0,0,1,1,0,0,0],
        [0,0,1,0,0,0,0,0],
        [0,1,0,0,0,0,0,0],
        [0,1,1,1,1,1,0,0],
        [0,0,0,0,0,0,0,0],
    ], dtype=np.float32),
    3: np.array([
        [0,1,1,1,1,0,0,0],
        [0,0,0,0,0,1,0,0],
        [0,0,1,1,1,0,0,0],
        [0,0,0,0,0,1,0,0],
        [0,0,0,0,0,1,0,0],
        [0,1,0,0,0,1,0,0],
        [0,0,1,1,1,0,0,0],
        [0,0,0,0,0,0,0,0],
    ], dtype=np.float32),
}


def make_digits(n_per_class: int, shift_right: int, seed: int):
    r = np.random.default_rng(seed)
    xs, ys = [], []
    for cls, tmpl in TEMPLATES.items():
        shifted = np.roll(tmpl, shift=shift_right, axis=1)
        if shift_right > 0:
            shifted[:, :shift_right] = 0.0
        for _ in range(n_per_class):
            noise = r.normal(0.0, 0.12, size=(8, 8)).astype(np.float32)
            xs.append(np.clip(shifted + noise, 0.0, 1.0).reshape(-1))
            ys.append(cls)
    return torch.tensor(np.stack(xs)), torch.tensor(ys, dtype=torch.long)


X_tr, y_tr = make_digits(40, shift_right=0, seed=1)
X_te, y_te = make_digits(20, shift_right=0, seed=2)
X_sh, y_sh = make_digits(20, shift_right=1, seed=3)

torch.manual_seed(42)
digit_model = TwoLayerMLP(64, 32, 4)
loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(42))
opt = torch.optim.Adam(digit_model.parameters(), lr=0.01)
crit = nn.CrossEntropyLoss()

for epoch in range(25):
    digit_model.train()
    for xb, yb in loader:
        opt.zero_grad()
        crit(digit_model(xb), yb).backward()
        opt.step()

digit_model.eval()
with torch.inference_mode():
    pred_center = digit_model(X_te).argmax(dim=1)
    pred_shift = digit_model(X_sh).argmax(dim=1)
    acc_center = (pred_center == y_te).float().mean().item()
    acc_shift = (pred_shift == y_sh).float().mean().item()

print(f"Digits centered acc = {acc_center * 100:.1f}%")
print(f"Digits shifted+1 acc = {acc_shift * 100:.1f}%")
mis_idx = (pred_shift != y_sh).nonzero(as_tuple=False).reshape(-1)[:5].tolist()
print("shifted misclassifications (true->pred):", [(int(y_sh[i]), int(pred_shift[i])) for i in mis_idx])
```

```text
XOR Linear(2,2)  accuracy = 51.5%
XOR MLP(2,16,2)  accuracy = 100.0%
Digits centered acc = 100.0%
Digits shifted+1 acc = 22.5%
shifted misclassifications (true->pred): [(0, 1), (0, 1), (0, 1), (0, 1), (0, 1)]
```

> [!note] 关于测试集噪声的说明
> 居中测试集（`seed=2`）与右移测试集（`seed=3`）各自独立采样噪声；若想严格隔离纯平移效应，可把两者的 `seed` 都设为 `2`。

> [!question]- 思考 · 为什么两层 MLP 在居中合成数字上准确率很高，却把整体右移 1 格的同一笔画判错？
> MLP 在输入前把 `(8, 8)` 图像展平成 64 维向量，每个输入位置绑定一组独立权重。像素向右平移 1 格后，原来的笔画落到了另一组从未见过该笔画的权重位置上，这就是项目三引入二维卷积与权重共享的直接动机。

## 6　页内动手实验：为什么恢复模型后训练结果变了？

> [!tip] 随堂动手 · 先预测 → 改一行代码 → 看输出 → 解释原因
> 1. **场景约定**：我们要**续训第 4、5 个 epoch 的洗牌进度**（而不是从头重新跑 epoch 1）。
> 2. **改一行**：在下面的断点续训脚本中，把 `gen_b.set_state(ckpt["gen_state"])` 临时改成 `gen_b.manual_seed(99)`。
> 3. **先预测**：既然用了同一个种子 `99`，最终权重误差还会保持 `0.000e+00` 吗？
> 4. **再看输出与原因**：下面的代码会同时跑完两种情况。

```python
from pathlib import Path
import tempfile
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def build_setup(seed: int = 42):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).double()
    opt = torch.optim.Adam(model.parameters(), lr=0.02)
    return model, opt


def train_epoch(model, loader, opt, crit) -> float:
    model.train()
    total_loss, total_n = 0.0, 0
    for xb, yb in loader:
        opt.zero_grad()
        loss = crit(model(xb), yb)
        loss.backward()
        opt.step()
        total_loss += float(loss.item()) * len(xb)
        total_n += len(xb)
    return total_loss / total_n


torch.manual_seed(10)
X_tr, y_tr = torch.randn(64, 4, dtype=torch.float64), torch.randint(0, 3, (64,))
crit = nn.CrossEntropyLoss()

m_ref, o_ref = build_setup(42)
gen_ref = torch.Generator().manual_seed(99)
loader_ref = DataLoader(TensorDataset(X_tr, y_tr), batch_size=16, shuffle=True, generator=gen_ref)
for _ in range(5):
    train_epoch(m_ref, loader_ref, o_ref, crit)

with tempfile.TemporaryDirectory() as tmpdir:
    ckpt_path = Path(tmpdir) / "ckpt.pt"
    m_a, o_a = build_setup(42)
    gen_a = torch.Generator().manual_seed(99)
    loader_a = DataLoader(TensorDataset(X_tr, y_tr), batch_size=16, shuffle=True, generator=gen_a)
    for _ in range(3):
        train_epoch(m_a, loader_a, o_a, crit)
    torch.save(
        {
            "epoch": 3,
            "model_state_dict": m_a.state_dict(),
            "optimizer_state_dict": o_a.state_dict(),
            "gen_state": gen_a.get_state(),
        },
        ckpt_path,
    )

    for label, restore_state in [("restore gen_state", True), ("reset manual_seed(99)", False)]:
        m_b, o_b = build_setup(0)
        ckpt = torch.load(ckpt_path, weights_only=True)
        m_b.load_state_dict(ckpt["model_state_dict"])
        o_b.load_state_dict(ckpt["optimizer_state_dict"])
        gen_b = torch.Generator()
        if restore_state:
            gen_b.set_state(ckpt["gen_state"])
        else:
            gen_b.manual_seed(99)
        loader_b = DataLoader(TensorDataset(X_tr, y_tr), batch_size=16, shuffle=True, generator=gen_b)
        for _ in range(ckpt["epoch"], 5):
            train_epoch(m_b, loader_b, o_b, crit)
        max_diff = max((a - b).abs().max().item() for a, b in zip(m_b.parameters(), m_ref.parameters()))
        print(f"{label:24s} -> max weight diff = {max_diff:.3e}")
```

```text
restore gen_state        -> max weight diff = 0.000e+00
reset manual_seed(99)    -> max weight diff = 2.724e-02
```

> [!question]- 为什么同一个种子 `99` 还是出现了 `2.724e-02` 的误差？
> 连续训练到第 3 个 epoch 结束时，`gen_ref` 的内部游标已经推进了 3 轮，第 4、5 轮用的是之后的随机序列；如果只是重新 `manual_seed(99)`，第 4、5 轮会**重复使用第 1、2 轮的洗牌顺序**，轨迹立刻分叉。只有保存并恢复 `gen_state`，续训才与连续训练逐位一致。

> [!example]- 可选挑战：脱离正文独立编写完整断点续训脚本（含参考实现）
> **说明**：主线学习只需在 `F01` 毕业项目中从零创建独立工程文件，本挑战纯属选做。
>
> **目标**：为一个微型两层全连接网络写出完整训练与断点续训流程（`N=64` 训练 / `N_val=16` 验证，`D_in=4`, `C=3`, `float64`, `Linear(4, 8) -> ReLU -> Linear(8, 3)`, `Adam(lr=0.02)`, `batch_size=16`）。
>
> **验收标准**：
> 1. 使用 `TensorDataset` 与 `DataLoader`（`shuffle=True`）；日志损失使用 `loss.item()` 按样本数加权平均；验证循环同时启用 `model.eval()` 与 `torch.inference_mode()`。
> 2. 训练 3 个 epoch 后保存 `epoch`、`model_state_dict`、`optimizer_state_dict`、`history`、`gen_state` 至临时目录；以 `weights_only=True` 加载后再训 2 个 epoch。
> 3. 与不中断连续训练 5 个 epoch 的基准相比，最终参数最大绝对误差 `< 1e-6`。
>
> ```python
> from pathlib import Path
> import tempfile
> import torch
> import torch.nn as nn
> from torch.utils.data import DataLoader, TensorDataset
>
>
> def build_setup(seed: int = 42):
>     torch.manual_seed(seed)
>     model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).double()
>     opt = torch.optim.Adam(model.parameters(), lr=0.02)
>     return model, opt
>
>
> def train_epoch(model, loader, opt, crit) -> float:
>     model.train()
>     total_loss, total_n = 0.0, 0
>     for xb, yb in loader:
>         opt.zero_grad()
>         loss = crit(model(xb), yb)
>         loss.backward()
>         opt.step()
>         total_loss += float(loss.item()) * len(xb)
>         total_n += len(xb)
>     return total_loss / total_n
>
>
> def eval_epoch(model, loader, crit) -> float:
>     model.eval()
>     total_loss, total_n = 0.0, 0
>     with torch.inference_mode():
>         for xb, yb in loader:
>             loss = crit(model(xb), yb)
>             total_loss += float(loss.item()) * len(xb)
>             total_n += len(xb)
>     return total_loss / total_n
>
>
> torch.manual_seed(10)
> X_tr, y_tr = torch.randn(64, 4, dtype=torch.float64), torch.randint(0, 3, (64,))
> X_va, y_va = torch.randn(16, 4, dtype=torch.float64), torch.randint(0, 3, (16,))
> crit = nn.CrossEntropyLoss()
>
> m_ref, o_ref = build_setup(42)
> gen_ref = torch.Generator().manual_seed(99)
> loader_ref = DataLoader(TensorDataset(X_tr, y_tr), batch_size=16, shuffle=True, generator=gen_ref)
> val_loader = DataLoader(TensorDataset(X_va, y_va), batch_size=16, shuffle=False)
> hist_ref = [train_epoch(m_ref, loader_ref, o_ref, crit) for _ in range(5)]
> val_ref = eval_epoch(m_ref, val_loader, crit)
>
> with tempfile.TemporaryDirectory() as tmpdir:
>     ckpt_path = Path(tmpdir) / "ckpt.pt"
>     m_a, o_a = build_setup(42)
>     gen_a = torch.Generator().manual_seed(99)
>     loader_a = DataLoader(TensorDataset(X_tr, y_tr), batch_size=16, shuffle=True, generator=gen_a)
>     hist_a = [train_epoch(m_a, loader_a, o_a, crit) for _ in range(3)]
>     torch.save(
>         {
>             "epoch": 3,
>             "model_state_dict": m_a.state_dict(),
>             "optimizer_state_dict": o_a.state_dict(),
>             "history": hist_a,
>             "gen_state": gen_a.get_state(),
>         },
>         ckpt_path,
>     )
>
>     m_b, o_b = build_setup(0)
>     ckpt = torch.load(ckpt_path, weights_only=True)
>     m_b.load_state_dict(ckpt["model_state_dict"])
>     o_b.load_state_dict(ckpt["optimizer_state_dict"])
>     hist_b = list(ckpt["history"])
>     gen_b = torch.Generator()
>     gen_b.set_state(ckpt["gen_state"])
>     loader_b = DataLoader(TensorDataset(X_tr, y_tr), batch_size=16, shuffle=True, generator=gen_b)
>     for _ in range(ckpt["epoch"], 5):
>         hist_b.append(train_epoch(m_b, loader_b, o_b, crit))
>     val_b = eval_epoch(m_b, val_loader, crit)
>
> max_diff = max((a - b).abs().max().item() for a, b in zip(m_b.parameters(), m_ref.parameters()))
> print(f"final max weight diff = {max_diff:.3e} (< 1e-6: {max_diff < 1e-6})")
> print(f"val loss ref={val_ref:.6f}, resumed={val_b:.6f}")
> ```

## 7　自检题

> [!question]- 自检 1 · 优化器构造函数中为什么要写 `self.params = list(params)` 而不是直接保存 `self.params = params`？
> `model.parameters()` 返回生成器，若不立刻转为列表，第一个 `zero_grad()` 遍历完后生成器即耗尽，随后的 `step()` 将什么参数也遍历不到。

> [!question]- 自检 2 · 为什么训练日志里累计损失必须用 `loss.item()`？
> `loss` 是绑定在计算图上的张量，直接累加 `total_loss += loss` 会让 Python 保留所有批次的历史计算图，导致内存持续增长。`.item()` 只取出纯 Python 标量浮点数。

> [!question]- 自检 3 · 将纯 NumPy MLP 权重拷贝到 PyTorch `nn.Linear` 时，哪三个细节最容易引发数值不对齐？
> ① 权重矩阵布局需 `.T` 转置；② 拷贝操作需放在 `with torch.no_grad():` 中用 `.copy_()`；③ 默认 `float32` 只有约 `1e-7` 精度，精确对齐必须把模型和输入都转为 `float64`（`.double()`）。

> [!question]- 自检 4 · 保存 Checkpoint 并在后续继续训练时，为什么必须对优化器内部张量执行 `.detach().clone()`，加载时又要加 `weights_only=True`？
> `.detach().clone()` 确保导出快照与后续原地更新解耦；`weights_only=True` 限制 `torch.load` 只反序列化安全的张量与基本容器，避免加载来源不明文件时执行任意代码。

## 8　本篇收束与下文衔接

至此，项目二完成了从线性坍缩、ReLU 与稳定交叉熵，到纯 NumPy MLP 数值体检，再到 `MicroTorch` 全套重构与 PyTorch 对齐的闭环。

但第 5 节的平移测试留下了清晰证据：展平像素的全连接网络无法应对哪怕 1 格的笔画平移。下一篇 `[[P3_01 为什么图像不用 MLP：卷积运算、通道机制与手写 Conv2d]]` 将正式进入项目三，用局部感受野与权重共享解决空间结构丢失与平移敏感问题。

相关速查：[[98 原课索引与实验出处]] · [[99 术语与概念速查词典]]

---

[[P2_03 痛点重构（上）：手写 Dataset、DataLoader 与 nn.Module 容器]] ← [[00 总览与学习地图|学习地图]] → [[P3_01 为什么图像不用 MLP：卷积运算、通道机制与手写 Conv2d]]
