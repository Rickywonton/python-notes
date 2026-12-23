---
title: "P1_03 手写标量自动微分引擎与 PyTorch Autograd 对照"
stage: 模块三 · 项目一：投篮机学会计分
tags: [自动微分, Autograd, MicroTorch, Value, 拓扑排序, no_grad]
prerequisites:
  - "[[P1_02 导数灵敏度、偏导与负梯度：程序怎么知道往哪调]]"
course_ref: zh/ch2-pytorch-basics/ch2.1-ch2.2
---

# P1_03 手写标量自动微分引擎与 PyTorch Autograd 对照

> [!note] 项目一 · 第 3 / 4 篇
> [[P1_02 导数灵敏度、偏导与负梯度：程序怎么知道往哪调]] ← [[00 总览与学习地图|学习地图]] → [[P1_04 从单数到批量矩阵、张量底层内存与 MiniTensor 对齐]]
> 配套索引：[[98 原课索引与实验出处]] ｜ [[99 术语与概念速查词典]]

上一篇 [[P1_02 导数灵敏度、偏导与负梯度：程序怎么知道往哪调]] 用链式法则和 `+=` 手工推出了 `x * x + x` 与投篮机 MSE 的梯度。但每改一次模型公式就要重新推一遍导数、倒着重写反传代码，这在工程上根本不可维护。

本篇从零手写约 80 行纯 Python 标量版 **`MicroTorch v0.1`**（`Value` 类），让数值对象自己在前向计算时顺便记下“我是谁算出来的、收到梯度该怎么分给上游”。写完后，我们将它与真实 PyTorch 的 `Autograd` 逐项对照。

## 本篇目标与问题拆解

| 要解决的问题 | 核心结论 | 检验方式 |
| --- | --- | --- |
| 自动微分与符号求导、数值差分有何区别？ | 自动微分沿前向实际执行路径按链式法则精确传递梯度，兼顾速度与精度 | 三种求导方式对照表 |
| 怎么让对象记住计算来历和局部求导规则？ | 用 `data`、`grad`、`_prev`（`set` 去重）和 `_backward` 闭包保存 | 写出纯 Python 标量 `Value` 类 |
| 菱形图直接递归反传为什么会算错？ | 汇合节点上游未齐就被提前递归，导致同一子分支被重复累加多次 | 复现朴素递归错算，并用 DFS 后序拓扑逆序修复 |
| PyTorch 底层谁在干这些活？有哪些默认规则？ | `grad_fn`、`next_functions`、`AccumulateGrad` 负责图；三条默认规则省内存 | 实测打印图结构并验证三条默认规则 |
| 评估与更新参数时不想建图怎么办？ | 用支持嵌套和异常恢复的上下文管理器 `no_grad` 临时关闭构图 | 手写 `no_grad` 并对照 PyTorch 四种模式开关 |

## 1　三种求导方式的分工

| 求导方式 | 做法 | 优点 | 局限 |
| --- | --- | --- | --- |
| **数值差分** | 拨动 `eps=1e-6` 算 `(f(x+eps)-f(x))/eps` | 不用管公式结构，几行就能写 | 参数有 $N$ 个就要跑 $N$ 次前向；存在截断与舍入误差 |
| **符号求导** | 像人一样把算式化简成解析表达式 | 得到可读的精确公式 | 算式嵌套深时表达式指数膨胀，难处理 `if`/循环 |
| **自动微分（Autograd）** | 前向算值时同步记录简单算子依赖，反向按链式法则一次扫过 | 精度与符号求导一致，只需一次前向 + 一次反向即可得全部参数梯度 | 需要额外内存保存前向计算图与必要中间值 |

PyTorch 用的正是**动态计算图模式的反向自动微分**：代码每跑一步算子，计算图就跟着长出一格；调用 `loss.backward()` 时，沿着图从终点往起点走一遍，把所有参数的梯度算齐。

## 2　手写 `Value` 类：让数字记住来历

设计 `Value` 只需要四个核心属性（利用 [[O08 让对象支持调用、索引和 with]] 学过的运算符重载与 [[P03 函数执行机制：作用域LEGB、参数传递、args与kwargs、闭包]] 学过的闭包）：

- `self.data`：当前标量的实际浮点数；
- `self.grad`：最终损失对本节点的偏导数，初始化为 `0.0`；
- `self._prev`：生成本节点的直接输入节点集合（用 `set` 去重，避免 `x + x` 时存入重复引用）；
- `self._backward`：一个无参数闭包函数，负责把 `self.grad` 按本算子的局部导数**累加（`+=`）**到 `_prev` 各节点的 `.grad` 上。

### 先复现一个经典 bug：菱形图不能直接递归

如果图里存在分叉再汇合（例如 `a = x + 1`，`b = a * 2`，`c = a + 3`，`y = b * c`），画出依赖关系：

```text
          ┌─→ b = a * 2 ─┐
x ─→ a ───┤              ├─→ y = b * c
          └─→ c = a + 3 ─┘
```

假设我们图省事，在 `_backward()` 末尾直接递归调用上游节点的 `_backward()`：

```python
class NaiveValue:
    def __init__(self, data, _children=()):
        self.data = float(data)
        self.grad = 0.0
        self._prev = list(_children)
        self._backward = lambda: None

    def __add__(self, other):
        other = other if isinstance(other, NaiveValue) else NaiveValue(other)
        out = NaiveValue(self.data + other.data, (self, other))
        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, NaiveValue) else NaiveValue(other)
        out = NaiveValue(self.data * other.data, (self, other))
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def naive_backward(self):
        self.grad = 1.0
        def recurse(node):
            node._backward()
            for child in node._prev:
                recurse(child)
        recurse(self)

x = NaiveValue(2.0)
a = x + 1.0        # 3
b = a * 2.0        # 6
c = a + 3.0        # 6
y = b * c          # 36
y.naive_backward()
# 解析解: y = (2x+2)(x+4) = 2x^2 + 10x + 8 => dy/dx = 4x + 10 = 18
print(f"y={y.data:.1f} | 朴素递归 x.grad={x.grad:.1f} | 正确解析解=18.0")
```

```text
y=36.0 | 朴素递归 x.grad=30.0 | 正确解析解=18.0
```

错误非常隐蔽：代码没有报错，但 `x.grad` 算成了 `30.0`（正确答案是 `18.0`）。原因很清楚：
1. 在 `y = b * c` 中，`y._backward()` 先写入了 `b.grad = 6.0` 和 `c.grad = 6.0`；
2. 递归先进入 `b`，`b._backward()` 把 `2 * 6.0 = 12.0` 累加到 `a.grad`，随后提前递归执行了 `a._backward()`，把这 `12.0` 传给 `x.grad`；
3. 递归再进入 `c`，`c._backward()` 又把 `1 * 6.0 = 6.0` 累加到 `a.grad`（此时 `a.grad` 变成 `18.0`），然后**第二次**执行 `a._backward()`，把 `18.0` 再次累加给 `x.grad`，最终得到 `12.0 + 18.0 = 30.0`。

正确解法是 **DFS 后序拓扑排序 + 逆序执行**：先做一次深度优先遍历，保证一个节点在它**所有直接下游节点**都执行完 `_backward()` 之后，才轮到自己执行 `_backward()`。这样每个节点在整轮反向传播里**精确只执行一次**，执行时它的 `.grad` 已经收齐了所有路径的贡献。

### 完整版 `MicroTorch v0.1`（纯 Python 标量 `Value`）

```python
class Value:
    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._prev = set(_children)
        self._op = _op
        self._backward = lambda: None

    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), "+")
        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        out._backward = _backward
        return out

    def __radd__(self, other):
        return self + other

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), "*")
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        return out

    def __rmul__(self, other):
        return self * other

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __pow__(self, exponent):
        assert isinstance(exponent, (int, float)), "仅支持标量常数幂"
        out = Value(self.data ** exponent, (self,), f"**{exponent}")
        def _backward():
            self.grad += (exponent * (self.data ** (exponent - 1))) * out.grad
        out._backward = _backward
        return out

    def backward(self):
        topo = []
        visited = set()

        def build_topo(node):
            if node not in visited:
                visited.add(node)
                for child in node._prev:
                    build_topo(child)
                topo.append(node)

        build_topo(self)
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()

# 1. 验证菱形图
x = Value(2.0)
a = x + 1.0
b = a * 2.0
c = a + 3.0
y = b * c
y.backward()
print(f"菱形图 y={y.data:.1f} | Value x.grad={x.grad:.1f} (解析解=18.0)")

# 2. 用 Value 重写纯线性投篮机训练一步
records = [(2, 4.0), (3, 5.5), (4, 8.0), (5, 10.5), (6, 12.0)]
w, b = Value(2.0), Value(-2.0)
lr = 0.04
for step in range(5):
    w.grad = 0.0
    b.grad = 0.0
    loss = sum((w * rx + b - ry) ** 2 for rx, ry in records) * (1.0 / len(records))
    loss.backward()
    w.data -= lr * w.grad
    b.data -= lr * b.grad
    print(f"step={step + 1} loss={loss.data:.4f} w={w.data:.4f} b={b.data:.4f}")
```

```text
菱形图 y=36.0 | Value x.grad=18.0 (解析解=18.0)
step=1 loss=4.1000 w=2.6560 b=-1.8400
step=2 loss=1.3129 w=2.3162 b=-1.9027
step=3 loss=0.5806 w=2.4858 b=-1.8517
step=4 loss=0.3860 w=2.3948 b=-1.8590
step=5 loss=0.3321 w=2.4372 b=-1.8366
```

> [!example]- 随堂动手 · 先预测 → 改一行 → 看输出 → 解释原因（漏写梯度清零会发生什么）
> 1. **先预测**：上面循环里每步先写 `w.grad = 0.0` 和 `b.grad = 0.0` 归零。若把这两行注释掉，已知第 1 步结束时 `w=2.6560`、`w.grad=-16.4000`，第 2 步 `w` 会像正常版那样回调到 `2.3162`，还是继续往更大值冲？第 3 步损失会比初始 `4.1000` 更低还是更高？
> 2. **改一行**：注释掉循环里的 `w.grad = 0.0` 和 `b.grad = 0.0`，重新运行。
> 3. **看输出**：第 2 步 `w` 反而冲到 `2.9722`（`b=-1.7427`），导致第 3 步损失飙升到 `6.2063`（比没训练的 `4.1000` 还高），后续剧烈震荡：`step=4 loss=0.3432 -> step=5 loss=5.7319`。
> 4. **解释原因**：`Value` 内部每次反传都执行 `+=`。不清零时，第 1 步的旧负梯度 `-16.4` 仍留在 `w.grad` 里；第 2 步本应是正梯度（拉回 `w`），加上 `-16.4` 后仍为负（`-7.9040`），直接把参数推过头。真实 PyTorch 的 `optimizer.zero_grad()` 干的正是清零这件事。

> [!question]- 思考 2 · 如果 `a = x + x`，为什么 `_prev` 要用 `set` 而不是 `list`？
> 若用 `list`，`build_topo` 会遍历到两次同一个 `x`（虽然有 `visited` 去重，`_prev` 用 `set` 更直接表达「依赖的唯一父节点集合」），且在 `_backward` 内部仍对 `self` 和 `other` 分别执行 `+= out.grad`，因此 `x.grad` 会正确得到 `1.0 + 1.0 = 2.0`。

## 3　逐项对照真实 PyTorch `Autograd`

换成 PyTorch 零维张量，看它内部是谁在扮演 `Value` 的 `_op`、`_prev` 和叶子累加器：

```python
import torch

x = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
a = x + 1.0
b = a * 2.0
c = a + 3.0
y = b * c

print(f"x.is_leaf={x.is_leaf}, x.grad_fn={x.grad_fn}")
print(f"y.is_leaf={y.is_leaf}, y.grad_fn={type(y.grad_fn).__name__}")
print(f"y.next_functions={[type(fn).__name__ if fn else None for fn, _ in y.grad_fn.next_functions]}")
print(f"b.next_functions={[type(fn).__name__ if fn else None for fn, _ in b.grad_fn.next_functions]}")
print(f"a.next_functions={[type(fn).__name__ if fn else None for fn, _ in a.grad_fn.next_functions]}")

y.backward()
print(f"反向后: x.grad={x.grad.item():.1f}, a.grad={a.grad}, y.grad={y.grad}")
```

```text
x.is_leaf=True, x.grad_fn=None
y.is_leaf=False, y.grad_fn=MulBackward0
y.next_functions=['MulBackward0', 'AddBackward0']
b.next_functions=['AddBackward0', None]
a.next_functions=['AccumulateGrad', None]
反向后: x.grad=18.0, a.grad=None, y.grad=None
```

对照表：

| 手写 `Value` | PyTorch `Autograd` | 职责 |
| --- | --- | --- |
| `_op` + `_backward` 闭包 | `grad_fn`（如 `MulBackward0`、`AddBackward0`） | 记住前向算子与对应反向函数 |
| `_prev` 集合 | `grad_fn.next_functions` | 指向下一级上游的 `grad_fn` 节点 |
| 叶子节点的 `self.grad += g` | `AccumulateGrad` 节点 | 把流入叶子张量的梯度累加到 `.grad` |

### PyTorch `Autograd` 三条默认规则

为了节省显存并避免误用，PyTorch 默认遵守以下三条规则：

```python
import torch

# 规则 1：中间非叶子节点默认不保留 .grad（前例已看到 a.grad is None）
x = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
a = x * 3.0
a.retain_grad()  # 只有显式声明才保留
y = a + 1.0
y.backward()
print(f"规则1 retain_grad 后 a.grad={a.grad.item():.1f}")

# 规则 2：对非标量调用 backward() 必须传入同形状权重向量（VJP）
v = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
z = v * v
try:
    z.backward()
except RuntimeError as err:
    print(f"规则2 报错: {err}")
z.backward(torch.tensor([1.0, 1.0, 1.0]))
print(f"规则2 传入权重后 v.grad={v.grad.tolist()}")

# 规则 3：backward() 后默认释放计算图，二次调用会报错
p = torch.tensor(2.0, requires_grad=True)
q = p * p * p
q.backward()
try:
    q.backward()
except RuntimeError as err:
    print(f"规则3 二次反向报错: {str(err).splitlines()[0]}")
```

```text
规则1 retain_grad 后 a.grad=1.0
规则2 报错: grad can be implicitly created only for scalar outputs
规则2 传入权重后 v.grad=[2.0, 4.0, 6.0]
规则3 二次反向报错: Trying to backward through the graph a second time (or directly access saved tensors after they have already been freed). Saved intermediate values of the graph are freed when you call .backward() or autograd.grad(). Specify retain_graph=True if you need to backward through the graph a second time or if you need to access saved tensors after calling backward.
```

另外务必记住一个常见误解：**`loss.backward()` 只负责把梯度写进 `.grad`，绝不会自动修改任何参数值**。修改参数值永远是下一步（`change()` 或 `optimizer.step()`）的职责。

## 4　关闭构图：`no_grad` 与 PyTorch 四种模式开关

在**更新参数**或**模型评估**阶段，我们不需要计算梯度。如果继续建图，既白耗内存又拖慢速度。利用 [[P04 迭代器、生成器、异常处理与上下文管理器with]] 学过的上下文管理器 `with`，20 行就能写出支持嵌套与异常安全恢复的 `no_grad`：

```python
_GRAD_ENABLED = True

def is_grad_enabled():
    return _GRAD_ENABLED

class no_grad:
    def __init__(self):
        self._prev = True

    def __enter__(self):
        global _GRAD_ENABLED
        self._prev = _GRAD_ENABLED
        _GRAD_ENABLED = False
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        global _GRAD_ENABLED
        _GRAD_ENABLED = self._prev

print("外层:", is_grad_enabled())
with no_grad():
    print("第1层 with 内:", is_grad_enabled())
    with no_grad():
        print("第2层嵌套内:", is_grad_enabled())
    print("退出第2层后(仍应为False):", is_grad_enabled())
print("退出第1层后:", is_grad_enabled())

try:
    with no_grad():
        raise ValueError("模拟中途异常")
except ValueError:
    pass
print("异常退出后恢复:", is_grad_enabled())
```

```text
外层: True
第1层 with 内: False
第2层嵌套内: False
退出第2层后(仍应为False): False
退出第1层后: True
异常退出后恢复: True
```

在 PyTorch 里有四个相关开关：

| PyTorch 开关 | 作用 | 与 `no_grad` 的底层区别 |
| --- | --- | --- |
| `torch.no_grad()` | 临时关闭 Autograd 建图 | 最常用；参数更新、验证循环都用它 |
| `torch.enable_grad()` | 在 `no_grad()` 内部局部重新开启建图 | 用于局部需要求导的特殊逻辑 |
| `torch.set_grad_enabled(flag)` | 动态传布尔值 `True/False` | 方便封装统一函数（如 `train` vs `eval`） |
| `torch.inference_mode()` | 更激进的只读推理模式 | 除了不建图，还关闭视图追踪与版本计数器，开销更低；产出张量不能再切回 `enable_grad` 参与求导 |

```python
import torch

x = torch.tensor(2.0, requires_grad=True)
with torch.no_grad():
    y1 = x * 3.0
    print(f"no_grad: requires_grad={y1.requires_grad}")
    with torch.enable_grad():
        y2 = x * 3.0
        print(f"  nested enable_grad: requires_grad={y2.requires_grad}")

with torch.inference_mode():
    y3 = x * 3.0
    print(f"inference_mode: requires_grad={y3.requires_grad}, is_inference={y3.is_inference()}")
```

```text
no_grad: requires_grad=False
  nested enable_grad: requires_grad=True
inference_mode: requires_grad=False, is_inference=True
```

## 5　对应原课位置

| 本篇内容 | 原课 `zh` 对应小节 | 工程定位 |
| --- | --- | --- |
| 自动微分、动态计算图与拓扑逆序 | `Ch2.1` | 透视 `loss.backward()` 底层工作原理 |
| `grad_fn`、`AccumulateGrad`、默认规则与梯度模式 | `Ch2.2` | 排查常见 Autograd 报错与内存泄漏 |

## 6　自检题

> [!question]- 自检 1 · 菱形图中为什么朴素递归调用 `_backward()` 会算出错误梯度？
> 因为汇合点依赖的节点会在不同路径上被访问多次，每次访问时它的 `_backward()` 都会重复把已经累加的梯度往更上游传一遍；必须先做 DFS 后序拓扑排序再逆序执行，确保每个节点只执行一次。

> [!question]- 自检 2 · `loss.backward()` 执行完后，模型的权重参数 `w` 发生改变了吗？
> 没有。`backward()` 只计算并累加梯度到 `w.grad` 中，修改 `w` 必须在下一步显式执行更新（且通常包在 `with torch.no_grad():` 里）。

> [!question]- 自检 3 · PyTorch 中如果一个张量不是标量（如 `z` 形状为 `(3,)`），直接调用 `z.backward()` 会怎样？
> 会抛出 `RuntimeError: grad can be implicitly created only for scalar outputs`。必须先 `sum()`/`mean()` 归约成标量，或传入同形状的权重向量 `gradient`。

> [!question]- 自检 4 · 嵌套的 `with no_grad():` 里如果直接写 `_GRAD_ENABLED = True` 退出，会有什么 bug？
> 内层退出时会提前把外层的 `False` 覆盖成 `True`，导致外层后续代码意外开始建图。必须在 `__enter__` 保存旧状态到 `self._prev`，在 `__exit__` 恢复 `self._prev`。

## 本篇收束与下文衔接

本篇完成了从“手推偏导”到“自动微分”的跃迁：用纯 Python 写通了标量版 `MicroTorch v0.1`（`Value`），用实测对照了 PyTorch 的 `grad_fn`、`next_functions`、`AccumulateGrad`、三条默认规则与四种梯度模式开关。

**留给下一篇的问题**：标量 `Value` 每次只能算 1 个数字。当投篮机开始区分两分球与三分球、同时为几十名球员计算多项指标时，靠标量循环建图既慢又繁琐。下一篇 [[P1_04 从单数到批量矩阵、张量底层内存与 MiniTensor 对齐]] 将零基础补齐向量/矩阵线性代数、掀开 PyTorch Tensor 的底层内存与 Dispatcher，并把 `Value` 升级为张量版 **`MiniTensor`**，与 PyTorch `float64` 做到 `< 1e-12` 对齐。

---

[[P1_02 导数灵敏度、偏导与负梯度：程序怎么知道往哪调]] ← [[00 总览与学习地图|学习地图]] → [[P1_04 从单数到批量矩阵、张量底层内存与 MiniTensor 对齐]]
