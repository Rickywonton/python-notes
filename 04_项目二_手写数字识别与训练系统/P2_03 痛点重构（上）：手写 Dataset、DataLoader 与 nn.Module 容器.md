---
title: "P2_03 痛点重构（上）：手写 Dataset、DataLoader 与 nn.Module 容器"
stage: 模块四 · 项目二：手写数字识别与训练系统
tags: [MicroTorch, Dataset, DataLoader, collate_fn, nn.Module, Parameter, Buffer, state_dict]
prerequisites:
  - "[[P2_02 纯 NumPy 两层 MLP、中心差分体检与裸张量训练痛点]]"
course_ref: zh/ch2-pytorch/ch2.3-ch2.4
---

# P2_03 痛点重构（上）：手写 Dataset、DataLoader 与 nn.Module 容器

> [!note] 项目二 · 第 3 / 4 篇
> [[P2_02 纯 NumPy 两层 MLP、中心差分体检与裸张量训练痛点]] ← [[00 总览与学习地图|学习地图]] → [[P2_04 痛点重构（下）：优化器、断点续训、PyTorch 对齐与实战]]

## 承接上篇与本篇问题拆解

在 `P2_02` 的裸张量训练循环里，我们亲眼看到了四类工程痛点。本篇先用 `MicroTorch` 手写解决前两个痛点——**数据流**与**模型容器**，再逐项对照 PyTorch 官方的 `Dataset`、`DataLoader`、`nn.Module`、`Parameter` 与 `Buffer`。

| 编号 | 裸张量痛点 | 本篇要回答的问题 | 手写落点 | PyTorch 对照 |
| --- | --- | --- | --- | --- |
| 痛点一 | 手动切批漏尾批、洗牌拆散特征与标签、变长样本无法堆叠 | 如何把“按编号取一条样本”和“每轮洗牌、分批、拼装”解耦？ | `MiniDataset`、`MiniDataLoader`、`default_collate`、`pad_sequence_collate` | `TensorDataset`、`DataLoader`、`IterableDataset` |
| 痛点二 | 散落权重难收集、子层嵌套靠手动拼接、评估忘关统计量更新 | 如何让模型自动登记参数、缓冲区与子模块，并支持递归遍历、安全存档与模式切换？ | `MiniParameter`、`MiniModule`、`register_buffer`、`state_dict` / `load_state_dict` | `nn.Module`、`nn.Parameter`、`ModuleList`、`Sequential`、`nn.functional` |

## 1　痛点一（数据流）：从全量/单条到 Mini-batch

训练循环每次喂多少条样本，直接决定内存开销与梯度稳定性：

| 策略 | 每次更新样本数 | 主要局限 | 适用场景 |
| --- | --- | --- | --- |
| Full-batch（全量） | 全部 $N$ 条 | 样本稍大就放不下内存；每轮只更新 1 次参数，收敛慢 | 极小数据集或做梯度对齐检查 |
| Single-sample（单条） | $1$ 条 | 无法利用向量化/矩阵并行；单条噪声大，损失剧烈震荡 | 在线流式更新 |
| **Mini-batch（小批量）** | $B$ 条（如 `32`、`64`） | 需处理尾批不足 $B$ 条、每轮洗牌与样本拼接 | 绝大多数深度学习训练 |

把数据读取拆成两层职责：

1. **`MiniDataset`**：只回答两个问题——共有多少条样本（`__len__`）、第 `index` 条样本是什么（`__getitem__`）。
2. **`MiniDataLoader`**：接收数据集，负责每轮生成洗牌后的下标、按 `batch_size` 切片、按 `drop_last` 处理尾批，并调用 `collate_fn` 把若干条样本拼成一个批次数组，用 `yield` 惰性产出。

`default_collate` 使用 `np.stack(..., axis=0)` 沿新建的第 0 维堆叠。对比 `np.concatenate`：

- `np.stack` 会**新增批次维度**：2 个形状 `(3,)` 的样本堆成 `(2, 3)`。
- `np.concatenate` 会**沿已有维度首尾相接**：2 个形状 `(3,)` 的样本拼成 `(6,)`，样本边界丢失。

```python
import numpy as np


class MiniDataset:
    def __len__(self) -> int:
        raise NotImplementedError("子类必须实现 __len__")

    def __getitem__(self, index: int):
        raise NotImplementedError("子类必须实现 __getitem__")


class TensorPairDataset(MiniDataset):
    def __init__(self, X, y) -> None:
        self.X = np.asarray(X)
        self.y = np.asarray(y)
        if len(self.X) != len(self.y):
            raise ValueError(f"样本数不一致: len(X)={len(self.X)}, len(y)={len(self.y)}")

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, index: int):
        return self.X[index], self.y[index]


def default_collate(batch):
    xs = np.stack([np.asarray(item[0]) for item in batch], axis=0)
    ys = np.stack([np.asarray(item[1]) for item in batch], axis=0)
    return xs, ys


class MiniDataLoader:
    def __init__(
        self,
        dataset: MiniDataset,
        batch_size: int = 1,
        shuffle: bool = False,
        drop_last: bool = False,
        collate_fn=None,
        seed: int | None = None,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size 必须 >= 1，收到 {batch_size}")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.collate_fn = default_collate if collate_fn is None else collate_fn
        self.seed = seed
        self._epoch = 0

    def __len__(self) -> int:
        n = len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return (n + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        n = len(self.dataset)
        indices = np.arange(n)
        if self.shuffle:
            epoch_seed = None if self.seed is None else self.seed + self._epoch
            self._epoch += 1
            np.random.default_rng(epoch_seed).shuffle(indices)

        for start in range(0, n, self.batch_size):
            batch_indices = indices[start : start + self.batch_size]
            if self.drop_last and len(batch_indices) < self.batch_size:
                break
            samples = [self.dataset[int(i)] for i in batch_indices]
            yield self.collate_fn(samples)


X_raw = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, 15]])
y_raw = np.array([0, 1, 0, 1, 0])
ds = TensorPairDataset(X_raw, y_raw)

loader_keep = MiniDataLoader(ds, batch_size=2, shuffle=False, drop_last=False)
loader_drop = MiniDataLoader(ds, batch_size=2, shuffle=False, drop_last=True)
print("drop_last=False len:", len(loader_keep), "shapes:", [xb.shape for xb, _ in loader_keep])
print("drop_last=True  len:", len(loader_drop), "shapes:", [xb.shape for xb, _ in loader_drop])

loader_shuf = MiniDataLoader(ds, batch_size=2, shuffle=True, seed=42)
ep0 = [yb.tolist() for _, yb in loader_shuf]
ep1 = [yb.tolist() for _, yb in loader_shuf]
loader_replay = MiniDataLoader(ds, batch_size=2, shuffle=True, seed=42)
ep0_replay = [yb.tolist() for _, yb in loader_replay]
print("shuffle ep0:", ep0)
print("shuffle ep1:", ep1)
print("ep0 replay matches:", ep0 == ep0_replay)

pair = [X_raw[0], X_raw[1]]
print("np.stack shape:", np.stack(pair, axis=0).shape)
print("np.concatenate shape:", np.concatenate(pair, axis=0).shape)
```

```text
drop_last=False len: 3 shapes: [(2, 3), (2, 3), (1, 3)]
drop_last=True  len: 2 shapes: [(2, 3), (2, 3)]
shuffle ep0: [[0, 0], [1, 1], [0]]
shuffle ep1: [[0, 1], [0, 0], [1]]
ep0 replay matches: True
np.stack shape: (2, 3)
np.concatenate shape: (6,)
```

注意三个实现细节：

- `seed + self._epoch` 让每一轮拥有**不同的**打乱顺序，同时在相同初始 `seed` 下重跑程序又能逐轮复现。
- `__iter__` 使用 `yield`（生成器，回扣 `P04`）：每次 `for xb, yb in loader:` 只在内存里组装当前一批，不会提前复制整个数据集。
- 评估集应设置 `shuffle=False` 且 `drop_last=False`，确保每条验证样本都被且仅被评估一次。

> [!question]- 思考 · 为什么洗牌时必须打乱下标数组 `indices`，而不是分别对 `X` 和 `y` 调用 `shuffle`？
> 分别打乱 `X` 和 `y` 会使用两次独立的随机置换，特征和标签立刻错位，模型学到的将是无意义的随机对应关系。只打乱一份 `indices` 再用 `self.dataset[int(i)]` 取样本，特征与标签始终成对移动。

## 2　变长样本的动态补齐：`pad_sequence_collate` 与掩码

文本、语音或投篮事件流等样本长度不一。直接把变长序列交给 `default_collate` 的 `np.stack` 会直接报 `ValueError`。解法是编写自定义 `collate_fn`：先找当前 batch 的最大长度 `max_len`，在右侧填充 `pad_value`，并同步输出布尔掩码 `mask`（`True` 表示真实位置，`False` 表示补齐位置）。

```python
import numpy as np


def pad_sequence_collate(batch, pad_value: int = 0):
    max_len = max((len(seq) for seq, _ in batch), default=0)
    padded = np.full((len(batch), max_len), pad_value, dtype=np.int64)
    mask = np.zeros((len(batch), max_len), dtype=bool)
    for row, (seq, _) in enumerate(batch):
        length = len(seq)
        if length > 0:
            padded[row, :length] = seq
            mask[row, :length] = True
    labels = np.array([label for _, label in batch], dtype=np.int64)
    return padded, mask, labels


samples = [([1, 2], 0), ([3, 4, 5, 6], 1), ([7], 0)]
try:
    np.stack([np.asarray(seq) for seq, _ in samples], axis=0)
except ValueError as err:
    print("np.stack failed:", err)

padded, mask, labels = pad_sequence_collate(samples, pad_value=0)
print("padded:\n", padded)
print("mask:\n", mask)
print("labels:", labels)
```

```text
np.stack failed: all input arrays must have the same shape
padded:
 [[1 2 0 0]
 [3 4 5 6]
 [7 0 0 0]]
mask:
 [[ True  True False False]
 [ True  True  True  True]
 [ True False False False]]
labels: [0 1 0]
```

项目四处理不定长投篮事件流、项目五处理文本序列时，掩码 `mask` 会用来确保模型忽略补齐位置，不把 `pad_value` 当成真实事件计入损失或注意力。

> [!question]- 思考 · 为什么在 `collate_fn` 里按“当前 batch 的最大长度”补齐，而不是提前把整个数据集都补齐到全局最长？
> 按整个数据集全局最长补齐会让只包含短序列的批次也携带大量无效 `pad_value`，白白浪费内存与矩阵计算量。按批动态补齐只把当前批对齐到组内最长样本，计算更紧凑。

## 3　对照 PyTorch `TensorDataset` 与 `DataLoader`

PyTorch 官方的 `TensorDataset` 和 `DataLoader` 复用完全相同的 `__len__` / `__getitem__` / `collate_fn` 协议。下面的代码验证了可复现洗牌、丢尾批与变长补齐（`torch.nn.utils.rnn.pad_sequence`）：

```python
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, TensorDataset

X_t = torch.arange(15, dtype=torch.float32).reshape(5, 3)
y_t = torch.tensor([0, 1, 0, 1, 0], dtype=torch.long)
ds = TensorDataset(X_t, y_t)

gen = torch.Generator().manual_seed(42)
loader = DataLoader(ds, batch_size=2, shuffle=True, drop_last=False, generator=gen)
print("len(loader):", len(loader))
print("batches:", [(xb.shape, yb.tolist()) for xb, yb in loader])


class VarLenDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


def torch_pad_collate(batch):
    seqs = [torch.tensor(seq, dtype=torch.long) for seq, _ in batch]
    lengths = torch.tensor([len(s) for s in seqs], dtype=torch.long)
    padded = pad_sequence(seqs, batch_first=True, padding_value=0)
    labels = torch.tensor([label for _, label in batch], dtype=torch.long)
    return padded, lengths, labels


var_loader = DataLoader(
    VarLenDataset([([1, 2], 0), ([3, 4, 5, 6], 1), ([7], 0)]),
    batch_size=3,
    collate_fn=torch_pad_collate,
)
padded, lengths, labels = next(iter(var_loader))
print("padded:", padded.tolist())
print("lengths:", lengths.tolist())
print("labels:", labels.tolist())
```

```text
len(loader): 3
batches: [(torch.Size([2, 3]), [1, 1]), (torch.Size([2, 3]), [0, 0]), (torch.Size([1, 3]), [0])]
padded: [[1, 2, 0, 0], [3, 4, 5, 6], [7, 0, 0, 0]]
lengths: [2, 4, 1]
labels: [0, 1, 0]
```

工程里还会遇到四个 `DataLoader` 进阶参数，这里明确它们的作用与本机 CPU 边界：

| 参数 / 类型 | 作用 | 本机 Windows CPU 注意事项 |
| --- | --- | --- |
| `num_workers` | 开启多个子进程并行预取样本，减少主线程等 I/O 的空闲时间 | Windows 默认采用 `spawn` 启动子进程，创建多进程 `DataLoader` 的代码必须放进 `if __name__ == "__main__":` 保护块内，否则会递归重启报错 |
| `persistent_workers` | 当 `num_workers > 0` 时，跨 epoch 保留工作进程，省去每轮重新 `spawn` 的开销 | 仅在 `num_workers > 0` 时有效；内存占用会随进程持续保留 |
| `pin_memory` | 把 CPU 上的批次张量放进锁页内存（Page-locked Memory），加速主机到 CUDA GPU 的异步拷贝 | 本机为纯 CPU（无 CUDA），开启 `pin_memory=True` 不会带来传输加速，反而多出一次锁页分配开销 |
| `IterableDataset` | 只实现 `__iter__` 而非 `__len__`/`__getitem__`，适合流式大文件、实时日志等无法随机索引的数据源 | 不支持 `shuffle=True` 的随机下标洗牌，通常需要自己维护缓冲区做局部打乱 |

## 4　痛点二（模型容器）：树形 `MiniModule`、`Parameter` 与 `Buffer`

在 `O09` 中，我们写过单层参数登记。真实网络是**树形结构**（例如 `model` 里有 `fc1`、`fc2`，`fc1` 里又有 `weight`、`bias`）。`MiniModule` 用三本内部账簿解决自动登记与递归遍历：

- `_parameters`：需要优化器更新的可训练参数（`MiniParameter`）。
- `_buffers`：不求导、但必须随模型保存/恢复的状态数组（例如滑动均值 `running_mean`）。
- `_modules`：嵌套的子模块（`MiniModule`）。

这里有四个关键机制：

1. **为什么 `__init__` 里必须用 `object.__setattr__`？**  
   直接写 `self._parameters = {}` 会触发我们自己重写的 `__setattr__`，而此时 `_parameters` 还没建好，会引发查找缺失或无限递归。用 `object.__setattr__` 直接写入实例字典绕开自定义分拣逻辑。
2. **`__setattr__` 自动分拣与旧登记清理**  
   赋值 `self.w = MiniParameter(...)` 时自动登记进 `_parameters`；如果之后把 `self.w` 重新赋值为普通整数或普通 `np.ndarray`，必须把旧名字从 `_parameters` 中删掉，否则 `parameters()` 还会返回已经失效的旧对象。
3. **为什么普通 `np.ndarray`（或 PyTorch 里普通 `Tensor(requires_grad=True)`）不进 `parameters()`？**  
   `__setattr__` 只识别 `MiniParameter`（PyTorch 中是 `nn.Parameter`）类型。普通张量即便开启了梯度，也只是普通属性，不会被优化器收集。
4. **为什么不能用普通 Python `list` 装子层？**  
   `self.layers = [MiniLinear(...), MiniLinear(...)]` 在 `__setattr__` 看来只是一个 `list` 对象，不是 `MiniModule`，不会登记进 `_modules`，递归遍历 `parameters()` 时会全部漏掉。

此外还要注意两个安全设计：

- **与 `P1_04` `MiniTensor` 的接口衔接**：下面让 `MiniParameter` 直接继承 [[P1_04 从单数到批量矩阵、张量底层内存与 MiniTensor 对齐]] 的 `MiniTensor`（默认 `requires_grad=True`），`MiniLinear.forward(x)` 直接用 `x_t @ self.weight.T + self.bias` 保留自动微分计算图。为保证本页代码块可独立运行，我们在顶部内联了精简同构版 `MiniTensor`。
- `named_parameters` 用 `yield from` 递归拼接带点路径（如 `fc1.weight`），`state_dict()` 导出时必须 `.copy()`，防止调用方修改导出字典污染运行中的模型。
- `load_state_dict()` 必须**先全量校验所有键名与形状，再原地写入 `target[...] = incoming`**。这样既能保证出错时不会把模型改到一半（原子性），又能保持优化器持有的参数数组引用不被换掉。

```python
import numpy as np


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

    @property
    def T(self):
        ng = self.requires_grad
        out = MiniTensor(self.data.T, ng, (self,) if ng else ())
        if ng:
            def _bw():
                _acc(self, out.grad.T)
            out._backward = _bw
        return out


class MiniParameter(MiniTensor):
    def __init__(self, data) -> None:
        super().__init__(data, requires_grad=True)


class MiniModule:
    def __init__(self) -> None:
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_buffers", {})
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "training", True)

    def __setattr__(self, name: str, value: object) -> None:
        params = self.__dict__.get("_parameters")
        buffers = self.__dict__.get("_buffers")
        modules = self.__dict__.get("_modules")

        if params is not None and name in params and not isinstance(value, MiniParameter):
            del params[name]
        if modules is not None and name in modules and not isinstance(value, MiniModule):
            del modules[name]
        if buffers is not None and name in buffers:
            if isinstance(value, np.ndarray) and not isinstance(value, (MiniParameter, MiniModule)):
                buffers[name] = np.asarray(value, dtype=np.float64)
                object.__setattr__(self, name, buffers[name])
                return
            del buffers[name]

        if isinstance(value, MiniParameter):
            if params is None:
                raise AttributeError("在赋值参数前必须先调用 super().__init__()")
            params[name] = value
        elif isinstance(value, MiniModule):
            if modules is None:
                raise AttributeError("在赋值子模块前必须先调用 super().__init__()")
            modules[name] = value

        object.__setattr__(self, name, value)

    def register_buffer(self, name: str, array) -> None:
        if name in self._parameters:
            del self._parameters[name]
        if name in self._modules:
            del self._modules[name]
        buf = np.array(array, dtype=np.float64, copy=True)
        self._buffers[name] = buf
        object.__setattr__(self, name, buf)

    def named_parameters(self, prefix: str = ""):
        for name, param in self._parameters.items():
            full_name = f"{prefix}.{name}" if prefix else name
            yield full_name, param
        for mod_name, module in self._modules.items():
            sub_prefix = f"{prefix}.{mod_name}" if prefix else mod_name
            yield from module.named_parameters(prefix=sub_prefix)

    def parameters(self):
        for _, param in self.named_parameters():
            yield param

    def named_buffers(self, prefix: str = ""):
        for name, buf in self._buffers.items():
            full_name = f"{prefix}.{name}" if prefix else name
            yield full_name, buf
        for mod_name, module in self._modules.items():
            sub_prefix = f"{prefix}.{mod_name}" if prefix else mod_name
            yield from module.named_buffers(prefix=sub_prefix)

    def state_dict(self) -> dict[str, np.ndarray]:
        state = {name: param.data.copy() for name, param in self.named_parameters()}
        for name, buf in self.named_buffers():
            state[name] = buf.copy()
        return state

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        targets = {name: param.data for name, param in self.named_parameters()}
        for name, buf in self.named_buffers():
            targets[name] = buf

        missing = set(targets) - set(state)
        unexpected = set(state) - set(targets)
        if missing or unexpected:
            raise KeyError(f"缺失键: {sorted(missing)}, 多余键: {sorted(unexpected)}")

        converted = {}
        for name, target_arr in targets.items():
            arr = np.asarray(state[name], dtype=np.float64)
            if arr.shape != target_arr.shape:
                raise ValueError(f"键 {name!r} 形状不匹配: 期望 {target_arr.shape}, 收到 {arr.shape}")
            converted[name] = arr

        for name, target_arr in targets.items():
            target_arr[...] = converted[name]

    def train(self, mode: bool = True):
        object.__setattr__(self, "training", bool(mode))
        for module in self._modules.values():
            module.train(mode)
        return self

    def eval(self):
        return self.train(False)

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)


class MiniLinear(MiniModule):
    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.weight = MiniParameter(np.ones((out_features, in_features)))
        self.bias = MiniParameter(np.zeros(out_features))

    def forward(self, x):
        x_t = x if isinstance(x, MiniTensor) else MiniTensor(x, requires_grad=False)
        return x_t @ self.weight.T + self.bias


class RunningMeanTracker(MiniModule):
    def __init__(self, num_features: int, momentum: float = 0.5) -> None:
        super().__init__()
        self.momentum = momentum
        self.register_buffer("running_mean", np.zeros(num_features))

    def forward(self, x):
        x_arr = np.asarray(x, dtype=np.float64)
        if self.training:
            self.running_mean[:] = (1.0 - self.momentum) * self.running_mean + self.momentum * x_arr.mean(axis=0)
        return x_arr - self.running_mean


class DemoNet(MiniModule):
    def __init__(self) -> None:
        super().__init__()
        self.fc1 = MiniLinear(2, 3)
        self.tracker = RunningMeanTracker(3, momentum=0.5)
        self.plain_arr = np.array([9.0, 9.0])
        self.plain_list = [MiniLinear(3, 3)]


net = DemoNet()
print("named_parameters:", [n for n, _ in net.named_parameters()])
print("named_buffers:", [n for n, _ in net.named_buffers()])

net.fc1.bias = 0.0
print("after reassigning fc1.bias:", [n for n, _ in net.named_parameters()])

sd = net.state_dict()
sd["fc1.weight"][:] = 99.0
print("model weight unchanged after mutating sd:", float(net.fc1.weight.data[0, 0]))

bad_sd = net.state_dict()
bad_sd["fc1.weight"] = np.zeros((3, 2))
bad_sd["tracker.running_mean"] = np.zeros((99,))
try:
    net.load_state_dict(bad_sd)
except ValueError as err:
    print("load_state_dict rejected:", err)
print("fc1.weight still 1.0:", float(net.fc1.weight.data[0, 0]))
print("forward preserves MiniTensor:", isinstance(net.fc1(np.ones((1, 2))), MiniTensor), "requires_grad:", net.fc1(np.ones((1, 2))).requires_grad)
```

```text
named_parameters: ['fc1.weight', 'fc1.bias']
named_buffers: ['tracker.running_mean']
after reassigning fc1.bias: ['fc1.weight']
model weight unchanged after mutating sd: 1.0
load_state_dict rejected: 键 'tracker.running_mean' 形状不匹配: 期望 (3,), 收到 (99,)
fc1.weight still 1.0: 1.0
forward preserves MiniTensor: True requires_grad: True
```

> [!tip] 随堂动手 · 先预测 → 改一行代码 → 看输出 → 解释原因
> 1. **改一行**：在 `DemoNet.__init__` 中，把 `self.fc1 = MiniLinear(2, 3)` 临时放进列表：`self.fc1 = [MiniLinear(2, 3)]`（注：需注释掉后面直接访问 `net.fc1.bias` 的演示行）。
> 2. **先预测**：此时 `[n for n, _ in net.named_parameters()]` 会输出 `['fc1.0.weight', 'fc1.0.bias']` 还是 `[]`？
> 3. **再看输出与原因**：
>    > [!question]- 展开对照输出与原因
>    > 输出是 **`[]`**。就像上面 `self.plain_list` 一样，普通 Python `list` 不是 `MiniModule`（PyTorch 中不是 `nn.Module`），`__setattr__` 不会把它登记进 `_modules`，优化器也就完全看不到列表里面的层参数；动态层集合在 PyTorch 中必须用 `nn.ModuleList`。

> [!question]- 思考 · 为什么 `load_state_dict()` 要先检查完所有键和形状，再统一执行 `target[...] = incoming`？
> 如果边校验边写入，当第 1 个键校验通过并写入后、第 2 个键形状不匹配抛错，模型就会停留在“一半新权重、一半旧权重”的损坏状态。先全量校验再原地写入，既保证失败时不污染模型，又保持原有数组对象地址不变。

## 5　`train()` / `eval()` 递归切换与 `no_grad()` 的正交关系

`model.eval()` 和 `torch.no_grad()` 管的是**两件彼此正交的事**：

- `model.train()` / `model.eval()`：递归修改树上每个模块的 `self.training` 布尔标志，控制带状态或随机行为的层（如 `RunningMeanTracker`、`BatchNorm`、`Dropout`）。它**不会**关闭自动微分建图。
- `torch.no_grad()` / `torch.inference_mode()`：关闭计算图构建与梯度记录，节省显存与反向开销。它**不会**修改 `self.training`，也不会冻结 `running_mean` 等 Buffer。

验证模型时，标准写法是**两个都开**：先 `model.eval()`，再进 `with torch.no_grad():`（或 `with torch.inference_mode():`）。

下面的代码在真实 PyTorch 中同时验证：普通 `Tensor(requires_grad=True)` vs `nn.Parameter`、普通 `list` vs `nn.ModuleList`、`nn.Sequential`、`F.relu`，以及 `eval()` 与 `no_grad()` 的正交性：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class PyTorchDemoNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.raw_grad_tensor = torch.ones(2, requires_grad=True)
        self.param = nn.Parameter(torch.ones(2))
        self.plain_list = [nn.Linear(2, 2)]
        self.module_list = nn.ModuleList([nn.Linear(2, 2)])
        self.head = nn.Sequential(nn.Linear(2, 3), nn.ReLU())
        self.register_buffer("running_mean", torch.zeros(2))

    def forward(self, x):
        if self.training:
            with torch.no_grad():
                self.running_mean.mul_(0.5).add_(0.5 * x.mean(dim=0))
        return self.head(F.relu(x + self.param))


net = PyTorchDemoNet()
print("named_parameters:", [name for name, _ in net.named_parameters()])
print("named_buffers:", [name for name, _ in net.named_buffers()])

x_val = torch.tensor([[4.0, 6.0], [4.0, 6.0]])
with torch.no_grad():
    _ = net(x_val)
print("after no_grad() ONLY (training=True):", net.running_mean.tolist())

net.eval()
print("net.training:", net.training, "head[0].training:", net.head[0].training)
with torch.no_grad():
    _ = net(torch.tensor([[100.0, 200.0]]))
print("after eval() + no_grad():", net.running_mean.tolist())
```

```text
named_parameters: ['param', 'module_list.0.weight', 'module_list.0.bias', 'head.0.weight', 'head.0.bias']
named_buffers: ['running_mean']
after no_grad() ONLY (training=True): [2.0, 3.0]
net.training: False head[0].training: False
after eval() + no_grad(): [2.0, 3.0]
```

> [!question]- 思考 · 如果在验证循环里只写了 `with torch.no_grad():` 却忘了写 `model.eval()`，带滑动均值 Buffer 的层会发生什么？
> `with torch.no_grad():` 只关闭自动微分，不会把 `self.training` 改为 `False`。该层的前向代码仍会走 `if self.training:` 分支，导致验证样本的均值被写入 `running_mean`，污染训练统计量；项目三的 `BatchNorm` 和 `Dropout` 也会遇到完全相同的陷阱。

## 6　PyTorch 容器与函数接口对照表

| 组件 | 是否拥有可训练参数 | 主要职责与常见用法 |
| --- | :---: | --- |
| `nn.Module` | 可以 | 所有模型与层的树形基类，统一管理 `_parameters`、`_buffers`、`_modules`、`state_dict()`、`train()`/`eval()` |
| `nn.Parameter` | 是 | `Tensor` 子类，赋给 `nn.Module` 属性时自动注册进 `_parameters` |
| `register_buffer` | 否 | 注册非梯度状态张量（如均值、掩码），随 `state_dict()` 保存与加载、随 `.to(device)` 迁移 |
| `nn.ModuleList` | 转发子层 | 替代普通 `list` 存放动态数量子层，保证子层参数能被 `parameters()` 和 `state_dict()` 收集 |
| `nn.Sequential` | 转发子层 | 按顺序自动串联子层的容器，适合直链式结构 |
| `nn.functional` (`F`) | 否 | 无状态纯函数（如 `F.relu`、`F.cross_entropy`），不需登记参数，常写在 `forward()` 中 |

## 7　自检题

> [!question]- 自检 1 · `MiniDataLoader` 中 `len(loader)` 在 `n=5, batch_size=2` 时，`drop_last=False` 与 `drop_last=True` 分别是多少？
> `drop_last=False` 为 `ceil(5 / 2) = 3` 批（最后一批 1 条样本）；`drop_last=True` 为 `5 // 2 = 2` 批（丢弃最后 1 条样本）。

> [!question]- 自检 2 · 在 Windows 上使用 PyTorch `DataLoader(..., num_workers=2)` 为什么必须把启动代码放进 `if __name__ == "__main__":`？
> Windows 使用 `spawn` 创建子进程，子进程会重新导入主脚本模块。若没有 `if __name__ == "__main__":` 守卫，导入时又会再次尝试创建子进程，引发 `RuntimeError`。

> [!question]- 自检 3 · 在 `MiniModule.__init__` 中，为什么不能直接写 `self._parameters = {}`？
> 直接写 `self._parameters = {}` 会调用子类重写的 `__setattr__`。此时 `_parameters` 尚未创建，逻辑上无法依赖尚未初始化的账簿；使用 `object.__setattr__` 可直接写入实例 `__dict__` 完成初始化。

> [!question]- 自检 4 · 如果给 `nn.Module` 子类写 `self.w = torch.ones(3, requires_grad=True)`，`list(model.parameters())` 会包含 `self.w` 吗？
> 不会。`nn.Module.__setattr__` 只自动登记 `nn.Parameter` 实例，普通 `torch.Tensor` 即使 `requires_grad=True` 也不会进入 `parameters()` 与 `state_dict()`。

## 8　本篇收束与下文衔接

本篇用 `MicroTorch` 手写完成了痛点一（`MiniDataset` / `MiniDataLoader` / `collate_fn`）和痛点二（树形 `MiniModule` / `MiniParameter` / `Buffer` / `state_dict` / `train`/`eval`），并与 PyTorch 官方组件逐项对照。

现在数据能按批稳定流进模型，模型也能递归收集参数并切换模式。但还有三个缺口：优化器如何不接收 `model` 却能原地更新权重、训练循环如何避免计算图泄漏与尾批失真、断点续训为什么不能只保存 `model.state_dict()`。下一篇 `[[P2_04 痛点重构（下）：优化器、断点续训、PyTorch 对齐与实战]]` 将补齐优化器、训练循环与 Checkpoint，并完成纯 NumPy 与 PyTorch 的 `~1e-16` 数值对齐与实战。

相关速查：[[98 原课索引与实验出处]] · [[99 术语与概念速查词典]]

---

[[P2_02 纯 NumPy 两层 MLP、中心差分体检与裸张量训练痛点]] ← [[00 总览与学习地图|学习地图]] → [[P2_04 痛点重构（下）：优化器、断点续训、PyTorch 对齐与实战]]
