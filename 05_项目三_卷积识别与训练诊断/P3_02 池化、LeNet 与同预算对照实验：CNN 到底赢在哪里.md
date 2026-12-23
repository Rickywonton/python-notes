---
title: "P3_02 池化、LeNet 与同预算对照实验：CNN 到底赢在哪里"
stage: 模块五 · 项目三 卷积识别与训练诊断
tags: [CNN, 池化, MaxPool, AvgPool, AdaptivePool, LeNet, 对照实验]
prerequisites:
  - "[[P3_01 为什么图像不用 MLP：卷积运算、通道机制与手写 Conv2d]]"
course_ref: zh/ch5-cnn/ch5.4-ch5.7
---

# P3_02 池化、LeNet 与同预算对照实验：CNN 到底赢在哪里

> [!note] 项目三 · 第 2 / 4 篇
> [[P3_01 为什么图像不用 MLP：卷积运算、通道机制与手写 Conv2d]] ← [[00 总览与学习地图|学习地图]] → [[P3_03 优化算法演进与学习率调度：为什么 SGD 震荡而 AdamW 稳健]]

## 承接上篇与本篇问题拆解

上一篇验证了卷积层如何用局部共享权重提取平移等变的特征图，但输出仍然保留了较大的高和宽。如果直接展平送进全连接分类头，参数量依然会反弹。同时，为了确认 CNN 不是靠“多训几轮”或“参数更多”侥幸取胜，必须设计一场公平的同预算对照实验。

| 要解决的问题 | 核心切入点 | 验收标准 |
| --- | --- | --- |
| 下采样时最大池化、平均池化与自适应池化丢掉了什么？ | 在 `[4, 0, 0, 0]` 2×2 窗口与变尺寸输入上直接比较输出 | 说清三者在峰值保留、均值平滑与动态核尺寸上的差异 |
| 4D 特征图怎样一步步变成 1D 分类向量？ | 逐层打印经典 `LeNet` 的张量形状与参数量 | 精确说出 Flatten 之前的 `16 × 5 × 5 = 400` 从何而来 |
| CNN 相比 MLP 到底赢在哪里？ | 先用 CNN 回到 `P2_04` 的 8×8 右移数字数据集做“救回旧错”闭环，再在 16×16 形状上做同预算对照 | 救回全部 5 个 `0 -> 1` 错例（`22.5% → 100.0%`），并对比原图与平移图准确率 |

---

## 1　池化层：下采样与信息取舍

池化层（Pooling）没有可学习参数，它只在每个通道内部独立划窗口、做聚合。常用三种池化在面对同一块 `2 × 2` 窗口 `[[4, 0], [0, 0]]` 时，结果差异很直观：

```python
import torch
import torch.nn as nn

window = torch.tensor([[[[4.0, 0.0],
                         [0.0, 0.0]]]])

max_out = nn.MaxPool2d(kernel_size=2, stride=2)(window)
avg_out = nn.AvgPool2d(kernel_size=2, stride=2)(window)
adap_avg_1 = nn.AdaptiveAvgPool2d((1, 1))(window)
adap_max_1 = nn.AdaptiveMaxPool2d((1, 1))(window)

print("MaxPool2d(2, 2):       ", max_out.item())
print("AvgPool2d(2, 2):       ", avg_out.item())
print("AdaptiveAvgPool2d(1,1):", adap_avg_1.item())
print("AdaptiveMaxPool2d(1,1):", adap_max_1.item())
```

```text
MaxPool2d(2, 2):        4.0
AvgPool2d(2, 2):        1.0
AdaptiveAvgPool2d(1,1): 1.0
AdaptiveMaxPool2d(1,1): 4.0
```

| 池化方式 | `[4, 0, 0, 0]` 输出 | 保留了什么 | 代价是什么 |
| --- | :---: | --- | --- |
| `MaxPool2d` | `4.0` | 窗口内最显著的激活峰值（例如“这里有没有一条竖线”） | 丢弃峰值在窗口内的精确子坐标，且反向传播只给最大值位置回传梯度 |
| `AvgPool2d` | `1.0` | 窗口内整体响应强度，对噪声更平滑 | 弱化了孤立强特征（`4.0` 被 3 个背景 `0` 稀释为 `1.0`） |
| `AdaptiveAvgPool2d((h, w))` | `1.0`（当 `h=w=1`） | 指定目标输出尺寸 `(h, w)`，自动推导窗口与步幅，兼容不同分辨率输入 | 同样会平滑空间细节；若输入宽高不能被目标尺寸整除，相邻窗口会有重叠 |

> [!question]- 思考 · 如果把一张 `10 × 10` 的特征图和一张 `14 × 14` 的特征图都送入 `nn.AdaptiveAvgPool2d((2, 2))`，输出形状分别是什么？
> 两者输出形状都是 `(B, C, 2, 2)`。自适应池化规定的是**目标输出高宽**而不是固定卷积核尺寸，常用于现代网络分类头之前消除固定输入分辨率限制。

### 池化为何能提供局部平移容忍？

当特征图里的峰值 `4` 在同一个 `2×2` 池化窗口内从左上角移动到右下角时，`MaxPool2d(2, 2)` 输出的值**依然是 `4.0`**。结合卷积层的平移等变性，局部池化把“精确坐标变了 1 格”吸收成了“同一个池化输出”，为分类器提供小范围的平移不变性。

---

## 2　逐层追踪经典 LeNet 的形状与参数量

经典的 `LeNet-5` 展示了卷积特征提取器（Feature Extractor）如何与全连接分类头（Classifier）衔接：前半段用“卷积 → 激活 → 池化”不断**增大通道数、缩小空间尺寸**；后半段用 `Flatten` 把 4D 张量压成 `(B, 特征总数)`，再送入 `Linear` 层输出 10 类得分。

下面用 `32 × 32` 单通道输入逐层打印形状变化（激活统一用现代的 `ReLU`，池化用 `AvgPool2d`）：

```python
import torch
import torch.nn as nn

class LeNet(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5)     # (B, 1, 32, 32) -> (B, 6, 28, 28)
        self.pool1 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)    # (B, 6, 14, 14) -> (B, 16, 10, 10)
        self.pool2 = nn.AvgPool2d(kernel_size=2, stride=2)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)
        self.act = nn.ReLU()

    def forward(self, x):
        return self.fc3(self.act(self.fc2(self.act(self.fc1(
            torch.flatten(self.pool2(self.act(self.conv2(self.pool1(self.act(self.conv1(x)))))), 1)
        )))))

model = LeNet()
x = torch.zeros(4, 1, 32, 32)

layers = [
    ("input", lambda t: t),
    ("conv1", model.conv1),
    ("relu1", model.act),
    ("pool1", model.pool1),
    ("conv2", model.conv2),
    ("relu2", model.act),
    ("pool2", model.pool2),
    ("flatten", lambda t: torch.flatten(t, 1)),
    ("fc1", model.fc1),
    ("relu3", model.act),
    ("fc2", model.fc2),
    ("relu4", model.act),
    ("fc3", model.fc3),
]

t = x
for name, fn in layers:
    t = fn(t)
    params = sum(p.numel() for p in fn.parameters()) if isinstance(fn, nn.Module) else 0
    print(f"{name:8s} | shape={str(tuple(t.shape)):18s} | params={params:,}")

total = sum(p.numel() for p in model.parameters())
print(f"total params: {total:,}")
```

```text
input    | shape=(4, 1, 32, 32)     | params=0
conv1    | shape=(4, 6, 28, 28)     | params=156
relu1    | shape=(4, 6, 28, 28)     | params=0
pool1    | shape=(4, 6, 14, 14)     | params=0
conv2    | shape=(4, 16, 10, 10)    | params=2,416
relu2    | shape=(4, 16, 10, 10)    | params=0
pool2    | shape=(4, 16, 5, 5)      | params=0
flatten  | shape=(4, 400)           | params=0
fc1      | shape=(4, 120)           | params=48,120
relu3    | shape=(4, 120)           | params=0
fc2      | shape=(4, 84)            | params=10,164
relu4    | shape=(4, 84)            | params=0
fc3      | shape=(4, 10)            | params=850
total params: 61,706
```

观察参数分布：`conv1` 和 `conv2` 合计只有 `2,572` 个参数（占比 `4.2%`），而 `fc1` 独占 `48,120` 个参数（占比 `78.0%`）。这也是后续许多视觉网络改用 `AdaptiveAvgPool2d((1, 1))`（全局平均池化）替代大尺寸 `Flatten + Linear` 的直接动机。

> [!question]- 思考 · 如果直接把 `28 × 28` 的 MNIST 图片送进上面的 `LeNet` 而不补零，`fc1` 的输入维度会报错吗？
> 会报错。`28` 经 `conv1(k=5)` 变 `24`，`pool1` 变 `12`，`conv2(k=5)` 变 `8`，`pool2` 变 `4`。展平后得到 `16 × 4 × 4 = 256`，与 `fc1` 期望的 `400` 不匹配。解决办法要么在 `conv1` 加 `padding=2`（还原成 `32×32` 的效果），要么把 `fc1` 改为 `nn.Linear(256, 120)`。

---

## 3　回到项目二：用 CNN 救回那 5 个右移认错的数字

在项目二 [[P2_04 痛点重构（下）：优化器、断点续训、PyTorch 对齐与实战]] 结尾，`TwoLayerMLP(64, 32, 4)` 在居中 8×8 数字上拿到 `100.0%`，但整体右移 1 格后跌到 `22.5%`（`18/80`），前 5 个错例全部把 `0` 误判成 `1`。

下面逐字沿用 `P2_04` 的模板、数据生成函数 `make_digits`、随机种子、`Adam(lr=0.01)`、`batch_size=32` 和 `25` 个 epoch，只把模型换成适配 4 类的 `DigitCNN`（两层 `3×3` 卷积 + `MaxPool2d(2)` + `AdaptiveAvgPool2d((1, 1))`）：

```python
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)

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

# 1) 复现 P2_04 的 TwoLayerMLP 基线并记录前 5 个右移错例
torch.manual_seed(42)
mlp = TwoLayerMLP(64, 32, 4)
loader_mlp = DataLoader(TensorDataset(X_tr, y_tr), batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(42))
opt_mlp = torch.optim.Adam(mlp.parameters(), lr=0.01)
crit = nn.CrossEntropyLoss()

for _ in range(25):
    mlp.train()
    for xb, yb in loader_mlp:
        opt_mlp.zero_grad()
        crit(mlp(xb), yb).backward()
        opt_mlp.step()

mlp.eval()
with torch.inference_mode():
    mlp_c = mlp(X_te).argmax(dim=1)
    mlp_s = mlp(X_sh).argmax(dim=1)
mis_idx = (mlp_s != y_sh).nonzero(as_tuple=False).reshape(-1)[:5].tolist()

# 2) 用同样的数据、种子、优化器与轮数训练 DigitCNN
class DigitCNN(nn.Module):
    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 12, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 24, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(24, num_classes)

    def forward(self, x):
        return self.classifier(torch.flatten(self.features(x), 1))

torch.manual_seed(42)
cnn = DigitCNN(4)
loader_cnn = DataLoader(
    TensorDataset(X_tr.view(-1, 1, 8, 8), y_tr),
    batch_size=32,
    shuffle=True,
    generator=torch.Generator().manual_seed(42),
)
opt_cnn = torch.optim.Adam(cnn.parameters(), lr=0.01)

for _ in range(25):
    cnn.train()
    for xb, yb in loader_cnn:
        opt_cnn.zero_grad()
        crit(cnn(xb), yb).backward()
        opt_cnn.step()

cnn.eval()
with torch.inference_mode():
    cnn_c = cnn(X_te.view(-1, 1, 8, 8)).argmax(dim=1)
    cnn_s = cnn(X_sh.view(-1, 1, 8, 8)).argmax(dim=1)

print(f"TwoLayerMLP | center={(mlp_c == y_te).sum().item()}/80 ({(mlp_c == y_te).float().mean() * 100:.1f}%) | shifted={(mlp_s == y_sh).sum().item()}/80 ({(mlp_s == y_sh).float().mean() * 100:.1f}%)")
print(f"DigitCNN    | center={(cnn_c == y_te).sum().item()}/80 ({(cnn_c == y_te).float().mean() * 100:.1f}%) | shifted={(cnn_s == y_sh).sum().item()}/80 ({(cnn_s == y_sh).float().mean() * 100:.1f}%)")
print("mis_idx check (idx, true, mlp_pred, cnn_pred):")
for i in mis_idx:
    print(f"  idx={i:2d} | true={int(y_sh[i])} | mlp={int(mlp_s[i])} | cnn={int(cnn_s[i])}")
```

```text
TwoLayerMLP | center=80/80 (100.0%) | shifted=18/80 (22.5%)
DigitCNN    | center=80/80 (100.0%) | shifted=80/80 (100.0%)
mis_idx check (idx, true, mlp_pred, cnn_pred):
  idx= 0 | true=0 | mlp=1 | cnn=0
  idx= 1 | true=0 | mlp=1 | cnn=0
  idx= 2 | true=0 | mlp=1 | cnn=0
  idx= 3 | true=0 | mlp=1 | cnn=0
  idx= 4 | true=0 | mlp=1 | cnn=0
```

项目二遗留的 5 个 `0 -> 1` 错例被**全部救回**（`shifted` 准确率从 `18/80 = 22.5%` 跃升至 `80/80 = 100.0%`）。

> [!tip]- 随堂动手 · 先预测 → 改一行 → 看输出 → 解释原因
> 1. **先预测**：按原代码运行时，5 个 `mis_idx` 的预测会从 `1` 变成什么？如果去掉 `nn.AdaptiveAvgPool2d((1, 1))`，直接把 `(B, 24, 4, 4)` `Flatten` 接 `nn.Linear(24 * 4 * 4, 4)`，右移准确率还一样吗？
> 2. **改一行**：删掉 `DigitCNN.features` 中的 `nn.AdaptiveAvgPool2d((1, 1))`，并将 `self.classifier` 改为 `nn.Linear(24 * 4 * 4, num_classes)` 后重跑。
> 3. **看输出**：居中准确率仍为 `80/80 (100.0%)`，但右移准确率从 `80/80 (100.0%)` **腰斩到 `40/80 (50.0%)`**（参数量也从 `2,836` 涨到 `4,276`）。
> 4. **解释原因**：卷积层虽然提取了平移等变的局部特征，但一旦绕过全局平均池化直接 `Flatten` 接全连接，分类头又把特征图的每个绝对坐标重新绑定给了独立权重，导致右移泛化再次受损。

> [!note] 边界说明
> (a) 为严格复现 `P2_04`，居中测试集（`seed=2`）与右移测试集（`seed=3`）使用了不同的噪声种子；若要完全隔离“纯平移”变量，可把两者都设为 `seed=2`。(b) 这里的 `100.0%` 仅证明该结构修复在 `8×8` 合成数字基准上生效，接下来我们在更难的 `16×16` 形状平移数据集上做一次同预算对照检验。

---

## 4　同预算对照实验（16×16 形状）：CNN 到底赢在哪里？

为了排除“训得更久”或“数据不同”的干扰，下面离线构造一个 `16 × 16` 合成形状分类数据集（3 类：竖条、横条、十字）：
- **训练集与同分布测试集（Orig）**：形状只出现在画布左上/中间区域（行/列偏移 `0..4`）。
- **平移测试集（Shifted）**：同一批形状被平移到画布右下区域（行/列偏移 `5..8`），训练集从未见过这些位置。

两个模型使用完全相同的训练预算：同一份数据切分、同一个批次大小 `64`、相同的轮数 `15`、相同的优化器 `AdamW(lr=3e-3)`、相同的随机种子设定。唯一差别在于网络结构：`MLP` 展平输入后用两层全连接，而 `SimpleCNN` 用两层 `3×3` 卷积 + `MaxPool2d` + 全局平均池化 `AdaptiveAvgPool2d((1, 1))`。

```python
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

def make_shape_dataset(n_samples, shift_range, seed):
    rng = torch.Generator().manual_seed(seed)
    xs = torch.zeros(n_samples, 1, 16, 16)
    ys = torch.randint(0, 3, (n_samples,), generator=rng)
    lo, hi = shift_range
    for idx in range(n_samples):
        cls = ys[idx].item()
        r = torch.randint(lo, hi + 1, (1,), generator=rng).item()
        c = torch.randint(lo, hi + 1, (1,), generator=rng).item()
        if cls == 0:      # 竖条 (5x1)
            xs[idx, 0, r : r + 5, c + 2] = 1.0
        elif cls == 1:    # 横条 (1x5)
            xs[idx, 0, r + 2, c : c + 5] = 1.0
        else:             # 十字
            xs[idx, 0, r : r + 5, c + 2] = 1.0
            xs[idx, 0, r + 2, c : c + 5] = 1.0
        xs[idx] += 0.1 * torch.randn(1, 16, 16, generator=rng)
    return xs, ys

class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 16, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 3),
        )

    def forward(self, x):
        return self.net(x)

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 12, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 24, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Linear(24, 3)

    def forward(self, x):
        return self.classifier(torch.flatten(self.features(x), 1))

def accuracy(model, xs, ys):
    model.eval()
    with torch.no_grad():
        preds = model(xs).argmax(dim=1)
        return (preds == ys).float().mean().item()

def train_and_eval(model_cls, name, x_tr, y_tr, x_orig, y_orig, x_shift, y_shift):
    torch.manual_seed(42)
    model = model_cls()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(
        TensorDataset(x_tr, y_tr),
        batch_size=64,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
    )

    for _ in range(15):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()

    params = sum(p.numel() for p in model.parameters())
    acc_tr = accuracy(model, x_tr, y_tr)
    acc_orig = accuracy(model, x_orig, y_orig)
    acc_shift = accuracy(model, x_shift, y_shift)
    print(f"{name:10s} | params={params:6,d} | train={acc_tr*100:5.1f}% | orig={acc_orig*100:5.1f}% | shifted={acc_shift*100:5.1f}%")

x_tr, y_tr = make_shape_dataset(600, (0, 4), seed=10)
x_orig, y_orig = make_shape_dataset(300, (0, 4), seed=20)
x_shift, y_shift = make_shape_dataset(300, (5, 8), seed=30)

train_and_eval(SimpleMLP, "SimpleMLP", x_tr, y_tr, x_orig, y_orig, x_shift, y_shift)
train_and_eval(SimpleCNN, "SimpleCNN", x_tr, y_tr, x_orig, y_orig, x_shift, y_shift)
```

```text
SimpleMLP  | params=18,627 | train=100.0% | orig= 97.3% | shifted= 30.0%
SimpleCNN  | params= 2,811 | train=100.0% | orig=100.0% | shifted=100.0%
```

这组实测结果把结论摆得很清楚：
1. **在同分布原图上**：两者都接近满分（`97.3%` vs `100.0%`）——如果只看训练集和同位置测试集，很难察觉 MLP 的结构缺陷。
2. **在未见过的平移位置上**：`SimpleMLP` 跌至 `30.0%`（接近 3 分类随机猜测的 `33.3%`），因为它学到的是“左上角某几个固定像素亮了就是横条”；而参数量不到它六分之一的 `SimpleCNN`（`2,811` vs `18,627`）仍然保持 `100.0%`，因为卷积核在全图共享，并且全局平均池化消除了位置坐标差异。

> [!question]- 思考 · 如果把 `SimpleCNN` 里的 `AdaptiveAvgPool2d((1, 1))` 换成直接 `Flatten()` 接入 `nn.Linear(24*8*8, 3)`，平移测试集准确率还会保持 100% 吗？
> 不会像现在这样稳健。即使卷积层提取了相同的局部特征，只要最后直接 `Flatten()` 把特征图每个坐标绑定到全连接层的不同权重上，训练时从未激活过的右下角区域对应的分类权重依然没有收到正样本梯度。

---

## 5　篇末自检题

> [!question]- 自检 1 · 在什么任务下 `AvgPool2d` 可能比 `MaxPool2d` 更合适？
> 当需要统计局部区域整体覆盖密度或背景均值（例如低级平滑、语义分割里的全局上下文或分类头前的全局特征汇总）时，`AvgPool2d` 不会只盯住单个离群高响应值。

> [!question]- 自检 2 · `AdaptiveAvgPool2d((1, 1))` 有可学习参数吗？它的作用与 `Flatten` 有什么区别？
> 没有可学习参数。它对每个通道的所有空间像素取均值，把 `(B, C, H, W)` 变为 `(B, C, 1, 1)`，消除了 `H, W` 维度并去掉了绝对位置依赖；`Flatten` 只是重排维度，把 `(B, C, H, W)` 拉成长向量 `(B, C*H*W)`，后续全连接层仍会绑定空间坐标。

> [!question]- 自检 3 · 在 `LeNet` 的参数统计中，哪个层参数最多？这说明了设计 CNN 时要注意什么？
> `fc1`（`400 → 120`）独占 `48,120` 个参数，占总参数量约 `78%`。这说明进入全连接层之前的空间分辨率必须压缩到足够小，或者直接用全局平均池化代替大尺寸展平。

> [!question]- 自检 4 · 做模型结构对比实验时，为什么必须同时控制数据划分、训练轮数和优化器设置？
> 否则无法判断准确率提升来自模型架构本身的归纳偏置（例如卷积的平移等变性），还是来自多看了数据、多迭代了步数或用了更合适的学习率。

---

## 本篇收束与下文衔接

本篇对比了 Max/Avg/Adaptive 三种池化在峰值与平滑之间的取舍，完整追踪了 `LeNet` 从 `(B, 1, 32, 32)` 到 `(B, 10)` 的形状与参数分布；接着直接回到项目二 `P2_04` 的 8×8 右移数字基准，用 `DigitCNN` 将右移准确率从 `22.5%`（`18/80`）救回 `100.0%`（`80/80`）并修复全部 5 个 `0 -> 1` 错例；随后在严格同预算的 `16×16` 形状平移实验中验证 `SimpleCNN` 用不到 MLP 六分之一的参数量把平移测试集准确率从 `30.0%` 提升到了 `100.0%`。

网络结构解决了空间归纳偏置问题，但真实训练中仍然会遇到另一个瓶颈：当损失地形变成狭长山谷、参数梯度尺度悬殊时，朴素 `SGD` 会来回震荡且收敛极慢。下一篇系统推演优化算法从 `SGD` 到 `AdamW` 的演进与学习率调度。

---

[[P3_01 为什么图像不用 MLP：卷积运算、通道机制与手写 Conv2d]] ← [[00 总览与学习地图|学习地图]] → [[P3_03 优化算法演进与学习率调度：为什么 SGD 震荡而 AdamW 稳健]] ｜ [[98 原课索引与实验出处]] ｜ [[99 术语与概念速查词典]]
