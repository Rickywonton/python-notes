---
title: "P3_04 过拟合、Dropout 与视觉归一化：BN、IN、GN 的统计轴与模式切换"
stage: 模块五 · 项目三 卷积识别与训练诊断
tags: [过拟合, 欠拟合, Dropout, BatchNorm, InstanceNorm, GroupNorm, Buffer, eval模式]
prerequisites:
  - "[[P3_03 优化算法演进与学习率调度：为什么 SGD 震荡而 AdamW 稳健]]"
course_ref: zh/ch6-regularization-norm/ch6.1-ch6.3,ch6.5-ch6.6
---

# P3_04 过拟合、Dropout 与视觉归一化：BN、IN、GN 的统计轴与模式切换

> [!note] 项目三 · 第 4 / 4 篇
> [[P3_03 优化算法演进与学习率调度：为什么 SGD 震荡而 AdamW 稳健]] ← [[00 总览与学习地图|学习地图]] → [[P4_01 从定长压缩瓶颈到注意力机制：Bahdanau、Cross 与 Self-Attention]]

## 承接上篇与本篇问题拆解

网络换成了 CNN、优化器也升级到了 `AdamW`，但实际训练中仍会遇到两类现象：一是训练集损失继续下降而验证集损失掉头上升（过拟合）；二是深层卷积通道的激活尺度不断漂移，且验证阶段一旦忘记切换模式就会污染运行统计或直接崩溃。

| 要解决的问题 | 核心切入点 | 验收标准 |
| --- | --- | --- |
| 怎么区分欠拟合与过拟合？ | 同时观察训练曲线与验证曲线的变化趋势（先排泄漏） | 从曲线走势准确判断模型处于欠拟合、健康还是过拟合 |
| `Dropout` 训练期为何必须除以 $1-p$？ | 推导 Inverted Dropout 期望公式并实测均值保持 | 说清训练期缩放与评估期关闭各自的作用 |
| `BatchNorm` 沿哪些轴算统计量？漏写 `eval()` 有何后果？ | 明确 `(B, H, W)` 统计轴与 `Buffer` 机制，复现污染与 `B=1` 崩溃 | 亲眼看到 `no_grad()` 不能替代 `eval()` |
| 小批次（`B=1, 2`）或风格迁移为何改用 `IN`/`GN`？ | 改变统计轴导出 `InstanceNorm` 与 `GroupNorm` | 验证 `IN`/`GN` 在 `B=1` 下稳定且不受同批其他样本影响 |

> [!note] 范围说明
> 本篇聚焦视觉场景的三大归一化：`BatchNorm`、`InstanceNorm`、`GroupNorm`。针对变长序列的 `LayerNorm`、`RMSNorm` 以及**五种归一化统一视角总表**，将在项目四 [[P4_02 多头视图变换、位置编码与序列归一化：LayerNorm、RMSNorm 统一视角]] 堆叠深层 Transformer 块时按需引出并收束。

---

## 1　训练曲线与验证曲线：先排泄漏，再辨欠拟合与过拟合

看训练效果不能只盯训练损失。把两条曲线放在一起，常见状态只有三种：

| 现象 | 训练损失 | 验证损失 | 首要诊断方向 |
| --- | --- | --- | --- |
| **欠拟合** | 高，且下不去 | 高，与训练接近 | 模型容量不足、学习率/优化器不当、训练轮数太短 |
| **拟合良好** | 低 | 低，与训练接近 | 保持当前配置并做消融对比 |
| **过拟合** | 持续降低 | 先降后升，与训练拉开差距 | **先检查是否存在数据泄漏**，再考虑更多数据、数据增强、权重衰减或 Dropout |

下面用一个极简的高维小样本合成实验，直接复现过拟合时两条曲线的分叉：

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
# 样本很少 (40 条) 但特征噪声维很高 (60 维)，极易死记硬背
x_tr = torch.randn(40, 60)
w_true = torch.zeros(60, 1)
w_true[:4] = torch.tensor([[2.0], [-2.0], [1.5], [-1.5]])
y_tr = (x_tr @ w_true + 0.5 * torch.randn(40, 1))

x_val = torch.randn(200, 60)
y_val = (x_val @ w_true + 0.5 * torch.randn(200, 1))

model = nn.Sequential(nn.Linear(60, 64), nn.ReLU(), nn.Linear(64, 1))
opt = torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=0.0)
loss_fn = nn.MSELoss()

for epoch in (1, 10, 30, 80, 150):
    if epoch == 1:
        start = 1
    for _ in range(epoch - (start - 1)):
        opt.zero_grad()
        loss = loss_fn(model(x_tr), y_tr)
        loss.backward()
        opt.step()
    start = epoch + 1
    with torch.no_grad():
        tr_l = loss_fn(model(x_tr), y_tr).item()
        va_l = loss_fn(model(x_val), y_val).item()
    print(f"epoch {epoch:3d} | train_loss={tr_l:6.3f} | val_loss={va_l:6.3f}")
```

```text
epoch   1 | train_loss=10.030 | val_loss=11.398
epoch  10 | train_loss= 0.432 | val_loss= 9.917
epoch  30 | train_loss= 0.075 | val_loss= 9.710
epoch  80 | train_loss= 0.000 | val_loss= 9.825
epoch 150 | train_loss= 0.000 | val_loss= 9.828
```

第 `30` 轮时验证损失达到最低点 `9.710`；此后训练损失一路压到 `0.000`，验证损失却反弹并停留在 `9.828`。模型把训练集中 56 个纯噪声维度的偶然涨落也背了下来。

---

## 2　Dropout：训练期为何必须除以 $1 - p$

`Dropout` 的做法是：在训练期的每一次前向传播中，以概率 $p$ 随机把神经元输出置零，迫使网络不能把全部判断押在某一条脆弱路径上。

如果置零后不做任何缩放，设原输出为 $h$，丢弃掩码 $m \sim \text{Bernoulli}(1-p)$：
- 训练期期望：$\mathbb{E}[m \cdot h] = (1 - p) h$；
- 评估期关闭 Dropout 后输出为 $h$。

两边尺度相差了 $(1-p)$ 倍。PyTorch 采用 **Inverted Dropout（反向缩放）**：训练期把保留下来的元素除以 $1-p$，即 $\tilde{h} = \frac{m}{1-p} h$：

$$
\mathbb{E}[\tilde{h}] = \frac{1}{1 - p} \cdot (1 - p) h = h
$$

这样一来，训练期与评估期的期望输出**完全一致**，评估期只需要直接透传原值即可。用代码验证 `nn.Dropout(p=0.5)` 在 `train()` 和 `eval()` 两种模式下的行为：

```python
import torch
import torch.nn as nn

torch.manual_seed(42)
x = torch.full((10000,), 4.0)
drop = nn.Dropout(p=0.5)

drop.train()
y_train = drop(x)
print("train mode | unique values:", torch.unique(y_train).tolist(), "| mean:", round(y_train.mean().item(), 3))

drop.eval()
y_eval = drop(x)
print("eval mode  | unique values:", torch.unique(y_eval).tolist(), "| mean:", round(y_eval.mean().item(), 3))
```

```text
train mode | unique values: [0.0, 8.0] | mean: 3.969
eval mode  | unique values: [4.0] | mean: 4.0
```

在 `p=0.5` 时，被保留下来的元素全部被放大为 `4.0 / (1 - 0.5) = 8.0`，总体均值保持在 `3.969`，与评估期的精确 `4.0` 接近（样本量越大越逼近理论期望）。

> [!question]- 思考 · 如果有人在验证时只写了 `with torch.no_grad():` 而忘记写 `model.eval()`，带 `Dropout` 的模型会发生什么？
> `no_grad()` 只关闭自动求导计算图，不会切换 `self.training` 标志。`Dropout` 依然会以概率 $p$ 随机丢弃神经元，导致同一张验证图片每次预测结果都不一样，且准确率明显偏低。

---

## 3　BatchNorm：沿 `(B, H, W)` 统计与 `Buffer` 模式陷阱

对于 4D 视觉特征图 `(B, C, H, W)`，不同通道往往代表不同的特征响应（例如竖线、横线、颜色）。`BatchNorm2d` 的核心假设是：**同一个通道内，跨批次和空间位置 `(B, H, W)` 的响应分布具有可比性**。因此，它对每个通道 $c$ 独立计算均值和方差（得到形状为 `(C,)` 的统计量）：

$$
\hat{x}_{b, c, h, w} = \frac{x_{b, c, h, w} - \mu_c}{\sqrt{\sigma_c^2 + \varepsilon}}, \qquad y_{b, c, h, w} = \gamma_c \hat{x}_{b, c, h, w} + \beta_c
$$

其中 $\gamma_c, \beta_c$ 是可学习参数（`Parameter`），让网络必要时可以恢复原有尺度；而用于推理阶段的 `running_mean` 与 `running_var` 不是梯度更新的参数，而是我们在 `P2_03` 学过的 **`Buffer`**（随 `state_dict()` 一起保存和迁移，但不出现在 `parameters()` 中）。

### 实测复现两个高频事故：只写 `no_grad()` 忘写 `eval()`

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
bn = nn.BatchNorm2d(num_features=2)

# 1. 模拟在训练集 (均值约 0) 上跑几步，更新 running_mean / running_var
bn.train()
for _ in range(10):
    _ = bn(torch.randn(8, 2, 4, 4))
saved_rm = bn.running_mean.clone()
print("after train      | running_mean:", [round(v, 4) for v in saved_rm.tolist()])

# 2. 事故一：验证集分布偏移 (均值约 10)，只写 no_grad() 忘写 eval()
x_val = torch.randn(8, 2, 4, 4) + 10.0
with torch.no_grad():
    _ = bn(x_val)
print("no_grad only     | running_mean:", [round(v, 4) for v in bn.running_mean.tolist()])

# 3. 正确做法：先切 eval()，running_mean 保持不变
bn.running_mean.copy_(saved_rm)
bn.eval()
with torch.no_grad():
    _ = bn(x_val)
print("eval + no_grad   | running_mean:", [round(v, 4) for v in bn.running_mean.tolist()])

# 4. 事故二：train 模式下送入单张 1x1 特征图 (B*H*W == 1) 直接崩溃
bn.train()
try:
    _ = bn(torch.randn(1, 2, 1, 1))
except ValueError as err:
    print("train B=1 H=W=1  | ValueError:", err)
```

```text
after train      | running_mean: [0.0122, -0.0115]
no_grad only     | running_mean: [1.0037, 0.9828]
eval + no_grad   | running_mean: [0.0122, -0.0115]
train B=1 H=W=1  | ValueError: Expected more than 1 value per channel when training, got input size torch.Size([1, 2, 1, 1])
```

在 `bn.train()` 下，即使包了 `with torch.no_grad():`，验证集那批均值 `10.0` 的数据依然直接把 `running_mean` 从 `0.0122` 污染成了 `1.0037`（默认 `momentum=0.1` 按 $0.9 \times 0 + 0.1 \times 10 \approx 1.0$ 混入）。并且只要某个通道的参与统计元素数 `B * H * W == 1`，`train()` 模式就会直接抛出 `ValueError`。

> [!tip]- 随堂动手 · 先预测 → 改一行 → 看输出 → 解释原因
> 1. **先预测**：把上面事故二（第 4 步）里的 `bn.train()` 改成 `bn.eval()`（以及把第 2 步 `no_grad()` 前补上 `bn.eval()`）：`running_mean` 还会被均值 `10.0` 的验证集拉偏吗？输入 `(1, 2, 1, 1)` 还会报 `ValueError` 吗？
> 2. **改一行**：将事故二里的 `bn.train()` 改为 `bn.eval()` 后重跑。
> 3. **看输出**：第 4 步不再抛出 `ValueError`，正常返回形状 `(1, 2, 1, 1)`；加上第 3 步的对比可见 `eval()` 下 `running_mean` 严格锁定在 `[0.0122, -0.0115]`。
> 4. **解释原因**：`eval()` 模式不再从当前输入 batch 计算均值和方差，也不再更新 `Buffer`，而是直接读取训练期保存的 `running_mean` 与 `running_var`，因此既不会污染统计量，也不依赖 batch 大小。

---

## 4　小批次与风格迁移：改变统计轴导出 IN 与 GN

`BatchNorm` 依赖足够大的 `B`。但在目标检测、语义分割（高分辨率导致显存只装得下 `B=1` 或 `B=2`）或图像风格迁移（希望每张图保留自己的对比度风格）中，跨样本统计会把不同图片混在一起。

只要换一下求均值/方差的维度轴，就能自然得到另外两种视觉归一化：

| 归一化 | 对 `(B, C, H, W)` 沿哪些轴统计 | 统计量个数 | 是否依赖 Batch 大小 `B` | 是否需要 `running_mean` Buffer |
| --- | --- | :---: | :---: | :---: |
| **`BatchNorm2d`** | `(B, H, W)`（每个通道跨样本与空间） | `C` | **依赖**（小批不稳定） | **需要** |
| **`InstanceNorm2d`** | `(H, W)`（每张图、每个通道独立） | `B × C` | 不依赖（`B=1` 稳健） | 默认不需要 |
| **`GroupNorm`** | `(C//G, H, W)`（每张图通道分 $G$ 组） | `B × G` | 不依赖（`B=1` 稳健） | 不需要 |

用代码验证：`InstanceNorm2d` 和 `GroupNorm` 在改动同批次**另一张图片**时，第一张图片的归一化输出**逐位不变**；而 `BatchNorm2d`（在训练模式下）会因为跨样本耦合而明显波动。

```python
import torch
import torch.nn as nn

torch.manual_seed(0)
x1 = torch.randn(2, 4, 3, 3)
x2 = x1.clone()
x2[1] = x2[1] * 5.0 + 20.0  # 只剧烈改动批次中的第 2 张图片

for name, layer in (
    ("BatchNorm2d", nn.BatchNorm2d(4)),
    ("InstanceNorm2d", nn.InstanceNorm2d(4)),
    ("GroupNorm(2,4)", nn.GroupNorm(num_groups=2, num_channels=4)),
):
    layer.train()
    y1 = layer(x1)[0]
    y2 = layer(x2)[0]
    diff = (y1 - y2).abs().max().item()
    print(f"{name:15s} | sample[0] max diff when sample[1] changes: {diff:.3e}")
```

```text
BatchNorm2d     | sample[0] max diff when sample[1] changes: 2.757e+00
InstanceNorm2d  | sample[0] max diff when sample[1] changes: 0.000e+00
GroupNorm(2,4)  | sample[0] max diff when sample[1] changes: 0.000e+00
```

`InstanceNorm2d` 与 `GroupNorm` 的跨样本干扰精确为 `0.000e+00`。这也解释了为何它们天生适合小批次检测/分割与风格迁移任务。

---

## 5　篇末自检题

> [!question]- 自检 1 · 训练损失接近 0 但验证损失很高时，在加正则化之前应该先排查什么？
> 先排查数据切分与数据泄漏（以及标签错位、预处理是否误用全量统计量）。确保评估口径干净后，再判断是容量过大导致的过拟合。

> [!question]- 自检 2 · `Dropout` 与 `BatchNorm` 的 `train()` / `eval()` 行为有什么本质区别？
> `Dropout` 在训练期按概率置零并除以 $1-p$，评估期直接原样透传；`BatchNorm` 在训练期用当前 batch 统计量归一化并更新 `running_mean/running_var` Buffer，评估期冻结并使用 `running_mean/running_var`。两者都不受 `torch.no_grad()` 控制，必须显式切换 `model.train()` / `model.eval()`。

> [!question]- 自检 3 · 如果把 `GroupNorm(num_groups=G, num_channels=C)` 的组数设成 `G = C`，它等价于哪一种归一化？
> 每个组里只有 1 个通道，统计轴退化为单张图单通道的 `(H, W)`，等价于 `InstanceNorm2d`。

> [!question]- 自检 4 · 为什么说 `BatchNorm2d` 的 `running_mean` 应该注册为 `Buffer` 而不是 `Parameter`？
> `running_mean` 是按滑动平均规则更新的历史统计量，不需要参与梯度反向传播和优化器更新；注册为 `Buffer` 可以让它随 `state_dict()` 保存/恢复并随 `.to(device)` 迁移，同时被排除在 `model.parameters()` 之外。

---

## 本篇收束与下文衔接

项目三到这里完整收束：我们从“竖线右移一格”出发建立了卷积、池化与 `LeNet`，用同预算实验验证了 CNN 的平移泛化优势；系统推演了从 `SGD` 到 `AdamW` 的优化演进与学习率调度；最后掌握了过拟合诊断、`Dropout` 期望缩放以及视觉三大归一化（`BN`、`IN`、`GN`）的统计轴与 `train/eval` 模式切换。

目前处理的对象都是**固定尺寸的单张图像**。下一步进入项目四，输入将变成**长度不固定的序列**（例如一段长短不一的投篮事件记录）。固定的局部卷积窗口不再够用，我们需要能按全局上下文动态检索位置的注意力机制——同时在堆叠深层序列块时，按需补齐 `LayerNorm`、`RMSNorm` 与五种归一化的统一视角。

---

[[P3_03 优化算法演进与学习率调度：为什么 SGD 震荡而 AdamW 稳健]] ← [[00 总览与学习地图|学习地图]] → [[P4_01 从定长压缩瓶颈到注意力机制：Bahdanau、Cross 与 Self-Attention]] ｜ [[98 原课索引与实验出处]] ｜ [[99 术语与概念速查词典]]
