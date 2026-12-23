---
title: "P3_03 优化算法演进与学习率调度：为什么 SGD 震荡而 AdamW 稳健"
stage: 模块五 · 项目三 卷积识别与训练诊断
tags: [优化器, SGD, Momentum, Nesterov, Adagrad, RMSprop, Adadelta, Adam, AdamW, 学习率调度, Muon]
prerequisites:
  - "[[P3_02 池化、LeNet 与同预算对照实验：CNN 到底赢在哪里]]"
course_ref: zh/ch4-optimization/ch4.1-ch4.10
---

# P3_03 优化算法演进与学习率调度：为什么 SGD 震荡而 AdamW 稳健

> [!note] 项目三 · 第 3 / 4 篇
> [[P3_02 池化、LeNet 与同预算对照实验：CNN 到底赢在哪里]] ← [[00 总览与学习地图|学习地图]] → [[P3_04 过拟合、Dropout 与视觉归一化：BN、IN、GN 的统计轴与模式切换]]

## 承接上篇与本篇问题拆解

网络换成了 CNN 之后，如果只靠最朴素的 `SGD`，训练仍然会遇到三类常见障碍：小批量梯度自带噪声、狭长损失地形导致剧烈震荡、不同参数的梯度尺度相差悬殊导致统一学习率顾此失彼。本篇把所有主流优化算法放进**同一组固定梯度序列**和**同一条狭长二次山谷**中逐代推演对比。

| 要解决的问题 | 核心切入点 | 验收标准 |
| --- | --- | --- |
| 为什么小批量梯度会让损失偶尔不降反升？ | 比较 Full-batch 与 Mini-batch 梯度的期望与单批夹角 | 复现单批梯度与全量梯度点积为负的情况 |
| 狭长地形震荡与梯度尺度差异怎么逐代解决？ | 在 $f(x, y) = 0.5x^2 + 25y^2$ 上实测 `SGD → Momentum/Nesterov → Adagrad → RMSprop/Adadelta → Adam → AdamW` | 说清每代算法新增了哪一项状态、解决了什么痛点、又带来什么新问题 |
| 学习率调度器怎样避免调错频率？ | 对比 `StepLR`、`CosineAnnealingLR`、`OneCycleLR` | 复现“按 step vs 按 epoch 调用错位”导致的曲线异常 |

---

## 1　Full-batch 与 Mini-batch：无偏估计不等于每一步都指对方向

全量梯度下降（Full-batch GD）每走一步都要算完整个数据集的梯度，方向准确但单步耗时高；小批量随机梯度下降（Mini-batch SGD）每次随机抽 $B$ 条样本估计梯度。数学上，只要无偏采样，小批量梯度的**期望**等于全量梯度：$\mathbb{E}[g_{\text{batch}}] = g_{\text{full}}$。

但**期望正确**不代表**某一次采样方向正确**。下面构造 8 个样本的简单回归目标，观察单个 Mini-batch 的梯度方向与全量梯度的余弦相似度：

```python
import numpy as np

# 单参数线性回归 L = 0.5 * mean((w * x_i - y_i)^2)，当前 w = 1.0
x = np.array([1.0, 2.0, -1.5, 0.5, 3.0, -2.0, 1.2, 2.5])
y = np.array([0.2, 4.5, -2.0, 2.5, 4.0, -1.0, 2.8, 1.5])
w = 1.0

sample_grads = (w * x - y) * x
g_full = sample_grads.mean()

rng = np.random.default_rng(7)
opposite_count = 0
for i in range(6):
    idx = rng.choice(len(x), size=2, replace=False)
    g_mb = sample_grads[idx].mean()
    same_sign = (g_mb * g_full) > 0
    if not same_sign:
        opposite_count += 1
    print(f"batch {i}: idx={idx.tolist()} | g_mb={g_mb:6.3f} | g_full={g_full:6.3f} | same_dir={same_sign}")

print(f"opposite direction batches: {opposite_count}/6")
```

```text
batch 0: idx=[6, 5] | g_mb= 0.040 | g_full=-0.796 | same_dir=False
batch 1: idx=[6, 4] | g_mb=-2.460 | g_full=-0.796 | same_dir=True
batch 2: idx=[1, 5] | g_mb=-1.500 | g_full=-0.796 | same_dir=True
batch 3: idx=[2, 7] | g_mb= 0.875 | g_full=-0.796 | same_dir=False
batch 4: idx=[0, 6] | g_mb=-0.560 | g_full=-0.796 | same_dir=True
batch 5: idx=[5, 1] | g_mb=-1.500 | g_full=-0.796 | same_dir=True
opposite direction batches: 2/6
```

6 个随机小批次里有 2 个的方向与全量梯度**完全相反**。这就是训练损失曲线呈锯齿波动、并且需要后续引入动量平滑与学习率衰减的根本原因。

---

## 2　同一狭长二次地形上的六代优化算法演进

考虑一个经典病态（狭长）二次函数：

$$
f(x, y) = 0.5\, x^2 + 25\, y^2, \qquad \nabla f(x, y) = (x,\; 50\,y)
$$

最小值在原点 $(0, 0)$。它的特点是：$y$ 方向坡度极陡（曲率 `50`），$x$ 方向坡度很缓（曲率 `1`）。从起点 $(x_0, y_0) = (10, 1)$ 出发，共走 `60` 步。

先看每一代更新公式（$\theta$ 为参数，$g_t$ 为第 $t$ 步梯度，$\eta$ 为学习率，$\varepsilon$ 为防除零小常数）：

1. **SGD**：$\theta_{t} = \theta_{t-1} - \eta g_t$。在 $y$ 轴一步迈得过大就会越过谷底来回反弹；把 $\eta$ 调小后，$x$ 轴又几乎爬不动。
2. **Momentum**：积累历史速度 $v_t = \beta v_{t-1} + g_t$，$\theta_t = \theta_{t-1} - \eta v_t$。上下摆动的 $y$ 梯度正负抵消，同向的 $x$ 梯度持续加速。
3. **Nesterov（前瞻动量）**：先按惯性前探到 $\tilde{\theta}_t = \theta_{t-1} - \eta \beta v_{t-1}$，在“即将到达的位置”测梯度 $\tilde{g}_t = \nabla f(\tilde{\theta}_t)$，再修正速度 $v_t = \beta v_{t-1} + \tilde{g}_t$，提前刹车抑制冲过头。
4. **Adagrad**：累加历史梯度平方和 $s_t = s_{t-1} + g_t^2$，$\theta_t = \theta_{t-1} - \frac{\eta}{\sqrt{s_t}+\varepsilon} g_t$。自动缩小陡峭维度（$y$）步长，放大稀疏/平缓维度（$x$）步长。**核心痛点**：$s_t$ 单调不减，训练后期分母越积越大，有效学习率不断萎缩、收敛严重变慢。
5. **RMSprop / Adadelta**：把累加改成**指数滑动平均** $s_t = \rho s_{t-1} + (1 - \rho) g_t^2$，遗忘过久的历史梯度，避免分母无限膨胀。**Adadelta** 更进一步，连显式学习率 $\eta$ 都省掉，用参数更新量自己的滑动均方根 $\sqrt{\Delta_t + \varepsilon}$ 替换分子上的 $\eta$，让量纲自动匹配。
6. **Adam**：把 Momentum 的一阶矩 $m_t$ 与 RMSprop 的二阶矩 $v_t$ 合二为一，并加上初期**偏差修正**（因 $m_0=v_0=0$，早期估计偏小）：

$$
\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}, \qquad \theta_t = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \varepsilon}
$$

先看为什么标题说“SGD 震荡”：在 $f(x, y)=0.5x^2+25y^2$ 上，$g_y = 50y$，因此单步更新是 $y_{t+1} = (1 - 50\eta) y_t$。恰好取 $\eta = 0.02$ 时，$1 - 50\times 0.02 = 0$，$y$ 一步直接归零（临界阻尼，看不到震荡）；只要稍微增大一点学习率到 `0.03` 或 `0.039`，`SGD` 就会在峡谷两侧剧烈来回反弹：

```python
import numpy as np

def grad(p):
    return np.array([p[0], 50.0 * p[1]], dtype=np.float64)

for lr in (0.02, 0.03, 0.039):
    p = np.array([10.0, 1.0], dtype=np.float64)
    ys = [round(float(p[1]), 4)]
    for _ in range(5):
        p = p - lr * grad(p)
        ys.append(round(float(p[1]), 4))
    print(f"SGD lr={lr:.3f} | first 5 steps y: {ys}")
```

```text
SGD lr=0.020 | first 5 steps y: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
SGD lr=0.030 | first 5 steps y: [1.0, -0.5, 0.25, -0.125, 0.0625, -0.0312]
SGD lr=0.039 | first 5 steps y: [1.0, -0.95, 0.9025, -0.8574, 0.8145, -0.7738]
```

> [!tip]- 随堂动手 · 先预测 → 改一行 → 看输出 → 解释原因
> 1. **先预测**：把上面循环里的 `0.03` 改成 `0.041`，前 5 步的 `y` 会越来越小还是越来越大？临界阈值是多少？
> 2. **改一行**：将 `for lr in (0.02, 0.03, 0.039):` 中的 `0.03` 改为 `0.041` 重跑。
> 3. **看输出**：`SGD lr=0.041 | first 5 steps y: [1.0, -1.05, 1.1025, -1.1576, 1.2155, -1.2763]`。
> 4. **解释原因**：对最大曲率 $\lambda_{\max} = 50$，稳定条件是 $|1 - 50\eta| < 1 \iff \eta < 2/50 = 0.04$；一旦超过 `0.04`，每步振幅都会乘以 `|-1.05| > 1`，直接指数发散。

下面在同一条狭长山谷上实测前 5 代（含 Adam）的 60 步收敛结果（并额外补测 `Adagrad` 在第 200、600 步的位置）：

```python
import numpy as np

def f(p):
    return 0.5 * p[0] ** 2 + 25.0 * p[1] ** 2

def grad(p):
    return np.array([p[0], 50.0 * p[1]], dtype=np.float64)

def run_opt(name, steps=60):
    p = np.array([10.0, 1.0], dtype=np.float64)
    v = np.zeros(2, dtype=np.float64)
    s = np.zeros(2, dtype=np.float64)
    delta = np.zeros(2, dtype=np.float64)
    m = np.zeros(2, dtype=np.float64)
    eps = 1e-8

    for t in range(1, steps + 1):
        g = grad(p)
        if name == "SGD (lr=0.02)":
            p = p - 0.02 * g
        elif name == "Momentum (0.02, 0.7)":
            v = 0.7 * v + g
            p = p - 0.02 * v
        elif name == "Nesterov (0.02, 0.7)":
            g_look = grad(p - 0.02 * 0.7 * v)
            v = 0.7 * v + g_look
            p = p - 0.02 * v
        elif name == "Adagrad (lr=0.5)":
            s = s + g * g
            p = p - (0.5 / (np.sqrt(s) + eps)) * g
        elif name == "RMSprop (lr=0.5, 0.9)":
            s = 0.9 * s + 0.1 * (g * g)
            p = p - (0.5 / (np.sqrt(s) + eps)) * g
        elif name == "Adadelta (rho=0.9)":
            s = 0.9 * s + 0.1 * (g * g)
            step = -(np.sqrt(delta + eps) / np.sqrt(s + eps)) * g
            delta = 0.9 * delta + 0.1 * (step * step)
            p = p + step
        elif name == "Adam (lr=0.5)":
            m = 0.9 * m + 0.1 * g
            s = 0.999 * s + 0.001 * (g * g)
            m_hat = m / (1.0 - 0.9 ** t)
            v_hat = s / (1.0 - 0.999 ** t)
            p = p - 0.5 * m_hat / (np.sqrt(v_hat) + eps)

    print(f"{name:24s} | f={f(p):10.4e} | p=({p[0]:7.4f}, {p[1]:7.4f})")

for opt in (
    "SGD (lr=0.02)",
    "Momentum (0.02, 0.7)",
    "Nesterov (0.02, 0.7)",
    "Adagrad (lr=0.5)",
    "RMSprop (lr=0.5, 0.9)",
    "Adadelta (rho=0.9)",
    "Adam (lr=0.5)",
):
    run_opt(opt, steps=60)

# 补测 Adagrad 更长步数，确认它并非“数学冻死”，而是步长单调缩小导致极慢
p_ada = np.array([10.0, 1.0], dtype=np.float64)
s_ada = np.zeros(2, dtype=np.float64)
for t in range(1, 601):
    g_ada = grad(p_ada)
    s_ada = s_ada + g_ada * g_ada
    p_ada = p_ada - (0.5 / (np.sqrt(s_ada) + 1e-8)) * g_ada
    if t in (60, 200, 600):
        print(f"Adagrad (step={t:3d})       | f={f(p_ada):10.4e} | p=({p_ada[0]:7.4f}, {p_ada[1]:7.4f})")
```

```text
SGD (lr=0.02)            | f=4.4269e+00 | p=( 2.9755,  0.0000)
Momentum (0.02, 0.7)     | f=2.3656e-03 | p=( 0.0688,  0.0000)
Nesterov (0.02, 0.7)     | f=5.0418e-03 | p=( 0.1004,  0.0000)
Adagrad (lr=0.5)         | f=8.3439e+00 | p=( 4.0851,  0.0000)
RMSprop (lr=0.5, 0.9)    | f=1.9094e+00 | p=( 0.0000,  0.2764)
Adadelta (rho=0.9)       | f=7.3653e+01 | p=( 9.9772,  0.9774)
Adam (lr=0.5)            | f=2.6138e-02 | p=( 0.2146,  0.0111)
Adagrad (step= 60)       | f=8.3439e+00 | p=( 4.0851,  0.0000)
Adagrad (step=200)       | f=6.1398e-01 | p=( 1.1081,  0.0000)
Adagrad (step=600)       | f=5.1805e-04 | p=( 0.0322,  0.0000)
```

结果清楚印证了每一代的设计意图：
- `SGD (lr=0.02)` 在 `x` 轴仍停在 `2.9755`；`Momentum` 与 `Nesterov` 把损失压低了约 3 个数量级（`2.37e-03` 和 `5.04e-03`）。（若把学习率继续拉高到 `0.035` 且动量 `0.8`，`Nesterov` 的前瞻步在陡峭 `y` 方向甚至可能越过稳定阈值发散，说明动量算法仍受最大曲率约束。）
- `Adagrad` 很快把陡峭的 `y` 压到 `0.0000`，但在第 60 步时平缓的 `x` 轴仍在 `4.0851`。需要准确说明：它并非在数学上“绝对停滞”，继续跑到第 600 步仍会缓缓降到 `0.0322`（`f=5.1805e-04`）；真正的缺陷是历史平方和只增不减，导致**有效学习率单调萎缩、收敛严重拖慢**。
- `RMSprop` 遗忘旧历史后轻松抵达 `x=0.0000`，只是末期在陡峭 `y` 轴仍有轻微震荡（`0.2764`）。
- `Adadelta` 没有手动设置学习率，依赖初期极小的 `eps` 起步极慢，60 步远远不够（工程中常用较大步数或配合调度）。
- `Adam` 同时平滑方向并按维度缩放，无需针对地形精细调学习率，60 步即稳定收敛到 `f=2.61e-02`。

> [!question]- 思考 · 在 `Adam` 第 `t = 1` 步时，如果不做偏差修正（直接用 `m_1` 和 `v_1` 而不除以 $1-\beta_1^1$ 与 $1-\beta_2^1$），`m_1` 和 `v_1` 分别是真实梯度 $g_1$ 与 $g_1^2$ 的多少倍？
> `m_1 = 0.1 * g_1`（缩水 10 倍），`v_1 = 0.001 * g_1^2`（缩水 1000 倍）。两者相除时分母开根号只缩水了 $\sqrt{1000} \approx 31.6$ 倍，会导致第一步有效步长凭空放大约 `3.16` 倍；偏差修正把分母拉回真实尺度。

### Adam vs AdamW：单步解耦机制核验 + 60 步轨迹对照

为什么不能在 `Adam` 里直接给梯度加上 L2 正则项 $\lambda \theta$？因为在 `Adam` 里，耦合进梯度的 $\lambda \theta$ 会一起被 $1 / (\sqrt{\hat{v}_t} + \varepsilon)$ 缩放：**历史梯度越大的参数，实际拿到的权重衰减反而越小**。

**AdamW** 把权重衰减从梯度中**解耦（Decoupled Weight Decay）**出来，单独执行 $\theta \leftarrow (1 - \eta \lambda)\theta$，不受自适应分母影响。下面先用固定梯度序列做**单步解耦机制核验**并与 `torch.optim.AdamW` 精确对齐，再在同一条狭长山谷上补一组 **60 步轨迹对照**：

```python
import torch

# 固定权重 w 与固定梯度 g，对比 L2 耦合版 Adam 与解耦版 AdamW 的单步差异
# 两个参数初始值相同 (10.0)，但 param0 梯度很大 (10.0)，param1 梯度很小 (0.1)
lr, beta1, beta2, eps, wd = 0.1, 0.9, 0.999, 1e-8, 0.5
g = torch.tensor([10.0, 0.1], dtype=torch.float64)

# 1. 手写 Adam + L2 正则 (weight_decay 混入梯度)
w_l2 = torch.tensor([10.0, 10.0], dtype=torch.float64)
g_l2 = g + wd * w_l2
m = (1 - beta1) * g_l2
v = (1 - beta2) * (g_l2 ** 2)
m_hat, v_hat = m / (1 - beta1), v / (1 - beta2)
w_l2_next = w_l2 - lr * m_hat / (v_hat.sqrt() + eps)

# 2. 手写 AdamW (权重衰减与梯度完全解耦)
w_aw = torch.tensor([10.0, 10.0], dtype=torch.float64)
m_aw = (1 - beta1) * g
v_aw = (1 - beta2) * (g ** 2)
m_aw_hat, v_aw_hat = m_aw / (1 - beta1), v_aw / (1 - beta2)
w_aw_next = w_aw * (1 - lr * wd) - lr * m_aw_hat / (v_aw_hat.sqrt() + eps)

# 3. 与 torch.optim.AdamW 对齐
p = torch.nn.Parameter(torch.tensor([10.0, 10.0], dtype=torch.float64))
p.grad = g.clone()
opt = torch.optim.AdamW([p], lr=lr, betas=(beta1, beta2), eps=eps, weight_decay=wd)
opt.step()

print("Adam+L2 next:  ", w_l2_next.tolist())
print("AdamW manual:  ", w_aw_next.tolist())
print("AdamW PyTorch: ", p.data.tolist())
print("max err vs PT: ", f"{(w_aw_next - p.data).abs().max().item():.3e}")

# 4. 60 步轨迹对照：在同一狭长山谷 f(x, y) = 0.5*x^2 + 25*y^2 上比较 Adam+L2 与 AdamW
import numpy as np

for name, decoupled in (("Adam+L2 (wd=0.1)", False), ("AdamW   (wd=0.1)", True)):
    pt = np.array([10.0, 1.0], dtype=np.float64)
    m_t = np.zeros(2, dtype=np.float64)
    v_t = np.zeros(2, dtype=np.float64)
    for t in range(1, 61):
        gt = np.array([pt[0], 50.0 * pt[1]], dtype=np.float64)
        if not decoupled:
            gt = gt + 0.1 * pt
        m_t = 0.9 * m_t + 0.1 * gt
        v_t = 0.999 * v_t + 0.001 * (gt * gt)
        mh = m_t / (1.0 - 0.9 ** t)
        vh = v_t / (1.0 - 0.999 ** t)
        if decoupled:
            pt = pt * (1.0 - 0.5 * 0.1)
        pt = pt - 0.5 * mh / (np.sqrt(vh) + 1e-8)
    fv = 0.5 * pt[0] ** 2 + 25.0 * pt[1] ** 2
    print(f"60-step {name} | f={fv:10.4e} | p=({pt[0]:7.4f}, {pt[1]:7.4f}) | ||p||={np.linalg.norm(pt):.4f}")
```

```text
Adam+L2 next:   [9.900000000066667, 9.900000000196078]
AdamW manual:   [9.4000000001, 9.40000001]
AdamW PyTorch:  [9.4000000001, 9.40000001]
max err vs PT:  0.000e+00
60-step Adam+L2 (wd=0.1) | f=2.6138e-02 | p=( 0.2146,  0.0111) | ||p||=0.2149
60-step AdamW   (wd=0.1) | f=3.0766e-03 | p=( 0.0572, -0.0076) | ||p||=0.0577
```

看数字就一目了然：在单步核验里，`AdamW` 对两个参数都精准衰减了 `lr * wd * 10 = 0.5`，最终都落到 `9.4`（与 PyTorch 零误差对齐 `0.000e+00`），而耦合 L2 的 `Adam` 只走到 `9.9`；拉长到 60 步轨迹后，`AdamW` 把损失压到 `3.0766e-03`、参数范数收至 `0.0577`，明显比耦合版（`2.6138e-02`、`0.2149`）更稳健地完成权重收缩。

---

## 3　学习率调度器与“按 step vs 按 epoch”错位坑

即使选定了 `AdamW`，固定学习率也很难同时兼顾前期快速下降和后期精细微调。工程中最常用的三种调度策略是：
- **`StepLR`**：每隔固定个 `epoch` 将学习率乘以衰减因子 `gamma`。
- **`CosineAnnealingLR`**：按余弦曲线从初始学习率平滑降到 `eta_min`（实际训练常先接一段线性 **Warmup**，避免初期随机梯度太大冲散权重）。
- **`OneCycleLR`**：先升后降的“单周期”策略，要求提前传入 `epochs` 和 `steps_per_epoch`（或 `total_steps`），必须在**每个 batch（step）之后**调用一次 `scheduler.step()`。

最容易写错的 Bug 就是把 `scheduler.step()` 放错层级：

```python
import torch

def trace_lr(make_sched, total_epochs, steps_per_epoch, call_per_step):
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p], lr=0.01)
    sched = make_sched(opt, total_epochs, steps_per_epoch)
    lrs = []
    for _ in range(total_epochs):
        for _ in range(steps_per_epoch):
            opt.step()
            if call_per_step:
                sched.step()
        if not call_per_step:
            sched.step()
        lrs.append(round(opt.param_groups[0]["lr"], 6))
    return lrs

epochs, steps = 5, 10
print("StepLR correct (per epoch):   ", trace_lr(lambda o, e, s: torch.optim.lr_scheduler.StepLR(o, step_size=2, gamma=0.5), epochs, steps, False))
print("StepLR WRONG   (per step):    ", trace_lr(lambda o, e, s: torch.optim.lr_scheduler.StepLR(o, step_size=2, gamma=0.5), epochs, steps, True))
print("OneCycle correct (per step):  ", trace_lr(lambda o, e, s: torch.optim.lr_scheduler.OneCycleLR(o, max_lr=0.05, total_steps=e*s), epochs, steps, True))
print("OneCycle WRONG   (per epoch): ", trace_lr(lambda o, e, s: torch.optim.lr_scheduler.OneCycleLR(o, max_lr=0.05, total_steps=e*s), epochs, steps, False))
print("Cosine (per epoch, T_max=5):  ", trace_lr(lambda o, e, s: torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=e, eta_min=0.001), epochs, steps, False))
```

```text
StepLR correct (per epoch):    [0.01, 0.005, 0.005, 0.0025, 0.0025]
StepLR WRONG   (per step):     [0.000313, 1e-05, 0.0, 0.0, 0.0]
OneCycle correct (per step):   [0.040964, 0.046461, 0.028356, 0.007724, 0.000101]
OneCycle WRONG   (per epoch):  [0.002602, 0.004377, 0.007236, 0.011036, 0.015587]
Cosine (per epoch, T_max=5):   [0.009141, 0.006891, 0.004109, 0.001859, 0.001]
```

看错位后的破坏力：
- `StepLR(step_size=2)` 若误放在 batch 循环里，第 2 个 epoch 结束时学习率就跌成 `0.00001`，训练提前“冻死”。
- `OneCycleLR(total_steps=50)` 若误放在 epoch 循环里，5 个 epoch 结束只走了 `5/50` 进度，学习率还在缓慢爬升，完全没有进入衰减阶段。

> [!question]- 思考 · 在 PyTorch 中，为什么必须先调用 `optimizer.step()` 再调用 `scheduler.step()`？
> 反过来调用会触发警告并跳过第 1 个 step/epoch 的初始学习率，导致调度进度整体提前一格。

---

## 4　选读支线与自检

> [!info]- 选读支线 · Muon 矩阵正交化直觉与优化器选型地图
> **Muon** 是面向神经网络内部 **2D 权重矩阵**（例如线性层权重）的优化器。它的几何直觉很简洁：普通动量矩阵可能被少数几个主导奇异方向拉得很长，Muon 通过少量迭代近似**正交化**动量更新矩阵，把各个正交方向上的更新步幅拉到相近尺度，从而更均衡地利用矩阵的全部自由度。
>
> 但正交化要求参数本身是一个 2D 矩阵：**1D 的偏置向量（bias）、归一化层的缩放/平移参数（gamma/beta）以及嵌入表**不能直接套用 2D 正交化，通常需要配合 `AdamW` 分组优化。
>
> | 场景 | 推荐起步选择 | 原因 |
> | --- | --- | --- |
> | 图像 CNN 传统基线 | `SGD + Momentum(0.9) + Cosine/MultiStepLR` | 泛化稳定，显存占用比 AdamW 少一半优化器状态 |
> | Transformer / 通用深度学习默认 | `AdamW + Warmup + CosineAnnealingLR` | 对梯度尺度差异鲁棒，解耦权重衰减清晰 |
> | 快速原型与小预算对比 | `AdamW` 或 `OneCycleLR` | 对初始学习率容忍度更高，收敛快 |
> | 大规模矩阵权重实验（需特定分组） | 2D 矩阵用 `Muon` + 其余参数用 `AdamW` | 均衡矩阵各方向更新尺度，保留 1D 参数稳定性 |

### 篇末自检题

> [!question]- 自检 1 · 在什么情况下，Mini-batch 梯度最容易与 Full-batch 梯度方向相反？
> 当 `batch_size` 极小、数据噪声大，或者当前已经接近最优解（全量梯度幅值本身接近 0，被随机采样方差淹没）时。

> [!question]- 自检 2 · `Adagrad` 的核心痛点是什么？`RMSprop` 用了什么操作修好它？
> `Adagrad` 累加历史所有梯度的平方，分母单调增大导致后期有效学习率不断萎缩、收敛严重拖慢；`RMSprop` 改为指数滑动平均 $s_t = \rho s_{t-1} + (1-\rho)g_t^2$，遗忘过久的历史梯度。

> [!question]- 自检 3 · 为什么在 `AdamW` 的参数组里，通常把 `bias` 和归一化层参数的 `weight_decay` 设为 `0.0`？
> `weight_decay` 用于抑制权重向量的幅度防止过拟合；偏置只做平移、归一化层参数控制特征尺度，强行把它们往 0 拉反而会损伤表达能力。

> [!question]- 自检 4 · 排查训练卡死在极低学习率时，应该首先检查 `scheduler.step()` 的什么？
> 检查 `scheduler.step()` 是放在内层 batch 循环（按 step 调用）还是外层 epoch 循环（按 epoch 调用），并核对 `T_max` / `step_size` / `total_steps` 的单位是否与调用频率一致。

---

## 本篇收束与下文衔接

本篇从 Mini-batch 梯度噪声出发，在同一狭长二次地形上逐代实测了 `SGD`、`Momentum`、`Nesterov`、`Adagrad`、`RMSprop`、`Adadelta` 与 `Adam`，用固定梯度序列核对了 `AdamW` 解耦权重衰减与 `torch.optim.AdamW` 的零误差对齐（`0.000e+00`），并复现了学习率调度器的调用频率错位坑。

优化器稳定之后，训练中仍然会出现另一种典型失败：训练集损失继续下降，验证集损失却掉头上升（过拟合）；同时深层卷积的通道分布漂移、换一批输入预测就抖动。下一篇进入泛化诊断、`Dropout` 与视觉三大归一化（`BN`、`IN`、`GN`）。

---

[[P3_02 池化、LeNet 与同预算对照实验：CNN 到底赢在哪里]] ← [[00 总览与学习地图|学习地图]] → [[P3_04 过拟合、Dropout 与视觉归一化：BN、IN、GN 的统计轴与模式切换]] ｜ [[98 原课索引与实验出处]] ｜ [[99 术语与概念速查词典]]
