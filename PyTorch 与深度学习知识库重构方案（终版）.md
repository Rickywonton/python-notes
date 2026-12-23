---
title: PyTorch 与深度学习知识库重构方案（终版）
date: 2026-12-23
tags: [项目式学习, 课程设计, PyTorch, MicroTorch, 深度学习, 终版大纲]
---

# PyTorch 与深度学习知识库重构方案（终版）

**从写死计分规则的投篮机，到能学习、识别、转换、生成并高效调度的深度学习系统**

> [!note] 本文件的定位（合二为一终版）
> 本文件合并了 [原版 GPT 重构方案](file:///D:/orca/workspaces/大一上学习/nuckelavee/pytorch_camp/Obsidian伴学知识库/PyTorch%20与深度学习知识库重构方案.md) 的微观写法、样章节奏、84 条回查颗粒度与作者核验 SOP，以及 [21 篇大纲修订版](file:///D:/orca/workspaces/大一上学习/nuckelavee/pytorch_camp/Obsidian伴学知识库/PyTorch%20与深度学习知识库重构方案（21篇修订版）.md) 的宏观篇级骨架与 6 项核心修正。  
> 正式开工编写正文与派发多模型并行编写时，**以本文件为唯一执行基准**。

---

## 一、六项核心口径锁定

1. **会一元微积分，偏导数与线性代数零基础**：第三单元起，一元导数规则折叠为速查，精讲焦点放在**偏导数与同起点梯度、负梯度下降、逐格矩阵乘法与单元素矩阵反传推导**（`Dispatcher` 折叠选读），不假设读者已熟练线性代数与多变量微积分。
2. **项目一纯线性起步，`Ch1.5` 回归鞍点**：项目一先把用户投篮机 `Method` 简化为纯线性 $wx+b$（避免在未学 `ReLU` 前偷跑 `y if y >= 0 else 0` / `.relu()`），将“负分截断导致零梯度（Dead ReLU）”留作伏笔在项目二 `ReLU` 正式收束；`Ch1.5` 正确对应高维损失地形中的**鞍点、局部极小值与过参数化**。
3. **MicroTorch 全链路闭环与跨项目连续性钩子**：`MicroTorch`（`P1_04` `MiniTensor` → `P2_03` `MiniModule`/`MiniParameter` → `P2_04` 手动更新）在切换至 PyTorch 张量训练前，**必须至少完整执行一次端到端手写更新闭环并与 PyTorch 对齐**。同时明确锁定跨项目衔接钩子：`P2_04 → P3_02`（用 CNN 救回 8×8 右移错例）、`P5_02 → P6_01`（直接复用 `BaselineMiniGPT` 验证 KV Cache 等价性）。
4. **组件按真实刚需场景登场**：项目三聚焦 `Ch5` 卷积（2 篇）+ `Ch4` 优化算法全谱系（1 篇）+ `Ch6` 视觉正则化与批/实例/组归一化（1 篇）；`LayerNorm`、`RMSNorm` 与**五种归一化统一视角**移至项目四堆叠深层序列 Transformer 块时按需引出。
5. **项目四采用本地 CPU 可秒级收敛的纯序列载体**：以**投篮事件流转换**（不定长投篮事件串 → 规范得分/汇总序列）作为纯序列载体，在无 GPU 环境下几十秒即可稳定训出肉眼可验的 Cross-Attention / Self-Attention 权重，100% 贴合原课 `Ch9`。
6. **页内改一行动手实验 + 唯一独立结课大作业 `F01`**：原仓库旧 `labXX_*.py` 关卡统一降级为选做拓展，不再打断主线阅读；原 `P2_04`、`P5_02` 阶段检验转为页内改一行实验（原独立脚本折为可选挑战），全课主线**仅保留 `F01` 一次独立新建脚本的结课开放式大作业**。本机为 CPU（无 CUDA GPU），所有 CPU 可复验的数值等价性全部实测，GPU 显存峰值、吞吐加速、Triton 编译、多卡 FSDP 与 vLLM 实机性能明确标注为理论估算 / CPU 逻辑模拟 / 需 GPU 实测。

---

## 二、六个演进项目与全局总览

保留现有 `01_Python底层逻辑补强/` 与 `02_面向对象OOP零基础精讲/` 不变（仅更新 `P01`/`P03`/`O09` 的 6 处跨章链接）；旧版第 3–5 单元开工时安全移入 `_归档_旧版第3至5单元/` 备查。

| 模块与目录 | 篇数 | 开场能运行的 Demo | 完成时能看到什么 | 覆盖原课 `zh` | 独立作业 |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `03_项目一_投篮机学会计分/` | 4 篇 | 沿用你写的 `Method`（先纯线性 $wx+b$） | `P1_02` 折叠一元导数速查并用单条记录讲透偏导；`P1_04` 补齐单元素矩阵反传推导与 `Storage/Stride`（`Dispatcher` 折叠选读），`MiniTensor` 与 PyTorch `float64` `< 1e-12` 对齐 | `Ch1.1–1.6`, `Ch2.1–2.2`, 零基础数学与 `Ch2.0` 底层内存 | 页内改一行实验 |
| `04_项目二_手写数字识别与训练系统/` | 4 篇 | 用已有打分器给 9 格 `1` 和 `7` 模板打分 | 证明线性坍缩，纯 NumPy MLP 通过中心差分体检；先跑通 `MicroTorch` 端到端手动更新闭环，再完成 PyTorch `~1e-16` 对齐、断点续训与 8×8 右移错例留档 | `Ch3.1–3.9`, `Ch2.3–2.8` | 页内续训实验（独立脚本可选挑战） |
| `05_项目三_卷积识别与训练诊断/` | 4 篇 | 将同一竖线笔画右移一格测试失分 | 手写 `Conv2d` 对齐 PyTorch，`P3_02` 先用 CNN 救回 `P2_04` 的 5 个右移错例，再完成 LeNet 同预算对照、优化算法与学习率调度对比及 Dropout/BN/IN/GN 诊断 | `Ch5.1–5.7`, `Ch4.1–4.10`, `Ch6.1–6.3, 6.5–6.6` | 页内改一行实验 |
| `06_项目四_序列转换与Transformer/` | 3 篇 | 给定不定长投篮事件流，验证定长压缩丢信息 | 从 Bahdanau → Cross/Self/Multi-Head → 位置编码 → `LN`/`RMSNorm`（五种归一化大统一）→ 因果掩码，在 CPU 上训通 Encoder-Decoder | `Ch9.1–9.8, 9.10–9.12`, `Ch6.4, 6.7–6.9` | 页内改一行实验 |
| `07_项目五_MiniGPT与文本生成/` | 2 篇 | 用相邻符号的二元字典计数猜下一个符号 | 掌握 Next-Token、BPE、Weight Tying，在 CPU 小语料上训练 `BaselineMiniGPT`，对比 Temperature/Top-k/Top-p 并对照 GPT-2 | `Ch11.1–11.8` | 页内 `top_k=1` 温度实验（独立脚本可选挑战） |
| `08_项目六_大模型训练与推理工程/` | 3 篇 | 给项目五贪心生成循环加位置计数器 | `P6_01` 复用 `P5_02` 的 `BaselineMiniGPT` 实测 KV Cache、分块 Online Softmax、梯度累积与激活重计算等价性；掌握 $16\Psi$ 显存账本、混精/Triton/FSDP 与调度模拟 | `Ch9.9`, `Ch10.1–10.2`, `Ch12.1–12.11`, `Ch16.1`, `Ch18.1` | 页内对齐实验与模拟 |
| `09_结课大作业/` | 1 篇 | 运行模拟投篮场次数据生成脚本 | 离开分步示范，独立完成端到端数据划分、防泄漏建模、训练/恢复与错例归因 | 全课融会贯通 | **唯一独立结课大作业**（`F01`） |

全局同步配套：`00 总览与学习地图.md`、`01 学习路径图谱.canvas`、`98 原课索引与实验出处.md`、`99 术语与概念速查词典.md`。

---

## 三、21 篇逐篇详细逻辑链大纲

### 模块三 · `03_项目一_投篮机学会计分/`（4 篇）

> **项目开场 Demo（纯线性起步）**：沿用你写过的 `Method` 变量名 `time`、`bias` 与 `change()`，先去掉 `y >= 0` 截断以聚焦线性关系。
> ```python
> class Method:
>     def __init__(self, time=2.0, bias=-2.0):
>         self.time = time
>         self.bias = bias
>
>     def __call__(self, x):
>         return x * self.time + self.bias
>
>     def change(self, step, d_time, d_bias):
>         self.time -= step * d_time
>         self.bias -= step * d_bias
>
> records = [(2, 4.0), (3, 5.5), (4, 8.0), (5, 10.5), (6, 12.0)]
> m = Method()
> for hits, target in records:
>     print(hits, m(hits), target)
> ```

#### 1. `P1_01 从写死计分到损失与网格搜索：为什么要学习参数.md`
- **承接上篇**：`O09` 的 `ScaleShiftLayer` 与投篮机 `Method` 只会执行人写死的规则；现在接手一台规则丢失、只有 5 条历史记录的旧机器。
- **本篇目标**：分清模型、参数、输入、预测与目标，推出均方误差（MSE），并量化暴力网格枚举的组合爆炸。
- **小问题拆解**：
  1. 同样算 `x * time + bias`，写死规则和参数化模型 $y=f(x;\theta)$ 差在哪？（明确先去掉最低零分截断，把负区截断零梯度留到项目二 `ReLU` 收束）
  2. 只看 1 条记录为何无法唯一确定规则？多条记录中 `+0.5` 与 `-0.5` 相加抵消怎么办？→ 推导平均平方误差 MSE（与绝对值对比）。
  3. 用两层 `for` 循环暴力试参数行不行？→ 粗网格 `441` 组与细网格 `40,401` 组实测，推算 3 个参数 $201^3 = 8{,}120{,}601$ 次的指数爆炸。
- **对应原课**：`Ch1.1`, `Ch1.2`（及部分 `Ch1.6`）。
- **留给下篇的问题**：参数增多后穷举算不完，怎样只看当前参数位置，就直接算出每个参数该往大调还是往小调？

#### 2. `P1_02 导数灵敏度、偏导与负梯度：程序怎么知道往哪调.md`
- **承接上篇**：网格枚举随参数数量指数爆炸，需要局部方向指导更新。
- **本篇目标**：零基础建立“局部线性灵敏度 → 偏导与同起点梯度 → 负梯度下降与学习率 → 链式法则与多路径累加 → 高维鞍点”的完整数学链，能手算小型计算图梯度。
- **小问题拆解**：
  1. 把参数微调极小量 $\Delta w$，损失会变多少？→ 从零讲清导数是局部线性灵敏度 $\Delta L \approx \frac{dL}{dw}\Delta w$，给出常数/幂/加/乘求导规则并用数值扰动验算。
  2. 损失同时依赖倍率 $w$ 与偏置 $b$ 时怎么分开求？→ 固定另一个参数求**偏导数**，在同一起点拼成**梯度** $\nabla L = (\partial L/\partial w, \partial L/\partial b)$（验证先改 $w$ 再求 $b$ 偏导为何错位）。
  3. 为什么更新公式必须是 `w - lr * dw`（减号）而不是加号？→ 由一阶近似说明负梯度让损失下降（点积夹角严格证明在 `P1_04` 补齐），实测学习率过小、合适、过大（越过收敛阈值发散）三种数值轨迹。
  4. 算式拆成多步时怎样避免展开巨型公式？→ 链式法则、计算图与分叉汇合图（如 `x*x+x`），严格推出**多路径梯度必须累加（`+=`）**。
  5. 高维参数空间里，梯度为 0 的点会不会把训练彻底困死？→ 用维度组合概率解释为何高维驻点大多是**鞍点**而非所有方向同时向上的死局部极小值，并说明过参数化通道直觉。
- **对应原课**：`Ch1.3`, `Ch1.4`, `Ch1.5`, `Ch1.6`。
- **留给下篇的问题**：每改一次算式就要重新手推偏导并手动倒着写反传代码，如何让程序自动记住来历并在运行后自动求导？

#### 3. `P1_03 手写标量自动微分引擎与 PyTorch Autograd 对照.md`
- **承接上篇**：手推偏导无法扩展到任意复杂算式。
- **本篇目标**：从零手写 ~80 行纯 Python 标量版 `MicroTorch v0.1`（`Value` 类与拓扑逆序 `backward()`），与 PyTorch 零维张量逐项对齐，并掌握 `no_grad`/`inference_mode`。
- **小问题拆解**：
  1. 自动微分与符号求导、数值差分有什么本质区别？
  2. 怎样让数值对象记住“由谁算出来”和“收到梯度如何分给上游”？→ 设计 `Value` 的 `data`、`grad`、`_prev`（`set` 按对象身份去重）与 `_backward` 闭包（回扣 `P03` 闭包与 `+=` 累加）。
  3. 遇到菱形分叉汇合图，为什么不能直接递归调用 `_backward()`？→ 复现朴素递归多算梯度的错误，推出 **DFS 后序拓扑排序 + 逆序执行**。
  4. 换成真实 PyTorch 后，底层谁在干这些活？→ 实测打印 `is_leaf`、`grad_fn`、`next_functions`、`AccumulateGrad`，验证三条默认规则（中间节点不留 `.grad`、非标量需传 VJP 权重、反向后默认释放图），并明确 **`backward()` 只写梯度不改参数**。
  5. 更新参数或评估时不需要建图怎么办？→ 手写支持嵌套与异常恢复的上下文开关 `no_grad`（回扣 `P04`/`O08`），对照 PyTorch 的 `no_grad`、`enable_grad`、`set_grad_enabled`、`inference_mode` 底层差异。
- **对应原课**：`Ch2.1`, `Ch2.2`。
- **留给下篇的问题**：标量引擎每次只能算 1 个数；当投篮机区分两分球与三分球、同时为多名球员算多项得分时，靠标量循环既慢又繁琐，必须升级到向量、矩阵与多维张量。

#### 4. `P1_04 从单数到批量矩阵、张量底层内存与 MiniTensor 对齐.md`
- **承接上篇**：标量引擎无法高效处理多特征、多样本、多输出的批量计算。
- **本篇目标**：零基础打通向量/点积/L2 范数与余弦/矩阵乘法/$Y=XW^\top+b$/按列标准化，掀开 PyTorch Tensor 底层内存与分发心智模型，将 `MicroTorch` 升级为张量版 `MiniTensor` 并与 PyTorch `float64` 误差对齐 `< 1e-12`。
- **小问题拆解**：
  1. 多特征多样本怎么用数组组织？→ 标量/向量/矩阵/张量、数学特征维数 vs `ndim`、`shape`、`(3,)` vs `(1,3)` vs `(3,1)`。
  2. 如何把多项特征算成总分，又如何剥离长度只比较方向？→ 点积、L2 范数与余弦相似度（回扣补齐 `P1_02` 负梯度下降的 $\cos\alpha = -1$ 严格证明）。
  3. 多人同时按多套规则打分怎么一次算完？→ 矩阵乘法 `@`、内维度对齐、不可交换性；按行存样本 `(B, D_in)` 与按行存权重 `(D_out, D_in)` 必然推出 $Y = XW^\top + b$；按列标准化（`axis=0`、`keepdims=True`、常数列 `std==0` 防除零，验证集须沿用训练统计量）。
  4. 物理内存只有一维长条，Tensor 怎么实现零拷贝转置与广播？→ 讲透 `untyped_storage()` 与元数据（`shape`/`stride`/`storage_offset`）、定位公式 `flat_idx`、`view` vs `contiguous` vs `reshape`、广播三规则与 `stride=0`、原地操作两大陷阱（共享存储污染 + `_version` 破坏计算图），并建立 **`dtype`、`device` 与 Dispatcher（同一算子路由到 CPU/CUDA/Autograd）** 的底层心智模型。
  5. 标量 `Value` 升级为张量 `MiniTensor` 多了哪两个反向难题？→ 推导并实现广播逆操作 `_unbroadcast` 与矩阵乘法反传（`dA = dC @ B.T`, `dB = A.T @ dC`），用同一份 `float64` 数组与 PyTorch 误差对齐 `< 1e-12`。
- **对应原课**：补齐 `Ch2.0` 底层内存 + `Ch2.1–2.2` 张量化 + `Ch3.4` 矩阵前导。
- **留给下篇的问题**：批量打分与自动求导都就绪了。把每列输出从“计分项”换成“候选数字得分”，就能把打分器变成图像分类器——但单层线性打分能分清复杂图案吗？

---

### 模块四 · `04_项目二_手写数字识别与训练系统/`（4 篇）

> **项目开场 Demo（9 格数字模板失误）**：
> ```python
> patterns = {
>     1: [0, 1, 0, 0, 1, 0, 0, 1, 0],
>     7: [1, 1, 1, 0, 0, 1, 0, 0, 1],
> }
> def classify(pixels):
>     scores = {d: sum(x * w for x, w in zip(pixels, ws)) for d, ws in patterns.items()}
>     return scores, max(scores, key=scores.get)
> print(classify(patterns[1]))
> print(classify(patterns[7]))
> print(classify([0, 0, 1, 0, 0, 1, 0, 0, 1]))
> ```

#### 5. `P2_01 线性坍缩、ReLU 与稳定交叉熵：让模型学会弯折边界.md`
- **承接上篇**：9 格模板向右平移一格竟把 `1` 错认成 `7`（留作伏笔：本项目先学如何从数据训练非线性分类器，项目三专门解决平移敏感）。
- **本篇目标**：证明多层纯线性堆叠无效，引入 `ReLU` 非线性激活，推导数值稳定的 `Softmax + Cross-Entropy` 与联合反向公式 $(P - Y_{\text{onehot}})/B$。
- **小问题拆解**：
  1. 多叠几层纯线性层能分清 XOR 四象限吗？→ 用矩阵乘法结合律严格证明线性坍缩。
  2. 怎么以最小代价引入折角？→ 引入 `ReLU(x) = max(0, x)`，并正式收束项目一 `Method` 留下的伏笔：负区截断导致零梯度（Dead ReLU）。
  3. 为什么分类不能把类别号 `0..9` 当连续数算 MSE？→ 引入原始 `logits`、`Softmax` 转概率、交叉熵 $-\log p_{\text{true}}$；复现 `exp(1000)` 溢出 `NaN`，用减行最大值平移不变性与 `log_probs = shifted - log(sum_exp)` 同时防上溢与 `log(0)`；一步步推导联合梯度 $(P - Y_{\text{onehot}})/B$，说明为何使用 `nn.CrossEntropyLoss` 时 `forward` 末尾绝不加 `Softmax`。
- **对应原课**：`Ch3.1`, `Ch3.2`, `Ch3.3`。
- **留给下篇的问题**：单个组件公式齐了，但把两层网络串起来手写反向传播时，写反一个转置程序仍能静默运行。如何完整写出并检验零错误？

#### 6. `P2_02 纯 NumPy 两层 MLP、中心差分体检与裸张量训练痛点.md`
- **承接上篇**：需将线性层、ReLU 与稳定交叉熵拼成可训练的两层 MLP 并验证梯度无误。
- **本篇目标**：脱离 PyTorch 用纯 NumPy 实现两层 MLP，用中心差分数值梯度检查把误差验到 `< 1e-10`，再切换为纯 PyTorch 裸张量手写训练循环，亲眼暴露四大工程痛点。
- **小问题拆解**：
  1. `NumpyLinear` 为何前向必须缓存 `_cache_x`？用单元素求导 + 形状锁定推导出 `dW`, `db`（为何用 `sum` 不用 `mean`）, `dx`（明示 `X@W+b` 与 `X@W.T+b` 布局差别）。
  2. 两层 MLP 前后向全链路形状追踪，以及为何 `SoftmaxCrossEntropy.backward()` 必须 `.copy()` 保护缓存。
  3. 怎么验证手写反向公式零错误？→ 泰勒展开对比单边差分 $O(\varepsilon)$ 与中心差分 $O(\varepsilon^2)$，实现 `numerical_gradient`（恢复原值、`float64` 精度、避开 ReLU `0` 折点），实测四组参数误差 `< 1e-10`。
  4. **Jeremy Howard 痛点起步**：用裸 `torch.Tensor` + `Autograd`（不用 `nn`/`optim`/`DataLoader`）写完整个训练循环，亲手暴露 4 大痛点：① 手动切批漏尾批、洗牌拆散标签；② 散落权重难收集、验证忘关梯度；③ 手动清零更新漏参数、尾批平均失真；④ 断电重开续训轨迹分叉。
- **对应原课**：`Ch3.4`, `Ch3.5`, `Ch3.6`, `Ch3.7`。
- **留给下篇的问题**：裸张量样板代码极易出错，下一篇开始按“一痛一重构”把前两大痛点手写进 `MicroTorch`，再对照 PyTorch 官方实现。

#### 7. `P2_03 痛点重构（上）：手写 Dataset、DataLoader 与 nn.Module 容器.md`
- **承接上篇**：解决裸张量训练暴露的数据批处理与模型容器两大痛点。
- **本篇目标**：先手写 `MicroTorch` 版 `MiniDataset`/`MiniDataLoader`/`collate_fn` 与 `MiniModule`/`Parameter`/`Buffer`，再逐项替换并对照 PyTorch，看透背后源码机制。
- **小问题拆解**：
  1. **痛点一（数据流）**：全量爆内存、单条无并行且震荡 → Mini-batch；解耦 `__len__`/`__getitem__` 与批次调度，手写 `MiniDataLoader`（`seed + self._epoch` 可复现洗牌、`yield` 惰性产出、`drop_last`、`np.stack` vs `concatenate`、变长 `pad_sequence_collate`）；对照 PyTorch `DataLoader` 的 `num_workers`（Windows `spawn` 须 `if __name__ == '__main__':`）、`persistent_workers`、`pin_memory`、`IterableDataset`。
  2. **痛点二（模型容器）**：把 `O09` 单层登记升级为树形 `MiniModule`；用 `object.__setattr__` 建三本账簿并实现 `__setattr__` 分拣与旧登记清理（解答普通 `Tensor(requires_grad=True)` 为何不进 `parameters()`、为何不能用普通 `list` 装子层）；区分 `Parameter`、`Buffer`（以运行均值追踪器为例）和普通属性；追踪 `yield from` 递归拼路径；讲清 `state_dict()` 必须拷贝而 `load_state_dict()` 必须先全量校验再原地写入；厘清 `model.eval()` 与 `no_grad()` 正交分工，以及 `nn.Module` vs `nn.functional`。
- **对应原课**：`Ch2.3`, `Ch2.4`（及 `Ch2.8` 相关题）。
- **留给下篇的问题**：数据和容器重构完成，还剩优化更新、严谨训练循环与无损断点续训三大缺口。

#### 8. `P2_04 痛点重构（下）：优化器、断点续训、PyTorch 对齐与实战.md`
- **承接上篇**：补齐优化器、训练/验证循环与断点续训，并完成项目二完整闭环。
- **本篇目标**：手写 `MiniSGD`/`MiniAdam` 与完整 Checkpoint，完成纯 NumPy MLP 与 PyTorch `.double()` 六项指标 `~1e-16` 数值对齐，跑通 XOR 与小型手写数字实战，并完成第一次阶段动手检验。
- **小问题拆解**：
  1. **痛点三（优化器与训练循环）**：优化器没收 `model` 为何能改权重？→ 堆内存引用共享（推出 `list(params)` 固化生成器与 `with torch.no_grad():` 原地更新）；手写 `MiniSGD`（含基础动量）与 `MiniAdam`（初识一二阶矩与偏差修正，全谱系深挖留在项目三）并对齐 PyTorch；确立 `zero_grad -> backward -> step` 顺序、`loss.item()` 防计算图泄漏、`total_loss += loss.item() * batch_size` 按样本数加权平均与参数组概念。
  2. **痛点四（断点续训）**：实测对比“仅存 `model.state_dict()`”与“存 `epoch + model + optimizer + history`”——为什么仅存模型权重后第一步预测相同、走一步更新即分叉？强调状态张量深拷贝与 `weights_only=True`。
  3. **跨实现数值对齐（Parity Check）**：把同一份 NumPy `float64` 权重灌入 `PyTorchTwoLayerMLP.double()`，攻克三大机关（`W.T` 转置、`with torch.no_grad(): copy_()`、`float32` vs `float64` 尾数精度），实测 6 项误差 `~1e-16`。
  4. **实战与错例留档**：完成 XOR 四象限（线性 50% vs MLP 100%）与小型手写数字分类训练（离线可复跑 8×8 / 28×28 样本），记录训练曲线与平移测试表现交给项目三。
  5. **【阶段动手检验一】**（全课第 1/2 次短小独立动手，约 20 分钟）：不看正文，独立为一个微型 2 层网络写出“数据批加载 → 训练/验证循环 → 断点保存与无损续训”的最小脚本，验证续训后与连续训练误差 `< 1e-6`（附折叠参考实现）。
- **对应原课**：`Ch2.5`, `Ch2.6`, `Ch2.7`, `Ch2.8`, `Ch3.8`, `Ch3.9`。
- **留给下篇的问题**：完整训练系统搭通了，但把训练好的 MLP 测平移了一格的同一笔画时准确率大幅波动；同时网络变深后曲线震荡且出现过拟合。怎么区分结构问题、优化问题和正则化问题？

---

### 模块五 · `05_项目三_卷积识别与训练诊断/`（4 篇）

> **项目开场 Demo（同一竖线平移一格，固定权重失分 vs 滑动列规则找回）**：
> ```python
> w = [0, 1, 0, 0, 1, 0, 0, 1, 0]
> center = [0, 1, 0, 0, 1, 0, 0, 1, 0]
> right  = [0, 0, 1, 0, 0, 1, 0, 0, 1]
> for image in (center, right):
>     fixed = sum(x * a for x, a in zip(image, w))
>     by_col = [sum(image[c::3]) for c in range(3)]
>     print(fixed, by_col, max(by_col))
> ```

#### 9. `P3_01 为什么图像不用 MLP：卷积运算、通道机制与手写 Conv2d.md`
- **承接上篇**：MLP 展平像素丢掉二维邻接关系，导致平移敏感且参数量随分辨率爆炸。
- **本篇目标**：推导局部感受野、权重共享与多通道卷积运算，纯张量手写 `Conv2d` 并与 `torch.nn.Conv2d` 误差对齐 `< 1e-12`。
- **小问题拆解**：
  1. 展平 `(H, W)` 后邻居关系如何丢失？滑动共享一个小核为何同时解决平移敏感与参数爆炸（实测 `Conv2d` 448 参数 vs 等效 `Linear` 5000 万参数）。
  2. 4D 图像 `(B, C, H, W)` 与 4D 卷积核 `(C_out, C_in, K_h, K_w)`：推导输出尺寸公式 $\lfloor(H_{\text{in}}+2p-k)/s\rfloor+1$，明确多输入通道是跨通道乘加求和后**只加一次偏置**。
  3. 用纯索引循环手写 `my_conv2d`，与 `nn.Conv2d` 共享 `float64` 权重验证输出误差 `< 1e-12`（简明点出底层 `im2col`/矩阵乘加速原理）。
- **对应原课**：`Ch5.1`, `Ch5.2`, `Ch5.3`。
- **留给下篇的问题**：卷积保留了空间结构但特征图仍较大，如何下采样、接回分类头并在公平条件下对比 MLP？

#### 10. `P3_02 池化、LeNet 与同预算对照实验：CNN 到底赢在哪里.md`
- **承接上篇**：需要将多通道特征图压缩、接入分类头并验证结构改进的真实贡献。
- **本篇目标**：掌握 Max/Avg/Adaptive Pooling 的信息取舍，跑通 LeNet 形状追踪，并在统一训练预算下与 MLP 做原图和平移图对照。
- **小问题拆解**：
  1. 对比最大池化、平均池化与自适应池化在 `[4, 0, 0, 0]` 窗口上的保留差异与各自代价。
  2. 逐层追踪经典 `LeNet` 从 4D 特征图到展平接入全连接分类头的精确形状变化。
  3. 控制训练预算（同轮数、同数据划分）对比 MLP 与简单 CNN 在原图和平移图上的实测结果，避免把“训得更久”误判为“结构更好”。
- **对应原课**：`Ch5.4`, `Ch5.5`, `Ch5.6`, `Ch5.7`。
- **留给下篇的问题**：结构换成了 CNN，但训练曲线仍随批次明显波动、狭长方向收敛慢——需要系统排查与升级优化算法。

#### 11. `P3_03 优化算法演进与学习率调度：为什么 SGD 震荡而 AdamW 稳健.md`
- **承接上篇**：朴素 SGD 在狭长地形两侧震荡、对不同尺度参数一视同仁、固定学习率后期难精调。
- **本篇目标**：在固定梯度序列与同一狭长二次地形上，从第一性原理逐代推导全部主流优化算法与学习率调度器。
- **小问题拆解**：
  1. Full-batch 与 Mini-batch 梯度的统计关系：为何单批方向可能与全量相反？
  2. 狭长山谷来回摆动怎么压制？→ **Momentum** 与 **Nesterov**（前瞻测梯度）。
  3. 频繁更新与稀疏出现特征怎么分配步长？→ **Adagrad**（累计梯度平方和）→ 暴露后期步长衰减归零痛点 → **RMSprop / Adadelta**（指数滑动平均遗忘旧历史）。
  4. 方向平滑 + 自适应步长合一 → **Adam**（重访 $1-\beta^t$ 偏差修正）→ 暴露 L2 正则混入梯度被二阶矩缩放的耦合问题 → **AdamW** 解耦权重衰减。
  5. **学习率调度器（LR Scheduler）**：Warmup、StepLR、CosineAnnealingLR、OneCycleLR，重点辨析**按 step 调用 vs 按 epoch 调用**的错位坑。
  6. **选读支线 · Muon 与优化器选型地图**：用简洁几何直觉说明 2D 权重矩阵正交化更新的动机（及偏置向量为何不适用），给出任务选型对照表。
- **对应原课**：`Ch4.1`–`Ch4.10`。
- **留给下篇的问题**：优化器稳了，但训练集损失继续下降时验证集损失反而掉头上升，且深层网络激活分布漂移、换一批样本预测就抖动。

#### 12. `P3_04 过拟合、Dropout 与视觉归一化：BN、IN、GN 的统计轴与模式切换.md`
- **承接上篇**：训练与验证曲线出现分叉（过拟合），同时深层卷积通道尺度漂移、受批次影响。
- **本篇目标**：掌握过拟合曲线诊断、`Dropout` 期望缩放、以及视觉三大归一化（BN/IN/GN）的统计轴与 `train/eval` 模式陷阱。
- **小问题拆解**：
  1. 从训练/验证损失曲线区分欠拟合与过拟合，先排除数据泄漏再加正则。
  2. **Dropout**：随机丢弃概率 $p$ 后为何训练期必须除以 $1-p$（Inverted Dropout 保持期望不变）？评估期为何必须关闭？
  3. **BatchNorm**：跨 `(B, H, W)` 算每通道统计量，并通过 `Buffer` 维护 `running_mean`/`running_var`（直连 `P2_03`）；实测复现“只写 `no_grad()` 忘写 `eval()` 导致验证污染统计量与单图 `B=1` 崩溃”。
  4. 小批次（`B=1,2`）或风格迁移不能依赖跨样本批统计怎么办？→ 改变统计轴自然导出 **InstanceNorm**（单图单通道 `(H, W)`）与 **GroupNorm**（通道分 $G$ 组 `(C//G, H, W)`）。
- **对应原课**：`Ch6.1`, `Ch6.2`, `Ch6.3`, `Ch6.5`, `Ch6.6`（`Ch6.4/6.7/6.8` 留至项目四序列归一化场景按需引出并收束）。
- **留给下篇的问题**：单图视觉任务已闭环。但如果输入变成**长度不固定的序列**（如一段长短不一的投篮事件记录），且需要按全局上下文动态检索位置并输出另一段序列，固定局部卷积窗口与固定权重都不够用。

---

### 模块六 · `06_项目四_序列转换与Transformer/`（3 篇）

> **项目开场 Demo（投篮事件流转换：定长汇总丢掉细节）**：
> ```python
> events = ["2pt", "miss", "3pt", "2pt", "3pt"]
> # 若强行把整段序列压成一个固定标量（总得分），无法再回答“第 2 次命中是几分球”
> total_score = sum({"2pt": 2, "3pt": 3, "miss": 0}[e] for e in events)
> hits_only = [e for e in events if e != "miss"]
> print("compressed total:", total_score, "| target hit sequence:", hits_only)
> ```

#### 13. `P4_01 从定长压缩瓶颈到注意力机制：Bahdanau、Cross 与 Self-Attention.md`
- **承接上篇**：进入纯序列转换任务——**投篮事件流转换**（输入不定长事件序列，输出过滤/汇总/重排后的目标序列；CPU 几十秒即可训通且注意力权重肉眼可核对）。
- **本篇目标**：从“把变长序列压成定长向量必然丢信息”出发，第一性原理推导出 Bahdanau 动态加权、Q/K/V 缩放点积、Cross-Attention 与 Self-Attention。
- **小问题拆解**：
  1. 整段序列压成单个定长向量为何导致不同输出位置读到相同内容？→ 引出随查询变化的加权检索（Bahdanau Attention 思想）。
  2. 把输入拆成 Query（查询需求）、Key（位置标签）、Value（携带内容）三个投影，为什么点积后必须除以 $\sqrt{d_k}$？（用代码实测高维点积方差放大导致 Softmax 饱和与梯度趋零，回扣 `P1_04` 点积尺度）。
  3. 明确区分 **Cross-Attention**（`Q` 来自目标序列、`K/V` 来自源序列，分数矩阵 `(T_tgt, T_src)`）与 **Self-Attention**（`Q/K/V` 同源，序列内部任意两位置一步直连）。
- **对应原课**：`Ch9.1`, `Ch9.2`, `Ch9.3`。
- **留给下篇的问题**：单组注意力视角单一；自注意力天生不区分词序（置换等变）；堆叠多层深层序列块时，变长序列的激活尺度漂移又不能用 `BatchNorm`。

#### 14. `P4_02 多头视图变换、位置编码与序列归一化：LayerNorm、RMSNorm 统一视角.md`
- **承接上篇**：单头视角单一、无位置顺序感知、多层堆叠面临变长序列归一化难题。
- **本篇目标**：手写 Multi-Head Attention 并透视 Stride 视图变换，引入位置编码，按需导出 `LayerNorm`/`RMSNorm` 并完成**五种归一化统一视角**，组装 Transformer Encoder。
- **小问题拆解**：
  1. **Multi-Head Attention**：将总维 `D` 拆为 `H` 头每头 `d_k = D // H`，逐行实测 `view(B,T,H,d_k) -> transpose(1,2) -> matmul -> transpose(1,2) -> contiguous() -> view(B,T,D)`（回扣 `P1_04` 非连续 `view` 报错）。
  2. **位置编码（Positional Encoding）**：实测无位置编码、无掩码自注意力交换两词后输出仅同步对调 → 引入正弦位置编码与可学习位置嵌入。
  3. **序列归一化与五种归一化大统一**：变长序列（含 Padding）为何不适用跨样本 `BatchNorm`？→ 引出沿最后特征维 `D` 独立归一化的 **LayerNorm**，及省略减均值、只按均方根缩放的 **RMSNorm**；至此用一张“统计轴总表”彻底统一 `BN / LN / IN / GN / RMSNorm`（收束 `Ch6.8`）。
  4. **残差连接与 FFN**：解释 $x + \text{SubLayer}(x)$ 的梯度高速路与维度一致约束，组装 Pre-Norm Transformer Encoder Block。
- **对应原课**：`Ch9.4`, `Ch9.5`, `Ch9.6`, `Ch6.4`, `Ch6.7`, `Ch6.8`, `Ch6.9`。
- **留给下篇的问题**：Encoder 编码好了源序列，解码器逐位生成目标序列时，怎么同时做到“训练并行”与“绝不偷看未来答案”？

#### 15. `P4_03 因果掩码、Encoder-Decoder 与 Transformer 三大架构.md`
- **承接上篇**：目标序列生成需要训练并行、防未来泄漏并跨序列读取源表示。
- **本篇目标**：掌握 Causal Mask 与完整 Encoder-Decoder 组装，在本地 CPU 实训投篮事件序列转换并核对注意力权重，厘清三大 Transformer 架构与 Hugging Face API。
- **小问题拆解**：
  1. **Causal Mask**：上三角填 `-inf` 经 Softmax 精确变 `0`；用“改动第 4 个位置，验证第 2 个位置输出逐位相等”的测试实证零未来泄漏。
  2. **本地 CPU 实训 Encoder-Decoder**：加 `<BOS>` 错位构造输入与标签，组装 Masked Self-Attention + Cross-Attention + FFN，在本地 CPU 几十秒训通投篮事件序列转换并打印预测结果与交叉注意力权重核对。
  3. **三大架构与库接口**：分清 Encoder-only（理解/分类）、Encoder-Decoder（序列转换）、Decoder-only（自回归续写），对照 Hugging Face `transformers` 模型结构与输出字段。
- **对应原课**：`Ch9.7`, `Ch9.8`, `Ch9.10`, `Ch9.11`, `Ch9.12`（`9.9 KV Cache` 留至项目六重复计算痛点引入）。
- **留给下篇的问题**：如果没有源序列、只给一段开头要求不断续写下去，应该保留解码器的哪一部分，又如何把自然语言文字变成模型能吃的编号？

---

### 模块七 · `07_项目五_MiniGPT与文本生成/`（2 篇）

> **项目开场 Demo（二元计数表看不到更长上下文）**：
> ```python
> counts = {}
> for line in ("134", "235"):
>     for left, right in zip(line, line[1:]):
>         choices = counts.setdefault(left, {})
>         choices[right] = choices.get(right, 0) + 1
> for prefix in ("13", "23"):
>     print(prefix, counts[prefix[-1]])
> ```

#### 16. `P5_01 Next-Token Prediction、分词与权重绑定：从解码器组装 MiniGPT.md`
- **承接上篇**：移除项目四 Encoder 与 Cross-Attention，仅保留因果自注意力块，进入纯自回归语言建模。
- **本篇目标**：从二元计数表失效出发，把文本生成还原为错位一位的逐位置分类，掌握字符/BPE 分词与 Weight Tying，组装完整 `MiniGPT`。
- **小问题拆解**：
  1. 计数表为何区分不了 `"13"` 和 `"23"`、且遇到未见前缀查无此项？→ 用上下文窗口内的神经网络共享表示。
  2. **Next-Token Prediction**：文本 `ABCD` 拆成输入 `ABC` 与目标 `BCD`，本质是把 `P2_01` 的交叉熵分类损失同时算在每个位置上。
  3. **分词（Tokenizer & BPE）**：字符词表序列太长 vs 词级词表爆炸与 OOV → 手算并运行一轮 **BPE** 高频相邻对合并，对比压缩前后序列长度。
  4. **MiniGPT 与 Weight Tying**：连接 `Token Emb + Pos Emb → N × Causal Block → Final Norm → LM Head`，验证输入嵌入与输出头共享同一 `Storage` 后参数量真实减少。
- **对应原课**：`Ch11.1`, `Ch11.2`, `Ch11.3`, `Ch11.4`。
- **留给下篇的问题**：结构拼好了，怎样避免训练/验证切分泄漏？拿到概率分布后，为什么贪心挑最大值容易陷入死循环重复？

#### 17. `P5_02 训练 MiniGPT、采样解码与 GPT-2 架构对照.md`
- **承接上篇**：需要完成 MiniGPT 的防泄漏训练、多样化采样解码与真实 GPT-2 差异对照。
- **本篇目标**：在本地 CPU 小语料上训通 MiniGPT，定量对比 Temperature/Top-k/Top-p 采样，厘清与真实 GPT-2 差异，固化贪心基准交给项目六，并完成第二次阶段动手检验。
- **小问题拆解**：
  1. **防泄漏切分与本地小语料训练**：先按原文切分再滑动采窗（避免重叠片段跨训练/验证泄漏），在本地 CPU 训通小型 MiniGPT（注明 TinyStories 完整预训练需迁移 Colab GPU）。
  2. **解码采样策略**：复现贪心解码重复退化；在同一 logits 上定量对比 **Temperature**、**Top-k**、**Top-p（Nucleus）** 对分布与输出的影响。
  3. **MiniGPT vs 真实 GPT-2**：对比层数/头数/维度、BPE 50257 词表、训练语料规模与权重来源，保存一份关闭随机性、采用贪心解码的逐步生成基准与 logits 记录交给项目六。
  4. **【阶段动手检验二】**（全课第 2/2 次短小独立动手，约 20–30 分钟）：不看正文，独立写出 `CausalSelfAttention` 前向或融合 Temperature + Top-k + Top-p 的 `sample_next_token` 函数，用给定断言验证零未来泄漏与合法概率分布（附折叠参考实现）。
- **对应原课**：`Ch11.5`, `Ch11.6`, `Ch11.7`, `Ch11.8`。
- **留给下篇的问题**：给项目五的生成循环加一个位置计数器，会发现每生成一个新词都在把整段前缀重算一遍；模型扩大后，显存爆仓和多请求排队问题随之出现。

---

### 模块八 · `08_项目六_大模型训练与推理工程/`（3 篇）

> **项目开场 Demo（暴露重复前缀计算）**：
> ```python
> prefix = "13"
> positions = 0
> for token in "456":
>     positions += len(prefix)
>     print(prefix, len(prefix))
>     prefix += token
> print("total positions computed:", positions)
> ```

#### 18. `P6_01 KV Cache、显存账本与 FlashAttention 分块在线 Softmax.md`
- **承接上篇**：不改变模型数学预测，先消除自回归重复前缀计算与 Attention $O(T^2)$ 访存瓶颈。
- **本篇目标**：本地 CPU 实测手写 `KV Cache` 与全量重算对齐 `< 1e-6`，掌握训练/推理显存账本与 Roofline，手写分块 Online Softmax 与标准 Attention 对齐 `< 1e-12`，看懂 SDPA 与 Profiler。
- **小问题拆解**：
  1. **KV Cache（`Ch9.9` 在此处落地）**：生成 3 步重算 `2+3+4=9` 个位置 → 缓存历史 `K, V` 后只算新 Token 的 `q, k, v` 并追加（`2+1+1=4`）；本地 CPU 实测有/无 Cache 每步 logits 最大误差 `< 1e-6`（明确指出缓存省计算但占显存，不能把 `9/4` 直接当真实加速比）。
  2. **显存账本与 Roofline**：逐项拆解 7B 混精 + AdamW 的 **$16\Psi$ 静态显存**（BF16 参数 $2\Psi$ + 梯度 $2\Psi$ + FP32 主权重 $4\Psi$ + AdamW $m/v$ $8\Psi$）与动态激活/KV 显存；用算术强度（FLOPs/Bytes）解释为何标准 Attention 读写 $T \times T$ 矩阵落入 **IO-Bound**。
  3. **FlashAttention 第一性原理（分块 Online Softmax）**：演示天真分块各自 Softmax 拼接为何算错，推导跟踪块最大值 `m` 与修正分母 `l` 的 Online Softmax 公式；本地 CPU 手写分块前向并与标准 Attention 对齐 `< 1e-12`；对照 `F.scaled_dot_product_attention`（SDPA）与 `torch.profiler`（明确实际后端走哪条内核需看硬件与执行记录）。
- **对应原课**：`Ch9.9`, `Ch10.1`, `Ch10.2`, `Ch12.1`, `Ch12.2`, `Ch12.3`, `Ch12.7`。
- **留给下篇的问题**：单步 Attention 优化后，训练百亿参数模型时单卡显存仍装不下权重、优化器状态与大批次激活。

#### 19. `P6_02 大模型训练省显存三件套与分布式并行原理.md`
- **承接上篇**：单卡训练大模型面临静态状态与动态激活双重显存上限。
- **本篇目标**：本地 CPU 实测验证梯度累积与激活检查点的数值等价性，从第一性原理掌握混合精度、Triton 块边界思维以及 DDP/ZeRO/FSDP 切分逻辑。
- **小问题拆解**：
  1. **混合精度（Mixed Precision）**：对比 FP32、FP16（最大有限值 65504、易下溢需 Loss Scaling）与 BF16 位宽布局，解释 FP32 主权重副本的作用。
  2. **梯度累积（本地 CPU 实测）**：显存只装得下微批次 `B/K`，反向前把 loss 除以 `K` 再累积 `K` 步更新一次，实测更新后权重与单次大 Batch `B` 精确对齐。
  3. **激活检查点（本地 CPU 实测）**：回扣 `P2_02` 的 `_cache_x`——前向丢弃中间激活、反向局部重跑前向；用 `torch.utils.checkpoint` 实测梯度与正常前向完全一致，量化“重算时间换激活显存”。
  4. **Triton 核函数直觉与分布式并行（DDP / ZeRO / FSDP）**：用一维分块索引与越界掩码（长度 10、块宽 4 屏蔽 10、11）建立 Triton 直觉；用账本算清 DDP → ZeRO-1/2/3 与 FSDP 如何分摊 $16\Psi$，以及分片 Checkpoint 恢复原则（明确标注 Triton 编译执行与多卡通信需 CUDA 实测）。
- **对应原课**：`Ch12.4`, `Ch12.5`, `Ch12.6`, `Ch12.8`, `Ch12.9`, `Ch12.10`, `Ch12.11`。
- **留给下篇的问题**：模型训完并上线后，成百上千个长短不一的用户请求同时到来，简单静态批处理为什么既浪费算力又把 KV 显存切碎？

#### 20. `P6_03 推理引擎调度、PagedAttention 与 vLLM 原理.md`
- **承接上篇**：单请求优化无法解决多请求并发排队与 KV 缓存碎片。
- **本篇目标**：分清 Prefill 与 Decode 两阶段不同瓶颈，在本地 CPU 实现最小连续批处理与分页 KV 调度模拟器，看懂 vLLM 架构与评估边界。
- **小问题拆解**：
  1. **Prefill vs Decode 两阶段分裂**：首字计算密集（TTFT 指标）vs 逐字访存密集（TPOT 指标）；静态批处理如何因长短不一浪费算力。
  2. **连续批处理（Continuous Batching）与分页 KV（PagedAttention）**：借鉴虚拟内存页表把 KV 显存切成固定物理块按需分配、完成即释放；在本地 CPU 编写轻量调度模拟器，真实打印 3 条长短不一请求在每轮 token 预算下的入队、Prefill/Decode 执行、分页占用与释放轨迹。
  3. **对照 vLLM 架构与实测边界**：梳理请求队列、调度器、Block Manager、模型执行器与 vLLM 离线/在线接口；明确推理评估必须固定输入/输出长度、精度、设备并分别报告 TTFT、TPOT、吞吐与峰值显存（明确标注 CPU 模拟仅验证调度逻辑，不代表实机 GPU 加速比）。
- **对应原课**：`Ch16.1`, `Ch18.1`。
- **留给结课作业的问题**：六个示范项目全部完成，接下来离开分步引导，独立完成一次端到端项目。

---

### 模块九 · `09_结课大作业/`（1 篇）

#### 21. `F01 结课大作业：让投篮机预测下一次命中.md`
- **定位**：全课唯一一次开放式综合大作业，呼应开篇投篮机。
- **题面设计**：
  - 提供一段可在本地 CPU 运行的模拟场次数据生成脚本（每行一场 `0/1` 命中序列，含可学习的短程连击/疲劳规律 + 噪声，另附纯随机对照序列）。
  - **只给目标、输入输出约定、简单统计基线与 4 条验收标准**（按整场划分防泄漏、严禁偷看未来、保存后恢复并核对下一步、结合证据分析至少 1 个失败样本），**不提供模型骨架与逐步填空**；允许自由选用滑动窗口 MLP、1D CNN 或因果自注意力。
  - 文末以折叠块附多种可行架构与排查思路，供独立尝试后对照。

---

## 附录一：原课 `zh` 全章与 21 篇精确映射总表

（全部 10 章、所有小节 100% 映射，正式开工时同步生成独立速查页 `98 原课索引与实验出处.md`。）

| 原课 `zh` 章节 | 原课小节 | 对应新版篇目 |
| :--- | :--- | :--- |
| **Ch1 深度学习简介** | `1.1`–`1.2` | `P1_01` |
| | `1.3`–`1.6` | `P1_02`（含 `1.5` 高维鞍点；`1.6` 练习拆入 `P1_01`–`P1_03`） |
| **Ch2 PyTorch 入门** | 补充 `Ch2.0`（Storage/Stride/广播/原地/Dispatcher） | `P1_04` |
| | `2.1`–`2.2`（自动微分与梯度模式） | `P1_03`（标量 `Value` + 动态图 + 模式）+ `P1_04`（张量 `MiniTensor`） |
| | `2.3`–`2.4`（DataLoader 与 `nn.Module`） | `P2_03` |
| | `2.5`–`2.8`（优化器、训练循环、Checkpoint、练习） | `P2_04` |
| **Ch3 多层感知机** | `3.1`–`3.3`（线性坍缩、激活、SoftmaxCrossEntropy） | `P2_01` |
| | `3.4`–`3.7`（线性层反传、NumPy MLP、MNIST 训练、梯度检查） | `P2_02`（`3.4` 矩阵前导在 `P1_04`） |
| | `3.8`–`3.9`（PyTorch 重写对齐与练习） | `P2_04` |
| **Ch4 优化算法** | `4.1`–`4.10`（GD/SGD → Momentum → Adagrad → RMSprop → Adam → AdamW → Muon → 调度器） | `P3_03` |
| **Ch5 卷积神经网络** | `5.1`–`5.3`（卷积动机、尺寸与通道、手写 `Conv2d`） | `P3_01` |
| | `5.4`–`5.7`（池化、简单 CNN、LeNet、练习） | `P3_02` |
| **Ch6 正则化与归一化** | `6.1`–`6.3`, `6.5`–`6.6`（过拟合、Dropout、BN、IN、GN） | `P3_04` |
| | `6.4`, `6.7`–`6.9`（LN、RMSNorm、五种归一化统一视角、练习） | `P4_02` |
| **Ch9 Attention 与 Transformer** | `9.1`–`9.3`（Bahdanau、Cross、Self-Attention） | `P4_01` |
| | `9.4`–`9.6`（Multi-Head、位置编码、Encoder） | `P4_02` |
| | `9.7`–`9.8`, `9.10`–`9.12`（Decoder、Encoder-Decoder、三大架构、HF API、练习） | `P4_03` |
| | `9.9`（KV Cache） | `P6_01` |
| **Ch10 高效 Attention** | `10.1`–`10.2`（IO-Bound、FlashAttention v1） | `P6_01` |
| **Ch11 从零实现 GPT** | `11.1`–`11.4`（Next-Token、MiniGPT、Tokenizer/BPE、Weight Tying） | `P5_01` |
| | `11.5`–`11.8`（训练、采样、GPT-2 对照、练习） | `P5_02` |
| **Ch12 LLM 训练工程** | `12.1`–`12.3`, `12.7`（显存账本、Roofline、Profiling、SDPA） | `P6_01` |
| | `12.4`–`12.6`, `12.8`–`12.11`（混精、梯度累积、重计算、Triton、DDP/ZeRO/FSDP、分片续训、练习） | `P6_02` |
| **Ch16 & Ch18 推理系统** | `16.1`, `18.1`（Inference Engine、vLLM） | `P6_03` |

---

## 附录二：融合写法样章示范

### 样章 1（`P1_01` 节选 · 纯线性起步 + 克制微提问）

你之前给投篮机写过 `Method` 类。为了先看清“倍率和偏置如何一起决定输出”，这里暂时拿掉“低于 0 按 0 算”的截断规则（到项目二讲激活函数时再请它回来）。

```python
class Method:
    def __init__(self, time=2.0, bias=-2.0):
        self.time = time
        self.bias = bias

    def __call__(self, x):
        return x * self.time + self.bias

    def change(self, step, d_time, d_bias):
        self.time -= step * d_time
        self.bias -= step * d_bias

m = Method()
print(m(4))
```

```text
6.0
```

只看这行代码，无法判断 `6.0` 是对是错。如果规则由人规定为“命中数乘 2 减 2”，程序算得没错；但如果我们接手了一台规则丢失的旧机器，历史记录写着“命中 4 次得 8 分”，当前输出就比记录低了 `2.0` 分。前者叫**预测值**，后者叫**目标值**。

> [!question]- 思考 · 知道输入 `4` 对应目标 `8` 后，能唯一确定旧规则吗？
> 不能。规则 A `(time=2, bias=0)` 与规则 B `(time=2.5, bias=-2)` 在输入 `4` 时都算出 `8`。再补一条记录“命中 2 次得 4 分”：规则 A 算出 `4`，规则 B 算出 `3`，第二条记录就能排除规则 B。

---

### 样章 2（`P2_03` 节选 · MicroTorch 手写内核再对照 PyTorch）

裸张量循环里手动切 `range(0, len(X), batch_size)` 很容易漏掉尾批或把输入和标签打乱错位。把“按编号取一条样本”和“每轮洗牌、按批切片、堆成张量”拆成两个类，30 行纯 Python 就能写出最小 `MiniDataLoader`：

```python
import numpy as np

class MiniDataLoader:
    def __init__(self, X, y, batch_size=2, shuffle=False, drop_last=False, seed=42):
        self.X, self.y = np.asarray(X), np.asarray(y)
        self.batch_size, self.shuffle, self.drop_last, self.seed = batch_size, shuffle, drop_last, seed
        self._epoch = 0

    def __iter__(self):
        idx = np.arange(len(self.X))
        if self.shuffle:
            np.random.default_rng(self.seed + self._epoch).shuffle(idx)
            self._epoch += 1
        for start in range(0, len(idx), self.batch_size):
            b = idx[start : start + self.batch_size]
            if self.drop_last and len(b) < self.batch_size:
                continue
            yield self.X[b], self.y[b]

loader = MiniDataLoader([10, 20, 30, 40, 50], [0, 1, 0, 1, 0], batch_size=2, shuffle=False)
print([(xb.tolist(), yb.tolist()) for xb, yb in loader])
```

```text
[([10, 20], [0, 1]), ([30, 40], [0, 1]), ([50], [0])]
```

这里只打乱同一份下标数组 `idx`，输入与标签永远保持配对；用 `yield` 每次只吐出当前一批，不把全部批次同时塞进内存。换成 PyTorch 的 `TensorDataset` 与 `DataLoader` 后，底层的配对、洗牌、丢尾与惰性产出正是这一套逻辑，额外补齐了多进程预取与锁页内存传输。

---

## 附录三：编写、数值核验与发布 SOP（继承原版精华）

### 1. 向六大经典教程吸收的具体做法

| 经典来源 | 解决的学习困难 | 在本库中的具体落点 |
| :--- | :--- | :--- |
| **PyTorch · Learn the Basics** | 同一任务贯通全流程，读者随时知道身处哪一环 | 学习地图与每篇开篇问题表标清前后衔接 |
| **PyTorch · Learning PyTorch with Examples** | 固定拟合任务、逐层替换工具，前后对照 | 项目一/二固定同批输入与初值，依次对比手算、NumPy、MicroTorch 与 PyTorch |
| **Karpathy · `micrograd` / Zero to Hero** | 从极简标量引擎到复杂模型，痛点驱动迭代 | `P1_03` 先手写标量 `Value` 复现菱形图错算再推拓扑逆序；`P5` 从计数表走到 MiniGPT |
| **Jeremy Howard · What is torch.nn really?** | 裸写痛点逐层重构出框架抽象 | `P2_02` 先写裸张量训练循环，`P2_03`–`P2_04` 逐项手写 MicroTorch 并替换为 PyTorch |
| **Edward Z. Yang · PyTorch Internals** | 透视物理内存、步幅与算子分发 | `P1_04` 讲透 `Storage`/`Stride`/`contiguous`/`_version` 与 `device`/`dtype`/Dispatcher |
| **李沐 · 《动手学深度学习》(D2L)** | 数学推导 + 从零实现 + 框架实现三轨互证 | 线性层、交叉熵、卷积、注意力、Online Softmax 均配可手算小例 + 从零实现 + PyTorch 对照 |

### 2. 单篇讲义统一结构与语言纪律
1. **五步结构**：① 承接上篇遗留瓶颈与本篇问题拆解表 → ② 第一性原理推导（每个新符号首次出现即标含义与形状，至少手算一例）→ ③ 最小可运行手搓验证（`MicroTorch` / 纯张量）→ ④ 对照 PyTorch 真实机制与 `zh` 原课对应节 → ⑤ 轻量当场思考题（原生 `> [!question]-` / `> [!success]-` 折叠，禁用 HTML `<details>`）+ 本篇收束与下文衔接。
2. **语言纪律**：禁用“恭喜你”“像魔术一样”“神器”“保命”“秒杀”“彻底破除黑盒感”等营销鸡汤词；减少感叹号；句子主语落到具体对象（“损失函数”“优化器”“这一行代码”），禁止含糊的“它会自动处理”。

### 3. 作者数值核验 5 条铁律
- **固定输入与共享数组**：跨 NumPy / MicroTorch / PyTorch 对齐时共享同一份初始数组，不依赖相同随机种子生成相同权重。
- **固定计算条件**：明确记录 `dtype`、`device`、`train/eval`、损失归约（`mean`/`sum`）、`lr`、梯度清零状态；精确数值对齐统一用 CPU + `float64`。
- **统一权重布局**：明确区分 `X @ W.T + b`（`W` 为 `(D_out, D_in)`）与 `X @ W + b`（`W` 为 `(D_in, D_out)`）；拷贝权重与对比梯度时同步转置。
- **逐层排查顺序**：先核形状与输入，再核前向输出、标量损失、各层梯度、更新后参数与优化器状态。
- **代码 100% 独立实测**：所有 ` ```python ` 块必须含完整 `import`，在 `.venv\Scripts\python.exe` 下独立退出码 0 且输出与紧随 ` ```text ` 块逐字一致；局部示意代码统一放 ` ```text ` 块。

### 4. 目录发布结构与迁移保护
```text
Obsidian伴学知识库/
  00 总览与学习地图.md
  01 学习路径图谱.canvas
  01_Python底层逻辑补强/
  02_面向对象OOP零基础精讲/
  03_项目一_投篮机学会计分/          (P1_01 ~ P1_04)
  04_项目二_手写数字识别与训练系统/    (P2_01 ~ P2_04，含阶段检验一)
  05_项目三_卷积识别与训练诊断/        (P3_01 ~ P3_04)
  06_项目四_序列转换与Transformer/    (P4_01 ~ P4_03)
  07_项目五_MiniGPT与文本生成/        (P5_01 ~ P5_02，含阶段检验二)
  08_项目六_大模型训练与推理工程/      (P6_01 ~ P6_03)
  09_结课大作业/                      (F01)
  98 原课索引与实验出处.md
  99 术语与概念速查词典.md
  _归档_旧版第3至5单元/               (旧版 M01–D04 完整保留备查)
```

- **迁移保护**：不删除旧稿（归档至 `_归档_旧版第3至5单元/`），保留 `01`/`02` 正文仅更新 `P01`/`P03`/`O09` 的 6 处跨章链接，不修改原有 `.py` 源码与测试脚本。
- **发布前检查**：确认 21 篇 + 全局索引所有 `[[...]]` 双链有效、UTF-8 无 BOM、所有 ` ```python ` 块实测通过、所有硬件未实测结论均已诚实标注。
