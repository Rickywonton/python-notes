---
title: "P6_01 KV Cache、显存账本与 FlashAttention 分块在线 Softmax"
stage: 模块八 · 项目六：大模型训练与推理工程
tags: [KV Cache, 显存账本, Roofline, FlashAttention, Online Softmax, SDPA, Profiler]
prerequisites:
  - "[[P5_02 训练 MiniGPT、采样解码与 GPT-2 架构对照]]"
course_ref: zh/ch9.9, ch10.1-10.2, ch12.1-12.3, ch12.7
---

# P6_01 KV Cache、显存账本与 FlashAttention 分块在线 Softmax

> [!note] 大模型训练与推理工程 · 第 1 / 3 篇
> [[P5_02 训练 MiniGPT、采样解码与 GPT-2 架构对照]] ← [[00 总览与学习地图|学习地图]] → [[P6_02 大模型训练省显存三件套与分布式并行原理]]
> 配套索引：[[98 原课索引与实验出处]] ｜ [[99 术语与概念速查词典]]

> [!warning] 硬件边界声明
> 本机运行环境为纯 CPU（PyTorch `2.15.0+cpu`，`cuda: False`）。本篇所有**数值等价性验证**（KV Cache 对齐、Online Softmax 对齐、SDPA 对齐）均在本地 CPU 实测通过；凡涉及 GPU 显存峰值、真实吞吐加速比、HBM 带宽、Tensor Core 算力拐点与 CUDA FlashAttention 内核选择的内容，一律标注为**理论账本估算 / 公开规格参考 / 需 GPU 环境实测**。

## 承接上篇：生成循环里多算了哪些位置？

在 `P5_02` 中，我们用贪心解码让 MiniGPT 逐个生成新 token。现在给生成循环加一个位置计数器，观察前缀 `"13"` 连续生成 `"4"`, `"5"`, `"6"` 时，全量重算一共处理了多少个位置：

```python
prefix = "13"
positions_no_cache = 0
positions_with_cache = 0

for step, token in enumerate("456", start=1):
    # 无缓存：每步都把整段前缀重新送进模型
    positions_no_cache += len(prefix)
    # 有缓存：首步处理全部前缀，后续每步只处理刚生成的 1 个 token
    new_tokens = len(prefix) if step == 1 else 1
    positions_with_cache += new_tokens
    print(f"step {step} | prefix={prefix!r} | no_cache={len(prefix)} | with_cache={new_tokens}")
    prefix += token

print(f"total positions: no_cache={positions_no_cache}, with_cache={positions_with_cache}")
```

```text
step 1 | prefix='13' | no_cache=2 | with_cache=2
step 2 | prefix='134' | no_cache=3 | with_cache=1
step 3 | prefix='1345' | no_cache=4 | with_cache=1
total positions: no_cache=9, with_cache=4
```

短短 3 步解码，无缓存重算了 `2 + 3 + 4 = 9` 个位置，而真正新增的信息只有 `2 + 1 + 1 = 4` 个位置。当上下文长度为 `1000`、再生成 `100` 个 token 时，这种重复计算会按平方级放大。

### 本篇问题拆解表

| 要解决的问题 | 对应小节 | 本篇验收方式 |
| --- | --- | --- |
| 怎样不改变数学结果，消掉自回归生成里的重复前缀计算？ | 第 1 节：KV Cache | 本地 CPU 实测有/无 Cache 连续 4 步 logits 最大误差 `< 1e-6`，位置数从 `14` 降至 `5` |
| 训练 7B 模型静态显存到底去哪了？为什么标准 Attention 卡在访存？ | 第 2 节：显存账本与 Roofline | 精确拆解 $16\Psi$ 静态构成，计算不同序列长度的算术强度（理论估算） |
| 怎样在不写出 $T \times T$ 大矩阵的前提下精确算出 Softmax 注意力？ | 第 3 节：FlashAttention 分块 Online Softmax | 演示天真分块错误，手写分块前向并与标准 Attention 对齐 `< 1e-12` |
| 真实工程中怎样调用融合算子并观察实际后端？ | 第 4 节：SDPA 与 `torch.profiler` | CPU 实测 SDPA 数值对齐并打印 `torch.profiler` 算子耗时表 |

---

## 1　KV Cache：用显存换回重复计算（`Ch9.9`）

### 1.1 为什么只需要缓存 `K` 和 `V`，不缓存 `Q`？

回忆因果自注意力（Causal Self-Attention）的定义：第 $t$ 个位置的输出为

$$o_t = \sum_{j=1}^{t} \text{softmax}\!\left(\frac{q_t k_j^\top}{\sqrt{d_k}}\right) v_j$$

当序列末尾新增第 $t$ 个 token 时：

1. 历史位置 $j < t$ 的输入特征没有变化，经过线性投影得到的 $k_j$ 与 $v_j$ 与上一步完全相同；
2. 历史位置的输出 $o_1, \dots, o_{t-1}$ 已经计算完毕（因为因果掩码屏蔽了未来位置 $t$），无需再算，所以不需要保留历史 $q_1, \dots, q_{t-1}$；
3. 当前这一步只需要用**新 token** 算出 $(q_t, k_t, v_t)$，把 $(k_t, v_t)$ 追加到缓存末尾，再用 $q_t$ 去查询整条缓存里的 $K_{1:t}$ 和 $V_{1:t}$。

注意这里的掩码变化：首步（Prefill，处理完整前缀）仍需使用**上三角因果掩码**，防止前缀内部位置偷看后续；后续每步（Decode，每次只进来 1 个新 token），缓存里全都是过去和当前的 `K/V`，因此新 token 可以看到缓存里的**全部位置**，不需要再额外裁掉上三角。

### 1.2 本地 CPU 实测：直接复用 `P5_02` 的 `BaselineMiniGPT` 验证 KV Cache

下面原样复用 `P5_02` 的 `BaselineMiniGPT` 架构与随机种子（`torch.manual_seed(123)`，`vocab_size=12, d_model=16, n_heads=2, max_len=16`，含 `tok_emb`、`pos_emb`、`ln1`、`attn`、`ln_f` 与 Weight Tying），仅把注意力模块替换为支持缓存的 `CausalSelfAttentionWithCache` 并直接拷入同一套权重。从 `prompt = torch.tensor([[1, 3]])` 出发连续做 4 步贪心解码，对比「全量重算」与「KV Cache 追加」的输出序列、处理位置数与每一步 logits 最大绝对误差：

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(123)


class BaselineCausalAttn(nn.Module):
    def __init__(self, d_model=16, n_heads=2, max_len=16):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        mask = torch.tril(torch.ones(max_len, max_len, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, max_len, max_len))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        scores = scores.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
        out = (F.softmax(scores, dim=-1) @ v).transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(out)


class BaselineMiniGPT(nn.Module):
    def __init__(self, vocab_size=12, d_model=16, n_heads=2, max_len=16):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = BaselineCausalAttn(d_model, n_heads, max_len)
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T))
        x = x + self.attn(self.ln1(x))
        return self.lm_head(self.ln_f(x))


class CausalSelfAttentionWithCache(nn.Module):
    def __init__(self, d_model=16, n_heads=2):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, kv_cache=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        if kv_cache is not None:
            past_k, past_v = kv_cache
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        T_total = k.size(2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        if T > 1:
            mask = torch.ones(T, T_total, dtype=torch.bool, device=x.device).tril(diagonal=T_total - T)
            scores = scores.masked_fill(~mask, float("-inf"))
        out = (F.softmax(scores, dim=-1) @ v).transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(out), (k, v)


class CachedMiniGPT(nn.Module):
    def __init__(self, base: BaselineMiniGPT):
        super().__init__()
        self.tok_emb = base.tok_emb
        self.pos_emb = base.pos_emb
        self.ln1 = base.ln1
        self.ln_f = base.ln_f
        self.lm_head = base.lm_head
        d_model = base.tok_emb.embedding_dim
        self.attn = CausalSelfAttentionWithCache(d_model=d_model, n_heads=base.attn.n_heads)
        self.attn.qkv.weight.data.copy_(base.attn.qkv.weight.data)
        self.attn.proj.weight.data.copy_(base.attn.proj.weight.data)

    def forward(self, idx, kv_cache=None, start_pos=0):
        B, T = idx.shape
        pos = torch.arange(start_pos, start_pos + T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos).unsqueeze(0)
        h, new_cache = self.attn(self.ln1(x), kv_cache=kv_cache)
        x = x + h
        return self.lm_head(self.ln_f(x)), new_cache


base_model = BaselineMiniGPT().eval()
cached_model = CachedMiniGPT(base_model).eval()
prompt = torch.tensor([[1, 3]])

with torch.no_grad():
    # 方式 A：无缓存全量重算
    seq_full = prompt.clone()
    logits_full = []
    pos_full = 0
    for _ in range(4):
        pos_full += seq_full.size(1)
        step_logit = base_model(seq_full)[:, -1, :]
        logits_full.append(step_logit)
        next_tok = step_logit.argmax(dim=-1, keepdim=True)
        seq_full = torch.cat([seq_full, next_tok], dim=1)

    # 方式 B：KV Cache 增量解码（Prefill + 3 步 Decode）
    seq_cache = prompt.clone()
    logits_cache = []
    pos_cache = prompt.size(1)
    out, cache = cached_model(prompt, kv_cache=None, start_pos=0)
    step_logit = out[:, -1, :]
    logits_cache.append(step_logit)
    next_tok = step_logit.argmax(dim=-1, keepdim=True)
    seq_cache = torch.cat([seq_cache, next_tok], dim=1)

    for _ in range(3):
        start_pos = cache[0].size(2)
        pos_cache += next_tok.size(1)
        out, cache = cached_model(next_tok, kv_cache=cache, start_pos=start_pos)
        step_logit = out[:, -1, :]
        logits_cache.append(step_logit)
        next_tok = step_logit.argmax(dim=-1, keepdim=True)
        seq_cache = torch.cat([seq_cache, next_tok], dim=1)

max_err = max((a - b).abs().max().item() for a, b in zip(logits_full, logits_cache))
print("full tokens :", seq_full[0].tolist())
print("cache tokens:", seq_cache[0].tolist())
print(f"processed positions: full={pos_full}, cache={pos_cache}")
print(f"max abs error across 4 steps: {max_err:.3e}")
print("pass (< 1e-6):", max_err < 1e-6)
```

```text
full tokens : [1, 3, 4, 4, 4, 9]
cache tokens: [1, 3, 4, 4, 4, 9]
processed positions: full=14, cache=5
max abs error across 4 steps: 3.166e-08
pass (< 1e-6): True
```

> [!question]- 思考 · 为什么最后生成的第 4 个 token（`9`）不需要再送回模型前向计算？
> 因为本轮的目标是生成 4 个新 token（得到 `[1, 3, 4, 4, 4, 9]`）。第 4 个 token `9` 已经由上一步输入 `4` 时的前向输出采样得到；只要不继续生成第 5 个 token，就不需要再把 `9` 送进模型算它的 `K/V` 和下一步 logits。

> [!tip] 随堂动手 · 先预测 → 改一行代码 → 看输出 → 解释原因
> 1. **先预测**：把上面 Decode 循环里的 `out, cache = cached_model(next_tok, kv_cache=cache, start_pos=start_pos)` 改成 `start_pos=0`，logits 最大误差还会小于 `1e-6` 吗？
> 2. **改一行代码**：仅把该行的 `start_pos=start_pos` 改成 `start_pos=0`（只观察第 2 步误差，或在循环里直接运行）。
> 3. **看输出**：第 2 步的最大绝对误差立刻从 `~3.17e-8` 飙升到 **`5.543e-02`**。
> 4. **解释原因**：新 token 本该加上第 `2` 号位置（`pos_emb[2]`）的位置嵌入，传成 `start_pos=0` 后被错误叠加了第 `0` 号位置嵌入，后续 `q/k/v` 投影与注意力分布全部错位。

### 1.3 KV Cache 的代价：显存占多少？能把 `14/5` 当加速比吗？

缓存省掉了历史 token 的 QKV 投影、前馈网络（FFN）和重复的注意力分数计算，但每一层都要在显存里常驻历史 `K` 和 `V`：

$$\text{KV Bytes} = 2 \times L \times B \times T \times n_{\text{kv}} \times d_k \times b_{\text{elem}}$$

其中系数 `2` 代表 `K` 和 `V` 两份张量，$L$ 是层数，$B$ 是批大小，$T$ 是序列总长度，$n_{\text{kv}}$ 是 KV 头数，$d_k$ 是每头维度，$b_{\text{elem}}$ 是单元素字节数（BF16/FP16 为 2 字节）。

> [!warning] 不要把 `14 / 5 = 2.8x` 直接当作真实加速比
> `2 + 3 + 4 + 5 = 14` vs `2 + 1 + 1 + 1 = 5` 只衡量**算子处理的 token 位置总数**。实际耗时还取决于：缓存的分配与读写带宽、每步仅处理 1 个 token 时硬件计算单元是否吃满、以及多请求并发时的显存碎片。真实加速比必须在目标 GPU 上固定精度和长度实测。

> [!question]- 思考 · 为什么现代大模型（如 Llama 3）常用 GQA（分组查询注意力）而不是标准 MHA？
> 从 KV Cache 公式可以直接看出：$\text{KV Bytes}$ 与 $n_{\text{kv}}$ 成正比。标准 MHA 里 $n_{\text{kv}} = n_q$（例如 32 个 KV 头）；GQA 让多个 Q 头共享同一组 KV 头（例如 $n_{\text{kv}} = 8$），直接把推理时 KV Cache 显存占用和解码期访存量砍到原来的 `1/4`。

---

## 2　显存账本与 Roofline 模型（`Ch12.1–12.3`）

### 2.1 静态显存账本：7B 混合精度 + AdamW 为什么需要 $16\Psi$？

设模型参数总量为 $\Psi$。使用**混合精度（BF16 前反向）+ AdamW 优化器**训练时，每 1 个参数在静态显存中占据 **16 字节**（记为 $16\Psi$ 字节）：

| 静态组成 | 数据类型 | 每参数字节数 | 7B（$7\times 10^9$）十进制 GB | 7B 二进制 GiB |
| --- | --- | :---: | :---: | :---: |
| 模型参数（Weights） | BF16 | $2$ | 14.0 GB | 13.0 GiB |
| 参数梯度（Gradients） | BF16 | $2$ | 14.0 GB | 13.0 GiB |
| 主权重副本（Master Weights） | FP32 | $4$ | 28.0 GB | 26.1 GiB |
| AdamW 一阶矩 `m` | FP32 | $4$ | 28.0 GB | 26.1 GiB |
| AdamW 二阶矩 `v` | FP32 | $4$ | 28.0 GB | 26.1 GiB |
| **静态总计** | — | **$16$** | **112.0 GB** | **104.3 GiB** |

注意这里还没算上**动态显存**：
- **训练期动态显存**：前向传播保存的中间激活值（Activations，如 `P2_02` 的 `_cache_x`、注意力概率矩阵等），随批大小 $B$、序列长度 $T$ 和层数 $L$ 增长；
- **推理期动态显存**：不需要梯度、主权重和优化器状态，但需要保存 **KV Cache**（以及少量临时激活缓冲区）。

下面用 Python 精确算一遍 7B 模型（按典型的 `L=32, H=32, d_k=128` 估算）的训练静态账本与推理 KV Cache 账本：

```python
psi = 7_000_000_000  # 7B 参数（理论账本估算）
GB = 10**9
GiB = 1024**3

items = [
    ("Weights (BF16)", 2 * psi),
    ("Gradients (BF16)", 2 * psi),
    ("Master Weights (FP32)", 4 * psi),
    ("AdamW m (FP32)", 4 * psi),
    ("AdamW v (FP32)", 4 * psi),
]

total = 0
print("=== 7B 混合精度 + AdamW 静态显存账本（理论估算） ===")
for name, nbytes in items:
    total += nbytes
    print(f"{name:<24}: {nbytes / GB:6.1f} GB ({nbytes / GiB:6.1f} GiB)")
print(f"{'Total (16 * Psi)':<24}: {total / GB:6.1f} GB ({total / GiB:6.1f} GiB)")

# 典型 7B 推理 KV Cache 理论占用（MHA: L=32, n_kv=32, d_k=128, BF16=2 bytes）
L, n_kv, d_k, elem_bytes = 32, 32, 128, 2
print("\n=== 7B 推理 KV Cache（理论估算） ===")
for B, T in [(1, 2048), (1, 4096), (8, 4096)]:
    kv_bytes = 2 * L * B * T * n_kv * d_k * elem_bytes
    print(f"B={B}, T={T:<4}: {kv_bytes / GiB:5.2f} GiB")
```

```text
=== 7B 混合精度 + AdamW 静态显存账本（理论估算） ===
Weights (BF16)          :   14.0 GB (  13.0 GiB)
Gradients (BF16)        :   14.0 GB (  13.0 GiB)
Master Weights (FP32)   :   28.0 GB (  26.1 GiB)
AdamW m (FP32)          :   28.0 GB (  26.1 GiB)
AdamW v (FP32)          :   28.0 GB (  26.1 GiB)
Total (16 * Psi)        :  112.0 GB ( 104.3 GiB)

=== 7B 推理 KV Cache（理论估算） ===
B=1, T=2048:  1.00 GiB
B=1, T=4096:  2.00 GiB
B=8, T=4096: 16.00 GiB
```

光静态状态就已经需要 **104.3 GiB**，一张 80 GiB 的单卡连 7B 混合精度训练的静态参数都装不下。这就是下一篇（`P6_02`）必须引入分布式切分的原因。

### 2.2 Roofline 模型：为什么标准 Attention 是 IO-Bound？

一个算子在硬件上跑得慢，要么卡在算力不够（**Compute-Bound**，计算密集），要么卡在数据搬运太慢（**IO-Bound / Memory-Bound**，访存密集）。区分二者的核心指标是**算术强度（Arithmetic Intensity, AI）**：

$$\text{AI} = \frac{\text{总浮点运算量 (FLOPs)}}{\text{主存 HBM 读写总字节数 (Bytes)}}$$

硬件也有自己的**算术强度拐点（Ridge Point）**：$\text{Peak FLOPs} / \text{Peak HBM Bandwidth}$。算子的 AI **低于**硬件拐点，计算单元就会经常停下来等数据搬运，属于 IO-Bound。

看标准 Attention 单头（$Q, K, V \in \mathbb{R}^{T \times d_k}$）做了什么：
1. 计算 $S = Q K^\top / \sqrt{d_k}$：运算量约 $2 T^2 d_k$ FLOPs，写出 $S$（$T \times T$）到 HBM；
2. 计算 $P = \text{softmax}(S)$：逐元素运算量约 $5 T^2$ FLOPs，从 HBM 读回 $S$ 再写出 $P$（$T \times T$）；
3. 计算 $O = P V$：运算量约 $2 T^2 d_k$ FLOPs，从 HBM 读回 $P$ 和 $V$，写出 $O$。

当序列长度 $T$ 变大时，读写 $T \times T$ 中间矩阵带来的访存量随 $T^2$ 急剧膨胀。下面计算单个头的理论算术强度（假设 FP16/BF16，每元素 2 字节，单次读写）：

```python
d_k = 128
elem_bytes = 2
# 公开规格参考（非本机实测）：A100-80GB SXM 理论 BF16 拐点约 312 TFLOPS / 2.0 TB/s ≈ 156 FLOPs/Byte
# H100-80GB SXM 理论 BF16 拐点约 989 TFLOPS / 3.35 TB/s ≈ 295 FLOPs/Byte
print("Standard Attention 单头理论算术强度（FP16/BF16, d_k=128）:")
for T in (512, 2048, 4096):
    flops = 4 * T * T * d_k + 5 * T * T
    # 读写 Q, K, V, O 各 1 次 + 读写 S (写1读1) + 读写 P (写1读1)
    hbm_bytes = elem_bytes * (4 * T * d_k + 4 * T * T)
    ai = flops / hbm_bytes
    print(f"T={T:<4} | FLOPs={flops/1e9:6.3f} G | HBM={hbm_bytes/1e6:7.2f} MB | AI={ai:5.1f} FLOPs/Byte")

print("\n对比输入输出各读写一次的理想下界估算（不计分块重读，仅读写 Q/K/V/O）:")
for T in (512, 2048, 4096):
    flops = 4 * T * T * d_k + 5 * T * T
    hbm_bytes_flash = elem_bytes * (4 * T * d_k)
    ai_flash = flops / hbm_bytes_flash
    print(f"T={T:<4} | FLOPs={flops/1e9:6.3f} G | HBM={hbm_bytes_flash/1e6:7.2f} MB | AI={ai_flash:6.1f} FLOPs/Byte")
```

```text
Standard Attention 单头理论算术强度（FP16/BF16, d_k=128）:
T=512  | FLOPs= 0.136 G | HBM=   2.62 MB | AI= 51.7 FLOPs/Byte
T=2048 | FLOPs= 2.168 G | HBM=  35.65 MB | AI= 60.8 FLOPs/Byte
T=4096 | FLOPs= 8.674 G | HBM= 138.41 MB | AI= 62.7 FLOPs/Byte

对比输入输出各读写一次的理想下界估算（不计分块重读，仅读写 Q/K/V/O）:
T=512  | FLOPs= 0.136 G | HBM=   0.52 MB | AI= 258.5 FLOPs/Byte
T=2048 | FLOPs= 2.168 G | HBM=   2.10 MB | AI=1034.0 FLOPs/Byte
T=4096 | FLOPs= 8.674 G | HBM=   4.19 MB | AI=2068.0 FLOPs/Byte
```

上表揭示了 FlashAttention 的真正动机：**它并没有减少 FLOPs**，而是通过把 $S$ 和 $P$ 留在片上高速缓存（SRAM）里分块算完，消除了对 $T \times T$ 中间矩阵的 HBM 读写，从而显著提高算术强度（是否真正越过硬件拐点仍需结合具体硬件规格与实测判断）。

> [!note] 修正直觉：HBM IO 复杂度并不是严格的 $O(T d_k)$
> 上表 `4 * T * d_k` 只是**输入输出各读写一次的理想下界估算**。因为片上 SRAM 容量 $M$ 有限，FlashAttention 在分块计算时必须反复重读 $Q/K/V$ 的分块：按 FlashAttention 原论文 Theorem 2，当 $d \le M \le T d$ 时，实际 HBM IO 复杂度为 $\Theta\!\left(\frac{T^2 d^2}{M}\right)$。对固定的 $M$，它关于 $T$ 仍呈平方阶增长，但相比标准 Attention 的 $\Theta(T^2 + T d)$ 少了庞大的常数因子（且彻底避免了把 $T \times T$ 中间矩阵物化到 HBM）。

> [!question]- 思考 · 既然 FlashAttention 不减少 FLOPs，那它在算力很弱的纯 CPU 上跑会更快吗？
> 不一定会，甚至可能更慢。FlashAttention 的收益来自「省掉慢速 HBM 与高速 SRAM 之间的 $T \times T$ 搬运」。在纯 CPU 上没有 CUDA GPU 的分层 SRAM/Tensor Core 结构，用 Python/PyTorch 写分块循环反而会增加调度开销。这里的 CPU 分块代码只用于验证**数学等价性**。

---

## 3　FlashAttention 第一性原理：分块 Online Softmax（`Ch10.1–10.2`）

### 3.1 天真分块拼接为什么算错？

Softmax 的分母 $\sum_j e^{s_j}$ 依赖**整行所有分数**。如果把一行分数切成两块，各自做 Softmax 再直接拼起来，两块用了不同的最大值和分母，加权和肯定不对：

```python
import torch

scores = torch.tensor([1.0, 2.0, 5.0, 0.5], dtype=torch.float64)
exact = torch.softmax(scores, dim=0)

left = torch.softmax(scores[:2], dim=0)
right = torch.softmax(scores[2:], dim=0)
naive = torch.cat([left, right], dim=0)

print("exact:", [round(v, 4) for v in exact.tolist()])
print("naive:", [round(v, 4) for v in naive.tolist()])
print("sum(naive):", round(naive.sum().item(), 4))
print(f"max abs err: {(exact - naive).abs().max().item():.4f}")
```

```text
exact: [0.017, 0.0461, 0.9266, 0.0103]
naive: [0.2689, 0.7311, 0.989, 0.011]
sum(naive): 2.0
max abs err: 0.6849
```

天真拼接后概率和直接变成了 `2.0`，最大误差高达 `0.6849`。

### 3.2 推导 Online Softmax：维护 `(m, l, acc)` 三个运行量

只要在遍历每个 KV 分块时，多记住**截至当前的最大值 $m$** 和**对应的缩放分母 $l$**，遇到新分块时就能把旧结果无损地「重新缩放」到新的统一基准上。

设已处理块的最大值为 $m$，缩放分母为 $l = \sum_{j \in \text{old}} e^{s_j - m}$，未归一化输出累积为 $\text{acc} = \sum_{j \in \text{old}} e^{s_j - m} v_j$。现在来了新分块 $s_{\text{blk}}, V_{\text{blk}}$：

1. 计算新分块内部最大值：$m_{\text{blk}} = \max(s_{\text{blk}})$；
2. 合并得到新的全局最大值：$m_{\text{new}} = \max(m, m_{\text{blk}})$；
3. 计算两个不大于 1 的缩放因子（天然防上溢）：
   $$\alpha = \exp(m - m_{\text{new}}), \qquad \beta = \exp(m_{\text{blk}} - m_{\text{new}})$$
4. 局部指数项 $p_{\text{blk}} = \exp(s_{\text{blk}} - m_{\text{blk}})$，更新分母和输出累积：
   $$l_{\text{new}} = \alpha \cdot l + \beta \cdot \sum p_{\text{blk}}$$
   $$\text{acc}_{\text{new}} = \alpha \cdot \text{acc} + \beta \cdot (p_{\text{blk}} V_{\text{blk}})$$
5. 全部块遍历结束后，只需做一次除法：
   $$O = \frac{\text{acc}}{l}$$

注意，旧的 $l$ 和 $\text{acc}$ 乘上 $\alpha = e^{m - m_{\text{new}}}$ 后，指数基准就从 $e^{s_j - m}$ 精确变成了 $e^{s_j - m_{\text{new}}}$；新分块乘上 $\beta = e^{m_{\text{blk}} - m_{\text{new}}}$ 后，基准也精确变成了 $e^{s_j - m_{\text{new}}}$。两项直接相加就是**全局精确分子**与**全局精确分母**。

### 3.3 本地 CPU 实测：手写分块 Online Softmax Attention

下面用几十行 PyTorch（`float64`）实现双层分块（按 `block_q` 切 Query，按 `block_kv` 切 Key/Value）的前向传播，同时支持非因果和因果掩码，与标准 Attention 逐元素对齐到 `< 1e-12`：

```python
import math
import torch

def standard_attention(q, k, v, causal=False):
    T_q, d_k = q.shape
    T_kv = k.size(0)
    scores = (q @ k.T) / math.sqrt(d_k)
    if causal:
        mask = torch.ones(T_q, T_kv, dtype=torch.bool, device=q.device).tril()
        scores = scores.masked_fill(~mask, float("-inf"))
    attn = torch.softmax(scores, dim=-1)
    return attn @ v

def tiled_online_attention(q, k, v, block_q=4, block_kv=5, causal=False):
    T_q, d_k = q.shape
    T_kv = k.size(0)
    scale = 1.0 / math.sqrt(d_k)
    out = torch.zeros_like(q)

    for qs in range(0, T_q, block_q):
        qe = min(qs + block_q, T_q)
        q_blk = q[qs:qe]  # (bq, d_k)
        bq = qe - qs

        # 每个 Q 行独立维护 m, l, acc
        m = torch.full((bq, 1), float("-inf"), dtype=q.dtype, device=q.device)
        l = torch.zeros((bq, 1), dtype=q.dtype, device=q.device)
        acc = torch.zeros((bq, d_k), dtype=q.dtype, device=q.device)

        q_idx = torch.arange(qs, qe, device=q.device).unsqueeze(1)
        for ks in range(0, T_kv, block_kv):
            ke = min(ks + block_kv, T_kv)
            if causal and ks >= qe:
                # 整块都在上三角（未来位置），直接跳过
                break
            k_blk = k[ks:ke]
            v_blk = v[ks:ke]
            scores_blk = (q_blk @ k_blk.T) * scale

            if causal:
                k_idx = torch.arange(ks, ke, device=q.device).unsqueeze(0)
                scores_blk = scores_blk.masked_fill(k_idx > q_idx, float("-inf"))

            m_blk = scores_blk.max(dim=-1, keepdim=True).values
            m_new = torch.maximum(m, m_blk)
            # 若某行在该块及之前全为 -inf，避免 (-inf) - (-inf) 产生 nan
            safe_m_new = torch.where(m_new == float("-inf"), torch.zeros_like(m_new), m_new)
            alpha = torch.where(m == float("-inf"), torch.zeros_like(m), torch.exp(m - safe_m_new))
            p_blk = torch.exp(scores_blk - safe_m_new)

            l = alpha * l + p_blk.sum(dim=-1, keepdim=True)
            acc = alpha * acc + p_blk @ v_blk
            m = m_new

        out[qs:qe] = acc / l
    return out

torch.manual_seed(0)
q = torch.randn(13, 16, dtype=torch.float64)
k = torch.randn(13, 16, dtype=torch.float64)
v = torch.randn(13, 16, dtype=torch.float64)

for causal in (False, True):
    ref = standard_attention(q, k, v, causal=causal)
    got = tiled_online_attention(q, k, v, block_q=4, block_kv=5, causal=causal)
    err = (ref - got).abs().max().item()
    print(f"causal={str(causal):<5} | max_abs_err={err:.3e} | pass (< 1e-12): {err < 1e-12}")
```

```text
causal=False | max_abs_err=5.551e-16 | pass (< 1e-12): True
causal=True  | max_abs_err=4.441e-16 | pass (< 1e-12): True
```

即使序列长度 `13` 不能被块大小 `4` 和 `5` 整除，双层分块 Online Softmax 的最大误差依然在 `1e-16` 量级（接近双精度机器误差上限）。

> [!question]- 思考 · 上面代码里 `if causal and ks >= qe: break` 为什么是安全的？
> 当前 Query 块的行号范围是 `[qs, qe - 1]`，而当前 Key 块的列号范围是 `[ks, ke - 1]`。一旦 `ks >= qe`，这一块里每一个列号都严格大于所有 Query 行号，全部落在未来区域（被因果掩码屏蔽）。跳过这些块不仅不改变结果，在真实 FlashAttention 中还能把因果注意力的计算量再砍掉将近一半。

---

## 4　工程调用：`F.scaled_dot_product_attention` 与 `torch.profiler`（`Ch12.7`）

在真实 PyTorch 代码里，我们不会手写 Python 循环去模拟 FlashAttention，而是直接调用官方融合接口 `F.scaled_dot_product_attention`（简称 **SDPA**）。它在底层维护了多条后端实现：
- `FLASH_ATTENTION`：CUDA 平台上的 FlashAttention 内核；
- `EFFICIENT_ATTENTION`：Memory-Efficient Attention 内核；
- `MATH`：通用 PyTorch 算子组合（纯 CPU 默认通常走这一条）。

> [!warning] 实际走了哪条后端，不能靠猜
> PyTorch 会根据**设备类型（CPU/CUDA）、`dtype`、头维度、是否有自定义 `attn_mask`、`dropout_p`** 等条件自动分发后端。想确认是否真正命中融合 FlashAttention，必须在目标硬件上查看 `torch.profiler` 记录或用 `sdpa_kernel` 上下文显式限定并验证。

下面在本地 CPU 上验证 SDPA 与标准 Attention 数值对齐，并用 `torch.profiler` 打印 CPU 算子耗时表（演示剖析工具的使用方法）：

```python
import math
import torch
import torch.nn.functional as F
from torch.profiler import profile, ProfilerActivity

torch.manual_seed(7)
B, H, T, d_k = 2, 4, 64, 32
q = torch.randn(B, H, T, d_k, dtype=torch.float64)
k = torch.randn(B, H, T, d_k, dtype=torch.float64)
v = torch.randn(B, H, T, d_k, dtype=torch.float64)

# 手写标准因果注意力
scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)
mask = torch.ones(T, T, dtype=torch.bool).tril()
ref = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=-1) @ v

# 官方 SDPA
out_sdpa = F.scaled_dot_product_attention(q, k, v, is_causal=True)
err = (ref - out_sdpa).abs().max().item()
print(f"SDPA vs manual max_abs_err: {err:.3e} | pass (< 1e-12): {err < 1e-12}")

# 用 torch.profiler 观察 CPU 算子记录
with profile(activities=[ProfilerActivity.CPU], record_shapes=False) as prof:
    _ = F.scaled_dot_product_attention(q, k, v, is_causal=True)

names = [e.key for e in prof.key_averages()]
print("Profiler recorded SDPA op:", any("scaled_dot_product" in n for n in names))
print("Top recorded op count:", len(names))
```

```text
SDPA vs manual max_abs_err: 8.882e-16 | pass (< 1e-12): True
Profiler recorded SDPA op: True
Top recorded op count: 7
```

---

## 5　篇末自检题

> [!question]- 自检 1 · KV Cache 缓存的张量形状通常包含哪些维度？如果批大小从 1 变成 8，显存怎么变？
> 典型形状为 `(B, n_kv, T, d_k)`（每层各有一份 `K` 和一份 `V`）。显存与 `B` 成线性正比，批大小从 1 变成 8 时，KV Cache 理论占用放大为 8 倍。

> [!question]- 自检 2 · 7B 模型混合精度 + AdamW 训练的 $16\Psi$ 静态显存里，占比最大的是哪一部分？
> 是 **AdamW 优化器的 `m` 与 `v` 状态**，两者合计 $8\Psi$（占静态显存的整整一半，7B 模型下为 56.0 GB）。其次是 FP32 主权重副本 $4\Psi$（28.0 GB）。

> [!question]- 自检 3 · Online Softmax 遇到新分块最大值 `m_blk > m` 时，为什么不直接把旧结果丢掉？
> 因为旧分块的贡献仍然需要进入最终的分子与分母。正确做法是给旧分母 `l` 和旧输出累积 `acc` 乘上缩放因子 $\alpha = \exp(m - m_{\text{new}})$，将其指数基准从 $m$ 平移到新的全局最大值 $m_{\text{new}}$ 后再累加新分块。

> [!question]- 自检 4 · 为什么说调用 `F.scaled_dot_product_attention` 不等于一定跑上了 FlashAttention？
> SDPA 只是统一分发入口，底层存在 `FLASH_ATTENTION`、`EFFICIENT_ATTENTION`、`MATH` 等多种后端。是否命中 FlashAttention 取决于硬件架构、精度类型、掩码形式与形状对齐，必须通过执行记录（如 `torch.profiler`）确认。

---

## 本篇收束与下文衔接

我们已经在本地 CPU 上验证了 KV Cache 与分块 Online Softmax 的严格数值等价性，并用账本算清了 **7B 混精训练光静态状态就要 112 GB（104.3 GiB）**。下一篇 [[P6_02 大模型训练省显存三件套与分布式并行原理]] 将解决训练期的双重显存上限：混合精度、梯度累积、激活检查点，以及多卡并行如何把 $16\Psi$ 切分到多张卡上。

---

[[P5_02 训练 MiniGPT、采样解码与 GPT-2 架构对照]] ← [[00 总览与学习地图|学习地图]] → [[P6_02 大模型训练省显存三件套与分布式并行原理]]
