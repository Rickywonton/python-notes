---
title: "P5_02 训练 MiniGPT、采样解码与 GPT-2 架构对照"
stage: 模块七 · 项目五 MiniGPT 与文本生成
tags: [MiniGPT, 数据泄漏, 贪心解码, Temperature, Top-k, Top-p, Nucleus, GPT-2, 页内动手实验]
prerequisites:
  - "[[P5_01 Next-Token Prediction、分词与权重绑定：从解码器组装 MiniGPT]]"
course_ref: zh/ch11-build-gpt-from-scratch/ch11.5-ch11.8
---

# P5_02 训练 MiniGPT、采样解码与 GPT-2 架构对照

> [!note] 项目五 · 第 2 / 2 篇（含页内动手实验）
> [[P5_01 Next-Token Prediction、分词与权重绑定：从解码器组装 MiniGPT]] ← [[00 总览与学习地图|学习地图]] → [[P6_01 KV Cache、显存账本与 FlashAttention 分块在线 Softmax]]

## 承接上篇与本篇问题拆解

[[P5_01 Next-Token Prediction、分词与权重绑定：从解码器组装 MiniGPT|P5_01]] 已经组装好 `MiniGPT` 并验证了因果掩码与权重绑定。接下来需要把它真正训起来、控制生成文本的多样性，并与真实的 `GPT-2` 对齐认知。

| 要解决的问题 | 核心切入点 | 验收标准 |
| --- | --- | --- |
| 滑窗采样本时为什么容易发生训练/验证泄漏？ | 对比“先滑窗再切分”与“先按原文切分再滑窗” | 实测量化重叠片段占比，并在本地 CPU 小语料上训通极简 `MiniGPT` |
| 贪心解码为什么容易陷入死循环？如何控制采样随机性？ | 同一组 logits 上对比 `Temperature`、`Top-k`、`Top-p` | 打印概率分布变化与熵值，复现贪心重复退化与采样差异 |
| 我们写的 `MiniGPT` 和真实 `GPT-2` 差在哪里？ | 列出参数量、词表、层数/头数/维度、语料与权重来源 | 固化一份确定性、贪心解码的逐步生成基准交给项目六 |
| 把 `top_k` 改成 `1` 后，温度还起作用吗？ | 页内动手实验（改一行看输出） | 预测并验证 `T = 0.5 / 1.0 / 2.0` 下的概率向量完全一致 |

---

## 1　先切分再滑窗：为什么滑窗后再随机切分会导致数据泄漏

语言模型训练常通过**滑动窗口（Sliding Window）**从长文本切出大量长度为 `block_size` 的样本。如果先切完滑窗、再把这些窗口随机分进训练集和验证集，相邻窗口之间几乎完全重叠——验证集里 80% 以上的文字其实已经原封不动地出现在训练集里了。验证损失会虚假地压得很低，掩盖真实的过拟合。

正确做法只有一条：**先按原文（或独立文档）切分 `train_text` 与 `val_text`，再在各自区间内独立滑动采窗**。下面用一段短代码直观量化错误切分的重叠比例：

```python
text = "ABCDEFGHIJKLMNOPQRSTUV"
block_size = 6

# 构建所有相邻滑窗
windows = [text[i : i + block_size] for i in range(len(text) - block_size + 1)]
print("总滑窗数:", len(windows))
print("前两个滑窗:", windows[0], "vs", windows[1])

# 统计相邻滑窗的字符重叠位置
overlap_chars = sum(1 for c in windows[1] if c in windows[0])
print(f"相邻滑窗共享字符数: {overlap_chars}/{block_size} ({overlap_chars / block_size:.1%})")

# 错误做法: 滑窗后按偶数/奇数分集，验证窗口几乎全被训练窗口夹住
bad_train = [w for i, w in enumerate(windows) if i % 2 == 0]
bad_val = [w for i, w in enumerate(windows) if i % 2 == 1]
leaked_ngrams = 0
total_val_ngrams = 0
train_4grams = {w[j : j + 4] for w in bad_train for j in range(len(w) - 3)}
for w in bad_val:
    for j in range(len(w) - 3):
        total_val_ngrams += 1
        if w[j : j + 4] in train_4grams:
            leaked_ngrams += 1
print(f"错误切分下验证集 4-gram 泄漏率: {leaked_ngrams}/{total_val_ngrams} ({leaked_ngrams / total_val_ngrams:.1%})")

# 正确做法: 先按原文切分，再各自滑窗
split = int(len(text) * 0.7)
train_text, val_text = text[:split], text[split:]
good_train = [train_text[i : i + block_size] for i in range(len(train_text) - block_size + 1)]
good_val = [val_text[i : i + block_size] for i in range(len(val_text) - block_size + 1)]
print("正确切分 | train_text:", train_text, "| val_text:", val_text)
print("正确切分 | train 窗数:", len(good_train), "| val 窗数:", len(good_val))
```

```text
总滑窗数: 17
前两个滑窗: ABCDEF vs BCDEFG
相邻滑窗共享字符数: 5/6 (83.3%)
错误切分下验证集 4-gram 泄漏率: 24/24 (100.0%)
正确切分 | train_text: ABCDEFGHIJKLMNO | val_text: PQRSTUV
正确切分 | train 窗数: 10 | val 窗数: 2
```

> [!question]- 思考 1 · 如果语料是由多篇互相独立的短故事组成，先按“文档边界”切分比按“字符下标硬切”好在哪里？
> 按文档边界切分可以保证不会把同一篇故事的前半段放进训练集、后半段放进验证集，彻底消除跨段落的主题与人物名泄漏。

---

## 2　在本地 CPU 小语料上训通极简 MiniGPT

> [!note] 硬件与语料边界
> 本机为纯 CPU（无 CUDA GPU）。下面使用**内置微型英文短故事语料**（无需联网下载），在 CPU 上几秒内跑通完整的防泄漏训练、验证与贪心续写闭环。原课 `Ch11` 使用的 **TinyStories** 完整预训练（数百万至数千万 Token、多轮大批次训练）需迁移至 Colab GPU 或其他 CUDA 环境执行。

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(7)

# 内置微型英文短句语料（无需联网，独立分句防跨句泄漏）
train_stories = [
    "tom ran to the park and saw a red dog. ",
    "anna ran to the hill and saw a blue cat. ",
    "tom sat by the tree and read a big book. ",
    "anna sat by the lake and fed a small duck. ",
    "the red dog ran fast to the green hill. ",
    "the blue cat sat on the warm bed. ",
    "tom had a red ball and ran with the dog. ",
    "anna had a big hat and sat in the park. ",
] * 8

val_stories = [
    "tom saw a blue cat near the green tree. ",
    "anna read a small book by the warm lake. ",
] * 4

train_text = "".join(train_stories)
val_text = "".join(val_stories)

# 仅用训练集构建词表，并显式预留 <UNK> 处理未见字符（防止验证集泄漏进词表）
chars = ["<UNK>"] + sorted(set(train_text))
UNK_ID = 0
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}
V = len(chars)
print("unseen '?' ->", stoi.get("?", UNK_ID), "| decode:", itos[stoi.get("?", UNK_ID)])

train_ids = torch.tensor([stoi.get(c, UNK_ID) for c in train_text], dtype=torch.long)
val_ids = torch.tensor([stoi.get(c, UNK_ID) for c in val_text], dtype=torch.long)

block_size = 24
batch_size = 16


def get_batch(data: torch.Tensor):
    # torch.randint 上界开区间：len(data) - block_size 允许采样到最后一个合法起点（如 len == block_size + 1 时可采到 i = 0）
    starts = torch.randint(0, len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in starts])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])
    return x, y


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_len: int):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        mask = torch.tril(torch.ones(max_len, max_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, max_len, max_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head).unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        scores = scores.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
        out = (F.softmax(scores, dim=-1) @ v).transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(out)


class CausalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_len: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, max_len)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 32, n_heads: int = 4,
                 n_layers: int = 2, max_len: int = 24):
        super().__init__()
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            [CausalBlock(d_model, n_heads, max_len) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # Weight Tying
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.ln_f(x))


model = MiniGPT(vocab_size=V, d_model=32, n_heads=4, n_layers=2, max_len=block_size)
optimizer = torch.optim.AdamW(model.parameters(), lr=8e-3, weight_decay=0.01)

print(f"vocab_size={V} | params={sum(p.numel() for p in model.parameters())}")
for step in range(1, 251):
    model.train()
    xb, yb = get_batch(train_ids)
    logits = model(xb)
    loss = F.cross_entropy(logits.view(-1, V), yb.view(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step in (1, 50, 100, 150, 200, 250):
        model.eval()
        with torch.no_grad():
            xv, yv = get_batch(val_ids)
            vloss = F.cross_entropy(model(xv).view(-1, V), yv.view(-1)).item()
        print(f"step {step:3d} | train_loss={loss.item():.4f} | val_loss={vloss:.4f}")

# 训练后用贪心解码续写 32 个字符
model.eval()
prompt = "tom ran to the "
ctx = torch.tensor([[stoi.get(c, UNK_ID) for c in prompt]], dtype=torch.long)
with torch.no_grad():
    for _ in range(32):
        logits = model(ctx[:, -block_size:])[:, -1, :]
        next_id = logits.argmax(dim=-1, keepdim=True)
        ctx = torch.cat([ctx, next_id], dim=1)

print("greedy:", "".join(itos[i] for i in ctx[0].tolist()))
```

```text
unseen '?' -> 0 | decode: <UNK>
vocab_size=24 | params=26752
step   1 | train_loss=3.2116 | val_loss=3.1296
step  50 | train_loss=2.2900 | val_loss=2.5071
step 100 | train_loss=1.8246 | val_loss=2.3129
step 150 | train_loss=1.3772 | val_loss=2.1391
step 200 | train_loss=0.8867 | val_loss=1.9653
step 250 | train_loss=0.3987 | val_loss=2.2081
greedy: tom ran to the hill and saw bl blue cat. tom sa
```

注意观察两条损失曲线：训练损失快速下降，而由于验证故事里出现了新的组合（如 `"blue cat near the green tree"`），验证损失会明显高于训练损失——这正是小语料容易记忆短语的真实表现。

> [!question]- 思考 2 · 在自回归生成循环里，为什么必须写 `ctx[:, -block_size:]` 截断输入？
> `pos_emb` 只有 `block_size` 行（位置编号 `0 .. block_size-1`），`causal_mask` 尺寸也只有 `(block_size, block_size)`。当生成长度超过 `block_size` 时，不截断会触发位置嵌入越界报错。

---

## 3　贪心解码重复退化与 Temperature / Top-k / Top-p 采样

### 为什么贪心解码会陷入循环？

贪心解码（Greedy Decoding）每步都取 `argmax(logits)`。一旦某个局部循环（例如 `"A B A B"`）里出现一个微弱的高概率转移，模型就会每次都挑回同一个词，形成确定性的死循环。

### 在同一组 logits 上定量比较三种采样策略

给定原始未归一化分数 $z = [z_1, \dots, z_V]$：
1. **Temperature（温度缩放）**：$z' = z / T$。
   - $T < 1$（如 `0.5`）：拉大高分与低分差距，分布更尖锐，接近贪心。
   - $T = 1$：原始分布。
   - $T > 1$（如 `2.0`）：压平差距，分布更平坦，随机性更高。
2. **Top-k 采样**：只保留得分最高的 $k$ 个候选，其余位置 logits 设为 $-\infty$，重新 `Softmax`。
3. **Top-p（Nucleus）采样**：按概率从大到小排序，计算累计概率，保留**累计概率刚达到阈值 $p$ 的最小集合**（且至少保留 Top-1，防止空集），其余设为 $-\infty$，重新 `Softmax`。

下面在同一份 `logits` 上计算并打印三种策略的概率分布、信息熵 $H = -\sum p_i \log p_i$，以及贪心重复退化对比：

```python
import torch
import torch.nn.functional as F

tokens = ["park", "hill", "lake", "tree", "room", "moon"]
logits = torch.tensor([2.6, 2.2, 1.5, 0.8, 0.2, -0.5])


def probs_with_controls(raw_logits, temperature=1.0, top_k=None, top_p=None):
    scaled = raw_logits / temperature
    if top_k is not None:
        v, _ = torch.topk(scaled, min(top_k, scaled.numel()))
        scaled = scaled.masked_fill(scaled < v[-1], float("-inf"))
    if top_p is not None:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        # 剔除累计概率已经超过 top_p 之后的尾部，但始终保留第 1 名
        remove = cum_probs > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        scaled = scaled.clone()
        scaled[sorted_idx[remove]] = float("-inf")
    return F.softmax(scaled, dim=-1)


def entropy(p):
    nz = p[p > 0]
    return -(nz * torch.log(nz)).sum().item()


configs = [
    ("T=0.5", dict(temperature=0.5)),
    ("T=1.0", dict(temperature=1.0)),
    ("T=2.0", dict(temperature=2.0)),
    ("Top-k=3", dict(temperature=1.0, top_k=3)),
    ("Top-p=0.70", dict(temperature=1.0, top_p=0.70)),
]

print(f"{'策略':<11} | " + " ".join(f"{t:>5}" for t in tokens) + " |   熵")
print("-" * 62)
for name, kw in configs:
    p = probs_with_controls(logits, **kw)
    vals = " ".join(f"{v:5.3f}" for v in p.tolist())
    print(f"{name:<11} | {vals} | {entropy(p):.3f}")

# 复现贪心解码在确定性马尔可夫转移中的重复循环 vs T=1.0 采样
trans = torch.tensor([
    [0.2, 2.2, 1.8, 0.5],  # 从 "the" 出发
    [2.1, 0.1, 0.1, 1.8],  # 从 "dog" 出发 -> 容易回 "the"
    [2.0, 0.2, 0.1, 1.7],  # 从 "cat" 出发 -> 容易回 "the"
    [2.3, 0.2, 0.2, 0.1],  # 从 "ran" 出发 -> 容易回 "the"
])
vocab = ["the", "dog", "cat", "ran"]

greedy_seq = [0]
for _ in range(7):
    greedy_seq.append(int(trans[greedy_seq[-1]].argmax()))

torch.manual_seed(3)
sample_seq = [0]
for _ in range(7):
    p = F.softmax(trans[sample_seq[-1]], dim=-1)
    sample_seq.append(int(torch.multinomial(p, num_samples=1)))

print("贪心循环:", " ".join(vocab[i] for i in greedy_seq))
print("采样输出:", " ".join(vocab[i] for i in sample_seq))
```

```text
策略          |  park  hill  lake  tree  room  moon |   熵
--------------------------------------------------------------
T=0.5       | 0.626 0.281 0.069 0.017 0.005 0.001 | 0.940
T=1.0       | 0.434 0.291 0.144 0.072 0.039 0.020 | 1.394
T=2.0       | 0.302 0.247 0.174 0.123 0.091 0.064 | 1.662
Top-k=3     | 0.499 0.335 0.166 0.000 0.000 0.000 | 1.011
Top-p=0.70  | 0.599 0.401 0.000 0.000 0.000 0.000 | 0.674
贪心循环: the dog the dog the dog the dog
采样输出: the the cat the dog the cat dog
```

注意 `Top-k` 与 `Top-p` 的互补性：当分布非常尖锐（第 1 名概率 `0.95`）时，固定 `Top-k=10` 仍会把 9 个几乎不合理的低分词放进来；而 `Top-p=0.90` 会自适应只保留第 1 名。当分布非常平坦时，`Top-p` 又会自适应扩大候选集合，避免死板截断。

> [!question]- 思考 3 · 在 `Top-p` 实现中，为什么要写 `remove[1:] = remove[:-1].clone()` 并强行设 `remove[0] = False`？
> 这样判断的是“在加上**当前**候选之前，累计概率是否已经超过 `top_p`”。如果不右移一位，当第 1 个 Token 概率为 `0.85` 而 `top_p=0.80` 时，连概率最高的第 1 个 Token 都会被屏蔽成 `-inf`，导致整行 `Softmax` 变成 `NaN`。

---

## 4　MiniGPT 与真实 GPT-2 架构对照，以及交给项目六的贪心基准

我们在本篇写出的 `MiniGPT` 与 OpenAI 开源的真实 `GPT-2` **骨架完全同构**（都是 `Pre-Norm` 因果解码器 + `GELU` FFN + 位置嵌入 + `Weight Tying`），差别只在规模、词表和训练语料：

| 对比维度 | 本篇 CPU `MiniGPT` | `GPT-2 Small` | `GPT-2 Medium` | `GPT-2 XL` |
| :--- | :---: | :---: | :---: | :---: |
| 参数量 | `26,752`（约 `27K`） | `124M` | `355M` | `1.5B` |
| 层数 `n_layers` | `2` | `12` | `24` | `48` |
| 注意力头数 `n_heads` | `4` | `12` | `16` | `25` |
| 隐藏维度 `d_model` | `32` | `768` | `1024` | `1600` |
| 上下文长度 `max_len` | `24` | `1024` | `1024` | `1024` |
| 分词与词表 | 字符级（`24`，含 `<UNK>`） | Byte-level BPE（`50257`） | Byte-level BPE（`50257`） | Byte-level BPE（`50257`） |
| 归一化位置 | `Pre-LN` | `Pre-LN` | `Pre-LN` | `Pre-LN` |
| 权重绑定 | 启用 | 启用 | 启用 | 启用 |
| 训练语料与来源 | 内置微型短句（本地 CPU） | WebText（约 40GB 英文网页文本，开源预训练权重） | 同左 | 同左 |

### 固化交给项目六的贪心生成基准

为了在 [[P6_01 KV Cache、显存账本与 FlashAttention 分块在线 Softmax|P6_01]] 中公平验证 `KV Cache` 与全量重算的数值等价性，这里固化一份**关闭随机性（`eval()` + `torch.no_grad()` + `argmax` 贪心解码）**的逐步生成基准，同时记录每一步重新计算了多少个位置：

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


model = BaselineMiniGPT().eval()
prefix = torch.tensor([[1, 3]])
total_positions = 0

with torch.no_grad():
    for step in range(1, 5):
        total_positions += prefix.shape[1]
        logits = model(prefix)[:, -1, :]
        top_logit, next_tok = logits.max(dim=-1)
        print(
            f"step {step} | 输入长度={prefix.shape[1]} | "
            f"next_id={next_tok.item():2d} | top1_logit={top_logit.item():.6f}"
        )
        prefix = torch.cat([prefix, next_tok.view(1, 1)], dim=1)

print("生成序列:", prefix[0].tolist())
print("无 Cache 累计计算位置数:", total_positions)
```

```text
step 1 | 输入长度=2 | next_id= 4 | top1_logit=0.099775
step 2 | 输入长度=3 | next_id= 4 | top1_logit=0.127128
step 3 | 输入长度=4 | next_id= 4 | top1_logit=0.142219
step 4 | 输入长度=5 | next_id= 9 | top1_logit=0.196656
生成序列: [1, 3, 4, 4, 4, 9]
无 Cache 累计计算位置数: 14
```

记住这个数字：**生成 4 个新 Token，无 Cache 的全量重算循环累计处理了 `2 + 3 + 4 + 5 = 14` 个位置**。项目六第一篇就会保留这个完全相同的贪心基准，在不改动任何模型权重的前提下消除重复前缀计算。

---

## 5　页内动手实验：把 `top_k` 改成 `1` 后，温度还起作用吗？

> [!tip] 随堂动手 · 先预测 → 改一行代码 → 看输出 → 解释原因
> 沿用第 3 节完全相同的 6 个 logits：`[2.6, 2.2, 1.5, 0.8, 0.2, -0.5]`。现在把 `top_k` 固定设为 `1`，并分别测试 `temperature = 0.5, 1.0, 2.0`。
>
> **先预测**：三个不同温度算出的概率向量分别是尖锐、原始还是平坦？

运行下面几行代码核对你的预测：

```python
import torch
import torch.nn.functional as F

logits = torch.tensor([2.6, 2.2, 1.5, 0.8, 0.2, -0.5])
for T in (0.5, 1.0, 2.0):
    scaled = logits / T
    v, _ = torch.topk(scaled, 1)
    masked = scaled.masked_fill(scaled < v[-1], float("-inf"))
    probs = F.softmax(masked, dim=-1)
    print(f"top_k=1, T={T:.1f} -> {[round(x, 1) for x in probs.tolist()]}")
```

```text
top_k=1, T=0.5 -> [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
top_k=1, T=1.0 -> [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
top_k=1, T=2.0 -> [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
```

**解释原因**：`top_k = 1` 把最大值以外的 5 个位置全部置成 `-inf`，只剩 1 个候选分数 $z_{\max}/T$。进入 Softmax 时，分子和分母都是 $e^{z_{\max}/T}$，温度缩放项被完全约掉，结果恒为 `1.0`（等价于确定性贪心解码）。因此，想让温度产生效果，必须至少保留 2 个候选（`top_k >= 2`）。

> [!example]- 可选挑战：脱离正文独立实现因果注意力或综合采样函数（含参考实现与断言）
> 本课主线只需在 `F01` 独立编写脚本；如果你想额外检验代码熟练度，可尝试不看正文独立实现下面两题之一，并用断言验收：
>
> **选题 A：带因果掩码的 `CausalSelfAttention`**
> - 接口：`CausalSelfAttention(d_model: int, n_heads: int, max_len: int = 32)`，`forward(x: torch.Tensor) -> torch.Tensor`。
> - 验收标准：输入 `(2, 6, 16)` 输出 `(2, 6, 16)`；修改索引 `4, 5` 后前 4 位最大误差 `< 1e-6`；`causal_mask` 注册在 `buffers` 而非 `parameters()`。
>
> **选题 B：融合 `Temperature` / `Top-k` / `Top-p` 的 `sample_next_token`**
> - 接口：`sample_next_token(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None, top_p: float | None = None) -> int`。
> - 验收标准：`temperature <= 0` 退化为 `argmax`；`top_k = 1` 恒返回最大索引；`top_p = 0.01` 不出 `NaN` 且恒返回最大索引。
>
> ```python
> import math
> import torch
> import torch.nn as nn
> import torch.nn.functional as F
>
>
> class CausalSelfAttention(nn.Module):
>     def __init__(self, d_model: int, n_heads: int, max_len: int = 32):
>         super().__init__()
>         assert d_model % n_heads == 0
>         self.n_heads = n_heads
>         self.d_head = d_model // n_heads
>         self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
>         self.proj = nn.Linear(d_model, d_model, bias=False)
>         mask = torch.tril(torch.ones(max_len, max_len, dtype=torch.bool))
>         self.register_buffer("causal_mask", mask.view(1, 1, max_len, max_len))
>
>     def forward(self, x: torch.Tensor) -> torch.Tensor:
>         B, T, D = x.shape
>         q, k, v = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head).unbind(dim=2)
>         q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
>         scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
>         scores = scores.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
>         out = (F.softmax(scores, dim=-1) @ v).transpose(1, 2).contiguous().view(B, T, D)
>         return self.proj(out)
>
>
> def sample_next_token(logits: torch.Tensor, temperature: float = 1.0,
>                       top_k=None, top_p=None) -> int:
>     assert logits.ndim == 1
>     if temperature <= 0:
>         return int(logits.argmax().item())
>     scaled = logits / temperature
>     if top_k is not None:
>         k = max(1, min(top_k, scaled.numel()))
>         kth = torch.topk(scaled, k).values[-1]
>         scaled = scaled.masked_fill(scaled < kth, float("-inf"))
>     if top_p is not None:
>         sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
>         sorted_probs = F.softmax(sorted_logits, dim=-1)
>         cum_probs = torch.cumsum(sorted_probs, dim=-1)
>         remove = cum_probs > top_p
>         remove[1:] = remove[:-1].clone()
>         remove[0] = False
>         scaled = scaled.clone()
>         scaled[sorted_idx[remove]] = float("-inf")
>     probs = F.softmax(scaled, dim=-1)
>     return int(torch.multinomial(probs, num_samples=1).item())
>
>
> # 断言验收
> torch.manual_seed(0)
> attn = CausalSelfAttention(d_model=16, n_heads=4, max_len=16).eval()
> x1 = torch.randn(2, 6, 16)
> x2 = x1.clone()
> x2[:, 4:, :] = torch.randn(2, 2, 16)
> with torch.no_grad():
>     y1, y2 = attn(x1), attn(x2)
> assert y1.shape == (2, 6, 16)
> assert (y1[:, :4, :] - y2[:, :4, :]).abs().max().item() < 1e-6
> assert any(name == "causal_mask" for name, _ in attn.named_buffers())
> assert all(name != "causal_mask" for name, _ in attn.named_parameters())
>
> test_logits = torch.tensor([0.5, 3.0, 1.2, -1.0])
> assert sample_next_token(test_logits, temperature=0.0) == 1
> assert sample_next_token(test_logits, temperature=1.0, top_k=1) == 1
> assert sample_next_token(test_logits, temperature=1.0, top_p=0.01) == 1
> tok = sample_next_token(test_logits, temperature=1.2, top_k=3, top_p=0.9)
> assert 0 <= tok < test_logits.numel()
> print("ALL CHECKS PASSED")
> ```
>
> ```text
> ALL CHECKS PASSED
> ```

---

## 6　篇末自检题

> [!question]- 自检 1 · 先把长文本切成滑窗，再把滑窗随机分进训练集和验证集，会造成什么后果？
> 相邻滑窗共享绝大部分字符（窗口长度 `block_size` 时重叠 `block_size - 1` 个字符），导致验证集内容大面积泄漏进训练集，验证损失虚假偏低，无法反映真实泛化能力。

> [!question]- 自检 2 · 如果把 `Temperature` 调得很小（如 `0.1`）和很大（如 `5.0`），`Softmax` 输出分布和信息熵分别怎么变？
> `T = 0.1` 会放大 logits 差异，概率高度集中于最大值，熵趋近于 `0`；`T = 5.0` 会压平 logits 差异，概率趋近均匀分布，熵增大。

> [!question]- 自检 3 · 在同时开启 `top_k` 与 `top_p` 截断时，应该先除以 `temperature` 还是先做 `top_k`？
> 通常先做 `scaled = logits / temperature`，再进行 `top_k` 与 `top_p` 筛选（`top_k` 对正数温度单调性不变，但 `top_p` 依赖缩放后的概率累计值）。

> [!question]- 自检 4 · 相比本篇的 `MiniGPT`，真实 `GPT-2 Small (124M)` 最核心的三处规模差异是什么？
> 词表从字符级（`24`，含 `<UNK>`）扩大到 Byte-level BPE `50257`；网络结构从 2 层 4 头 `d_model=32` 扩大到 12 层 12 头 `d_model=768`、上下文 `1024`；训练语料从本地微型短句扩大到约 40GB WebText。

---

## 本篇收束与下文衔接

项目五到这里完整闭环：我们从二元计数表出发，走通了 `Next-Token Prediction`、手写 BPE 合并、`MiniGPT` 组装与 `Weight Tying`，在防泄漏切分与纯训练集词表下于本地 CPU 训通极简模型，定量实测了 `Temperature`、`Top-k` 与 `Top-p` 采样（并验证 `top_k=1` 时温度缩放完全抵消），最后对照了真实 `GPT-2` 架构。

但留给项目六的账单已经摆在桌面上了：在刚才固化的贪心基准里，每生成 1 个新 Token，模型都要把整段前缀重新跑一遍（生成 4 个 Token 累计计算了 `14` 个位置）。模型扩大到数十亿参数后，不仅前缀重复计算严重拖慢解码，单卡显存装不下优化器状态、多请求排队切碎显存的问题也会接踵而至。下一篇正式进入项目六，先用 `KV Cache` 消除重复计算，再算清大模型显存账本与 FlashAttention 分块在线 Softmax。

---

[[P5_01 Next-Token Prediction、分词与权重绑定：从解码器组装 MiniGPT]] ← [[00 总览与学习地图|学习地图]] → [[P6_01 KV Cache、显存账本与 FlashAttention 分块在线 Softmax]] ｜ [[98 原课索引与实验出处]] ｜ [[99 术语与概念速查词典]]
