---
title: "P5_01 Next-Token Prediction、分词与权重绑定：从解码器组装 MiniGPT"
stage: 模块七 · 项目五 MiniGPT 与文本生成
tags: [MiniGPT, Next-Token Prediction, Tokenizer, BPE, Weight Tying, Decoder-only, CausalSelfAttention]
prerequisites:
  - "[[P4_03 因果掩码、Encoder-Decoder 与 Transformer 三大架构]]"
course_ref: zh/ch11-build-gpt-from-scratch/ch11.1-ch11.4
---

# P5_01 Next-Token Prediction、分词与权重绑定：从解码器组装 MiniGPT

> [!note] 项目五 · 第 1 / 2 篇
> [[P4_03 因果掩码、Encoder-Decoder 与 Transformer 三大架构]] ← [[00 总览与学习地图|学习地图]] → [[P5_02 训练 MiniGPT、采样解码与 GPT-2 架构对照]]

## 承接上篇与本篇问题拆解

项目四用 Encoder-Decoder 完成了一条投篮事件流到另一条序列的转换。现在去掉源序列，只给模型一段开头，要求它持续往后预测下一个符号。这就是纯自回归语言模型（Decoder-only Transformer）的任务。

| 要解决的问题 | 核心切入点 | 验收标准 |
| --- | --- | --- |
| 二元字典计数表为什么不能胜任序列续写？ | 只看最后一个符号、遇到未见前缀查无此项 | 运行 `"134"` / `"235"` 计数表，复现上下文混淆与查表失败 |
| 如何把“文本生成”转成可并行训练的监督目标？ | `Next-Token Prediction`：把 `ABCD` 错位拆成输入 `ABC` 与目标 `BCD` | 手算逐位置交叉熵并与 `F.cross_entropy` 精确对齐 |
| 字符级与词级分词各有何瓶颈？BPE 怎么压缩序列？ | 统计最高频相邻符号对并迭代合并 | 手写 BPE 运行多轮合并，打印词表变化与序列压缩前后长度 |
| 如何在移除 Encoder 与 Cross-Attention 后组装 `MiniGPT`？ | `Token Emb + Pos Emb → N × Causal Block → Final Norm → LM Head` | 实测因果掩码零未来泄漏与 Weight Tying 存储共享及参数下降 |

---

## 1　从二元字典计数表出发：为什么查表不够用

最朴素的续写办法是统计历史语料里“当前符号后面通常跟着哪个符号”。下面直接用 `"134"` 与 `"235"` 两条短串构建二元字典计数表：

```python
counts = {}
for line in ("134", "235"):
    for left, right in zip(line, line[1:]):
        choices = counts.setdefault(left, {})
        choices[right] = choices.get(right, 0) + 1

for prefix in ("13", "23"):
    print(prefix, "->", counts[prefix[-1]])

unseen = "9"
print(unseen, "->", counts.get(unseen, "KeyError: 未见符号"))
```

```text
13 -> {'4': 1, '5': 1}
23 -> {'4': 1, '5': 1}
9 -> KeyError: 未见符号
```

仔细看 `counts[prefix[-1]]` 这一行：程序在查字典时把 `"13"` 和 `"23"` 都截断成了 `'3'`。两条规则明明分别是 `13 → 4`、`23 → 5`，但二元计数表只记住了 `'3': {'4': 1, '5': 1}`，**完全分不清 `'3'` 前面来的是 `'1'` 还是 `'2'`**。如果把键拉长成 4 元组、8 元组，字典里组合数会按词表大小 $|V|^k$ 指数爆炸，训练语料里绝大多数长前缀根本不会出现。遇到从未见过的符号 `"9"` 时，计数表更是直接查无此项。

神经网络语言模型用两件事替代死查表：
1. **连续向量表示（Embedding）**：把离散符号映射成可学习的实数向量，语义或语法相近的符号可以共享参数。
2. **上下文窗口内的注意力计算**：同时读取当前位置及之前所有历史符号，而不是只看最后 1 个字符。

> [!question]- 思考 1 · 如果把二元字典改成三元字典（用最后两个字符作键），能彻底解决泛化问题吗？
> 不能。三元字典确实能区分 `"13"` 与 `"23"`，但一旦遇到长度为 3 的未见前缀（或更远距离的依赖，例如句子开头的主语决定句尾的动词单复数），查表依然会失效；而且键的组合数随窗口长度指数增长，稀疏度急剧恶化。

---

## 2　Next-Token Prediction：把文本生成变成错位一位的逐位置分类

假设有一段长度为 $T+1 = 4$ 的序列 `A B C D`。模型不需要逐字跑 3 次前向才能训练 3 个样本，只需要**一次前向**，同时把序列拆成错位一位的两条等长序列：

- 输入序列 $x$：`[A, B, C]`（形状 `(B, T)`，这里 `T = 3`）
- 目标序列 $y$：`[B, C, D]`（形状 `(B, T)`，每个位置向右移 1 位）

因为因果掩码（`Causal Mask`）挡住了未来位置，每个位置 $t$ 只能看到 $x_{0..t}$，却同时负责预测 $y_t$：

| 位置 $t$ | 当前可见输入 | 要预测的目标 $y_t$ | 损失函数形式 |
| :---: | :--- | :---: | :--- |
| `0` | `A` | `B` | $-\log P(B \mid A)$ |
| `1` | `A, B` | `C` | $-\log P(C \mid A, B)$ |
| `2` | `A, B, C` | `D` | $-\log P(D \mid A, B, C)$ |

模型的输出 `logits` 形状为 `(B, T, V)`（$B$ 为批大小，$T$ 为序列长度，$V$ 为词表大小）。把前两维展平成 `(B*T, V)`，再把目标 `y` 展平成 `(B*T,)`，**Next-Token Prediction 的损失本质上就是把 [[P2_01 线性坍缩、ReLU 与稳定交叉熵：让模型学会弯折边界|P2_01]] 的交叉熵分类同时算在每个位置上并取平均**。

```python
import torch
import torch.nn.functional as F

torch.manual_seed(0)
# 词表: 0=A, 1=B, 2=C, 3=D
vocab = ["A", "B", "C", "D"]
seq = torch.tensor([[0, 1, 2, 3]])  # "ABCD", 形状 (1, 4)
x = seq[:, :-1]                     # "ABC",  形状 (1, 3)
y = seq[:, 1:]                      # "BCD",  形状 (1, 3)
print("x:", [vocab[i] for i in x[0].tolist()], "y:", [vocab[i] for i in y[0].tolist()])

B, T, V = 1, 3, len(vocab)
logits = torch.randn(B, T, V, dtype=torch.float64)

# 写法 A: 手动 LogSoftmax + 逐位置取出目标负对数概率求平均
log_probs = F.log_softmax(logits, dim=-1)
nll_per_pos = -log_probs[0, torch.arange(T), y[0]]
loss_manual = nll_per_pos.mean()

# 写法 B: PyTorch 官方交叉熵（展平前两维）
loss_ce = F.cross_entropy(logits.view(B * T, V), y.view(B * T))

print("per-pos NLL:", [round(v, 6) for v in nll_per_pos.tolist()])
print(f"loss_manual={loss_manual.item():.12f}")
print(f"loss_ce    ={loss_ce.item():.12f}")
print(f"abs_diff   ={abs(loss_manual.item() - loss_ce.item()):.3e}")
```

```text
x: ['A', 'B', 'C'] y: ['B', 'C', 'D']
per-pos NLL: [2.280428, 1.076809, 0.884574]
loss_manual=1.413937359998
loss_ce    =1.413937359998
abs_diff   =0.000e+00
```

> [!question]- 思考 2 · 如果一段文本有 100 个 Token，作为 `Next-Token Prediction` 输入时实际产生多少个监督分类目标？
> 产生 `99` 个目标：输入取前 `99` 个（`seq[:, :-1]`），目标取后 `99` 个（`seq[:, 1:]`）。第 0 个 Token 没有更早的前缀可预测它，最后一个 Token 在这段样本里没有下一个已知答案可核对。

---

## 3　分词（Tokenizer）：字符级、词级与手写 BPE 合并

模型内部只认识整数编号（Token ID），不直接认识文字。把字符串切成编号序列的模块叫 **Tokenizer（分词器）**。三种常见粒度各有取舍：

| 分词粒度 | 词表大小 $|V|$ | 同一句子的序列长度 $T$ | 未见词（OOV）风险 | 核心瓶颈 |
| :--- | :---: | :---: | :---: | :--- |
| **字符级（Character）** | 极小（几十～百） | **很长** | 几乎没有 | 注意力计算开销 $O(T^2)$ 激增，模型要花大量容量先学会拼词 |
| **词级（Word）** | **极大**（十万～百万） | 较短 | **很高**（新词、拼写变体全变 `<UNK>`） | 嵌入表参数爆炸，低频词梯度稀疏 |
| **子词级（BPE 等）** | 适中（如 GPT-2 为 `50257`） | **适中** | 可退回单字符/字节，极低 | 需要提前在语料上学习合并规则 |

### BPE（Byte Pair Encoding）的核心规则

BPE 从单个字符（或字节）出发，重复以下三步直到达到目标词表大小或指定合并轮数：
1. 统计语料中所有**相邻符号对** `(a, b)` 的出现频次；
2. 选出频次最高的一对 `(best_a, best_b)`，把它合并成一个新符号 `best_a + best_b` 并加入词表；
3. 把语料中所有不重叠的 `(best_a, best_b)` 替换为新符号，进入下一轮。

下面在一段微型英文语料上从零实现 BPE 训练与编码，直观观察序列长度如何随合并轮数被压缩：

```python
from collections import Counter

corpus = [
    "low low low low low",
    "lower lower",
    "newest newest newest newest newest newest",
    "widest widest widest",
]

def get_pair_counts(tokenized_words):
    counts = Counter()
    for symbols in tokenized_words:
        for pair in zip(symbols, symbols[1:]):
            counts[pair] += 1
    return counts

def merge_pair(tokenized_words, pair, new_symbol):
    merged = []
    for symbols in tokenized_words:
        out = []
        i = 0
        while i < len(symbols):
            if i + 1 < len(symbols) and symbols[i] == pair[0] and symbols[i + 1] == pair[1]:
                out.append(new_symbol)
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        merged.append(out)
    return merged

# 每个词拆成字符列表，末尾加 </w> 标记词边界
words = [list(w) + ["</w>"] for line in corpus for w in line.split()]
base_vocab = sorted({ch for w in words for ch in w})
init_len = sum(len(w) for w in words)

print(f"初始词表大小: {len(base_vocab)} | 初始总 Token 数: {init_len}")
merges = []
for step in range(1, 7):
    counts = get_pair_counts(words)
    best_pair, freq = counts.most_common(1)[0]
    new_sym = "".join(best_pair)
    words = merge_pair(words, best_pair, new_sym)
    merges.append((best_pair, new_sym))
    cur_len = sum(len(w) for w in words)
    print(f"第 {step} 轮 | 合并 {best_pair} (频次 {freq:2d}) -> '{new_sym}' | 总 Token 数: {cur_len}")

print("最终词表大小:", len(base_vocab) + len(merges))
print("压缩前示例 'newest':", list("newest") + ["</w>"])
sample = list("newest") + ["</w>"]
for pair, new_sym in merges:
    sample = merge_pair([sample], pair, new_sym)[0]
print("压缩后示例 'newest':", sample)
print(f"长度压缩比: {init_len} -> {sum(len(w) for w in words)} ({sum(len(w) for w in words) / init_len:.1%})")
```

```text
初始词表大小: 11 | 初始总 Token 数: 95
第 1 轮 | 合并 ('e', 's') (频次  9) -> 'es' | 总 Token 数: 86
第 2 轮 | 合并 ('es', 't') (频次  9) -> 'est' | 总 Token 数: 77
第 3 轮 | 合并 ('est', '</w>') (频次  9) -> 'est</w>' | 总 Token 数: 68
第 4 轮 | 合并 ('l', 'o') (频次  7) -> 'lo' | 总 Token 数: 61
第 5 轮 | 合并 ('lo', 'w') (频次  7) -> 'low' | 总 Token 数: 54
第 6 轮 | 合并 ('n', 'e') (频次  6) -> 'ne' | 总 Token 数: 48
最终词表大小: 17
压缩前示例 'newest': ['n', 'e', 'w', 'e', 's', 't', '</w>']
压缩后示例 'newest': ['ne', 'w', 'est</w>']
长度压缩比: 95 -> 48 (50.5%)
```

注意词尾标记 `</w>` 的作用：它阻止跨词边界误合并，让模型能区分作为词尾的 `est</w>` 与词中间的 `est`。真实的 GPT-2 使用字节级 BPE（Byte-level BPE），基础词表是 `256` 个字节，因此在任何 UTF-8 文本上都不会出现 `<UNK>`。

> [!question]- 思考 3 · 编码一个新词（例如训练时没见过的 `slower`）时，BPE 为什么不会变成 `<UNK>`？
> 编码器会按学习到的合并顺序尝试合并字符；能命中的子词（例如 `low`、`er</w>`）会被合并成子词 Token，其余部分保留为已知的单字符（或单字节）Token，不会丢失信息。

---

## 4　从解码器组装 MiniGPT 与 Weight Tying（权重绑定）

回看项目四的 Transformer Encoder-Decoder。要变成 **MiniGPT（Decoder-only）**，只需做一次减法：
1. **移除 Encoder**：没有独立的源序列；
2. **移除每个 Decoder Block 里的 Cross-Attention**：所有信息都来自当前输入前缀自身。

最终留下的数据流非常简洁：

```mermaid
flowchart LR
    IDs["Token IDs\n(B, T)"] --> Emb["Token Emb + Pos Emb\n(B, T, D)"]
    Emb --> Blocks["N × Pre-Norm Causal Block\n(LN → CausalAttn → + → LN → FFN → +)"]
    Blocks --> Norm["Final LayerNorm\n(B, T, D)"]
    Norm --> Head["LM Head (bias=False)\n(B, T, V)"]
```

### Weight Tying（权重绑定）

注意输入端与输出端的两个矩阵形状：
- 输入词嵌入 `tok_emb`：`nn.Embedding(V, D)`，内部权重形状为 **`(V, D)`**。
- 输出语言模型头 `lm_head`：`nn.Linear(D, V, bias=False)`，内部权重形状为 **`(V, D)`**（PyTorch `Linear` 按行存输出通道）。

两者形状完全相同，而且语义对称：前者把 Token ID 映射到 $D$ 维隐向量，后者用同一组向量做内积打分映射回词表 logits。令 `self.lm_head.weight = self.tok_emb.weight` 后，两处直接**共享同一块底层物理存储（`untyped_storage`）**，既省下一份 `V × D` 的参数量，又能让小模型在有限数据上更稳定地对齐输入输出语义空间。

> [!note] 注意与 [[P1_04 从单数到批量矩阵、张量底层内存与 MiniTensor 对齐|P1_04]] 的衔接
> `nn.Parameter` 赋值只是让两个属性引用同一个对象。如果误用 `self.lm_head.weight.copy_(self.tok_emb.weight)`，那是**拷贝数值**，两块存储仍然相互独立，既不共享梯度也不会减少去重参数量。

下面手写完整的 `MiniGPT`，并同时验证三件事：前向输出形状、因果掩码零未来泄漏、以及 Weight Tying 是否真实共享同一份 `untyped_storage()` 并减少去重参数量。

```python
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, max_len: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        mask = torch.tril(torch.ones(max_len, max_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, max_len, max_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.d_head)
        q, k, v = qkv.unbind(dim=2)          # 各为 (B, T, H, d_head)
        q = q.transpose(1, 2)                # (B, H, T, d_head)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)
        scores = scores.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
        attn = F.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, D)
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
    def __init__(self, vocab_size: int, d_model: int, n_heads: int, n_layers: int,
                 max_len: int, tie_weights: bool = True):
        super().__init__()
        self.max_len = max_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            [CausalBlock(d_model, n_heads, max_len) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        assert T <= self.max_len, f"序列长度 {T} 超过 max_len {self.max_len}"
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.ln_f(x))


def count_unique_params(model: nn.Module) -> int:
    seen = set()
    total = 0
    for p in model.parameters():
        pid = p.untyped_storage().data_ptr()
        if pid not in seen:
            seen.add(pid)
            total += p.numel()
    return total


torch.manual_seed(42)
V, D, H, L, max_len = 128, 64, 4, 2, 16
m_untied = MiniGPT(V, D, H, L, max_len, tie_weights=False)
m_tied = MiniGPT(V, D, H, L, max_len, tie_weights=True)

# 1. 检查前向形状与因果掩码零未来泄漏
m_tied.eval()
x1 = torch.tensor([[1, 5, 9, 12, 3]])
x2 = torch.tensor([[1, 5, 9, 12, 99]])  # 只改最后 1 个未来 Token
with torch.no_grad():
    logits1 = m_tied(x1)
    logits2 = m_tied(x2)
print("logits shape:", tuple(logits1.shape))
print(f"前 4 位最大差异 (应为 0): {(logits1[:, :4] - logits2[:, :4]).abs().max().item():.3e}")
print(f"第 5 位最大差异 (应大于 0): {(logits1[:, 4] - logits2[:, 4]).abs().max().item():.3e}")

# 2. 检查 Weight Tying 是否共享同一底层存储 & 参数量变化
same_obj = m_tied.lm_head.weight is m_tied.tok_emb.weight
same_ptr = (
    m_tied.lm_head.weight.untyped_storage().data_ptr()
    == m_tied.tok_emb.weight.untyped_storage().data_ptr()
)
p_untied = count_unique_params(m_untied)
p_tied = count_unique_params(m_tied)
print("untied unique params:", p_untied)
print("tied   unique params:", p_tied)
print(f"参数减少量: {p_untied - p_tied} (理论 V*D = {V * D})")
print("is same object:", same_obj, "| same storage ptr:", same_ptr)
```

```text
logits shape: (1, 5, 128)
前 4 位最大差异 (应为 0): 0.000e+00
第 5 位最大差异 (应大于 0): 4.925e+01
untied unique params: 116992
tied   unique params: 108800
参数减少量: 8192 (理论 V*D = 8192)
is same object: True | same storage ptr: True
```

这里有一个工程细节值得记住：如果直接用 `sum(p.numel() for p in model.parameters())`，PyTorch 的 `parameters()` 会按默认去重（因为 `lm_head.weight` 与 `tok_emb.weight` 是同一 `Parameter` 对象）；但用 `untyped_storage().data_ptr()` 去重检验更严格，可以直接排除“两个不同 `Parameter` 对象恰好指向同一块内存”的误判。

> [!tip]- 随堂动手 · 先预测 → 改一行代码 → 看输出 → 解释原因
> 在上面 `MiniGPT.__init__` 里，把 `self.lm_head.weight = self.tok_emb.weight` 注释掉（或把调用改为 `tie_weights=False`），再运行一遍：
> **先预测**：`tied unique params`、`参数减少量`、`is same object` 和 `same storage ptr` 分别会变成什么？如果改为 `self.lm_head.weight.data.copy_(self.tok_emb.weight.data)` 呢？
>
> **对照结果与原因**：
> - 取消绑定后，`unique params` 会从 `108800` 涨回 **`116992`**（多出 `V * D = 128 * 64 = 8192`），`is same object` 与 `same storage ptr` 都会变成 **`False`**。
> - 如果误写成 `.copy_()`，只是拷贝了初始化数值，两块底层存储仍然独立，`same storage ptr` 依然是 `False`，训练中梯度不会同步，参数量也不会减少。

---

## 5　篇末自检题

> [!question]- 自检 1 · 为什么 `MiniGPT` 中 `lm_head = nn.Linear(d_model, vocab_size, bias=False)` 可以直接把 `.weight` 绑定到 `tok_emb.weight`？
> `nn.Embedding(vocab_size, d_model)` 的权重形状是 `(vocab_size, d_model)`；`nn.Linear(d_model, vocab_size, bias=False)` 的权重形状同样是 `(vocab_size, d_model)`。两者形状一致且没有偏置项阻挡，可直接共享同一个 `Parameter` 对象及底层 `untyped_storage`。

> [!question]- 自检 2 · `CausalSelfAttention` 的 `causal_mask` 应该用 `register_buffer` 还是 `nn.Parameter` 注册？
> 用 `register_buffer`。因果掩码是固定的下三角布尔矩阵，不需要求导和被优化器更新；注册为 `Buffer` 可以让它随模型 `.to(device)` 迁移设备，并保存在 `state_dict` 中，但不会进入 `parameters()`。

> [!question]- 自检 3 · 在 `Next-Token Prediction` 中，把 `logits` 展平后传入 `F.cross_entropy`，为什么模型 `forward` 末尾绝不能提前加 `Softmax`？
> `F.cross_entropy` 内部已经融合了数值稳定的 `log_softmax` 与负对数似然。如果提前做了 `Softmax`，就会对概率再做一次 `log_softmax`，不仅数值错误，还会破坏交叉熵联合梯度 $(P - Y_{\text{onehot}})/N$。

> [!question]- 自检 4 · 相比词级分词，BPE 在面对“未见过的派生词”与“词表爆炸”时各自怎么缓解？
> 词表通过固定合并轮数控制在适中大小（例如 GPT-2 的 `50257`），避免了词表爆炸；遇到训练集中没出现过的词时，BPE 可以将其拆分为若干高频子词或退回基础字符/字节，不会丢失信息变成 `<UNK>`。

---

## 本篇收束与下文衔接

本篇完成了从“二元字典查表失效”到组装 `MiniGPT` 的全部关键积木：我们把文本生成改写成错位一位的逐位置分类（`Next-Token Prediction`），手写并验证了一轮 BPE 子词合并压缩，移除 Encoder 与 Cross-Attention 搭出 Decoder-only 的 `MiniGPT`，并实测确认了 `causal_mask` 的零未来泄漏与 Weight Tying 的存储共享。

结构拼好了，但两个关键问题还没解决：第一，如何把长文本无泄漏地切成训练/验证滑窗并在 CPU 上实际训通模型？第二，拿到预测概率分布后，如果每次都只挑概率最大的那个词（贪心解码），为什么生成文本容易陷入死循环重复？下一篇将训练 MiniGPT、定量对比三种采样解码策略，并与真实 GPT-2 做完整架构对照。

---

[[P4_03 因果掩码、Encoder-Decoder 与 Transformer 三大架构]] ← [[00 总览与学习地图|学习地图]] → [[P5_02 训练 MiniGPT、采样解码与 GPT-2 架构对照]] ｜ [[98 原课索引与实验出处]] ｜ [[99 术语与概念速查词典]]
