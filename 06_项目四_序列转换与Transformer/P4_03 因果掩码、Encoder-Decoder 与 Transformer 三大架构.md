---
title: "P4_03 因果掩码、Encoder-Decoder 与 Transformer 三大架构"
stage: 模块六 · 项目四：序列转换与 Transformer
tags: [CausalMask, EncoderDecoder, 投篮事件流, Transformer架构, HuggingFace]
prerequisites:
  - "[[P4_02 多头视图变换、位置编码与序列归一化：LayerNorm、RMSNorm 统一视角]]"
course_ref: zh/ch9-attention-and-transformer/ch9.7-ch9.8,ch9.10-ch9.12
---

# P4_03 因果掩码、Encoder-Decoder 与 Transformer 三大架构

> [!note] 项目四 · 第 3 / 3 篇
> [[P4_02 多头视图变换、位置编码与序列归一化：LayerNorm、RMSNorm 统一视角]] ← [[00 总览与学习地图]] → [[P5_01 Next-Token Prediction、分词与权重绑定：从解码器组装 MiniGPT]]
> 配套索引：[[98 原课索引与实验出处]] ｜ [[99 术语与概念速查词典]]

## 承接上篇 · 从双向编码走到自回归序列转换

上一篇组装了双向 `EncoderBlock`，能够并行读懂整条源序列。但要真正生成目标序列，还要跨过最后三步：

| 核心问题 | 本篇解决方案 | 对应小节 |
| --- | --- | --- |
| 训练想一次并行算完所有目标位置，推理却只能看过去，如何避免偷看未来？ | **Causal Mask（因果掩码）**：上三角填 `-inf`，用扰动实验实证零未来泄漏 | 第 1 节 |
| 怎么把编码器、因果解码器与交叉注意力拼在一起并训出可见权重？ | 在本地 CPU 实训微型 `Encoder-Decoder` 完成投篮事件流过滤，核对准确率与交叉注意力矩阵 | 第 2 节 |
| 工程里常听到的 Encoder-only、Encoder-Decoder、Decoder-only 有什么区别？ | 厘清三大架构分工与 Hugging Face `transformers` 接口映射 | 第 3 节 |

---

## 1　因果掩码（Causal Mask）：训练并行与防未来泄漏

在投篮事件流过滤任务中，目标序列是 `["2pt", "3pt", "2pt"]`。推理时模型只能逐个生成：预测第 1 个命中时只看 `<BOS>`，预测第 2 个时只看 `<BOS> 2pt`。但在训练阶段，我们已经拥有完整答案，为了利用矩阵乘法一次并行算出所有位置的损失，会把 `<BOS> 2pt 3pt` 整段同时喂进解码器。

如果不加限制，双向自注意力会让第 2 个位置（下标 1）直接看到第 3、第 4 个位置的未来输入，形成**未来信息泄漏**：训练损失迅速降到接近 0，推理时一旦没有未来答案就彻底失效。

解决办法是在**打分矩阵 `scores`（Softmax 之前）**的上三角（`diagonal=1`）填入负无穷 `-inf`。经过 Softmax 后，$e^{-\infty} = 0$，当前位置分配给所有未来位置的注意力权重精确变为 `0`，同时历史位置的权重仍自动归一化为 `1`。

### 实验：改动第 4 个位置，验证第 2 个位置输出逐位相等

下面构建一个带因果掩码的单层 `CausalSelfAttention`。保持序列前 3 个位置不变，大幅修改**第 4 个位置（下标 3）**的向量，比较前后两次输出差异。

```python
import math
import torch
import torch.nn as nn

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, T, D = x.shape
        Q = self.W_q(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, T, self.n_heads, self.d_k).transpose(1, 2)

        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)  # (B, H, T, T)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        weights = torch.softmax(scores, dim=-1)

        out = (weights @ V).transpose(1, 2).contiguous().view(B, T, D)
        return self.W_o(out), weights

torch.manual_seed(0)
attn = CausalSelfAttention(d_model=8, n_heads=2).double()
x1 = torch.randn(1, 5, 8, dtype=torch.float64)
x2 = x1.clone()
x2[0, 3, :] += 100.0  # 大幅修改第 4 个位置（下标 3）

y1, w1 = attn(x1)
y2, w2 = attn(x2)

print("causal mask weights (head 0):")
print(w1[0, 0].detach().round(decimals=2))
for pos in range(5):
    diff = (y1[0, pos] - y2[0, pos]).abs().max().item()
    print(f"pos {pos + 1} (idx {pos}) max diff: {diff:.2e}")
```

```text
causal mask weights (head 0):
tensor([[1.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.6600, 0.3400, 0.0000, 0.0000, 0.0000],
        [0.2800, 0.4400, 0.2800, 0.0000, 0.0000],
        [0.2800, 0.2500, 0.4100, 0.0600, 0.0000],
        [0.2700, 0.2100, 0.1700, 0.1500, 0.2000]], dtype=torch.float64)
pos 1 (idx 0) max diff: 0.00e+00
pos 2 (idx 1) max diff: 0.00e+00
pos 3 (idx 2) max diff: 0.00e+00
pos 4 (idx 3) max diff: 5.53e+01
pos 5 (idx 4) max diff: 4.10e+01
```

权重矩阵的上三角全部精确为 `0.0000`。修改第 4 个位置（`idx 3`）后，第 1、2、3 个位置的输出差异全部精确为 `0.00e+00`；只有第 4、5 个位置发生变化。这就是零未来泄漏的直接实证。

> [!question]- 思考 · 掩码时如果把上三角填成 `0` 而不是 `-inf`，Softmax 会算出什么？
> 填 `0` 后，$e^0 = 1$，未来位置不仅不会被屏蔽，反而会作为一个中等大小的合法分数参与 Softmax 归一化，分走很大一部分注意力权重，直接造成未来信息泄漏。

---

## 2　本地 CPU 实训完整微型 Encoder-Decoder（投篮事件流转换）

现在将项目四全部组件拼装成一台完整的微型 **Encoder-Decoder Transformer**：
- **源端（Encoder）**：`Token Emb + Pos Emb -> Pre-Norm Bidirectional Self-Attention + FFN`（读取整段源事件流）
- **目标端（Decoder）**：`Token Emb + Pos Emb -> Pre-Norm Causal Self-Attention -> Pre-Norm Cross-Attention (Q 来自解码器, K/V 来自编码器) -> FFN -> Linear`
- **任务规则**：输入不定长投篮事件流（长度 3–6，词表 `["2pt", "miss", "3pt"]`），模型输出**过滤掉 `"miss"` 后的命中事件序列**。例如：
  - 源序列：`["2pt", "miss", "3pt", "miss", "2pt"]`
  - 目标序列（错位 Teacher Forcing）：
    - 解码器输入 `tgt_in`：`["<BOS>", "2pt", "3pt", "2pt"]`
    - 监督标签 `tgt_out`：`["2pt", "3pt", "2pt", "<EOS>"]`
- **填充掩码（Padding Mask）**：变长批次右侧补 `<PAD>`，`CrossEntropyLoss(ignore_index=PAD)` 忽略补齐位置，并在注意力打分中屏蔽 `<PAD>` 键。

本模型运行在纯本地 CPU 上，无需 GPU，几秒内即可收敛到极高准确率，并可打印交叉注意力权重进行肉眼核对。

```python
import math
import random
import torch
import torch.nn as nn

# 词表定义
VOCAB = ["<PAD>", "<BOS>", "<EOS>", "2pt", "miss", "3pt"]
STOI = {tok: i for i, tok in enumerate(VOCAB)}
ITOS = {i: tok for i, tok in enumerate(VOCAB)}
PAD, BOS, EOS = STOI["<PAD>"], STOI["<BOS>"], STOI["<EOS>"]

def make_dataset(n_samples, seed):
    rng = random.Random(seed)
    data = []
    for _ in range(n_samples):
        length = rng.randint(3, 6)
        src = [rng.choice(["2pt", "miss", "3pt"]) for _ in range(length)]
        tgt = [tok for tok in src if tok != "miss"]
        data.append((src, tgt))
    return data

def collate(batch, device="cpu"):
    src_max = max(len(s) for s, _ in batch)
    tgt_max = max(len(t) + 1 for _, t in batch)  # +1 for BOS or EOS
    src_ids = torch.full((len(batch), src_max), PAD, dtype=torch.long, device=device)
    tgt_in = torch.full((len(batch), tgt_max), PAD, dtype=torch.long, device=device)
    tgt_out = torch.full((len(batch), tgt_max), PAD, dtype=torch.long, device=device)
    for i, (s, t) in enumerate(batch):
        src_ids[i, : len(s)] = torch.tensor([STOI[x] for x in s])
        tgt_in[i, : len(t) + 1] = torch.tensor([BOS] + [STOI[x] for x in t])
        tgt_out[i, : len(t) + 1] = torch.tensor([STOI[x] for x in t] + [EOS])
    return src_ids, tgt_in, tgt_out

class MultiHeadAttn(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, q_in, k_in, v_in, key_pad_mask=None, causal=False):
        B, T_q, D = q_in.shape
        T_k = k_in.shape[1]
        Q = self.W_q(q_in).view(B, T_q, self.n_heads, self.d_k).transpose(1, 2)
        K = self.W_k(k_in).view(B, T_k, self.n_heads, self.d_k).transpose(1, 2)
        V = self.W_v(v_in).view(B, T_k, self.n_heads, self.d_k).transpose(1, 2)
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if causal:
            cm = torch.triu(torch.ones(T_q, T_k, dtype=torch.bool, device=q_in.device), diagonal=1)
            scores = scores.masked_fill(cm, float("-inf"))
        if key_pad_mask is not None:
            scores = scores.masked_fill(key_pad_mask[:, None, None, :], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        out = (weights @ V).transpose(1, 2).contiguous().view(B, T_q, D)
        return self.W_o(out), weights

class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.n1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttn(d_model, n_heads)
        self.n2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, x, src_pad_mask):
        h = self.n1(x)
        x = x + self.self_attn(h, h, h, key_pad_mask=src_pad_mask)[0]
        x = x + self.ffn(self.n2(x))
        return x

class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff):
        super().__init__()
        self.n1 = nn.LayerNorm(d_model)
        self.self_attn = MultiHeadAttn(d_model, n_heads)
        self.n2 = nn.LayerNorm(d_model)
        self.cross_attn = MultiHeadAttn(d_model, n_heads)
        self.n3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))

    def forward(self, y, mem, src_pad_mask):
        h = self.n1(y)
        y = y + self.self_attn(h, h, h, causal=True)[0]
        ca_out, ca_w = self.cross_attn(self.n2(y), mem, mem, key_pad_mask=src_pad_mask)
        y = y + ca_out
        y = y + self.ffn(self.n3(y))
        return y, ca_w

class TinySeq2SeqTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=32, n_heads=4, d_ff=64, max_len=16):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.pos = nn.Embedding(max_len, d_model)
        self.enc = EncoderLayer(d_model, n_heads, d_ff)
        self.dec = DecoderLayer(d_model, n_heads, d_ff)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, src_ids, tgt_in):
        src_pad = src_ids == PAD
        pos_s = torch.arange(src_ids.size(1), device=src_ids.device)
        pos_t = torch.arange(tgt_in.size(1), device=tgt_in.device)
        mem = self.enc(self.emb(src_ids) + self.pos(pos_s), src_pad)
        h, ca_w = self.dec(self.emb(tgt_in) + self.pos(pos_t), mem, src_pad)
        return self.head(self.norm(h)), ca_w

    @torch.no_grad()
    def greedy_decode(self, src_tokens, max_new=8):
        self.eval()
        src_ids = torch.tensor([[STOI[t] for t in src_tokens]], dtype=torch.long)
        generated = [BOS]
        last_w = None
        for _ in range(max_new):
            tgt_in = torch.tensor([generated], dtype=torch.long)
            logits, ca_w = self(src_ids, tgt_in)
            next_id = logits[0, -1].argmax().item()
            if next_id == EOS:
                last_w = ca_w[0].mean(dim=0)  # 对各头平均，方便观察对齐
                break
            generated.append(next_id)
            last_w = ca_w[0].mean(dim=0)
        return [ITOS[i] for i in generated[1:]], last_w

torch.manual_seed(42)
train_data = make_dataset(400, seed=1)
test_data = make_dataset(100, seed=99)

model = TinySeq2SeqTransformer(len(VOCAB))
opt = torch.optim.AdamW(model.parameters(), lr=5e-3)
crit = nn.CrossEntropyLoss(ignore_index=PAD)

batch_size = 40
for epoch in range(1, 26):
    model.train()
    random.Random(epoch).shuffle(train_data)
    total_loss = 0.0
    for i in range(0, len(train_data), batch_size):
        src_ids, tgt_in, tgt_out = collate(train_data[i : i + batch_size])
        logits, _ = model(src_ids, tgt_in)
        loss = crit(logits.view(-1, len(VOCAB)), tgt_out.view(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        total_loss += loss.item()
    if epoch in (1, 10, 25):
        print(f"epoch {epoch:2d} | avg loss: {total_loss / (len(train_data) // batch_size):.4f}")

correct = 0
for s, gold in test_data:
    pred, _ = model.greedy_decode(s)
    correct += int(pred == gold)
print(f"test exact match: {correct}/{len(test_data)}")

seen = {tuple(s) for s, _ in train_data}
fresh = [(s, gold) for s, gold in test_data if tuple(s) not in seen]
seen_test = [(s, gold) for s, gold in test_data if tuple(s) in seen]
seen_hits = sum(model.greedy_decode(s)[0] == gold for s, gold in seen_test)
fresh_hits = sum(model.greedy_decode(s)[0] == gold for s, gold in fresh)
unique_fresh = list(dict.fromkeys((tuple(s), tuple(g)) for s, g in fresh))
unique_hits = sum(tuple(model.greedy_decode(list(s))[0]) == g for s, g in unique_fresh)
print(f"seen in train : {seen_hits}/{len(seen_test)}")
print(f"unseen fresh  : {fresh_hits}/{len(fresh)} (unique unseen: {unique_hits}/{len(unique_fresh)})")

sample_src = ["2pt", "miss", "3pt", "miss", "2pt"]
pred, ca_w = model.greedy_decode(sample_src)
print("sample src :", sample_src)
print("sample pred:", pred)
print("cross-attn (avg heads, rows=tgt steps, cols=src positions):")
for row_idx in range(len(pred)):
    vals = [round(v, 5) for v in ca_w[row_idx].tolist()]
    print(f"  step {row_idx + 1} ({pred[row_idx]}): {vals}")
```

```text
epoch  1 | avg loss: 1.0689
epoch 10 | avg loss: 0.0260
epoch 25 | avg loss: 0.0044
test exact match: 96/100
seen in train : 61/61
unseen fresh  : 35/39 (unique unseen: 31/35)
sample src : ['2pt', 'miss', '3pt', 'miss', '2pt']
sample pred: ['2pt', '3pt', '2pt']
cross-attn (avg heads, rows=tgt steps, cols=src positions):
  step 1 (2pt): [0.72, 0.00491, 0.19098, 0.00195, 0.08216]
  step 2 (3pt): [0.29326, 0.24398, 0.22984, 0.01974, 0.21319]
  step 3 (2pt): [0.07565, 0.12311, 0.18268, 0.18912, 0.42945]
```

模型在纯 CPU 上 25 轮训练（约数秒）即完成收敛，**独立随机抽样测试集 100 条序列达到 `96/100`** 完全匹配（不同 CPU 线程调度下浮点累加顺序可能造成轻微波动，例如 `94–96/100`，验收应看指标区间而非某个脆性整数）。

这里必须区分**记忆已见样本 vs 泛化到全新输入**：长度 3–6、词表大小 3 的总序列空间只有 $3^3 + 3^4 + 3^5 + 3^6 = 1080$ 条，独立随机抽取 400 条训练与 100 条测试必然出现大量重叠。拆解后可以看到：
- 落在训练集里的已见样本：`61/61`（全部答对，含记忆成分）；
- 训练集从未见过的全新输入：`35/39`（去重后 `31/35`），说明模型确实学到了一定泛化规律，但也远不是“100 条全未见且 96% 泛化”。

再看交叉注意力权重（对 4 个头取平均，保留 5 位小数）：
- 生成第 1 个命中 `2pt` 时，最大权重落在源位置 `0`（`0.72`，对应第一个 `2pt`），两个 `miss` 位置权重被压得很小（`0.00491` 和 `0.00195`）——**注意它们不是精确的 `0.0`**；
- 生成第 2 个命中 `3pt` 时，4 个头平均后的权重分散在前三个位置及最后一个位置上（`[0.29326, 0.24398, 0.22984, 0.01974, 0.21319]`）。**仅凭多头平均会抹平各头差异，不能直接推断“不同头各自负责对齐目标值与定位计数”；若要解释单头职责，必须分别可视化每个头。**
- 生成第 3 个命中 `2pt` 时，最大权重明显移向源位置 `4`（`0.42945`，对应最后一个 `2pt`）。

> [!tip]- 随堂动手 · 先预测 → 改一行代码 → 看输出 → 解释原因
> 如果把上面打印循环里的 `round(v, 5)` 改成 `round(v, 2)`：
> **先预测**：`step 1` 两个 `miss` 位置（`0.00491`、`0.00195`）会显示成什么？这是否代表模型把它们精确屏蔽成了零？
>
> **对照结果与原因**：`round(v, 2)` 会把它们四舍五入显示为 **`0.0`**，很容易让人误以为“精确压到了 0”。实际上，**只要打分没有被 `masked_fill(..., float("-inf"))` 屏蔽，Softmax 输出在数学上永远严格大于 `0`**（本例只是学习到了很小的权重 `0.00491` 和 `0.00195`）。打印时保留足够小数位，才能区分“近似为 0”和“被掩码精确置 0”。

> [!question]- 思考 · 如果某条源序列全是 `["miss", "miss", "miss"]`，训练时的 `tgt_in` 和 `tgt_out` 分别是什么？
> 过滤后目标列表 `t` 为空 `[]`。错位构造后，`tgt_in` 是 `[<BOS>]`，`tgt_out` 是 `[<EOS>]`。解码器只需要在第 1 步看到 `<BOS>` 后立刻预测 `<EOS>` 并停止生成。

---

## 3　Transformer 三大架构与 Hugging Face `transformers` 接口映射

同一套注意力与归一化组件，按“是否需要双向编码、是否需要交叉注意力、是否加因果掩码”组合出三大主流架构：

| 架构类型 | 核心组件 | 注意力掩码 | 典型任务 | 代表模型 | Hugging Face 常用类 |
| --- | --- | --- | --- | --- | --- |
| **Encoder-only** | 只有编码器 | 双向 Self-Attention（仅屏蔽 PAD） | 文本分类、情感分析、实体识别、语义检索 | BERT、RoBERTa | `AutoModel`、`AutoModelForSequenceClassification` |
| **Encoder-Decoder** | 编码器 + 解码器 | 编码双向 + 解码因果 + Cross-Attention | 机器翻译、摘要、格式/事件流转换 | T5、BART | `AutoModelForSeq2SeqLM` |
| **Decoder-only** | 只有解码器 | 因果 Self-Attention（无 Cross-Attention） | 对话、代码生成、通用文本续写 | GPT、Llama、Qwen | `AutoModelForCausalLM` |

### 原课接口对照（无需联网下载权重）

实际工程中使用 Hugging Face `transformers` 调用预训练模型时，字段名与本篇手写代码是一一对应的：

| 本篇手写代码 | Hugging Face `transformers` 对应概念 | 作用 |
| --- | --- | --- |
| `STOI` / `ITOS` | `AutoTokenizer` | 文本与 token ID 序列互转 |
| `src_ids` / `tgt_in` | `input_ids` / `decoder_input_ids` | 整数编号张量 `(B, T)` |
| `~(src_ids == PAD)` | `attention_mask` | `1` 表示有效 token，`0` 表示 `<PAD>`（注意极性与本篇 `masked_fill` 的布尔 `True=屏蔽` 相反） |
| `model(...)[0]` | `outputs.logits` | 每个位置的词表打分 `(B, T, V)` |
| `greedy_decode` 循环 | `model.generate(...)` | 封装自回归解码与停止条件 |

> [!note] 关于原课 `Ch9.9 KV Cache` 的安排
> 原课 `Ch9.9` 在此处提前介绍了 `KV Cache`。观察上面 `greedy_decode` 里的 `for _ in range(max_new):` 循环可以看到：每生成一个新 token，代码都把 `generated` 整段前缀重新喂进模型重算。为了先在纯正语境里建立直觉，本项目四不展开缓存工程；等到项目五搭完 `MiniGPT`、在 [[P6_01 KV Cache、显存账本与 FlashAttention 分块在线 Softmax]] 中实际量化重复前缀计算成本时，再正式引入 `KV Cache`。

> [!question]- 思考 · “判断一段比赛解说是正面还是负面情绪”与“把中文战报翻译成英文”，分别优先选用哪类架构？
> 情绪分类需要综合整段文字的全局语义并输出单个类别，优先选 **Encoder-only**；中译英属于源序列到目标序列的转换，历史上常选 **Encoder-Decoder**（现代通用大模型也可用 **Decoder-only** 通过指令提示完成）。

---

## 4　留给下篇的问题与自检

项目四至此闭环：我们已经亲手从定长压缩瓶颈一路走到多头注意力、位置编码、五种归一化统一视角、因果掩码，并在 CPU 上训通了完整的 Encoder-Decoder 序列转换器。

如果拿掉 Encoder 和 Cross-Attention，只留下**因果解码器（Decoder-only）**，把任务从“转换投篮事件流”换成“只给一段开头、不断续写下一个 token”，就进入了项目五的 `MiniGPT`。下一篇 [[P5_01 Next-Token Prediction、分词与权重绑定：从解码器组装 MiniGPT]] 将正式起步。

> [!question]- 自检 1 · 在 `CausalSelfAttention` 中，为什么必须用 `torch.triu(..., diagonal=1)` 而不是 `diagonal=0`？
> `diagonal=0` 会把主对角线也标为 `True` 并填成 `-inf`，导致当前位置连**自己本身**都看不到。第 0 行所有位置都会是 `-inf`，Softmax 会算出 `NaN`。使用 `diagonal=1` 保留主对角线及左下角，允许看到自己与全部历史位置。

> [!question]- 自检 2 · `tiny_seq2seq` 训练时用 `tgt_in = [<BOS>, y1, y2]` 和 `tgt_out = [y1, y2, <EOS>]` 错位构造有什么作用？
> 这叫 Teacher Forcing。它让模型在第 `t` 步根据已知前缀 `<BOS>, y1, ..., y_{t-1}` 预测下一个词 `y_t`，所有位置能在一次前向中并行计算交叉熵损失，同时配合因果掩码保证第 `t` 步绝不会看到 `y_t` 本身。

> [!question]- 自检 3 · `CrossEntropyLoss(ignore_index=PAD)` 如果忘记传 `ignore_index=PAD`，会发生什么？
> 模型会把大量梯度花在预测毫无意义的 `<PAD>` 补齐符号上，稀释真正有效 token 的学习信号，还会导致损失数值与评估指标严重失真。

> [!question]- 自检 4 · 相比 `Encoder-Decoder`，`Decoder-only` 架构拿掉了哪些模块？
> 拿掉了整个 **Encoder** 以及解码器块中的 **Cross-Attention** 子层，只保留嵌入层 + 堆叠的因果自注意力与前馈网络层。

---

[[P4_02 多头视图变换、位置编码与序列归一化：LayerNorm、RMSNorm 统一视角]] ← [[00 总览与学习地图]] → [[P5_01 Next-Token Prediction、分词与权重绑定：从解码器组装 MiniGPT]]
配套索引：[[98 原课索引与实验出处]] ｜ [[99 术语与概念速查词典]]
