---
title: "P6_03 推理引擎调度、PagedAttention 与 vLLM 原理"
stage: 模块八 · 项目六：大模型训练与推理工程
tags: [推理引擎, Prefill, Decode, Continuous Batching, PagedAttention, vLLM, 性能评测]
prerequisites:
  - "[[P6_02 大模型训练省显存三件套与分布式并行原理]]"
course_ref: zh/ch16.1, ch18.1
---

# P6_03 推理引擎调度、PagedAttention 与 vLLM 原理

> [!note] 大模型训练与推理工程 · 第 3 / 3 篇
> [[P6_02 大模型训练省显存三件套与分布式并行原理]] ← [[00 总览与学习地图|学习地图]] → [[F01 结课大作业：让投篮机预测下一次命中]]
> 配套索引：[[98 原课索引与实验出处]] ｜ [[99 术语与概念速查词典]]

> [!warning] 硬件边界声明
> 本机运行环境为纯 CPU（PyTorch `2.15.0+cpu`，`cuda: False`）。本篇的**静态批处理浪费计算**、**连续预分配 vs 分页碎片对比**以及**轻量连续批处理 + 分页 KV 调度模拟器**均在本地 CPU 上实测运行；本机未安装且无法运行 GPU 版 vLLM，因此 vLLM 架构分工与接口均为示意说明，所有真实吞吐、延迟（TTFT/TPOT）与加速比**必须在目标 GPU 推理环境下实测**。

## 承接上篇：多请求并发上线后的两个新瓶颈

`P6_01` 用 KV Cache 优化了**单条请求**的自回归解码，`P6_02` 解决了训练期的显存上限。模型训完上线后，成百上千个**到达时间不同、提示词长短不一、生成长度也不可预知**的请求会同时涌入。此时简单地把几条请求打包成一个固定 Batch 会暴露两个严重问题：

1. **算力空转**：短请求生成 2 个词就结束了，却必须占着批次槽位干等最长请求跑完；
2. **显存碎片**：按最大长度连续预分配 KV Cache 会浪费大量未使用的槽位，很快把显存切碎。

### 本篇问题拆解表

| 要解决的问题 | 对应小节 | 本篇验收方式 |
| --- | --- | --- |
| Prefill 和 Decode 两个阶段的硬件瓶颈和指标有什么不同？ | 第 1 节：Prefill vs Decode 与静态批处理浪费 | 用 Python 量化 3 条请求的静态批处理槽位浪费率 |
| 怎么像操作系统管理内存一样消除 KV Cache 内部碎片？ | 第 2 节：Continuous Batching 与 PagedAttention | 对比按 `max_len` 连续预分配 vs 固定 `block_size` 分页分配的槽位利用率 |
| 调度器每轮到底怎么决定准入、执行、分配与释放物理块？ | 第 3 节：本地 CPU 轻量调度模拟器 | 完整打印 3 条长短不一请求在固定每轮 token 预算下的逐轮轨迹 |
| 真实 vLLM 由哪些模块组成？推理评测怎么报数才严谨？ | 第 4 节：vLLM 架构与评测规范 | 梳理组件职责、离线/在线接口示意与 4 项必须分开报告的评测指标 |

---

## 1　Prefill 与 Decode 两阶段特征及静态批处理浪费（`Ch16.1`）

大模型服务一次用户请求分为两个计算特征截然不同的阶段：

| 阶段 | 做什么 | 每次前向处理的 token 数 | 主要瓶颈 | 决定哪个核心延迟指标 |
| --- | --- | :---: | --- | --- |
| **Prefill（预填充）** | 一次性并行算完整个 prompt 并写入初始 KV Cache | 整段 prompt 长度 $T_{\text{in}}$ | **计算密集（Compute-Bound）** | **TTFT**（Time To First Token，首字延迟） |
| **Decode（逐词解码）** | 每次只喂进刚生成的 1 个 token，读全部模型权重与历史 KV Cache | 每条请求仅 **1** 个 | **访存密集（Memory-Bound）** | **TPOT**（Time Per Output Token，单字生成延迟） |

正是因为 Decode 阶段每步只算 1 个 token、却要把整套模型权重搬进计算单元一次，**提高批大小（把多条请求的 Decode 凑到同一轮）** 就能让同一份权重同时服务多条请求，摊薄访存成本。

但如果采用**静态批处理（Static Batching）**——一次把 3 条请求绑死在同一批次里，直到最长的请求结束才释放整批——长短不一就会造成大量无效空转：

```python
requests = [
    {"id": "R1", "output_len": 2},
    {"id": "R2", "output_len": 5},
    {"id": "R3", "output_len": 10},
]

max_out = max(r["output_len"] for r in requests)
total_slots = max_out * len(requests)
useful_slots = sum(r["output_len"] for r in requests)
wasted_slots = total_slots - useful_slots

print(f"static batch rounds : {max_out}")
print(f"total decode slots  : {total_slots}")
print(f"useful decode slots : {useful_slots}")
print(f"wasted decode slots : {wasted_slots} ({wasted_slots / total_slots * 100:.1f}%)")
```

```text
static batch rounds : 10
total decode slots  : 30
useful decode slots : 17
wasted decode slots : 13 (43.3%)
```

哪怕只有 3 条请求，静态批处理里也有 **43.3%** 的 Decode 槽位在空转（等待 `R3` 跑完）。如果其中混入一条要生成 500 词的请求，其他短请求的延迟和系统吞吐都会被严重拖垮。

> [!question]- 思考 · 为什么不把 Prefill 和 Decode 分开看，只报告一个「平均延迟」？
> 因为用户体验由两件事分别决定：用户点下发送后要等多久看到第一个字（TTFT，受 Prefill 和排队影响），以及开始吐字后每两个字之间卡不卡（TPOT，受 Decode 访存和批内竞争影响）。把两者揉成一个平均值会彻底掩盖长 prompt 阻塞短请求吐字的问题。

---

## 2　Continuous Batching 与 PagedAttention（`Ch16.1, Ch18.1`）

### 2.1 连续批处理（Iteration-Level Scheduling）

**Continuous Batching（连续批处理 / 迭代级调度）** 把调度粒度从「整批」缩小到「**单轮（Iteration）**」：每完成一步 forward，调度器立即检查：
- 哪些请求已经生成结束（遇到 EOS 或达到 `output_len`）？**立刻踢出批次并释放资源**；
- 等待队列里有没有新请求、且当前 token 预算与物理 KV 块是否够用？**立刻补进下一轮**。

这样短请求一结束就能腾出槽位，长请求也不会拖死整批。

### 2.2 PagedAttention：借鉴操作系统的虚拟内存页表

传统推理引擎为每条请求预分配一整块**物理上连续**的 KV Cache 缓冲，长度按最大上限 `max_len` 预留。结果会出现两类严重浪费：
- **内部碎片**：请求实际只用了 14 个 token，却预占了 64 个槽位；
- **外部碎片**：不同请求释放后留下的空洞大小不一，加起来够用却拼不出一条连续长空间。

**PagedAttention**（vLLM 的核心设计）直接借鉴了操作系统的**虚拟内存与分页机制**：
1. 把 GPU 上的 KV 显存统一切成固定大小（如每块 `block_size` 个 token）的**物理块（Physical Block）**，用空闲块池管理；
2. 每条请求维护一张**逻辑块 → 物理块**的映射表（**Block Table / 页表**）；
3. 物理块在显存里**不需要连续**，请求每多生成到需要新块时才按需申请 1 个物理块，完成即全部归还给空闲池。

因此每条请求最多只浪费**最后一个未满块**里的 `block_size - 1` 个槽位。下面用 Python 量化对比连续预分配（按 `max_len=32`）和固定 `block_size=4` 分页分配：

```python
import math

reqs = [
    ("R1", 5, 2),   # total = 7
    ("R2", 9, 4),   # total = 13
    ("R3", 4, 6),   # total = 10
]
max_len = 32
block_size = 4

used_tokens = sum(p + o for _, p, o in reqs)
contiguous_alloc = max_len * len(reqs)
paged_blocks = sum(math.ceil((p + o) / block_size) for _, p, o in reqs)
paged_alloc = paged_blocks * block_size

print(f"actual KV tokens        : {used_tokens}")
print(f"contiguous reserved     : {contiguous_alloc} (waste={contiguous_alloc - used_tokens}, {(1 - used_tokens / contiguous_alloc) * 100:.1f}%)")
print(f"paged reserved (blk={block_size})  : {paged_alloc} ({paged_blocks} blocks, waste={paged_alloc - used_tokens}, {(1 - used_tokens / paged_alloc) * 100:.1f}%)")
```

```text
actual KV tokens        : 30
contiguous reserved     : 96 (waste=66, 68.8%)
paged reserved (blk=4)  : 36 (9 blocks, waste=6, 16.7%)
```

> [!question]- 思考 · 那是不是把 `block_size` 设成 `1` 就能把内部碎片降到 `0`？
> 虽然碎片会变成 `0`，但 `block_size=1` 会带来两个工程代价：① 页表长度飙升，管理与索引查找开销变大；② GPU 读取 KV Cache 时每次只搬 1 个 token 的零散数据，无法利用连续访存带宽。实际引擎通常选择如 `16` 或 `32` 这样的折中块大小。

---

## 3　本地 CPU 实测：轻量连续批处理与分页 KV 调度模拟器

下面在本地 CPU 上写一个**纯逻辑调度模拟器**（不依赖 GPU），包含：
- `BlockManager`：管理固定总数 `num_blocks`、块大小 `block_size` 的物理页块池与每条请求的 `block_table`（按需扩容、完成即释放）；
- `ContinuousBatchScheduler`：维护 `waiting` 队列与 `running` 集合，在固定每轮 token 预算 `max_tokens_per_step` 下，优先推进运行中请求的 Decode（每条占 1 token 预算），再用剩余预算准入新请求的 Prefill（只有完整剩余预算足够且空闲物理块足够时准入）。

让我们真实跑一遍 3 条长短不一的请求（`R1` 在第 0 轮到达、`R2` 在第 0 轮到达、`R3` 在第 2 轮到达），观察每一轮的调度轨迹与页表释放情况：

```python
import math
from dataclasses import dataclass, field
from typing import Dict, List

@dataclass
class Request:
    rid: str
    arrival: int
    prompt_len: int
    output_len: int
    prefilled: bool = False
    generated: int = 0
    finish_step: int = -1
    kv_len: int = 0

    @property
    def done(self) -> bool:
        return self.prefilled and self.generated >= self.output_len

class BlockManager:
    def __init__(self, num_blocks: int, block_size: int):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.free_blocks: List[int] = list(range(num_blocks))
        self.block_tables: Dict[str, List[int]] = {}

    def blocks_needed_for(self, rid: str, add_tokens: int, cur_kv_len: int) -> int:
        cur_blocks = len(self.block_tables.get(rid, []))
        target_blocks = math.ceil((cur_kv_len + add_tokens) / self.block_size)
        return max(0, target_blocks - cur_blocks)

    def can_allocate(self, rid: str, add_tokens: int, cur_kv_len: int) -> bool:
        return self.blocks_needed_for(rid, add_tokens, cur_kv_len) <= len(self.free_blocks)

    def allocate(self, rid: str, add_tokens: int, cur_kv_len: int) -> List[int]:
        need = self.blocks_needed_for(rid, add_tokens, cur_kv_len)
        table = self.block_tables.setdefault(rid, [])
        newly = []
        for _ in range(need):
            bid = self.free_blocks.pop(0)
            table.append(bid)
            newly.append(bid)
        return newly

    def free(self, rid: str) -> List[int]:
        released = self.block_tables.pop(rid, [])
        self.free_blocks.extend(released)
        return released

    @property
    def used_count(self) -> int:
        return self.num_blocks - len(self.free_blocks)

def run_simulation(reqs: List[Request], num_blocks=10, block_size=4, max_tokens_per_step=8):
    # 准入校验：无 Chunked Prefill 时，单条 prompt 不能超过每步预算或总物理块容量
    for r in reqs:
        if r.prompt_len > max_tokens_per_step:
            raise ValueError(
                f"请求 {r.rid} 的 prompt_len={r.prompt_len} 超过每轮预算 max_tokens_per_step={max_tokens_per_step}，"
                "未开启 Chunked Prefill 时无法调度。"
            )
        req_blocks = math.ceil(r.prompt_len / block_size)
        if req_blocks > num_blocks:
            raise ValueError(
                f"请求 {r.rid} 的 Prefill 需要 {req_blocks} 个物理块，超过总块数 num_blocks={num_blocks}。"
            )

    bm = BlockManager(num_blocks=num_blocks, block_size=block_size)
    pending = sorted(reqs, key=lambda r: (r.arrival, r.rid))
    waiting: List[Request] = []
    running: List[Request] = []
    step = 0
    total_budget_used = 0

    print(f"Config: num_blocks={num_blocks}, block_size={block_size}, token_budget/step={max_tokens_per_step}")
    while pending or waiting or running:
        # 1. 新到达请求入队
        while pending and pending[0].arrival <= step:
            waiting.append(pending.pop(0))

        budget = max_tokens_per_step
        actions = []
        step_used_tokens = 0

        # 2. 优先调度运行中请求的 Decode（每次 1 token）
        for r in list(running):
            if budget >= 1 and bm.can_allocate(r.rid, 1, r.kv_len):
                bm.allocate(r.rid, 1, r.kv_len)
                r.kv_len += 1
                r.generated += 1
                budget -= 1
                step_used_tokens += 1
                actions.append(f"{r.rid}:D({r.generated}/{r.output_len})")

        # 3. 用剩余预算和空闲物理块准入等待队列的 Prefill
        #    真实推理中 Prefill 会同时产出第 1 个输出 token（generated = 1）
        remaining_waiting = []
        for r in waiting:
            if budget >= r.prompt_len and bm.can_allocate(r.rid, r.prompt_len, 0):
                bm.allocate(r.rid, r.prompt_len, 0)
                r.kv_len = r.prompt_len
                r.prefilled = True
                r.generated = 1
                budget -= r.prompt_len
                step_used_tokens += r.prompt_len
                running.append(r)
                actions.append(f"{r.rid}:P({r.prompt_len})->1/{r.output_len}")
            else:
                remaining_waiting.append(r)
        waiting = remaining_waiting

        total_budget_used += step_used_tokens
        peak_blocks_this_step = bm.used_count

        # 4. 完成的请求立刻踢出并释放物理块
        freed_info = []
        still_running = []
        for r in running:
            if r.done:
                r.finish_step = step
                released = bm.free(r.rid)
                freed_info.append(f"{r.rid}->{released}")
            else:
                still_running.append(r)
        running = still_running

        if not actions and not freed_info and not pending:
            raise RuntimeError("调度器进入无法推进状态：检查预算或总块数配置")

        tables_snapshot = {k: list(v) for k, v in sorted(bm.block_tables.items())}
        print(
            f"step {step:02d} | ops={actions} | tok={step_used_tokens}/{max_tokens_per_step} "
            f"| blk_used={peak_blocks_this_step}/{num_blocks} | freed={freed_info} | active_tables={tables_snapshot}"
        )
        step += 1

    print("\n=== Summary ===")
    for r in sorted(reqs, key=lambda x: x.rid):
        print(f"{r.rid}: arrival={r.arrival}, prompt={r.prompt_len}, out={r.output_len}, finish_step={r.finish_step:02d}")
    print(f"total steps: {step} | avg token budget utilization: {total_budget_used / (step * max_tokens_per_step) * 100:.1f}%")

requests = [
    Request("R1", arrival=0, prompt_len=5, output_len=2),
    Request("R2", arrival=0, prompt_len=6, output_len=4),
    Request("R3", arrival=2, prompt_len=4, output_len=3),
]
run_simulation(requests, num_blocks=10, block_size=4, max_tokens_per_step=8)
```

```text
Config: num_blocks=10, block_size=4, token_budget/step=8
step 00 | ops=['R1:P(5)->1/2'] | tok=5/8 | blk_used=2/10 | freed=[] | active_tables={'R1': [0, 1]}
step 01 | ops=['R1:D(2/2)', 'R2:P(6)->1/4'] | tok=7/8 | blk_used=4/10 | freed=['R1->[0, 1]'] | active_tables={'R2': [2, 3]}
step 02 | ops=['R2:D(2/4)', 'R3:P(4)->1/3'] | tok=5/8 | blk_used=3/10 | freed=[] | active_tables={'R2': [2, 3], 'R3': [4]}
step 03 | ops=['R2:D(3/4)', 'R3:D(2/3)'] | tok=2/8 | blk_used=4/10 | freed=[] | active_tables={'R2': [2, 3], 'R3': [4, 5]}
step 04 | ops=['R2:D(4/4)', 'R3:D(3/3)'] | tok=2/8 | blk_used=5/10 | freed=['R2->[2, 3, 6]', 'R3->[4, 5]'] | active_tables={}

=== Summary ===
R1: arrival=0, prompt=5, out=2, finish_step=01
R2: arrival=0, prompt=6, out=4, finish_step=04
R3: arrival=2, prompt=4, out=3, finish_step=04
total steps: 5 | avg token budget utilization: 52.5%
```

这里也对齐了真实 LLM 推理的**首字语义**：Prefill 在计算完整段 prompt 的最后一步 logits 时就已经采样出第 `1` 个输出 token（`generated = 1`），因此总输出长度为 `K` 的请求会经历 `1` 步 Prefill + `K - 1` 步 Decode（若 `output_len == 1`，Prefill 结束当轮即完成）。

从逐轮轨迹里可以亲眼看到 PagedAttention 和连续批处理的协作细节：
- `step 00`：`R1` 吃掉 5 个 token 预算做 Prefill 并产出第 1 个输出 token（`1/2`），物理块占用 `[0, 1]`；`R2` 的 prompt 为 `6`，剩余预算 `3` 不够，留在等待队列；
- `step 01`：`R1` 推进最后 1 步 Decode（`2/2`）后立刻完成并归还物理块 `[0, 1]` 到空闲池队尾；同一轮剩余预算 `7` 刚好装下 `R2` 的 Prefill（`6`，产出 `1/4`），`R2` 立即并入运行批并申请 `[2, 3]`；
- `step 02`：`R2` 推进 `2/4`，`R3` 到达并完成 Prefill（产出 `1/3`）申请 `[4]`；
- `step 03`：`R3` 跨过 `block_size=4` 边界，从空闲池队头拿到新块 `5`（页表 `[4, 5]`）；而 `R1` 释放的 `[0, 1]` 已在空闲池队尾就绪，可供后续新请求复用；
- `step 04`：`R2` 跨过 `8` 个 token 边界，拿到物理块 `6`（页表 `[2, 3, 6]`），**逻辑上相邻的第 0、1、2 块对应物理块 `2, 3, 6`**，不需要连续大块内存；同轮 `R2` 与 `R3` 同时完成，物理块全部归还，`active_tables` 清空。

> [!tip] 随堂动手 · 先预测 → 改一行代码 → 看输出 → 解释原因
> 1. **先预测**：在 `max_tokens_per_step=8` 下，如果把 `R1` 的 `prompt_len` 改成 `9`（且不开启 Chunked Prefill），没有准入校验的调度器会发生什么？加上本节准入校验后呢？
> 2. **改一行代码**：将 `Request("R1", arrival=0, prompt_len=5, output_len=2)` 改为 `prompt_len=9` 并重跑。
> 3. **看输出**：立即抛出 `ValueError: 请求 R1 的 prompt_len=9 超过每轮预算 max_tokens_per_step=8，未开启 Chunked Prefill 时无法调度。`
> 4. **解释原因**：不可拆分的长 prompt 永远无法塞进单轮预算 `8`，若不做准入校验，请求会无限滞留在 `waiting` 队列导致死循环或饿死；若把 `num_blocks` 缩得过小触发资源耗尽，则由循环内的死锁守卫主动报错。

*(再次说明：上述模拟器仅验证调度与页表复用逻辑，不代表 GPU 上的真实加速比或吞吐。)*

---

## 4　vLLM 架构分工、接口示意与性能评测规范（`Ch18.1`）

### 4.1 vLLM 核心组件分工

把刚才手写的模拟器对照到工业级推理引擎 **vLLM**，核心架构正好一一对应：

```mermaid
flowchart LR
    Client["请求接入 / API Server"] --> Queue["Waiting 队列"]
    Queue --> Sched["Scheduler (连续批处理)"]
    Sched --> BM["Block Manager (页表与物理块池)"]
    Sched --> Worker["Model Runner / Worker (GPU)"]
    BM --> KV["PagedAttention KV Cache"]
    Worker --> KV
    Worker --> Client
```

| 模块 | 职责 | 对应我们模拟器的部分 |
| --- | --- | --- |
| **API Server / Frontend** | 接收离线批量或在线 HTTP/流式请求，完成分词与结果回传 | `requests` 输入与汇总 |
| **Scheduler（调度器）** | 按迭代决定哪些请求做 Prefill / Decode、何时抢占（Preempt）或逐出 | `run_simulation` 的主循环 |
| **Block Manager（块管理器）** | 维护空闲物理块池、每条请求的 `Block Table` 与 Prefix Caching（共享前缀块） | `BlockManager` 类 |
| **Worker / Model Runner** | 在 GPU 上执行模型前向，调用 PagedAttention 内核按页表读写非连续 KV 块 | （需真实 GPU 环境） |

### 4.2 离线批处理与在线服务接口（局部示意）

以下两段为 **vLLM 官方 API 调用示意**（放在 `text` 块中，本机 CPU 环境不执行）：

```text
# 离线批处理示意（需在安装 vLLM 的 GPU 环境运行）
from vllm import LLM, SamplingParams

llm = LLM(model="Qwen/Qwen2.5-7B-Instruct")
params = SamplingParams(temperature=0.0, max_tokens=128)
outputs = llm.generate(["解释 KV Cache 的作用", "解释 PagedAttention"], params)
for out in outputs:
    print(out.outputs[0].text)
```

```text
# 在线服务示意（OpenAI 兼容 HTTP 接口）
vllm serve Qwen/Qwen2.5-7B-Instruct --host 0.0.0.0 --port 8000
```

### 4.3 严格的推理性能评测规范

对比任何推理优化（是否开 KV Cache、是否换量化、是否升级推理引擎），**绝不能只扔一个模糊的「快了 3 倍」**。一份严谨的评测报告必须同时满足两件事：

**1. 必须固定的实验条件**
- 输入长度（prompt len）与输出长度（output len）分布（最好注明是否含 EOS 早停）；
- 模型精度或量化方式（如 BF16 / FP8 / INT4）；
- 硬件型号、卡数、驱动与推理框架版本号；
- 并发请求数（QPS / Concurrency）以及预热轮数（Warmup）。

**2. 必须分开报告的四项核心指标**

| 指标 | 全称与单位 | 反映什么 |
| --- | --- | --- |
| **TTFT** | Time To First Token（ms / s） | 首字响应快慢（主要由 Prefill 与排队延迟决定） |
| **TPOT** | Time Per Output Token（ms / token） | 逐词吐字流畅度（主要由 Decode 访存与批大小决定） |
| **吞吐量** | Throughput（output tokens/s 或 req/s） | 单位时间内整台机器处理的总工作量 |
| **峰值显存** | Peak GPU Memory（GiB） | 权重 + KV Cache + 临时缓冲是否接近 OOM 边界 |

---

## 5　篇末自检题

> [!question]- 自检 1 · Prefill 和 Decode 分别对应哪个瓶颈？它们各自影响哪一项延迟指标？
> Prefill 一次并行计算整个 prompt，属于**计算密集（Compute-Bound）**，决定 **TTFT**（首字延迟）；Decode 每次只算 1 个新 token 却要读整套权重与历史 KV，属于**访存密集（Memory-Bound）**，决定 **TPOT**（单字生成延迟）。

> [!question]- 自检 2 · Continuous Batching 与 Static Batching 最本质的区别是什么？
> Static Batching 以**整批**为调度单位，短请求结束也必须等最长请求跑完才能释放；Continuous Batching 以**单轮前向（Iteration）**为调度单位，完成的请求立刻释放并由等待队列里的新请求补位。

> [!question]- 自检 3 · PagedAttention 中，「逻辑块连续、物理块不连续」是如何实现的？
> 通过为每条请求维护一张**页表（Block Table）**。逻辑块号按顺序排列（第 0 块、第 1 块……），页表记录每个逻辑块对应的物理块编号（例如 `[4, 0]`）。PagedAttention 内核按页表索引去 GPU 显存的非连续位置读取对应的 `K` 和 `V`。

> [!question]- 自检 4 · 为什么本篇的调度模拟器结果不能作为「vLLM 实机加速比」来汇报？
> 因为本地 CPU 模拟器只验证了**入队、预算分配、页表扩容、释放与复用**的逻辑正确性，没有测量真实的 GPU 算子耗时、HBM 访存带宽、PagedAttention 内核调度开销和 CUDA 显存峰值。

---

## 本篇收束与下文衔接

到这里，六个演进项目（`P1_01` ~ `P6_03`）的全部示范讲义已经完结。我们从写死规则的投篮机出发，一路走过自动微分、张量底层内存、MLP 与 MicroTorch、CNN 与优化算法、Transformer 与 MiniGPT，直到大模型训练与推理工程。

下一篇 [[F01 结课大作业：让投篮机预测下一次命中]] 将离开分步示范，由你独立完成一次端到端的建模、训练、恢复与错例归因。

---

[[P6_02 大模型训练省显存三件套与分布式并行原理]] ← [[00 总览与学习地图|学习地图]] → [[F01 结课大作业：让投篮机预测下一次命中]]
