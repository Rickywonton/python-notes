---
title: P04 迭代器、生成器、异常处理与上下文管理器with
stage: 模块一 · Python 底层逻辑补强
tags: [Python基础, 迭代器, 生成器, yield, 异常处理, 上下文管理器, with]
prerequisites:
  - "[[P03 函数执行机制：作用域LEGB、参数传递、args与kwargs、闭包]]"
lab: stage0_foundation/lab02_oop_magic_and_context.py
course_ref: zh/ch2-fundamentals/ch2.2-ch2.3
---

> [!note] 导航
> 上一篇：[[P03 函数执行机制：作用域LEGB、参数传递、args与kwargs、闭包]] | 返回：[[00 总览与学习地图]] | 下一篇：[[O01 从字典和函数到第一个类]]
> 配套代码：`pytorch_camp/stage0_foundation/lab02_oop_magic_and_context.py`（`NoGradContext`、`PairSequence`）

# P04 迭代器、生成器、异常处理与上下文管理器 with

在 PyTorch 训练循环里，你每天都会写出像下面这样短短 4 行的黄金模板：

```python
for batch_x, batch_y in dataloader:
    with torch.no_grad():
        preds = model(batch_x)
```

短短 4 行代码，背后其实同时动用了 Python 最精妙的三个机制：
1. `for ... in dataloader` 背后运转的**迭代器协议（Iterator Protocol）**；
2. 为什么 `DataLoader` 和 `model.parameters()` 即使面对上百 GB 的数据或上亿参数也不会瞬间撑爆内存？（**惰性求值 & 生成器 `yield`**）；
3. `with torch.no_grad():` 凭什么能保证即便中间算炸报错了，梯度模式依然能够完美复原？（**异常处理 `try/finally` & 上下文管理器**）。

---

## 1. `for x in obj:` 背后究竟发生了什么？

很多新手以为 `for` 循环是靠下标 `i = 0, 1, 2...` 去 `obj[i]` 取数的——**完全不是！**（不然没有下标的 `set` 和 `dict` 根本没法用 `for` 遍历！）

Python 的 `for` 循环是一台只认**迭代器协议**的机器。当你写：

```python
for x in obj:
    do_something(x)
```

Python 解释器会在底层把它**精准翻译**成下面这段等价代码：

```python
it = iter(obj)          # 1. 先向 obj 要一个“书签管理员”（调用 obj.__iter__()）
while True:
    try:
        x = next(it)    # 2. 不断向管理员要“下一个”（调用 it.__next__()）
    except StopIteration:
        break           # 3. 管理员抛出 StopIteration 信号 -> 正常跳出循环！
    do_something(x)
```

### 彻底分清两个概念：Iterable（可迭代对象） vs Iterator（迭代器）

可以用“**一本书**”和“**夹在书里的书签**”来作比喻：

| 概念 | 类比 | 必须拥有的方法 | 特点与寿命 | 典型例子 |
| :--- | :--- | :--- | :--- | :--- |
| **可迭代对象 (Iterable)** | **一本书** | `__iter__()`（或实现了序列协议 `__len__` + `__getitem__`） | 本身**不记录读到第几页**；每次调 `iter(book)` 都给你发一个从第 1 页开始的新书签，所以**可以反复 `for` 很多次** | `list`, `tuple`, `dict`, `str`, `range`, PyTorch `Dataset` |
| **迭代器 (Iterator)** | **书签** | `__iter__()`（返回自身）**且** `__next__()` | 记录当前读到哪一页；调一次 `next(it)` 往前翻一页；**翻到底后就耗尽作废**，再要就一直抛 `StopIteration`！ | `iter([1,2])`, 文件对象 `f`, 生成器对象, `enumerate(...)`, `zip(...)` |

> [!warning] 新手高频踩坑：为什么 `zip` 或生成器遍历一次就“空”了？
> ```python
> pairs = zip([1, 2], ["a", "b"])
> print(list(pairs))  # [(1, 'a'), (2, 'b')]
> print(list(pairs))  # []  <-- 第二次竟然变空了！
> ```
> 因为 `zip(...)` 返回的是一个**一次性迭代器（书签）**！第一次 `list(pairs)` 把它一路 `next()` 翻到最后一页耗尽了，第二次再遍历它，它立刻抛出 `StopIteration`，所以变成空列表 `[]`。

---

## 2. 生成器（Generator）与 `yield`：把内存开销降到 $O(1)$

假设你要读一个 50 GB 的文本语料文件，或者遍历一个 100 层的神经网络里的全部参数 `model.parameters()`。
如果一次性把所有行或所有参数塞进一个 `list` 再 `return`，内存瞬间就爆了。

于是 Python 发明了**生成器函数**：只要函数体里出现了关键词 **`yield`**，这个函数就不再一次性跑完然后 `return`，而是变成一个**“可暂停的函数工厂”**！

对比普通函数与生成器函数：

```python
# 普通函数：先造出包含 100 万个数字的列表，占满内存，再一次交出
def make_squares_list(n):
    res = []
    for i in range(n):
        res.append(i * i)
    return res

# 生成器函数：遇到 yield 就“暂停并交出一个值”，下次要再继续算！
def make_squares_gen(n):
    print("生成器启动！")
    for i in range(n):
        yield i * i       # <-- 在这里冻结全部局部变量和当前行号！
    print("生成器结束！")
```

### 逐行执行追踪（Line-by-Line Trace）：`yield` 怎么冻结与唤醒？

```python
g = make_squares_gen(3)   # 行 1
a = next(g)               # 行 2
b = next(g)               # 行 3
c = next(g)               # 行 4
d = next(g)               # 行 5
```

| 执行代码 | 底层发生的事情 | 局部变量 `i` 状态 | 返回 / 行为 |
| :--- | :--- | :--- | :--- |
| `g = make_squares_gen(3)` | **一行代码都没执行！** 仅仅造出一个生成器对象（迭代器） | 尚未开始 | 返回 `<generator object>` |
| `a = next(g)` | 从头开跑，打印 `"生成器启动！"`，`i=0`，遇到 `yield 0` **原地冻结栈帧** | 记住 `i=0`、暂停行号 | `a = 0` |
| `b = next(g)` | 从上次 `yield` 下一行恢复！进入下一轮 `i=1`，遇到 `yield 1` **再次冻结** | 记住 `i=1` | `b = 1` |
| `c = next(g)` | 恢复！`i=2`，遇到 `yield 4` **再次冻结** | 记住 `i=2` | `c = 4` |
| `d = next(g)` | 恢复！循环结束，打印 `"生成器结束！"`，函数走到头 | 栈帧彻底销毁 | 抛出 **`StopIteration`** |

此外，把列表推导式的外层方括号 `[]` 换成圆括号 `()`，就是**生成器表达式**：
`total = sum(x * x for x in range(10_000_000))`
它全程只在内存里同时存 **1 个数**，算完一个扔一个，内存占用几乎为零！

---

## 3. 异常处理：`try / except / else / finally` 与 `raise`

写程序不怕出错，最怕“默默算错不吭声”，或者“出错之后现场没收拾干净”。Python 的异常处理机制解决的就是**有序报错**和**强制收尾**。

### 3.1 主动抛错 `raise`（防御性编程）
在 `lab01` 的 `review_python_basics` 和 `lab02` 的 `PairSequence.__init__` 中，你都要写：
```python
if len(xs) != len(ys):
    raise ValueError("xs 与 ys 长度必须一致")
```
为什么不返回 `None` 或打印一句话完事？
因为如果只是 `print("长度不对")` 然后继续往下跑，后面训练半小时才会在莫名其妙的地方崩掉，或者直接悄悄产出垃圾模型！**尽早用 `raise ValueError(...)` 大声报错，是在帮未来的自己省下几小时 Debug 时间。**

### 3.2 `try / except / else / finally` 完整执行路径

```mermaid
flowchart TD
    TRY["执行 try 块代码"] --> ERR{"是否抛出异常?"}
    ERR -- "否 (一切正常)" --> ELSE["执行 else 块 (仅在无异常时跑)"]
    ELSE --> FIN["无论如何必执行 finally 块!"]
    ERR -- "是 (发生异常)" --> EXC{"匹配到对应的 except 吗?"}
    EXC -- "匹配成功" --> HAND["执行 except 块处理错误"]
    HAND --> FIN
    EXC -- "未匹配" --> FIN2["先执行 finally 块! 再把异常继续往外抛"]
```

记住 **`finally` 的铁律**：
**不管 `try` 块是正常运行完、半路 `return` 走了、还是突然炸了未知异常，`finally` 里的代码百分之百一定会执行！**

```python
GRAD_ENABLED = True
prev = GRAD_ENABLED
try:
    GRAD_ENABLED = False
    1 / 0  # 中途炸出 ZeroDivisionError！
finally:
    GRAD_ENABLED = prev  # 即便程序崩溃，这一行也一定先执行，把开关恢复原状！
```

> [!warning] 新手千万别这样写：`except:` 不写异常类型！
> 永远不要写裸的 `try: ... except: pass`！这会把拼写错误（`NameError`）、甚至你按 `Ctrl+C` 强行终止程序的 `KeyboardInterrupt` 全部悄悄吞掉，让你根本不知道程序到底出了什么鬼问题。永远指定具体异常类型，如 `except ValueError as exc:`。

---

> [!tip] 第一次接触下面的类名时，先观察进入和离开 `with` 时发生了什么。等学完 [[O08 让对象支持调用、索引和 with]]，再自己实现 `NoGradContext`。

## 4. 上下文管理器（`with` 语句）：把 `try / finally` 自动化

### 4.1 用计时器观察退出顺序

假设你想测量一段代码的运行时间。把结束时间写在计算的下一行，遇到异常时就会跳过它。用 `with` 可以让计时器在进入时记下起点，在离开时计算耗时。先运行下面的例子，观察「计时结束」和「捕获异常」谁先出现。

```python
from time import perf_counter

class Timer:
    def __enter__(self):
        self.start = perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.elapsed = perf_counter() - self.start
        print("计时结束", exc_type)
        return False

timer = Timer()
try:
    with timer as t:
        print(t is timer)
        int("缺考")
        print("转换成功")
except ValueError:
    print("捕获异常")

print(f"耗时 {timer.elapsed:.6f} 秒")
```

前三行依次输出 `True`、`计时结束 <class 'ValueError'>`、`捕获异常`。最后一行的耗时每次可能不同。把 `"缺考"` 换成 `"90"` 再试一次，这次会先看到「转换成功」，然后看到「计时结束 None」。

| 观察点 | Python 做了什么 |
| --- | --- |
| `with timer as t` | 调用 `timer` 的 `__enter__`，把返回值交给 `t`。这里返回 `self`，所以两个名字指向同一个计时器。只写 `pass` 时，`t` 得到 `None` |
| 正常离开，包括提前 `return` | 调用 `__exit__(None, None, None)`。计时器先记录耗时，函数的调用者随后才能拿到返回值 |
| 异常传出代码块 | `__exit__` 依次收到异常类型、异常对象、回溯对象。本例的 `exc_type` 是 `ValueError`，`exc_value` 保存这次转换失败的信息，`traceback` 记录出错的调用位置 |

**收尾动作和是否继续抛错是两件事。** 计算耗时的语句负责收尾。返回 `False` 或 `None` 会让异常继续传给外层。把返回值改成 `True`，外层就收不到这次异常，程序从整个 `with` 后面继续执行，仍然不会打印「转换成功」。

### 4.2 把进入和退出对应到 `try` 与 `finally`

下面用实验里的 `NoGradContext` 对照两种写法，示意代码只展示控制流程。

```python
with NoGradContext() as ctx:
    do_inference()
```

只要 `__enter__` 成功返回，Python 就会在离开这段代码时调用这层管理器的 `__exit__`。若进入方法本身抛错，这一层还没有成功进入，Python 不会替它调用退出方法。

```python
mgr = NoGradContext()
ctx = mgr.__enter__()            # 1. 进门：保存旧状态、关掉梯度开关，返回值赋给 as 后的变量
handled_by_exit = False
try:
    do_inference()
except BaseException as e:
    handled_by_exit = True       # 异常路径已经安排退出，finally 中无需重复执行
    if not mgr.__exit__(type(e), e, e.__traceback__):
        raise
finally:
    if not handled_by_exit:
        mgr.__exit__(None, None, None)
```

### 4.3 为什么要恢复进入前的状态？

这是 `lab02` 里特意让你思考的问题——看嵌套场景：

```python
# 初始 GRAD_ENABLED = True
with NoGradContext():           # 外层 __enter__: 记住 _prev_mode=True，把全局设为 False
    with NoGradContext():       # 内层 __enter__: 记住 _prev_mode=False，把全局设为 False
        ...
    # 内层 __exit__: 恢复到内层记住的 _prev_mode=False！（此时还在外层保护伞里！）
# 外层 __exit__: 恢复到外层记住的 _prev_mode=True！
```

这里两次调用 `NoGradContext()`，创建了两个对象。内层的 `self._prev_mode` 保存 `False`，外层的保存 `True`。若退出时一律设为 `True`，外层就会过早恢复梯度记录。若两次进入都使用**同一个对象**，单个属性还会被覆盖。参见 [[O08 让对象支持调用、索引和 with#4.8　投篮机试算 · 同一个对象连续进入两层|投篮机试算]]，看看怎样用列表按顺序恢复状态。

---

## 5. 与 PyTorch / 深度学习及 `lab02` 的真实联系

1. **直接通关 `lab02` 的 `NoGradContext`**：
   在 `pytorch_camp/stage0_foundation/lab02_oop_magic_and_context.py` 中：
   - `__enter__` 里声明 `global GRAD_ENABLED`，存下 `self._prev_mode = GRAD_ENABLED`，再把 `GRAD_ENABLED = False`，返回 `self`；
   - `__exit__` 里声明 `global GRAD_ENABLED`，把 `GRAD_ENABLED = self._prev_mode`，返回 `False`（绝不吞掉 `with` 块内部可能抛出的真报错！）。
2. **`model.parameters()` 是生成器**：
   PyTorch 里 `for p in model.parameters():` 遍历的是一个生成器！这意味着如果你不小心写了两遍 `params = model.parameters(); list(params); list(params)`，第二次拿到的是空列表——因为生成器只能消耗一次！
3. **文件读写与设备管理**：
   加载数据集/权重永远写 `with open(path, "r", encoding="utf-8") as f:`，即使中途解析 JSON 报错，文件句柄也一定会被 `__exit__` 安全关闭。

---

## 6. 本节自检题

**第 1 题（`for` 循环底层）**：为什么普通 `dict` 没有数字下标 `d[0]`，却能直接写 `for k in d:`？
<details>
<summary>点击展开解析</summary>

因为 `for` 循环在底层**不依赖整数下标**，它依赖的是 `iter(d)` 返回的迭代器对象！字典实现了 `__iter__()` 方法，会返回一个依次 `next()` 吐出所有 Key 的字典键迭代器，直到遍历完抛出 `StopIteration` 为止。

</details>

**第 2 题（生成器耗尽陷阱）**：下面代码会打印出什么？
```python
def gen():
    yield 10
    yield 20

g = gen()
print(sum(g))
print(sum(g))
```
<details>
<summary>点击展开解析</summary>

第一行输出 `30`；第二行输出 **`0`**！
第一次 `sum(g)` 把生成器 `g` 一路推动到末尾抛出 `StopIteration`，算得 `10 + 20 = 30`。此时生成器 `g` 已经彻底耗尽；第二次 `sum(g)` 再去向 `g` 要元素时，它立刻抛出 `StopIteration`，所以 `sum` 什么都没加到，返回 `0`。

</details>

**第 3 题（`try / finally` 与 `return`）**：下面这个函数会返回 `1` 还是 `2`？屏幕会打印什么？
```python
def test():
    try:
        print("try")
        return 1
    finally:
        print("finally")
        return 2

print("ret =", test())
```
<details>
<summary>点击展开解析</summary>

依次打印 `"try"`、`"finally"`，最终 **`ret = 2`**！
因为 `finally` 拥有“无论发生什么都必须最后执行”的最高优先级：在 `try` 准备 `return 1` 离开函数的最后一毫秒，Python 会强制拦截并先跑 `finally`；而 `finally` 里又写了一个 `return 2`，直接覆盖了原本准备返回的 `1`。（工程中**千万不要**在 `finally` 里写 `return`，极其容易掩盖异常或覆盖真正返回值！）

</details>

**第 4 题（`__exit__` 返回值）**：如果一个上下文管理器的 `__exit__` 返回了 `True`，而 `with` 代码块里执行了 `1 / 0`，外面能捕获到 `ZeroDivisionError` 吗？
<details>
<summary>点击展开解析</summary>

**捕获不到！** 当 `__exit__` 返回真值（`True`）时，是在告诉 Python 解释器：“这个异常已经被我内部妥善处理并吞掉了，不要继续往外抛！”程序会假装什么事也没发生过一样，直接跳出 `with` 块继续往下执行。所以像 `NoGradContext` 这种只负责清理现场的上下文管理器，必须返回 `False`（或什么都不写默认返回 `None`）。

</details>

---

> [!note] 导航与下一步
> 上一篇：[[P03 函数执行机制：作用域LEGB、参数传递、args与kwargs、闭包]] | 返回：[[00 总览与学习地图]] | 下一篇：[[O01 从字典和函数到第一个类]]
> **里程碑**：恭喜补完模块一！现在你已经具备理解 OOP 底层机制的全部前置内功，继续前往模块二并准备拿下 `lab01`！
