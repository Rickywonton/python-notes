---
title: P03 函数执行机制：作用域LEGB、参数传递、args与kwargs、闭包
stage: 模块一 · Python 底层逻辑补强
tags: [Python基础, 函数, 调用栈, LEGB, args与kwargs, 闭包, 装饰器]
prerequisites:
  - "[[P01 变量、对象与内存引用（为什么改b会改a）]]"
  - "[[P02 容器底层逻辑：列表、元组、字典、集合与推导式]]"
lab: stage0_foundation/lab02_oop_magic_and_context.py
course_ref: zh/ch1-introduction/ch1.1-ch1.2
---

> [!note] 导航
> 上一篇：[[P02 容器底层逻辑：列表、元组、字典、集合与推导式]] | 返回：[[00 总览与学习地图]] | 下一篇：[[P04 迭代器、生成器、异常处理与上下文管理器with]]
> 配套代码：`pytorch_camp/stage0_foundation/lab02_oop_magic_and_context.py`（`global GRAD_ENABLED`、`*args, **kwargs` 转发）

# P03 函数执行机制：作用域 LEGB、参数传递、args 与 kwargs、闭包

写简单脚本时，你可能觉得函数就是“把几行代码包起来起个名字”。但一旦你开始看 PyTorch 源码，马上会遇到四种让人发懵的写法：

1. `def forward(self, *args, **kwargs):`——星号和双星号到底在干嘛？
2. 为什么函数里面能读外面的全局变量，但一写 `x += 1` 就突然报 `UnboundLocalError`？
3. `def _backward(): out.grad += ...`——一个定义在函数里面的小函数，为什么外层函数早就结束了，它却还能记住外面的变量？
4. `@torch.no_grad()`——写在函数头上那个 `@` 到底施了什么魔法？

这一篇我们把函数在解释器里的**调用栈（Call Stack）与作用域模型**彻底拆干净。

---

## 1. 调用一个函数时，内存里发生了什么？（调用栈与栈帧）

先看一个最容易迷惑新手的报错现象：为什么忘记写 `return` 时函数会返回 `None`？为什么 `print(x)` 和 `return x` 天差地别？

```python
def bad_add(a, b):
    print(a + b)   # 只是把字符串吐到屏幕上，没给调用者交回结果！

ans = bad_add(2, 3)
print("ans =", ans)  # ans = None！
```

当 Python 执行 `ans = bad_add(2, 3)` 时，解释器内部维持着一个**调用栈（Call Stack）**——你可以把它想象成一叠**盘子**：

1. 最底下是主程序（全局模块）的盘子，叫全局帧（Global Frame）。
2. 一旦调用 `bad_add(2, 3)`，解释器就在栈顶**新压入一个临时盘子**，叫做这个函数的**局部栈帧（Local Stack Frame）**，专门存放本次调用的参数 `a`、`b` 和局部变量。
3. 执行 `return expr` 时，Python 先求出表达式的值，再将它交给调用者。函数执行结束后，本次调用的栈帧退出调用栈。其他对象仍可持有对这次调用中某些数据的引用，第 5 节的闭包就是一个例子。
4. 上面的 `bad_add` 只打印了 5。它走到了函数末尾，隐式返回 `None`，所以 `ans` 得到 `None`。把函数体改为 `return a + b`，才会让 `ans` 得到 5。

---

## 2. 作用域与 LEGB 查找链：`UnboundLocalError` 从何而来？

当你在函数里写了一个变量名 `x`，Python 按什么顺序去找 `x` 指的是哪张标签？

答案是著名的 **LEGB 规则**（由内向外逐层找，找到第一个就停，全没找到就报 `NameError`）：

```mermaid
flowchart LR
    L["L: Local (当前函数局部作用域)"] --> E["E: Enclosing (外层嵌套函数作用域)"]
    E --> G["G: Global (当前 .py 文件模块级全局)"]
    G --> B["B: Built-in (Python内置: len, int, print...)"]
```

但这里隐藏着 Python 新手**最常被坑哭的一条规则**：

```python
GRAD_ENABLED = True  # 全局变量 (G)

def disable_grad():
    # 只是读取完全没问题：Local 没有 -> 找到 Global
    print("当前:", GRAD_ENABLED)

def broken_disable():
    print("修改前:", GRAD_ENABLED)  # 报错！UnboundLocalError！
    GRAD_ENABLED = False            # 原因在这里！
```

为什么仅仅多写了一行 `GRAD_ENABLED = False`，连**上一行**的 `print` 都炸出 `UnboundLocalError: cannot access local variable 'GRAD_ENABLED' where it is not associated with a value`？

**底层真相**：Python 在**编译函数字节码阶段（运行之前！）**就会扫描整个函数体。只要它发现函数体内**任何地方有给 `GRAD_ENABLED` 赋值的动作（`=` 或 `+=`）**，它就会一锤定音：“`GRAD_ENABLED` 是本函数的 **Local 局部变量**！”
于是运行到第一行 `print(GRAD_ENABLED)` 时，Python 只在 Local 栈帧里找，压根不去 Global 找——而此时局部变量还没赋值，直接报错！

### 2.1 内层函数什么时候需要 nonlocal？

裁判把达标线从 10 分调到 15 分。先盖住最后一行的答案，猜一猜内层、外层和模块各自会打印什么。

```python
threshold = 100

def setup():
    threshold = 10

    def update():
        threshold = 15
        print("内层", threshold)

    update()
    print("外层", threshold)

setup()
print("模块", threshold)
```

只改 `update` 函数，在赋值之前加入下表中的声明。每次都从头运行整个代码块。

| 在 `update` 开头写什么 | 内层 | 外层 | 模块 | 哪个名字被赋值 |
| --- | ---: | ---: | ---: | --- |
| 不写声明 | 15 | 10 | 100 | `update` 自己的局部变量 |
| `nonlocal threshold` | 15 | 15 | 100 | 最近一层已经绑定这个名字的外层函数变量 |
| `global threshold` | 15 | 10 | 15 | 模块全局变量 |

**只读取时**，内层写 `print(threshold)` 就能按 LEGB 找到外层的 10。**一旦内层给这个名字赋值**，Python 默认把它当作内层的局部变量。试着将原来的 `threshold = 15` 换成 `threshold += 5`。这次要先读取局部变量的旧值，但它尚未赋值，因而触发 `UnboundLocalError`。在它之前加上 `nonlocal threshold` 就能读到外层的 10，再更新为 15。

`nonlocal` 要求某个外层函数已经为该名字提供绑定。只有模块级同名变量时，写 `nonlocal` 会触发 `SyntaxError`。声明应放在当前函数第一次使用或赋值之前。

### 2.2 判断依据是赋值给谁

假设下表的名字都来自外层函数，目标是让外层看见变化。每行单独考虑。

| 内层函数的语句 | 需要 `nonlocal` 吗 | 原因 |
| --- | --- | --- |
| `count += 1` | 需要 | 把计算结果赋回 `count` |
| `history.append(7)` | 不需要 | 读取列表，调用它的方法 |
| `history[0] = 7` | 不需要 | 修改列表中的一个位置 |
| `history = [7]` | 需要 | 把另一个列表赋给 `history` |
| `history += [7]` | 需要 | 即使列表会原地扩展，增强赋值仍会写回名字 `history` |
| `scores["Bo"] = 16` | 不需要 | 更新字典中的键值 |
| `scorer.call_count += 1` | 不需要 | 写回的是对象属性，`scorer` 仍指向原对象 |

判断时先圈出赋值目标。对外层变量名重新赋值才需要 `nonlocal`。同样的区别也适用于模块变量和 `global`。

---

## 3. 参数传递机制：Pass-by-Object-Reference

Python 的函数参数既不是 C 语言的“值传递”，也不是“引用传递”，官方准确叫法是**按对象引用传递（Pass-by-Object-Reference）**。

本质极其简单：**调用 `func(x)` 时，相当于悄悄在 `func` 的局部栈帧里执行了一次赋值 `形参 = 实参`**（参考 [[P01 变量、对象与内存引用（为什么改b会改a）]]）！

看下面两段代码的对比，就能彻底打通任督二脉：

```python
def try_mutate(lst):
    lst.append(99)     # 动作 1：顺着指针原地改列表内容 -> 外面看得到！

def try_rebind(lst):
    lst = [0, 0, 0]    # 动作 2：只是把局部标签 lst 撕下来贴到新列表 -> 外面完全看不到！

data = [1, 2]
try_mutate(data)
print("mutate 后:", data)  # [1, 2, 99]

try_rebind(data)
print("rebind 后:", data)  # 依然是 [1, 2, 99]！
```

### 逐行执行追踪：`try_rebind(data)` 为什么改不了外面的 `data`？

| 步骤 | 栈帧状态 | 内存中的列表对象 |
| :--- | :--- | :--- |
| 调用前 | 全局帧 `data` -> `0x100` | `0x100: [1, 2, 99]` |
| 进入 `try_rebind(data)` | 局部帧新建参数 `lst = data`，`lst` -> `0x100` | `0x100: [1, 2, 99]` |
| 执行 `lst = [0, 0, 0]` | 堆上新建 `0x200`，把局部帧里的 `lst` 改指 `0x200`；全局 `data` 纹丝不动 | `0x100: [1, 2, 99]`，`0x200: [0, 0, 0]` |
| 函数返回 | 局部帧销毁，`lst` 消失（`0x200` 被回收）；全局 `data` 仍指 `0x100` | `0x100: [1, 2, 99]` |

---

## 4. 位置参数、关键字参数与 `*args` / `**kwargs`

在 `lab02` 的 `BaseLayer.__call__(self, *args, **kwargs)` 里，你会看到这个在 PyTorch 源码里出现频率最高的参数签名。其实星号 `*` 和双星号 `**` 在**定义函数时**和**调用函数时**做的是完全相反的动作：**打包 vs 拆包**！

### 4.1 四种参数传递顺序规则
定义函数时，参数顺序必须严格遵守：
1. 普通位置参数（Positional）：`def f(a, b, ...)`
2. 默认参数（Default）：`bias=0.0`
3. `*args`：把多余的位置参数**打包成一个 `tuple`**
4. `**kwargs`：把多余的关键字参数（`k=v`）**打包成一个 `dict`**

### 4.2 “打包（定义时）” vs “拆包（调用时）”

```python
# 1. 定义时：* 和 ** 负责【打包收拢】所有参数
def wrapper(name, *args, **kwargs):
    print("name  =", name)
    print("args  =", args)    # 元组！比如 (10, 20)
    print("kwargs=", kwargs)  # 字典！比如 {'lr': 0.01, 'momentum': 0.9}

wrapper("SGD", 10, 20, lr=0.01, momentum=0.9)

# 2. 调用时：* 和 ** 负责【拆包展开】把容器打散塞进参数位
def add(a, b, c=0):
    return a + b + c

nums = (3, 4)
opts = {"c": 5}
print(add(*nums, **opts))  # 等价于 add(3, 4, c=5) -> 12!
```

> [!info] 选读 · 下面是类中的方法片段。初读只看 `*args` 和 `**kwargs` 如何转交参数，`self` 和 `__call__` 会在 [[O02 从函数到方法，读懂 self]] 和 [[O08 让对象支持调用、索引和 with]] 中练习。

把这两步合在一起，就是 PyTorch 里无处不在的**透明转发（Forwarding）**写法——我自己不知道底层函数到底要收几个参数，我只负责原封不动转交给它：

```python
def __call__(self, *args, **kwargs):
    self._call_count += 1
    return self.forward(*args, **kwargs)  # 收拢打包后，立刻拆包原样转发！
```

---

## 5. 一等公民、闭包（Closure）与装饰器直觉

### 5.1 函数也是对象（First-Class Function）
在 Python 里，函数和数字、列表一样，也是内存里的对象！写完 `def foo(): ...`，名字 `foo` 只是一张贴在函数对象上的标签。因此：
- 你可以把函数存进变量：`fn = len; fn([1, 2])`；
- 可以把函数当参数传给另一个函数：`sorted(records, key=my_rule)`；
- 甚至可以在函数里面再定义另一个函数，并把它 `return` 出去！

### 5.2 让判断函数记住达标线

每次筛选都要比较分数和达标线。同一场比赛中，分数不断变化，达标线却相同。可以先把 10 交给外层函数，得到一个以后只需要传分数的判断函数。

```python
def make_checker(threshold):
    def check(score):
        return score >= threshold
    return check

normal = make_checker(10)
excellent = make_checker(12)
print(normal(10), excellent(10))  # True False

best = {"Bo": 16, "Chen": 12, "An": 12, "Eve": 0, "Du": 10}

def get_passed(scores, checker):
    return {name: value for name, value in scores.items() if checker(value)}

print(get_passed(best, normal))     # {'Bo': 16, 'Chen': 12, 'An': 12, 'Du': 10}
print(get_passed(best, excellent))  # {'Bo': 16, 'Chen': 12, 'An': 12}
```

按时间顺序读这三步。

1. `make_checker(10)` 创建内部函数。`return check` 把函数本身交给 `normal`。如果写成 `return check()`，Python 会立刻调用它，因为没传分数而报错。
2. 外层函数已经返回。调用 `normal(10)` 时，`score` 来自本次调用的局部作用域 L，`threshold` 来自外层函数的作用域 E。这个函数与它捕获的外层变量构成了**闭包**。
3. `get_passed(best, normal)` 把函数交给筛选逻辑。遍历到 Du 时，`checker(10)` 得到 `True`。换成 `excellent` 就得到 `False`。两次调用 `make_checker` 创建的达标线彼此独立。

**自己观察**　接着运行上例，`print(normal.__code__.co_freevars)` 会显示 `('threshold',)`。这里唯一的自由变量保存在一个变量单元中，`print(normal.__closure__[0].cell_contents)` 会显示 10。平时无需手动访问这些属性。

### 5.3 三个函数如何共享一次比赛的状态？

现在让同一场比赛可以调整达标线，同时记录做了几次判断。下面是独立示例。先预测把达标线调高以后，同一个 12 分是否还达标。

```python
def make_judge(threshold):
    count = 0

    def check(score):
        nonlocal count
        count += 1
        return score >= threshold

    def update(value):
        nonlocal threshold
        threshold = value

    def get_count():
        return count

    return check, update, get_count

check, update, get_count = make_judge(10)
print(check(12))            # True
update(15)
print(check(12))            # False
print(get_count())          # 2

other, change_other, other_count = make_judge(20)
print(other(16))            # False
print(other_count(), get_count())  # 1 2
```

`check` 和 `update` 共享 `threshold`，`check` 和 `get_count` 共享 `count`。闭包保留的是可以继续更新的变量绑定，所以同一个 `check` 能看见新的 15。`get_count` 只读，没有重新赋值，因此省去了 `nonlocal`。若在 `check` 的 `count += 1` 前另加一行 `count = 0` 并删掉对应声明，每次调用都会从零开始，外面的计数就一直是零。

只需固定下限时，给筛选函数传一个数字就足够了。需要切换规则时，传函数更方便。例如给上一节的 `get_passed` 传入 `lambda score: 10 <= score <= 15`，就能找出一个分数区间内的选手。

> [!important] 闭包与 PyTorch 自动微分（Autograd）的秘密！
> 在后续 [[P1_03 手写标量自动微分引擎与 PyTorch Autograd 对照]] 中，每次你算 `c = a * b` 时，MicroTorch 会在 `c` 身上绑一个内层定义的 `_backward()` 函数：
> ```python
> def _backward():
>     a.grad += b.data * out.grad
>     b.grad += a.data * out.grad
> out._backward = _backward
> ```
> 正向计算函数早就结束了，但 `_backward` 作为一个**闭包**，牢牢记住了当初参加运算的 `a`、`b`、`out` 这三个对象！等最后调 `loss.backward()` 时，只需倒序把这一串闭包函数挨个执行一遍，梯度就自动算完了！

### 5.4 从一次计分推导出装饰器

想知道计分函数被调用了几次，可以把「记录次数」与「算分」分别写出来。先不用 `@`，直接看函数对象怎样传递。

```python
from functools import wraps

def count_calls(func):
    count = 0

    @wraps(func)
    def wrapper(*args, **kwargs):
        nonlocal count
        count += 1
        print(func.__name__, "第", count, "次")
        return func(*args, **kwargs)

    return wrapper

def calculate(hit, scale=2, bias=-2):
    return max(0, hit * scale + bias)

calculate = count_calls(calculate)
print(calculate(4))
print(calculate(9, scale=1, bias=-2))
```

```text
calculate 第 1 次
6
calculate 第 2 次
7
```

**装饰时**，先算赋值号右边。`func` 接到原函数，`count` 只初始化一次。外层返回 `wrapper`，名字 `calculate` 从此指向包装函数。闭包仍然保留原函数，因此调用 `func` 能执行原来的公式。

**调用时**，每次进入 `wrapper`，`count` 都增加 1。第二次调用时，`args` 是 `(9,)`，`kwargs` 是 `{"scale": 1, "bias": -2}`。定义时星号收集参数，调用时星号展开参数。原函数算出 7，内层的 `return` 再把 7 交给 `print`。

| 写法 | 如果漏掉会怎样 |
| --- | --- |
| 外层 `return wrapper` | 装饰的结果是 `None`，之后无法调用 `calculate` |
| 内层 `return func(...)` 中的 `return` | 原函数仍然计算，但调用方拿到 `None` |
| `@wraps(func)` | 调用仍能工作，但查看函数名时通常只看到 `wrapper`。`wraps` 还保留文档字符串，并提供指向原函数的 `__wrapped__` |

**换成装饰器语法**　保留上面的导入和 `count_calls` 定义，用以下代码替换原来的 `calculate` 定义及其重新赋值。两种写法选一种，同时使用会包装两次。

```python
@count_calls
def calculate(hit, scale=2, bias=-2):
    return max(0, hit * scale + bias)
```

装饰器接收函数并返回一个要绑定到原名称的对象。这里 `@count_calls` 等价于定义后执行 `calculate = count_calls(calculate)`。装饰实例方法时，先想清楚计数属于整个方法还是每台机器，参见 [[O09 参数登记与模型调用（lab02）#4.1 装饰方法时，调用次数属于谁？|两台计分器的对照实验]]。

### 5.5 带参数的装饰器和多层装饰器

一个例子同时观察两个动作。`check_range(0, 10)` 负责拒绝无效的命中数，`timer` 负责在函数退出时打印耗时。先预测第二次输入 11 时，是否还会打印耗时。

```python
from functools import wraps
from time import perf_counter

def check_range(low, high):
    def decorate(func):
        @wraps(func)
        def wrapper(hit, *args, **kwargs):
            if not low <= hit <= high:
                raise ValueError("命中数超出范围")
            return func(hit, *args, **kwargs)
        return wrapper
    return decorate

def timer(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = perf_counter()
        try:
            return func(*args, **kwargs)
        finally:
            print(f"{func.__name__} 耗时 {perf_counter() - start:.6f} 秒")
    return wrapper

@timer
@check_range(0, 10)
def calculate(hit):
    return max(0, hit * 2 - 2)

for hit in (9, 11):
    try:
        print(calculate(hit))
    except ValueError as error:
        print(error)
```

这里输入的是整数。第一轮先打印耗时，再打印 16。第二轮也先打印耗时，再打印「命中数超出范围」。

| 时机 | 谁接收数据 | 得到什么 |
| --- | --- | --- |
| 读取装饰器表达式 | `check_range(0, 10)` 接收上下界 | 配置好范围的 `decorate` |
| 应用装饰器 | 先用 `decorate` 包装原函数，再用 `timer` 包装检查函数 | 可以理解为 `calculate = timer(check_range(0, 10)(calculate))` |
| 调用 `calculate(11)` | 外层先开始计时，内层检查 11 | 校验抛错，计时器的 `finally` 仍执行，外面的 `except` 接到异常 |

**动手交换两行装饰器**　将 `@check_range(0, 10)` 放在最上方。此时谁先接到 11？范围检查直接抛错，计时器根本没有启动，只有合格输入才会打印耗时。

给实例方法加范围检查时，包装函数的第一个位置参数会收到实例，签名要相应改为 `wrapper(self, hit, *args, **kwargs)`，转发时也要传入 `self`。可在 [[O05 封装与对象协作#3.1 用装饰器检查成绩表|成绩表的装饰器]] 中对照。

**迁移到 PyTorch**　以后遇到 `@torch.no_grad()` 修饰 `evaluate`，先拆成两步理解。`torch.no_grad()` 产生可以装饰函数的对象，然后这个对象接收 `evaluate`。第 4 篇还会用 `with` 演示如何只管理一段代码的进入和退出。

---

## 6. 本节自检题

**第 1 题（LEGB 与 `UnboundLocalError`）**：运行下面代码会发生什么？怎么改才能正常把全局 `count` 加 1？
```python
count = 0
def inc():
    count += 1
inc()
```
<details>
<summary>点击展开解析</summary>

会抛出 `UnboundLocalError: cannot access local variable 'count' where it is not associated with a value`。
因为 `count += 1` 等价于 `count = count + 1`，里面包含对 `count` 的赋值，编译器把 `count` 判定为 `inc` 的局部变量；执行右侧 `count + 1` 时局部变量 `count` 还没被赋值，所以报错。
修法：在函数第一行加上 `global count`。

</details>

**第 2 题（值与引用追踪）**：下面这段代码输出什么？
```python
def modify(nums, val):
    nums.append(val)
    val = 999

arr = [1, 2]
x = 10
modify(arr, x)
print(arr, x)
```
<details>
<summary>点击展开解析</summary>

输出：`[1, 2, 10] 10`。
`arr` 指向的列表在 `modify` 中通过 `.append(val)` 被原地修改，所以外面变成 `[1, 2, 10]`；而 `val = 999` 只是把局部参数 `val` 重新绑定到新整数 `999`，完全不影响外面的 `x`。

</details>

**第 3 题（`*args` 与 `**kwargs`）**：如果把 `(10, 20)` 传给 `def f(*args):`，在函数内部 `args` 是什么类型？如果写 `f(*(10, 20))` 呢？
<details>
<summary>点击展开解析</summary>

- 直接调用 `f((10, 20))`：整个 `(10, 20)` 被当成**第 1 个位置参数**打包进 `args`，所以函数内部 `args == ((10, 20),)`，是一个长度为 1 的嵌套元组！
- 调用 `f(*(10, 20))`：先用 `*` 把元组拆包成两个独立位置参数 `f(10, 20)`，再被形参 `*args` 打包成 `args == (10, 20)`（长度为 2）。

</details>

**第 4 题（闭包延迟绑定经典坑 — 进阶思考）**：下面代码会输出 `[0, 1, 2]` 还是 `[2, 2, 2]`？为什么？
```python
def build_functions():
    funcs = []
    for i in range(3):
        funcs.append(lambda: i)
    return funcs

funcs = build_functions()

print([f() for f in funcs])
```
<details>
<summary>点击展开解析</summary>

输出 **`[2, 2, 2]`**！
同一次 `build_functions()` 创建的三个函数共享外层变量 `i`。调用它们时循环已经结束，`i` 的最终值是 2。若希望得到 `[0, 1, 2]`，可改成 `lambda i=i: i`，每次定义时将当时的值作为默认参数保存。

如果直接把循环写在模块顶层，这三个函数会在调用时查找全局变量 `i`。输出也可能相同，但此时 `i` 来自全局作用域，不能用它演示外层函数的闭包。

</details>

---

> [!note] 导航与下一步
> 上一篇：[[P02 容器底层逻辑：列表、元组、字典、集合与推导式]] | 返回：[[00 总览与学习地图]] | 下一篇：[[P04 迭代器、生成器、异常处理与上下文管理器with]]
