# 投篮机计分练习 · 从成绩表读懂 Python 函数

每位选手可以投多轮。程序为每轮计算得分，保留个人历史，再按每人的最高分排名。裁判还可以临时试算新规则。下面的例子分别用到伴学知识库 P01–P04 的内容，章节编号沿用原笔记。

## P01 · 分开保存原始记录和成绩单

### 投篮机复盘 · 为什么修改成绩单会改掉原始成绩？

`result["scores"] = scores` 让两个位置引用同一个字典。改成 `scores.copy()` 后，外层字典已经分开。再问一步，Bo 的两份成绩列表是否也分开了？

```python
scores = {"Bo": [6, 16], "Eve": [0]}
shallow = scores.copy()
snapshot = {name: values.copy() for name, values in scores.items()}

print(shallow is scores, shallow["Bo"] is scores["Bo"])    # False True
print(snapshot == scores, snapshot["Bo"] is scores["Bo"])  # True False
shallow["Bo"].append(99)
print(scores["Bo"])     # [6, 16, 99]
print(snapshot["Bo"])   # [6, 16]
```

这张表只嵌套到分数列表，分数本身是数字，所以逐个复制列表就够了。若列表里又放入可变的记录字典，就要重新检查哪些对象需要独立，必要时用 `copy.deepcopy`。同理，给外部返回跳过的行号时，可以用 `skipped_rows.copy()`。

**自测**　将 `shallow["Bo"].append(99)` 换成 `shallow["Bo"] = [99]`，原始成绩会变吗？写入新列表只改了副本里的键值关系，原始字典仍指向旧列表。

## P02 · 排名和达标名单

### 投篮机复盘 · 同分的 An 为什么排在 Chen 后面？

输入顺序是 Chen 在前、An 在后。只按分数排序时，Python 的稳定排序会保留同分选手的原顺序。比赛要求同分按姓名升序，所以还需要第二个排序条件。

```python
best = {"Bo": 16, "Chen": 12, "An": 12, "Eve": 0, "Du": 10}
rows = sorted(best.items(), key=lambda pair: (-pair[1], pair[0]))
top3 = [name for name, score in rows[:3]]
passed = {name: score for name, score in best.items() if score >= 10}
print(top3)    # ['Bo', 'An', 'Chen']
print(passed)  # {'Bo': 16, 'Chen': 12, 'An': 12, 'Du': 10}
```

先比较负分数，分数越高越靠前。比较 `(-12, "An")` 和 `(-12, "Chen")` 时，第一项相等，第二项决定 An 在前。若对整个元组使用 `reverse=True`，姓名顺序也会反转。

**换个条件**　Eve 有一轮有效的 0 分，应计入平均分。达标名单只包含最高分达到 10 分的选手。保留完整的 `best`，单独生成 `passed`，就不会因为筛选名单而改变平均分。

## P03 · 从作用域到装饰器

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

装饰器接收函数并返回一个要绑定到原名称的对象。这里 `@count_calls` 等价于定义后执行 `calculate = count_calls(calculate)`。装饰实例方法时，先想清楚计数属于整个方法还是每台机器，参见 [两台计分器的对照实验](02_%E9%9D%A2%E5%90%91%E5%AF%B9%E8%B1%A1OOP%E9%9B%B6%E5%9F%BA%E7%A1%80%E7%B2%BE%E8%AE%B2/O09%20%E5%8F%82%E6%95%B0%E7%99%BB%E8%AE%B0%E4%B8%8E%E6%A8%A1%E5%9E%8B%E8%B0%83%E7%94%A8%EF%BC%88lab02%EF%BC%89.md)。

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

给实例方法加范围检查时，包装函数的第一个位置参数会收到实例，签名要相应改为 `wrapper(self, hit, *args, **kwargs)`，转发时也要传入 `self`。可在 [成绩表的装饰器](02_%E9%9D%A2%E5%90%91%E5%AF%B9%E8%B1%A1OOP%E9%9B%B6%E5%9F%BA%E7%A1%80%E7%B2%BE%E8%AE%B2/O05%20%E5%B0%81%E8%A3%85%E4%B8%8E%E5%AF%B9%E8%B1%A1%E5%8D%8F%E4%BD%9C.md) 中对照。

**迁移到 PyTorch**　以后遇到 `@torch.no_grad()` 修饰 `evaluate`，先拆成两步理解。`torch.no_grad()` 产生可以装饰函数的对象，然后这个对象接收 `evaluate`。下一节会用 `with` 演示如何只管理一段代码的进入和退出。

## P04 · 上下文管理器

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

**继续练习**　只有 `__enter__` 成功返回后，Python 才会在离开代码块时调用这一层的 `__exit__`。在 [O08 的投篮机试算](02_%E9%9D%A2%E5%90%91%E5%AF%B9%E8%B1%A1OOP%E9%9B%B6%E5%9F%BA%E7%A1%80%E7%B2%BE%E8%AE%B2/O08%20%E8%AE%A9%E5%AF%B9%E8%B1%A1%E6%94%AF%E6%8C%81%E8%B0%83%E7%94%A8%E3%80%81%E7%B4%A2%E5%BC%95%E5%92%8C%20with.md) 中，观察同一对象进入两层 `with` 后，内层抛出异常时外层会恢复到哪个状态。
