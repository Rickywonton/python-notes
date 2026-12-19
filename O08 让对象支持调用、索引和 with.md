---
title: "O08 让对象支持调用、索引和 with"
stage: 模块二 · 面向对象 OOP 零基础精讲
tags: [OOP, __call__, 索引, 上下文管理器, lab02]
prerequisites:
  - "[[O07 super 与初始化顺序]]"
lab: stage0_foundation/lab02_oop_magic_and_context.py
course_ref: zh/ch2-fundamentals
---

# O08 让对象支持调用、索引和 with

> [!note] 面向对象 · 第 8 / 9 篇
> [[O07 super 与初始化顺序]] ← [[00 总览与学习地图|学习地图]] → [[O09 参数登记与模型调用（lab02）]]

假设小明的成绩都在 `a.history` 里。你会写 `len(a.history)`。如果以后把成绩存到别的地方，所有使用这行代码的人都得跟着改。能不能约定，写 `len(a)` 就能知道小明有几次成绩，具体怎么算由 `Student` 决定？

这就是今天的练习。你已经会给类添加方法，接下来试试由 Python 在特定语法下自动调用的方法。像 `__init__` 一样，这些方法的名字前后各有两个下划线，常叫**特殊方法**或**魔术方法**。

> [!tip] 读法
> 先做第 1、2 节，完成 lab02 的 `PairSequence`。再做第 3、4 节，完成 `NoGradContext`。每个 Python 代码块都可以单独运行。看到 `with` 和异常处理有些陌生时，可回看 [[P04 迭代器、生成器、异常处理与上下文管理器with|P04 的 with 与异常处理]]。

## 1. 让成绩记录像列表一样用

为看清特殊方法，这个小实验沿用 O03 的 `history`，暂时省略分数检查。先想一个问题。小明有两次成绩，班级列表里只有小明一个人，`len(a)` 和 `len([a])` 各是多少？

```python
class Student:
    def __init__(self, name):
        self.name = name
        self.history = []

    def add_score(self, score):
        self.history.append(score)

    def __len__(self):
        return len(self.history)

    def __getitem__(self, index):
        return self.history[index]

    def __repr__(self):
        return f"学生({self.name})"

a = Student("小明")
a.add_score(90)
a.add_score(85)
print(len(a), len([a]))
print(a[0], a[-1])
print([a])
```

输出如下。

```text
2 1
90 85
[学生(小明)]
```

| 你写的表达式 | Python 在本例中做了什么 | 结果 |
| --- | --- | --- |
| `len(a)` | 调用 `Student.__len__(a)`，里面再对列表 `[90, 85]` 求长度 | `2` |
| `len([a])` | 最外面是列表，直接数列表里的对象 | `1` |
| `a[-1]` | 调用 `Student.__getitem__(a, -1)`，让列表处理下标 `-1` | `85` |
| `repr(a)` | 调用 `Student.__repr__(a)` 得到描述对象的字符串。打印整个列表时，也会用这种方式显示里面的元素 | `'学生(小明)'` |

`__len__` 应返回非负整数，`__repr__` 应返回字符串。方法里写 `return`，拿到结果的调用者可以选择打印，也可以继续计算。

**先猜再改**。在代码末尾添加 `a.add_score(100)`，再执行 `print(len(a), a[-1])`。如果你猜的是 `3 100`，请指出类中哪两行读到了变化后的列表。

> [!note]- 选读 · 为什么把这些方法写在类里？
> 对这里的 `len(a)`，Python 在 `a` 的类型及其继承关系中寻找特殊方法。因此，能不能用某种语法，要看类怎样定义相应的行为。方法里要写 `len(self.history)`。写成 `len(self)` 会再次调用同一个方法，反复执行下去。

## 2. 两个列表怎样组成一条记录？

现在有两列数据。`xs` 放学习时长，`ys` 放相应的成绩。下标相同的两项属于同一次测验。

| 下标 | `xs` 中的小时数 | `ys` 中的分数 | 想取出的记录 |
| --- | --- | --- | --- |
| 0 | 1 | 70 | `(1, 70)` |
| 1 | 3 | 90 | `(3, 90)` |

用普通列表时，取一条记录得写 `(xs[i], ys[i])`。我们把这行代码移到 `__getitem__` 里，让使用者只写 `records[i]`。下面的 `print` 用来观察循环取了哪些下标。

```python
class Records:
    def __init__(self, hours, scores):
        if len(hours) != len(scores):
            raise ValueError("时长和成绩必须一一对应")
        self.hours = hours
        self.scores = scores

    def __len__(self):
        return len(self.hours)

    def __getitem__(self, i):
        print("尝试读取", i)
        return (self.hours[i], self.scores[i])

records = Records([1, 3], [70, 90])
print("总条数", len(records))
for hours, score in records:
    print(hours, "小时，得分", score)
```

```text
总条数 2
尝试读取 0
1 小时，得分 70
尝试读取 1
3 小时，得分 90
尝试读取 2
```

**为什么最后还要尝试下标 2？** 这个类没有定义 `__iter__`。Python 可以通过按顺序取下标来遍历它。下标 0 和 1 分别返回一个元组，`for hours, score` 把元组拆成两个变量。下标 2 时，`self.hours[2]` 抛出 `IndexError`，循环据此结束。这里循环的停止信号来自越界异常。

如果单独写 `records[2]`，没有循环帮你处理这个异常，就会看到报错。把越界改成 `return None` 也会出问题，调用方会把 `None` 当作又一条记录。

> [!question]- 自检 · 删去 `__len__` 会怎样？
> 保持 `__getitem__` 不变，上面的 `len(records)` 会报 `TypeError`。再删掉那条打印总数的语句，循环依然能遍历两条记录。求长度和按下标访问是两种能力。

**动手做 lab02 的 `PairSequence`**。打开 `pytorch_camp/stage0_foundation/lab02_oop_magic_and_context.py`。合上上面的代码，实现保存 `xs` 和 `ys`、返回样本数、按同一下标取出一对值这三件事。去掉观察用的打印，保留长度检查。用 `[10, 20]` 和 `[1, 2]` 测试时，`ds[-1]` 应为 `(20, 2)`。

## 3. 为什么对象后面也能写括号？

以前我们写 `a.add_score(90)`，括号跟在方法名后面。现在想给每次测验统一加 5 分，创建一个保存了加分值的对象，直接写 `bonus(90)`。Python 需要在类里找到 `__call__` 才能这样调用实例。

```python
class Bonus:
    def __init__(self, points):
        self.points = points
        self.count = 0

    def apply(self, score):
        return score + self.points

    def __call__(self, score):
        self.count += 1
        return self.apply(score)

bonus = Bonus(5)
print(bonus(90), bonus.count)
print(bonus.apply(90), bonus.count)
```

输出两行都是 `95 1`。请沿着两个不同的入口走一遍。

1. `Bonus(5)` 创建对象，`__init__` 保存 `points = 5` 和 `count = 0`。
2. `bonus(90)` 调用已有对象，进入 `__call__`。先把次数改成 1，再调用 `apply(90)`，把得到的 95 返回。
3. `bonus.apply(90)` 直接进入 `apply`。它也算出 95，计数保持 1。

**先猜再改**。把最后一行改为 `print(bonus(80), bonus.count)`，结果应为 `85 2`。下一篇里，负责实际计算的方法叫 `forward`，你已经掌握了它和 `__call__` 的分工。

## 4. 离开 with 时，应该恢复成什么？

先从熟悉的布尔变量开始。假设程序平时要记录成绩，试算期间暂时关掉记录。退出试算时需要恢复原来的设置，即使中途计算失败也一样。

从 P04 回忆 `with`。进入时调用 `__enter__`，它的返回值会赋给 `as` 后的变量。成功进入后，退出代码块时调用 `__exit__`。下面给每次试算各创建一个对象，让它负责记住自己进入前的状态。

```python
recording = True

class Pause:
    def __enter__(self):
        global recording
        self.before = recording
        recording = False
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        global recording
        recording = self.before
        return False

try:
    with Pause() as outer:
        print("外层", outer.before, recording)
        with Pause() as inner:
            print("内层", inner.before, recording)
        print("回到外层", recording)
        raise RuntimeError("试算失败")
except RuntimeError as error:
    print(error, recording)
```

```text
外层 True False
内层 False False
回到外层 False
试算失败 True
```

| 时刻 | 保存或恢复的操作 | 全局 `recording` |
| --- | --- | --- |
| 进入外层 | `outer.before` 记住 `True` | `False` |
| 进入内层 | `inner.before` 记住 `False` | `False` |
| 正常离开内层 | 恢复 `inner.before` | `False` |
| 发生异常，离开外层 | 恢复 `outer.before` | `True` |
| 外面的 `except` 接到异常 | 打印消息和已经恢复的状态 | `True` |

读懂两种赋值很重要。`global recording` 告诉 Python，方法里给 `recording` 赋值时要修改模块里的那个名字。`self.before` 保存在各自的实例上，所以里外两层有各自的记录。若复用同一个 `Pause` 实例来嵌套，第二次保存会覆盖第一次保存的值。

`__exit__` 里还有三个参数。正常离开时都是 `None`，发生异常时依次收到异常类型、异常对象和异常的调用记录。`return False` 让异常继续传到外面的 `except`。改成 `True` 会抑制这次异常，最后一行消息就看不到了。

> [!question]- 自检 · 如果退出时总写 `recording = True`，哪一行最先暴露问题？
> `回到外层 True`。此时外层试算还没结束，记录本应继续暂停。把程序第一行也改为 `recording = False` 再运行，能检查程序是否尊重最初设置。

**动手做 lab02 的 `NoGradContext`**。把 `recording` 对应到 `GRAD_ENABLED`，把 `self.before` 对应到 `self._prev_mode`。后者在练习文件里有初值，进入时仍要重新读取当时的实际状态。这里只用一个布尔值模拟是否记录计算过程，暂时不需要求导知识。

## 5. 独立练习与分段检查

不看示例，写一个 `ScoreBook`，创建时传入一份成绩列表，`len(book)` 返回次数，`book[-1]` 取得最近一次成绩，`book(80)` 返回不低于 80 分的次数。用 `[60, 80, 95]` 检查，应依次得到 `3`、`95`、`2`。

> [!success]- 对照思路
> 分别把职责交给 `__len__`、`__getitem__` 和 `__call__`。在最后一个方法里先设局部变量 `count = 0`，遍历当前对象的成绩，每遇到 `score >= threshold` 就加一，循环结束后返回 `count`。再调用 `book(95)` 应得到 `1`，两次调用的计数互不影响。

在 `pytorch_camp` 目录的 PowerShell 中运行下面这条命令，只检查今天的两部分。下一篇会完成剩下的类。

```powershell
..\.venv\Scripts\python.exe -m unittest tests.test_lab02.TestLab02MagicAndContext.test_pair_sequence_protocol tests.test_lab02.TestLab02MagicAndContext.test_no_grad_context_nested_and_exception_safe
```

看到 `Ran 2 tests` 和 `OK` 就可以继续。以后读到数据集的 `dataset[i]`、模型的 `model(x)` 和临时关闭梯度记录的 `with torch.no_grad()` 时，先找出它们各自触发了哪种行为。

---

[[O07 super 与初始化顺序]] ← [[00 总览与学习地图|学习地图]] → [[O09 参数登记与模型调用（lab02）]]
