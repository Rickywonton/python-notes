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

## 先看全貌 · 谁在调用魔术方法？

你已经在 O03 写过第一个魔术方法。回想 `a = Student("小明")`，这一行没有出现 `__init__`，你却看到了初始化时的打印。**你写下一个操作，Python 按约定找到对应的方法，类里的代码决定这次操作具体做什么。** 这个约定也适用于求长度、取下标和调用对象。

这里的「魔术方法」也叫**特殊方法**。Python 为一些常用操作规定了方法名、传入的参数和结果要求。名字通常前后各有两个下划线。给自定义方法起名 `__count__` 并不会让 `len` 认识它，因为求长度约定的名字是 `__len__`。

### 同一个问题，用两种写法问

小明考了两次。我们先写一个熟悉的普通方法，再让 `len` 也能提出同样的问题。运行前先猜，哪一次调用会打印「进入长度方法」？

```python
class Student:
    def __init__(self):
        self.history = [90, 85]

    def count_scores(self):
        print("数一数成绩")
        return len(self.history)

    def __len__(self):
        print("进入长度方法")
        return self.count_scores()

a = Student()
print(a.count_scores())
print(len(a))
```

```text
数一数成绩
2
进入长度方法
数一数成绩
2
```

第一次，`a.count_scores()` 点名调用了你自己起名的方法。第二次，从外往里读 `print(len(a))`，先求出 `len(a)` 的值，才能交给 `print`。

1. Python 看到 `len(a)`，按长度约定去 `a` 所属的类型上查找 `__len__`。本例可以用 `Student.__len__(a)` 来理解这一步，`self` 就是这位学生。
2. `__len__` 调用普通方法 `self.count_scores()`。这一步由我们写进方法体，Python 只约定了求长度的入口。
3. `len(self.history)` 这一次收到的是列表。列表自己会数元素，得到 2。这个 2 经两次 `return` 回到最外面的 `print`。

**改一处验证**　把定义中的 `__len__` 改名为 `__count__`，保留两处调用。第一处照常打印 2，第二处会抛出 `TypeError`，提示这个学生对象没有长度。改回后再想一想，若把 `len(self.history)` 写成 `len(self)`，执行会回到上面哪一步？

> [!question]- 为什么会一直调用下去？
> `self` 仍是那个学生，`len(self)` 又回到第 1 步。反复调用最终会触发 `RecursionError`。原来的写法把求长度交给了列表，执行才能结束。O09 在写入属性时也会遇到这个问题。

### 先按操作找方法，再看参数和结果

下表各行使用不同的示例对象。写一个类时，只选它需要支持的操作。比如成绩记录适合按位置读取，一个负责加分的对象适合接收分数并算出新值。

| 你写的操作 | Python 用到的方法 | 方法拿到什么，应该做什么 |
| --- | --- | --- |
| `Student("小明")`（O03 的版本） | `__init__` | 接收新实例和姓名，准备属性，返回 `None` |
| `print([a])` | 元素的 `__repr__` | 为列表中的这个元素提供一段字符串 |
| `len(a)` | `__len__` | 接收当前对象，返回表示长度的非负整数 |
| `a[0]` | `__getitem__` | 接收下标 0，返回对应项。本篇的序列越界时抛出 `IndexError` |
| `bonus(90)` | `__call__` | 接收已有对象和本次输入 90，返回计算结果 |
| `with Pause() as p:` | `__enter__` 和 `__exit__` | 进入时返回交给 `p` 的值，退出时接收异常信息并恢复状态 |
| `layer.scale = value`（O09） | `__setattr__` | 收到属性名 `"scale"` 和值，负责完成写入，可同时登记参数 |

**两个括号怎么分？** `bonus = Bonus(5)` 中，`Bonus` 是类，调用它得到一个加分对象，初始化时记住 5。下一行 `bonus(90)` 中，`bonus` 是已经创建好的实例，调用它时使用 `__call__` 处理 90。先看括号左边是谁，再判断这一行做什么。

本篇前两节先看怎样读数据，第 3 节看怎样让对象参与计算，第 4 节看进入与离开一段代码时如何恢复状态。O09 会追问，写入数据时能不能顺手把某些值登记下来？

## 从成绩记录开始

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

### 先弄清楚：with 到底是什么？

**`with` 是 Python 的一个关键字。它和 `if`、`for` 一样，用来告诉 Python 怎样执行下面那段缩进代码。** 你可以先把它读成「执行这段代码之前，先请指定的对象做准备；离开这段代码时，再请同一个对象收尾」。

把三种语句放在一起看。假设缩进里都只有一句 `print("计算成绩")`。

| 第一行 | Python 怎样安排下面那句打印？ |
| --- | --- |
| `if passed:` | 条件成立才打印 |
| `for student in students:` | 每取出一个学生就打印一次 |
| `with session:` | 先调用 `session` 的进入方法，成功后执行打印，离开时再调用它的退出方法 |

这里有两个分工。**`with` 决定什么时候调用，`session` 决定具体做什么。** 先让它做最简单的事，进入和退出时各说一句话。

```python
class Session:
    def __enter__(self):
        print("准备好了")

    def __exit__(self, exc_type, exc_value, traceback):
        print("收尾完成")

session = Session()
print("甲")
with session:
    print("乙")
    print("丙")
print("丁")
```

```text
甲
准备好了
乙
丙
收尾完成
丁
```

明明 `with` 下面只写了两句打印，「准备好了」和「收尾完成」从哪儿来？把刚才的程序从 `print("甲")` 开始换成下面几行，**只看这一次顺利执行的路径**，可以把 Python 帮你做的两次调用写出来。

```text
print("甲")
session.__enter__()                 # 走到 with 这一行时调用
print("乙")
print("丙")
session.__exit__(None, None, None)  # 离开缩进时调用
print("丁")
```

`__enter__` 和 `__exit__` 都是你在类里定义的方法。Python 规定了这两个名字，所以看到 `with session:` 就知道要找谁。像 `session` 这样提供这两个方法、负责安排进入和退出工作的对象，叫**上下文管理器**。这里的「上下文」指这段代码运行时所处的条件，比如「成绩文件打开着」或者「暂时关闭成绩记录」。

**动手试一次。** 只给最后一行 `print("丁")` 加四个空格，让它和 `print("丙")` 对齐。现在「收尾完成」会出现在哪儿？

> [!question]- 展开核对
> 「丁」先打印，然后才是「收尾完成」。你只改了缩进，Python 就把退出方法的调用推迟到了「丁」之后。缩进划定了这个对象负责的范围。

再看常见的 `with Session() as x:`。它把三件事写在了一行里。

1. `Session()` 创建对象，就像上面单独写的 `session = Session()`。
2. `with` 安排这个对象在缩进代码前后各执行一个方法。只要进入成功，即使中途 `return` 或抛出异常，离开时也会调用退出方法。这是把两次调用简单地写在首尾容易漏掉的情况。
3. `as x` 把进入方法的返回值交给 `x`。上面的 `__enter__` 只打印，没写 `return`，所以这里 `x` 会得到 `None`。如果你把 `return 42` 加在进入方法的打印之后，`x` 就会得到 42。两种情况下，负责收尾的都是那个 `Session` 对象。

接下来把「准备好了」和「收尾完成」换成具体工作，看看一个文件怎样利用这套规则。

### 4.1　先看缩进，哪几行需要用到文件？

假设成绩文件中只有一行 `90`。你想读出成绩，给它加 5 分，再打印结果。文件读完就可以关掉，后面的加法只需要刚才读出的数字。先看平时读取文件的写法。

```text
with open("scores.txt", "r", encoding="utf-8") as f:
    line = f.readline()
    score = int(line)

print(score + 5)
```

从左到右读第一行，再沿着缩进往下看。

| 代码 | 执行时发生的事 |
| --- | --- |
| `open("scores.txt", "r", encoding="utf-8")` | 打开文件。`"r"` 表示读取，`encoding` 指定怎样把文件里的字节读成文字 |
| `with … as f:` | Python 让文件对象进入工作状态，把进入时返回的对象交给名字 `f`。这里返回的恰好是文件对象自己 |
| 两行缩进 | `readline()` 读一行文字，`int` 把文字转成整数 |
| 退回行首 | Python 先执行退出操作，文件在这里关闭，然后才执行 `print(score + 5)` |

把 `with` 读成一句话，**在这段缩进里使用某个对象提供的环境，离开这段代码时请这个对象收尾。** 哪些事算收尾由对象决定。对文件来说是关闭，对稍后的成绩试算来说是恢复原来的记录开关。

上面是有文件时的写法。下面用 Python 自带的 `StringIO` 做同一个实验。它把一段字符串当作可读写的文本文件放在内存里，直接运行即可。

```python
from io import StringIO

source = StringIO("90\n")
print("进入前", source.closed)
with source as f:
    print("里面", f is source, f.closed)
    score = int(f.readline())
print("出来后", f.closed)
print("加分后", score + 5)
```

```text
进入前 False
里面 True False
出来后 True
加分后 95
```

`closed` 是一个布尔属性，`True` 表示已经关闭。这里有两个容易忽略的细节。

- `source` 在进入前就已经打开。是执行 `StringIO(...)` 时创建了它，`with` 负责安排进入和退出。真实文件也可以先执行 `source = open(...)` 再写 `with source as f:`。
- **缩进结束后，`f` 和 `score` 两个名字仍然能用。** `with` 在这里没有创建新的局部作用域。`f` 仍指向那个文件对象，只是文件已关闭，再调用 `f.readline()` 会抛出 `ValueError`。读出的整数 90 可以继续参加运算。

### 4.2　直接把 close 写在最后一行会怎样？

把刚才的 `90` 换成「缺考」。`int("缺考")` 会抛出 `ValueError`。先猜下面的两个文件，哪一个能执行到关闭操作？

```python
from io import StringIO

first = StringIO("缺考")
try:
    score = int(first.readline())
    first.close()
except ValueError:
    print("顺着往下写，文件关闭了吗？", first.closed)
    first.close()  # 实验结束，手动补上关闭

second = StringIO("缺考")
try:
    with second as f:
        score = int(f.readline())
except ValueError:
    print("使用 with，文件关闭了吗？", second.closed)
```

```text
顺着往下写，文件关闭了吗？ False
使用 with，文件关闭了吗？ True
```

第一段，转换失败就跳去找 `except`，跳过了紧跟着的 `first.close()`。第二段，异常要离开 `with` 的范围，Python 先请文件对象执行退出操作，然后外面的 `except` 才接到异常。

用 P04 学过的 `finally`，也能把这个文件的关闭时机写清楚。下面两种写法在本例中有相同的清理效果。

```python
from io import StringIO

f = StringIO("90")
try:
    score = int(f.read())
finally:
    f.close()
print(score, f.closed)

with StringIO("90") as f:
    score = int(f.read())
print(score, f.closed)
```

```text
90 True
90 True
```

第一种写法由使用文件的人安排 `finally` 和 `close()`。第二种写法由文件对象提供收尾规则，使用它的人用缩进标出范围。换成临时改设置，收尾规则也可以换成「记住旧设置，退出时恢复」。

### 4.3　谁负责进入和退出？as 到底接住了什么？

能配合 `with` 管理一段代码执行环境的对象叫**上下文管理器**。这里的「上下文」可以理解成这段代码执行时依赖的条件，例如文件正打开着、成绩记录暂时关闭。管理器和 Python 之间的约定叫**上下文管理协议**。

```text
with 表达式 as 名字:
    需要这个环境的代码
离开环境后继续执行的代码
```

还记得 `a = Student("小明")` 吗？现在有两步很像赋值的动作。先计算表达式得到管理器，再把管理器进入时的返回值交给 `as` 后面的名字。我们故意让它们是两个不同的对象，看清谁负责什么。

```python
class ScoreSession:
    def __init__(self):
        print("1 创建管理器")
        self.scores = [90, 85]

    def __enter__(self):
        print("2 进入")
        return self.scores

    def __exit__(self, exc_type, exc_value, traceback):
        print("4 退出", exc_type, exc_value, traceback)
        return False

session = ScoreSession()
with session as scores:
    print("3 在里面", scores is session, scores is session.scores)
    scores.append(76)
print("5 出来后", session.scores)
```

```text
1 创建管理器
2 进入
3 在里面 False True
4 退出 None None None
5 出来后 [90, 85, 76]
```

| 顺序 | 谁在做事 | 用已经学过的语法理解 |
| --- | --- | --- |
| 1 | `ScoreSession()` | 创建管理器，`__init__` 准备列表 |
| 2 | Python 让管理器进入 | 本例可以读成 `scores = session.__enter__()` |
| 3 | 你写的缩进代码 | `scores` 指向列表，因而能调用 `append` |
| 4 | Python 让原来的管理器退出 | 正常结束时可以读成 `session.__exit__(None, None, None)` |
| 5 | 后面的代码 | 列表中仍有 76。这里的退出方法只负责打印，保留了刚才的修改 |

**`as` 接收的是 `__enter__` 的返回值。** 上例用 `return self.scores` 得到列表，后面的 `Pause` 用 `return self` 得到管理器自己。省略 `return` 时得到 `None`。无论返回什么，执行退出方法的都是最初的管理器。

如果只想让某个设置在一段代码里生效，可以省略整个 `as 名字`。把上例的 `with session as scores:` 和下面两行缩进一起换成以下两行，观察 2 和 4 是否仍然出现。

```text
with session:
    print("3 只使用环境")
```

### 4.4　什么时候算离开？提前 return 也算吗？

只要成功进入，控制流程在离开这段缩进时就会先经过退出方法。拿一段有提前返回的函数验证。先猜「退出」和「调用者拿到」谁先出现。

```python
class Trace:
    def __enter__(self):
        print("进入")

    def __exit__(self, exc_type, exc_value, traceback):
        print("退出", exc_type)

def first_score():
    with Trace():
        print("准备返回")
        return 90

print("调用者拿到", first_score())
```

```text
进入
准备返回
退出 None
调用者拿到 90
```

Python 先求出要返回的值 90，退出方法执行完毕后，调用者才拿到它。`return` 属于正常离开，所以 `exc_type` 是 `None`。循环中的 `break`、`continue` 也一样，先看这次跳转有没有跨出 `with` 的范围。如果整个循环都在 `with` 里面，结束一次循环时仍可能留在同一个环境中。

> [!note]- 选读 · 进入时就失败了呢？
> 如果 `open(...)` 找不到文件，连管理器都没得到。如果管理器的 `__enter__` 自己抛出异常，这一层也还没成功进入。这两种情况下，缩进里的代码不会执行，Python 也不会调用这一层的 `__exit__`。写管理器时，进入过程中已取得的资源要在进入失败时自行清理。

### 4.5　退出方法为什么有三个额外参数？返回值给了谁？

当错误从缩进里传出来，管理器可以根据错误信息决定怎样收尾，以及是否让外面继续处理。用同一个错误运行两次，只改变退出方法交给 Python 的决定。

```python
class Check:
    def __init__(self, suppress):
        self.suppress = suppress

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is ValueError:
            print("退出时收到", exc_type.__name__, str(exc_value))
            return self.suppress
        return False

for choice in [False, True]:
    print("本次选择", choice)
    try:
        with Check(choice):
            raise ValueError("分数无效")
            print("块内下一行")
        print("已到 with 后面")
    except ValueError:
        print("外层接到了错误")
```

```text
本次选择 False
退出时收到 ValueError 分数无效
外层接到了错误
本次选择 True
退出时收到 ValueError 分数无效
已到 with 后面
```

- `exc_type` 是异常的类型，本例是 `ValueError`。`.__name__` 取出它的名称。
- `exc_value` 是这一次抛出的异常对象，`str(exc_value)` 得到「分数无效」。
- `traceback` 是回溯对象，记录出错时经过的调用位置。常见的参数名还有 `exc_tb`。

**两次都跳过了「块内下一行」。** 出错后，执行已经离开那段缩进。`__exit__` 返回假值（例如 `False` 或 `None`）时，异常继续向外传。返回真值时，Python 视为这次异常已处理，从整个 `with` 后面继续。正常离开时三个参数都是 `None`，返回值对正常流程没有影响。

如果你只想恢复设置，把错误交给外层处理，就在恢复后返回 `False`。这也是下面 `Pause` 的选择。

### 4.6　嵌套时，先进去的为什么后出来？

把两层缩进想成两段各有起点和终点的时间。外层仍在执行时，里面可以暂时进入另一个环境。

```python
class Trace:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        print("进入", self.name)

    def __exit__(self, exc_type, exc_value, traceback):
        print("退出", self.name)

with Trace("外层"):
    with Trace("内层"):
        print("正在计算")
    print("只剩外层")
print("全部结束")
```

```text
进入 外层
进入 内层
正在计算
退出 内层
只剩外层
退出 外层
全部结束
```

读到「只剩外层」时，内层已经收尾，外层的设置还应该生效。接下来把打印换成实际操作。假如外层把记录从开改成关，内层进入时看到的就是关。内层离开要恢复成关，直到外层也离开才恢复成开。试着在下面的代码里找一找，两次进入分别把旧值存到了哪里。

### 4.7　回到实验 · 临时关闭成绩记录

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

### 4.8　投篮机试算 · 同一个对象连续进入两层

上一节的两次 `Pause()` 各创建了一个对象。如果裁判用同一台投篮机 `m` 连续写两层 `with m:`，两次进入时的 `self` 都是它。第二次赋值会把第一次保存的 `True` 覆盖成 `False`。这时可以让每次进入都往列表末尾追加一个旧值，每次退出都取走最后一个值。这就是**栈的后进先出**。

先问一句，裁判试算时希望暂停什么？他需要看见新得分，所以计算照常进行，调用次数也继续增加。只有正式历史暂停写入。下面把两步计分合进一个 `Method`，专门观察记录开关。

```python
class Method:
    def __init__(self):
        self.scale = 2
        self.bias = -2
        self.recording = True
        self.history = []
        self.call_count = 0
        self._states = []

    def __call__(self, hit):
        self.call_count += 1
        score = max(0, hit * self.scale + self.bias)
        if self.recording:
            self.history.append(score)
        return score

    def __enter__(self):
        self._states.append(self.recording)
        self.recording = False
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.recording = self._states.pop()
        return False

m = Method()
m(4)
with m as scorer:
    scorer.scale = 1
    print("试算", scorer(9))
    try:
        with m:
            m(6)
            raise ValueError("取消这次试算")
    except ValueError:
        print("回到外层", m.recording, m._states)

print("离开外层", m.recording, m._states)
print("正式计分", m(7))
print("历史与调用次数", m.history, m.call_count)
```

```text
试算 7
回到外层 False [True]
离开外层 True []
正式计分 5
历史与调用次数 [6, 5] 4
```

| 时刻 | `m._states` | `m.recording` | 发生了什么 |
| --- | --- | --- | --- |
| 进入外层 | `[True]` | `False` | 保存正式计分时的开关，暂停记录 |
| 进入内层 | `[True, False]` | `False` | 内层记住进入时已经暂停 |
| 内层抛错并退出 | `[True]` | `False` | `pop()` 取出 `False`，外层的 `except` 接到异常 |
| 外层正常退出 | `[]` | `True` | 再次 `pop()`，恢复正式记录 |

注意最后一次命中 7 球得到 **5 分**。退出方法只恢复了 `recording`，倍率依然为 1。若删去 `__enter__` 的 `return self`，`as scorer` 就会收到 `None`。若在 `__exit__` 里只写 `return False`，Python 仍会传递异常，但没有任何语句负责恢复记录开关。

> [!question]- 自检 · 如果把捕获异常的 `try/except` 移到两层 `with` 外面，捕获时能看到什么？
> 异常依次穿过内层和外层，两次退出都在捕获前完成。此时 `m.recording` 为 `True`，`m._states` 为空，`m.history` 仍为 `[6]`。

## 5. 独立练习与分段检查

不看示例，写一个 `ScoreBook`，创建时传入一份成绩列表，`len(book)` 返回次数，`book[-1]` 取得最近一次成绩，`book(80)` 返回不低于 80 分的次数。用 `[60, 80, 95]` 检查，应依次得到 `3`、`95`、`2`。

> [!success]- 对照思路
> 分别把职责交给 `__len__`、`__getitem__` 和 `__call__`。在最后一个方法里先设局部变量 `count = 0`，遍历当前对象的成绩，每遇到 `score >= threshold` 就加一，循环结束后返回 `count`。再调用 `book(95)` 应得到 `1`，两次调用的计数互不影响。

在 `pytorch_camp` 目录的 PowerShell 中运行下面这条命令，只检查今天的两部分。下一篇会完成剩下的类。

```powershell
..\.venv\Scripts\python.exe -m unittest tests.test_lab02.TestLab02MagicAndContext.test_pair_sequence_protocol tests.test_lab02.TestLab02MagicAndContext.test_no_grad_context_nested_and_exception_safe
```

看到 `Ran 2 tests` 和 `OK` 就可以继续。以后读到数据集的 `dataset[i]`、模型的 `model(x)` 和临时关闭梯度记录的 `with torch.no_grad()` 时，先找出它们各自触发了哪种行为。

## 本篇回顾 · 用熟悉的操作读陌生的类

读一个新类，先挑一行使用它的代码。比如 `ds[2]`，先找到 `__getitem__`，把 2 代入下标参数，再看方法体从哪份数据取出了什么。到这里，你就能回答这次操作的问题。

> [!question]- 自检 · 一个对象能用 len(ds)，能否由此推断 ds[0] 也能用？
> 只能确定它支持求长度。要看它如何按下标取值，还得检查它的类型及父类是否提供了相应的 `__getitem__`，以及下标 0 是否有效。每个操作有自己的约定。

O09 会把两种操作放进同一个类。遇到 `layer.scale = value` 先查赋值方法，遇到 `layer(4)` 先查调用方法。把入口找对，就能分开跟踪这两次执行。

---

[[O07 super 与初始化顺序]] ← [[00 总览与学习地图|学习地图]] → [[O09 参数登记与模型调用（lab02）]]
