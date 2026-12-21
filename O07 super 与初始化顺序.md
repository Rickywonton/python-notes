---
title: "O07 super 与初始化顺序"
stage: 模块二 · 面向对象 OOP 零基础精讲
tags: [OOP, super, MRO, lab02]
prerequisites:
  - "[[O06 继承、重写与多态]]"
lab: stage0_foundation/lab02_oop_magic_and_context.py
course_ref: zh/ch2-fundamentals
---

# O07 super 与初始化顺序

> [!note] 面向对象 · 第 7 / 9 篇
> [[O06 继承、重写与多态]] ← [[00 总览与学习地图|学习地图]] → [[O08 让对象支持调用、索引和 with]]

> [!note] 从「换掉一条规则」走到「两段代码怎样合作」
> 上一篇重写计算方法，子类可以独自给出答案。现在初始化时，名字、计数、乘数都要准备好。请在纸上只画一个对象，每经过一段初始化代码就为它补上新属性，看看父类和子类各做了什么。

O06 的 `DoubleLayer` 总是把数字乘 2。这次我们想创建两个不同的层，一层乘 2，另一层乘 3，还希望每层有自己的名字并记录计算了多少次。**子类要设置乘数，父类要设置名字和计数，两段初始化代码怎么一起执行？**

只需要会读 `__init__`、普通方法和上篇的继承。这里仍然用数字计算，无需安装 PyTorch。

## 1. 先看没有自己写初始化方法的子类

先用固定乘数。我们约定 `run(x)` 负责记一次调用，再找 `forward(x)` 做计算。这样以后新增的层可以复用同一段计数代码。这里的 `run` 是我们自己起的普通方法名。

```python
class BaseLayer:
    def __init__(self, name):
        self.name = name
        self._call_count = 0

    def run(self, x):
        self._call_count += 1
        return self.forward(x)


class DoubleLayer(BaseLayer):
    def forward(self, x):
        return x * 2


layer = DoubleLayer("两倍")
print(layer.name, layer._call_count)
print(layer.run(3))
print(layer.run(5))
print(layer._call_count)
```

依次输出 `两倍 0`、`6`、`10`、`2`。为了观察过程，我们在示例里直接读取内部计数。

有两次方法查找值得单独看。

1. 创建 `DoubleLayer("两倍")` 时，子类没有定义 `__init__`，所以使用 `BaseLayer.__init__`，在当前对象上写下名字和次数。
2. 执行 `layer.run(3)` 时，用的是父类的 `run`。但里面的 `self` 依然指向这个 `DoubleLayer` 对象，因此 `self.forward(3)` 找到子类的计算规则，返回 6。

> [!question]- 如果最后再执行一次 layer.forward(5)，计数会变成 3 吗？
> 仍为 2。计数语句只写在 `run` 里，直接执行 `forward` 只会计算结果。试着把最后一次 `run` 换成 `forward`，再看次数。

## 2. 子类有了自己的 `__init__`，名字去哪了？

为了让乘数可变，新增一个 `ScaleLayer`。参数 `scale` 表示要乘几倍。我们用 `print` 标出每次进入哪个初始化方法，先猜会打印几条“初始化”。

```python
class BaseLayer:
    def __init__(self, name):
        print("父类初始化")
        self.name = name
        self._call_count = 0

    def run(self, x):
        self._call_count += 1
        return self.forward(x)


class ScaleLayer(BaseLayer):
    def __init__(self, scale, name):
        print("子类初始化")
        self.scale = scale

    def forward(self, x):
        return x * self.scale


layer = ScaleLayer(3, "三倍")
print(layer.forward(4))
try:
    print(layer.run(4))
except AttributeError as error:
    print(error)
```

运行结果

```text
子类初始化
12
'ScaleLayer' object has no attribute '_call_count'
```

“父类初始化”没有出现。找到子类自己定义的 `__init__` 后，Python 会执行这份实现。它没有额外替你把父类同名方法再运行一遍。

| 观察 | 原因 |
|---|---|
| `layer.forward(4)` 正常返回 12 | `self.scale = scale` 已经执行，计算需要的乘数存在 |
| `layer.run(4)` 确实能进入父类方法 | `run` 仍然可以通过继承找到 |
| 读 `self._call_count` 时失败 | 负责创建这个属性的父类初始化方法没有运行 |

这里把“能找到方法”和“方法需要的数据已经存在”分开看。即使写出了参数 `name`，如果没有任何语句把它保存到对象上，`layer.name` 同样不存在。

## 3. 用 super() 接着执行父类的初始化

先用本例的单继承关系理解这一行。

`super().__init__(name)`

| 部分 | 在这个例子中怎么读 |
|---|---|
| `super()` | 从当前类 `ScaleLayer` 之后开始找方法，这里的下一站是 `BaseLayer` |
| `.__init__` | 要找的是初始化方法 |
| `(name)` | 立即调用它，传入名字。当前对象由 Python 自动传给 `self` |

原来写过 `a.add_score(90)`，也没有在括号里再传一次 `a`。这里同样不需要额外传 `self`。

```python
class BaseLayer:
    def __init__(self, name):
        print("父类收到", name)
        self.name = name
        self._call_count = 0

    def run(self, x):
        self._call_count += 1
        return self.forward(x)


class ScaleLayer(BaseLayer):
    def __init__(self, scale, name):
        print("子类开始")
        super().__init__(name)
        self.scale = scale
        print("子类完成", self.name, self.scale)

    def forward(self, x):
        return x * self.scale


layer = ScaleLayer(3, "三倍")
print(layer.run(4))
print(layer.name, layer._call_count)
```

运行结果

```text
子类开始
父类收到 三倍
子类完成 三倍 3
12
三倍 1
```

沿着这一个对象做记录。

| 执行位置 | 对象此时保存的数据 |
|---|---|
| 刚进入 `ScaleLayer.__init__` | 还没写入本例的三个属性 |
| 执行 `super().__init__(name)`，进入父类 | 先添加 `name="三倍"`，再添加 `_call_count=0` |
| 回到子类下一行 | 之前的属性还在，又添加 `scale=3` |
| `layer.run(4)` | 次数变为 1，乘数仍是 3，计算结果 12 被返回 |

**两段方法里的 `self` 指向同一个实例。** 如果想亲眼确认，把 `print(id(self))` 分别插入两个 `__init__` 内。一次创建过程中，两处打印的数字相同。

> [!question]- 把 `super().__init__(name)` 写成 `super().__init__()` 会怎样？
> 这个父类的定义是 `def __init__(self, name)`。当前对象会自动传入，`name` 还需要我们传。省掉后会遇到 `TypeError`。其他例子中括号可以为空，往往是因为那个父类没有要求额外参数。

> [!question]- 必须让 super 那一行成为第一句吗？
> 上面的 `print("子类开始")` 放在它之前就可以正常运行。关键是先准备好后面要用的数据。当前简化版中，先设置普通数字 `scale` 也能工作。到 lab02，设置参数会用到父类创建的字典，那时顺序就很重要。

## 4. 独立练习 · 乘完再加

给上面的 `BaseLayer` 新增一个子类 `ScaleShiftLayer`。让它接收 `scale`、`shift`、`name` 三个参数。乘数和加数用普通数字保存。计算规则为 `x * scale + shift`。

尝试独立写出构造和计算方法，保留父类的 `run`。用 `a = ScaleShiftLayer(2, 1, "甲")` 和 `b = ScaleShiftLayer(3, -1, "乙")` 创建两层。

- `a.run(3)` 应返回 7，`a.run(0)` 应返回 1。
- `b.run(3)` 应返回 8。
- 最后查看两层各自的计数，应分别是 2 和 1。

> [!tip]- 对照关键步骤
> 先写 `class ScaleShiftLayer(BaseLayer):`。在 `def __init__(self, scale, shift, name):` 里面依次执行 `super().__init__(name)`、`self.scale = scale`、`self.shift = shift`。回到和 `__init__` 相同的缩进，定义 `def forward(self, x):`，返回 `x * self.scale + self.shift`。计数已经由父类的 `run` 负责，若在 `forward` 也加一次，就会重复计数。

## 5. 选读 · super() 到底从哪里开始找？

到这里已经可以进入下一篇。只有在好奇“下一站一定是直接父类吗”时，再看本节。

Python 会为每个类安排一份查找方法的顺序，叫作 **MRO**，英文是 Method Resolution Order。用 `类名.__mro__` 可以查看这个顺序。下面的 `cls.__name__` 用于取出类名，方便打印。

```python
class Base:
    def show(self):
        print("Base")


class Left(Base):
    def show(self):
        print("Left")
        super().show()


class Right(Base):
    def show(self):
        print("Right")
        super().show()


class Both(Left, Right):
    pass


print([cls.__name__ for cls in Both.__mro__])
Both().show()
```

运行结果

```text
['Both', 'Left', 'Right', 'Base', 'object']
Left
Right
Base
```

`Both(Left, Right)` 让一个类同时继承两个类。调用 `Both().show()` 时，先找到 `Left.show`。写在 `Left` 里面的 `super().show()` 会沿着这个实例所属类型的 MRO，**从定义当前方法的类 Left 之后继续找**，所以这次找到的是 `Right.show`。最后 `Base.show` 没再继续调用，打印就结束了。`object` 是这里所有类共同的基础类。

试着把最后一行改成 `Left().show()`。这次只打印 Left 和 Base，因为此时实例类型换成了 Left。入门阶段能读懂单继承就足够了。

## 6. 对照 lab02 与 PyTorch

| 本篇手写的小例子 | 接下来会遇到的变化 |
|---|---|
| `BaseLayer.__init__` 保存名字和次数 | lab02 还要创建 `self._params = {}`，用来记录参数 |
| 子类先调用 `super().__init__(name)` | lab02 要先建好记录参数的字典，再放入乘数和加数对应的参数对象 |
| `layer.run(x)` 先计数，再执行 `forward` | O08 将把入口改为 `layer(x)`，计数与计算仍然可以分开 |
| 子类复用通用准备工作，只补自己的计算规则 | 读到 PyTorch 的 `class MyNet(nn.Module)` 时，先找它如何初始化父类，再看它定义了什么计算 |

**自检**：如果一个子类没有自己写 `__init__`，它会用哪一份？如果写了，却没有调用 `super().__init__(...)`，会在哪一行出问题？

> [!tip]- 参考答案
> 在本篇的单继承例子里，没写时沿用父类的初始化方法。自己写了之后，父类初始化不会自动接着执行。如果漏掉父类准备的数据，通常在第一次用到这些数据时才报错。第二节中，创建和计算都成功了，直到 `run` 读 `_call_count` 才出错。

## 第二阶段回顾 · 拿到一个需求，代码放在哪里？

| 需求 | 先问自己 | 这里的选择 |
| --- | --- | --- |
| 班级要汇总学生成绩 | 谁手里有全部学生？ | 班级保存学生对象，逐个请他们报告成绩 |
| 补测学生用最后一次成绩 | 哪一步因学生类型而变化？ | 让子类重写 `report_score`，班级沿用同一段循环 |
| 每个计算层都要记录调用次数 | 哪个步骤每一层都要执行？ | 父类的 `run` 负责计数，再由 `self.forward` 选择具体算法 |
| 有些层还需要乘数 | 哪些属性由父类和子类分别准备？ | 通过 `super()` 复用共有的初始化，再保存乘数 |

回头看 `layer.run(4)`，现在你能区分两件事，调用者写下了方法名 `run`，类的作者安排了内部顺序。下一步，假如调用者只写 `layer(4)`，Python 又凭什么知道从哪里开始执行？

---

[[O06 继承、重写与多态]] ← [[00 总览与学习地图|学习地图]] → [[O08 让对象支持调用、索引和 with]]
