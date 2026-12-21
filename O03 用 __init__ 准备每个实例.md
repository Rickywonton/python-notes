---
title: "O03 用 __init__ 准备每个实例"
stage: 模块二 · 面向对象 OOP 零基础精讲
tags: [OOP, __init__, 初始化, lab01]
prerequisites:
  - "[[O02 从函数到方法，读懂 self]]"
lab: stage0_foundation/lab01_python_oop_basics.py
course_ref: zh/ch1-introduction/ch1.1-ch1.2
---

# O03 用 `__init__` 准备每个实例

> [!note] 面向对象 · 第 3 / 9 篇
> [[O02 从函数到方法，读懂 self]] ← [[00 总览与学习地图|学习地图]] → [[O04 共享计数与独立记录（lab01）]]

> [!note] 从「调用方法」走到「第一次调用前要准备什么」
> `a.add_score(90)` 能成功，有个前提，`a` 已经有一张成绩表。请留意本篇的两个时刻，创建学生时只准备一次，之后每录一笔就追加一次。把准备工作放错位置，旧成绩就会消失。

O02 中，`a = Student()` 之后还要写 `a.name = "小明"` 和 `a.history = []`。漏掉最后一行，给这个人录成绩时就会报错。今天的目标是让每一个新学生从一开始就可以录成绩。

## 1　手工调用一次准备方法

先不学新语法。把两次赋值放进一个普通方法，取名 `prepare`（准备）。这一步沿用 O02 的调用规则。

```python
class Student:
    def prepare(self, name):
        self.name = name
        self.history = []

    def add_score(self, score):
        self.history.append(score)

a = Student()
a.prepare("小明")
a.add_score(90)
print(a.name, a.history)
```

输出 `小明 [90]`。只写 `a = Student()` 时，Python 不会猜测我们想调用 `prepare`。这个名字是我们自己起的。

**改一行试试**　在打印前再写一次 `a.prepare("小明")`，成绩还在吗？

> [!question]- 对照执行顺序
> 输出变成 `小明 []`。每次执行 `self.history = []` 都把一张新列表交给这个属性。我们希望在刚创建学生时准备一次，之后只管录入。

## 2　让 Python 在创建时自动调用

Python 为初始化约定了一个名字 `__init__`，读作 init，前后**各两个下划线**。初始化就是把刚得到的对象设置成能直接使用的样子。

做两个改动。方法 `prepare` 改名为 `__init__`，原来的两行 `a = Student()` 和 `a.prepare("小明")` 合成一行 `a = Student("小明")`。

```python
class Student:
    def __init__(self, name):
        print("正在准备", name)
        self.name = name
        self.history = []

    def add_score(self, score):
        self.history.append(score)

print("开始")
a = Student("小明")
print("准备好了")
b = Student("小红")
a.add_score(90)
print(a.name, a.history)
print(b.name, b.history)
```

```text
开始
正在准备 小明
准备好了
正在准备 小红
小明 [90]
小红 []
```

为什么第一行先出现「开始」？读到 `def` 时，Python 记下了方法的定义。直到真正创建学生，方法体里的 `print` 才执行。

### 放慢看一行赋值

以第一次运行 `a = Student("小明")` 为例，依然遵守 P01 的「先右边，后左边」。

| 顺序 | 正在发生的事 | 此时能观察到什么 |
| --- | --- | --- |
| 1 | 计算右边的 `Student("小明")` | Python 为这次调用创建一个学生对象 |
| 2 | Python 调用 `__init__` | `self` 指向刚创建的对象，`name` 得到 `"小明"` |
| 3 | 执行方法体 | 打印提示，在对象上保存姓名和一张空列表 |
| 4 | 初始化结束，类调用得到这个对象 | 现在才把它交给左边的名字 `a` |

所以不要在这次初始化里面写 `print(a.name)`。第一次赋值还没完成，`a` 这个名字尚不存在。在方法里，刚刚保存的名字可以用 `self.name` 读取。

## 3　为什么 name 要写两遍？

单独看 `self.name = name`。先读等号右边，再读左边。

- 右侧的 `name` 是形参。这次调用传进来什么，它就指向什么。
- 左侧的 `self.name` 是当前学生的一个属性。点号说明这项信息要记到谁身上。

试着把参数改名。下面的代码还加了一个局部变量 `note`，看看方法执行完之后谁还能被读取。

```python
class Student:
    def __init__(self, student_name):
        note = student_name.strip()
        self.name = note
        self.history = []

a = Student("  小明  ")
print(a.name)
try:
    print(note)
except NameError:
    print("外面找不到局部名字 note")
```

```text
小明
外面找不到局部名字 note
```

`strip()` 返回去掉首尾空白的字符串。`note` 是本次调用的局部名字，外面无法直接使用它。`self.name` 已经保存了对这个字符串的引用。回到外面，我们还能通过 `a.name` 取得它。

**辨别三种写法**　假设形参仍然叫 `name`。哪一行能让外面读到 `a.name`？

| 方法里写的代码 | 产生的结果 |
| --- | --- |
| `name = name` | 局部名字仍指向原来的值，没给学生添加属性 |
| `self.student_name = name` | 外面要用 `a.student_name` 来读 |
| `self.name = name` | 外面可以用 `a.name` 来读 |

## 4　独立编程：把前两篇合在一起

**练习 5**　从空文件写一个 `Student` 类。创建时传入姓名，每个人都从空列表开始。写出 `add_score(score)`。给小明录入 90、85，暂时不给小红录入。

**练习 6**　加一个 `average()` 方法。有人还没考试时返回 `None`，有成绩时返回平均数。注意考了 0 分和没有参加考试的区别。先想想 `if not self.history` 会在哪种情况下成立。

尝试写完再运行下面的参考程序。这里增加了第三位同学来验证 0 分的情况。

```python
class Student:
    def __init__(self, name):
        self.name = name
        self.history = []

    def add_score(self, score):
        self.history.append(score)

    def average(self):
        if not self.history:
            return None
        return sum(self.history) / len(self.history)

a = Student("小明")
b = Student("小红")
c = Student("小安")
a.add_score(90)
a.add_score(85)
c.add_score(0)
for person in [a, b, c]:
    print(person.name, person.history, person.average())
print(a.history is b.history)
```

```text
小明 [90, 85] 87.5
小红 [] None
小安 [0] 0.0
False
```

`[]` 为空，提前返回能避免除以零。`[0]` 有一个元素，所以要正常计算。最后一行检查两位学生是否共用了同一张列表。

## 5　自己定位错误

| 现象 | 先检查哪一处 |
| --- | --- |
| 提示 `Student() takes no arguments` | 看看是否误写了 `_init_`。拼错后，这个普通方法不会被当作初始化方法 |
| 提示缺少参数 `name` | 现在 `Student` 需要一个姓名，检查是否仍然写了 `Student()` |
| 第一次添加后，第二次又只剩一个分数 | 检查是否把 `self.history = []` 放进了 `add_score`，每次录入都重置了列表 |

> [!question]- 自检 · 如果写 b = a，初始化会执行几次？
> 从 `a = Student("小明")` 开始，再写 `b = a`，只执行一次。第二行没有调用类。通过 `b.add_score(80)` 录入后，`a.history` 也能看到 80。

> [!info]- 选读 · 为什么不用 return self？
> 对本例，调用类时先由 `__new__` 创建实例，再由 `__init__` 设置属性。类调用的结果是这个学生对象。`__init__` 自身必须返回 `None`，通常省略 `return`。如果写 `return self`，创建时会报 `TypeError`。入门时不需要自己实现 `__new__`。

回到 P01。那时我们担心 `def add_score(score, history=[])` 中的列表只创建一次。现在每个学生都执行一次 `self.history = []`。如果把这一行移到方法外面会怎样？这正是下一篇和 lab01 要验证的事情。

---

[[O02 从函数到方法，读懂 self]] ← [[00 总览与学习地图|学习地图]] → [[O04 共享计数与独立记录（lab01）]]
