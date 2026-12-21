---
title: "O02 从函数到方法，读懂 self"
stage: 模块二 · 面向对象 OOP 零基础精讲
tags: [OOP, 实例方法, self, lab01]
prerequisites:
  - "[[O01 从字典和函数到第一个类]]"
lab: stage0_foundation/lab01_python_oop_basics.py
course_ref: zh/ch1-introduction/ch1.1-ch1.2
---

# O02 从函数到方法，读懂 self

> [!note] 面向对象 · 第 2 / 9 篇
> [[O01 从字典和函数到第一个类]] ← [[00 总览与学习地图|学习地图]] → [[O03 用 __init__ 准备每个实例]]

> [!note] 从「数据在哪」走到「这次改谁」
> 上一篇用 `a.history` 找到成绩表。这一篇把追加成绩的动作写一次，让不同学生都能用。读每个调用时，把接收操作的学生和传入的分数分别圈出来，看看它们怎样进入同一个方法。

上一节我们写了 `a.history.append(90)`。如果以后要在录入前检查分数，每个地方都得记得加判断。P03 教过一个办法，把重复操作写进函数。今天从这里开始，最后读懂 `a.add_score(90)` 中那个没写出来的参数。

## 1　先用你会的函数

```python
class Student:
    pass

def add_score(student, score):
    student.history.append(score)

a = Student()
a.history = []
b = Student()
b.history = []

add_score(a, 90)
add_score(b, 72)
print(a.history, b.history)
```

结果为 `[90] [72]`。`add_score` 顶格写，所以是一个独立的函数。第一次调用时，局部名字 `student` 和外面的 `a` 指向同一个对象。第二次调用换成了 `b`。

试着把函数定义里的 `student` 和函数体里的 `student` 一起改成 `self`。两处调用都不用改。结果会变吗？

> [!question]- 先猜再看
> 结果不变。函数的形参可以改名，函数体中使用这个形参的地方也要一起改。`self` 是 Python 程序员给实例方法第一个参数起的惯用名。它和 `class`、`def` 这样的关键字不同。

## 2　把函数放进类里，先保留两个参数

我们希望读到 `Student` 的定义就能找到这类对象支持的操作。删掉 `pass`，把刚才那个函数整体向右缩进一级。

```python
class Student:
    def add_score(self, score):
        self.history.append(score)

a = Student()
a.history = []
Student.add_score(a, 90)
print(a.history)
```

得到 `[90]`。注意三层位置。

| 位置 | 代码 | 作用 |
| --- | --- | --- |
| 行首 | `class Student:` | 开始定义类 |
| 缩进 4 个空格 | `def add_score(self, score):` | 在类里定义一个函数，供学生对象作为**实例方法**使用 |
| 缩进 8 个空格 | `self.history.append(score)` | 方法被调用时才执行这一行 |
| 回到行首 | `a = Student()` | 类已经定义完，现在开始使用它 |

`Student.add_score` 从类上取到刚定义的函数。我们亲手传入 `a` 和 `90`。此时的 `self` 和上一节的 `student` 用法相同。

## 3　让点号左边的对象占第一个位置

对比 `Student.add_score(a, 90)` 和 `a.add_score(90)`。第二种写法把「给谁录入」放在了点号左边。在这里，从实例取方法时 Python 就记住了这个实例，调用时会把它放在第一个参数的位置。

先用手指盖住后面表格的最后两列，试着跟踪下面三次调用。

```python
class Student:
    def add_score(self, score):
        self.history.append(score)

a = Student()
a.history = []
b = Student()
b.history = []

a.add_score(90)
b.add_score(72)
a.add_score(85)
print(a.history)
print(b.history)
```

| 本次调用 | 本例也可以写作 | `self` 指向 | `score` | 调用后 `a.history` | 调用后 `b.history` |
| --- | --- | --- | --- | --- | --- |
| `a.add_score(90)` | `Student.add_score(a, 90)` | a 指向的学生 | 90 | [90] | [] |
| `b.add_score(72)` | `Student.add_score(b, 72)` | b 指向的学生 | 72 | [90] | [72] |
| `a.add_score(85)` | `Student.add_score(a, 85)` | a 指向的学生 | 85 | [90, 85] | [72] |

输出是 `[90, 85]` 和 `[72]`，各占一行。

如果暂时读不顺 `self.history.append(score)`，就盯住第二次调用。把这一次的 `self` 看成 `b`，把 `score` 看成 `72`，这一行在做的事正是 `b.history.append(72)`。下一次调用要重新看点号左边是谁。

## 4　执行动作和返回结果是两件事

我们再给学生一个动作 `introduce`，让它返回一段自我介绍。方法只有 `self` 一个形参时，通过实例调用，括号里就不用填东西。

```python
class Student:
    def introduce(self):
        return "我是" + self.name

    def add_score(self, score):
        self.history.append(score)

a = Student()
a.name = "小明"
a.history = []
message = a.introduce()
result = a.add_score(90)
print(message)
print(result)
print(a.history)
```

```text
我是小明
None
[90]
```

`return` 将一段文字交给了 `message`。`add_score` 没有写 `return`，所以 `result` 得到 `None`。返回值为 `None` 的方法也可以改变对象里的数据。

**改一行**　如果写成 `a.history = a.add_score(90)`，这次调用先修改列表，再把返回的 `None` 赋给 `a.history`。下一次调用就找不到列表的 `append`。试着说明为什么只写 `a.add_score(90)` 就够了。

## 5　看懂报错里多出的那个参数

下面是一次故意写错的实验。我们把异常捕获，让程序把提示打印出来。

```python
class Student:
    def add_score(score):
        print(score)

a = Student()
try:
    a.add_score(90)
except TypeError as error:
    print(error)
```

提示里会出现 `takes 1 positional argument but 2 were given`。定义里只留了一个位置，调用却给了学生对象和 90 两个值。把定义改成 `def add_score(self, score):` 再运行，应该只打印 `90`。

反过来，如果定义是正确的，又写了 `a.add_score(a, 90)`，就重复传了一次 `a`。

> [!info]- 选读 · 括号放在哪里很重要
> 在第 3 节代码末尾试试 `save = b.add_score`，再执行 `save(99)`。第一次只取出方法，第二次才调用。这个方法已经记住了 `b`，称为**绑定方法**。可以用 `print(save.__self__ is b)` 看到 `True`。最后 `b.history` 是 `[72, 99]`。Python 里普通函数在类上能这样参与绑定，背后的规则叫描述器协议，初读记住实验结果就够了。

## 6　独立写，再核对

- **练习 3**　从空文件定义 `Student`。自己给两个学生设置姓名，让同一行 `print(person.introduce())` 在循环里分别打印「我是小明」「我是小红」。
- **练习 4**　增加 `add_score`。手工为每个学生准备一张列表，让第一个人得 90 分，第二个人得 72 分。再用 `Student.add_score` 的写法给第二个人加一次 85 分。

> [!question]- 卡在循环或传参时再展开
> 两个对象创建并设置好属性后，用 `for person in [a, b]:`，在缩进里调用 `person.introduce()` 并打印返回值。最后一次录入写 `Student.add_score(b, 85)`。两张列表依次为 `[90]` 和 `[72, 85]`。如果提示缺少 `history`，回到 O01 检查调用前有没有给这个人设置属性。

**迁移自检**　假设以后看到普通实例方法 `def predict(self, x):` 和调用 `n1.predict(3)`，哪一个值传给哪个参数？

> [!success]- 对照答案
> `self` 指向 `n1` 指向的对象，`x` 得到 `3`。只要读懂这件事，你就已经能读出 lab01 中一次预测调用的传参过程了。

每写一个学生都要手动补上 `name` 和 `history`。下一篇就让 `Student("小明")` 一次准备好两项。

---

[[O01 从字典和函数到第一个类]] ← [[00 总览与学习地图|学习地图]] → [[O03 用 __init__ 准备每个实例]]
