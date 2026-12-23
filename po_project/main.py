names = ["Bo", "Chen", "An", "Du", "Bo", "Eve", "Du", "Fan"]
hits  = [4, 7, 7, -1, 9, 0, 6, 11]

if len(names) != len(hits):
    raise ValueError("names 和 hits 长度必须一致")


class Method:
    def __init__(self, time=2.00, bias=-2.00):
        self.time = time
        self.bias = bias

    def change(self, step, d_time, d_bias):
        self.time -= step * d_time
        self.bias -= step * d_bias

    def __call__(self, x):
        y = x * self.time + self.bias
        return y if y >= 0 else 0

    def __enter__(self):
        pass

    def __exit__(self,a,b,c):
        return False
        
m=Method()

class Table:
    def __init__(self, _names, _hits):
        self.skipped_rows = []
        self.player_count = {}   # 玩家 -> 转换后的分数列表
        self.player_max = {}     # 玩家 -> 最高分

        _count = 0

        for name, hit in zip(_names, _hits):
            _count += 1

            # 过滤无效命中
            if not 0 <= hit <= 10:
                self.skipped_rows.append(_count)
                continue

            score = int(m(hit))  # 只计算一次

            if name not in self.player_count:
                self.player_count[name] = []
                self.player_max[name] = score
            else:
                if score > self.player_max[name]:
                    self.player_max[name] = score

            self.player_count[name].append(score)

    def top_players(self, n=3):
        # 按最高分降序排序，返回前 n 个玩家名
        sorted_items = sorted(
            self.player_max.items(),
            key=lambda item: item[1],
            reverse=True
        )
        return [name for name, _ in sorted_items[:n]]


# 实例化
x = Table(names, hits)

result = {}
result["total_rows"] = len(names)
result["skipped_rows"] = x.skipped_rows
result["player_count"] = len(x.player_count)
result["scores"] = x.player_count
result["top3"] = x.top_players(3)
result["passed"] = x.player_max
result["mean"] = sum(x.player_max.values()) / len(x.player_max)

print(result)

with m:
    m.change(0.5,2,0)
    score=int(m(9))
    print(f"""试算命中数  
    新倍率      {m.time}
    新偏移量   {m.bias}
    试算得分    {score}""")