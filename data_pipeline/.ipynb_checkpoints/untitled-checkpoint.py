import numpy as np

stats = np.load("../data/panel_blocks 2.0/partition_stats.npz")
cover_count = stats["cover_count"]

num_total = len(cover_count)
num_uncovered = np.sum(cover_count == 0)
ratio_uncovered = num_uncovered / num_total

print("总点数:", num_total)
print("未覆盖点数:", num_uncovered)
print("未覆盖比例:", ratio_uncovered)
print("平均覆盖次数:", stats["mean_cover"][0])
print("最小/最大覆盖次数:", stats["min_cover"][0], stats["max_cover"][0])