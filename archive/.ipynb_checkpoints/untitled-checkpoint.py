# 临时跑一下这段代码提取原始带有标签的点云
from panel_dataset import PanelPatchDataset
import numpy as np

dataset = PanelPatchDataset(data_dir="./data/biban_labeled", partition='val') # 或者 train，根据你上面搜出来的索引
pts, labels = dataset[1] # 取出那个有 12 个特征点的切块
pts_np = pts.numpy()
labels_np = labels.numpy().reshape(-1, 1)

# 把坐标和标签拼在一起: [2048, 4]
data_with_labels = np.hstack((pts_np, labels_np))
np.savetxt("check_labels.txt", data_with_labels, fmt="%.6f")
print("带有真实标签的点云已导出！")