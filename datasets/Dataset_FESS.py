import os
import torch
import numpy as np
import h5py
from torch.utils.data import Dataset

class ShapeNet_FESS_Dataset(Dataset):
    """
    专为 FESS-Net 定制的点云数据集加载器。
    不仅输出点云坐标，还输出用于监督特征保留的“伪标签（Pseudo Labels）”。
    """
    def __init__(self, data_root, split='train', num_points=2048):
        super().__init__()
        self.data_root = data_root
        self.split = split
        self.num_points = num_points
        
        # 1. 加载点云数据路径 (以 ShapeNet HDF5 为例)
        # 这里的路径和原版 Point-MAE 保持一致，确保能读到原数据
        self.data_list_file = os.path.join(data_root, f'{split}_hdf5_file_list.txt')
        
        # 读取包含所有 .h5 文件名的列表
        with open(self.data_list_file, 'r') as f:
            lines = f.readlines()
        
        self.file_list = [line.strip() for line in lines]
        self.all_data = []
        self.all_labels = [] # 这里是分类标签（比如识别是不是飞机），精简任务中其实用不到
        
        # 提前把数据加载到内存中加速读取（如果数据太大，后续可改为按需读取）
        print(f">>> 正在加载 {split} 数据集，请稍候...")
        for h5_name in self.file_list:
            data_path = os.path.join(data_root, os.path.basename(h5_name))
            with h5py.File(data_path, 'r') as f:
                self.all_data.append(f['data'][:])
                self.all_labels.append(f['label'][:])
                
        self.all_data = np.concatenate(self.all_data, axis=0)
        self.all_labels = np.concatenate(self.all_labels, axis=0)
        print(f">>> {split} 数据集加载完成，共计 {self.all_data.shape[0]} 个样本。")

    def __len__(self):
        return self.all_data.shape[0]

    def _get_pseudo_label(self, point_cloud):
        """
        [核心创新点] 动态生成特征伪标签 (或者从你存好的文件夹里读取)
        这里用一个简单的“曲率/坐标方差”模拟你之前生成的红色热力图。
        后续你可以把这部分替换成读取你真实算好的曲率文件。
        """
        # --- 模拟逻辑：假设距离中心点越远（边缘），重要性越高 ---
        # 计算每个点到几何中心的距离，并归一化到 0~1 作为伪标签
        centroid = np.mean(point_cloud, axis=0)
        distances = np.linalg.norm(point_cloud - centroid, axis=1)
        
        # 归一化到 [0, 1]，边缘得分高，平滑区域得分低
        pseudo_labels = (distances - distances.min()) / (distances.max() - distances.min() + 1e-8)
        
        # 如果你之前已经把曲率存成了 .npy 文件，你可以这样写：
        # pseudo_labels = np.load(f"/path/to/labels/{index}.npy")
        
        return pseudo_labels

    def _random_sample(self, point_cloud):
        """对点云进行随机下采样到指定点数 (例如 2048)"""
        N = point_cloud.shape[0]
        if N >= self.num_points:
            # 如果点多了，随机挑 2048 个
            choice = np.random.choice(N, self.num_points, replace=False)
        else:
            # 如果点少了，允许重复采样补齐 2048 个
            choice = np.random.choice(N, self.num_points, replace=True)
        return point_cloud[choice, :]

    def __getitem__(self, index):
        # 1. 获取原始点云
        pts = self.all_data[index] # 原始点数可能大于 2048
        
        # 2. 采样到固定点数
        pts = self._random_sample(pts)
        
        # 3. 数据增强 (仅在训练集使用)
        if self.split == 'train':
            # 随机缩放
            scale = np.random.uniform(0.8, 1.2)
            pts = pts * scale
            # 随机平移
            shift = np.random.uniform(-0.1, 0.1, (1, 3))
            pts = pts + shift
            
        # 4. 获取伪标签（重要性得分图）
        # 注意：这里的伪标签必须和当前的点云顺序一一对应
        pseudo_labels = self._get_pseudo_label(pts)
        
        # 5. 转换为 PyTorch Tensor 并返回
        pts_tensor = torch.from_numpy(pts).float()
        labels_tensor = torch.from_numpy(pseudo_labels).float()
        
        # pts_tensor: [2048, 3], labels_tensor: [2048]
        return pts_tensor, labels_tensor