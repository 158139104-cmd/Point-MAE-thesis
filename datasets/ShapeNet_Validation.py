import h5py
import numpy as np
import os
import torch
from torch.utils.data import Dataset
from tqdm import tqdm
from utils.geometry_processing import get_curvature_pseudo_labels # 导入修正后的函数

def load_shapenet_h5(h5_filename):
    # (这个函数用于读取 PointNet++ 格式的 HDF5)
    f = h5py.File(h5_filename, 'r')
    data = f['data'][:]
    label = f['label'][:]
    f.close()
    return (data, label)

class ShapeNetValidation(Dataset):
    def __init__(self, data_root, 
                 split='test', 
                 target_category='airplane', 
                 knn=30, 
                 percentile=80):
        
        self.data_root = data_root
        # 找到所有 HDF5 文件
        all_files = [os.path.join(self.data_root, f) for f in os.listdir(self.data_root) if f.endswith('.h5')]
        
        # (这是 ShapeNetPart 的类别映射)
        self.category_map = {
            'airplane': 0, 'bag': 1, 'cap': 2, 'car': 3, 'chair': 4,
            'earphone': 5, 'guitar': 6, 'knife': 7, 'lamp': 8, 'laptop': 9,
            'motorbike': 10, 'mug': 11, 'pistol': 12, 'rocket': 13,
            'skateboard': 14, 'table': 15
        }
        
        if target_category not in self.category_map:
            raise ValueError(f"Target category '{target_category}' not found.")
        
        target_label = self.category_map[target_category]
        
        print(f"Loading ShapeNet data for category: {target_category} (Label {target_label})")
        
        self.points_list = []
        self.pseudo_labels_list = []

        # 遍历所有 H5 文件
        for h5_file in all_files:
            # 只加载测试集
            if split not in h5_file:
                continue
                
            data, labels = load_shapenet_h5(h5_file)
            
            # 筛选出目标类别的模型
            target_indices = np.where(labels.flatten() == target_label)[0]
            if len(target_indices) == 0:
                continue
                
            target_data = data[target_indices] # (Num_Models, Num_Points, 3)
            
            print(f"Processing {h5_file}, found {len(target_data)} models...")
            
            # 为筛选出的模型计算伪标签
            for pc_np in tqdm(target_data):
                # pc_np (Num_Points, 3)
                p_labels, _ = get_curvature_pseudo_labels(
                    pc_np, 
                    knn=knn, 
                    linearity_percentile=percentile
                )
                
                self.points_list.append(pc_np)
                self.pseudo_labels_list.append(p_labels)

        print(f"Finished loading. Total models: {len(self.points_list)}")

    def __getitem__(self, idx):
        points = self.points_list[idx]
        pseudo_labels = self.pseudo_labels_list[idx]
        
        # 转换为 PyTorch Tensors
        # (Point-MAE 可能需要归一化，但我们先用原始点云)
        return {
            "points": torch.tensor(points, dtype=torch.float32),
            "pseudo_labels": torch.tensor(pseudo_labels, dtype=torch.int64)
        }

    def __len__(self):
        return len(self.points_list)