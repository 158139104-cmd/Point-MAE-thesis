import os
import torch
import numpy as np
from torch.utils.data import Dataset

class PanelPatchDataset(Dataset):
    """
    面向带有 0.73% 极度不平衡伪标签的四维航空壁板点云微调加载器。
    支持 X, Y, Z, Label 的同步读取与同步数据增强。
    """
    def __init__(self, data_dir, num_points=2048, partition='train'):
        super().__init__()
        self.data_dir = data_dir
        self.num_points = num_points
        self.partition = partition
        
        all_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.txt')])
        total_files = len(all_files)
        
        if total_files == 0:
            raise FileNotFoundError(f"目录 {data_dir} 中未找到任何 txt 文件。")

        # 严格的数据集划分：Train (80%), Val (20%) - 必须固定随机种子保证可复现
        np.random.seed(42)
        indices = np.random.permutation(total_files)
        split_idx = int(total_files * 0.8)
        
        if partition == 'train':
            self.file_list = [all_files[i] for i in indices[:split_idx]]
        elif partition == 'val':
            self.file_list = [all_files[i] for i in indices[split_idx:]]
            
        print(f"📦 已挂载 [{partition.upper()}] 数据集，共 {len(self.file_list)} 个样本。")

    def pc_normalize(self, pc):
        """ 仅对前三维几何坐标 (XYZ) 进行空间归一化 """
        centroid = np.mean(pc, axis=0)
        pc = pc - centroid
        m = np.max(np.sqrt(np.sum(pc**2, axis=1)))
        if m > 1e-6:
            pc = pc / m
        return pc

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        file_path = os.path.join(self.data_dir, self.file_list[idx])
        
        # 读取四列数据：X, Y, Z, Label
        raw_data = np.loadtxt(file_path, dtype=np.float32)
        
        # --- 1. 严格的点数截断与补齐 (确保严格对齐网络输入的 2048 点) ---
        current_points = raw_data.shape[0]
        if current_points >= self.num_points:
            choice = np.random.choice(current_points, self.num_points, replace=False)
        else:
            # 如果点数不够，有放回采样补充
            choice = np.random.choice(current_points, self.num_points, replace=True)
            
        raw_data = raw_data[choice, :]
        
        # 分离坐标与标签
        pc = raw_data[:, :3]    # 形状: [2048, 3]
        labels = raw_data[:, 3] # 形状: [2048]

        # --- 2. 几何归一化 (注意：绝对不能归一化标签！) ---
        pc = self.pc_normalize(pc)

        # --- 3. 同步数据增强 (仅在 Train 阶段开启) ---
        if self.partition == 'train':
            # A. 随机缩放 (不改变拓扑，无需修改标签)
            scale = np.random.uniform(0.8, 1.25)
            pc = pc * scale
            
            # B. 随机平移 (不改变拓扑，无需修改标签)
            pc += np.random.uniform(-0.1, 0.1, (3,))

        # 转换为 Tensor 返回
        return torch.tensor(pc, dtype=torch.float32), torch.tensor(labels, dtype=torch.float32)


# ================= 本地测试开关 =================
if __name__ == "__main__":
    # ⚠️ 请确保你的 data/biban_labeled 文件夹在这里
    test_dataset = PanelPatchDataset(data_dir="./data/biban_labeled", partition='train')
    
    xyz, label = test_dataset[0]
    print(f"\n✅ 成功读取一个区块！")
    print(f"坐标张量形状: {xyz.shape} (预期: [2048, 3])")
    print(f"标签张量形状: {label.shape} (预期: [2048])")
    print(f"该区块包含的高频特征点数量: {int(torch.sum(label).item())}")