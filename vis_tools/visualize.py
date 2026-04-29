import os
import torch
import yaml
import numpy as np
import matplotlib
matplotlib.use('Agg') # 核心：强制 matplotlib 在后台绘图，防止在无界面的 Linux 服务器上报错
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 导入我们的模型和数据集
from models.P_MAE_FESS import Point_MAE_FESS
from datasets.Dataset_FESS import ShapeNet_FESS_Dataset

def load_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    class Dict2Obj:
        def __init__(self, dictionary):
            for key, value in dictionary.items():
                if isinstance(value, dict):
                    setattr(self, key, Dict2Obj(value))
                else:
                    setattr(self, key, value)
    return Dict2Obj(config)

def main():
    print(">>> 1. 正在准备手术台 (加载配置)...")
    config = load_config('cfgs/finetune_fess.yaml')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(">>> 2. 正在唤醒沉睡的 FESS-Net 大脑...")
    model = Point_MAE_FESS(config.model).to(device)
    
    # 加载你刚刚历经 300 Epoch 训练好的权重
    weight_path = './fess_net_epoch_300.pth'
    if os.path.exists(weight_path):
        model.load_state_dict(torch.load(weight_path, map_location=device))
        print(f"成功加载训练权重: {weight_path}")
    else:
        print(f"❌ 找不到权重文件 {weight_path}，请检查路径！")
        return

    # 切换到评估/推理模式（这会触发你代码里 Hard Sampling 的 Top-K 物理精简逻辑）
    model.eval()

    print(">>> 3. 从机库中随机推拉出一架测试飞机...")
    # 这里我们切到 'test' 集，看看模型对没见过的飞机表现如何
    data_root = './data/shapenetcore_partanno_segmentation_benchmark_v0_normal/hdf5_data'
    test_dataset = ShapeNet_FESS_Dataset(data_root=data_root, split='test', num_points=2048)
    
    # 随机挑选一个样本
    sample_idx = np.random.randint(0, len(test_dataset))
    pts, _ = test_dataset[sample_idx]
    
    # 增加 Batch 维度并送入 GPU: [2048, 3] -> [1, 2048, 3]
    pts_input = pts.unsqueeze(0).to(device)

    print(">>> 4. FESS-Net 正在执行特征感知精简...")
    with torch.no_grad(): # 推理时不需要计算梯度
        # 前向传播，模型会输出保留下来的点云 (sampled_centers)
        logits, sampled_centers, original_centers = model(pts_input)
    
    # 将张量挪回 CPU 并转换为 Numpy 以便绘图
    pts_np = pts_input.squeeze().cpu().numpy()
    sampled_np = sampled_centers.squeeze().cpu().numpy()
    
    print(f"原点云数量: {pts_np.shape[0]} | 精简后点云数量: {sampled_np.shape[0]}")

    print(">>> 5. 正在渲染 3D 对比图...")
    fig = plt.figure(figsize=(12, 6))
    
    # --- 绘制原始点云 ---
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.scatter(pts_np[:, 0], pts_np[:, 1], pts_np[:, 2], c='blue', s=2, alpha=0.5)
    ax1.set_title(f"Original Point Cloud ({pts_np.shape[0]} pts)")
    ax1.axis('off') # 关掉丑陋的坐标轴
    # 调整视角让飞机看起来更顺眼
    ax1.view_init(elev=20, azim=-45) 

    # --- 绘制精简后的点云 ---
    ax2 = fig.add_subplot(122, projection='3d')
    ax2.scatter(sampled_np[:, 0], sampled_np[:, 1], sampled_np[:, 2], c='red', s=10, alpha=0.9)
    ax2.set_title(f"FESS-Net Downsampled ({sampled_np.shape[0]} pts)")
    ax2.axis('off')
    ax2.view_init(elev=20, azim=-45)

    # 保存图片
    save_path = 'fess_result_visualization.png'
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ 渲染完成！请在左侧文件树中找到并下载图纸：{save_path}")

if __name__ == '__main__':
    main()