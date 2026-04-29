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
    print(f"使用设备: {device}")

    print(">>> 2. 正在唤醒沉睡的 FESS-Net 大脑...")
    model = Point_MAE_FESS(config.model).to(device)
    
    # 加载刚刚训练好的 epoch 300 权重（使用正确路径）
    weight_path = '/root/Point-MAE/checkpoints/fess_k0.4_lam0.5/epoch_300.pth'
    
    # 如果上述路径不存在，尝试相对路径
    if not os.path.exists(weight_path):
        weight_path = './checkpoints/fess_k0.4_lam0.5/epoch_300.pth'
    
    if not os.path.exists(weight_path):
        weight_path = './fess_k0.4_lam0.5/epoch_300.pth'
    
    if os.path.exists(weight_path):
        print(f"正在加载权重: {weight_path}")
        print(f"文件大小: {os.path.getsize(weight_path) / (1024**2):.2f} MB")
        
        # 加载 checkpoint
        checkpoint = torch.load(weight_path, map_location=device)
        
        # 处理不同的 checkpoint 格式
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                print(f"成功加载训练权重 (Epoch: {checkpoint.get('epoch', 'N/A')})")
                if 'loss' in checkpoint:
                    print(f"训练损失: {checkpoint['loss']:.4f}")
            elif 'state_dict' in checkpoint:
                model.load_state_dict(checkpoint['state_dict'])
                print("成功加载训练权重")
            else:
                model.load_state_dict(checkpoint)
                print("成功加载训练权重")
        else:
            model.load_state_dict(checkpoint)
            print("成功加载训练权重")
    else:
        print(f"❌ 找不到权重文件，尝试过的路径:")
        print(f"   - /root/Point-MAE/checkpoints/fess_k0.4_lam0.5/epoch_300.pth")
        print(f"   - ./checkpoints/fess_k0.4_lam0.5/epoch_300.pth")
        print(f"   - ./fess_k0.4_lam0.5/epoch_300.pth")
        
        # 尝试查找所有可能的 epoch_300.pth 文件
        print("\n正在搜索系统中的 epoch_300.pth 文件...")
        os.system("find /root -name 'epoch_300.pth' -type f 2>/dev/null | head -5")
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
    
    print(f"测试样本 #{sample_idx}，原点云点数: {pts.shape[0]}")
    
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
    print(f"精简比例: {sampled_np.shape[0] / pts_np.shape[0] * 100:.2f}%")

    print(">>> 5. 正在渲染 3D 对比图...")
    fig = plt.figure(figsize=(14, 6))
    
    # --- 绘制原始点云 ---
    ax1 = fig.add_subplot(121, projection='3d')
    scatter1 = ax1.scatter(pts_np[:, 0], pts_np[:, 1], pts_np[:, 2], 
                          c=pts_np[:, 2], cmap='viridis', s=1, alpha=0.6)
    ax1.set_title(f"Original Point Cloud ({pts_np.shape[0]} pts)", fontsize=12)
    ax1.axis('off') # 关掉丑陋的坐标轴
    # 调整视角让飞机看起来更顺眼
    ax1.view_init(elev=20, azim=-45) 

    # --- 绘制精简后的点云 ---
    ax2 = fig.add_subplot(122, projection='3d')
    scatter2 = ax2.scatter(sampled_np[:, 0], sampled_np[:, 1], sampled_np[:, 2], 
                          c=sampled_np[:, 2], cmap='hot', s=2, alpha=0.8)
    ax2.set_title(f"FESS-Net Downsampled ({sampled_np.shape[0]} pts)", fontsize=12)
    ax2.axis('off')
    ax2.view_init(elev=20, azim=-45)
    
    # 添加颜色条
    cbar1 = plt.colorbar(scatter1, ax=ax1, shrink=0.5, pad=0.1)
    cbar1.set_label('Z-coordinate', fontsize=8)
    cbar2 = plt.colorbar(scatter2, ax=ax2, shrink=0.5, pad=0.1)
    cbar2.set_label('Z-coordinate', fontsize=8)

    # 保存图片
    save_path = 'fess_result_visualization_epoch300.png'
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ 渲染完成！请在左侧文件树中找到并下载图纸：{save_path}")
    
    # 额外保存统计信息
    info_path = 'fess_result_info.txt'
    with open(info_path, 'w') as f:
        f.write("=== FESS-Net 精简结果 ===\n")
        f.write(f"权重文件: {weight_path}\n")
        f.write(f"测试样本索引: {sample_idx}\n")
        f.write(f"原点云数量: {pts_np.shape[0]}\n")
        f.write(f"精简后点云数量: {sampled_np.shape[0]}\n")
        f.write(f"精简比例: {sampled_np.shape[0] / pts_np.shape[0] * 100:.2f}%\n")
        f.write(f"保存图像: {save_path}\n")
    print(f"✅ 统计信息已保存：{info_path}")

if __name__ == '__main__':
    main()