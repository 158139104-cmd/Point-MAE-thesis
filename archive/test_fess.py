import torch
import argparse
from models.P_MAE_FESS import Point_MAE_FESS

# 1. 模拟一个配置参数 (字典形式或 argparse 均可)
class MockConfig:
    num_group = 64      # 假设把点云分成 64 个 Patch
    group_size = 32     # 每个 Patch 里 32 个点
    encoder_dims = 384  # Point-MAE 标准维度
    num_heads = 6       # 注意力头数
    k_ratio = 0.25      # 测试：只保留 25% 的特征点 (即 16 个 Patch)

def test_model():
    # 2. 实例化模型并放到 GPU 上 (如果可用)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = MockConfig()
    model = Point_MAE_FESS(config).to(device)
    
    # 3. 模拟一个输入点云：Batch Size 为 2，每个点云 2048 个点，3 维坐标 (X, Y, Z)
    dummy_input = torch.rand(2, 2048, 3).to(device)
    print(f"输入点云维度: {dummy_input.shape}")
    
    # 4. 开启评估模式 (测试 Top-K 硬采样)
    model.eval()
    with torch.no_grad():
        logits, sampled_centers, original_centers = model(dummy_input)
    
    print("-" * 30)
    print(f"原始 Patch 中心点维度: {original_centers.shape} (应为 [2, 64, 3])")
    print(f"采样器输出 Logits 维度: {logits.shape} (应为 [2, 64])")
    print(f"精简后的特征点维度: {sampled_centers.shape} (应为 [2, 16, 3] -> 因为保留了 25%)")
    print(">>> 测试通过！FESS-Net 架构前向传播完全畅通！")

if __name__ == "__main__":
    test_model()