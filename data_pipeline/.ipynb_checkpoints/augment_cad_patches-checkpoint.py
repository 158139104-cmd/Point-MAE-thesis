import os
import numpy as np
from tqdm import tqdm
from typing import Tuple, List

def generate_synthetic_defects(
    points: np.ndarray, 
    num_holes: int = 2, 
    radius_range: Tuple[float, float] = (0.05, 0.15), 
    edge_margin: float = 0.02, 
    noise_std: float = 0.002
) -> np.ndarray:
    """
    为纯净的 CAD 局部点云注入程序化缺陷（通孔）与传感器噪声，并生成特征伪标签。
    
    数学定义:
        给定点集 P = {p_1, ..., p_N} 属于 R^3。
        设缺陷圆心为 c，半径为 r。
        对于任意点 p_i：
        1. 若欧氏距离 ||p_i - c||_2 < r，则剔除该点 (模拟打孔)。
        2. 若 r <= ||p_i - c||_2 <= r + edge_margin，则标签 L_i = 1 (特征边缘点)。
        3. 否则，L_i = 0 (平坦背景点)。
        最后，P' = P + N(0, \sigma^2) (注入高斯噪声)。

    Args:
        points (np.ndarray): 输入点云，形状为 [N, 3]，类型为 float32。
        num_holes (int): 当前区块需要随机生成的缺陷(孔洞)数量。
        radius_range (Tuple[float, float]): 孔洞半径的均匀分布采样区间 [min, max]。
        edge_margin (float): 定义为“边缘”的环带宽度。距离孔边界在此范围内的点被标记为特征点。
        noise_std (float): 模拟 3D 扫描仪系统误差的高斯噪声标准差 (\sigma)。

    Returns:
        np.ndarray: 增强后的点云张量，形状为 [M, 4]。
                    前 3 列为 X, Y, Z 坐标；第 4 列为类别标签 L_i \in {0, 1}。
    """
    N = points.shape[0]
    labels = np.zeros(N, dtype=np.float32)
    keep_mask = np.ones(N, dtype=bool)

    for _ in range(num_holes):
        # 1. 采样圆心 (Center Sampling)
        center_idx = np.random.choice(N)
        center = points[center_idx]
        
        # 2. 采样半径 (Radius Sampling)
        r = np.random.uniform(radius_range[0], radius_range[1])
        
        # 3. 计算二维欧氏距离 (Euclidean Distance on XY-plane)
        # 假设壁板宏观近似平行于 XY 平面。使用 numpy 的向量化计算加速。
        distances = np.linalg.norm(points[:, :2] - center[:2], axis=1)
        
        # 4. 拓扑相交测试 (Topological Intersection Test)
        # 距离小于半径 r 的点被标记为 False，即被“挖去”
        keep_mask &= (distances > r)
        
        # 5. 伪标签分配 (Pseudo-label Assignment)
        # 提取处于 [r, r + edge_margin] 环带内的点作为高频几何特征
        edge_mask = (distances > r) & (distances <= r + edge_margin)
        labels[edge_mask] = 1.0

    # 应用掩码，过滤点集
    points_kept = points[keep_mask]
    labels_kept = labels[keep_mask]
    
    # 6. 注入高斯测量噪声 (Gaussian Measurement Noise Injection)
    noise = np.random.normal(loc=0.0, scale=noise_std, size=points_kept.shape)
    points_noisy = points_kept + noise
    
    # 7. 张量拼接 (Tensor Concatenation) -> Shape: [M, 4]
    augmented_tensor = np.column_stack((points_noisy, labels_kept))
    
    return augmented_tensor


def build_sim2real_dataset(input_dir: str, output_dir: str, seed: int = 42) -> None:
    """
    批量处理 CAD 数据集，执行 Sim-to-Real 数据管线，并输出学术级统计日志。
    """
    # 设置全局随机种子，确保论文实验的绝对可复现性
    np.random.seed(seed)
    
    os.makedirs(output_dir, exist_ok=True)
    files = [f for f in os.listdir(input_dir) if f.endswith('.txt')]
    total_files = len(files)
    
    if total_files == 0:
        print(f"❌ 错误：在 {input_dir} 中未找到任何 txt 文件。")
        return

    print(f"🚀 开始构建 Sim-to-Real 训练集 | 随机种子: {seed} | 样本总数: {total_files}")
    
    # 学术统计变量
    total_points_processed = 0
    total_feature_points = 0
    
    for file_name in tqdm(files, desc="Processing Patches"):
        input_path = os.path.join(input_dir, file_name)
        output_path = os.path.join(output_dir, file_name)
        
        try:
            # 读取原始张量
            points = np.loadtxt(input_path, dtype=np.float32)[:, :3]
        except Exception as e:
            print(f"⚠️ 读取 {file_name} 失败，已跳过。原因: {e}")
            continue
            
        # 执行数据增强管线
        augmented_data = generate_synthetic_defects(
            points=points, 
            num_holes=np.random.randint(1, 4), # 随机 1~3 个缺陷
            noise_std=0.002
        )
        
        # 累加统计数据以供论文汇报
        total_points_processed += augmented_data.shape[0]
        total_feature_points += np.sum(augmented_data[:, 3]) # 标签为 1 的点数和
        
        # 保存为 [X, Y, Z, Label] 格式
        np.savetxt(output_path, augmented_data, fmt="%.6f")

    # 打印学术级别的统计分析报告 (写入论文 第四章/第五章 的绝佳素材)
    feature_ratio = (total_feature_points / total_points_processed) * 100 if total_points_processed > 0 else 0
    print("-" * 50)
    print("📊 数据集构建报告 (Dataset Generation Report)")
    print(f"✅ 成功处理样本数: {total_files}")
    print(f"✅ 生成有效点云总数: {total_points_processed:,}")
    print(f"🎯 高频特征点 (Label=1) 总数: {int(total_feature_points):,}")
    print(f"📈 类别不平衡比 (特征点占比): {feature_ratio:.2f}%")
    print("-" * 50)
    print(f"🎉 带有伪标签的数据已全部保存至: {output_dir}")

if __name__ == "__main__":
    # 配置路径
    INPUT_CAD_DIR = "./biban"       
    OUTPUT_AUG_DIR = "./biban_labeled" 
    
    # 启动构建流水线
    build_sim2real_dataset(INPUT_CAD_DIR, OUTPUT_AUG_DIR)