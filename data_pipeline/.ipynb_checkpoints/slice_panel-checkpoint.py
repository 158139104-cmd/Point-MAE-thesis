import os
import numpy as np
from scipy.spatial import cKDTree

def slice_point_cloud(input_txt, output_dir, points_per_patch=2048, overlap_ratio=1.2):
    """
    将百万级大尺度点云切分为固定点数的小区块
    """
    # 1. 读取数据
    print(f"📥 正在读取原始壁板数据: {input_txt} ... (数据量大，请耐心等待几秒)")
    points = np.loadtxt(input_txt)
    total_points = len(points)
    print(f"✅ 读取成功！总点云规模: {total_points} 个点")

    # 2. 准备存放小区块的“果盘”（输出文件夹）
    os.makedirs(output_dir, exist_ok=True)

    # 3. 计算需要切多少刀
    # 乘以 overlap_ratio (1.2) 是为了让相邻的区块之间有 20% 的重叠。
    # 这样能防止刚好处于边界的“孔洞”被一刀切成两半导致特征丢失。
    num_patches = int((total_points / points_per_patch) * overlap_ratio)
    print(f"🔪 计算完毕：准备将壁板切分为 {num_patches} 个小区块...")

    # 4. 构建 KD-Tree (这是空间搜索的核心算法，能瞬间找到某个点周围的邻居)
    print("🌳 正在构建三维空间 KD-Tree 索引...")
    kdtree = cKDTree(points[:, :3]) # 只取 X, Y, Z 前三列构建空间树

    # 5. 选取“下刀点”（种子点）
    # 我们在整个壁板上随机撒下 num_patches 个种子点，以它们为中心去挖取局部区块
    np.random.seed(42) # 设定随机种子，保证每次切出来的结果一模一样
    seed_indices = np.random.choice(total_points, num_patches, replace=False)
    seed_points = points[seed_indices, :3]

    # 6. 开始高频切块动作
    print("🍉 开始挖掘局部区块并保存...")
    for i, seed in enumerate(seed_points):
        # 核心魔法：从大壁板中，找出距离当前种子点最近的 2048 个点
        distances, patch_indices = kdtree.query(seed, k=points_per_patch)
        
        # 把这 2048 个点单独提取出来
        patch_data = points[patch_indices]
        
        # 保存到新文件夹，命名格式如 patch_0000.txt, patch_0001.txt
        save_path = os.path.join(output_dir, f"patch_{i:04d}.txt")
        np.savetxt(save_path, patch_data, fmt="%.6f") # 保留6位小数，节省硬盘空间
        
        if (i + 1) % 100 == 0:
            print(f"  流水线进度: 已生成 {i + 1}/{num_patches} 块...")

    print(f"🎉 大功告成！所有切块已成功保存至: {output_dir}")

if __name__ == "__main__":
    # ⚠️ 请在这里修改为你真实的 txt 文件路径
    INPUT_FILE = "./data/point-ground.txt"       # 你的 100 万点大文件
    OUTPUT_FOLDER = "./data/panel_patches" # 你希望保存小区块的新文件夹
    
    slice_point_cloud(INPUT_FILE, OUTPUT_FOLDER)