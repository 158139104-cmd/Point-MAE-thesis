# 文件: utils/geometry_processing.py
import open3d as o3d
import numpy as np

def get_curvature_pseudo_labels(point_cloud_np, 
                                knn=30, 
                                linearity_percentile=80):
    """
    [终极兼容版] 使用“线性度”稳健地区分边缘和平面。
    此版本兼容新旧 Open3D，解决了 remove_duplicated_points 的返回值差异问题。
    """
    # --- 1. 预处理和清洗 (保持不变) ---
    if not isinstance(point_cloud_np, np.ndarray) or point_cloud_np.ndim != 2 or point_cloud_np.shape[1] != 3:
        raise ValueError("输入点云必须是形状为 (N, 3) 的 NumPy 数组。")
    finite_mask = np.isfinite(point_cloud_np).all(axis=1)
    original_points_valid = point_cloud_np[finite_mask]
    if len(original_points_valid) < knn:
        return np.zeros(len(point_cloud_np)), np.zeros(len(point_cloud_np))

    # --- 2. 移除重复点 (兼容性修改的核心) ---
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(original_points_valid)
    
    # 【核心兼容性修改】
    # 手动构建从原始点到去重后点的映射，不依赖于函数的返回值
    # 1. 获取唯一的点和它们的逆向索引
    unique_points, inverse_indices = np.unique(np.asarray(pcd.points), axis=0, return_inverse=True)
    
    # 2. 用这些唯一的点创建一个新的 PointCloud 对象
    pcd_clean = o3d.geometry.PointCloud()
    pcd_clean.points = o3d.utility.Vector3dVector(unique_points)
    
    if len(pcd_clean.points) < knn:
        print(f"警告：移除重复点后，剩余点数 ({len(pcd_clean.points)}) 少于 knn ({knn})。")
        return np.zeros(len(point_cloud_np)), np.zeros(len(point_cloud_np))
        
    # --- 3. 计算协方差 (现在在 pcd_clean 上操作) ---
    try:
        pcd_clean.estimate_covariances(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=knn))
        covariances = np.asarray(pcd_clean.covariances)
    except Exception as e:
        print(f"[错误] Open3D 无法估计协方差: {e}")
        return np.zeros(len(point_cloud_np)), np.zeros(len(point_cloud_np))

    if covariances.shape != (len(pcd_clean.points), 3, 3) or not np.isfinite(covariances).all():
        print("[错误] 计算出的协方差矩阵包含无效值或形状不正确。")
        return np.zeros(len(point_cloud_np)), np.zeros(len(point_cloud_np))

    # --- 4. 计算特征值和线性度 (保持不变) ---
    eigenvalues = np.linalg.eigvalsh(covariances)
    lambda_2 = eigenvalues[:, 2]
    lambda_1 = eigenvalues[:, 1]
    linearity = (lambda_2 - lambda_1) / (lambda_2 + 1e-9)
    linearity = np.nan_to_num(linearity, nan=0.0)

    # --- 5. 映射结果回原始点云 (现在使用我们自己计算的 inverse_indices) ---
    # `linearity` 的长度与 `unique_points` 相同
    # `inverse_indices` 将 `original_points_valid` 中的每个点映射到 `unique_points` 的索引
    scores_for_valid_points = linearity[inverse_indices]
    
    # 创建一个全零数组，然后只在有效点的位置填充分数
    full_feature_scores = np.zeros(len(point_cloud_np))
    full_feature_scores[finite_mask] = scores_for_valid_points

    if len(full_feature_scores) > 0 and linearity_percentile < 100:
        threshold_value = np.percentile(full_feature_scores, linearity_percentile)
        pseudo_labels = (full_feature_scores > threshold_value).astype(int)
    else:
        pseudo_labels = np.zeros_like(full_feature_scores, dtype=int)

    return pseudo_labels, full_feature_scores