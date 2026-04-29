import os
import math
import numpy as np
from scipy.spatial import cKDTree


def farthest_point_sampling(points_xyz: np.ndarray, num_centers: int, init_idx: int = None) -> np.ndarray:
    """
    标准 FPS：从点云中选取 num_centers 个尽量均匀分布的中心点索引
    """
    n = points_xyz.shape[0]
    num_centers = min(num_centers, n)

    if n == 0:
        return np.array([], dtype=np.int64)

    if init_idx is None:
        init_idx = np.random.randint(0, n)

    centers = np.zeros(num_centers, dtype=np.int64)
    distances = np.full(n, np.inf, dtype=np.float64)

    current = init_idx
    for i in range(num_centers):
        centers[i] = current
        center_point = points_xyz[current]
        dist2 = np.sum((points_xyz - center_point) ** 2, axis=1)
        distances = np.minimum(distances, dist2)
        current = np.argmax(distances)

    return centers


def voxel_prefilter_indices(points_xyz: np.ndarray, voxel_size: float) -> np.ndarray:
    """
    体素预筛选：每个 voxel 只保留一个点索引
    """
    xyz_min = points_xyz.min(axis=0)
    voxel_coord = np.floor((points_xyz - xyz_min) / voxel_size).astype(np.int64)
    _, unique_idx = np.unique(voxel_coord, axis=0, return_index=True)
    return unique_idx


def quickfps_like_sampling(points_xyz: np.ndarray, num_centers: int, voxel_size: float = None) -> np.ndarray:
    """
    QuickFPS 风格近似实现：
    先体素预筛选减少候选点，再在候选点上做 FPS。
    若候选点不足，则自动缩小体素尺寸。
    """
    n = len(points_xyz)
    if n == 0:
        return np.array([], dtype=np.int64)

    if voxel_size is None:
        xyz_min = points_xyz.min(axis=0)
        xyz_max = points_xyz.max(axis=0)
        span = np.maximum(xyz_max - xyz_min, 1e-6)
        volume = span[0] * span[1] * span[2]
        voxel_size = (volume / max(num_centers * 4, 1)) ** (1.0 / 3.0)

    current_voxel = voxel_size
    candidate_idx = None

    for _ in range(8):
        candidate_idx = voxel_prefilter_indices(points_xyz, current_voxel)
        print(f"  voxel_size={current_voxel:.6f}, 候选中心数={len(candidate_idx)}")
        if len(candidate_idx) >= num_centers:
            break
        current_voxel *= 0.7

    if len(candidate_idx) <= num_centers:
        return candidate_idx

    candidate_points = points_xyz[candidate_idx]
    local_idx = farthest_point_sampling(candidate_points, num_centers)
    return candidate_idx[local_idx]


def build_cover_count(total_points: int, nn_indices: np.ndarray) -> np.ndarray:
    """
    根据每个 patch 的邻域索引统计覆盖次数
    """
    cover_count = np.zeros(total_points, dtype=np.int32)
    for i in range(len(nn_indices)):
        cover_count[nn_indices[i]] += 1
    return cover_count


def save_partition_outputs(
    points,
    xyz,
    center_indices,
    center_points,
    nn_indices,
    dists,
    cover_count,
    output_dir,
    save_npz=True,
    save_patch_txt=True,
    save_block_centers_txt=True,
    save_all_patches_with_id_txt=False,
    normalize_patch=False,
):
    """
    保存 patch、txt、中心点和统计文件
    """
    actual_blocks = len(center_indices)
    all_patch_rows = [] if save_all_patches_with_id_txt else None

    print("💾 保存 patch ...")
    for i in range(actual_blocks):
        idx = nn_indices[i]
        patch = points[idx].copy()

        if save_npz:
            save_dict = {
                "points": patch,
                "indices": idx.astype(np.int64),
                "center_index": np.array([center_indices[i]], dtype=np.int64),
                "center_point": center_points[i].astype(np.float32),
                "max_radius": np.array([dists[i].max()], dtype=np.float32),
            }

            if normalize_patch:
                center = patch[:, :3].mean(axis=0, keepdims=True)
                patch_norm = patch.copy()
                patch_norm[:, :3] -= center
                scale = np.linalg.norm(patch_norm[:, :3], axis=1).max()
                scale = max(scale, 1e-6)
                patch_norm[:, :3] /= scale
                save_dict["points_normalized"] = patch_norm
                save_dict["norm_center"] = center.astype(np.float32)
                save_dict["norm_scale"] = np.array([scale], dtype=np.float32)

            np.savez_compressed(os.path.join(output_dir, f"patch_{i:05d}.npz"), **save_dict)

        if save_patch_txt:
            np.savetxt(
                os.path.join(output_dir, f"patch_{i:05d}.txt"),
                patch[:, :3],
                fmt="%.6f"
            )

        if save_all_patches_with_id_txt:
            patch_id_col = np.full((len(idx), 1), i, dtype=np.int32)
            rows = np.hstack([patch[:, :3], patch_id_col])
            all_patch_rows.append(rows)

        if (i + 1) % 100 == 0 or (i + 1) == actual_blocks:
            print(f"  进度: {i + 1}/{actual_blocks}")

    if save_block_centers_txt:
        np.savetxt(
            os.path.join(output_dir, "block_centers.txt"),
            center_points,
            fmt="%.6f"
        )

    if save_all_patches_with_id_txt:
        print("🧩 正在导出总览文件 all_patches_with_id.txt ...")
        all_patch_rows = np.vstack(all_patch_rows)
        np.savetxt(
            os.path.join(output_dir, "all_patches_with_id.txt"),
            all_patch_rows,
            fmt=["%.6f", "%.6f", "%.6f", "%d"]
        )

    uncovered_idx = np.where(cover_count == 0)[0]
    if len(uncovered_idx) > 0:
        np.savetxt(
            os.path.join(output_dir, "uncovered_points.txt"),
            xyz[uncovered_idx],
            fmt="%.6f"
        )

    np.savez_compressed(
        os.path.join(output_dir, "partition_stats.npz"),
        total_points=np.array([len(xyz)], dtype=np.int64),
        num_blocks=np.array([len(center_indices)], dtype=np.int64),
        block_size=np.array([nn_indices.shape[1]], dtype=np.int64),
        mean_cover=np.array([cover_count.mean()], dtype=np.float32),
        min_cover=np.array([cover_count.min()], dtype=np.int32),
        max_cover=np.array([cover_count.max()], dtype=np.int32),
        uncovered_points=np.array([np.sum(cover_count == 0)], dtype=np.int64),
        uncovered_ratio=np.array([np.mean(cover_count == 0)], dtype=np.float32),
        cover_count=cover_count,
        center_indices=center_indices.astype(np.int64),
    )


def partition_quickfps_kdtree_with_refine(
    input_txt: str,
    output_dir: str,
    block_size: int = 2048,
    num_blocks: int = None,
    overlap_factor: float = 2.0,
    use_quickfps: bool = True,
    voxel_size: float = None,
    save_npz: bool = True,
    save_patch_txt: bool = True,
    save_block_centers_txt: bool = True,
    save_all_patches_with_id_txt: bool = False,
    normalize_patch: bool = False,
    random_seed: int = 42,
    refine_uncovered: bool = True,
    uncovered_ratio_threshold: float = 0.03,
    refine_extra_blocks: int = 64,
    max_refine_rounds: int = 2,
):
    """
    QuickFPS + KD-Tree 分块，并支持未覆盖点自动二次补点
    """
    np.random.seed(random_seed)

    print(f"📥 读取点云: {input_txt}")
    print("📂 当前工作目录:", os.getcwd())
    print("📂 输入文件绝对路径:", os.path.abspath(input_txt))

    if not os.path.exists(input_txt):
        raise FileNotFoundError(f"输入文件不存在: {os.path.abspath(input_txt)}")

    points = np.loadtxt(input_txt, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError("输入 txt 至少应包含 3 列：x y z")

    xyz = points[:, :3]
    n = len(points)

    if n == 0:
        raise ValueError("输入点云为空")

    os.makedirs(output_dir, exist_ok=True)

    if num_blocks is None:
        num_blocks = math.ceil((n / block_size) * overlap_factor)

    print(f"✅ 总点数: {n}")
    print(f"📦 每块点数: {block_size}")
    print(f"🔢 第一轮目标块数: {num_blocks}")

    print("🌳 构建 KD-Tree ...")
    kdtree = cKDTree(xyz)

    print("🎯 第一轮选取块中心 ...")
    if use_quickfps:
        center_indices = quickfps_like_sampling(xyz, num_blocks, voxel_size=voxel_size)
    else:
        center_indices = farthest_point_sampling(xyz, num_blocks)

    center_points = xyz[center_indices]
    print(f"✅ 第一轮实际中心数: {len(center_indices)}")

    print("🔍 第一轮 KD-Tree 查询最近邻 ...")
    dists, nn_indices = kdtree.query(center_points, k=block_size, workers=-1)
    if block_size == 1:
        nn_indices = nn_indices[:, None]
        dists = dists[:, None]

    cover_count = build_cover_count(n, nn_indices)
    uncovered_ratio = np.mean(cover_count == 0)
    uncovered_num = np.sum(cover_count == 0)

    print(f"📊 第一轮未覆盖点数: {uncovered_num}")
    print(f"📊 第一轮未覆盖比例: {uncovered_ratio:.6f}")
    print(f"📊 第一轮平均覆盖次数: {cover_count.mean():.6f}")

    if refine_uncovered:
        for r in range(max_refine_rounds):
            uncovered_idx = np.where(cover_count == 0)[0]
            uncovered_num = len(uncovered_idx)
            uncovered_ratio = uncovered_num / n

            if uncovered_ratio <= uncovered_ratio_threshold or uncovered_num == 0:
                print(f"✅ 第 {r+1} 轮补点前已满足阈值，无需继续补点")
                break

            extra_num = min(refine_extra_blocks, uncovered_num)
            print(f"🩹 第 {r+1} 轮补点：从未覆盖点中补充 {extra_num} 个中心")

            uncovered_xyz = xyz[uncovered_idx]
            extra_local_idx = farthest_point_sampling(uncovered_xyz, extra_num)
            extra_center_indices = uncovered_idx[extra_local_idx]

            center_indices = np.concatenate([center_indices, extra_center_indices], axis=0)
            center_points = xyz[center_indices]

            print("🔍 重新 KD-Tree 查询全部中心最近邻 ...")
            dists, nn_indices = kdtree.query(center_points, k=block_size, workers=-1)
            if block_size == 1:
                nn_indices = nn_indices[:, None]
                dists = dists[:, None]

            cover_count = build_cover_count(n, nn_indices)
            uncovered_ratio = np.mean(cover_count == 0)
            uncovered_num = np.sum(cover_count == 0)

            print(f"📊 第 {r+1} 轮补点后未覆盖点数: {uncovered_num}")
            print(f"📊 第 {r+1} 轮补点后未覆盖比例: {uncovered_ratio:.6f}")
            print(f"📊 第 {r+1} 轮补点后平均覆盖次数: {cover_count.mean():.6f}")
            print(f"📊 第 {r+1} 轮补点后最小/最大覆盖次数: {cover_count.min()} / {cover_count.max()}")

    print("🎉 分块与补点完成")
    print(f"📦 最终中心数: {len(center_indices)}")
    print(f"📊 最终未覆盖点数: {np.sum(cover_count == 0)}")
    print(f"📊 最终未覆盖比例: {np.mean(cover_count == 0):.6f}")
    print(f"📊 最终平均覆盖次数: {cover_count.mean():.6f}")
    print(f"📊 最终最小/最大覆盖次数: {cover_count.min()} / {cover_count.max()}")

    save_partition_outputs(
        points=points,
        xyz=xyz,
        center_indices=center_indices,
        center_points=center_points,
        nn_indices=nn_indices,
        dists=dists,
        cover_count=cover_count,
        output_dir=output_dir,
        save_npz=save_npz,
        save_patch_txt=save_patch_txt,
        save_block_centers_txt=save_block_centers_txt,
        save_all_patches_with_id_txt=save_all_patches_with_id_txt,
        normalize_patch=normalize_patch,
    )

    print(f"📁 输出目录: {output_dir}")


if __name__ == "__main__":
    INPUT_FILE = "../data/cleaned_panel.txt"
    OUTPUT_DIR = "../data/panel_blocks_refined 3"

    partition_quickfps_kdtree_with_refine(
        input_txt=INPUT_FILE,
        output_dir=OUTPUT_DIR,
        block_size=2048,
        num_blocks=None,
        overlap_factor=2.0,
        use_quickfps=True,
        voxel_size=None,
        save_npz=True,
        save_patch_txt=True,
        save_block_centers_txt=True,
        save_all_patches_with_id_txt=False,
        normalize_patch=False,
        random_seed=42,

        refine_uncovered=True,
        uncovered_ratio_threshold=0.03,  # 目标：未覆盖比例压到 3% 以下
        refine_extra_blocks=96,          # 每轮先补 96 个中心
        max_refine_rounds=3,             # 最多补 3 轮
    )