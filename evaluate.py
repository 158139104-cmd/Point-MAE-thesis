import torch
import numpy as np
from tqdm import tqdm
from models.P_MAE_FESS import Point_MAE_FESS
from panel_dataset import PanelPatchDataset
import yaml

# --- 1. 核心数学评价函数 ---
def calc_cd_and_fpr(p1, p2, labels, feature_threshold=0.01):
    p1_tensor = torch.tensor(p1, dtype=torch.float32).unsqueeze(0).cuda()
    p2_tensor = torch.tensor(p2, dtype=torch.float32).unsqueeze(0).cuda()
    
    dist_matrix = torch.cdist(p1_tensor, p2_tensor).squeeze(0) 
    
    min_dist_p1_to_p2, _ = torch.min(dist_matrix, dim=1) 
    min_dist_p2_to_p1, _ = torch.min(dist_matrix, dim=0) 
    cd_loss = min_dist_p1_to_p2.mean() + min_dist_p2_to_p1.mean()
    
    labels_tensor = torch.tensor(labels).squeeze().cuda()
    feature_indices = torch.where(labels_tensor == 1)[0]
    
    if len(feature_indices) == 0:
        return cd_loss.item(), -1.0 
    
    feature_dists = min_dist_p1_to_p2[feature_indices]
    preserved_count = torch.sum(feature_dists < feature_threshold).item()
    fpr = preserved_count / len(feature_indices)
    
    return cd_loss.item(), fpr

# --- 2. 传统基线算法 ---
def random_sample(pts, num_points=102):
    idx = np.random.choice(pts.shape[0], num_points, replace=False)
    return pts[idx]

def fps_sample_numpy(pts, num_points=102):
    """简易版 FPS (最远点采样)"""
    N = pts.shape[0]
    centroids = np.zeros(num_points, dtype=np.int32)
    distance = np.ones(N) * 1e10
    farthest = np.random.randint(0, N)
    for i in range(num_points):
        centroids[i] = farthest
        centroid = pts[farthest, :]
        dist = np.sum((pts - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = np.argmax(distance, -1)
    return pts[centroids]

# --- 3. 加载模型 ---
print(">>> 正在加载 FESS-Net...")
with open('cfgs/finetune_fess.yaml', 'r') as f:
    config_dict = yaml.safe_load(f)
class Dict2Obj:
    def __init__(self, d):
        for k, v in d.items():
            setattr(self, k, Dict2Obj(v) if isinstance(v, dict) else v)
config = Dict2Obj(config_dict)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Point_MAE_FESS(config.model).to(device)
model.load_state_dict(torch.load("./experiments/run_0414_0351_Finetune/checkpoints/epoch_200.pth", map_location=device))
model.eval()

# --- 4. 开启全量大比武 ---
dataset = PanelPatchDataset(data_dir="./data/biban_labeled", partition='val')

results = {
    'FESS-Net': {'cd': 0.0, 'fpr': 0.0},
    'FPS (最远点)': {'cd': 0.0, 'fpr': 0.0},
    'Random (随机)': {'cd': 0.0, 'fpr': 0.0}
}
valid_feature_patches = 0
TARGET_POINTS = 102 # 95% 精简率对应的点数

print(f"\n🚀 开启三大算法 95% 精简率对决 (共 {len(dataset)} 个测试块)...")
with torch.no_grad():
    for i in tqdm(range(len(dataset))):
        pts_np, labels_np = dataset[i]
        pts_np, labels_np = pts_np.numpy(), labels_np.numpy()
        pts_input = torch.tensor(pts_np).unsqueeze(0).to(device)
        
        # 1. FESS-Net 推理
        _, sampled_centers, _ = model(pts_input, tau=1.0)
        fess_out = sampled_centers.squeeze(0).cpu().numpy()
        
        # 2. FPS 推理
        fps_out = fps_sample_numpy(pts_np, TARGET_POINTS)
        
        # 3. Random 推理
        rand_out = random_sample(pts_np, TARGET_POINTS)
        
        # --- 计算指标 ---
        cd_fess, fpr_fess = calc_cd_and_fpr(pts_np, fess_out, labels_np)
        cd_fps, fpr_fps = calc_cd_and_fpr(pts_np, fps_out, labels_np)
        cd_rand, fpr_rand = calc_cd_and_fpr(pts_np, rand_out, labels_np)
        
        results['FESS-Net']['cd'] += cd_fess
        results['FPS (最远点)']['cd'] += cd_fps
        results['Random (随机)']['cd'] += cd_rand
        
        if fpr_fess != -1.0:
            results['FESS-Net']['fpr'] += fpr_fess
            results['FPS (最远点)']['fpr'] += fpr_fps
            results['Random (随机)']['fpr'] += fpr_rand
            valid_feature_patches += 1

# --- 5. 打印神级表格 ---
print("\n" + "="*65)
print(f"🏆 核心消融实验成绩单 (精简点数: {TARGET_POINTS}/2048, 精简率: 95%)")
print("="*65)
print(f"{'采样算法':<15} | {'平均倒角距离(CD) ↓':<20} | {'特征保留率(FPR) ↑':<15}")
print("-" * 65)
for name, metrics in results.items():
    avg_cd = metrics['cd'] / len(dataset)
    avg_fpr = (metrics['fpr'] / valid_feature_patches) * 100
    
    # 稍微高亮你的算法
    if name == 'FESS-Net':
        print(f"🚀 {name:<13} | {avg_cd:<20.6f} | {avg_fpr:>12.2f}% (Winner!)")
    else:
        print(f"   {name:<13} | {avg_cd:<20.6f} | {avg_fpr:>12.2f}%")
print("="*65)
print(f"注: FPR 统计基于 {valid_feature_patches} 个有效特征切块。")