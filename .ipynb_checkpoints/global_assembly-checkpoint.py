import os
import glob
import torch
import numpy as np
from tqdm import tqdm
import yaml
from models.P_MAE_FESS import Point_MAE_FESS

# ==========================================
# 1. 核心配置区
# ==========================================
CONFIG_PATH = 'cfgs/finetune_fess.yaml'
# 确认这是你真实跑通的权重路径
WEIGHTS_PATH = "./experiments/run_0414_0351_Finetune/checkpoints/epoch_200.pth"
# 你的 697 个 txt 文件存放的路径
DATA_DIR = "./data/panel_patches" 
# 拼图完成后的输出文件名
OUTPUT_FILE = "assembled_global_panel.xyz"

# ==========================================
# 2. 模型加载
# ==========================================
print(">>> 正在启动 FESS-Net 工业推理引擎...")
with open(CONFIG_PATH, 'r') as f:
    config_dict = yaml.safe_load(f)
class Dict2Obj:
    def __init__(self, d):
        for k, v in d.items():
            setattr(self, k, Dict2Obj(v) if isinstance(v, dict) else v)
config = Dict2Obj(config_dict)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Point_MAE_FESS(config.model).to(device)
model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
model.eval()

# ==========================================
# 3. 自动扫描数据文件
# ==========================================
print(f">>> 正在扫描目标文件夹: {DATA_DIR}")
txt_files = glob.glob(os.path.join(DATA_DIR, "*.txt"))
num_patches = len(txt_files)

if num_patches == 0:
    print(f"⚠️ 警告：在 {DATA_DIR} 目录下没有找到任何 txt 文件！")
    print("请检查你的文件夹路径是否正确拼写。")
    exit()

print(f"✅ 成功找到 {num_patches} 个真实壁板切块文件。")

# ==========================================
# 4. 全局推理与无缝拼接
# ==========================================
global_assembled_points = []

print(f"\n🚀 开始执行全局精简与物理重建...")
with torch.no_grad():
    for file_path in tqdm(txt_files):
        # 1. 读取单个切块数据
        pts_np = np.loadtxt(file_path)
        
        # 保险措施：如果 txt 里有法向量等额外列，我们只取前3列 (X, Y, Z)
        if len(pts_np.shape) == 2 and pts_np.shape[1] > 3:
            pts_np = pts_np[:, :3]
            
        # 2. 动态归一化 (极其关键的一步)
        # 计算这块碎片的几何中心，并把它平移到原点
        center = np.mean(pts_np, axis=0)
        pts_normalized = pts_np - center
        
        # 3. 送入网络进行 95% 极限精简
        pts_tensor = torch.tensor(pts_normalized, dtype=torch.float32).unsqueeze(0).to(device)
        _, sampled_centers, _ = model(pts_tensor, tau=1.0)
        simplified_pts = sampled_centers.squeeze(0).cpu().numpy()
        
        # 4. 逆向还原：把精简后的点推回真实的物理坐标
        restored_pts = simplified_pts + center
        
        # 5. 塞进全局拼图大数组
        global_assembled_points.append(restored_pts)

# ==========================================
# 5. 导出最终成品
# ==========================================
print("\n>>> 正在进行最终缝合...")
# 垂直堆叠，融合成一个巨大的点云
final_point_cloud = np.vstack(global_assembled_points)

# 保存为可以被 CloudCompare 识别的 .xyz 格式
np.savetxt(OUTPUT_FILE, final_point_cloud, fmt="%.6f")

print("="*60)
print(f"🎉 跨域推理与全局拼接大获成功！")
print(f"🔹 处理切块总数 : {num_patches} 块")
print(f"🔹 精简后点云数量 : {final_point_cloud.shape[0]} 点")
print(f"🔹 最终全景文件已保存为 : {OUTPUT_FILE}")
print("="*60)