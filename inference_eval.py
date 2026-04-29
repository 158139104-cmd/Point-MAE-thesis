import torch
import os
import numpy as np
from models.P_MAE_FESS import Point_MAE_FESS
from panel_dataset import PanelPatchDataset
import yaml

def load_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    class Dict2Obj:
        def __init__(self, d):
            for k, v in d.items():
                setattr(self, k, Dict2Obj(v) if isinstance(v, dict) else v)
    return Dict2Obj(config)

config = load_config('cfgs/finetune_fess.yaml')
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Point_MAE_FESS(config.model).to(device)

# 加载权重
weight_path = "./experiments/run_0414_0351_Finetune/checkpoints/epoch_200.pth"
model.load_state_dict(torch.load(weight_path, map_location=device))
model.eval()
print("✅ 模型权重加载成功！")

# ==========================================
# 🌟 [核心修改] 启动雷达，寻找带有明显孔洞的切块
# ==========================================
dataset = PanelPatchDataset(data_dir="./data/biban_labeled", partition='val')

print("\n>>> 正在验证集内开启雷达扫描，寻找孔洞特征块...")
target_idx = -1
for i in range(len(dataset)):
    _, labels = dataset[i]
    feature_count = int(labels.sum().item())
    
    # 找一个特征点数量在 10 到 30 之间的切块 (这意味着孔洞比较完整)
    if 10 <= feature_count <= 30:
        target_idx = i
        print(f"🎯 锁定目标！第 {i} 号切块包含 {feature_count} 个高频特征点！")
        break

if target_idx == -1:
    print("⚠️ 没找到符合条件的切块，只能勉强用第一个了...")
    target_idx = 0

pts, labels = dataset[target_idx]
pts_input = pts.unsqueeze(0).to(device)

# 执行精简
with torch.no_grad():
    logits, sampled_centers, _ = model(pts_input, tau=1.0)
out_points = sampled_centers.squeeze(0).cpu().numpy()

# 导出
os.makedirs("test_outputs", exist_ok=True)
np.savetxt("test_outputs/eval_original_2048.txt", pts.numpy(), fmt="%.6f")
np.savetxt("test_outputs/eval_simplified_102.txt", out_points, fmt="%.6f")

print(f"\n🎉 导出完成！请去 test_outputs 下载这组带有真实孔洞的数据！")