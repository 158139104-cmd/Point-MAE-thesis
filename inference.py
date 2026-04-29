import torch
import os
import numpy as np
from models.P_MAE_FESS import Point_MAE_FESS
from panel_dataset import PanelPatchDataset
import yaml

# 1. 读取配置和模型
with open('cfgs/finetune_fess.yaml', 'r') as f:
    config = yaml.safe_load(f)
class Dict2Obj:
    def __init__(self, d):
        for k, v in d.items():
            setattr(self, k, Dict2Obj(v) if isinstance(v, dict) else v)
config = Dict2Obj(config)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = Point_MAE_FESS(config.model).to(device)

# ==========================================
# ⚠️ 请修改这里：填入你刚才生成的真实 epoch_10.pth 的路径
weight_path = "./experiments/run_0414_0212_Finetune/checkpoints/epoch_10.pth"
# ==========================================

model.load_state_dict(torch.load(weight_path, map_location=device))
model.eval() # 切换到测试模式，关闭 Dropout
print("✅ 模型权重加载成功！")

# 2. 随便拿一个验证集区块
dataset = PanelPatchDataset(data_dir="./data/biban_labeled", partition='val')
pts, labels = dataset[0] # 取出第一个区块
pts_input = pts.unsqueeze(0).to(device) # 增加 Batch 维度: [1, 2048, 3]

# 3. 让网络进行精简 (Forward Pass)
with torch.no_grad():
    # 测试时，tau 可以设低一点，让采样变得更“硬”（更确信）
    logits, sampled_centers, _ = model(pts_input, tau=0.5)

# 4. 取出精简后的点云并保存
out_points = sampled_centers.squeeze(0).cpu().numpy() # [512, 3]

os.makedirs("test_outputs", exist_ok=True)
np.savetxt("test_outputs/original_2048.txt", pts.numpy(), fmt="%.6f")
np.savetxt("test_outputs/simplified_512.txt", out_points, fmt="%.6f")

print(f"🎉 推理完成！")
print(f"原始点云 (2048点) 已保存至: test_outputs/original_2048.txt")
print(f"精简点云 (512点) 已保存至: test_outputs/simplified_512.txt")