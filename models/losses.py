import torch
import torch.nn as nn
import torch.nn.functional as F

# 导入你之前已经编译好的 Chamfer Distance 底层算子
try:
    from extensions.chamfer_dist import ChamferDistanceL1, ChamferDistanceL2
except ImportError:
    print("警告: ChamferDistance 算子未找到，请确认路径是否正确。")

class FESSNetLoss(nn.Module):
    """
    FESS-Net 联合损失函数
    公式: L_Total = L_Recon + lambda * L_Feature
    """
    def __init__(self, lambda_feat=0.5):
        """
        :param lambda_feat: 特征损失的权重系数。训练初期可设小一点，后期调大。
        """
        super().__init__()
        self.lambda_feat = lambda_feat
        # 实例化 CD 距离计算器
        self.chamfer_l1 = ChamferDistanceL1()
        self.chamfer_l2 = ChamferDistanceL2()

    def forward(self, sampled_pts, gt_pts, predicted_logits, pseudo_labels):
        """
        计算单步迭代的总损失
        :param sampled_pts: 模型精简后输出的点云坐标 [B, K, 3]
        :param gt_pts: 原始的完整点云坐标 (Ground Truth) [B, N, 3]
        :param predicted_logits: FESS-Net 采样头输出的原始重要性得分 [B, G]
        :param pseudo_labels: 根据曲率/密度提前算好的真实特征伪标签 [B, G] (0~1之间)
        :return: total_loss, recon_loss, feat_loss
        """
        # ==========================================
        # 1. 重建损失 (Reconstruction Loss)
        # ==========================================
        # 计算精简点云与原始点云之间的双向倒角距离
        # 确保精简后的点云在宏观形状上没有发生严重扭曲或坍塌
        cd_output = self.chamfer_l1(sampled_pts, gt_pts)
        # 如果算子返回的是拆分的元组 (dist1, dist2)
        if isinstance(cd_output, tuple) or isinstance(cd_output, list):
            loss_recon = cd_output[0].mean() + cd_output[1].mean()
        # 如果算子直接返回了最终的单值 Loss (0-d tensor)
        else:
            loss_recon = cd_output
        # ==========================================
        # 2. 特征保持损失 (Feature Preservation Loss)
        # ==========================================
        # 强迫模型预测出的 logits 逼近我们提前算好的红色热力图（伪标签）
        # 使用 BCEWithLogitsLoss 比直接用 MSE 梯度更稳定，且自带 Sigmoid 激活
        loss_feat = F.binary_cross_entropy_with_logits(predicted_logits, pseudo_labels)
        
        # ==========================================
        # 3. 联合总损失 (Total Loss)
        # ==========================================
        loss_total = loss_recon + self.lambda_feat * loss_feat
        
        return loss_total, loss_recon, loss_feat