import torch
import torch.nn as nn

# =====================================================================
# ⚠️ 注意：以下导入路径需要根据你实际的 Point-MAE 源码文件名进行确认
# 通常官方源码的文件名叫 Point_MAE.py 或者 point_mae.py
# 这里的 Group 是点云分块模块(FPS+kNN)，Encoder 是 Transformer 主干
# =====================================================================
try:
    from .Point_MAE import Group, Encoder
except ImportError:
    print("提示: 未找到 .Point_MAE，请检查 models 目录下原始 Point-MAE 的文件名并修改此处的 import")
    # 如果你的文件名是小写，请取消下面这行的注释并删除上面的 try-except
    # from .point_mae import Group, Encoder 

# 导入你之前编写的 FESS-Net 采样器
from .fess_sampler import FESSNetSampler

class Point_MAE_FESS(nn.Module):
    """
    基于 Point-MAE 骨干的特征保持点云精简网络 (FESS-Net)
    包含:
      1. Group: 局部 Patch 划分
      2. Encoder: 提取高维几何语义特征 (384维)
      3. Sampler: 预测特征重要性并进行可微分/Top-K采样
    """
    def __init__(self, config):
        super().__init__()
        print(">>> 正在初始化 Point-MAE + FESS-Net 联合架构 ...")
        
        self.config = config
        
        # 1. 局部点云分块模块 (Patch Embedding)
        # 将输入的 2048 个点，划分为 num_group 个 Patch (例如 64 个)
        self.group_divider = Group(num_group=config.num_group, group_size=config.group_size)
        
        # 2. 视觉大模型骨干：Point-MAE Encoder
        # 提取蕴含在 3D 几何中的高维特征，输出维度默认为 384
        self.encoder = Encoder(encoder_channel=config.encoder_dims)
        
        # 3. 语义感知采样头：FESS-Net Sampler
        # 获取要保留的比例，如果 config 中没有显式定义 k_ratio，则通过 mask_ratio 推导
        # 例如 mask_ratio = 0.6，则 k_ratio (保留比例) = 0.4
        k_ratio = getattr(config, 'k_ratio', 1.0 - getattr(config, 'mask_ratio', 0.6))
        
        self.sampler = FESSNetSampler(
            embed_dim=config.encoder_dims,  # 384维特征输入
            num_heads=getattr(config, 'num_heads', 6), # 多头注意力头数
            k_ratio=k_ratio                 # 保留点云的比例
        )

    def forward(self, pts, tau=1.0):
        """
        网络前向传播流水线
        :param pts: 原始输入点云，形状为 [Batch_Size, N, 3] (例如 [32, 2048, 3])
        :param tau: Gumbel-Softmax 温度系数 (训练初期大，后期小，推理时不用)
        :return: logits (用于计算特征损失), sampled_centers (精简后的点云), original_centers (完整的 Patch 中心点)
        """
        # ========================================================
        # 第一阶段：点云序列化与特征提取 (Point-MAE Backbone)
        # ========================================================
        
        # 1. 划分 Patch，获取邻域点和中心点
        # neighborhood 形状: [B, G, K, 3] -> B:批次, G:分块数(如64), K:块内点数(如32)
        # center 形状: [B, G, 3] -> 这些中心点就是我们要进行精简的候选点
        neighborhood, center = self.group_divider(pts)
        
        # 2. 提取高维语义特征
        # group_input_tokens 形状: [B, G, 384]
        group_input_tokens = self.encoder(neighborhood)
        
        # ========================================================
        # 第二阶段：语义感知采样与精简 (FESS-Net)
        # ========================================================
        
        # 3. 将高维特征送入 FESS-Net 采样器
        # logits 形状: [B, G]，代表每个 Patch 被保留的原始重要性得分 (用于求 Loss)
        # sample_result: 训练时是 Gumbel-Softmax 的软掩码，测试时是 Top-K 的索引
        logits, sample_result = self.sampler(group_input_tokens, tau=tau)
        
        # 4. 根据采样结果，提取精简后的点云坐标
        if self.training:
            # 训练模式下，为了保持梯度连通性，我们不直接丢弃点，
            # 而是利用软掩码对特征/坐标进行加权 (Soft Sampling)
            # soft_mask 形状扩展为 [B, G, 1] 以便与三维坐标相乘
            soft_mask = sample_result.unsqueeze(-1)
            
            # 这里的 sampled_centers 在训练阶段主要用于向后传递梯度
            # 真正的几何形状控制由重建损失（Chamfer Distance）约束
            sampled_centers = center * soft_mask 
            
        else:
            # 测试/推理模式下，执行真正的“物理精简” (Hard Sampling)
            # sample_result 这里是 Top-K 选出的索引，形状为 [B, K_保留]
            B, G, _ = center.shape
            # 生成批次索引，以便正确地从每个 Batch 中提取对应的点
            batch_indices = torch.arange(B, device=center.device).unsqueeze(-1)
            
            # 利用高级索引提取保留下来的 Patch 中心点坐标
            # 形状变为: [B, K_保留, 3]
            sampled_centers = center[batch_indices, sample_result, :]

        # logits 用于与你生成的“红色热力图（伪标签）”计算特征损失 L_Feature
        # sampled_centers 即为你最终要输出给 SolidWorks 或配准算法的“精简点云”
        return logits, sampled_centers, center