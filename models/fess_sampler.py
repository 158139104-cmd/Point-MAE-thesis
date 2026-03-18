import torch
import torch.nn as nn
import torch.nn.functional as F

class FESSNetSampler(nn.Module):
    def __init__(self, embed_dim=384, num_heads=6, k_ratio=0.4):
        """
        FESS-Net 语义感知采样器
        :param embed_dim: Point-MAE Encoder 输出的特征维度 (默认384)
        :param num_heads: 注意力头数 
        :param k_ratio: 采样保留比例 (1 - mask_ratio)，默认保留 40%
        """
        super().__init__()
        self.embed_dim = embed_dim
        self.k_ratio = k_ratio
        
        # 1. 语义特征增强：利用注意力机制捕捉 Patch 间的几何关系 [cite: 139, 148]
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(embed_dim)
        
        # 2. 重要性评分模块 (MLP)：将 384 维映射为 1 维重要性得分 [cite: 142, 150]
        self.score_head = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 64),
            nn.LeakyReLU(0.2),
            nn.Linear(64, 1)
        )
        
    def gumbel_softmax_sample(self, logits, tau=1.0, hard=False):
        """
        实现可微分的 Gumbel-Softmax 采样 [cite: 54, 143, 151]
        用于解决采样过程不可导导致的梯度回传中断问题 [cite: 137]
        """
        # 注入 Gumbel 噪声以增加训练时的探索性 [cite: 143]
        gumbel_noise = -torch.empty_like(logits).exponential_().log()
        y = (logits + gumbel_noise) / tau
        y_soft = y.softmax(dim=1)
        
        if hard:
            # 推理阶段使用硬采样（Straight-through estimator）
            index = y_soft.max(dim=1, keepdim=True)[1]
            y_hard = torch.zeros_like(logits).scatter_(1, index, 1.0)
            ret = y_hard - y_soft.detach() + y_soft
        else:
            ret = y_soft
        return ret

    def forward(self, x, tau=1.0):
        """
        前向传播
        :param x: 输入特征，形状为 [Batch, Num_Groups, 384]
        :return: 采样后的索引或掩码概率
        """
        B, N, C = x.shape
        
        # A: 自注意力增强 [cite: 148]
        attn_out, _ = self.attn(x, x, x)
        x = self.norm(x + attn_out)
        
        # B: 概率映射生成热力图得分 [cite: 150, 153]
        logits = self.score_head(x).view(B, N) # [B, N]
        
        # C: 计算保留概率 (Pret) [cite: 156]
        # 在训练模式下使用 Gumbel-Softmax 以保证梯度连通 [cite: 158]
        if self.training:
            # 软采样逻辑：返回每个 Patch 被保留的权重
            soft_mask = self.gumbel_softmax_sample(logits, tau=tau, hard=False)
            return logits, soft_mask
        else:
            # 测试模式：直接根据 Top-K 选出最重要的点
            k = int(N * self.k_ratio)
            _, topk_indices = torch.topk(logits, k, dim=1)
            return logits, topk_indices