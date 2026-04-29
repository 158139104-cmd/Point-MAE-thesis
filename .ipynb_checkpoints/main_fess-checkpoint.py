import os
import argparse
import yaml
import torch
import torch.optim as optim
import torch.nn.functional as F
import datetime
import shutil
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter  # [新增] 引入 TensorBoard 监控
from tqdm import tqdm

# 导入你的三大件
from models.P_MAE_FESS import Point_MAE_FESS
from models.losses import FESSNetLoss
from panel_dataset import PanelPatchDataset  # 挂载我们成功测试的 4D 数据集

def load_config(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    class Dict2Obj:
        def __init__(self, dictionary):
            for key, value in dictionary.items():
                if isinstance(value, dict):
                    setattr(self, key, Dict2Obj(value))
                else:
                    setattr(self, key, value)
    return Dict2Obj(config)

def main():
    parser = argparse.ArgumentParser(description='FESS-Net Training Pipeline for Aircraft Panels')
    parser.add_argument('--config', type=str, default='cfgs/finetune_fess.yaml', help='配置文件路径')
    parser.add_argument('--data_root', type=str, default='./data/biban_labeled', help='四维伪标签数据集根目录')
    args = parser.parse_args()

    # ==========================================
    # 🌟 [核心新增] 自动化实验舱与备份机制
    # ==========================================
    current_time = datetime.datetime.now().strftime("%m%d_%H%M") # 获取当前时间，如 0416_1430
    exp_name = f"run_{current_time}_Finetune"
    exp_dir = os.path.join("./experiments", exp_name)
    
    # 自动创建专属文件夹
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    log_dir = os.path.join(exp_dir, "logs")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    # 自动备份施工图纸 (yaml)，防止遗忘参数
    shutil.copy(args.config, os.path.join(exp_dir, "config_copy.yaml"))
    
    # 启动 TensorBoard 记录员
    writer = SummaryWriter(log_dir=log_dir)
    print(f"🚀 实验舱已建立: {exp_dir}")
    print(f"📊 TensorBoard 记录已开启，运行完毕后可使用 tensorboard --logdir={log_dir} 查看。")
    # ==========================================

    config = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("\n>>> 正在搭建数据管道...")
    train_dataset = PanelPatchDataset(data_dir=args.data_root, num_points=2048, partition='train')
    train_loader = DataLoader(train_dataset, batch_size=config.dataset.batch_size, shuffle=True, num_workers=config.dataset.num_workers)

    print(">>> 正在组装大模型大脑...")
    model = Point_MAE_FESS(config.model).to(device)

    # 如果有预训练权重，可以在这里解开注释加载
    # pretrain_path = "./experiments/pretrain/point-mae-pretrain.pth"
    # if os.path.exists(pretrain_path):
    #     model.load_state_dict(torch.load(pretrain_path), strict=False)
    #     print("✅ 已成功加载 Point-MAE 预训练权重！")

    print(">>> 正在配置打分老师与优化器...")
    criterion = FESSNetLoss(lambda_feat=config.model.lambda_feat).to(device)

    backbone_params = []
    head_params = []
    for name, param in model.named_parameters():
        if 'sampler' in name:
            head_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = optim.AdamW([
        {'params': backbone_params, 'lr': config.optimizer.kwargs.lr * config.backbone_lr_multiplier},
        {'params': head_params, 'lr': config.optimizer.kwargs.lr}
    ], weight_decay=config.optimizer.kwargs.weight_decay)

    # 定义惩罚权重 (针对那 6 个特征点)
    POS_WEIGHT = torch.tensor([135.0]).to(device)

    print(">>> 点火！开始训练流水线...")
    epochs = config.scheduler.kwargs.epochs
    global_step = 0 # 用于 TensorBoard 画曲线的横坐标
    
    for epoch in range(epochs):
        model.train()
        total_loss_epoch = 0.0
        recon_loss_epoch = 0.0
        feat_loss_epoch = 0.0
        
        pbar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{epochs}]")
        for pts, pseudo_labels in pbar:
            pts = pts.to(device)
            pseudo_labels = pseudo_labels.to(device)
            
            optimizer.zero_grad()
            
            # 前向传播
            logits, sampled_centers, original_centers = model(pts, tau=config.model.tau)
            
            # 空间特征对齐
            dist_matrix = torch.cdist(original_centers, pts)  
            _, min_indices = torch.min(dist_matrix, dim=-1)   
            pseudo_labels_aligned = torch.gather(pseudo_labels, 1, min_indices) 
            
            # 基础损失计算
            loss_total_base, loss_recon, loss_feat_base = criterion(sampled_centers, original_centers, logits, pseudo_labels_aligned)
            
            # ==========================================
            # ⚠️ 危险区：维度碰撞测试 
            # ==========================================
            try:
                # 尝试用 BCEWithLogitsLoss 施加 135 倍惩罚
                weighted_bce_criterion = torch.nn.BCEWithLogitsLoss(pos_weight=POS_WEIGHT)
                # 我们假设 logits 和标签可以直接对齐，如果不行这里会报错
                loss_feat_weighted = weighted_bce_criterion(logits.view(-1), pseudo_labels_aligned.view(-1))
            except Exception as e:
                # 如果因为维度报错，立刻捕获，并打印出最关键的情报！
                print(f"\n[预料之中的报错] 张量维度不匹配！请把以下信息发给 AI：")
                print(f"-> Logits 形状: {logits.shape}")
                print(f"-> Labels 形状: {pseudo_labels_aligned.shape}")
                
                # 为了不让程序死掉，暂时用原来的 feat_loss 顶替
                loss_feat_weighted = loss_feat_base * 50.0  # 暂时粗暴放大 50 倍
            
            # 最终的联合损失
            loss_total = loss_recon + config.model.lambda_feat * loss_feat_weighted
            
            # 反向传播
            loss_total.backward()
            optimizer.step()
            
            # 记录数据
            total_loss_epoch += loss_total.item()
            recon_loss_epoch += loss_recon.item()
            feat_loss_epoch += loss_feat_weighted.item()
            
            pbar.set_postfix({'Total': f"{loss_total.item():.4f}", 'Recon': f"{loss_recon.item():.4f}", 'Weighted_Feat': f"{loss_feat_weighted.item():.4f}"})
            
            # [新增] 实时向 TensorBoard 写入当前 Step 的 Loss
            writer.add_scalar('Loss/Train_Total', loss_total.item(), global_step)
            writer.add_scalar('Loss/Train_Recon', loss_recon.item(), global_step)
            writer.add_scalar('Loss/Train_Feat_Weighted', loss_feat_weighted.item(), global_step)
            global_step += 1
            
        print(f"==> Epoch {epoch+1} 结束 | 平均总损失: {total_loss_epoch/len(train_loader):.4f}")
        
        # 保存权重
        if (epoch + 1) % 10 == 0:
            save_path = os.path.join(ckpt_dir, f"epoch_{epoch+1}.pth")
            torch.save(model.state_dict(), save_path)
            print(f"💾 模型已安全归档至: {save_path}")

    # 训练结束，关闭记录员
    writer.close()
    print("✅ 所有训练任务圆满完成！")

if __name__ == '__main__':
    main()