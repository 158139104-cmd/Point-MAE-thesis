import os
import re
import glob
import matplotlib.pyplot as plt

print(">>> 系统正在绕过界面，全自动搜索日志文件...")

# 1. 自动搜索所有 log.txt 文件
log_files = glob.glob('./experiments/**/log.txt', recursive=True)

if len(log_files) == 0:
    print("⚠️ 整个 experiments 文件夹里都没有找到 log.txt。")
    print("这说明原作者的代码可能把日志写进了 .log 后缀的文件，或者没有开启日志保存。")
    exit()

# 2. 找到最新修改的那一个日志（大概率就是你跑 200 epoch 的那个）
log_files.sort(key=os.path.getmtime, reverse=True)
target_log = log_files[0]
print(f"✅ 成功锁定目标日志: {target_log}")

epochs = []
losses = []

# 3. 自动读取并提取数据
with open(target_log, 'r', encoding='utf-8') as f:
    for line in f:
        epoch_match = re.search(r'Epoch\s*\[?(\d+)', line, re.IGNORECASE)
        loss_match = re.search(r'Loss\s*[:=]?\s*([0-9.]+)', line, re.IGNORECASE)
        
        if epoch_match and loss_match:
            epochs.append(int(epoch_match.group(1)))
            losses.append(float(loss_match.group(1)))

if len(epochs) == 0:
    print("⚠️ 日志文件找到了，但里面的格式不对，没抓取到数字。")
    exit()

# 4. 直接画出真实曲线
plt.figure(figsize=(8, 5))
plt.plot(epochs, losses, color='#1f77b4', linewidth=2, label='Training Loss')

plt.title('FESS-Net Real Training Convergence Curve', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Epochs', fontsize=12, fontweight='bold')
plt.ylabel('Total Loss', fontsize=12, fontweight='bold')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()

plt.tight_layout()
plt.savefig('real_fessnet_loss_curve.png', dpi=300)
print(f"🎉 提取大获成功！一共抓取了 {len(epochs)} 轮数据。")
print("✅ 真实的训练曲线 real_fessnet_loss_curve.png 已经生成在你当前的根目录下了！")