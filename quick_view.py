"""
快速查看 pkl 文件的简单脚本

直接修改 PKL_FILE 路径然后运行即可
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os

# ====== 修改这里的文件路径 ======
PKL_FILE = r"C:\\local_data\\logs\\2025-11-25\\cifar_exp1_bs8\\simple_eval\\progressive_samples\\samples_xstartpred_ema1_step000000000_part000000.pkl"
# ==============================


def denormalize_image(img):
    """将图像从 [-1, 1] 范围转换到 [0, 255]"""
    img = (img + 1) * 127.5
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img


print('正在加载文件: {}'.format(PKL_FILE))
with open(PKL_FILE, 'rb') as f:
    data = pickle.load(f)

print('\n数据内容:')
for key, value in data.items():
    print('  {}:'.format(key))
    print('    - shape: {}'.format(value.shape))
    print('    - dtype: {}'.format(value.dtype))
    print('    - 取值范围: [{:.3f}, {:.3f}]'.format(value.min(), value.max()))

# 获取样本
samples = data['samples']
num_samples = len(samples)
print('\n共有 {} 个生成的样本'.format(num_samples))

# 显示前 16 个样本
num_show = min(16, num_samples)
grid_size = int(np.ceil(np.sqrt(num_show)))

plt.figure(figsize=(12, 12))
for i in range(num_show):
    plt.subplot(grid_size, grid_size, i + 1)
    img = denormalize_image(samples[i])
    plt.imshow(img)
    plt.title('样本 {}'.format(i))
    plt.axis('off')

plt.suptitle('生成的样本', fontsize=16)
plt.tight_layout()
plt.savefig('generated_samples_grid.png', dpi=150, bbox_inches='tight')
print('\n网格图已保存到: generated_samples_grid.png')
plt.show()

# 如果有渐进式样本,显示第一个样本的去噪过程
if 'progressive_samples' in data:
    progressive = data['progressive_samples']
    print('\n渐进式样本 shape: {}'.format(progressive.shape))
    
    # 显示第一个样本的去噪过程
    sample_idx = 0
    sample_progression = progressive[sample_idx]
    num_steps = len(sample_progression)
    
    # 选择 10 个关键步骤显示
    steps_to_show = 10
    step_indices = np.linspace(0, num_steps - 1, steps_to_show, dtype=int)
    
    plt.figure(figsize=(15, 6))
    for i, step_idx in enumerate(step_indices):
        plt.subplot(2, steps_to_show // 2, i + 1)
        img = denormalize_image(sample_progression[step_idx])
        plt.imshow(img)
        plt.title('步骤 {}/{}'.format(step_idx, num_steps))
        plt.axis('off')
    
    plt.suptitle('样本 {} 的去噪过程'.format(sample_idx), fontsize=14)
    plt.tight_layout()
    plt.savefig('denoising_process.png', dpi=150, bbox_inches='tight')
    print('去噪过程图已保存到: denoising_process.png')
    plt.show()

# 保存所有样本为单独的 PNG 文件
output_dir = 'generated_images'
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

print('\n正在保存 {} 张图像到 {}/'.format(num_samples, output_dir))
for i in range(num_samples):
    img = denormalize_image(samples[i])
    img_pil = Image.fromarray(img)
    img_pil.save(os.path.join(output_dir, 'sample_{:04d}.png'.format(i)))

print('完成! 所有图像已保存到: {}/'.format(output_dir))
