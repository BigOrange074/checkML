"""
查看和可视化生成的样本

使用方法:
python view_samples.py --pkl_file "路径/samples_xxx.pkl"
python view_samples.py --pkl_file "路径/samples_xxx.pkl" --save_images --output_dir "output"
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
import argparse


def load_pkl(pkl_file):
    """加载 pickle 文件"""
    print('正在加载文件: {}'.format(pkl_file))
    with open(pkl_file, 'rb') as f:
        data = pickle.load(f)
    print('数据键: {}'.format(list(data.keys())))
    for key, value in data.items():
        print('  {}: shape={}, dtype={}, range=[{:.3f}, {:.3f}]'.format(
            key, value.shape, value.dtype, value.min(), value.max()))
    return data


def denormalize_image(img):
    """将图像从 [-1, 1] 范围转换到 [0, 255]"""
    img = (img + 1) * 127.5
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def show_samples(data, num_images=16):
    """显示生成的样本"""
    samples = data['samples']
    num_images = min(num_images, len(samples))
    
    # 计算网格大小
    grid_size = int(np.ceil(np.sqrt(num_images)))
    
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
    fig.suptitle('生成的样本', fontsize=16)
    
    for i in range(grid_size * grid_size):
        row = i // grid_size
        col = i % grid_size
        ax = axes[row, col] if grid_size > 1 else axes
        
        if i < num_images:
            img = denormalize_image(samples[i])
            ax.imshow(img)
            ax.set_title('样本 {}'.format(i))
        ax.axis('off')
    
    plt.tight_layout()
    plt.show()


def show_progressive_samples(data, sample_idx=0, steps_to_show=10):
    """显示渐进式去噪过程"""
    if 'progressive_samples' not in data:
        print('没有找到 progressive_samples 数据')
        return
    
    progressive = data['progressive_samples']
    # progressive shape: [batch, num_steps, H, W, C]
    
    if sample_idx >= len(progressive):
        sample_idx = 0
        
    sample_progression = progressive[sample_idx]
    num_steps = len(sample_progression)
    
    # 选择要显示的步骤
    step_indices = np.linspace(0, num_steps - 1, steps_to_show, dtype=int)
    
    fig, axes = plt.subplots(2, steps_to_show // 2, figsize=(15, 6))
    fig.suptitle('样本 {} 的去噪过程 (共 {} 步)'.format(sample_idx, num_steps), fontsize=14)
    
    axes = axes.flatten()
    for i, step_idx in enumerate(step_indices):
        img = denormalize_image(sample_progression[step_idx])
        axes[i].imshow(img)
        axes[i].set_title('步骤 {}/{}'.format(step_idx, num_steps))
        axes[i].axis('off')
    
    plt.tight_layout()
    plt.show()


def save_images(data, output_dir, max_images=50):
    """保存图像到文件"""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print('创建输出目录: {}'.format(output_dir))
    
    samples = data['samples']
    num_images = min(max_images, len(samples))
    
    print('正在保存 {} 张图像到 {}'.format(num_images, output_dir))
    
    for i in range(num_images):
        img = denormalize_image(samples[i])
        img_pil = Image.fromarray(img)
        filename = os.path.join(output_dir, 'sample_{:04d}.png'.format(i))
        img_pil.save(filename)
        if (i + 1) % 10 == 0:
            print('  已保存 {}/{} 张图像'.format(i + 1, num_images))
    
    print('完成! 所有图像已保存到: {}'.format(output_dir))


def save_progressive_gif(data, output_dir, sample_idx=0, duration=100):
    """将渐进式去噪过程保存为 GIF 动画"""
    if 'progressive_samples' not in data:
        print('没有找到 progressive_samples 数据')
        return
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    progressive = data['progressive_samples']
    if sample_idx >= len(progressive):
        sample_idx = 0
    
    sample_progression = progressive[sample_idx]
    
    # 转换所有帧
    frames = [Image.fromarray(denormalize_image(frame)) for frame in sample_progression]
    
    # 保存为 GIF
    gif_path = os.path.join(output_dir, 'progressive_sample_{}.gif'.format(sample_idx))
    frames[0].save(
        gif_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration,
        loop=0
    )
    print('GIF 已保存到: {}'.format(gif_path))


def main():
    parser = argparse.ArgumentParser(description='查看和保存扩散模型生成的样本')
    parser.add_argument('--pkl_file', type=str, required=True, help='pkl 文件路径')
    parser.add_argument('--save_images', action='store_true', help='保存图像到文件')
    parser.add_argument('--output_dir', type=str, default='generated_images', help='输出目录')
    parser.add_argument('--show_samples', action='store_true', default=True, help='显示样本网格')
    parser.add_argument('--show_progressive', action='store_true', help='显示去噪过程')
    parser.add_argument('--save_gif', action='store_true', help='保存去噪过程为 GIF')
    parser.add_argument('--num_display', type=int, default=16, help='显示的图像数量')
    parser.add_argument('--sample_idx', type=int, default=0, help='用于渐进式显示的样本索引')
    
    args = parser.parse_args()
    
    # 加载数据
    data = load_pkl(args.pkl_file)
    
    # 保存图像
    if args.save_images:
        save_images(data, args.output_dir)
    
    # 显示样本网格
    if args.show_samples:
        show_samples(data, num_images=args.num_display)
    
    # 显示渐进式去噪过程
    if args.show_progressive:
        show_progressive_samples(data, sample_idx=args.sample_idx)
    
    # 保存 GIF
    if args.save_gif:
        save_progressive_gif(data, args.output_dir, sample_idx=args.sample_idx)


if __name__ == '__main__':
    main()
