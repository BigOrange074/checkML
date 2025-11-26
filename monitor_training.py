"""
监控和可视化训练进度的脚本
包括：生成样本图像、计算FID、可视化按timestep的损失分布
"""

import os
import sys
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from datetime import datetime
import pickle

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from diffusion_tf.diffusion_utils_2 import GaussianDiffusion2, get_beta_schedule
from diffusion_tf.models import unet
from diffusion_tf.tpu_utils import datasets
import functools


def load_latest_checkpoint(model_dir):
    """加载最新的checkpoint"""
    latest_ckpt = tf.compat.v1.train.latest_checkpoint(model_dir)
    if latest_ckpt is None:
        raise ValueError(f"在 {model_dir} 中未找到checkpoint")
    
    # 提取步数
    step = int(latest_ckpt.split('-')[-1])
    return latest_ckpt, step


def create_model_from_checkpoint(model_dir):
    """从checkpoint创建模型"""
    # 这里需要根据实际模型配置来创建
    # 默认使用CIFAR配置
    from scripts.run_cifar import Model
    
    # 默认超参数
    kwargs = {
        'model_name': 'unet2d16b2',
        'beta_schedule': 'linear',
        'beta_start': 0.0001,
        'beta_end': 0.02,
        'num_diffusion_timesteps': 1000,
        'model_mean_type': 'eps',
        'model_var_type': 'fixedsmall',
        'loss_type': 'mse',
        'dropout': 0.1,
        'randflip': True
    }
    
    # 尝试从kwargs.json加载
    kwargs_file = os.path.join(model_dir, 'kwargs.json')
    if os.path.exists(kwargs_file):
        import json
        with open(kwargs_file, 'r') as f:
            kwargs = json.load(f)
    
    # 创建数据集以获取num_classes
    ds = datasets.get_dataset('cifar10', tfds_data_dir='C:\\local_data\\tensorflow_datasets')
    
    model = Model(
        model_name=kwargs['model_name'],
        betas=get_beta_schedule(
            kwargs['beta_schedule'], 
            beta_start=kwargs['beta_start'], 
            beta_end=kwargs['beta_end'],
            num_diffusion_timesteps=kwargs['num_diffusion_timesteps']
        ),
        model_mean_type=kwargs['model_mean_type'],
        model_var_type=kwargs['model_var_type'],
        loss_type=kwargs['loss_type'],
        num_classes=ds.num_classes,
        dropout=kwargs.get('dropout', 0.1),
        randflip=kwargs.get('randflip', True)
    )
    
    return model, kwargs


def generate_samples(model_dir, num_samples=16, image_size=32, output_dir=None):
    """从训练好的模型生成样本图片"""
    print(f"从 {model_dir} 生成样本...")
    
    if output_dir is None:
        output_dir = model_dir
    
    # 加载checkpoint
    ckpt_path, step = load_latest_checkpoint(model_dir)
    print(f"加载checkpoint: {ckpt_path} (步数: {step})")
    
    # 创建模型
    model, kwargs = create_model_from_checkpoint(model_dir)
    
    # 使用TensorFlow 1.x 兼容模式
    tf.compat.v1.disable_v2_behavior()
    
    with tf.compat.v1.Session() as sess:
        # 创建dummy输入
        dummy_noise = tf.random.normal([num_samples, image_size, image_size, 3])
        dummy_labels = tf.zeros([num_samples], dtype=tf.int32)
        
        # 生成样本
        samples_dict = model.samples_fn(dummy_noise, dummy_labels)
        samples = samples_dict['samples']
        
        # 恢复checkpoint
        saver = tf.compat.v1.train.Saver()
        saver.restore(sess, ckpt_path)
        
        # 运行生成
        print("开始生成样本...")
        generated_samples = sess.run(samples)
    
    # 反归一化到[0, 1]
    generated_samples = (generated_samples + 1) / 2
    generated_samples = np.clip(generated_samples, 0, 1)
    
    # 可视化
    grid_size = int(np.ceil(np.sqrt(num_samples)))
    fig, axes = plt.subplots(grid_size, grid_size, figsize=(12, 12))
    axes = axes.flatten()
    
    for i in range(num_samples):
        axes[i].imshow(generated_samples[i])
        axes[i].axis('off')
    
    for i in range(num_samples, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    
    # 保存图像
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_path = os.path.join(output_dir, f'samples_step{step}_{timestamp}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"样本已保存到: {save_path}")
    
    # 保存numpy数组
    np_save_path = os.path.join(output_dir, f'samples_step{step}_{timestamp}.npy')
    np.save(np_save_path, generated_samples)
    print(f"样本数组已保存到: {np_save_path}")
    
    plt.show()
    
    return generated_samples


def analyze_loss_by_timestep(model_dir, num_batches=10):
    """分析不同timestep的损失分布"""
    print(f"分析 {model_dir} 的按timestep损失分布...")
    
    # 加载checkpoint
    ckpt_path, step = load_latest_checkpoint(model_dir)
    print(f"加载checkpoint: {ckpt_path} (步数: {step})")
    
    # 创建模型
    model, kwargs = create_model_from_checkpoint(model_dir)
    
    # 加载数据集
    ds = datasets.get_dataset('cifar10', tfds_data_dir='C:\\local_data\\tensorflow_datasets')
    
    # 创建输入pipeline
    def input_fn(params):
        batch_size = params['batch_size']
        return ds.train_input_fn(batch_size=batch_size)
    
    # 收集不同timestep的损失
    timestep_losses = {t: [] for t in range(kwargs['num_diffusion_timesteps'])}
    
    # 使用TensorFlow 1.x 兼容模式
    tf.compat.v1.disable_v2_behavior()
    
    with tf.compat.v1.Session() as sess:
        # 创建输入
        dataset = input_fn({'batch_size': 32})
        iterator = dataset.make_one_shot_iterator()
        next_batch = iterator.get_next()
        
        # 创建损失计算图
        images = next_batch['image']
        labels = next_batch['label']
        
        # 对所有timestep计算损失
        all_timesteps = tf.range(kwargs['num_diffusion_timesteps'])
        
        # 恢复checkpoint
        saver = tf.compat.v1.train.Saver()
        saver.restore(sess, ckpt_path)
        
        print("计算按timestep的损失...")
        for batch_idx in range(num_batches):
            imgs, lbls = sess.run([images, labels])
            
            for t in range(0, kwargs['num_diffusion_timesteps'], 50):  # 每50步采样一次
                # 计算该timestep的损失
                t_tensor = tf.constant([t] * imgs.shape[0], dtype=tf.int32)
                losses = model.diffusion.training_losses(
                    denoise_fn=functools.partial(model._denoise, y=lbls, dropout=0),
                    x_start=(imgs / 127.5) - 1.0,  # 归一化
                    t=t_tensor
                )
                
                loss_value = sess.run(tf.reduce_mean(losses))
                timestep_losses[t].append(loss_value)
            
            if (batch_idx + 1) % 5 == 0:
                print(f"  处理批次: {batch_idx + 1}/{num_batches}")
    
    # 计算统计
    timesteps = sorted([t for t in timestep_losses.keys() if len(timestep_losses[t]) > 0])
    mean_losses = [np.mean(timestep_losses[t]) for t in timesteps]
    std_losses = [np.std(timestep_losses[t]) for t in timesteps]
    
    # 可视化
    plt.figure(figsize=(12, 6))
    plt.plot(timesteps, mean_losses, 'b-', linewidth=2, label='Mean Loss')
    plt.fill_between(timesteps, 
                     np.array(mean_losses) - np.array(std_losses),
                     np.array(mean_losses) + np.array(std_losses),
                     alpha=0.3, label='±1 std')
    plt.xlabel('Timestep', fontsize=12)
    plt.ylabel('Loss', fontsize=12)
    plt.title(f'Loss by Timestep (Step {step})', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 保存
    save_path = os.path.join(model_dir, f'loss_by_timestep_step{step}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Timestep损失分布已保存到: {save_path}")
    
    plt.show()
    
    return timesteps, mean_losses, std_losses


def print_checkpoint_info(model_dir):
    """打印checkpoint信息"""
    print(f"\n{'='*60}")
    print(f"模型目录: {model_dir}")
    print(f"{'='*60}")
    
    # 查找checkpoint
    ckpt_path, step = load_latest_checkpoint(model_dir)
    print(f"最新checkpoint: {os.path.basename(ckpt_path)}")
    print(f"训练步数: {step:,}")
    
    # 读取checkpoint中的变量
    reader = tf.compat.v1.train.load_checkpoint(ckpt_path)
    var_to_shape_map = reader.get_variable_to_shape_map()
    
    print(f"变量数量: {len(var_to_shape_map)}")
    
    # 计算总参数量
    total_params = sum(np.prod(shape) for shape in var_to_shape_map.values())
    print(f"总参数量: {total_params:,}")
    
    # 显示部分变量
    print("\n前10个变量:")
    for i, (key, shape) in enumerate(sorted(var_to_shape_map.items())[:10]):
        print(f"  {key}: {shape}")
    
    print(f"{'='*60}\n")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='监控训练进度')
    parser.add_argument('--model_dir', type=str, required=True, help='模型目录')
    parser.add_argument('--mode', type=str, default='samples', 
                       choices=['samples', 'loss_analysis', 'info'],
                       help='运行模式')
    parser.add_argument('--num_samples', type=int, default=16, help='生成的样本数量')
    parser.add_argument('--num_batches', type=int, default=10, help='分析损失的批次数')
    
    args = parser.parse_args()
    
    if args.mode == 'info':
        print_checkpoint_info(args.model_dir)
    elif args.mode == 'samples':
        generate_samples(args.model_dir, num_samples=args.num_samples)
    elif args.mode == 'loss_analysis':
        analyze_loss_by_timestep(args.model_dir, num_batches=args.num_batches)
