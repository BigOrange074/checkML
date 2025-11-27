"""
简单的样本生成脚本 - 适用于本地 GPU/CPU

使用方法:
python scripts/generate_samples.py --model_dir "C:\local_data\logs\2025-11-27\cifar_train_1126_bs32_lr1e-4_bs32" --num_samples 64
"""

import os
import sys
import pickle
import numpy as np
from PIL import Image
import tensorflow as tf
import fire

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from diffusion_tf.tpu_utils import tpu_utils, datasets
from diffusion_tf.diffusion_utils_2 import get_beta_schedule, GaussianDiffusion2
from diffusion_tf.models import unet
import functools


def denormalize_image(img):
    """将图像从 [-1, 1] 范围转换到 [0, 255]"""
    img = (img + 1) * 127.5
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img


def generate_samples(model_dir, num_samples=64, output_dir=None, checkpoint=None, batch_size=16):
    """
    从训练好的模型生成图片样本
    
    Args:
        model_dir: 模型目录路径
        num_samples: 生成样本数量
        output_dir: 输出目录（默认为 model_dir/samples）
        checkpoint: 指定checkpoint路径（默认使用最新的）
        batch_size: 批次大小
    """
    print('=' * 70)
    print('CIFAR-10 扩散模型 - 样本生成')
    print('=' * 70)
    print(f'模型目录: {model_dir}')
    print(f'样本数量: {num_samples}')
    print(f'批次大小: {batch_size}')
    
    # 设置输出目录
    if output_dir is None:
        output_dir = os.path.join(model_dir, 'samples')
    os.makedirs(output_dir, exist_ok=True)
    print(f'输出目录: {output_dir}')
    
    # 加载训练参数
    print('\n加载训练配置...')
    kwargs = tpu_utils.load_train_kwargs(model_dir)
    print(f'  模型: {kwargs["model_name"]}')
    print(f'  数据集: {kwargs["dataset"]}')
    print(f'  扩散步数: {kwargs["num_diffusion_timesteps"]}')
    
    # 设置数据集目录
    if os.name == 'nt':  # Windows
        tfds_data_dir = 'C:\\local_data\\tensorflow_datasets'
    else:  # Linux/Mac
        tfds_data_dir = os.path.expanduser('~/tensorflow_datasets')
    
    # 加载数据集信息
    ds = datasets.get_dataset(kwargs['dataset'], tfds_data_dir=tfds_data_dir)
    image_shape = (ds.image_shape[0], ds.image_shape[1], 3)  # CIFAR-10 is RGB
    print(f'  图像形状: {image_shape}')
    
    # 查找checkpoint
    print('\n查找 checkpoint...')
    if checkpoint is None:
        checkpoint_state = tf.train.get_checkpoint_state(model_dir)
        if checkpoint_state is None:
            print('✗ 未找到 checkpoint')
            return
        checkpoint = checkpoint_state.model_checkpoint_path
    print(f'  使用 checkpoint: {checkpoint}')
    
    # 创建模型
    print('\n创建模型...')
    
    # 创建beta schedule
    betas = get_beta_schedule(
        kwargs.get('beta_schedule', 'linear'),
        beta_start=kwargs.get('beta_start', 0.0001),
        beta_end=kwargs.get('beta_end', 0.02),
        num_diffusion_timesteps=kwargs['num_diffusion_timesteps']
    )
    
    # 创建 diffusion 对象
    diffusion = GaussianDiffusion2(
        betas=betas,
        model_mean_type=kwargs['model_mean_type'],
        model_var_type=kwargs['model_var_type'],
        loss_type=kwargs['loss_type']
    )
    
    # 定义去噪函数
    def denoise_fn(x, t):
        B, H, W, C = x.shape.as_list()
        out_ch = (C * 2) if diffusion.model_var_type == 'learned' else C
        y = None  # CIFAR-10 unconditional
        
        if kwargs['model_name'] == 'unet2d16b2':
            return unet.model(
                x, t=t, y=y, name='model', ch=128, ch_mult=(1, 2, 2, 2), num_res_blocks=2,
                attn_resolutions=(16,), out_ch=out_ch, num_classes=1, dropout=0.0
            )
        raise NotImplementedError(kwargs['model_name'])
    
    print('  ✓ 模型创建完成')
    
    # 创建会话并恢复模型
    print('\n加载模型权重...')
    
    # TensorFlow 1.x 风格的会话配置
    config = tf.compat.v1.ConfigProto()
    config.gpu_options.allow_growth = True
    
    # 禁用eager execution
    tf.compat.v1.disable_eager_execution()
    
    with tf.compat.v1.Session(config=config) as sess:
        # 先构建计算图
        print('  构建计算图...')
        
        # 构建采样图 - 使用批次大小作为形状
        samples_output = diffusion.p_sample_loop(
            denoise_fn=denoise_fn,
            shape=(batch_size,) + image_shape,
            noise_fn=tf.random.normal
        )
        
        # 初始化变量
        print('  初始化变量...')
        sess.run(tf.compat.v1.global_variables_initializer())
        
        # 恢复checkpoint
        print('  恢复checkpoint...')
        saver = tf.compat.v1.train.Saver()
        saver.restore(sess, checkpoint)
        print('  ✓ 权重加载完成')
        
        # 生成样本
        print('\n开始生成样本...')
        all_samples = []
        num_batches = (num_samples + batch_size - 1) // batch_size
        
        for i in range(num_batches):
            current_batch_size = min(batch_size, num_samples - len(all_samples))
            
            # 如果当前批次小于设定批次大小，只取需要的样本
            if current_batch_size < batch_size:
                print(f'  批次 {i+1}/{num_batches} (生成 {current_batch_size} 张图片)...')
                # 生成完整批次但只取需要的
                samples_np = sess.run(samples_output)
                samples_np = samples_np[:current_batch_size]
            else:
                print(f'  批次 {i+1}/{num_batches} (生成 {current_batch_size} 张图片)...')
                samples_np = sess.run(samples_output)
            
            all_samples.append(samples_np)
            print(f'    完成 {len(all_samples) * batch_size if i < num_batches - 1 else num_samples}/{num_samples}')
        
        # 合并所有样本
        all_samples = np.concatenate(all_samples, axis=0)[:num_samples]
        print(f'\n✓ 生成完成！共 {len(all_samples)} 张图片')
        print(f'  样本形状: {all_samples.shape}')
        print(f'  数值范围: [{all_samples.min():.3f}, {all_samples.max():.3f}]')
    
    # 保存样本到 pkl
    print('\n保存样本数据...')
    pkl_filename = os.path.join(output_dir, f'samples_{num_samples}.pkl')
    with open(pkl_filename, 'wb') as f:
        pickle.dump({'samples': all_samples}, f)
    print(f'  ✓ PKL 文件: {pkl_filename}')
    
    # 保存单独的图片
    print('\n保存图片文件...')
    for i, img in enumerate(all_samples):
        img_normalized = denormalize_image(img)
        img_pil = Image.fromarray(img_normalized)
        filename = os.path.join(output_dir, f'sample_{i:04d}.png')
        img_pil.save(filename)
        if (i + 1) % 10 == 0 or i == len(all_samples) - 1:
            print(f'  已保存 {i + 1}/{len(all_samples)} 张图片')
    
    # 创建网格图
    print('\n创建网格预览...')
    grid_size = int(np.ceil(np.sqrt(len(all_samples))))
    img_h, img_w = all_samples.shape[1:3]
    
    grid_img = np.zeros((grid_size * img_h, grid_size * img_w, 3), dtype=np.uint8)
    
    for i, img in enumerate(all_samples):
        row = i // grid_size
        col = i % grid_size
        if row < grid_size and col < grid_size:
            img_normalized = denormalize_image(img)
            grid_img[row*img_h:(row+1)*img_h, col*img_w:(col+1)*img_w] = img_normalized
    
    grid_filename = os.path.join(output_dir, 'grid.png')
    Image.fromarray(grid_img).save(grid_filename)
    print(f'  ✓ 网格图: {grid_filename}')
    
    print('\n' + '=' * 70)
    print('完成！')
    print('=' * 70)
    print(f'输出目录: {output_dir}')
    print(f'  - 单独图片: {len(all_samples)} 张')
    print(f'  - 网格图: grid.png ({grid_size}x{grid_size})')
    print(f'  - PKL 文件: samples_{num_samples}.pkl')
    print('=' * 70)


if __name__ == '__main__':
    fire.Fire(generate_samples)
