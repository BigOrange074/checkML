#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
计算生成样本的FID (Fréchet Inception Distance) 分数
FID越低表示生成质量越好
"""

import os
import sys
import numpy as np
import tensorflow as tf
import pickle
from PIL import Image
import fire
from scipy import linalg

# 添加项目路径
sys.path.insert(0, os.path.dirname(__file__))


def load_inception_model():
    """加载预训练的Inception V3模型用于特征提取"""
    print('加载 Inception V3 模型...')
    model = tf.keras.applications.InceptionV3(
        include_top=False,
        pooling='avg',
        input_shape=(299, 299, 3),
        weights='imagenet'
    )
    print('  ✓ 模型加载完成')
    return model


def preprocess_images(images):
    """
    预处理图像用于Inception模型
    Args:
        images: numpy array, shape [N, H, W, C], range [0, 255] or [-1, 1]
    Returns:
        preprocessed images, shape [N, 299, 299, 3], range [-1, 1]
    """
    # 如果是 [-1, 1] 范围，转换到 [0, 255]
    if images.min() < 0:
        images = (images + 1) / 2 * 255
    
    images = np.clip(images, 0, 255).astype(np.uint8)
    
    # 调整大小到 299x299
    processed = []
    for img in images:
        if img.shape[:2] != (299, 299):
            img_pil = Image.fromarray(img)
            img_pil = img_pil.resize((299, 299), Image.BILINEAR)
            img = np.array(img_pil)
        processed.append(img)
    
    processed = np.array(processed, dtype=np.float32)
    
    # Inception预处理：[0, 255] -> [-1, 1]
    processed = (processed / 127.5) - 1.0
    
    return processed


def get_inception_features(images, model, batch_size=32):
    """
    提取Inception特征
    Args:
        images: numpy array [N, H, W, C]
        model: Inception模型
        batch_size: 批次大小
    Returns:
        features: numpy array [N, 2048]
    """
    print(f'提取特征 (共 {len(images)} 张图片)...')
    
    # 预处理
    images = preprocess_images(images)
    
    # 批次提取特征
    features = []
    num_batches = (len(images) + batch_size - 1) // batch_size
    
    for i in range(num_batches):
        start_idx = i * batch_size
        end_idx = min(start_idx + batch_size, len(images))
        batch = images[start_idx:end_idx]
        
        batch_features = model.predict(batch, verbose=0)
        features.append(batch_features)
        
        if (i + 1) % 10 == 0 or (i + 1) == num_batches:
            print(f'  进度: {end_idx}/{len(images)}')
    
    features = np.concatenate(features, axis=0)
    print(f'  ✓ 特征提取完成，形状: {features.shape}')
    
    return features


def calculate_fid_from_statistics(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """
    从统计量计算FID
    Args:
        mu1, sigma1: 第一个分布的均值和协方差
        mu2, sigma2: 第二个分布的均值和协方差
        eps: 数值稳定性参数
    Returns:
        FID分数
    """
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    
    assert mu1.shape == mu2.shape, f'均值形状不匹配: {mu1.shape} vs {mu2.shape}'
    assert sigma1.shape == sigma2.shape, f'协方差形状不匹配: {sigma1.shape} vs {sigma2.shape}'
    
    # 计算均值差的平方
    diff = mu1 - mu2
    
    # 计算协方差矩阵的平方根乘积
    # 使用 scipy.linalg.sqrtm
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    
    # 数值稳定性
    if not np.isfinite(covmean).all():
        print('  警告: 协方差矩阵乘积包含无效值，添加扰动')
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    
    # 如果结果是复数（由于数值误差），取实部
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            print(f'  警告: 虚部较大: {m}')
        covmean = covmean.real
    
    # FID公式
    tr_covmean = np.trace(covmean)
    fid = diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean
    
    return fid


def calculate_statistics(features):
    """
    计算特征的统计量（均值和协方差）
    Args:
        features: numpy array [N, D]
    Returns:
        mu: 均值 [D]
        sigma: 协方差矩阵 [D, D]
    """
    mu = np.mean(features, axis=0)
    sigma = np.cov(features, rowvar=False)
    return mu, sigma


def load_cifar10_train_images(num_samples=50000):
    """
    加载CIFAR-10训练集图像
    Args:
        num_samples: 加载的样本数量
    Returns:
        images: numpy array [N, 32, 32, 3]
    """
    print(f'加载 CIFAR-10 训练集 ({num_samples} 张图片)...')
    
    try:
        import tensorflow_datasets as tfds
        
        ds = tfds.load('cifar10', split='train', data_dir='C:\\local_data\\tensorflow_datasets')
        
        images = []
        for i, example in enumerate(ds.take(num_samples)):
            if i >= num_samples:
                break
            img = example['image'].numpy()
            images.append(img)
            
            if (i + 1) % 10000 == 0:
                print(f'  已加载: {i + 1}/{num_samples}')
        
        images = np.array(images)
        print(f'  ✓ 加载完成，形状: {images.shape}')
        return images
        
    except Exception as e:
        print(f'  ✗ 加载失败: {e}')
        print('  尝试从本地文件加载...')
        
        # 尝试从pickle文件加载
        data_dir = 'C:\\local_data\\code\\diffusion\\data\\cifar-10-python\\cifar-10-batches-py'
        images = []
        
        for i in range(1, 6):  # data_batch_1 到 data_batch_5
            batch_file = os.path.join(data_dir, f'data_batch_{i}')
            if not os.path.exists(batch_file):
                raise FileNotFoundError(f'找不到文件: {batch_file}')
            
            with open(batch_file, 'rb') as f:
                batch = pickle.load(f, encoding='bytes')
                batch_images = batch[b'data']
                # 重塑为 [N, 3, 32, 32] 然后转置为 [N, 32, 32, 3]
                batch_images = batch_images.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
                images.append(batch_images[:num_samples // 5])
        
        images = np.concatenate(images, axis=0)[:num_samples]
        print(f'  ✓ 从本地加载完成，形状: {images.shape}')
        return images


def calculate_fid(
    generated_samples_path,
    reference_samples_path=None,
    num_reference_samples=10000,
    batch_size=32,
    save_stats=True
):
    """
    计算FID分数
    
    Args:
        generated_samples_path: 生成样本的路径（pkl文件或图片目录）
        reference_samples_path: 参考样本路径（None则使用CIFAR-10训练集）
        num_reference_samples: 使用的参考样本数量
        batch_size: 批次大小
        save_stats: 是否保存统计量以便后续使用
    """
    
    print('='*70)
    print('FID (Fréchet Inception Distance) 计算')
    print('='*70)
    
    # 加载Inception模型
    inception_model = load_inception_model()
    
    # 加载生成的样本
    print('\n加载生成样本...')
    if generated_samples_path.endswith('.pkl'):
        with open(generated_samples_path, 'rb') as f:
            data = pickle.load(f)
            if isinstance(data, dict):
                generated_images = data['samples']
            else:
                generated_images = data
    else:
        # 从目录加载图片
        image_files = [f for f in os.listdir(generated_samples_path) 
                      if f.endswith(('.png', '.jpg', '.jpeg'))]
        generated_images = []
        for img_file in image_files:
            img_path = os.path.join(generated_samples_path, img_file)
            img = np.array(Image.open(img_path))
            generated_images.append(img)
        generated_images = np.array(generated_images)
    
    print(f'  生成样本: {len(generated_images)} 张')
    print(f'  形状: {generated_images.shape}')
    print(f'  数值范围: [{generated_images.min():.3f}, {generated_images.max():.3f}]')
    
    # 加载参考样本
    print('\n加载参考样本...')
    if reference_samples_path is None:
        # 使用CIFAR-10训练集
        reference_images = load_cifar10_train_images(num_reference_samples)
    elif reference_samples_path.endswith('.pkl'):
        with open(reference_samples_path, 'rb') as f:
            data = pickle.load(f)
            if isinstance(data, dict):
                reference_images = data['samples']
            else:
                reference_images = data
            reference_images = reference_images[:num_reference_samples]
    else:
        # 从目录加载
        image_files = [f for f in os.listdir(reference_samples_path)
                      if f.endswith(('.png', '.jpg', '.jpeg'))]
        reference_images = []
        for img_file in image_files[:num_reference_samples]:
            img_path = os.path.join(reference_samples_path, img_file)
            img = np.array(Image.open(img_path))
            reference_images.append(img)
        reference_images = np.array(reference_images)
    
    print(f'  参考样本: {len(reference_images)} 张')
    print(f'  形状: {reference_images.shape}')
    print(f'  数值范围: [{reference_images.min():.3f}, {reference_images.max():.3f}]')
    
    # 提取特征
    print('\n[1/3] 提取生成样本特征...')
    generated_features = get_inception_features(generated_images, inception_model, batch_size)
    
    print('\n[2/3] 提取参考样本特征...')
    reference_features = get_inception_features(reference_images, inception_model, batch_size)
    
    # 计算统计量
    print('\n[3/3] 计算FID...')
    print('  计算生成样本统计量...')
    mu_gen, sigma_gen = calculate_statistics(generated_features)
    
    print('  计算参考样本统计量...')
    mu_ref, sigma_ref = calculate_statistics(reference_features)
    
    # 计算FID
    fid_value = calculate_fid_from_statistics(mu_gen, sigma_gen, mu_ref, sigma_ref)
    
    print('\n' + '='*70)
    print(f'FID 分数: {fid_value:.2f}')
    print('='*70)
    print('\nFID分数解读:')
    print('  < 50  : 很好')
    print('  50-100: 一般')
    print('  > 100 : 较差')
    print('  注意: FID越低越好，0表示完全相同的分布')
    
    # 保存统计量
    if save_stats:
        output_dir = os.path.dirname(generated_samples_path)
        stats_file = os.path.join(output_dir, 'fid_stats.npz')
        np.savez(stats_file,
                 mu_gen=mu_gen, sigma_gen=sigma_gen,
                 mu_ref=mu_ref, sigma_ref=sigma_ref,
                 fid=fid_value)
        print(f'\n✓ 统计量已保存到: {stats_file}')
    
    return fid_value


if __name__ == '__main__':
    fire.Fire(calculate_fid)
