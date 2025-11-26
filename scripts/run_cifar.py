"""
Unconditional CIFAR10

python3 scripts/run_cifar.py train --bucket_name_prefix $BUCKET_PREFIX --exp_name $EXPERIMENT_NAME --tpu_name $TPU_NAME
python3 scripts/run_cifar.py evaluation --bucket_name_prefix $BUCKET_PREFIX --tpu_name $EVAL_TPU_NAME --model_dir $MODEL_DIR
"""

import sys
import os
# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import functools

import fire
import numpy as np
import tensorflow.compat.v1 as tf


from diffusion_tf import utils
from diffusion_tf.diffusion_utils_2 import get_beta_schedule, GaussianDiffusion2
from diffusion_tf.models import unet
from diffusion_tf.tpu_utils import tpu_utils, datasets, simple_eval_worker


class Model(tpu_utils.Model):
  def __init__(self, *, model_name, betas: np.ndarray, model_mean_type: str, model_var_type: str, loss_type: str,
               num_classes: int, dropout: float, randflip):
    self.model_name = model_name
    self.diffusion = GaussianDiffusion2(
      betas=betas, model_mean_type=model_mean_type, model_var_type=model_var_type, loss_type=loss_type)
    self.num_classes = num_classes
    self.dropout = dropout
    self.randflip = randflip

  def _denoise(self, x, t, y, dropout):
    B, H, W, C = x.shape.as_list()
    assert x.dtype == tf.float32
    assert t.shape == [B] and t.dtype in [tf.int32, tf.int64]
    assert y.shape == [B] and y.dtype in [tf.int32, tf.int64]
    out_ch = (C * 2) if self.diffusion.model_var_type == 'learned' else C
    y = None
    if self.model_name == 'unet2d16b2':  # 35.7M
      return unet.model(
        x, t=t, y=y, name='model', ch=128, ch_mult=(1, 2, 2, 2), num_res_blocks=2, attn_resolutions=(16,),
        out_ch=out_ch, num_classes=self.num_classes, dropout=dropout
      )
    raise NotImplementedError(self.model_name)

  def train_fn(self, x, y):
    B, H, W, C = x.shape
    if self.randflip:
      x = tf.image.random_flip_left_right(x)
      assert x.shape == [B, H, W, C]
    t = tf.random_uniform([B], 0, self.diffusion.num_timesteps, dtype=tf.int32)
    losses = self.diffusion.training_losses(
      denoise_fn=functools.partial(self._denoise, y=y, dropout=self.dropout), x_start=x, t=t)
    assert losses.shape == t.shape == [B]
    
    # 返回详细的损失信息用于监控
    mean_loss = tf.reduce_mean(losses)
    return {
      'loss': mean_loss,
      'per_sample_losses': losses,  # 每个样本的损失
      'timesteps': t,  # 采样的时间步
      'loss_std': tf.math.reduce_std(losses),  # 损失的标准差
      'mean_timestep': tf.reduce_mean(tf.cast(t, tf.float32))  # 平均时间步
    }

  def samples_fn(self, dummy_noise, y):
    return {
      'samples': self.diffusion.p_sample_loop(
        denoise_fn=functools.partial(self._denoise, y=y, dropout=0),
        shape=dummy_noise.shape.as_list(),
        noise_fn=tf.random_normal
      )
    }

  def progressive_samples_fn(self, dummy_noise, y):
    samples, progressive_samples = self.diffusion.p_sample_loop_progressive(
      denoise_fn=functools.partial(self._denoise, y=y, dropout=0),
      shape=dummy_noise.shape.as_list(),
      noise_fn=tf.random_normal
    )
    return {'samples': samples, 'progressive_samples': progressive_samples}

  def bpd_fn(self, x, y):
    total_bpd_b, terms_bpd_bt, prior_bpd_b, mse_bt = self.diffusion.calc_bpd_loop(
      denoise_fn=functools.partial(self._denoise, y=y, dropout=0),
      x_start=x
    )
    return {
      'total_bpd': total_bpd_b,
      'terms_bpd': terms_bpd_bt,
      'prior_bpd': prior_bpd_b,
      'mse': mse_bt
    }


def _load_model(kwargs, ds):
  return Model(
    model_name=kwargs['model_name'],
    betas=get_beta_schedule(
      kwargs['beta_schedule'], beta_start=kwargs['beta_start'], beta_end=kwargs['beta_end'],
      num_diffusion_timesteps=kwargs['num_diffusion_timesteps']
    ),
    model_mean_type=kwargs['model_mean_type'],
    model_var_type=kwargs['model_var_type'],
    loss_type=kwargs['loss_type'],
    num_classes=ds.num_classes,
    dropout=kwargs['dropout'],
    randflip=kwargs['randflip']
  )


def simple_eval(model_dir, mode, load_ckpt, tpu_name=None, bucket_name_prefix=None, total_bs=256, 
                tfds_data_dir=None, num_samples=50):
  # 自动检测操作系统并设置路径
  if tfds_data_dir is None:
    if os.name == 'nt':  # Windows
      tfds_data_dir = 'C:\\local_data\\tensorflow_datasets'
    else:  # Linux/Mac
      tfds_data_dir = os.path.expanduser('~/tensorflow_datasets')
  
  kwargs = tpu_utils.load_train_kwargs(model_dir)
  print('loaded kwargs:', kwargs)
  
  # 如果 load_ckpt 是整数，转换为 checkpoint 文件名
  if isinstance(load_ckpt, int):
    load_ckpt = 'model.ckpt-{}'.format(load_ckpt)
  
  ds = datasets.get_dataset(kwargs['dataset'], tfds_data_dir=tfds_data_dir)
  worker = simple_eval_worker.SimpleEvalWorker(
    tpu_name=tpu_name, model_constructor=functools.partial(_load_model, kwargs=kwargs, ds=ds),
    total_bs=total_bs, dataset=ds)
  worker.run(mode=mode, logdir=model_dir, load_ckpt=load_ckpt, num_samples=num_samples)


def evaluation(  # evaluation loop for use during training
    model_dir, tpu_name=None, bucket_name_prefix=None, once=False, dump_samples_only=False, total_bs=256,
    tfds_data_dir=None, load_ckpt=None
):
  # 自动检测操作系统并设置路径
  if tfds_data_dir is None:
    if os.name == 'nt':  # Windows
      tfds_data_dir = 'C:\\local_data\\tensorflow_datasets'
    else:  # Linux/Mac
      tfds_data_dir = os.path.expanduser('~/tensorflow_datasets')
  
  kwargs = tpu_utils.load_train_kwargs(model_dir)
  print('loaded kwargs:', kwargs)
  ds = datasets.get_dataset(kwargs['dataset'], tfds_data_dir=tfds_data_dir)
  worker = tpu_utils.EvalWorker(
    tpu_name=tpu_name,
    model_constructor=functools.partial(_load_model, kwargs=kwargs, ds=ds),
    total_bs=total_bs, inception_bs=total_bs, num_inception_samples=50000,
    dataset=ds,
  )
  worker.run(
    logdir=model_dir, once=once, skip_non_ema_pass=True, dump_samples_only=dump_samples_only, load_ckpt=load_ckpt)


def train(
    exp_name, tpu_name=None, bucket_name_prefix=None, model_name='unet2d16b2', dataset='cifar10',
    optimizer='adam', total_bs=64, grad_clip=1., lr=1e-4, warmup=5000,
    num_diffusion_timesteps=1000, beta_start=0.0001, beta_end=0.02, beta_schedule='linear',
    model_mean_type='eps', model_var_type='fixedlarge', loss_type='mse',
    dropout=0.1, randflip=1,
    tfds_data_dir=None, log_dir=None, keep_checkpoint_max=2
):
  try:
    # 自动检测操作系统并设置路径
    if tfds_data_dir is None:
      if os.name == 'nt':  # Windows
        tfds_data_dir = 'C:\\local_data\\tensorflow_datasets'
      else:  # Linux/Mac
        tfds_data_dir = os.path.expanduser('~/tensorflow_datasets')
    
    if log_dir is None:
      if os.name == 'nt':  # Windows
        log_dir = 'C:\\local_data\\logs'
      else:  # Linux/Mac
        log_dir = '/root/tf-logs'
    
    # 创建必要的目录
    os.makedirs(tfds_data_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    # 配置 TensorFlow
    os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
    os.environ['TF_GPU_THREAD_MODE'] = 'gpu_private'
    
    # 只保存可JSON序列化的参数
    kwargs = {
      'exp_name': exp_name, 'tpu_name': tpu_name, 'bucket_name_prefix': bucket_name_prefix,
      'model_name': model_name, 'dataset': dataset, 'optimizer': optimizer,
      'total_bs': total_bs, 'grad_clip': grad_clip, 'lr': lr, 'warmup': warmup,
      'num_diffusion_timesteps': num_diffusion_timesteps, 'beta_start': beta_start,
      'beta_end': beta_end, 'beta_schedule': beta_schedule, 'model_mean_type': model_mean_type,
      'model_var_type': model_var_type, 'loss_type': loss_type, 'dropout': dropout,
      'randflip': randflip, 'tfds_data_dir': tfds_data_dir, 'log_dir': log_dir,
      'keep_checkpoint_max': keep_checkpoint_max
    }
    
    print('========================================')
    print('训练配置:')
    print('实验名称:', exp_name)
    print('批次大小:', total_bs)
    print('学习率:', lr)
    print('数据集目录:', tfds_data_dir)
    print('日志目录:', log_dir)
    print('操作系统:', 'Windows' if os.name == 'nt' else 'Linux/Unix')
    print('========================================')
    
    print('加载数据集...')
    ds = datasets.get_dataset(dataset, tfds_data_dir=tfds_data_dir)
    print('数据集已加载. num_classes={}'.format(ds.num_classes))
    print('开始训练...')
    # 使用更短的实验名称避免路径过长
    short_exp_name = '{exp_name}_bs{total_bs}'.format(**kwargs)
    tpu_utils.run_training(
      date_str=None,  # 不使用日期子目录
      exp_name=short_exp_name,
      model_constructor=lambda: Model(
        model_name=model_name,
        betas=get_beta_schedule(
          beta_schedule, beta_start=beta_start, beta_end=beta_end, num_diffusion_timesteps=num_diffusion_timesteps
        ),
        model_mean_type=model_mean_type,
        model_var_type=model_var_type,
        loss_type=loss_type,
        num_classes=ds.num_classes,
        dropout=dropout,
        randflip=randflip
      ),
      optimizer=optimizer, total_bs=total_bs, lr=lr, warmup=warmup, grad_clip=grad_clip,
      train_input_fn=ds.train_input_fn,
      tpu=tpu_name, log_dir=log_dir, dump_kwargs=kwargs, iterations_per_loop=2000, keep_checkpoint_max=keep_checkpoint_max
    )
    print('训练成功完成!')
  except Exception as e:
    print('训练过程中出错: {}'.format(e))
    import traceback
    traceback.print_exc()
    raise


if __name__ == '__main__':
  fire.Fire()
