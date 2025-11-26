import json
import os
import pickle
import time
from datetime import datetime

import numpy as np
import tensorflow.compat.v1 as tf
import tarfile
import tempfile
import urllib.request
# Minimal tfgan.eval replacement to avoid loading problematic tensorflow_gan modules
class TFGANEval:
  @staticmethod
  def get_graph_def_from_url_tarball(url, filename, tar_filename):
    """Download and extract graph def from tarball."""
    temp_dir = tempfile.mkdtemp()
    tar_path = os.path.join(temp_dir, tar_filename)
    urllib.request.urlretrieve(url, tar_path)
    with tarfile.open(tar_path, 'r:gz') as tar:
      tar.extractall(temp_dir)
    graph_def_path = os.path.join(temp_dir, filename)
    with tf.io.gfile.GFile(graph_def_path, 'rb') as f:
      graph_def = tf.GraphDef()
      graph_def.ParseFromString(f.read())
    return graph_def
  
  @staticmethod
  def run_inception(images, graph_def, default_graph_def_fn, output_tensor):
    """Run inception model on images."""
    with tf.Graph().as_default() as graph:
      tf.import_graph_def(graph_def, name='')
      with tf.Session(graph=graph) as sess:
        input_tensor = graph.get_tensor_by_name('Mul:0')
        outputs = [graph.get_tensor_by_name(name) for name in output_tensor]
        result = sess.run(outputs, feed_dict={input_tensor: images})
        return {output_tensor[i].split(':')[0]: result[i] for i in range(len(output_tensor))}
  
  @staticmethod
  def preprocess_image(images):
    """Preprocess images for inception: scale from [-1,1] to [0,255]."""
    images = tf.image.convert_image_dtype(images, dtype=tf.float32)
    images = (images + 1.0) / 2.0 * 255.0
    return images

class TFGANNamespace:
  eval = TFGANEval()

tfgan = TFGANNamespace()

# TF 2.x compatibility: TPU ops removed from contrib
try:
  from tensorflow.contrib.tpu.python.ops import tpu_ops
  from tensorflow.python.tpu import tpu_function
except (ImportError, AttributeError):
  # For TF 2.x, TPU support is different
  tpu_ops = None
  tpu_function = None
from tqdm import trange

from . import classifier_metrics_numpy
from .tpu_summaries import TpuSummaries
from .. import utils


# ========== TPU utilities ==========

def num_tpu_replicas():
  if tpu_function is None:
    return 1
  try:
    return tpu_function.get_tpu_context().number_of_shards
  except:
    return 1


def get_tpu_replica_id():
  if tpu_ops is None:
    return 0
  with tf.control_dependencies(None):
    return tpu_ops.tpu_replicated_input(list(range(num_tpu_replicas())))


def distributed(fn, *, args, reduction, strategy):
  """
  Sharded computation followed by concat/mean for TPUStrategy.
  """
  out = strategy.experimental_run_v2(fn, args=args)
  if reduction == 'mean':
    return tf.nest.map_structure(lambda x: tf.reduce_mean(strategy.reduce('mean', x)), out)
  elif reduction == 'concat':
    return tf.nest.map_structure(lambda x: tf.concat(strategy.experimental_local_results(x), axis=0), out)
  else:
    raise NotImplementedError(reduction)


# ========== Inception utilities ==========

INCEPTION_URL = 'http://download.tensorflow.org/models/frozen_inception_v1_2015_12_05_v4.tar.gz'
INCEPTION_FROZEN_GRAPH = 'inceptionv1_for_inception_score_tpu.pb'

# TF 2.x compatibility: get_graph_def_from_url_tarball moved
try:
  INCEPTION_GRAPH_DEF = tfgan.eval.get_graph_def_from_url_tarball(
    INCEPTION_URL, INCEPTION_FROZEN_GRAPH, os.path.basename(INCEPTION_URL))
except AttributeError:
  # For newer tensorflow-gan versions, use classifier_metrics
  try:
    from tensorflow_gan.python.eval import classifier_metrics
    INCEPTION_GRAPH_DEF = classifier_metrics.get_graph_def_from_url_tarball(
      INCEPTION_URL, INCEPTION_FROZEN_GRAPH, os.path.basename(INCEPTION_URL))
  except:
    # Fallback: skip inception scoring if not available
    INCEPTION_GRAPH_DEF = None


def run_inception(images):
  assert images.dtype == tf.float32  # images should be in [-1, 1]
  if INCEPTION_GRAPH_DEF is None:
    # Return dummy values if inception is not available
    batch_size = tf.shape(images)[0]
    return {
      'pool_3': tf.zeros([batch_size, 2048], dtype=tf.float32),
      'logits': tf.zeros([batch_size, 1008], dtype=tf.float32)
    }
  out = tfgan.eval.run_inception(
    images,
    graph_def=INCEPTION_GRAPH_DEF,
    default_graph_def_fn=None,
    output_tensor=['pool_3:0', 'logits:0']
  )
  return {'pool_3': out[0], 'logits': out[1]}


# ========== Training ==========

normalize_data = lambda x_: x_ / 127.5 - 1.
unnormalize_data = lambda x_: (x_ + 1.) * 127.5


class Model:
  # All images (inputs and outputs) should be normalized to [-1, 1]
  def train_fn(self, x, y) -> dict:
    raise NotImplementedError

  def samples_fn(self, dummy_x, y) -> dict:
    raise NotImplementedError

  def sample_and_run_inception(self, dummy_x, y, clip_samples=True):
    samples_dict = self.samples_fn(dummy_x, y)
    assert isinstance(samples_dict, dict)
    return {
      k: run_inception(tfgan.eval.preprocess_image(unnormalize_data(
        tf.clip_by_value(v, -1., 1.) if clip_samples else v)))
      for (k, v) in samples_dict.items()
    }

  def bpd_fn(self, x, y) -> dict:
    return None


def make_ema(global_step, ema_decay, trainable_variables):
  ema = tf.train.ExponentialMovingAverage(decay=tf.where(tf.less(global_step, 1), 1e-10, ema_decay))
  ema_op = ema.apply(trainable_variables)
  return ema, ema_op


def load_train_kwargs(model_dir):
  with tf.io.gfile.GFile(os.path.join(model_dir, 'kwargs.json'), 'r') as f:
    kwargs = json.loads(f.read())
  return kwargs


def run_training(
    *, model_constructor, train_input_fn, total_bs,
    optimizer, lr, warmup, grad_clip, ema_decay=0.9999,
    tpu=None, zone=None, project=None,
    log_dir, exp_name, dump_kwargs=None,
    date_str=None, iterations_per_loop=1000, keep_checkpoint_max=2, max_steps=int(1e10),
    warm_start_from=None
):
  tf.logging.set_verbosity(tf.logging.INFO)

  # Create checkpoint directory
  model_dir = os.path.join(
    log_dir,
    datetime.now().strftime('%Y-%m-%d') if date_str is None else date_str,
    exp_name
  )
  print('model dir:', model_dir)
  if tf.io.gfile.exists(model_dir):
    print('model dir already exists: {}'.format(model_dir))
    if input('continue training? [y/n] ') != 'y':
      print('aborting')
      return
  else:
    print('creating model dir: {}'.format(model_dir))
    tf.io.gfile.makedirs(model_dir)

  # Save kwargs in json format
  if dump_kwargs is not None:
    try:
      json_path = os.path.join(model_dir, 'kwargs.json')
      with tf.io.gfile.GFile(json_path, 'w') as f:
        f.write(json.dumps(dump_kwargs, indent=2, sort_keys=True) + '\n')
      print('Training parameters saved to: {}'.format(json_path))
    except Exception as e:
      print('Error saving kwargs: {}'.format(e))
      import traceback
      traceback.print_exc()
      raise
  
  # model_fn for TPUEstimator
  def model_fn(features, params, mode):
    local_bs = params['batch_size']
    print('Global batch size: {}, local batch size: {}'.format(total_bs, local_bs))
    
    # 只在使用 TPU 时检查 replica 数量
    if tpu is not None:
      assert total_bs == num_tpu_replicas() * local_bs
    else:
      assert total_bs == local_bs

    assert mode == tf.estimator.ModeKeys.TRAIN, 'only TRAIN mode supported'
    assert features['image'].shape[0] == local_bs
    assert features['label'].shape == [local_bs] and features['label'].dtype == tf.int32
    # assert labels.dtype == features['label'].dtype and labels.shape == features['label'].shape

    del params

    ##########

    # create model
    model = model_constructor()
    assert isinstance(model, Model)

    # training loss
    train_info_dict = model.train_fn(normalize_data(tf.cast(features['image'], tf.float32)), features['label'])
    loss = train_info_dict['loss']
    assert loss.shape == []
    
    # 提取额外的训练信息用于监控
    loss_std = train_info_dict.get('loss_std', None)
    mean_timestep = train_info_dict.get('mean_timestep', None)

    # train op
    trainable_variables = tf.trainable_variables()
    print('num params: {:,}'.format(sum(int(np.prod(p.shape.as_list())) for p in trainable_variables)))
    global_step = tf.train.get_or_create_global_step()
    warmed_up_lr = utils.get_warmed_up_lr(max_lr=lr, warmup=warmup, global_step=global_step)
    
    # 根据是否使用 TPU 调整 grad_clip 和 tpu 参数
    if tpu is not None:
      grad_clip_value = grad_clip / float(num_tpu_replicas())
      use_tpu_optimizer = True
    else:
      grad_clip_value = grad_clip
      use_tpu_optimizer = False
      
    train_op, gnorm = utils.make_optimizer(
      loss=loss,
      trainable_variables=trainable_variables,
      global_step=global_step,
      lr=warmed_up_lr,
      optimizer=optimizer,
      grad_clip=grad_clip_value,
      tpu=use_tpu_optimizer
    )

    # ema
    ema, ema_op = make_ema(global_step=global_step, ema_decay=ema_decay, trainable_variables=trainable_variables)
    with tf.control_dependencies([train_op]):
      train_op = tf.group(ema_op)

    # summary - 直接使用 tf.compat.v1.summary 而不是 host_call
    # host_call 只在 TPU 模式下工作，GPU 训练需要直接添加 summary
    with tf.name_scope('summaries'):
      tf.compat.v1.summary.scalar('train/loss', loss)
      tf.compat.v1.summary.scalar('train/gnorm', gnorm)
      tf.compat.v1.summary.scalar('train/pnorm', utils.rms(trainable_variables))
      tf.compat.v1.summary.scalar('train/lr', warmed_up_lr)
      
      # 额外的损失统计
      if loss_std is not None:
        tf.compat.v1.summary.scalar('train/loss_std', loss_std)
      if mean_timestep is not None:
        tf.compat.v1.summary.scalar('train/mean_timestep', mean_timestep)
    
    # 对于 TPU 训练，仍然使用 host_call
    if tpu is not None:
      tpu_summary = TpuSummaries(model_dir, save_summary_steps=100)
      tpu_summary.scalar('train/loss', loss)
      tpu_summary.scalar('train/gnorm', gnorm)
      tpu_summary.scalar('train/pnorm', utils.rms(trainable_variables))
      tpu_summary.scalar('train/lr', warmed_up_lr)
      if loss_std is not None:
        tpu_summary.scalar('train/loss_std', loss_std)
      if mean_timestep is not None:
        tpu_summary.scalar('train/mean_timestep', mean_timestep)
      host_call = tpu_summary.get_host_call()
    else:
      host_call = None
      
    return tf.estimator.tpu.TPUEstimatorSpec(
      mode=mode, host_call=host_call, loss=loss, train_op=train_op)

  # Set up Estimator and train
  print("warm_start_from:", warm_start_from)
  
  # GPU配置优化（适配CUDA 12.3和cuDNN 8.9.7）
  gpu_options = tf.GPUOptions(
    allow_growth=True,
    per_process_gpu_memory_fraction=0.95  # 使用95%的GPU内存
  )
  
  session_config = tf.ConfigProto(
    allow_soft_placement=True,
    log_device_placement=False,  # 设置为False以减少日志输出
    gpu_options=gpu_options,
    # 优化GPU并行配置 - 降低回4以避免线程竞争
    intra_op_parallelism_threads=4,
    inter_op_parallelism_threads=4
  )
  
  # 支持本地训练（无 TPU）
  use_tpu = tpu is not None
  if use_tpu:
    # TPU 配置
    estimator = tf.estimator.tpu.TPUEstimator(
      model_fn=model_fn,
      use_tpu=True,
      train_batch_size=total_bs,
      eval_batch_size=total_bs,
      config=tf.estimator.tpu.RunConfig(
        cluster=tf.distribute.cluster_resolver.TPUClusterResolver(tpu=tpu, zone=zone, project=project),
        model_dir=model_dir,
        session_config=tf.ConfigProto(allow_soft_placement=True, log_device_placement=True),
        tpu_config=tf.estimator.tpu.TPUConfig(
          iterations_per_loop=iterations_per_loop,
          num_shards=None,
          per_host_input_for_training=tf.estimator.tpu.InputPipelineConfig.PER_HOST_V2
        ),
        save_checkpoints_secs=1600,  # 30 minutes
        keep_checkpoint_max=keep_checkpoint_max
      ),
      warm_start_from=warm_start_from
    )
  else:
    # 本地 CPU/GPU 配置
    print("Running locally without TPU")
    estimator = tf.estimator.tpu.TPUEstimator(
      model_fn=model_fn,
      use_tpu=False,
      train_batch_size=total_bs,
      eval_batch_size=total_bs,
      config=tf.estimator.tpu.RunConfig(
        model_dir=model_dir,
        session_config=session_config,
        tpu_config=tf.estimator.tpu.TPUConfig(
          iterations_per_loop=iterations_per_loop,
        ),
        save_checkpoints_secs=1600,  # 30 minutes
        keep_checkpoint_max=keep_checkpoint_max
      ),
      warm_start_from=warm_start_from
    )
  
  estimator.train(input_fn=train_input_fn, max_steps=max_steps)


# ========== Evaluation / sampling ==========


class InceptionFeatures:
  """
  Compute and store Inception features for a dataset
  """

  def __init__(self, dataset, strategy, limit_dataset_size=0):
    # distributed dataset iterator
    if limit_dataset_size > 0:
      dataset = dataset.take(limit_dataset_size)
    self.ds_iterator = strategy.experimental_distribute_dataset(dataset).make_initializable_iterator()

    # inception network on the dataset
    self.inception_real = distributed(
      lambda x_: run_inception(tfgan.eval.preprocess_image(x_['image'])),
      args=(next(self.ds_iterator),), reduction='concat', strategy=strategy)

    self.cached_inception_real = None  # cached inception features
    self.real_inception_score = None  # saved inception scores for the dataset

  def get(self, sess):
    # On the first invocation, compute Inception activations for the eval dataset
    if self.cached_inception_real is None:
      print('computing inception features on the eval set...')
      sess.run(self.ds_iterator.initializer)  # reset the eval dataset iterator
      inception_real_batches, tstart = [], time.time()
      while True:
        try:
          inception_real_batches.append(sess.run(self.inception_real))
        except tf.errors.OutOfRangeError:
          break
      self.cached_inception_real = {
        feat_key: np.concatenate([batch[feat_key] for batch in inception_real_batches], axis=0).astype(np.float64)
        for feat_key in ['pool_3', 'logits']
      }
      print('cached eval inception tensors: logits: {}, pool_3: {} (time: {})'.format(
        self.cached_inception_real['logits'].shape, self.cached_inception_real['pool_3'].shape,
        time.time() - tstart))

      self.real_inception_score = float(
        classifier_metrics_numpy.classifier_score_from_logits(self.cached_inception_real['logits']))
      del self.cached_inception_real['logits']  # save memory
    print('real inception score', self.real_inception_score)

    return self.cached_inception_real, self.real_inception_score


class EvalWorker:
  def __init__(self, tpu_name, model_constructor, total_bs, dataset, inception_bs=8, num_inception_samples=1024, limit_dataset_size=0):

    self.resolver = tf.distribute.cluster_resolver.TPUClusterResolver(tpu=tpu_name)
    tf.tpu.experimental.initialize_tpu_system(self.resolver)
    self.strategy = tf.distribute.experimental.TPUStrategy(self.resolver)

    self.num_cores = self.strategy.num_replicas_in_sync
    assert total_bs % self.num_cores == 0
    self.total_bs = total_bs
    self.local_bs = total_bs // self.num_cores
    print('num cores: {}'.format(self.num_cores))
    print('total batch size: {}'.format(self.total_bs))
    print('local batch size: {}'.format(self.local_bs))
    self.num_inception_samples = num_inception_samples
    assert inception_bs % self.num_cores == 0
    self.inception_bs = inception_bs
    self.inception_local_bs = inception_bs // self.num_cores
    self.dataset = dataset
    assert dataset.num_classes == 1, 'not supported'

    # TPU context
    with self.strategy.scope():
      # Inception network on real data
      print('===== INCEPTION =====')
      # Eval dataset iterator (this is the training set without repeat & shuffling)
      self.inception_real_train = InceptionFeatures(
        dataset=dataset.train_one_pass_input_fn(params={'batch_size': total_bs}), strategy=self.strategy, limit_dataset_size=limit_dataset_size // total_bs)
      # Val dataset, if it exists
      val_ds = dataset.eval_input_fn(params={'batch_size': total_bs})
      self.inception_real_val = None if val_ds is None else InceptionFeatures(dataset=val_ds, strategy=self.strategy, limit_dataset_size=limit_dataset_size // total_bs)

      img_batch_shape = self.inception_real_train.ds_iterator.output_shapes['image'].as_list()
      assert img_batch_shape[0] == self.local_bs

      # Model
      self.model = model_constructor()
      assert isinstance(self.model, Model)

      # Eval/samples graphs
      print('===== SAMPLES =====')
      self.samples_outputs, self.samples_inception = self._make_sampling_graph(
        img_shape=img_batch_shape[1:], with_inception=True)

      # Model with EMA parameters
      self.global_step = tf.train.get_or_create_global_step()
      print('===== EMA =====')
      ema, _ = make_ema(global_step=self.global_step, ema_decay=1e-10, trainable_variables=tf.trainable_variables())

      # EMA versions of the above
      with utils.ema_scope(ema):
        print('===== EMA SAMPLES =====')
        self.ema_samples_outputs, self.ema_samples_inception = self._make_sampling_graph(
          img_shape=img_batch_shape[1:], with_inception=True)

  def _make_sampling_graph(self, img_shape, with_inception):

    def _make_inputs(total_bs, local_bs):
      # Dummy inputs to feed to samplers
      input_x = tf.fill([local_bs, *img_shape], value=np.nan)
      input_y = tf.random_uniform([local_bs], 0, self.dataset.num_classes, dtype=tf.int32)
      return input_x, input_y

    # Samples
    samples_outputs = distributed(
      self.model.samples_fn,
      args=_make_inputs(self.total_bs, self.local_bs),
      reduction='concat', strategy=self.strategy)
    if not with_inception:
      return samples_outputs

    # Inception activations of samples
    samples_inception = distributed(
      self.model.sample_and_run_inception,
      args=_make_inputs(self.inception_bs, self.inception_local_bs),
      reduction='concat', strategy=self.strategy)
    return samples_outputs, samples_inception

  def _run_sampling(self, sess, ema: bool):
    out = {}
    print('sampling...')
    tstart = time.time()
    samples = sess.run(self.ema_samples_outputs if ema else self.samples_outputs)
    print('sampling done in {} sec'.format(time.time() - tstart))
    for k, v in samples.items():
      out['samples/{}'.format(k)] = v
    return out

  def _run_metrics(self, sess, ema: bool):
    print('computing sample quality metrics...')
    metrics = {}

    # Get Inception activations on the real dataset
    cached_inception_real_train, metrics['real_inception_score_train'] = self.inception_real_train.get(sess)
    if self.inception_real_val is not None:
      cached_inception_real_val, metrics['real_inception_score'] = self.inception_real_val.get(sess)
    else:
      cached_inception_real_val = None

    # Generate lots of samples
    num_inception_gen_batches = int(np.ceil(self.num_inception_samples / self.inception_bs))
    print('generating {} samples and inception features ({} batches)...'.format(
      self.num_inception_samples, num_inception_gen_batches))
    inception_gen_batches = [
      sess.run(self.ema_samples_inception if ema else self.samples_inception)
      for _ in trange(num_inception_gen_batches, desc='sampling inception batch')
    ]

    # Compute FID and Inception score
    assert set(self.samples_outputs.keys()) == set(inception_gen_batches[0].keys())
    for samples_key in self.samples_outputs.keys():
      # concat features from all batches into a single array
      inception_gen = {
        feat_key: np.concatenate(
          [batch[samples_key][feat_key] for batch in inception_gen_batches], axis=0
        )[:self.num_inception_samples].astype(np.float64)
        for feat_key in ['pool_3', 'logits']
      }
      assert all(v.shape[0] == self.num_inception_samples for v in inception_gen.values())

      # Inception score
      metrics['{}/inception{}'.format(samples_key, self.num_inception_samples)] = float(
        classifier_metrics_numpy.classifier_score_from_logits(inception_gen['logits']))

      # FID vs training set
      metrics['{}/trainfid{}'.format(samples_key, self.num_inception_samples)] = float(
        classifier_metrics_numpy.frechet_classifier_distance_from_activations(
          cached_inception_real_train['pool_3'], inception_gen['pool_3']))

      # FID vs val set
      if cached_inception_real_val is not None:
        metrics['{}/fid{}'.format(samples_key, self.num_inception_samples)] = float(
          classifier_metrics_numpy.frechet_classifier_distance_from_activations(
            cached_inception_real_val['pool_3'], inception_gen['pool_3']))

    return metrics

  def _write_eval_and_samples(self, sess, log: utils.SummaryWriter, curr_step, prefix, ema: bool):
    # Samples
    for k, v in self._run_sampling(sess, ema=ema).items():
      assert len(v.shape) == 4 and v.shape[0] == self.total_bs
      log.images('{}/{}'.format(prefix, k), np.clip(unnormalize_data(v), 0, 255).astype('uint8'), step=curr_step)
    log.flush()

    # Metrics
    metrics = self._run_metrics(sess, ema=ema)
    print('metrics:', json.dumps(metrics, indent=2, sort_keys=True))
    for k, v in metrics.items():
      log.scalar('{}/{}'.format(prefix, k), v, step=curr_step)
    log.flush()

  def _dump_samples(self, sess, curr_step, samples_dir, ema: bool, num_samples=50000):
    print('will dump samples to', samples_dir)
    if not tf.gfile.IsDirectory(samples_dir):
      tf.gfile.MakeDirs(samples_dir)
    filename = os.path.join(
      samples_dir, 'samples_ema{}_step{:09d}.pkl'.format(int(ema), curr_step))
    assert not tf.io.gfile.exists(filename), 'samples file already exists: {}'.format(filename)

    num_gen_batches = int(np.ceil(num_samples / self.total_bs))
    print('generating {} samples ({} batches)...'.format(num_samples, num_gen_batches))

    # gen_batches = [
    #   sess.run(self.ema_samples_outputs if ema else self.samples_outputs)
    #   for _ in trange(num_gen_batches, desc='sampling')
    # ]
    # assert all(set(b.keys()) == set(self.samples_outputs.keys()) for b in gen_batches)
    # concatenated = {
    #   k: np.concatenate([b[k].astype(np.float32) for b in gen_batches], axis=0)[:num_samples]
    #   for k in self.samples_outputs.keys()
    # }
    # assert all(len(v) == num_samples for v in concatenated.values())
    #
    # print('writing samples to:', filename)
    # with tf.io.gfile.GFile(filename, 'wb') as f:
    #   f.write(pickle.dumps(concatenated, protocol=pickle.HIGHEST_PROTOCOL))

    for i in trange(num_gen_batches, desc='sampling'):
        b = sess.run(self.ema_samples_outputs if ema else self.samples_outputs)
        assert set(b.keys()) == set(self.samples_outputs.keys())
        b = {
          k: b[k].astype(np.float32) for k in self.samples_outputs.keys()
        }
        #assert all(len(v) == num_samples for v in concatenated.values())

        filename_i = "{}.batch{:05d}".format(filename, i)
        print('writing samples for batch', i, 'to:', filename_i)
        with tf.io.gfile.GFile(filename_i, 'wb') as f:
            f.write(pickle.dumps(b, protocol=pickle.HIGHEST_PROTOCOL))
    print('done writing samples')

  def run(self, logdir, once: bool, skip_non_ema_pass=True, dump_samples_only=False, load_ckpt=None, samples_dir=None, seed=0):
    """Runs the eval/sampling worker loop.
    Args:
      logdir: directory to read checkpoints from
      once: if True, writes results to a temporary directory (not to logdir),
        and exits after evaluating one checkpoint.
    """
    tf.logging.set_verbosity(tf.logging.INFO)

    # Are we evaluating a single checkpoint or looping on the latest?
    if load_ckpt is not None:
      # load_ckpt should be of the form: model.ckpt-1000000
      assert tf.io.gfile.exists(os.path.join(logdir, load_ckpt) + '.index')
      ckpt_iterator = [os.path.join(logdir, load_ckpt)]  # load this one checkpoint only
    else:
      ckpt_iterator = tf.train.checkpoints_iterator(logdir)  # wait for checkpoints to come in
    assert tf.io.gfile.isdir(logdir), 'expected {} to be a directory'.format(logdir)

    # Set up eval SummaryWriter
    if once:
      eval_logdir = os.path.join(logdir, 'eval_once_{}'.format(time.time()))
    else:
      eval_logdir = os.path.join(logdir, 'eval')
    print('Writing eval data to: {}'.format(eval_logdir))
    eval_log = utils.SummaryWriter(eval_logdir, write_graph=False)

    # Make the session
    config = tf.ConfigProto()
    config.allow_soft_placement = True
    cluster_spec = self.resolver.cluster_spec()
    if cluster_spec:
      config.cluster_def.CopyFrom(cluster_spec.as_cluster_def())
    print('making session...')
    with tf.Session(target=self.resolver.master(), config=config) as sess:

      print('initializing global variables')
      sess.run(tf.global_variables_initializer())

      # Checkpoint loading
      print('making saver')
      saver = tf.train.Saver()

      for ckpt in ckpt_iterator:
        # Restore params
        saver.restore(sess, ckpt)
        global_step_val = sess.run(self.global_step)
        print('restored global step: {}'.format(global_step_val))

        print('seeding')
        utils.seed_all(seed)

        print('ema pass')
        if dump_samples_only:
          if not samples_dir:
            samples_dir = os.path.join(eval_logdir, '{}_samples{}'.format(type(self.dataset).__name__, global_step_val))
          self._dump_samples(
            sess, curr_step=global_step_val, samples_dir=samples_dir, ema=True)
        else:
          self._write_eval_and_samples(sess, log=eval_log, curr_step=global_step_val, prefix='eval_ema', ema=True)

        if not skip_non_ema_pass:
          print('non-ema pass')
          if dump_samples_only:
            self._dump_samples(
              sess, curr_step=global_step_val, samples_dir=os.path.join(eval_logdir, 'samples'), ema=False)
          else:
            self._write_eval_and_samples(sess, log=eval_log, curr_step=global_step_val, prefix='eval', ema=False)

        if once:
          break
