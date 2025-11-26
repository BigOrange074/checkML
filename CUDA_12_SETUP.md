# CUDA 12.3 + TensorFlow 2.15 配置指南

## 环境要求

- **GPU**: NVIDIA RTX 3070 (Ampere架构)
- **CUDA**: 12.3
- **cuDNN**: 8.9.7
- **TensorFlow**: 2.15.0
- **Python**: 3.9-3.11 (推荐3.10)

## 注意事项

⚠️ **重要**: Python 3.7不支持TensorFlow 2.15！需要升级Python版本。

## 步骤1: 创建新的Python环境

```powershell
# 创建Python 3.10环境
conda create -n py310_tf2 python=3.10 -y
conda activate py310_tf2
```

## 步骤2: 验证CUDA安装

```powershell
# 检查CUDA版本
nvcc --version

# 检查NVIDIA驱动
nvidia-smi
```

应该显示:
- CUDA Version: 12.3
- Driver Version: >= 525.60.13

## 步骤3: 安装TensorFlow 2.15

```powershell
# 升级pip
python -m pip install --upgrade pip

# 安装TensorFlow 2.15（自动支持CUDA 12.3）
pip install tensorflow==2.15.0

# 安装其他核心依赖
pip install tensorflow-estimator==2.15.0
pip install tensorflow-probability==0.23.0
pip install tensorflow-gan==2.1.0
pip install tensorflow-datasets==4.9.0
pip install tensorboard==2.15.0
```

## 步骤4: 安装项目依赖

```powershell
cd c:\local_data\code\diffusion
pip install -r requirements.txt
```

## 步骤5: 验证GPU可用性

创建测试脚本 `test_tf2_gpu.py`:

```python
import tensorflow as tf
print("TensorFlow版本:", tf.__version__)
print("GPU列表:", tf.config.list_physical_devices('GPU'))

# 测试GPU计算
if tf.config.list_physical_devices('GPU'):
    with tf.device('/GPU:0'):
        a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        b = tf.constant([[5.0, 6.0], [7.0, 8.0]])
        c = tf.matmul(a, b)
        print("矩阵乘法结果:\n", c)
        print("✅ GPU工作正常！")
else:
    print("❌ 未检测到GPU")
```

运行测试:
```powershell
python test_tf2_gpu.py
```

## 步骤6: 运行训练

```powershell
python scripts/run_cifar.py train --exp_name cifar_cuda12 --total_bs 16
```

## TensorFlow 1.x vs 2.x 主要变化

### 已修改的部分:

1. **requirements.txt**
   - TensorFlow: 1.15.0 → 2.15.0
   - tensorflow-datasets: 2.1.0 → 4.9.0
   - protobuf: <4.0 → 3.20.3

2. **tpu_utils.py**
   - 添加了`tensorflow.contrib`的兼容性处理
   - 优化GPU配置以支持CUDA 12.3
   - 增加内存增长选项
   - 调整并行线程设置

3. **tpu_summaries.py**
   - 添加了`tf.contrib.summary`的兼容处理
   - 自动切换到TF 2.x的summary API

### 向后兼容性:

所有修改都使用`try-except`包装，因此代码仍然可以在TensorFlow 1.15上运行（如果需要）。

## GPU内存优化

代码已配置以下优化:

```python
gpu_options = tf.GPUOptions(
    allow_growth=True,  # 动态分配内存
    per_process_gpu_memory_fraction=0.95  # 最多使用95%显存
)

session_config = tf.ConfigProto(
    allow_soft_placement=True,
    gpu_options=gpu_options,
    intra_op_parallelism_threads=4,  # 优化并行
    inter_op_parallelism_threads=4
)
```

## 性能对比

### CUDA 10.0 + TF 1.15 (旧配置):
- ❌ RTX 3070不支持
- ❌ cuBLAS GEMM launch failed错误
- ❌ 训练无法开始

### CUDA 12.3 + TF 2.15 (新配置):
- ✅ 完全支持RTX 3070
- ✅ 优化的cuBLAS库
- ✅ 更好的内存管理
- ✅ 更快的训练速度

## 故障排查

### 问题1: ImportError: cannot import name 'builder' from 'google.protobuf.internal'

**解决方案**:
```powershell
pip install protobuf==3.20.3
```

### 问题2: Could not load dynamic library 'cudart64_12.dll'

**解决方案**:
确保CUDA 12.3的bin目录在PATH中:
```
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3\bin
```

### 问题3: 训练时显存不足 (OOM)

**解决方案**:
降低batch size:
```powershell
python scripts/run_cifar.py train --exp_name test --total_bs 8
```

或调整内存分配比例（在tpu_utils.py中修改`per_process_gpu_memory_fraction`）。

## 下一步

1. 运行 `upgrade_tf2.bat` 升级环境（需要先创建Python 3.10环境）
2. 运行 `test_tf2_gpu.py` 验证GPU配置
3. 开始训练！

## 参考资源

- [TensorFlow GPU支持](https://www.tensorflow.org/install/gpu)
- [CUDA 12.3文档](https://docs.nvidia.com/cuda/)
- [cuDNN安装指南](https://docs.nvidia.com/deeplearning/cudnn/install-guide/)
