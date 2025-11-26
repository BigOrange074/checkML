# CIFAR Diffusion Model - Linux环境配置指南

## 适用于 Linux 服务器的完整安装和运行指南

工作路径: `/root/ML/MLproject1127`

---

## 1. 系统要求

- **操作系统**: Ubuntu 18.04+ / CentOS 7+ / 其他 Linux 发行版
- **Python版本**: 3.10.x
- **CUDA版本**: 11.8 或 12.x (如果使用GPU)
- **GPU**: NVIDIA GPU with CUDA support (推荐)

---

## 2. 安装 Python 3.10 环境

### 方法 1: 使用 Conda (推荐)

```bash
# 如果没有安装 conda，先安装 Miniconda
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh
bash Miniconda3-latest-Linux-x86_64.sh

# 创建 Python 3.10 环境
conda create -n py310_tf215 python=3.10 -y
conda activate py310_tf215

# 验证
python --version  # 应该显示 Python 3.10.x
```

### 方法 2: 使用系统 Python (如果已有 3.10)

```bash
# 检查版本
python3 --version

# 创建虚拟环境
python3 -m venv ~/venv_diffusion
source ~/venv_diffusion/bin/activate
```

---

## 3. 安装依赖包 (严格按顺序)

### 步骤 1: 升级基础工具

```bash
pip install --upgrade pip setuptools wheel
```

### 步骤 2: 安装 TensorFlow 2.15

```bash
pip install tensorflow==2.15.0 tensorflow-estimator==2.15.0
```

### 步骤 3: 降级 Protobuf (关键步骤)

```bash
pip install "protobuf==3.20.3" --force-reinstall
```

### 步骤 4: 安装 TensorFlow Datasets

```bash
pip install "tensorflow-datasets==4.8.3"
```

### 步骤 5: 安装 TensorFlow 扩展

```bash
pip install tensorflow-probability==0.23.0 tensorflow-gan==2.1.0
```

### 步骤 6: 安装其他依赖

```bash
pip install fire scipy Pillow
```

---

## 4. 验证安装

```bash
# 验证 TensorFlow
python -c "import tensorflow as tf; print('TensorFlow版本:', tf.__version__)"

# 验证 GPU 支持 (如果有GPU)
python -c "import tensorflow as tf; print('GPU可用:', tf.config.list_physical_devices('GPU'))"

# 验证所有依赖
python -c "import tensorflow_datasets as tfds; import tensorflow_probability as tfp; import fire; print('所有依赖已安装')"
```

---

## 5. 准备项目文件

```bash
# 进入工作目录
cd /root/ML/MLproject1127

# 设置脚本执行权限
chmod +x train_cifar.sh
chmod +x scripts/run_cifar_linux.py

# 创建必要的目录
mkdir -p ~/tensorflow_datasets
mkdir -p logs
```

---

## 6. 运行训练

### 方法 1: 使用提供的 Shell 脚本 (推荐)

```bash
# 确保在正确的环境中
conda activate py310_tf215  # 如果使用 conda

# 运行训练
./train_cifar.sh
```

### 方法 2: 直接运行 Python 脚本

```bash
python3 scripts/run_cifar_linux.py train \
    --exp_name cifar_train_1126_bs32_lr1e-4 \
    --total_bs 32 \
    --lr 1e-4 \
    --tfds_data_dir ~/tensorflow_datasets \
    --log_dir ./logs
```

### 方法 3: 使用原始脚本 (Windows 路径已自动转换)

```bash
# 如果想使用原始的 run_cifar.py
python3 scripts/run_cifar.py train \
    --exp_name cifar_train_1126_bs32_lr1e-4 \
    --total_bs 32
```

---

## 7. 训练参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--exp_name` | - | 实验名称 (必需) |
| `--total_bs` | 64 | 总批次大小 |
| `--lr` | 1e-4 | 学习率 |
| `--tfds_data_dir` | ~/tensorflow_datasets | 数据集下载目录 |
| `--log_dir` | ./logs | 日志和检查点保存目录 |
| `--num_diffusion_timesteps` | 1000 | 扩散步数 |
| `--model_name` | unet2d16b2 | 模型架构 |

---

## 8. 监控训练

### 查看实时日志

```bash
# 如果训练在后台运行
tail -f logs/cifar_train_1126_bs32_lr1e-4_bs32/stdout.log
```

### 使用 TensorBoard

```bash
# 启动 TensorBoard（日志保存在 /root/tf-logs）
tensorboard --logdir=/root/tf-logs --port=6006 --bind_all

# 在浏览器中访问
# http://<服务器IP>:6006
```

### 查看训练状态

```bash
# 查看最新的 checkpoint
ls -lh /root/tf-logs/cifar_train_1126_bs32_lr1e-4_bs32/

# 查看训练进度（使用 TensorBoard）
tensorboard --logdir=/root/tf-logs --port=6006 --bind_all
```

---

## 9. 后台运行训练 (推荐用于长时间训练)

### 使用 nohup

```bash
nohup ./train_cifar.sh > training.log 2>&1 &

# 查看进程
ps aux | grep run_cifar

# 查看日志
tail -f training.log
```

### 使用 screen

```bash
# 创建新的 screen 会话
screen -S diffusion_training

# 运行训练
./train_cifar.sh

# 分离会话: Ctrl+A, 然后按 D
# 重新连接: screen -r diffusion_training
```

### 使用 tmux

```bash
# 创建新的 tmux 会话
tmux new -s diffusion_training

# 运行训练
./train_cifar.sh

# 分离会话: Ctrl+B, 然后按 D
# 重新连接: tmux attach -t diffusion_training
```

---

## 10. 常见问题解决

### 问题 1: 权限被拒绝

```bash
# 如果遇到 "Permission denied"
chmod +x train_cifar.sh
chmod +x scripts/run_cifar_linux.py
```

### 问题 2: Python 找不到模块

```bash
# 确保激活了正确的环境
conda activate py310_tf215

# 或者
source ~/venv_diffusion/bin/activate

# 验证 Python 路径
which python
python --version
```

### 问题 3: CUDA 版本不匹配

```bash
# 检查 CUDA 版本
nvcc --version
nvidia-smi

# 如果 CUDA 版本不是 11.8，可能需要重新编译 TensorFlow
# 或者使用 CPU 版本
pip uninstall tensorflow
pip install tensorflow-cpu==2.15.0
```

### 问题 4: 数据集下载缓慢

```bash
# 预先下载 CIFAR-10 数据集
python3 -c "
import tensorflow_datasets as tfds
tfds.load('cifar10', split='train', data_dir='~/tensorflow_datasets')
"
```

### 问题 5: 内存不足

```bash
# 减小批次大小
python3 scripts/run_cifar_linux.py train \
    --exp_name cifar_train_small \
    --total_bs 16  # 降低到 16

# 或者启用混合精度训练 (需要修改代码)
```

---

## 11. 路径说明

| Windows 路径 | Linux 路径 | 用途 |
|-------------|-----------|------|
| `C:\local_data\tensorflow_datasets` | `~/tensorflow_datasets` | 数据集存储 |
| `C:\local_data\logs` | `/root/tf-logs` | TensorBoard日志 |
| `C:\Users\<user>\.conda\envs\py310_tf215` | `~/.conda/envs/py310_tf215` | Conda 环境 |

---

## 12. 一键安装脚本

创建文件 `setup_linux.sh`:

```bash
#!/bin/bash
set -e

echo "=========================================="
echo "CIFAR Diffusion Model - Linux 环境配置"
echo "=========================================="

# 检查 Python 版本
if ! command -v python3 &> /dev/null; then
    echo "错误: 未找到 python3"
    exit 1
fi

PYTHON_VERSION=$(python3 --version 2>&1 | awk '{print $2}' | cut -d. -f1,2)
if [[ "$PYTHON_VERSION" != "3.10" ]]; then
    echo "警告: Python 版本不是 3.10 (当前: $PYTHON_VERSION)"
    echo "建议使用 Python 3.10"
fi

echo ""
echo "步骤 1/6: 升级 pip"
python3 -m pip install --upgrade pip setuptools wheel

echo ""
echo "步骤 2/6: 安装 TensorFlow 2.15"
python3 -m pip install tensorflow==2.15.0 tensorflow-estimator==2.15.0

echo ""
echo "步骤 3/6: 降级 Protobuf"
python3 -m pip install "protobuf==3.20.3" --force-reinstall

echo ""
echo "步骤 4/6: 安装 TensorFlow Datasets"
python3 -m pip install "tensorflow-datasets==4.8.3"

echo ""
echo "步骤 5/6: 安装 TensorFlow 扩展"
python3 -m pip install tensorflow-probability==0.23.0 tensorflow-gan==2.1.0

echo ""
echo "步骤 6/6: 安装其他依赖"
python3 -m pip install fire scipy Pillow

echo ""
echo "=========================================="
echo "验证安装"
echo "=========================================="
python3 -c "import tensorflow as tf; print('TensorFlow版本:', tf.__version__); print('GPU可用:', tf.config.list_physical_devices('GPU'))"

echo ""
echo "=========================================="
echo "安装完成!"
echo "=========================================="
echo "运行训练命令:"
echo "./train_cifar.sh"
echo ""
```

**使用方法**:

```bash
chmod +x setup_linux.sh
./setup_linux.sh
```

---

## 13. 完整工作流程示例

```bash
# 1. 克隆或进入项目目录
cd /root/ML/MLproject1127

# 2. 创建并激活环境
conda create -n py310_tf215 python=3.10 -y
conda activate py310_tf215

# 3. 安装依赖
./setup_linux.sh

# 4. 设置权限
chmod +x train_cifar.sh

# 5. 开始训练 (后台运行)
nohup ./train_cifar.sh > training.log 2>&1 &

# 6. 监控训练
tail -f training.log

# 7. 使用 TensorBoard 查看
tensorboard --logdir=./logs --port=6006
```

---

## 14. 性能优化建议

### GPU 优化

```bash
# 设置环境变量
export TF_FORCE_GPU_ALLOW_GROWTH=true
export TF_GPU_THREAD_MODE=gpu_private

# 或者在 Python 代码中设置 (已在 run_cifar_linux.py 中配置)
```

### 多 GPU 训练

```bash
# 如果有多个 GPU，可以指定使用哪个
export CUDA_VISIBLE_DEVICES=0,1

# 或者只使用第一个 GPU
export CUDA_VISIBLE_DEVICES=0
```

### CPU 优化

```bash
# 设置线程数
export OMP_NUM_THREADS=8
export TF_NUM_INTRAOP_THREADS=8
export TF_NUM_INTEROP_THREADS=8
```

---

**最后更新**: 2025-11-27
**文档版本**: 1.0 (Linux)
**适用平台**: Ubuntu / CentOS / RHEL / Debian
