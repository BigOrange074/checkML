# CIFAR-10 Diffusion Model - Linux 快速开始指南

## 工作路径
```
/root/ML/MLproject1127
```

## 快速开始 (3步完成)

### 1️⃣ 安装依赖

```bash
cd /root/ML/MLproject1127
chmod +x setup_linux.sh
./setup_linux.sh
```

### 2️⃣ 准备训练

```bash
# 设置脚本权限
chmod +x train_cifar.sh

# 创建数据和日志目录
mkdir -p ~/tensorflow_datasets
mkdir -p /root/tf-logs
```

### 3️⃣ 开始训练

```bash
# 方法1: 使用Shell脚本 (推荐)
./train_cifar.sh

# 方法2: 直接运行Python
python3 scripts/run_cifar.py train \
    --exp_name cifar_train_1126_bs32_lr1e-4 \
    --total_bs 32

# 方法3: 后台运行
nohup ./train_cifar.sh > training.log 2>&1 &
```

---

## 环境要求

- **Python**: 3.10.x (推荐使用 Conda)
- **TensorFlow**: 2.15.0
- **CUDA**: 11.8 或 12.x (可选，用于GPU加速)

---

## 详细说明

### 已创建的文件

1. **`setup_linux.sh`** - 自动安装所有依赖
2. **`train_cifar.sh`** - 训练启动脚本
3. **`scripts/run_cifar_linux.py`** - Linux优化版训练脚本
4. **`scripts/run_cifar.py`** - 跨平台训练脚本(已修改，自动检测OS)
5. **`LINUX_SETUP.md`** - 完整Linux环境配置文档

### 代码修改说明

原始代码使用的是Windows硬编码路径，已修改为：

```python
# 修改前 (仅支持Windows)
tfds_data_dir = 'C:\\local_data\\tensorflow_datasets'
log_dir = 'C:\\local_data\\logs'

# 修改后 (跨平台支持)
if os.name == 'nt':  # Windows
    tfds_data_dir = 'C:\\local_data\\tensorflow_datasets'
    log_dir = 'C:\\local_data\\logs'
else:  # Linux/Mac
    tfds_data_dir = os.path.expanduser('~/tensorflow_datasets')
    log_dir = './logs'
```

### 路径映射

| Windows 路径 | Linux 路径 |
|-------------|-----------|
| `C:\local_data\tensorflow_datasets` | `~/tensorflow_datasets` |
| `C:\local_data\logs` | `/root/tf-logs` |
| `C:\Users\<user>\.conda\envs\py310_tf215` | `~/.conda/envs\py310_tf215` |

---

## 训练监控

### 实时查看日志

```bash
# 如果使用 nohup
tail -f training.log

# 查看训练目录
ls -lh logs/
```

### 使用 TensorBoard

```bash
# 启动 TensorBoard（日志保存在 /root/tf-logs）
tensorboard --logdir=/root/tf-logs --port=6006 --bind_all

# 在浏览器访问
# http://<服务器IP>:6006
```

### 检查GPU使用

```bash
# 实时监控GPU
watch -n 1 nvidia-smi

# 或者
nvidia-smi -l 1
```

---

## 后台运行 (推荐)

### 使用 screen

```bash
# 创建会话
screen -S diffusion

# 运行训练
./train_cifar.sh

# 分离: Ctrl+A, D
# 重连: screen -r diffusion
```

### 使用 tmux

```bash
# 创建会话
tmux new -s diffusion

# 运行训练
./train_cifar.sh

# 分离: Ctrl+B, D
# 重连: tmux attach -t diffusion
```

---

## 常见问题

### Q: 权限被拒绝

```bash
chmod +x setup_linux.sh
chmod +x train_cifar.sh
chmod +x scripts/run_cifar.py
```

### Q: Python版本不对

```bash
# 使用 Conda 创建环境
conda create -n py310_tf215 python=3.10 -y
conda activate py310_tf215
```

### Q: 数据集下载失败

```bash
# 手动下载
python3 -c "
import tensorflow_datasets as tfds
tfds.load('cifar10', split='train', data_dir='~/tensorflow_datasets')
"
```

### Q: 内存不足

```bash
# 减小批次大小
python3 scripts/run_cifar.py train \
    --exp_name cifar_small \
    --total_bs 16
```

---

## 完整安装流程 (从头开始)

```bash
# 1. 进入工作目录
cd /root/ML/MLproject1127

# 2. 创建Python环境 (如果需要)
conda create -n py310_tf215 python=3.10 -y
conda activate py310_tf215

# 3. 安装依赖
chmod +x setup_linux.sh
./setup_linux.sh

# 4. 设置权限
chmod +x train_cifar.sh

# 5. 测试环境
python3 -c "import tensorflow as tf; print('TF版本:', tf.__version__)"

# 6. 开始训练
./train_cifar.sh
```

---

## 训练参数

可以在 `train_cifar.sh` 中修改，或直接传参：

```bash
python3 scripts/run_cifar.py train \
    --exp_name "my_experiment" \
    --total_bs 32 \
    --lr 1e-4 \
    --num_diffusion_timesteps 1000 \
    --model_name "unet2d16b2"
```

---

## 技术支持

详细文档:
- `LINUX_SETUP.md` - 完整Linux配置指南
- `REQUIREMENTS_DETAILED.md` - Windows配置指南(参考用)

---

**最后更新**: 2025-11-27  
**适用系统**: Ubuntu / CentOS / Debian / RHEL
