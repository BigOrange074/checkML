# CUDA 安装指南 - TensorFlow 1.15 GPU 加速

## 📋 系统要求

- **操作系统**: Windows 10/11
- **显卡**: NVIDIA GeForce RTX 2070 Super（已确认）
- **Python**: 3.5.6（diffusion 环境）
- **TensorFlow**: 1.15.0

---

## 🎯 需要安装的软件

### 1. CUDA Toolkit 10.0
**版本要求**: 精确匹配 `10.0`（不能用 10.1 或 10.2）

**下载链接**: 
- 官方地址: https://developer.nvidia.com/cuda-10.0-download-archive
- 选择: Windows → x86_64 → 10 → exe (local)
- 文件名: `cuda_10.0.130_411.31_win10.exe`（约 2.5 GB）

**安装选项**:
- 选择 "自定义安装"
- 必选组件:
  - ✅ CUDA Toolkit 10.0
  - ✅ CUDA Visual Studio Integration
  - ✅ CUDA Documentation
- 可选组件（建议取消）:
  - ❌ GeForce Experience（如果已安装）
  - ❌ Graphics Driver（使用现有驱动）

**安装路径**（默认）:
```
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v10.0
```

---

### 2. cuDNN 7.6.5 for CUDA 10.0
**版本要求**: cuDNN 7.6.x（推荐 7.6.5）

**下载步骤**:
1. 注册/登录 NVIDIA Developer 账号: https://developer.nvidia.com/
2. 访问 cuDNN 下载页: https://developer.nvidia.com/rdp/cudnn-archive
3. 选择 **"Download cuDNN v7.6.5 (November 5th, 2019), for CUDA 10.0"**
4. 下载: **"cuDNN Library for Windows 10"** (`cudnn-10.0-windows10-x64-v7.6.5.32.zip`，约 700 MB)

**安装步骤**（解压复制）:
```
1. 解压下载的 cudnn-10.0-windows10-x64-v7.6.5.32.zip
2. 复制文件到 CUDA 安装目录：
   
   解压后的文件夹结构:
   cuda/
   ├── bin/
   │   └── cudnn64_7.dll
   ├── include/
   │   └── cudnn.h
   └── lib/
       └── x64/
           └── cudnn.lib

   复制到（覆盖或合并）:
   C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v10.0\
   ├── bin\ （复制 cudnn64_7.dll）
   ├── include\ （复制 cudnn.h）
   └── lib\x64\ （复制 cudnn.lib）
```

---

## ⚙️ 环境变量配置

### 1. 检查 CUDA 环境变量（CUDA 安装程序通常会自动添加）

打开 PowerShell，运行：
```powershell
$env:Path -split ';' | Select-String -Pattern "CUDA"
```

**应该包含**:
```
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v10.0\bin
C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v10.0\libnvvp
```

### 2. 手动添加（如果自动配置失败）

**方法 1: PowerShell 临时添加**（当前会话有效）
```powershell
$env:Path += ";C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v10.0\bin"
$env:Path += ";C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v10.0\libnvvp"
```

**方法 2: 永久添加到系统环境变量**
1. 右键 "此电脑" → "属性"
2. "高级系统设置" → "环境变量"
3. 在 "系统变量" 中找到 `Path`
4. 点击 "编辑" → "新建"，添加:
   ```
   C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v10.0\bin
   C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v10.0\libnvvp
   ```
5. 确定保存后**重启 PowerShell**

---

## ✅ 验证安装

### 1. 验证 CUDA 安装
```powershell
nvcc --version
```
**预期输出**:
```
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2018 NVIDIA Corporation
Built on Sat_Aug_25_21:08:04_Central_Daylight_Time_2018
Cuda compilation tools, release 10.0, V10.0.130
```

### 2. 验证 cuDNN 文件
```powershell
Test-Path "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v10.0\bin\cudnn64_7.dll"
```
**预期输出**: `True`

### 3. 验证 TensorFlow GPU 支持

**激活 diffusion 环境**:
```powershell
conda activate diffusion
```

**测试 GPU 可用性**:
```powershell
python -c "import tensorflow as tf; print('GPU Available:', tf.test.is_gpu_available()); print('GPU Devices:', tf.config.list_physical_devices('GPU'))"
```

**预期输出**（TensorFlow 1.15）:
```
2025-xx-xx xx:xx:xx.xxxxxx: I tensorflow/core/platform/cpu_feature_guard.cc:142] Your CPU supports instructions...
2025-xx-xx xx:xx:xx.xxxxxx: I tensorflow/core/common_runtime/gpu/gpu_device.cc:1618] Found device 0 with properties:
name: NVIDIA GeForce RTX 2070 Super with Max-Q Design major: 7 minor: 5 memoryClockRate(GHz): 1.155
pciBusID: 0000:01:00.0
2025-xx-xx xx:xx:xx.xxxxxx: I tensorflow/stream_executor/platform/default/dso_loader.cc:44] Successfully opened dynamic library cudart64_100.dll
2025-xx-xx xx:xx:xx.xxxxxx: I tensorflow/stream_executor/platform/default/dso_loader.cc:44] Successfully opened dynamic library cublas64_100.dll
2025-xx-xx xx:xx:xx.xxxxxx: I tensorflow/stream_executor/platform/default/dso_loader.cc:44] Successfully opened dynamic library cudnn64_7.dll
GPU Available: True
```

**如果看到 "Successfully opened dynamic library"，说明安装成功！**

---

## 🚀 完整训练和评估流程

### 📍 准备工作

**1. 切换到项目目录并激活环境**
```powershell
cd C:\Users\qdc78\Desktop\ML\project\code\diffusion
conda activate diffusion
```

**2. 验证环境（确保使用正确的 Python）**
```powershell
python --version
# 输出应该是: Python 3.5.6 :: Anaconda, Inc.

# 验证 GPU 可用性（安装 CUDA 后）
python -c "import tensorflow as tf; print('GPU Available:', tf.test.is_gpu_available())"
```

---

### 🎯 启动新训练

#### 方式 1: 快速开始（使用默认配置）
```powershell
python scripts/run_cifar.py train --exp_name my_experiment --total_bs 8
```

#### 方式 2: 自定义配置
```powershell
python scripts/run_cifar.py train ^
  --exp_name my_diffusion_model ^
  --total_bs 16 ^
  --lr 0.0002 ^
  --warmup 5000 ^
  --dropout 0.1
```

**参数说明**:
- `--exp_name`: 实验名称（用于保存模型）
- `--total_bs`: 总 batch size（建议 GPU: 16-32，CPU: 4-8）
- `--lr`: 学习率（默认 0.0002）
- `--warmup`: 学习率预热步数（默认 5000）
- `--dropout`: Dropout 概率（默认 0.1）

**训练输出示例**:
```
Model dir: C:\Users\qdc78\Desktop\ML\logs\my_diffusion_model_bs16
Starting training...
INFO:tensorflow:global_step/sec: 2.5
INFO:tensorflow:loss = 0.125, step = 100 (40.2 sec)
INFO:tensorflow:Saving checkpoints for 1000 into C:\Users\...\model.ckpt
```

---

### 🔄 继续中断的训练

**场景**: 训练被 Ctrl+C 中断，或想从已有模型继续训练

```powershell
# 自动从最新 checkpoint 恢复
python scripts/run_cifar.py train --exp_name cifar_exp1 --total_bs 8

# 系统会提示:
# Checkpoint exists. Continue training? (y/n): y
```

**恢复训练输出**:
```
INFO:tensorflow:Restoring parameters from C:\Users\...\model.ckpt-5000
Restored from checkpoint, continuing from step 5000
```

---

### 📊 监控训练进度

#### 方法 1: 使用 TensorBoard（推荐）

**启动 TensorBoard**（新开一个 PowerShell 窗口）:
```powershell
cd C:\Users\qdc78\Desktop\ML\project\code\diffusion
conda activate diffusion
tensorboard --logdir="C:\Users\qdc78\Desktop\ML\logs" --port=6006
```

**访问**: 打开浏览器访问 http://localhost:6006

**可查看内容**:
- 训练损失曲线（loss）
- 学习率变化
- 模型权重直方图
- 生成样本质量（如果有图像记录）

#### 方法 2: 查看训练日志

**实时查看最后 20 行输出**:
```powershell
python scripts/run_cifar.py train --exp_name cifar_exp1 --total_bs 8 2>&1 | Select-Object -Last 20
```

**查看完整日志**:
```powershell
# 训练时的控制台输出会包含:
# - 当前步数 (step)
# - 损失值 (loss)
# - 训练速度 (global_step/sec)
# - Checkpoint 保存信息
```

---

### 🧪 测试和验证

#### 1. 快速样本测试（验证模型能否生成）

**生成 8 个样本**（CPU: 20-30分钟，GPU: 2-3分钟）:
```powershell
python scripts/run_cifar.py simple_eval ^
  --model_dir "C:\Users\qdc78\Desktop\ML\logs\my_diffusion_model_bs16" ^
  --mode "progressive_samples" ^
  --load_ckpt 1000 ^
  --total_bs 8 ^
  --num_samples 8
```

**说明**:
- `--load_ckpt 1000`: 加载第 1000 步的 checkpoint（改为你实际训练到的步数）
- `--num_samples 8`: 生成 8 个样本（可改为 16, 32, 64 等）

**输出**:
```
generating 8 samples (1 batches)...
sampling: 100%|████████████████| 1/1 [02:15<00:00, 135.2s/it]
writing samples batch to: ...\samples_xstartpred_ema1_step000001000_part000000.pkl
```

#### 2. 中等规模验证（评估模型质量）

**生成 100-500 个样本**（GPU: 10-30分钟）:
```powershell
python scripts/run_cifar.py simple_eval ^
  --model_dir "C:\Users\qdc78\Desktop\ML\logs\my_diffusion_model_bs16" ^
  --mode "progressive_samples" ^
  --load_ckpt 10000 ^
  --total_bs 8 ^
  --num_samples 500
```

**建议训练进度**:
- **1000 步**: 初步测试（样本质量较差，主要是噪声）
- **5000 步**: 开始出现结构（能看出模糊的物体轮廓）
- **10000 步**: 质量提升（颜色和形状更清晰）
- **50000+ 步**: 接近论文质量（清晰的 CIFAR-10 图像）

#### 3. 完整评估（用于论文或最终结果）

**生成大量样本计算 FID/IS 指标**（GPU: 2-4小时）:
```powershell
python scripts/run_cifar.py simple_eval ^
  --model_dir "C:\Users\qdc78\Desktop\ML\logs\my_diffusion_model_bs16" ^
  --mode "progressive_samples" ^
  --load_ckpt 100000 ^
  --total_bs 16 ^
  --num_samples 50000
```

#### 4. 计算 BPD（Bits Per Dimension）指标

**在训练集上**:
```powershell
python scripts/run_cifar.py simple_eval ^
  --model_dir "C:\Users\qdc78\Desktop\ML\logs\my_diffusion_model_bs16" ^
  --mode "bpd_train" ^
  --load_ckpt 50000 ^
  --total_bs 8
```

**在验证集上**:
```powershell
python scripts/run_cifar.py simple_eval ^
  --model_dir "C:\Users\qdc78\Desktop\ML\logs\my_diffusion_model_bs16" ^
  --mode "bpd_eval" ^
  --load_ckpt 50000 ^
  --total_bs 8
```

---

### 📁 查看训练结果

#### 1. Checkpoint 文件位置
```
C:\Users\qdc78\Desktop\ML\logs\my_diffusion_model_bs16\
├── checkpoint                    # Checkpoint 列表文件
├── kwargs.json                   # 训练配置
├── model.ckpt-0.data-...        # 初始模型
├── model.ckpt-0.index
├── model.ckpt-0.meta
├── model.ckpt-1000.data-...     # 第 1000 步模型
├── model.ckpt-1000.index
├── model.ckpt-1000.meta
├── ...
└── events.out.tfevents.*        # TensorBoard 日志
```

#### 2. 生成样本位置
```
C:\Users\qdc78\Desktop\ML\logs\my_diffusion_model_bs16\simple_eval\progressive_samples\
├── samples_xstartpred_ema1_step000001000_part000000.pkl
├── samples_xstartpred_ema1_step000010000_part000000.pkl
└── ...
```

#### 3. 查看当前 Checkpoint 列表
```powershell
Get-Content "C:\Users\qdc78\Desktop\ML\logs\my_diffusion_model_bs16\checkpoint"
```

输出示例:
```
model_checkpoint_path: "model.ckpt-10000"
all_model_checkpoint_paths: "model.ckpt-9000"
all_model_checkpoint_paths: "model.ckpt-10000"
```

---

### 🖼️ 可视化生成的样本

**创建可视化脚本** (`view_samples.py`):
```python
import pickle
import numpy as np
import matplotlib.pyplot as plt
import sys

# 使用方法: python view_samples.py <样本文件路径>
if len(sys.argv) < 2:
    print("Usage: python view_samples.py <sample_file.pkl>")
    sys.exit(1)

sample_file = sys.argv[1]

# 加载样本
with open(sample_file, 'rb') as f:
    data = pickle.load(f)

# 获取生成的图像
samples = data['xstart_pred_0']  # shape: (N, 32, 32, 3)
samples = np.clip((samples + 1) / 2, 0, 1)  # 从 [-1, 1] 归一化到 [0, 1]

# 显示前 64 张图片
n_show = min(64, len(samples))
n_cols = 8
n_rows = (n_show + n_cols - 1) // n_cols

fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 2 * n_rows))
axes = axes.flatten() if n_rows > 1 else [axes]

for i in range(n_show):
    axes[i].imshow(samples[i])
    axes[i].axis('off')
    axes[i].set_title(f'Sample {i+1}', fontsize=8)

# 隐藏多余的子图
for i in range(n_show, len(axes)):
    axes[i].axis('off')

plt.tight_layout()
output_file = 'generated_samples.png'
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f'Total samples: {len(samples)}')
print(f'Saved first {n_show} samples to: {output_file}')
plt.show()
```

**运行可视化**:
```powershell
python view_samples.py "C:\Users\qdc78\Desktop\ML\logs\my_diffusion_model_bs16\simple_eval\progressive_samples\samples_xstartpred_ema1_step000010000_part000000.pkl"
```

---

### 🎓 完整训练流程示例

#### 场景: 从零开始训练一个 CIFAR-10 扩散模型

**第 1 步: 启动训练**
```powershell
cd C:\Users\qdc78\Desktop\ML\project\code\diffusion
conda activate diffusion

# 使用 GPU（推荐 batch size 16-32）
python scripts/run_cifar.py train --exp_name cifar_ddpm --total_bs 16

# 或使用 CPU（推荐 batch size 4-8）
python scripts/run_cifar.py train --exp_name cifar_ddpm --total_bs 4
```

**第 2 步: 启动 TensorBoard 监控**（新窗口）
```powershell
cd C:\Users\qdc78\Desktop\ML\project\code\diffusion
conda activate diffusion
tensorboard --logdir="C:\Users\qdc78\Desktop\ML\logs" --port=6006
```
访问: http://localhost:6006

**第 3 步: 训练到 1000 步时快速测试**
```powershell
# 等待训练到 1000 步，然后新开窗口测试（或按 Ctrl+C 暂停训练）
python scripts/run_cifar.py simple_eval ^
  --model_dir "C:\Users\qdc78\Desktop\ML\logs\cifar_ddpm_bs16" ^
  --mode "progressive_samples" ^
  --load_ckpt 1000 ^
  --total_bs 8 ^
  --num_samples 16
```

**第 4 步: 可视化样本质量**
```powershell
python view_samples.py "C:\Users\qdc78\Desktop\ML\logs\cifar_ddpm_bs16\simple_eval\progressive_samples\samples_xstartpred_ema1_step000001000_part000000.pkl"
```

**第 5 步: 继续训练到 10000 步**
```powershell
# 如果之前暂停了训练，继续：
python scripts/run_cifar.py train --exp_name cifar_ddpm --total_bs 16
# 输入 'y' 继续训练
```

**第 6 步: 10000 步时更大规模测试**
```powershell
python scripts/run_cifar.py simple_eval ^
  --model_dir "C:\Users\qdc78\Desktop\ML\logs\cifar_ddpm_bs16" ^
  --mode "progressive_samples" ^
  --load_ckpt 10000 ^
  --total_bs 16 ^
  --num_samples 500
```

**第 7 步: 训练到收敛（建议 50000+ 步）**
```powershell
# 让训练继续运行，定期检查 TensorBoard 中的损失曲线
# 当损失不再明显下降时，可以停止
```

**第 8 步: 最终评估**
```powershell
# 生成大量样本用于 FID 计算
python scripts/run_cifar.py simple_eval ^
  --model_dir "C:\Users\qdc78\Desktop\ML\logs\cifar_ddpm_bs16" ^
  --mode "progressive_samples" ^
  --load_ckpt 50000 ^
  --total_bs 16 ^
  --num_samples 10000

# 计算 BPD 指标
python scripts/run_cifar.py simple_eval ^
  --model_dir "C:\Users\qdc78\Desktop\ML\logs\cifar_ddpm_bs16" ^
  --mode "bpd_eval" ^
  --load_ckpt 50000 ^
  --total_bs 16
```

---

### ⚙️ 训练参数调优建议

#### GPU 配置（RTX 2070 Super 8GB）
```powershell
python scripts/run_cifar.py train ^
  --exp_name cifar_gpu ^
  --total_bs 16          # 或 32（取决于显存）
  --lr 0.0002            # 学习率
  --warmup 5000          # 预热步数
```

#### CPU 配置
```powershell
python scripts/run_cifar.py train ^
  --exp_name cifar_cpu ^
  --total_bs 4           # CPU 用小 batch size
  --lr 0.0001            # 可适当降低学习率
  --warmup 5000
```

#### 快速实验（调试用）
```powershell
python scripts/run_cifar.py train ^
  --exp_name debug_run ^
  --total_bs 8 ^
  --warmup 100           # 减少预热步数
```

---

### 🛑 停止和恢复训练

**优雅停止**: 按 `Ctrl+C` 一次
- 系统会保存当前 checkpoint
- 下次可以从该点继续

**强制停止**: 按 `Ctrl+C` 两次
- 可能丢失最近的训练进度
- 但会保留上一个 checkpoint

**恢复训练**: 重新运行相同的训练命令
```powershell
python scripts/run_cifar.py train --exp_name cifar_ddpm --total_bs 16
# 提示: Checkpoint exists. Continue training? (y/n): y
```

---

### 📈 训练速度对比

| 配置 | 训练速度 | 10000 步耗时 | 生成 100 样本 |
|------|---------|-------------|--------------|
| CPU (无 CUDA) | 0.5-1 步/秒 | 3-5 小时 | 2-3 小时 |
| GPU (有 CUDA) | 5-10 步/秒 | 15-30 分钟 | 5-10 分钟 |
| 加速比 | **10-20x** | **10x** | **15-20x** |

### 4. 查看生成的样本

样本保存在:
```
C:\Users\qdc78\Desktop\ML\logs\<exp_name>_bs<batch_size>\simple_eval\progressive_samples\
```

文件格式: `samples_xstartpred_ema1_step000000000_part000000.pkl`

---

## 💡 常用命令速查表

### 训练相关
```powershell
# 新建训练
python scripts/run_cifar.py train --exp_name my_exp --total_bs 16

# 继续训练
python scripts/run_cifar.py train --exp_name my_exp --total_bs 16
# 输入 'y' 继续

# 启动 TensorBoard
tensorboard --logdir="C:\Users\qdc78\Desktop\ML\logs" --port=6006

# 查看模型目录
dir "C:\Users\qdc78\Desktop\ML\logs"
```

### 评估相关
```powershell
# 快速测试（8个样本）
python scripts/run_cifar.py simple_eval --model_dir "C:\Users\qdc78\Desktop\ML\logs\my_exp_bs16" --mode "progressive_samples" --load_ckpt 1000 --total_bs 8 --num_samples 8

# 中等规模（500个样本）
python scripts/run_cifar.py simple_eval --model_dir "C:\Users\qdc78\Desktop\ML\logs\my_exp_bs16" --mode "progressive_samples" --load_ckpt 10000 --total_bs 16 --num_samples 500

# BPD 评估
python scripts/run_cifar.py simple_eval --model_dir "C:\Users\qdc78\Desktop\ML\logs\my_exp_bs16" --mode "bpd_eval" --load_ckpt 10000 --total_bs 16

# 可视化样本
python view_samples.py "C:\Users\qdc78\Desktop\ML\logs\my_exp_bs16\simple_eval\progressive_samples\samples_xstartpred_ema1_step000010000_part000000.pkl"
```

### 查看和管理
```powershell
# 查看 checkpoint 列表
Get-Content "C:\Users\qdc78\Desktop\ML\logs\my_exp_bs16\checkpoint"

# 查看训练配置
Get-Content "C:\Users\qdc78\Desktop\ML\logs\my_exp_bs16\kwargs.json"

# 列出所有实验
dir "C:\Users\qdc78\Desktop\ML\logs"

# 删除失败的实验（慎用）
Remove-Item "C:\Users\qdc78\Desktop\ML\logs\failed_exp" -Recurse
```

---

## 🔧 常见问题排查

### 问题 1: "Could not load dynamic library 'cudart64_100.dll'"
**原因**: CUDA 10.0 未正确安装或环境变量未配置

**解决**:
1. 检查文件是否存在:
   ```powershell
   Test-Path "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v10.0\bin\cudart64_100.dll"
   ```
2. 如果不存在，重新安装 CUDA 10.0
3. 如果存在，添加到 PATH（见上文环境变量配置）

### 问题 2: "Could not load dynamic library 'cudnn64_7.dll'"
**原因**: cuDNN 未正确复制

**解决**:
1. 检查文件:
   ```powershell
   Test-Path "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v10.0\bin\cudnn64_7.dll"
   ```
2. 重新解压 cuDNN 并复制 `cudnn64_7.dll` 到 `bin` 目录

### 问题 3: GPU 内存不足（OOM）
**现象**: `ResourceExhaustedError: OOM when allocating tensor`

**解决**:
1. 减小 batch size:
   ```powershell
   python scripts/run_cifar.py train --exp_name cifar_exp1 --total_bs 4
   ```
2. 或在训练脚本中启用内存增长（TensorFlow 配置）

### 问题 4: CUDA 版本冲突
**现象**: 系统已有其他版本 CUDA

**解决**:
- 可以同时安装多个 CUDA 版本
- 确保环境变量指向 CUDA 10.0
- 或卸载其他版本后重新安装

---

## 📊 性能提升预期

| 操作 | CPU (无 CUDA) | GPU (有 CUDA) | 加速比 |
|------|--------------|---------------|--------|
| 训练 1000 步 | ~15-20 分钟 | ~1-2 分钟 | 10-15x |
| 生成 8 个样本 | ~20-30 分钟 | ~2-3 分钟 | 10x |
| 生成 1000 个样本 | ~40-60 小时 | ~30-60 分钟 | 50-100x |
| 生成 50000 个样本 | ~100-200 小时 | ~20-40 小时 | 5-10x |

**GPU 内存使用**: 约 2-4 GB（RTX 2070 Super 8GB 完全够用）

---

## 📚 相关资源

- **CUDA 10.0 文档**: https://docs.nvidia.com/cuda/archive/10.0/
- **cuDNN 文档**: https://docs.nvidia.com/deeplearning/cudnn/archives/cudnn-765/
- **TensorFlow GPU 支持**: https://www.tensorflow.org/install/gpu
- **NVIDIA 驱动下载**: https://www.nvidia.com/Download/index.aspx

---

## ✨ 完成安装后的检查清单

- [ ] CUDA 10.0 安装完成
- [ ] cuDNN 7.6.5 文件复制完成
- [ ] 环境变量配置正确
- [ ] `nvcc --version` 显示 10.0
- [ ] `cudnn64_7.dll` 文件存在
- [ ] Python 测试显示 "Successfully opened dynamic library"
- [ ] TensorFlow 识别到 GPU
- [ ] 重启 PowerShell 后环境变量生效
- [ ] 成功运行训练命令（看到 GPU 利用率）

**安装成功后，你将获得 10-100 倍的训练和生成速度提升！** 🚀
