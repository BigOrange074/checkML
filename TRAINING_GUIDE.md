# Diffusion Model Training Guide

## 成功修复的问题

1. **导入错误**: 添加了项目根目录到 Python 路径
2. **GCP 依赖**: 注释掉了 GCP 元数据服务器调用
3. **TPU 依赖**: 修改代码支持本地 CPU/GPU 训练
4. **JSON 序列化**: 修复了 kwargs 序列化问题
5. **目录创建**: 添加了模型目录自动创建功能
6. **路径过长**: 简化实验名称格式，避免 Windows 260 字符路径限制

## 训练命令

### 基础训练
```powershell
& C:/Users/qdc78/Anaconda/envs/diffusion/python.exe scripts/run_cifar.py train --exp_name my_exp --total_bs 8
```

### 自定义参数训练
```powershell
& C:/Users/qdc78/Anaconda/envs/diffusion/python.exe scripts/run_cifar.py train `
  --exp_name custom `
  --total_bs 16 `
  --lr 1e-4 `
  --num_diffusion_timesteps 1000 `
  --dropout 0.1
```

## 重要参数

- `--exp_name`: 实验名称（必需）
- `--total_bs`: 批量大小（默认 128，建议本地训练使用 8-32）
- `--lr`: 学习率（默认 2e-4）
- `--warmup`: 学习率预热步数（默认 5000）
- `--num_diffusion_timesteps`: 扩散时间步数（默认 1000）
- `--model_name`: 模型架构（默认 'unet2d16b2'）
- `--dropout`: Dropout 率（默认 0.1）
- `--beta_start`: Beta 起始值（默认 0.0001）
- `--beta_end`: Beta 结束值（默认 0.02）
- `--beta_schedule`: Beta 调度方式（默认 'linear'）

## 输出位置

- **模型检查点**: `C:\Users\qdc78\Desktop\ML\logs\<日期>\<实验名称>_bs<批量大小>`
- **训练参数**: `<模型目录>/kwargs.json`
- **数据集**: `C:\Users\qdc78\Desktop\ML\project\code\cifar-10-batches-py`

示例：`C:\Users\qdc78\Desktop\ML\logs\2025-11-25\cifar_exp1_bs8`

## 注意事项

1. **实验名称**: 使用简短名称（如 `exp1`, `test1`）避免路径过长
2. **批量大小**: 建议使用 8-32 以适配本地硬件
3. **CUDA 警告**: 如果没有安装 CUDA，会在 CPU 上训练（速度较慢但可用）
4. **TensorFlow 警告**: 弃用警告不影响训练，可以忽略
5. **首次运行**: 首次运行会下载 CIFAR-10 数据集（约 162 MB）
6. **GPU 支持**: 需要安装 CUDA 10.0 和 cuDNN 7 才能使用 GPU 加速

## 监控训练

训练日志会实时显示在终端中，包括：
- 损失值（loss）
- 梯度范数（gnorm）
- 参数范数（pnorm）
- 学习率（lr）

## 继续训练

如果模型目录已存在，程序会询问是否继续训练：
```
model dir already exists: <path>
continue training? [y/n]
```

输入 `y` 继续训练，输入 `n` 取消。

## 评估模型

```powershell
& C:/Users/qdc78/Anaconda/envs/diffusion/python.exe scripts/run_cifar.py evaluation `
  --model_dir <模型目录路径> `
  --once True
```

## 常见问题

### Q: 训练很慢怎么办？
A: 减小 `--total_bs` 批量大小，或检查是否正确使用 GPU。

### Q: 内存不足错误？
A: 减小批量大小到 4 或更小。

### Q: 如何使用 GPU？
A: 确保安装了正确版本的 CUDA 和 cuDNN，TensorFlow 会自动检测并使用 GPU。
