# 安装指南 (Installation Guide)

## 环境要求

- **Python**: 3.5 - 3.7 (推荐 3.7)
- **操作系统**: Windows / Linux / macOS
- **GPU** (可选): NVIDIA GPU + CUDA 10.0 + cuDNN 7

## 快速安装

### 1. 创建虚拟环境 (推荐)

**使用 Conda:**
```bash
conda create -n diffusion python=3.7
conda activate diffusion
```

**使用 venv:**
```bash
python -m venv diffusion_env
# Windows
diffusion_env\Scripts\activate
# Linux/macOS
source diffusion_env/bin/activate
```

### 2. 安装依赖

**完整安装 (包含所有功能):**
```bash
pip install -r requirements.txt
```

**最小化安装 (仅训练):**
```bash
# 核心深度学习框架
pip install tensorflow==1.15.0
pip install tensorflow-probability==0.8.0
pip install tensorflow-gan==0.0.0.dev0
pip install tensorflow-datasets==2.1.0

# 必需工具
pip install numpy scipy Pillow fire tqdm
```

**添加可视化支持:**
```bash
pip install matplotlib
```

### 3. 验证安装

```bash
python -c "import tensorflow as tf; print('TensorFlow version:', tf.__version__)"
python -c "from diffusion_tf import utils; print('Project modules imported successfully')"
```

## 常见问题

### Q1: TensorFlow 安装失败

**问题**: Python 3.8+ 不支持 TensorFlow 1.15

**解决方案**: 使用 Python 3.7 或更低版本
```bash
conda create -n diffusion python=3.7
conda activate diffusion
pip install tensorflow==1.15.0
```

### Q2: grpcio 编译错误

**问题**: `Microsoft Visual C++ 14.0 is required`

**解决方案**: 安装预编译版本
```bash
pip install grpcio==1.24.3 --only-binary=:all:
```

### Q3: protobuf 版本冲突

**问题**: `protobuf requires Python '>=3.7'`

**解决方案**: 安装兼容版本
```bash
pip install "protobuf>=3.6.1,<4.0"
```

### Q4: CUDA 相关警告

**警告**: `cudart64_100.dll not found`

**说明**: 这是正常的,如果没有 GPU 可以忽略。如需 GPU 加速,请参考 `CUDA_INSTALLATION_GUIDE.md`

## GPU 支持 (可选)

如需使用 GPU 加速训练:

1. 安装 NVIDIA GPU 驱动
2. 安装 CUDA 10.0: https://developer.nvidia.com/cuda-10.0-download-archive
3. 安装 cuDNN 7.6: https://developer.nvidia.com/cudnn
4. 安装 GPU 版本 TensorFlow (已包含在 requirements.txt 中)

详细说明请参考 `CUDA_INSTALLATION_GUIDE.md`

## 目录结构

安装完成后,您的项目结构应该是:

```
diffusion/
├── diffusion_tf/          # 核心模块
│   ├── models/            # 模型定义
│   ├── tpu_utils/         # 训练工具
│   └── ...
├── scripts/               # 训练脚本
│   ├── run_cifar.py       # CIFAR-10 训练
│   └── ...
├── requirements.txt       # 依赖列表
├── INSTALLATION.md        # 本文件
└── README.md              # 项目说明
```

## 下一步

- 📖 阅读 `README.md` 了解项目概述
- 🚀 阅读 `TRAINING_GUIDE.md` 开始训练
- 🖼️ 使用 `quick_view.py` 查看生成的样本
- ⚙️ 查看 `CUDA_INSTALLATION_GUIDE.md` 配置 GPU

## 卸载

```bash
# 删除虚拟环境
conda env remove -n diffusion
# 或
rm -rf diffusion_env/
```

## 技术支持

- 📄 论文: https://arxiv.org/abs/2006.11239
- 🌐 项目主页: https://hojonathanho.github.io/diffusion
- 💻 GitHub: https://github.com/BigOrange074/MLproject
