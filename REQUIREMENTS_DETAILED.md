# CIFAR Diffusion Model Training - 完整环境配置文档

## 系统要求

- **操作系统**: Windows 10/11
- **Python版本**: 3.10.x
- **CUDA版本**: 11.8 (推荐) 或 12.x
- **GPU**: NVIDIA GPU with CUDA support (推荐)

---

## 环境配置步骤

### 1. 创建 Python 3.10 Conda 环境

```powershell
# 创建新的 Python 3.10 环境
conda create -n py310_tf215 python=3.10 -y

# 验证环境
C:\Users\<你的用户名>\.conda\envs\py310_tf215\python.exe --version
# 应该显示: Python 3.10.x
```

---

## 依赖包安装（按准确顺序）

### 第一步：升级基础工具

```powershell
C:\Users\<你的用户名>\.conda\envs\py310_tf215\python.exe -m pip install --upgrade pip setuptools wheel
```

### 第二步：安装 TensorFlow 2.15 核心包

**重要**: 必须先安装 TensorFlow 2.15，这是整个环境的基础

```powershell
C:\Users\<你的用户名>\.conda\envs\py310_tf215\python.exe -m pip install tensorflow==2.15.0 tensorflow-estimator==2.15.0
```

**安装的包及版本**:
- `tensorflow==2.15.0`
- `tensorflow-intel==2.15.0` (自动安装)
- `tensorflow-estimator==2.15.0`
- `keras==2.15.0` (自动安装)
- `tensorboard==2.15.2` (自动安装)
- `ml-dtypes==0.2.0` (自动安装，与TF 2.15兼容)
- `numpy==1.26.4` (自动安装)
- `protobuf==4.25.8` (自动安装，但后面需要降级)

### 第三步：修复 Protobuf 版本冲突

**关键步骤**: TensorFlow-datasets 需要 protobuf 3.20.x

```powershell
C:\Users\<你的用户名>\.conda\envs\py310_tf215\python.exe -m pip install "protobuf==3.20.3" --force-reinstall
```

**安装的包及版本**:
- `protobuf==3.20.3` (强制降级)

### 第四步：安装 TensorFlow Datasets（降级版本）

**关键步骤**: 必须使用 4.8.3 版本，4.9.0 有 array_record 导入错误

```powershell
C:\Users\<你的用户名>\.conda\envs\py310_tf215\python.exe -m pip install "tensorflow-datasets==4.8.3"
```

**安装的包及版本**:
- `tensorflow-datasets==4.8.3`
- `array-record==0.4.1` (自动安装)
- `etils==1.13.0` (自动安装)
- `promise==2.3` (自动安装)
- `psutil==7.1.3` (自动安装)
- `tensorflow-metadata==1.17.2` (自动安装)
- `toml==0.10.2` (自动安装)
- `tqdm==4.67.1` (自动安装)

### 第五步：安装 TensorFlow 扩展包

```powershell
C:\Users\<你的用户名>\.conda\envs\py310_tf215\python.exe -m pip install tensorflow-probability==0.23.0 tensorflow-gan==2.1.0
```

**安装的包及版本**:
- `tensorflow-probability==0.23.0`
- `tensorflow-gan==2.1.0`
- `tensorflow-hub==0.16.1` (自动安装)
- `cloudpickle==3.1.2` (自动安装)
- `decorator==5.2.1` (自动安装)
- `dm-tree==0.1.9` (自动安装)

### 第六步：安装其他依赖包

```powershell
C:\Users\<你的用户名>\.conda\envs\py310_tf215\python.exe -m pip install fire scipy Pillow
```

**安装的包及版本**:
- `fire==0.7.1` (命令行参数解析)
- `scipy==1.15.3` (科学计算)
- `Pillow==12.0.0` (图像处理)

---

## 完整依赖包列表（按功能分类）

### 核心框架
```
tensorflow==2.15.0
tensorflow-intel==2.15.0
tensorflow-estimator==2.15.0
keras==2.15.0
```

### TensorFlow 扩展
```
tensorboard==2.15.2
tensorflow-probability==0.23.0
tensorflow-gan==2.1.0
tensorflow-hub==0.16.1
tensorflow-datasets==4.8.3
tensorflow-metadata==1.17.2
tensorflow-io-gcs-filesystem==0.31.0
```

### 数学和科学计算
```
numpy==1.26.4
scipy==1.15.3
ml-dtypes==0.2.0
opt-einsum==3.4.0
```

### 数据处理
```
array-record==0.4.1
dm-tree==0.1.9
h5py==3.15.1
```

### 序列化和协议
```
protobuf==3.20.3
```

### 图像处理
```
Pillow==12.0.0
```

### 命令行和工具
```
fire==0.7.1
click==8.3.1
tqdm==4.67.1
```

### 网络和通信
```
grpcio==1.76.0
requests==2.32.5
urllib3==2.5.0
certifi==2025.11.12
charset-normalizer==3.4.4
idna==3.11
```

### 认证和安全
```
google-auth==2.41.1
google-auth-oauthlib==1.2.3
requests-oauthlib==2.0.0
oauthlib==3.3.1
pyasn1==0.6.1
pyasn1-modules==0.4.2
rsa==4.9.1
cachetools==6.2.2
```

### 实用工具
```
absl-py==2.3.1
six==1.17.0
typing-extensions==4.15.0
wrapt==1.14.2
setuptools==80.9.0
wheel==0.45.1
```

### 文件和路径
```
fsspec==2025.10.0
importlib-resources==6.5.2
zipp==3.23.0
etils==1.13.0
```

### 其他依赖
```
astunparse==1.6.3
flatbuffers==25.9.23
gast==0.6.0
google-pasta==0.2.0
libclang==18.1.1
markdown==3.10
MarkupSafe==3.0.3
packaging==25.0
termcolor==3.2.0
werkzeug==3.1.3
tensorboard-data-server==0.7.2
toml==0.10.2
psutil==7.1.3
promise==2.3
cloudpickle==3.1.2
decorator==5.2.1
einops==0.8.1
colorama==0.4.6
attrs==25.4.0
```

---

## 一键安装脚本

创建文件 `setup_env.bat`:

```batch
@echo off
REM ========================================
REM CIFAR Diffusion Model - 环境配置脚本
REM Python 3.10 + TensorFlow 2.15
REM ========================================

echo ========================================
echo 步骤 1/6: 创建 Python 3.10 环境
echo ========================================
conda create -n py310_tf215 python=3.10 -y
if errorlevel 1 (
    echo 错误: 无法创建 conda 环境
    pause
    exit /b 1
)

echo.
echo ========================================
echo 步骤 2/6: 安装 TensorFlow 2.15 核心包
echo ========================================
C:\Users\%USERNAME%\.conda\envs\py310_tf215\python.exe -m pip install --upgrade pip setuptools wheel
C:\Users\%USERNAME%\.conda\envs\py310_tf215\python.exe -m pip install tensorflow==2.15.0 tensorflow-estimator==2.15.0

echo.
echo ========================================
echo 步骤 3/6: 修复 Protobuf 版本
echo ========================================
C:\Users\%USERNAME%\.conda\envs\py310_tf215\python.exe -m pip install "protobuf==3.20.3" --force-reinstall

echo.
echo ========================================
echo 步骤 4/6: 安装 TensorFlow Datasets
echo ========================================
C:\Users\%USERNAME%\.conda\envs\py310_tf215\python.exe -m pip install "tensorflow-datasets==4.8.3"

echo.
echo ========================================
echo 步骤 5/6: 安装 TensorFlow 扩展包
echo ========================================
C:\Users\%USERNAME%\.conda\envs\py310_tf215\python.exe -m pip install tensorflow-probability==0.23.0 tensorflow-gan==2.1.0

echo.
echo ========================================
echo 步骤 6/6: 安装其他依赖
echo ========================================
C:\Users\%USERNAME%\.conda\envs\py310_tf215\python.exe -m pip install fire scipy Pillow

echo.
echo ========================================
echo 验证安装
echo ========================================
C:\Users\%USERNAME%\.conda\envs\py310_tf215\python.exe -c "import tensorflow as tf; print('TensorFlow版本:', tf.__version__); print('GPU可用:', tf.config.list_physical_devices('GPU'))"

echo.
echo ========================================
echo 安装完成！
echo ========================================
echo.
echo 环境路径: C:\Users\%USERNAME%\.conda\envs\py310_tf215
echo Python版本: 3.10.x
echo TensorFlow版本: 2.15.0
echo.
echo 运行训练命令:
echo C:\Users\%USERNAME%\.conda\envs\py310_tf215\python.exe c:\local_data\code\diffusion\scripts\run_cifar.py train --exp_name cifar_train_1126_bs32_lr1e-4 --total_bs 32
echo.
pause
```

---

## requirements.txt 文件

创建 `requirements.txt`:

```
# 核心框架 - 必须首先安装
tensorflow==2.15.0
tensorflow-estimator==2.15.0

# 关键：必须降级到 3.20.3
protobuf==3.20.3

# 数据集 - 必须使用 4.8.3，不能使用 4.9.0
tensorflow-datasets==4.8.3

# TensorFlow 扩展
tensorflow-probability==0.23.0
tensorflow-gan==2.1.0

# 其他依赖
fire==0.7.1
scipy==1.15.3
Pillow==12.0.0

# 以下包会自动安装，无需显式指定
# tensorflow-intel==2.15.0
# keras==2.15.0
# tensorboard==2.15.2
# ml-dtypes==0.2.0
# numpy==1.26.4
```

**使用方法**:
```powershell
# 不推荐直接使用 requirements.txt，因为顺序很重要
# 请按照上面的步骤分步安装
```

---

## 常见问题和解决方案

### 问题 1: `cannot import name 'array_record_module'`
**原因**: tensorflow-datasets 4.9.0 与 array-record 不兼容
**解决**: 降级到 4.8.3
```powershell
pip install "tensorflow-datasets==4.8.3"
```

### 问题 2: `Descriptors cannot not be created directly`
**原因**: protobuf 版本太高
**解决**: 降级到 3.20.3
```powershell
pip install "protobuf==3.20.3" --force-reinstall
```

### 问题 3: `module 'tensorflow.compat.v1' has no attribute 'estimator'`
**原因**: TensorFlow 2.16+ 不支持 estimator API
**解决**: 必须使用 TensorFlow 2.15.0

### 问题 4: `module 'inspect' has no attribute 'getargspec'`
**原因**: Python 3.12 移除了 `inspect.getargspec`
**解决**: 必须使用 Python 3.10，不能使用 3.12

---

## 运行训练

### 训练命令模板

```powershell
# 基本训练命令
C:\Users\<你的用户名>\.conda\envs\py310_tf215\python.exe c:\local_data\code\diffusion\scripts\run_cifar.py train --exp_name <实验名称> --total_bs <批次大小>

# 示例：
C:\Users\<你的用户名>\.conda\envs\py310_tf215\python.exe c:\local_data\code\diffusion\scripts\run_cifar.py train --exp_name cifar_train_1126_bs32_lr1e-4 --total_bs 32
```

### 自动继续训练（创建 run_training.bat）

```batch
@echo off
echo y| C:\Users\%USERNAME%\.conda\envs\py310_tf215\python.exe c:\local_data\code\diffusion\scripts\run_cifar.py train --exp_name cifar_train_1126_bs32_lr1e-4 --total_bs 32
```

---

## 版本兼容性矩阵

| 组件 | 版本 | 必须/推荐 | 备注 |
|------|------|-----------|------|
| Python | 3.10.x | 必须 | 不能使用 3.11 或 3.12 |
| TensorFlow | 2.15.0 | 必须 | 2.16+ 不支持 estimator |
| protobuf | 3.20.3 | 必须 | 3.20.x，不能是 4.x |
| tensorflow-datasets | 4.8.3 | 必须 | 不能是 4.9.0 |
| tensorflow-estimator | 2.15.0 | 必须 | 必须匹配 TF 版本 |
| numpy | 1.26.4 | 自动 | <2.0 |
| CUDA | 11.8 | 推荐 | 或 12.x |

---

## 验证安装

```powershell
# 验证 Python 版本
C:\Users\<你的用户名>\.conda\envs\py310_tf215\python.exe --version

# 验证 TensorFlow
C:\Users\<你的用户名>\.conda\envs\py310_tf215\python.exe -c "import tensorflow as tf; print('TF版本:', tf.__version__)"

# 验证 GPU 支持
C:\Users\<你的用户名>\.conda\envs\py310_tf215\python.exe -c "import tensorflow as tf; print('GPU可用:', tf.config.list_physical_devices('GPU'))"

# 验证关键包
C:\Users\<你的用户名>\.conda\envs\py310_tf215\python.exe -c "import tensorflow_datasets as tfds; import tensorflow_probability as tfp; import fire; print('所有依赖已安装')"
```

---

## 环境路径

- **Conda 环境**: `C:\Users\<你的用户名>\.conda\envs\py310_tf215\`
- **Python 可执行文件**: `C:\Users\<你的用户名>\.conda\envs\py310_tf215\python.exe`
- **pip**: `C:\Users\<你的用户名>\.conda\envs\py310_tf215\Scripts\pip.exe`
- **训练日志**: `C:\local_data\logs\<日期>\<实验名称>\`

---

## 许可证和引用

本环境配置用于 CIFAR-10 扩散模型训练项目。

---

**最后更新**: 2025-11-27
**文档版本**: 1.0
**适用平台**: Windows 10/11
