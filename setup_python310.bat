@echo off
REM ========================================
REM 创建Python 3.10环境并安装TensorFlow 2.15
REM 支持CUDA 12.3和cuDNN 8.9.7
REM ========================================

echo ========================================
echo 创建新的Python 3.10环境
echo ========================================
echo.

REM 创建新环境
conda create -n py310_tf2 python=3.10 -y
if errorlevel 1 (
    echo 错误: 无法创建conda环境
    pause
    exit /b 1
)

REM 激活新环境
call conda activate py310_tf2
if errorlevel 1 (
    echo 错误: 无法激活py310_tf2环境
    pause
    exit /b 1
)

echo 当前Python版本:
python --version
echo.

echo ========================================
echo 安装TensorFlow 2.15和依赖
echo ========================================

REM 升级pip
python -m pip install --upgrade pip setuptools wheel

REM 安装TensorFlow 2.15（支持CUDA 12.3）
pip install tensorflow==2.15.0
pip install tensorflow-estimator==2.15.0
pip install tensorflow-probability==0.23.0
pip install tensorflow-gan==2.1.0
pip install tensorflow-datasets==4.9.0
pip install tensorboard==2.15.0

REM 安装其他依赖
pip install numpy scipy Pillow fire tqdm matplotlib
pip install protobuf==3.20.3
pip install grpcio absl-py

echo.
echo ========================================
echo 验证TensorFlow安装
echo ========================================
python -c "import tensorflow as tf; print('TensorFlow版本:', tf.__version__); gpus = tf.config.list_physical_devices('GPU'); print('检测到GPU数量:', len(gpus)); [print('  -', gpu.name) for gpu in gpus]"

echo.
echo ========================================
echo 安装完成！
echo ========================================
echo.
echo 下一步:
echo 1. 激活环境: conda activate py310_tf2
echo 2. 运行GPU测试: python test_tf2_gpu.py
echo 3. 开始训练: python scripts/run_cifar.py train --exp_name test --total_bs 16
echo.
pause
