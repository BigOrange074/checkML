@echo off
REM ========================================
REM 安装TensorFlow 2.16（支持Python 3.12）
REM 支持CUDA 12.3和cuDNN 8.9.7
REM ========================================

echo ========================================
echo 安装TensorFlow 2.16
echo 支持CUDA 12.3, cuDNN 8.9.7, Python 3.12
echo ========================================
echo.

echo 当前Python版本:
python --version
echo.

echo ========================================
echo 第1步: 升级pip
echo ========================================
python -m pip install --upgrade pip setuptools wheel

echo.
echo ========================================
echo 第2步: 安装TensorFlow 2.16
echo ========================================
REM TensorFlow 2.16+ 已内置 estimator，无需单独安装
pip install tensorflow==2.16.2
pip install tensorflow-probability==0.24.0
pip install tensorflow-datasets==4.9.0
REM tensorflow-gan 2.1.0 需要旧版依赖，暂时跳过
pip install tensorboard==2.16.2

echo.
echo ========================================
echo 第3步: 安装其他依赖
echo ========================================
pip install numpy scipy Pillow fire tqdm matplotlib
pip install protobuf==3.20.3
pip install grpcio absl-py

echo.
echo ========================================
echo 第4步: 验证安装
echo ========================================
python -c "import tensorflow as tf; print('TensorFlow版本:', tf.__version__); gpus = tf.config.list_physical_devices('GPU'); print('GPU数量:', len(gpus)); [print('  -', gpu.name) for gpu in gpus]"

echo.
echo ========================================
echo 安装完成！
echo ========================================
echo.
echo 下一步:
echo 1. 运行GPU测试: python test_tf2_gpu.py
echo 2. 开始训练: python scripts/run_cifar.py train --exp_name test --total_bs 16
echo.
pause
