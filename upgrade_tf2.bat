@echo off
REM ========================================
REM 升级到TensorFlow 2.15以支持CUDA 12.3
REM ========================================

echo ========================================
echo 升级TensorFlow到2.15版本
echo 支持CUDA 12.3和cuDNN 8.9.7
echo ========================================
echo.

REM 激活conda环境
call conda activate py37_env
if errorlevel 1 (
    echo 错误: 无法激活py37_env环境
    pause
    exit /b 1
)

echo 当前Python版本:
python --version
echo.

echo ========================================
echo 第1步: 卸载旧版TensorFlow
echo ========================================
pip uninstall -y tensorflow tensorflow-gpu tensorflow-estimator tensorflow-probability tensorflow-gan tensorflow-datasets tensorboard

echo.
echo ========================================
echo 第2步: 升级pip和setuptools
echo ========================================
python -m pip install --upgrade pip setuptools wheel

echo.
echo ========================================
echo 第3步: 安装TensorFlow 2.15和相关库
echo ========================================
pip install tensorflow==2.15.0
pip install tensorflow-estimator==2.15.0
pip install tensorflow-probability==0.23.0
pip install tensorflow-gan==2.1.0
pip install tensorflow-datasets==4.9.0
pip install tensorboard==2.15.0

echo.
echo ========================================
echo 第4步: 安装其他依赖
echo ========================================
pip install numpy scipy Pillow fire tqdm matplotlib
pip install protobuf==3.20.3
pip install grpcio

echo.
echo ========================================
echo 第5步: 验证安装
echo ========================================
python -c "import tensorflow as tf; print('TensorFlow版本:', tf.__version__); print('GPU可用:', tf.config.list_physical_devices('GPU'))"

echo.
echo ========================================
echo 升级完成！
echo ========================================
pause
