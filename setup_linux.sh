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
echo "当前 Python 版本: $PYTHON_VERSION"
if [[ "$PYTHON_VERSION" != "3.10" ]]; then
    echo "警告: 推荐使用 Python 3.10"
    read -p "是否继续? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

echo ""
echo "步骤 1/6: 升级 pip"
python3 -m pip install --upgrade pip setuptools wheel

echo ""
echo "步骤 2/6: 安装 TensorFlow 2.15"
python3 -m pip install tensorflow==2.15.0 tensorflow-estimator==2.15.0

echo ""
echo "步骤 3/6: 降级 Protobuf (关键步骤)"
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
echo "验证依赖包"
python3 -c "import tensorflow_datasets as tfds; import tensorflow_probability as tfp; import fire; print('✓ 所有依赖已安装')"

echo ""
echo "=========================================="
echo "安装完成!"
echo "=========================================="
echo ""
echo "下一步操作:"
echo "1. 设置脚本权限: chmod +x train_cifar.sh"
echo "2. 运行训练: ./train_cifar.sh"
echo "3. 或者直接运行: python3 scripts/run_cifar.py train --exp_name cifar_train --total_bs 32"
echo ""
