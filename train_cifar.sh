#!/bin/bash
# CIFAR-10 扩散模型训练脚本 - Linux版本
# 使用方法: ./train_cifar.sh

# 设置工作目录
WORK_DIR="/root/ML/MLproject1127"
cd "$WORK_DIR" || exit 1

# 训练参数
EXP_NAME="cifar_train_1126_bs32_lr1e-4"
BATCH_SIZE=32
LEARNING_RATE=1e-4

# 数据集目录 (使用Linux路径)
TFDS_DATA_DIR="${HOME}/tensorflow_datasets"

# 日志目录（TensorBoard事件文件）
LOG_DIR="/root/tf-logs"

# 创建必要的目录
mkdir -p "$TFDS_DATA_DIR"
mkdir -p "$LOG_DIR"

echo "TensorBoard日志将保存到: $LOG_DIR"

echo "=========================================="
echo "CIFAR-10 扩散模型训练"
echo "=========================================="
echo "实验名称: $EXP_NAME"
echo "批次大小: $BATCH_SIZE"
echo "学习率: $LEARNING_RATE"
echo "数据集目录: $TFDS_DATA_DIR"
echo "日志目录: $LOG_DIR"
echo "=========================================="

# 运行训练
python3 scripts/run_cifar.py train \
    --exp_name "$EXP_NAME" \
    --total_bs "$BATCH_SIZE" \
    --lr "$LEARNING_RATE" \
    --tfds_data_dir "$TFDS_DATA_DIR" \
    --log_dir "$LOG_DIR"

echo ""
echo "训练完成或中断"
