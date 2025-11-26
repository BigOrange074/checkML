# TensorBoard 使用指南

## 日志路径

训练过程中，TensorBoard 事件文件会保存到：

```
/root/tf-logs/
```

## 启动 TensorBoard

### 方法 1: 基本启动

```bash
tensorboard --logdir=/root/tf-logs --port=6006
```

### 方法 2: 允许外部访问（推荐用于服务器）

```bash
tensorboard --logdir=/root/tf-logs --port=6006 --bind_all
```

### 方法 3: 后台运行

```bash
nohup tensorboard --logdir=/root/tf-logs --port=6006 --bind_all > tensorboard.log 2>&1 &
```

## 访问 TensorBoard

在浏览器中访问：

```
http://<服务器IP>:6006
```

如果是本地：
```
http://localhost:6006
```

## 监控训练指标

TensorBoard 会显示以下信息：

- **SCALARS（标量）**
  - Loss（损失）
  - Learning Rate（学习率）
  - Training Metrics（训练指标）

- **GRAPHS（计算图）**
  - 模型结构可视化

- **DISTRIBUTIONS（分布）**
  - 权重和梯度分布

- **HISTOGRAMS（直方图）**
  - 参数变化历史

## 查看特定实验

如果有多个实验：

```bash
# 查看所有实验
ls -lh /root/tf-logs/

# 只查看特定实验
tensorboard --logdir=/root/tf-logs/cifar_train_1126_bs32_lr1e-4_bs32 --port=6006 --bind_all
```

## 比较多个实验

```bash
# TensorBoard 会自动比较同一目录下的所有实验
tensorboard --logdir=/root/tf-logs --port=6006 --bind_all
```

## 停止 TensorBoard

```bash
# 查找进程
ps aux | grep tensorboard

# 停止进程
kill <PID>

# 或者强制停止所有 tensorboard
pkill -f tensorboard
```

## 清理旧日志（可选）

```bash
# 查看日志大小
du -sh /root/tf-logs/*

# 删除特定实验
rm -rf /root/tf-logs/<实验名称>

# 删除所有日志（谨慎使用）
rm -rf /root/tf-logs/*
```

## 端口被占用的解决方案

如果 6006 端口被占用：

```bash
# 使用其他端口
tensorboard --logdir=/root/tf-logs --port=6007 --bind_all

# 或者释放 6006 端口
lsof -ti:6006 | xargs kill -9
```

## 防火墙配置（如果无法访问）

```bash
# Ubuntu/Debian
sudo ufw allow 6006

# CentOS/RHEL
sudo firewall-cmd --permanent --add-port=6006/tcp
sudo firewall-cmd --reload
```

## 使用 SSH 隧道（安全访问）

如果服务器没有公网 IP 或需要更安全的访问：

```bash
# 在本地机器上运行
ssh -L 6006:localhost:6006 root@<服务器IP>

# 然后在浏览器访问
# http://localhost:6006
```

## 常用命令

```bash
# 启动并在后台运行
tensorboard --logdir=/root/tf-logs --port=6006 --bind_all &

# 查看 TensorBoard 是否运行
ps aux | grep tensorboard

# 实时查看 TensorBoard 日志
tail -f tensorboard.log

# 重启 TensorBoard
pkill -f tensorboard
tensorboard --logdir=/root/tf-logs --port=6006 --bind_all &
```

## 自动启动脚本

创建 `start_tensorboard.sh`：

```bash
#!/bin/bash

LOG_DIR="/root/tf-logs"
PORT=6006

echo "启动 TensorBoard..."
echo "日志目录: $LOG_DIR"
echo "端口: $PORT"

# 停止已运行的 TensorBoard
pkill -f tensorboard

# 等待进程完全停止
sleep 2

# 启动新的 TensorBoard
nohup tensorboard --logdir=$LOG_DIR --port=$PORT --bind_all > tensorboard.log 2>&1 &

echo "TensorBoard 已启动"
echo "访问地址: http://$(hostname -I | awk '{print $1}'):$PORT"
```

使用：
```bash
chmod +x start_tensorboard.sh
./start_tensorboard.sh
```

---

**提示**: TensorBoard 会在训练开始后自动创建事件文件，首次启动可能需要等待几分钟才能看到数据。
