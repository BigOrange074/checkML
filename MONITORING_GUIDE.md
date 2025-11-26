# 训练监控指南

## 📊 当前实现的监控指标

### 1. ✅ 训练损失（TensorBoard）

已实现以下指标，可在 TensorBoard 中查看：

#### 基础损失指标
- **`train/loss`** - 总体训练损失（平均）
- **`train/loss_std`** - 损失的标准差（衡量batch内的方差）

#### 优化状态
- **`train/lr`** - 当前学习率（包含warmup）
- **`train/gnorm`** - 梯度范数（监控梯度爆炸/消失）
- **`train/pnorm`** - 参数RMS（监控参数规模）

#### 扩散模型特定指标
- **`train/mean_timestep`** - 平均采样的时间步（应该在500左右，因为是均匀采样）

### 2. 📈 如何查看 TensorBoard

```powershell
# 启动 TensorBoard（如果还没运行）
& C:\Users\25040758g\.conda\envs\py310_env\python.exe -m tensorboard.main --logdir=C:\local_data\logs\2025-11-26 --port=6006

# 在浏览器打开
http://localhost:6006/
```

**查看指标：**
1. 点击 **SCALARS** 标签
2. 在左侧选择运行（实验名称）
3. 可以看到所有指标的时间序列图表

**提示：**
- 点击右上角的刷新按钮更新数据
- 使用平滑滑块（Smoothing）减少噪声
- 可以对比多个实验运行

---

## 🎨 额外的监控工具

### 3. 生成样本图像

定期生成样本图像来可视化训练进度：

```powershell
& C:\Users\25040758g\.conda\envs\py310_env\python.exe monitor_training.py `
  --model_dir "C:\local_data\logs\2025-11-26\cifar_with_all_metrics" `
  --mode samples `
  --num_samples 16
```

**输出：**
- `samples_step{N}_{timestamp}.png` - 样本图像网格
- `samples_step{N}_{timestamp}.npy` - NumPy数组（用于后续分析）

**建议频率：** 每 10K-50K 步生成一次

---

### 4. 按 Timestep 的损失分析

分析不同扩散时间步的损失分布：

```powershell
& C:\Users\25040758g\.conda\envs\py310_env\python.exe monitor_training.py `
  --model_dir "C:\local_data\logs\2025-11-26\cifar_with_all_metrics" `
  --mode loss_analysis `
  --num_batches 10
```

**输出：**
- `loss_by_timestep_step{N}.png` - 损失随timestep变化的曲线

**解读：**
- 早期timestep（接近0）：损失应该较低（容易去噪）
- 后期timestep（接近1000）：损失应该较高（更难去噪）
- 如果某些timestep损失异常高，可能需要调整训练策略

---

### 5. Checkpoint 信息

查看当前模型的详细信息：

```powershell
& C:\Users\25040758g\.conda\envs\py310_env\python.exe monitor_training.py `
  --model_dir "C:\local_data\logs\2025-11-26\cifar_with_all_metrics" `
  --mode info
```

**输出：**
- 当前训练步数
- 总参数量
- Checkpoint中的变量列表

---

## 🎯 待实现的监控指标

### ❌ MSE 损失和 VLB 损失分解

**状态：** 需要修改代码

**原因：** 当前的 `training_losses()` 只返回总损失，需要分别返回 MSE 和 VLB 组件

**实现方法：**
```python
# 在 diffusion_utils_2.py 中修改 training_losses() 返回字典
return {
    'loss': total_loss,
    'mse': mse_component,  # 如果 loss_type='mse'
    'vlb': vlb_component   # 如果 loss_type='kl'
}
```

### ❌ FID 分数（Fréchet Inception Distance）

**状态：** 需要实现评估循环

**原因：** FID 需要：
1. 生成大量样本（通常 50K）
2. 使用 Inception 网络提取特征
3. 计算真实样本和生成样本的统计距离

**实现方法：**
```powershell
# 代码中已有 evaluation 函数，但需要修改
& C:\Users\25040758g\.conda\envs\py310_env\python.exe scripts/run_cifar.py evaluation `
  --model_dir "C:\local_data\logs\2025-11-26\cifar_with_all_metrics"
```

**目标：** FID < 10（好），FID < 5（优秀）

### ❌ Inception Score

**状态：** 代码中有实现（`run_inception`），但需要集成

**目标：** IS > 8.0（好），IS > 9.0（优秀）

### ❌ 采样过程动画

**状态：** 需要实现

**实现方法：**
- 使用 `progressive_samples_fn()` 获取整个去噪过程
- 保存每个中间步骤
- 制作 GIF 或视频

---

## 📅 推荐的监控策略

### 训练早期（0-50K 步）

**重点监控：**
- ✅ `train/loss` - 应该快速下降
- ✅ `train/lr` - 检查 warmup 是否正常
- ✅ `train/gnorm` - 确保梯度稳定

**检查频率：**
- TensorBoard：实时查看
- 样本生成：每 10K 步

### 训练中期（50K-500K 步）

**重点监控：**
- ✅ `train/loss` - 继续下降但速度变慢
- 🎨 **样本质量** - 图像应该越来越清晰
- ⚠️ **过拟合迹象** - 损失标准差过低

**检查频率：**
- 样本生成：每 50K 步
- FID 评估：每 100K 步

### 训练后期（500K+ 步）

**重点监控：**
- 📊 **FID/IS 分数** - 评估最终质量
- 🎨 **样本多样性** - 确保不是记忆训练集
- ✅ `train/loss` - 应该收敛到稳定值

**检查频率：**
- 样本生成：每 50K 步
- 完整评估：每 100K 步

---

## 🚨 常见问题诊断

### 损失不下降
- 检查 `train/lr` 是否太小
- 检查 `train/gnorm` 是否为 0（梯度消失）
- 查看样本是否有任何变化

### 损失突然爆炸
- 检查 `train/gnorm` 是否突然变大
- 检查 `train/lr` 是否太大
- 可能需要降低学习率或增加 gradient clipping

### 样本质量差
- 确保训练足够长（至少 500K 步）
- 检查 `train/loss` 是否收敛
- 运行 FID 评估确认质量
- 查看按 timestep 的损失分布，找出问题区域

### loss_std 过低
- 可能过拟合
- 考虑增加 dropout
- 增加数据增强

---

## 💡 TensorBoard 高级技巧

### 对比多个实验
```powershell
# 指定包含多个实验的目录
tensorboard --logdir=C:\local_data\logs\2025-11-26 --port=6006
```

然后在界面左侧勾选/取消勾选不同的运行。

### 平滑曲线
调整左侧的 **Smoothing** 滑块（建议 0.6-0.9）

### 下载数据
点击图表右下角的下载按钮，可以导出 CSV 数据

### 自定义标量
TensorBoard 会自动按 `/` 分组指标，例如：
- `train/*` - 所有训练指标
- `eval/*` - 所有评估指标

---

## 📝 总结

**当前可用：**
- ✅ 基础训练损失
- ✅ 优化器状态（学习率、梯度范数）
- ✅ 参数统计
- ✅ 样本生成工具
- ✅ Timestep 损失分析

**需要实现：**
- ❌ 损失分解（MSE/VLB）
- ❌ FID 分数自动计算
- ❌ Inception Score 集成
- ❌ 采样过程动画

**优先级：**
1. 先用现有的监控工具（TensorBoard + 样本生成）
2. 训练到 50K-100K 步后，实现 FID 评估
3. 如果需要发论文/演示，再实现采样动画
