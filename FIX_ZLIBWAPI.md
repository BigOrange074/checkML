# 修复 zlibwapi.dll 缺失问题

## 问题
运行训练时出现错误：`Could not locate zlibwapi.dll. Please make sure it is in your library path!`
程序在使用 cuDNN 进行卷积操作时崩溃。

## 解决方案

### 方法1：下载 zlibwapi.dll（推荐）

1. 下载 zlib 库：
   - 访问：http://www.winimage.com/zLibDll/zlib123dllx64.zip
   - 或者从 GitHub：https://github.com/horta/zlib.install/raw/master/zlib.install/zlib1.dll

2. 解压后找到 `zlibwapi.dll` 文件

3. 将文件复制到以下任一位置：
   ```
   C:\Windows\System32\
   ```
   或者
   ```
   C:\Users\25040758g\.conda\envs\py310_env\Library\bin\
   ```
   或者
   ```
   C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin\
   ```

### 方法2：使用 conda 安装（更简单）

在 PowerShell 中运行：
```powershell
conda activate py310_env
conda install -c conda-forge zlib
```

### 方法3：从其他 CUDA 版本复制

如果你之前安装过其他版本的 CUDA，可以从旧版本的 bin 目录复制 zlibwapi.dll：
```
从: C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v10.x\bin\zlibwapi.dll
到: C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin\
```

## 验证

安装后运行测试：
```powershell
& C:\Users\25040758g\.conda\envs\py310_env\python.exe test_gpu_simple.py
```

应该看到：
```
✓ GPU computation successful!
✓ cuDNN convolution successful!
```

## 然后重新训练

```powershell
& C:\Users\25040758g\.conda\envs\py310_env\python.exe scripts/run_cifar.py train --exp_name cifar_cuda11 --total_bs 8
```
