# 修复 cuDNN 安装不完整问题

## 当前问题
缺少 `cudnn_ops_train64_8.dll` 文件，导致训练时崩溃。

## 完整的 cuDNN 8.x for CUDA 11.8 安装步骤

### 1. 下载正确的 cuDNN 版本

访问 NVIDIA cuDNN 下载页面：
https://developer.nvidia.com/cudnn

需要注册/登录 NVIDIA Developer 账号。

**下载版本：cuDNN v8.6.0 for CUDA 11.x**（推荐）或 cuDNN v8.9.x for CUDA 11.x

文件名类似：
- `cudnn-windows-x86_64-8.6.0.163_cuda11-archive.zip`
- 或 `cudnn-windows-x86_64-8.9.7.29_cuda11-archive.zip`

### 2. 解压并复制所有文件

解压下载的 zip 文件后，你会看到类似的目录结构：
```
cudnn-windows-x86_64-8.x.x.xx_cuda11-archive/
├── bin/
│   ├── cudnn64_8.dll
│   ├── cudnn_ops_train64_8.dll   ← 缺失的文件
│   ├── cudnn_ops_infer64_8.dll
│   ├── cudnn_cnn_train64_8.dll
│   ├── cudnn_cnn_infer64_8.dll
│   ├── cudnn_adv_train64_8.dll
│   └── cudnn_adv_infer64_8.dll
├── include/
│   └── cudnn.h
│   └── cudnn_*.h
└── lib/
    └── x64/
        └── cudnn.lib
```

### 3. 复制到 CUDA 目录

**重要：以管理员权限运行 PowerShell**，然后执行：

```powershell
# 设置路径（修改为你的实际解压路径）
$cudnnPath = "C:\Downloads\cudnn-windows-x86_64-8.6.0.163_cuda11-archive"
$cudaPath = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"

# 复制 DLL 文件
Copy-Item "$cudnnPath\bin\*.dll" "$cudaPath\bin\" -Force

# 复制头文件
Copy-Item "$cudnnPath\include\*.h" "$cudaPath\include\" -Force

# 复制库文件
Copy-Item "$cudnnPath\lib\x64\*.lib" "$cudaPath\lib\x64\" -Force
```

### 4. 验证安装

```powershell
# 检查所有必需的 DLL 是否存在
Get-ChildItem "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8\bin\cudnn*.dll"
```

应该看到 7 个文件：
- cudnn64_8.dll
- cudnn_ops_train64_8.dll ← 这个必须存在
- cudnn_ops_infer64_8.dll
- cudnn_cnn_train64_8.dll
- cudnn_cnn_infer64_8.dll
- cudnn_adv_train64_8.dll
- cudnn_adv_infer64_8.dll

### 5. 测试

```powershell
cd C:\local_data\code\diffusion
& C:\Users\25040758g\.conda\envs\py310_env\python.exe test_gpu_simple.py
```

应该不再出现 DLL 缺失错误。

### 6. 重新开始训练

```powershell
& C:\Users\25040758g\.conda\envs\py310_env\python.exe scripts/run_cifar.py train --exp_name cifar_cuda11 --total_bs 8
```

## 备选方案：如果你有 CUDA 10.0 的完整 cuDNN

如果你之前的 CUDA 10.0 安装了完整的 cuDNN，可以尝试复制对应的文件：

```powershell
# 从 CUDA 10.0 复制（文件名可能是 cudnn_ops_train64_7.dll）
# 但注意：cuDNN 7.x 和 8.x 不完全兼容，不推荐这种方法
```

## 注意事项

1. **必须使用管理员权限**才能复制文件到 Program Files
2. cuDNN 版本必须是 **8.x for CUDA 11.x**
3. 确保下载的是 Windows x64 版本
4. 所有 7 个 DLL 文件都必须存在
