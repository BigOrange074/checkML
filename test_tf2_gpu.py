"""
TensorFlow 2.x GPU测试脚本
测试CUDA 12.3 + cuDNN 8.9.7 + RTX 3070配置
"""
import tensorflow as tf
import numpy as np

print("="*60)
print("TensorFlow GPU配置测试")
print("="*60)

# 1. 版本信息
print("\n1. 版本信息:")
print(f"   TensorFlow版本: {tf.__version__}")
print(f"   Python版本: {tf.version.VERSION}")

# 2. GPU检测
print("\n2. GPU设备检测:")
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"   ✅ 检测到 {len(gpus)} 个GPU设备:")
    for i, gpu in enumerate(gpus):
        print(f"      GPU {i}: {gpu.name}")
        # 获取GPU详细信息
        try:
            gpu_details = tf.config.experimental.get_device_details(gpu)
            print(f"         计算能力: {gpu_details.get('compute_capability', 'N/A')}")
            print(f"         设备名: {gpu_details.get('device_name', 'N/A')}")
        except:
            print(f"         无法获取详细信息")
else:
    print("   ❌ 未检测到GPU设备")
    print("   请检查:")
    print("   - CUDA是否正确安装")
    print("   - NVIDIA驱动是否最新")
    print("   - cuDNN是否正确配置")

# 3. 内存配置
print("\n3. GPU内存配置:")
if gpus:
    try:
        # 设置内存增长
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("   ✅ 已启用GPU内存动态增长")
    except RuntimeError as e:
        print(f"   ⚠️ 内存配置警告: {e}")

# 4. CUDA和cuDNN库测试
print("\n4. CUDA/cuDNN库测试:")
try:
    print(f"   CUDA: {tf.test.is_built_with_cuda()}")
    print(f"   GPU支持: {tf.test.is_gpu_available(cuda_only=False)}")
except:
    # TF 2.x中is_gpu_available已弃用
    print(f"   CUDA编译支持: {tf.test.is_built_with_cuda()}")
    print(f"   GPU设备数量: {len(gpus)}")

# 5. 简单矩阵运算测试
print("\n5. GPU计算测试:")
if gpus:
    try:
        with tf.device('/GPU:0'):
            # 测试1: 小矩阵乘法
            a = tf.constant([[1.0, 2.0], [3.0, 4.0]], dtype=tf.float32)
            b = tf.constant([[5.0, 6.0], [7.0, 8.0]], dtype=tf.float32)
            c = tf.matmul(a, b)
            print(f"   ✅ 测试1 - 小矩阵乘法 (2x2): 成功")
            print(f"      结果: {c.numpy().tolist()}")
            
            # 测试2: 中等矩阵乘法（类似训练中的操作）
            a2 = tf.random.normal([1024, 128], dtype=tf.float32)
            b2 = tf.random.normal([128, 256], dtype=tf.float32)
            c2 = tf.matmul(a2, b2)
            print(f"   ✅ 测试2 - 中等矩阵乘法 (1024x128 @ 128x256): 成功")
            print(f"      输出形状: {c2.shape}")
            
            # 测试3: 大型矩阵乘法
            a3 = tf.random.normal([2048, 512], dtype=tf.float32)
            b3 = tf.random.normal([512, 512], dtype=tf.float32)
            c3 = tf.matmul(a3, b3)
            print(f"   ✅ 测试3 - 大型矩阵乘法 (2048x512 @ 512x512): 成功")
            print(f"      输出形状: {c3.shape}")
            
            # 测试4: 卷积操作
            input_img = tf.random.normal([4, 32, 32, 3], dtype=tf.float32)
            conv_layer = tf.keras.layers.Conv2D(64, 3, padding='same')
            output = conv_layer(input_img)
            print(f"   ✅ 测试4 - 卷积操作 (batch=4, 32x32x3 -> 32x32x64): 成功")
            print(f"      输出形状: {output.shape}")
            
    except Exception as e:
        print(f"   ❌ GPU计算失败: {e}")
        import traceback
        traceback.print_exc()
else:
    print("   ⏭️  跳过（无GPU）")

# 6. 性能基准测试
print("\n6. 性能基准测试:")
if gpus:
    import time
    
    # GPU性能测试
    with tf.device('/GPU:0'):
        matrix_size = 4096
        print(f"   测试大矩阵乘法 ({matrix_size}x{matrix_size})...")
        
        # 预热
        a = tf.random.normal([matrix_size, matrix_size], dtype=tf.float32)
        b = tf.random.normal([matrix_size, matrix_size], dtype=tf.float32)
        _ = tf.matmul(a, b)
        
        # 实际测试
        start = time.time()
        for _ in range(10):
            c = tf.matmul(a, b)
        _ = c.numpy()  # 确保计算完成
        gpu_time = (time.time() - start) / 10
        print(f"   GPU平均时间: {gpu_time:.4f} 秒/次")
        print(f"   ✅ GPU性能: {(matrix_size**3 * 2 / gpu_time / 1e9):.2f} GFLOPS")
    
    # CPU性能测试（作为对比）
    with tf.device('/CPU:0'):
        print(f"\n   对比: CPU性能测试...")
        a_cpu = tf.random.normal([1024, 1024], dtype=tf.float32)
        b_cpu = tf.random.normal([1024, 1024], dtype=tf.float32)
        
        start = time.time()
        for _ in range(10):
            c_cpu = tf.matmul(a_cpu, b_cpu)
        _ = c_cpu.numpy()
        cpu_time = (time.time() - start) / 10
        print(f"   CPU平均时间: {cpu_time:.4f} 秒/次")
        
        speedup = cpu_time / gpu_time
        print(f"\n   🚀 GPU加速比: {speedup:.1f}x")

# 7. 总结
print("\n" + "="*60)
print("测试总结:")
print("="*60)
if gpus:
    print("✅ GPU配置正常，可以开始训练！")
    print("\n建议的训练命令:")
    print("python scripts/run_cifar.py train --exp_name cifar_cuda12 --total_bs 16")
else:
    print("❌ GPU配置有问题，请检查:")
    print("   1. CUDA 12.3是否正确安装")
    print("   2. cuDNN 8.9.7是否正确配置")
    print("   3. NVIDIA驱动是否为最新版本")
    print("   4. 环境变量PATH是否包含CUDA bin目录")
print("="*60)
