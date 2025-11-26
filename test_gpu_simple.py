import tensorflow as tf
import numpy as np

print("TensorFlow version:", tf.__version__)
print("GPU devices:", tf.config.list_physical_devices('GPU'))

# 简单的GPU计算测试
try:
    with tf.device('/GPU:0'):
        a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        b = tf.constant([[1.0, 1.0], [0.0, 1.0]])
        c = tf.matmul(a, b)
        print("Matrix multiplication result:")
        print(c.numpy())
        print("✓ GPU computation successful!")
        
    # 测试卷积操作（使用cuDNN）
    print("\nTesting cuDNN convolution...")
    with tf.device('/GPU:0'):
        x = tf.random.normal([1, 28, 28, 1])
        conv = tf.nn.conv2d(x, tf.random.normal([3, 3, 1, 32]), strides=1, padding='SAME')
        print("Convolution output shape:", conv.shape)
        print("✓ cuDNN convolution successful!")
        
except Exception as e:
    print("✗ Error:", str(e))
    import traceback
    traceback.print_exc()
