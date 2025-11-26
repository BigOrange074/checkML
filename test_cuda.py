"""Test CUDA and cuBLAS functionality"""
import tensorflow.compat.v1 as tf
import numpy as np

tf.disable_v2_behavior()

print("TensorFlow version:", tf.__version__)
print("CUDA available:", tf.test.is_built_with_cuda())
print("GPU available:", tf.test.is_gpu_available())

# Test simple matrix multiplication
with tf.Session() as sess:
    # Small matrix multiplication
    a = tf.constant(np.random.randn(100, 128).astype(np.float32))
    b = tf.constant(np.random.randn(128, 256).astype(np.float32))
    c = tf.matmul(a, b)
    
    try:
        result = sess.run(c)
        print("✓ Small matmul test passed. Shape:", result.shape)
    except Exception as e:
        print("✗ Small matmul test failed:", e)
    
    # Medium matrix multiplication (similar to your error)
    a2 = tf.constant(np.random.randn(2048, 128).astype(np.float32))
    b2 = tf.constant(np.random.randn(128, 256).astype(np.float32))
    c2 = tf.matmul(a2, b2)
    
    try:
        result2 = sess.run(c2)
        print("✓ Medium matmul test passed. Shape:", result2.shape)
    except Exception as e:
        print("✗ Medium matmul test FAILED:", e)
        print("\nThis indicates a cuBLAS compatibility issue.")
        print("Possible solutions:")
        print("1. Update GPU drivers")
        print("2. Reinstall CUDA 10.0 and cuDNN 7")
        print("3. Try TensorFlow 1.15 with CUDA 10.1")

print("\nDevice placement:")
from tensorflow.python.client import device_lib
print(device_lib.list_local_devices())
