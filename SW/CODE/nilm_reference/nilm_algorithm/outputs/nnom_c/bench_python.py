"""Python Keras 推理速度基准测试"""
import time
import numpy as np
import pickle
import tensorflow as tf
from tensorflow.keras.layers import (Input, Conv1D, Conv2D, BatchNormalization,
                                      MaxPool1D, MaxPool2D, GlobalAveragePooling1D,
                                      GlobalAveragePooling2D, Dense, ReLU, Softmax, Dropout)
from tensorflow.keras.models import Model
import os

MODEL_DIR = r'd:\Workspace\PythonSpace\NILM_嘉兴\nilm_algorithm\models\saved\final'
N_RUNS = 200

def build_cnn1d():
    inputs = Input(shape=(128, 1))
    x = Conv1D(16, 8, padding='same')(inputs)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = MaxPool1D(2)(x)
    x = Conv1D(32, 4, padding='same')(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = MaxPool1D(2)(x)
    x = Conv1D(64, 3, padding='same')(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = GlobalAveragePooling1D()(x)
    x = Dense(64)(x)
    x = ReLU()(x)
    x = Dropout(0.5)(x)
    x = Dense(20)(x)
    outputs = Softmax()(x)
    return Model(inputs, outputs)

def build_cnn2d():
    inputs = Input(shape=(128, 128, 1))
    x = Conv2D(16, 3, padding='same')(inputs)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = MaxPool2D(2)(x)
    x = Conv2D(32, 3, padding='same')(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = MaxPool2D(2)(x)
    x = Conv2D(64, 3, padding='same')(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = MaxPool2D(2)(x)
    x = GlobalAveragePooling2D()(x)
    x = Dense(64)(x)
    x = ReLU()(x)
    x = Dropout(0.5)(x)
    x = Dense(20)(x)
    outputs = Softmax()(x)
    return Model(inputs, outputs)

def load_weights(model, pkl_path):
    with open(pkl_path, 'rb') as f:
        wd = pickle.load(f)
    for layer in model.layers:
        if layer.name in wd:
            layer.set_weights(wd[layer.name])

def bench(model, x, name, n_runs):
    # warmup
    model(x[:1])
    start = time.perf_counter()
    for _ in range(n_runs):
        model(x[:1])
    elapsed = time.perf_counter() - start
    per_run_us = elapsed * 1e6 / n_runs
    print(f"=== {name} Keras 推理速度基准 ===")
    print(f"运行次数: {n_runs}")
    print(f"总耗时: {elapsed*1000:.2f} ms")
    print(f"单次推理: {per_run_us:.2f} us ({per_run_us/1000:.4f} ms)")
    print(f"吞吐量: {1e6/per_run_us:.0f} 次/秒")
    print()

print(f"TensorFlow version: {tf.__version__}")
print(f"GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")
print()

# CNN1D
m1 = build_cnn1d()
load_weights(m1, os.path.join(MODEL_DIR, 'cnn1d_nnom_weights.pkl'))
x1 = np.random.randn(1, 128, 1).astype(np.float32)
bench(m1, x1, "CNN1D", N_RUNS)

# CNN2D
m2 = build_cnn2d()
load_weights(m2, os.path.join(MODEL_DIR, 'cnn2d_weights.pkl'))
x2 = np.random.randn(1, 128, 128, 1).astype(np.float32)
bench(m2, x2, "CNN2D", 50)
