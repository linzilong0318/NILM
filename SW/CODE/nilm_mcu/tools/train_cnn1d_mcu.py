"""训练 MCU 版 CNN1D（5 周期窗口的中间周期，128 点归一化波形）。

运行环境：conda tf2（TensorFlow 2.14.1）
用法：
    conda run -n tf2 python nilm_mcu/tools/train_cnn1d_mcu.py

网络结构与 convert_to_nnom_per_tensor.py 中 build_cnn1d_nnom 完全一致：
    Conv1D(16,8,same,relu)->BN->MaxPool(2)
    Conv1D(32,4,same,relu)->BN->MaxPool(2)
    Conv1D(64,3,same,relu)->BN->GlobalAvgPool
    Dense(64,relu)->Dropout(0.5)->Dense(20,softmax)

输出：nilm_mcu/models/cnn1d.keras、cnn1d_metrics.json
"""
import json
import os
import sys

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import accuracy_score, f1_score
from sklearn.utils.class_weight import compute_class_weight

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, 'nilm_mcu', 'data', 'dataset_5cycle.npz')
SPLIT = os.path.join(ROOT, 'nilm_mcu', 'data', 'split_indices.npz')
MODEL_DIR = os.path.join(ROOT, 'nilm_mcu', 'models')

tf.random.set_seed(42)


def build_cnn1d(input_len=128, num_classes=20):
    inp = keras.Input(shape=(input_len, 1))
    x = layers.Conv1D(16, 8, activation='relu', padding='same')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool1D(2)(x)

    x = layers.Conv1D(32, 4, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPool1D(2)(x)

    x = layers.Conv1D(64, 3, activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    out = layers.Dense(num_classes, activation='softmax')(x)
    return keras.Model(inp, out)


def main():
    d = np.load(DATA, allow_pickle=True)
    X, y = d['X_wave'].astype(np.float32), d['y']
    s = np.load(SPLIT)
    tr, va, te = s['train'], s['val'], s['test']

    X = X[..., np.newaxis]
    y = y.astype(np.int32)

    os.makedirs(MODEL_DIR, exist_ok=True)
    model = build_cnn1d()
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

    cw = compute_class_weight('balanced', classes=np.arange(20), y=y[tr])
    class_weight = {i: float(w) for i, w in enumerate(cw)}

    callbacks = [
        keras.callbacks.ReduceLROnPlateau(monitor='val_loss', patience=3, factor=0.5,
                                          min_lr=1e-6, verbose=0),
        keras.callbacks.EarlyStopping(monitor='val_loss', patience=6,
                                      restore_best_weights=True, verbose=0),
    ]
    model.fit(X[tr], y[tr], validation_data=(X[va], y[va]),
              batch_size=128, epochs=60, class_weight=class_weight,
              callbacks=callbacks, verbose=2)

    proba_va = model.predict(X[va], verbose=0)
    proba_te = model.predict(X[te], verbose=0)
    acc_va = accuracy_score(y[va], proba_va.argmax(1))
    acc_te = accuracy_score(y[te], proba_te.argmax(1))
    f1_te = f1_score(y[te], proba_te.argmax(1), average='macro', zero_division=0)
    print(f'CNN1D 验证准确率: {acc_va:.4f}')
    print(f'CNN1D 测试准确率: {acc_te:.4f}  F1(macro): {f1_te:.4f}')

    path = os.path.join(MODEL_DIR, 'cnn1d.keras')
    model.save(path)
    with open(os.path.join(MODEL_DIR, 'cnn1d_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(acc_val=float(acc_va), acc_test=float(acc_te),
                       f1_test=float(f1_te),
                       params=int(model.count_params())), f, indent=2)
    print(f'保存: {path}')


if __name__ == '__main__':
    main()
