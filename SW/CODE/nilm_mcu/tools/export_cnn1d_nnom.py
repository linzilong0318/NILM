"""把 5 周期版 CNN1D（nilm_mcu/models/cnn1d.keras）导出为 NNoM per-tensor C 头文件。

运行环境：conda tf2
用法：
    conda run -n tf2 python nilm_mcu/tools/export_cnn1d_nnom.py

输出：
    nilm_mcu/model/weights_cnn1d.h   （NNoM per-tensor，CMSIS-NN 兼容）
"""
import os
import sys

NNOM_ROOT = r'D:\Workspace\PythonSpace\nnom_test\nnom-master'
sys.path.insert(0, NNOM_ROOT)

import numpy as np
from tensorflow import keras
from tensorflow.keras.layers import (Input, Conv1D, BatchNormalization,
                                     MaxPool1D, GlobalAveragePooling1D,
                                     Dense, ReLU, Softmax, Dropout)
from tensorflow.keras.models import Model
from scripts.nnom import generate_model

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
MODEL_DIR = os.path.join(ROOT, 'nilm_mcu', 'models')
OUT_DIR = os.path.join(ROOT, 'nilm_mcu', 'model')
DATA = os.path.join(ROOT, 'nilm_mcu', 'data', 'dataset_5cycle.npz')


def build_cnn1d_nnom():
    """与训练网络逐层等价，仅把激活显式拆成 ReLU 层（NNoM 要求）。"""
    inputs = Input(shape=(128, 1), name='input')
    x = Conv1D(16, kernel_size=8, padding='same')(inputs)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = MaxPool1D(2)(x)
    x = Conv1D(32, kernel_size=4, padding='same')(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = MaxPool1D(2)(x)
    x = Conv1D(64, kernel_size=3, padding='same')(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = GlobalAveragePooling1D()(x)
    x = Dense(64)(x)
    x = ReLU()(x)
    x = Dropout(0.5)(x)
    x = Dense(20)(x)
    outputs = Softmax()(x)
    return Model(inputs=inputs, outputs=outputs, name='cnn1d_nnom')


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    model = keras.models.load_model(os.path.join(MODEL_DIR, 'cnn1d.keras'))

    weight_layers = [l for l in model.layers if len(l.get_weights()) > 0]
    new_model = build_cnn1d_nnom()
    new_weight_layers = [l for l in new_model.layers if len(l.get_weights()) > 0]
    assert len(weight_layers) == len(new_weight_layers), \
        f'权重层数不一致: {len(weight_layers)} vs {len(new_weight_layers)}'
    for src, dst in zip(weight_layers, new_weight_layers):
        dst.set_weights(src.get_weights())
    print(f'权重迁移完成: {len(weight_layers)} 层')

    d = np.load(DATA, allow_pickle=True)
    X, y = d['X_wave'], d['y']
    s = np.load(os.path.join(ROOT, 'nilm_mcu', 'data', 'split_indices.npz'))
    te = s['test']

    # 每类 5 条校准样本
    idx = []
    for c in range(20):
        sel = te[y[te] == c][:5]
        idx.extend(sel.tolist())
    x_calib = X[np.array(idx), :, np.newaxis].astype(np.float32)
    y_calib = y[np.array(idx)]

    pred = new_model.predict(x_calib, verbose=0)
    print(f'校准集 float32 准确率: {(pred.argmax(1) == y_calib).mean():.2%} '
          f'({len(y_calib)} 条)')

    out_path = os.path.join(OUT_DIR, 'weights_cnn1d.h')
    generate_model(new_model, x_calib, per_channel_quant=False,
                   name=out_path, format='hwc', quantize_method='max_min')
    print(f'已生成: {out_path}')


if __name__ == '__main__':
    main()
