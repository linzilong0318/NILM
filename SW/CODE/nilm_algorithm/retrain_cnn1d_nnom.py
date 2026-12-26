"""重新训练 CNN1D 模型，使用 Conv->BN->ReLU 结构（nnom 兼容）。

运行环境：conda tf2 (TF 2.14.1) 或主环境 (TF 2.22)
用法：
    conda run -n tf2 python retrain_cnn1d_nnom.py
    或
    python retrain_cnn1d_nnom.py
"""
import os
import sys
import pickle
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import (Input, Conv1D, BatchNormalization,
                                      MaxPool1D, GlobalAveragePooling1D,
                                      Dense, ReLU, Softmax, Dropout)
from tensorflow.keras.models import Model
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight

# ════════════════════════════════════════════════════════
# 配置
# ════════════════════════════════════════════════════════
FS = 6400
F0 = 50.0
PERIOD = 128
BIN = 640
RANDOM_STATE = 42

SPLIT_DIR = r'd:\Workspace\PythonSpace\NILM_嘉兴\单负载切分'
MODEL_DIR = r'd:\Workspace\PythonSpace\NILM_嘉兴\nilm_algorithm\models\saved\final'

# 从配置文件读取
import importlib.util
spec = importlib.util.spec_from_file_location("config", r"d:\Workspace\PythonSpace\NILM_嘉兴\nilm_algorithm\config.py")
config_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config_mod)
LABELS = config_mod.LABELS
LABEL2ID = config_mod.LABEL2ID
LOAD_FILES = config_mod.LOAD_FILES

# ════════════════════════════════════════════════════════
# 信号处理（内联）
# ════════════════════════════════════════════════════════

def est_f0(v, fs=FS):
    n = len(v)
    x = (v - v.mean()) * np.hanning(n)
    N = 1 << int(np.ceil(np.log2(n * 8)))
    X = np.abs(np.fft.rfft(x, N))
    f = np.fft.rfftfreq(N, 1 / fs)
    band = np.where((f > 48) & (f < 52))[0]
    k = band[np.argmax(X[band])]
    y0, y1, y2 = np.log(X[k - 1]), np.log(X[k]), np.log(X[k + 1])
    denom = (y0 - 2 * y1 + y2)
    d = 0.5 * (y0 - y2) / denom if denom != 0 else 0.0
    return float(f[k] + d * (f[1] - f[0]))


def compute_rms_bins(i, fs=FS):
    m = len(i) // BIN
    if m == 0:
        return np.array([])
    i_seg = i[:m * BIN].reshape(m, BIN)
    return np.sqrt((i_seg ** 2).mean(axis=1))


def _otsu_threshold(x, n_bins=256):
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-9:
        return lo
    hist, edges = np.histogram(x, bins=n_bins, range=(lo, hi))
    hist = hist.astype(float)
    total = hist.sum()
    if total == 0:
        return lo
    centers = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(hist)
    w1 = total - w0
    mu0 = np.cumsum(hist * centers) / np.maximum(w0, 1e-12)
    mu1 = (np.sum(hist * centers) - np.cumsum(hist * centers)) / np.maximum(w1, 1e-12)
    between_var = w0 * w1 * (mu0 - mu1) ** 2
    k = int(np.argmax(between_var))
    return float(centers[k])


def find_steady_segment(i, fs=FS):
    rms = compute_rms_bins(i, fs)
    if len(rms) < 10:
        return 0, len(i)
    pad = np.pad(rms, 2, mode='edge')
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1)
    rms_clean = np.where(rms > med * 4.0 + 0.02, med, rms)
    n = len(rms_clean)
    thr = _otsu_threshold(rms_clean)
    bg_min = float(np.min(rms_clean))
    thr_max = bg_min * 2 + 0.03
    thr = min(max(thr, 0.03), thr_max)
    active = rms_clean > thr
    best_start, best_len = -1, 0
    cur_start, cur_len, gap = -1, 0, 0
    for k in range(n):
        if active[k]:
            if cur_len == 0:
                cur_start = k
            cur_len += 1
            gap = 0
        else:
            gap += 1
            if gap <= 3 and cur_len > 0:
                cur_len += 1
            else:
                if cur_len > best_len:
                    best_start, best_len = cur_start, cur_len
                cur_len = 0
                gap = 0
                cur_start = -1
    if cur_len > best_len:
        best_start, best_len = cur_start, cur_len
    if best_len < 5:
        mid = n // 2
        half = min(30, n // 4)
        return max(0, (mid - half) * BIN), min(len(i), (mid + half) * BIN)
    margin = max(1, best_len // 10)
    seg_start_bin = best_start + margin
    seg_end_bin = best_start + best_len - margin
    start = max(0, seg_start_bin * BIN)
    end = min(len(i), seg_end_bin * BIN)
    return start, end


def extract_steady_waveform(v, i, fs=FS, f0=F0):
    start, end = find_steady_segment(i, fs)
    i_seg = i[start:end]
    if len(i_seg) < PERIOD:
        wave = np.zeros(PERIOD)
        wave[:len(i_seg)] = i_seg
        return wave.astype(np.float32)
    mid = len(i_seg) // 2
    idx = mid - (mid % PERIOD)
    if idx + PERIOD > len(i_seg):
        idx = len(i_seg) - PERIOD
    wave = i_seg[idx:idx + PERIOD].astype(np.float64)
    wave = wave - wave.mean()
    max_abs = np.max(np.abs(wave))
    if max_abs > 1e-12:
        wave = wave / max_abs
    return wave.astype(np.float32)


def _extract_one_period(i_seg, fs=FS, f0=F0):
    period = int(round(fs / f0))
    if len(i_seg) < period:
        wave = np.zeros(period)
        wave[:len(i_seg)] = i_seg
        seg = wave
    else:
        mid = len(i_seg) // 2
        idx = mid - (mid % period)
        if idx + period > len(i_seg):
            idx = len(i_seg) - period
        seg = i_seg[idx:idx + period]
    wave = seg.astype(np.float64).copy()
    wave = wave - wave.mean()
    max_abs = np.max(np.abs(wave))
    if max_abs > 1e-12:
        wave = wave / max_abs
    return wave


# ════════════════════════════════════════════════════════
# 构建nnom兼容的CNN1D模型 (Conv->BN->ReLU)
# ════════════════════════════════════════════════════════

def build_cnn1d_nnom():
    """nnom 兼容的 CNN1D: Conv->BN->ReLU 顺序"""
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


# ════════════════════════════════════════════════════════
# 数据准备（与 train.py 一致）
# ════════════════════════════════════════════════════════

def prepare_data():
    """准备训练数据，与 train.py 逻辑一致。"""
    win_n = int(2.0 * FS)
    step_n = int(0.5 * FS)

    all_waveforms = []
    all_labels = []
    all_load_names = []

    for load_name, (true_label, filename, channel) in LOAD_FILES.items():
        filepath = os.path.join(SPLIT_DIR, filename)
        if not os.path.exists(filepath):
            print(f'  [跳过] {filename}')
            continue

        z = np.load(filepath)
        v = z[f'MCB{channel}_V'].astype(np.float64)
        i = z[f'MCB{channel}_I'].astype(np.float64)
        z.close()

        start, end = find_steady_segment(i, FS)
        v_seg = v[start:end]
        i_seg = i[start:end]

        n_avail = max(0, (len(i_seg) - win_n) // step_n + 1)
        label_id = LABEL2ID[true_label]

        for idx in range(n_avail):
            s = idx * step_n
            e = s + win_n
            if e > len(i_seg):
                continue
            i_win = i_seg[s:e]

            # 原始波形
            wave = _extract_one_period(i_win, FS, F0)
            all_waveforms.append(wave)
            all_labels.append(label_id)
            all_load_names.append(load_name)

            # 轻量增强：加噪1次 + 相位扰动2次
            noise = np.random.randn(PERIOD).astype(np.float32) * 0.01
            all_waveforms.append(np.clip(wave + noise, -1, 1).astype(np.float32))
            all_labels.append(label_id)
            all_load_names.append(load_name)

            for shift in [3, -3]:
                shifted = np.roll(wave, shift).astype(np.float32)
                all_waveforms.append(shifted)
                all_labels.append(label_id)
                all_load_names.append(load_name)

    X = np.array(all_waveforms, dtype=np.float32)
    y = np.array(all_labels, dtype=np.int32)
    load_names = np.array(all_load_names)

    print(f'  总样本数: {len(y)}')
    print(f'  类别分布: {np.bincount(y)}')

    # 70/15/15 划分
    indices = np.arange(len(y))
    train_val_idx, test_idx = train_test_split(
        indices, test_size=0.15, random_state=RANDOM_STATE, stratify=load_names)
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=0.15/0.85, random_state=RANDOM_STATE,
        stratify=load_names[train_val_idx])

    X_train = X[train_idx][..., np.newaxis]
    X_val = X[val_idx][..., np.newaxis]
    X_test = X[test_idx][..., np.newaxis]
    y_train = y[train_idx]
    y_val = y[val_idx]
    y_test = y[test_idx]

    return X_train, y_train, X_val, y_val, X_test, y_test


# ════════════════════════════════════════════════════════
# 主流程
# ════════════════════════════════════════════════════════

def main():
    print('=' * 60)
    print('重新训练 CNN1D (Conv->BN->ReLU 结构)')
    print(f'  TF version: {tf.__version__}')
    print('=' * 60)

    tf.random.set_seed(42)
    np.random.seed(42)

    # 准备数据
    print('\n--- 准备训练数据 ---')
    X_train, y_train, X_val, y_val, X_test, y_test = prepare_data()
    print(f'  训练集: {X_train.shape}, 验证集: {X_val.shape}, 测试集: {X_test.shape}')

    # 构建模型
    print('\n--- 构建模型 ---')
    model = build_cnn1d_nnom()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=5e-4),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )
    model.summary()

    # 训练
    print('\n--- 训练 ---')
    sample_weight = compute_sample_weight('balanced', y_train)
    callbacks = [
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', patience=3, factor=0.5, min_lr=1e-6, verbose=1),
        keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
    ]

    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        sample_weight=sample_weight,
        batch_size=32,
        epochs=30,
        callbacks=callbacks,
        verbose=2,
    )

    # 评估
    print('\n--- 测试集评估 ---')
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f'  测试集准确率: {test_acc:.2%}')

    # 保存权重为 pickle（跨版本兼容）
    weights_dict = {}
    for layer in model.layers:
        w = layer.get_weights()
        if len(w) > 0:
            weights_dict[layer.name] = w

    pkl_path = os.path.join(MODEL_DIR, 'cnn1d_nnom_weights.pkl')
    with open(pkl_path, 'wb') as f:
        pickle.dump(weights_dict, f)
    print(f'\n  权重已保存: {pkl_path}')
    print(f'  层名: {list(weights_dict.keys())}')

    print('\n' + '=' * 60)
    print('CNN1D 重新训练完成！')
    print('=' * 60)


if __name__ == '__main__':
    main()
