"""使用 nnom 将 CNN1D 和 CNN2D 模型转换为 C 代码。

运行环境：conda tf2 环境 (TF 2.14.1)
用法：
    conda run -n tf2 python convert_to_nnom.py

步骤：
1. 重建等价模型（显式激活函数，nnom 要求）
2. 加载原始模型权重
3. 准备100条校准数据（含20类）
4. 调用 nnom.generate_model 生成 C 头文件
5. 保存推理结果用于对比
"""
import sys
import os

# 添加 nnom 路径
NNOM_ROOT = r'D:\Workspace\PythonSpace\nnom_test\nnom-master'
sys.path.insert(0, NNOM_ROOT)

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import (Input, Conv1D, Conv2D, BatchNormalization,
                                      MaxPool1D, MaxPool2D, GlobalAveragePooling1D,
                                      GlobalAveragePooling2D, Dense, ReLU, Softmax, Dropout)
from tensorflow.keras.models import Model
import pickle

from scripts.nnom import generate_model

# ════════════════════════════════════════════════════════
#  配置（内联，不依赖项目模块）
# ════════════════════════════════════════════════════════

FS = 6400
F0 = 50.0
PERIOD = 128  # 每周期采样点数
BIN = 640     # 0.1s 分箱点数

SPLIT_DIR = r'd:\Workspace\PythonSpace\NILM_嘉兴\单负载切分'
MODEL_DIR = r'd:\Workspace\PythonSpace\NILM_嘉兴\nilm_algorithm\models\saved\final'
OUTPUT_DIR = r'd:\Workspace\PythonSpace\NILM_嘉兴\nilm_algorithm\outputs\nnom_c'

# 从配置文件读取 LOAD_FILES, LABELS, LABEL2ID
import importlib.util
spec = importlib.util.spec_from_file_location("config", r"d:\Workspace\PythonSpace\NILM_嘉兴\nilm_algorithm\config.py")
config_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(config_mod)
LABELS = config_mod.LABELS
LABEL2ID = config_mod.LABEL2ID
LOAD_FILES = config_mod.LOAD_FILES


# ════════════════════════════════════════════════════════
#  信号处理函数（内联，不依赖项目模块）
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


def vi_trajectory_image(v_steady, i_steady, img_size=128):
    if len(v_steady) < 2 or len(i_steady) < 2:
        return np.zeros((img_size, img_size), dtype=np.float32)
    v_abs_max = np.max(np.abs(v_steady))
    i_abs_max = np.max(np.abs(i_steady))
    if v_abs_max < 1e-12:
        v_abs_max = 1.0
    if i_abs_max < 1e-12:
        i_abs_max = 1.0
    v_norm = v_steady / v_abs_max
    i_norm = i_steady / i_abs_max
    bins = np.linspace(-1, 1, img_size + 1)
    hist, _, _ = np.histogram2d(v_norm, i_norm, bins=[bins, bins])
    if hist.max() > 0:
        hist = hist / hist.max()
    return hist.astype(np.float32)


# ════════════════════════════════════════════════════════
#  1. 重建等价模型（显式激活函数）
# ════════════════════════════════════════════════════════

def build_cnn1d_nnom():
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


def build_cnn2d_nnom():
    inputs = Input(shape=(128, 128, 1), name='input')
    x = Conv2D(16, kernel_size=3, padding='same')(inputs)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = MaxPool2D(2)(x)
    x = Conv2D(32, kernel_size=3, padding='same')(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = MaxPool2D(2)(x)
    x = Conv2D(64, kernel_size=3, padding='same')(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = MaxPool2D(2)(x)
    x = GlobalAveragePooling2D()(x)
    x = Dense(64)(x)
    x = ReLU()(x)
    x = Dropout(0.5)(x)
    x = Dense(20)(x)
    outputs = Softmax()(x)
    return Model(inputs=inputs, outputs=outputs, name='cnn2d_nnom')


def transfer_weights_from_pickle(model, pkl_path):
    """从 pickle 文件加载权重到模型。"""
    print(f'  加载权重: {pkl_path}')
    with open(pkl_path, 'rb') as f:
        weights_dict = pickle.load(f)

    transferred = 0
    for layer in model.layers:
        name = layer.name
        # 尝试匹配：新模型的层名可能与旧模型不同
        # 新模型用 build_cnn1d_nnom/build_cnn2d_nnom 构建，层名按顺序生成
        # 旧模型层名在 pickle 中
        if name in weights_dict:
            layer.set_weights(weights_dict[name])
            transferred += 1
            print(f'    {name}: 权重已迁移 ({len(weights_dict[name])} arrays)')

    if transferred == 0:
        # 层名不匹配，按顺序匹配
        print('  层名不匹配，按顺序迁移...')
        old_names = list(weights_dict.keys())
        new_layers_with_w = [l for l in model.layers if len(l.get_weights()) > 0]
        for i, layer in enumerate(new_layers_with_w):
            if i < len(old_names):
                layer.set_weights(weights_dict[old_names[i]])
                transferred += 1
                print(f'    {layer.name} <- {old_names[i]}: 权重已迁移')

    print(f'  共迁移 {transferred} 层权重')


# ════════════════════════════════════════════════════════
#  2. 准备校准数据
# ════════════════════════════════════════════════════════

def prepare_calib_data(n_per_class=5):
    win_n = int(2.0 * FS)
    step_n = int(0.5 * FS)
    x_cnn1d_list = []
    x_cnn2d_list = []
    y_list = []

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
        n_take = min(n_per_class, n_avail)
        if n_take > 0:
            indices = np.linspace(0, n_avail - 1, n_take, dtype=int)
        else:
            indices = [0]

        label_id = LABEL2ID[true_label]

        for idx in indices:
            s = idx * step_n
            e = s + win_n
            if e > len(i_seg):
                s = max(0, len(i_seg) - win_n)
                e = len(i_seg)
            v_win = v_seg[s:e]
            i_win = i_seg[s:e]
            if len(i_win) < win_n:
                continue

            waveform = extract_steady_waveform(v_win, i_win, FS, F0)
            vi_img = vi_trajectory_image(v_win, i_win)

            x_cnn1d_list.append(waveform)
            x_cnn2d_list.append(vi_img)
            y_list.append(label_id)

    x_cnn1d = np.array(x_cnn1d_list, dtype=np.float32)
    x_cnn2d = np.array(x_cnn2d_list, dtype=np.float32)
    y_labels = np.array(y_list, dtype=np.int32)

    x_cnn1d_3d = x_cnn1d[..., np.newaxis]
    x_cnn2d_4d = x_cnn2d[..., np.newaxis]

    return x_cnn1d_3d, x_cnn2d_4d, y_labels, x_cnn1d, x_cnn2d


# ════════════════════════════════════════════════════════
#  3. 保存校准数据为 C 数组
# ════════════════════════════════════════════════════════

def save_calib_as_c(x1d_samples, x2d_samples, y_true, pred1d, pred2d, filepath):
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write('/* 自动生成的校准数据，用于 C 端推理验证 */\n')
        f.write('#ifndef __CALIB_DATA_H__\n')
        f.write('#define __CALIB_DATA_H__\n\n')
        f.write(f'#define CALIB_N_SAMPLES {len(y_true)}\n')
        f.write(f'#define CNN1D_INPUT_LEN 128\n')
        f.write(f'#define CNN2D_INPUT_SIZE 128\n')
        f.write(f'#define NUM_CLASSES 20\n\n')

        for i in range(len(y_true)):
            f.write(f'/* Sample {i}: true_label={y_true[i]}, pred1d={pred1d[i]}, pred2d={pred2d[i]} */\n')

            # CNN1D 输入 (128), 使用 Q7 格式（与 nnom 的 INPUT_OUTPUT_DEC=7 一致）
            f.write(f'static const int8_t calib_cnn1d_input_{i}[128] = {{\n')
            data = x1d_samples[i].flatten()
            # nnom 使用 dec_bits=7, 即 value * 2^7 = value * 128
            data_q = np.round(data * 128).clip(-128, 127).astype(np.int8)
            for j in range(0, len(data_q), 16):
                row = ', '.join(str(int(v)) for v in data_q[j:j+16])
                f.write(f'    {row},\n')
            f.write('};\n\n')

            # CNN2D 输入 (128*128), 使用 Q7 格式（与 nnom 的 INPUT_OUTPUT_DEC=7 一致）
            f.write(f'static const int8_t calib_cnn2d_input_{i}[128*128] = {{\n')
            data2 = x2d_samples[i].flatten()
            # nnom 使用 dec_bits=7, 即 value * 2^7 = value * 128
            data2_q = np.round(data2 * 128).clip(-128, 127).astype(np.int8)
            for j in range(0, len(data2_q), 16):
                row = ', '.join(str(int(v)) for v in data2_q[j:j+16])
                f.write(f'    {row},\n')
            f.write('};\n\n')

        f.write(f'static const int32_t calib_y_true[{len(y_true)}] = {{')
        f.write(', '.join(str(int(v)) for v in y_true))
        f.write('};\n\n')
        f.write(f'static const int32_t calib_pred1d[{len(pred1d)}] = {{')
        f.write(', '.join(str(int(v)) for v in pred1d))
        f.write('};\n\n')
        f.write(f'static const int32_t calib_pred2d[{len(pred2d)}] = {{')
        f.write(', '.join(str(int(v)) for v in pred2d))
        f.write('};\n\n')
        f.write('#endif /* __CALIB_DATA_H__ */\n')


# ════════════════════════════════════════════════════════
#  主流程
# ════════════════════════════════════════════════════════

def main():
    print('=' * 60)
    print('NNoM 模型转换')
    print(f'  TF version: {tf.__version__}')
    print('=' * 60)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 加载原始权重（pickle格式，跨版本兼容）
    print('\n--- 加载原始模型权重 ---')
    cnn1d_pkl = os.path.join(MODEL_DIR, 'cnn1d_nnom_weights.pkl')
    cnn2d_pkl = os.path.join(MODEL_DIR, 'cnn2d_weights.pkl')

    # 重建等价模型并迁移权重
    print('\n--- 重建等价模型（显式激活）---')
    new_cnn1d = build_cnn1d_nnom()
    new_cnn2d = build_cnn2d_nnom()
    transfer_weights_from_pickle(new_cnn1d, cnn1d_pkl)
    transfer_weights_from_pickle(new_cnn2d, cnn2d_pkl)

    # 准备校准数据
    print('\n--- 准备校准数据 ---')
    x1d, x2d, y_labels, x1d_flat, x2d_flat = prepare_calib_data(n_per_class=5)
    print(f'  CNN1D: {x1d.shape}')
    print(f'  CNN2D: {x2d.shape}')
    print(f'  类别数: {len(np.unique(y_labels))}')

    # 验证权重迁移后精度
    print('\n--- 验证权重迁移后精度 ---')
    pred1d = new_cnn1d.predict(x1d, verbose=0)
    pred1d_labels = np.argmax(pred1d, axis=1)
    acc1d = np.mean(pred1d_labels == y_labels)
    print(f'  CNN1D 校准集准确率: {acc1d:.2%}')

    pred2d = new_cnn2d.predict(x2d, verbose=0)
    pred2d_labels = np.argmax(pred2d, axis=1)
    acc2d = np.mean(pred2d_labels == y_labels)
    print(f'  CNN2D 校准集准确率: {acc2d:.2%}')

    # 保存原始推理结果
    np.savez(os.path.join(OUTPUT_DIR, 'reference_predictions.npz'),
             x1d=x1d, x2d=x2d, y_labels=y_labels,
             pred1d=pred1d, pred2d=pred2d,
             pred1d_labels=pred1d_labels, pred2d_labels=pred2d_labels)
    print('  原始推理结果已保存')

    # NNoM 转换
    print('\n--- NNoM 转换 CNN1D ---')
    weights1d_path = os.path.join(OUTPUT_DIR, 'weights_cnn1d.h')
    generate_model(new_cnn1d, x1d, per_channel_quant=True,
                   name=weights1d_path, format='hwc', quantize_method='max_min')
    print(f'  CNN1D C 代码已生成: {weights1d_path}')

    print('\n--- NNoM 转换 CNN2D ---')
    weights2d_path = os.path.join(OUTPUT_DIR, 'weights_cnn2d.h')
    generate_model(new_cnn2d, x2d, per_channel_quant=True,
                   name=weights2d_path, format='hwc', quantize_method='max_min')
    print(f'  CNN2D C 代码已生成: {weights2d_path}')

    # 保存校准数据为 C 数组
    print('\n--- 保存校准数据为 C 数组 ---')
    n_save = min(5, len(x1d_flat))
    save_calib_as_c(x1d_flat[:n_save], x2d_flat[:n_save], y_labels[:n_save],
                    pred1d_labels[:n_save], pred2d_labels[:n_save],
                    os.path.join(OUTPUT_DIR, 'calib_data.h'))

    print('\n' + '=' * 60)
    print('转换完成！')
    print(f'  输出目录: {OUTPUT_DIR}')
    print(f'  文件:')
    print(f'    weights_cnn1d.h  — CNN1D 权重和模型结构')
    print(f'    weights_cnn2d.h  — CNN2D 权重和模型结构')
    print(f'    calib_data.h     — 校准数据（C数组）')
    print(f'    reference_predictions.npz — Python端推理结果')
    print('=' * 60)


if __name__ == '__main__':
    main()
