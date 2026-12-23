"""构建 5 周期（640 点）训练数据集。

流程：
  1. 读取 单负载切分/*.npz，用现有 2s 级稳态检测定位稳态段（仅用于离线切窗）
  2. 在稳态段内按 1 个周期步长滑动 5 周期窗口
  3. 量化到 int16（模拟 MCU 输入），再用 mcu_feature_ref 提取 15 维特征与 128 点 CNN 波形
  4. 每个窗口追加 1 条加噪样本（SNR 30~40dB）
  5. 保存 dataset_5cycle.npz

用法：
    conda run -n tf2 python nilm_mcu/tools/prepare_5cycle_dataset.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, 'nilm_algorithm'))

import mcu_feature_ref as ref
import config

MAX_WIN_PER_LOAD = 240
NOISE_SNR_DB = (30.0, 40.0)

_BIN = 640


def _otsu(x, n_bins=256):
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
    k = int(np.argmax(w0 * w1 * (mu0 - mu1) ** 2))
    return float(centers[k])


def find_steady_segment(i, fs=6400):
    """离线定位稳态段（与 feature_extraction.steady_state 同算法，去掉 pandas 依赖）。"""
    m = len(i) // _BIN
    if m < 10:
        return 0, len(i)
    rms = np.sqrt((i[:m * _BIN].reshape(m, _BIN) ** 2).mean(axis=1))
    pad = np.pad(rms, 2, mode='edge')
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1)
    rms_clean = np.where(rms > med * 4.0 + 0.02, med, rms)
    thr = min(max(_otsu(rms_clean), 0.03), float(np.min(rms_clean)) * 2 + 0.03)
    active = rms_clean > thr

    best_start, best_len = -1, 0
    cur_start, cur_len, gap = -1, 0, 0
    for k in range(m):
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
                cur_start, cur_len, gap = -1, 0, 0
    if cur_len > best_len:
        best_start, best_len = cur_start, cur_len

    if best_len < 5:
        mid = m // 2
        half = min(30, m // 4)
        return max(0, (mid - half) * _BIN), min(len(i), (mid + half) * _BIN)

    margin = max(1, best_len // 10)
    return (max(0, (best_start + margin) * _BIN),
            min(len(i), (best_start + best_len - margin) * _BIN))


def _quantize(x):
    """四舍五入到 int16（模拟 ADC 码值，k=1）。"""
    return np.clip(np.rint(x), -32768, 32767).astype(np.int16)


def _add_noise(x, snr_db, rng):
    p = float(np.mean(x.astype(np.float64) ** 2))
    if p <= 0:
        return x
    noise_p = p / (10.0 ** (snr_db / 10.0))
    return np.rint(x + rng.normal(0.0, np.sqrt(noise_p), len(x))).astype(np.int16)


def main():
    out_dir = os.path.join(ROOT, 'nilm_mcu', 'data')
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(42)

    X_feat, X_wave, Y, loads = [], [], [], []
    FV, FI = [], []

    for load_name, (label, filename, channel) in config.LOAD_FILES.items():
        path = os.path.join(config.SPLIT_DIR, filename)
        if not os.path.exists(path):
            print(f'[跳过] {filename}')
            continue

        z = np.load(path)
        v = z[f'MCB{channel}_V'].astype(np.float64)
        i = z[f'MCB{channel}_I'].astype(np.float64)
        z.close()

        start, end = find_steady_segment(i, config.FS)
        n_win = max(0, (end - start - ref.FRAME_LEN) // ref.PERIOD + 1)
        if n_win <= 0:
            print(f'[跳过] {load_name}: 稳态段过短')
            continue

        stride = max(1, n_win // MAX_WIN_PER_LOAD)
        label_id = config.LABEL2ID[label]
        count = 0

        for k in range(0, n_win, stride):
            s = start + k * ref.PERIOD
            v16 = _quantize(v[s:s + ref.FRAME_LEN])
            i16 = _quantize(i[s:s + ref.FRAME_LEN])

            for aug in (0, 1):
                if aug == 1:
                    snr = rng.uniform(*NOISE_SNR_DB)
                    v16a = _add_noise(v16, snr, rng)
                    i16a = _add_noise(i16, snr, rng)
                else:
                    v16a, i16a = v16, i16

                vf = v16a.astype(np.float64)
                iff = i16a.astype(np.float64)
                X_feat.append(ref.extract_feature_vector(vf, iff))
                X_wave.append(ref.cnn_input(iff))
                Y.append(label_id)
                loads.append(load_name)
                FV.append(v16a)
                FI.append(i16a)
                count += 1

            if count >= MAX_WIN_PER_LOAD * 2:
                break

        print(f'  {load_name:12s} ({label:8s}): {count} 样本')

    X_feat = np.asarray(X_feat, dtype=np.float32)
    X_wave = np.asarray(X_wave, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.int32)
    loads = np.asarray(loads)
    FV = np.asarray(FV, dtype=np.int16)
    FI = np.asarray(FI, dtype=np.int16)

    path = os.path.join(out_dir, 'dataset_5cycle.npz')
    np.savez_compressed(path,
                        X_feat=X_feat, X_wave=X_wave, y=Y, load=loads,
                        frame_v=FV, frame_i=FI,
                        feature_names=np.asarray(ref.FEATURE_NAMES))
    print(f'\n保存: {path}')
    print(f'  样本: {X_feat.shape[0]}, 特征: {X_feat.shape[1]}, 波形: {X_wave.shape[1]}')
    print(f'  类别: {len(np.unique(Y))}')


if __name__ == '__main__':
    main()
