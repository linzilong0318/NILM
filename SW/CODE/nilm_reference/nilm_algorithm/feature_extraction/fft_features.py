"""频域谐波特征提取。

从稳态段电流提取谐波特征：
    1. 绝对幅值（h1~h10）：保留实际电流幅值，区分功率等级
    2. 谐波含有率（hr2~hr10）：h_h / h1 归一化比值，区分非线性特性
    3. 谐波相位（phase2~phase10）：相位信息

使用新的稳态段检测（不依赖投切点），从运行段中间取窗。
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from feature_extraction.steady_delta import est_f0
from feature_extraction.steady_state import find_steady_segment

FS = config.FS
F0_DEFAULT = config.F0
PERIOD = config.PERIOD
N_HARMONICS = config.N_HARMONICS

# 保留前10次谐波的绝对幅值 + 含有率 + 相位
N_ABS_HARMONICS = 10  # 绝对幅值取前10次


def extract_fft_features(i_steady, fs=FS, f0=50.0, n_harmonics=N_ABS_HARMONICS):
    """从稳态电流段提取频域特征。

    输出：
        h{h}_abs: 谐波绝对幅值 (h=1~10)，共10维
        hr{h}: 谐波含有率 h_h/h1 (h=2~10)，共9维
        phase{h}: 谐波相位 (h=2~10)，共9维
    总计 28 维

    参数:
        i_steady: 稳态段电流信号 (1D array)
        fs: 采样率
        f0: 工频频率
        n_harmonics: 提取的谐波数（绝对幅值）
    """
    period = int(round(fs / f0))
    n_periods = len(i_steady) // period
    if n_periods < 1:
        result = {}
        for h in range(1, n_harmonics + 1):
            result[f'h{h}_abs'] = 0.0
        for h in range(2, n_harmonics + 1):
            result[f'hr{h}'] = 0.0
            result[f'phase{h}'] = 0.0
        result['phase1'] = 0.0
        return result

    # 取整数个周期
    seg = i_steady[:n_periods * period].astype(np.float64)
    n = len(seg)

    # 去直流
    seg = seg - seg.mean()

    # FFT
    N = 1 << int(np.ceil(np.log2(n)))
    spectrum = np.fft.rfft(seg, N)

    # 找基波索引
    f0_idx = int(round(f0 / (fs / N)))
    if f0_idx < 1:
        f0_idx = 1

    # 基波绝对幅值
    h1_abs = float(np.abs(spectrum[f0_idx]) * 2.0 / n)
    if h1_abs < 1e-12:
        h1_abs = 1e-12

    result = {}
    # 基波相位 (窗口按电压过零对齐后, 可用于谐波相对相位)
    result['phase1'] = float(np.angle(spectrum[f0_idx]))
    # 绝对幅值 h1~h10
    for h in range(1, n_harmonics + 1):
        idx = f0_idx * h
        if idx < len(spectrum):
            mag = float(np.abs(spectrum[idx]) * 2.0 / n)
        else:
            mag = 0.0
        result[f'h{h}_abs'] = mag

    # 谐波含有率和相位 hr2~hr10, phase2~phase10
    for h in range(2, n_harmonics + 1):
        idx = f0_idx * h
        if idx < len(spectrum):
            mag = float(np.abs(spectrum[idx]) * 2.0 / n)
            phase = float(np.angle(spectrum[idx]))
        else:
            mag = 0.0
            phase = 0.0
        result[f'hr{h}'] = mag / h1_abs if h1_abs > 1e-12 else 0.0
        result[f'phase{h}'] = phase

    return result


def extract_steady_segment_for_fft(v, i, fs=FS, f0=F0_DEFAULT, seg_range=None):
    """从完整切分信号中提取稳态段电流（用于FFT）。

    使用新的稳态段检测，不依赖投切点。
    seg_range: 可选 (start, end) 元组。
    """
    if seg_range is not None:
        start, end = seg_range
        return i[start:end]
    start, end = find_steady_segment(i, fs)
    return i[start:end]


def extract_all_fft_features():
    """遍历所有切分文件提取频域特征。

    返回 DataFrame，含列: load_name, label, channel, 谐波特征列。
    """
    rows = []
    feat_cols = [f'h{h}_abs' for h in range(1, N_ABS_HARMONICS + 1)]
    for h in range(2, N_ABS_HARMONICS + 1):
        feat_cols.append(f'hr{h}')
        feat_cols.append(f'phase{h}')

    for load_name, (label, filename, channel) in config.LOAD_FILES.items():
        filepath = os.path.join(config.SPLIT_DIR, filename)
        if not os.path.exists(filepath):
            print(f'  [跳过] 文件不存在: {filename}')
            continue
        try:
            z = np.load(filepath)
            v = z[f'MCB{channel}_V'].astype(np.float64)
            i = z[f'MCB{channel}_I'].astype(np.float64)
            z.close()

            # 估计工频
            f0_est = est_f0(v[:min(len(v), 30 * FS)] if len(v) > 30 * FS else v, FS)

            # 提取稳态段
            i_steady = extract_steady_segment_for_fft(v, i, FS, f0_est)

            # FFT 特征
            feats = extract_fft_features(i_steady, FS, f0_est, N_ABS_HARMONICS)

            row = {'load_name': load_name, 'label': label, 'channel': channel}
            row.update(feats)
            rows.append(row)
            print(f'  [完成] {load_name} ({filename})')
        except Exception as e:
            print(f'  [错误] {load_name}: {e}')
            row = {'load_name': load_name, 'label': label, 'channel': channel}
            row.update({col: 0.0 for col in feat_cols})
            rows.append(row)

    cols = ['load_name', 'label', 'channel'] + feat_cols
    return pd.DataFrame(rows)[cols]


if __name__ == '__main__':
    df = extract_all_fft_features()
    out_path = os.path.join(config.CACHE_DIR, 'fft_features.csv')
    df.to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f'\n频域特征已保存到: {out_path}')
    print(df.shape)
