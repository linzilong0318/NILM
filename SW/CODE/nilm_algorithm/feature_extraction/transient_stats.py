"""暂态统计特征提取。

从投切沿附近提取统计特征和归一化波形。

统计特征（~12维）：
    投切后 0.5s 内电流的均值/方差/峰值/峰峰值/偏度/峰度/能量/
    RMS变化率/上升时间(估算)/过冲等

波形特征：
    投切沿前后各取一段，归一化后下采样到 target_len 点，
    用于 1D CNN 输入。
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from feature_extraction.steady_delta import detect_switch_point

FS = config.FS
PERIOD = config.PERIOD
TRANSIENT_PRE = config.TRANSIENT_PRE      # 投切沿前截取 (s)
TRANSIENT_POST = config.TRANSIENT_POST    # 投切沿后截取 (s)
TRANSIENT_DOWNSAMPLE = config.TRANSIENT_DOWNSAMPLE  # 下采样目标点数

STAT_NAMES = [
    't_mean', 't_var', 't_peak', 't_peak2peak',
    't_skew', 't_kurtosis', 't_energy',
    't_rms_rate', 't_rise_time', 't_overshoot',
    't_pre_rms', 't_post_rms',
]


def extract_transient_stats(v, i, fs=6400):
    """提取暂态统计特征。

    自动检测投切点，截取前后窗口计算统计量。
    返回统计特征字典（~12维）。
    """
    edge = detect_switch_point(i, fs)
    n = len(i)

    # 投切后 0.5s 窗口
    post_start = edge
    post_end = min(edge + int(0.5 * fs), n)
    seg_post = i[post_start:post_end].astype(np.float64)

    # 投切前 0.5s 窗口（背景态参考）
    pre_start = max(0, edge - int(0.5 * fs))
    pre_end = edge
    seg_pre = i[pre_start:pre_end].astype(np.float64)

    if len(seg_post) < 2:
        return {name: 0.0 for name in STAT_NAMES}

    # 投切后统计
    mean = float(np.mean(seg_post))
    var = float(np.var(seg_post))
    peak = float(np.max(np.abs(seg_post)))
    peak2peak = float(np.max(seg_post) - np.min(seg_post))

    # 偏度和峰度
    if len(seg_post) > 3 and np.std(seg_post) > 1e-12:
        skew = float(sp_stats.skew(seg_post))
        kurt = float(sp_stats.kurtosis(seg_post))
    else:
        skew = 0.0
        kurt = 0.0

    # 能量
    energy = float(np.sum(seg_post ** 2))

    # RMS 变化率：投切后 RMS / 投切前 RMS
    rms_pre = float(np.sqrt(np.mean(seg_pre ** 2))) if len(seg_pre) > 0 else 1e-12
    rms_post = float(np.sqrt(np.mean(seg_post ** 2)))
    rms_rate = rms_post / max(rms_pre, 1e-12)

    # 上升时间估算：从 10% 到 90% 峰值的时间
    threshold_10 = 0.1 * peak
    threshold_90 = 0.9 * peak
    abs_post = np.abs(seg_post)
    idx_10 = np.argmax(abs_post >= threshold_10) if np.any(abs_post >= threshold_10) else 0
    idx_90 = np.argmax(abs_post >= threshold_90) if np.any(abs_post >= threshold_90) else len(abs_post) - 1
    rise_time = float(idx_90 - idx_10) / fs  # 秒

    # 过冲：投切后最大值相对于稳态值的比例
    # 稳态值用投切后最后 0.1s 的均值近似
    settle_start = max(0, len(seg_post) - int(0.1 * fs))
    steady_val = float(np.mean(np.abs(seg_post[settle_start:]))) if settle_start < len(seg_post) else mean
    if abs(steady_val) > 1e-12:
        overshoot = (peak - steady_val) / abs(steady_val)
    else:
        overshoot = 0.0

    result = {
        't_mean': mean,
        't_var': var,
        't_peak': peak,
        't_peak2peak': peak2peak,
        't_skew': skew,
        't_kurtosis': kurt,
        't_energy': energy,
        't_rms_rate': rms_rate,
        't_rise_time': rise_time,
        't_overshoot': float(overshoot),
        't_pre_rms': rms_pre,
        't_post_rms': rms_post,
    }
    return result


def extract_transient_waveform(v, i, fs=6400, target_len=1024):
    """提取暂态波形（归一化后下采样到 target_len）。

    截取投切沿前后各一段（TRANSIENT_PRE + TRANSIENT_POST），
    归一化后线性插值下采样到 target_len 点。
    返回 1D 数组。
    """
    edge = detect_switch_point(i, fs)
    n = len(i)

    pre_samples = int(TRANSIENT_PRE * fs)
    post_samples = int(TRANSIENT_POST * fs)

    start = max(0, edge - pre_samples)
    end = min(n, edge + post_samples)
    seg = i[start:end].astype(np.float64)

    if len(seg) < 2:
        return np.zeros(target_len)

    # 归一化：减均值除以最大绝对值
    seg = seg - seg.mean()
    max_abs = np.max(np.abs(seg))
    if max_abs > 1e-12:
        seg = seg / max_abs

    # 线性插值下采样到 target_len
    x_old = np.linspace(0, 1, len(seg))
    x_new = np.linspace(0, 1, target_len)
    waveform = np.interp(x_new, x_old, seg)

    return waveform


def extract_all_transient():
    """遍历所有切分文件提取暂态特征。

    返回 (stats_df, waveforms_dict)。
    stats_df: DataFrame，含列: load_name, label, channel, 12个统计特征列。
    waveforms_dict: {load_name: np.ndarray of shape (n_segments, target_len)}
                    每个负载一段暂态波形。
    """
    rows = []
    waveforms = {}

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

            # 统计特征
            stats = extract_transient_stats(v, i, FS)

            # 波形特征
            wave = extract_transient_waveform(v, i, FS, TRANSIENT_DOWNSAMPLE)
            waveforms[load_name] = wave.reshape(1, -1)

            row = {'load_name': load_name, 'label': label, 'channel': channel}
            row.update(stats)
            rows.append(row)
            print(f'  [完成] {load_name} ({filename})')
        except Exception as e:
            print(f'  [错误] {load_name}: {e}')
            row = {'load_name': load_name, 'label': label, 'channel': channel}
            row.update({name: np.nan for name in STAT_NAMES})
            rows.append(row)
            waveforms[load_name] = np.zeros((1, TRANSIENT_DOWNSAMPLE))

    cols = ['load_name', 'label', 'channel'] + STAT_NAMES
    stats_df = pd.DataFrame(rows)[cols]
    return stats_df, waveforms


if __name__ == '__main__':
    stats_df, waveforms = extract_all_transient()
    out_csv = os.path.join(config.CACHE_DIR, 'transient_stats.csv')
    out_npz = os.path.join(config.CACHE_DIR, 'transient_waveforms.npz')
    stats_df.to_csv(out_csv, index=False, encoding='utf-8-sig')
    np.savez(out_npz, **waveforms)
    print(f'\n暂态统计特征已保存到: {out_csv}')
    print(f'暂态波形已保存到: {out_npz}')
    print(stats_df.to_string())
