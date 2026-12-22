"""稳态绝对特征提取（不依赖事件检测/差分）。

直接从稳态运行段提取绝对特征：
    1. 稳态段检测：RMS分箱 + Otsu阈值 + 最长active段
    2. 稳态功率/导纳特征：i_rms, v_rms, P, Q, pf, S, Y1实部/虚部/幅值
    3. 稳态周期波形：1个工频周期(144点)，用于CNN1D

与差分特征不同，这些特征使用绝对值，能反映负载的功率等级。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from feature_extraction.steady_delta import compute_rms_bins, _otsu_threshold, est_f0

FS = config.FS
F0 = config.F0
PERIOD = config.PERIOD
BIN = config.BIN  # 0.1s 分箱点数

# 稳态功率/导纳特征名
POWER_FEAT_NAMES = [
    'i_rms', 'v_rms', 'p_active', 'q_reactive', 's_apparent', 'pf',
    'y1_real', 'y1_imag', 'y1_mag',
]


def find_steady_segment(i, fs=FS):
    """从切分信号中找到稳态运行段，返回 (start, end) 采样点索引。

    策略：
      1. 0.1s RMS 分箱
      2. Otsu 阈值分割背景/运行态
      3. 找最长 active 段（容忍 3 bin 间隙）
      4. 从 active 段中间取稳态窗
    """
    rms = compute_rms_bins(i, fs)
    if len(rms) < 10:
        return 0, len(i)

    # 中值滤波去毛刺
    pad = np.pad(rms, 2, mode='edge')
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1)
    rms_clean = np.where(rms > med * 4.0 + 0.02, med, rms)

    n = len(rms_clean)

    # Otsu 阈值
    thr = _otsu_threshold(rms_clean)
    bg_min = float(np.min(rms_clean))
    thr_max = bg_min * 2 + 0.03
    thr = min(max(thr, 0.03), thr_max)

    active = rms_clean > thr

    # 找最长连续 active 段（容忍 3 bin = 0.3s 间隙）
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
        # 回退：取信号中间段
        mid = n // 2
        half = min(30, n // 4)
        return max(0, (mid - half) * BIN), min(len(i), (mid + half) * BIN)

    # 从 active 段中间取稳态窗（避开起停暂态）
    # 去掉头尾各 10% 的过渡区
    margin = max(1, best_len // 10)
    seg_start_bin = best_start + margin
    seg_end_bin = best_start + best_len - margin

    start = max(0, seg_start_bin * BIN)
    end = min(len(i), seg_end_bin * BIN)

    return start, end


def extract_steady_waveform(v, i, fs=FS, f0=F0, seg_range=None):
    """提取1个工频周期的稳态电流波形（144点），用于CNN1D输入。

    从稳态段中间取1个周期，归一化到[-1,1]。
    seg_range: 可选 (start, end) 元组，指定稳态段范围。
    """
    if seg_range is not None:
        start, end = seg_range
    else:
        start, end = find_steady_segment(i, fs)
    i_seg = i[start:end]

    if len(i_seg) < PERIOD:
        # 信号太短，补零
        wave = np.zeros(PERIOD)
        wave[:len(i_seg)] = i_seg
        return wave

    # 从中间取1个周期
    mid = len(i_seg) // 2
    # 对齐到周期边界
    idx = mid - (mid % PERIOD)
    if idx + PERIOD > len(i_seg):
        idx = len(i_seg) - PERIOD

    wave = i_seg[idx:idx + PERIOD].astype(np.float64)

    # 归一化：减均值除以最大绝对值
    wave = wave - wave.mean()
    max_abs = np.max(np.abs(wave))
    if max_abs > 1e-12:
        wave = wave / max_abs

    return wave


def extract_power_features(v, i, fs=FS, f0=F0, seg_range=None):
    """从稳态段提取功率和导纳的绝对特征（9维）。

    seg_range: 可选 (start, end) 元组，指定稳态段范围。
    返回 dict:
        i_rms: 稳态电流RMS (A)
        v_rms: 稳态电压RMS (V)
        p_active: 有功功率 (W)
        q_reactive: 无功功率 (var)
        s_apparent: 视在功率 (VA)
        pf: 功率因数
        y1_real: 基波导纳实部
        y1_imag: 基波导纳虚部
        y1_mag: 基波导纳幅值
    """
    if seg_range is not None:
        start, end = seg_range
    else:
        start, end = find_steady_segment(i, fs)
    v_seg = v[start:end].astype(np.float64)
    i_seg = i[start:end].astype(np.float64)

    if len(i_seg) < BIN:
        return {name: 0.0 for name in POWER_FEAT_NAMES}

    # RMS
    i_rms = float(np.sqrt(np.mean(i_seg ** 2)))
    v_rms = float(np.sqrt(np.mean(v_seg ** 2)))

    # 估计工频
    f0_est = est_f0(v_seg[:min(len(v_seg), 30 * fs)], fs)

    # 基波相量（峰值相量）
    nb = np.arange(BIN)
    ref1 = np.exp(-2j * np.pi * f0_est * nb / fs)

    m = len(i_seg) // BIN
    if m == 0:
        return {name: 0.0 for name in POWER_FEAT_NAMES}

    v_seg_r = v_seg[:m * BIN].reshape(m, BIN)
    i_seg_r = i_seg[:m * BIN].reshape(m, BIN)

    v1 = (2.0 / BIN) * (v_seg_r * ref1[None, :]).sum(axis=1)
    i1 = (2.0 / BIN) * (i_seg_r * ref1[None, :]).sum(axis=1)

    v1_med = complex(np.median(v1.real), np.median(v1.imag))
    i1_med = complex(np.median(i1.real), np.median(i1.imag))

    # 复功率 S = 0.5 * V1 * conj(I1)（峰值相量→有效值）
    s = 0.5 * v1_med * np.conj(i1_med)
    p = float(s.real)
    q = float(s.imag)
    s_mag = float(abs(s))
    pf = p / s_mag if s_mag > 1e-10 else 0.0

    # 导纳 Y1 = I1 / V1
    if abs(v1_med) > 1e-10:
        y1 = i1_med / v1_med
        y1_real = float(y1.real)
        y1_imag = float(y1.imag)
        y1_mag = float(abs(y1))
    else:
        y1_real = 0.0
        y1_imag = 0.0
        y1_mag = 0.0

    return {
        'i_rms': i_rms,
        'v_rms': v_rms,
        'p_active': p,
        'q_reactive': q,
        's_apparent': s_mag,
        'pf': pf,
        'y1_real': y1_real,
        'y1_imag': y1_imag,
        'y1_mag': y1_mag,
    }


def extract_all_steady_state():
    """遍历所有切分文件提取稳态绝对特征。

    返回 (features_df, waveforms_dict)。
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

            # 功率/导纳特征
            power_feat = extract_power_features(v, i, FS, F0)

            # 稳态周期波形
            wave = extract_steady_waveform(v, i, FS, F0)
            waveforms[load_name] = wave.reshape(1, -1)

            row = {'load_name': load_name, 'label': label, 'channel': channel}
            row.update(power_feat)
            rows.append(row)
            print(f'  [完成] {load_name} ({filename})')
        except Exception as e:
            print(f'  [错误] {load_name}: {e}')
            row = {'load_name': load_name, 'label': label, 'channel': channel}
            row.update({name: 0.0 for name in POWER_FEAT_NAMES})
            rows.append(row)
            waveforms[load_name] = np.zeros((1, PERIOD))

    import pandas as pd
    cols = ['load_name', 'label', 'channel'] + POWER_FEAT_NAMES
    return pd.DataFrame(rows)[cols], waveforms


if __name__ == '__main__':
    df, waves = extract_all_steady_state()
    out_csv = os.path.join(config.CACHE_DIR, 'steady_state_features.csv')
    out_npz = os.path.join(config.CACHE_DIR, 'steady_waveforms.npz')
    df.to_csv(out_csv, index=False, encoding='utf-8-sig')
    np.savez(out_npz, **waves)
    print(f'\n稳态绝对特征已保存到: {out_csv}')
    print(f'稳态波形已保存到: {out_npz}')
    print(df.to_string())
