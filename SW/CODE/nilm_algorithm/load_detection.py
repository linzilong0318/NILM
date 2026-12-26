"""负载接入检测模块：基于功率、电流RMS、波形形态判断窗口是否有负载运行。

三重判据：
  1. RMS水平：窗口电流RMS > θ_rms
  2. 功率水平：有功功率 P > θ_p
  3. 波形形态：波形标准差/均值比（区分噪声与正弦信号）

自适应阈值：从信号背景段自动估计噪声水平。
"""
import numpy as np
from config import FS


def estimate_background_rms(i_signal, fs=FS, bg_duration=0.5):
    """从信号开头和结尾各取一段估计背景噪声RMS。

    取前 bg_duration 秒和后 bg_duration 秒的RMS中位数作为背景估计。
    如果信号太短，取前10%和后10%。
    """
    n = len(i_signal)
    n_bg = int(bg_duration * fs)

    if n < n_bg * 4:
        # 信号太短，取前10%和后10%
        n_bg = max(1, n // 10)

    # 前2个工频周期和后2个工频周期的RMS
    bg_rms_list = []
    # 前景段
    for s in range(0, min(n_bg, n), max(1, n_bg // 5)):
        e = min(s + max(1, n_bg // 5), n)
        if e > s:
            seg = i_signal[s:e]
            bg_rms_list.append(np.sqrt(np.mean(seg ** 2)))

    # 后景段
    for s in range(max(0, n - n_bg), n, max(1, n_bg // 5)):
        e = min(s + max(1, n_bg // 5), n)
        if e > s:
            seg = i_signal[s:e]
            bg_rms_list.append(np.sqrt(np.mean(seg ** 2)))

    if not bg_rms_list:
        return 0.05  # 默认值

    bg_rms = float(np.median(bg_rms_list))

    # 下限保护：至少0.02（传感器噪声底噪）
    return max(bg_rms, 0.02)


def compute_window_metrics(v_win, i_win, fs=FS):
    """计算窗口的三项指标：RMS、有功功率、波形形态比。

    返回 dict:
        i_rms: 电流RMS (A)
        p_active: 有功功率 (W)
        waveform_ratio: 波形标准差/均值比（越大越像负载）
    """
    # RMS
    i_rms = float(np.sqrt(np.mean(i_win ** 2)))
    v_rms = float(np.sqrt(np.mean(v_win ** 2)))

    # 有功功率
    p_active = float(np.mean(v_win * i_win))

    # 波形形态比：标准差 / 均值绝对值
    # 背景噪声：波形平坦，σ ≈ μ，比值接近1
    # 负载正弦波：波形有明显峰谷，σ > μ，比值较大
    i_std = float(np.std(i_win))
    i_mean_abs = float(np.mean(np.abs(i_win)))
    if i_mean_abs < 1e-8:
        waveform_ratio = 0.0
    else:
        waveform_ratio = i_std / i_mean_abs

    return {
        'i_rms': i_rms,
        'p_active': p_active,
        'waveform_ratio': waveform_ratio,
        'v_rms': v_rms,
    }


def detect_load_presence(v_win, i_win, bg_rms, fs=FS):
    """判断窗口是否有负载运行。

    自适应阈值：
      θ_rms = max(bg_rms × 3, 0.1)    — RMS至少3倍背景噪声
      θ_p   = bg_rms × 220 × 2         — 功率至少2倍背景噪声功率（220V估算）
      θ_waveform = 1.2                 — 波形形态比阈值

    判定逻辑：
      有负载 = (i_rms > θ_rms) AND (p_active > θ_p)
      其中波形形态比作为辅助验证

    返回:
        is_active: bool — True表示有负载
        metrics: dict — 各项指标
        thresholds: dict — 各项阈值
    """
    metrics = compute_window_metrics(v_win, i_win, fs)

    # 自适应阈值
    theta_rms = max(bg_rms * 3.0, 0.1)
    theta_p = max(bg_rms * 220.0 * 2.0, 5.0)  # 下限5W
    theta_waveform = 1.2

    # 主判据：RMS 和 功率都超过阈值
    rms_active = metrics['i_rms'] > theta_rms
    power_active = metrics['p_active'] > theta_p

    # 辅助判据：波形形态比（噪声的形态比通常接近1，负载波形形态比通常>1.4）
    waveform_active = metrics['waveform_ratio'] > theta_waveform

    # 综合判断：RMS和功率都满足，或RMS和波形都满足
    is_active = (rms_active and power_active) or (rms_active and waveform_active)

    return is_active, metrics, {
        'theta_rms': theta_rms,
        'theta_p': theta_p,
        'theta_waveform': theta_waveform,
        'rms_active': rms_active,
        'power_active': power_active,
        'waveform_active': waveform_active,
    }


def detect_load_presence_batch(v_signal, i_signal, win_s, step_s, fs=FS, bg_duration=0.5):
    """批量检测：对整条信号按窗口逐个判断是否有负载。

    返回:
        results: list of dict, 每个窗口:
            {
                'window_idx': int,
                't_center': float,       # 窗口中心时间(s)
                't_start': float,        # 窗口起始时间(s)
                't_end': float,          # 窗口结束时间(s)
                'is_active': bool,       # 是否有负载
                'i_rms': float,          # 电流RMS
                'p_active': float,       # 有功功率
                'waveform_ratio': float, # 波形形态比
                'theta_rms': float,      # RMS阈值
                'theta_p': float,        # 功率阈值
            }
    """
    bg_rms = estimate_background_rms(i_signal, fs, bg_duration)

    win_n = int(win_s * fs)
    step_n = int(step_s * fs)
    n_total = len(i_signal)
    n_windows = max(0, (n_total - win_n) // step_n + 1)

    results = []
    for w_idx in range(n_windows):
        s = w_idx * step_n
        e = s + win_n
        v_win = v_signal[s:e]
        i_win = i_signal[s:e]

        is_active, metrics, thresholds = detect_load_presence(v_win, i_win, bg_rms, fs)

        results.append({
            'window_idx': w_idx,
            't_center': (s + e) / 2 / fs,
            't_start': s / fs,
            't_end': e / fs,
            'is_active': is_active,
            'i_rms': metrics['i_rms'],
            'p_active': metrics['p_active'],
            'waveform_ratio': metrics['waveform_ratio'],
            'theta_rms': thresholds['theta_rms'],
            'theta_p': thresholds['theta_p'],
        })

    return results, bg_rms
