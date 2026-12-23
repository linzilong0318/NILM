"""稳态差分特征提取（Hart 稳态差分法）。

从单负载切分 npz 文件中自动检测投切点，在投切沿前后取稳态窗，
计算 9 维差分特征：
    ΔIrms, ΔY1实部, ΔY1虚部, ΔY1幅值, ΔP, ΔQ, ΔI3, ΔI5, ΔI7

相量计算与事件检测算法/common.py 一致：
    基波相量 X = (2/BIN) * Σ x * exp(-j*2π*k*f0*n/FS), BIN=640 (0.1s)
    导纳 Y1 = I1/V1
    复功率 S = 0.5 * V1 * conj(I1), P=Re(S), Q=Im(S)
    谐波电流幅值 |I_h| = (2/BIN) * |Σ i * exp(-j*2π*h*f0*n/FS)|
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# ── 常量 ──────────────────────────────────────────────
FS = config.FS
F0_DEFAULT = config.F0
PERIOD = config.PERIOD
BIN = 640                      # 0.1s 分箱点数
SETTLE = config.SETTLE         # 窗距投切沿间距 (s)
WIN_LEN = config.WIN_LEN       # 稳态窗长 (s)
WIN_CANDS = (3.0, 2.0, 1.2, 1.0)  # 窗长梯度收缩，适配短时长负载
HARMONICS = (3, 5, 7)

FEAT_NAMES = ['ΔIrms', 'ΔY1实部', 'ΔY1虚部', 'ΔY1幅值',
              'ΔP', 'ΔQ', 'ΔI3', 'ΔI5', 'ΔI7']


def est_f0(v, fs=FS):
    """由电压谱峰估计工频频率。

    对电压做加窗 FFT，在 48~52 Hz 范围内找谱峰，
    再用对数抛物线插值精确化。
    """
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
    """将电流信号按 0.1s 分箱计算 RMS。

    返回 RMS 数组（每元素为一个 0.1s 窗的 RMS）。
    """
    m = len(i) // BIN
    if m == 0:
        return np.array([])
    i_seg = i[:m * BIN].reshape(m, BIN)
    return np.sqrt((i_seg ** 2).mean(axis=1))


def _otsu_threshold(x, n_bins=256):
    """Otsu 自动阈值：找使类间方差最大的阈值。"""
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


def detect_switch_point(i, fs=FS):
    """自动检测投切点（开启沿），返回开启采样点索引。

    切分数据格式：[前背景余量] + [负载运行] + [后背景余量]。
    策略：
      1. 0.1s RMS 分箱，中值滤波去单点毛刺
      2. 用 Otsu 方法自动找 RMS 的二值化阈值，分割背景和运行态
      3. 找最长连续 active 段，其起点为开启点
      4. 若找不到足够长的 active 段，回退到最大正阶跃
    """
    rms = compute_rms_bins(i, fs)
    if len(rms) < 5:
        return 0

    # 中值滤波去毛刺：替换单点/短尖峰
    pad = np.pad(rms, 2, mode='edge')
    med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1)
    rms_clean = np.where(rms > med * 4.0 + 0.02, med, rms)

    n = len(rms_clean)

    # Otsu 自动阈值
    thr = _otsu_threshold(rms_clean)
    # 阈值保底：至少 0.03A，但不高于 RMS 最小值的 2 倍 + 0.03
    # （低功率负载如 LED 灯运行 RMS ~0.17，Otsu 可能过高）
    bg_min = float(np.min(rms_clean))
    thr_max = bg_min * 2 + 0.03
    thr = min(max(thr, 0.03), thr_max)

    active = rms_clean > thr

    # 找最长的连续 active 段（容忍 3 bin = 0.3s 间隙）
    min_run_bins = 5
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
                cur_len += 1  # 容忍短间隙（仅在实际进入 active 后）
            else:
                if cur_len > best_len:
                    best_start, best_len = cur_start, cur_len
                cur_len = 0
                gap = 0
                cur_start = -1
    if cur_len > best_len:
        best_start, best_len = cur_start, cur_len

    if best_len >= min_run_bins:
        return best_start * BIN

    # 回退：最大正阶跃
    diff = np.diff(rms_clean)
    on_candidate = int(np.argmax(diff)) + 1
    return on_candidate * BIN


def _compute_phasor(x, ref, bin_size=BIN):
    """计算单段信号的基波/谐波相量（峰值相量）。

    X = (2/BIN) * Σ x * exp(-j*2π*h*f0*n/FS)
    ref 为预先计算的 exp(-j*2π*h*f0*n/FS) 参考序列。
    """
    m = len(x) // bin_size
    if m == 0:
        return np.zeros(1, dtype=complex)
    x_seg = x[:m * bin_size].reshape(m, bin_size)
    return (2.0 / bin_size) * (x_seg * ref[None, :]).sum(axis=1)


def _compute_rms_bins_arr(i, fs=FS):
    """分箱 RMS，返回每 bin 的 RMS 值。"""
    return compute_rms_bins(i, fs)


def _find_steady_window(rms_bins, edge_bin, side, settle=SETTLE,
                        win_cands=WIN_CANDS, fs=FS):
    """在投切沿前/后搜索平稳稳态窗。

    窗长按 WIN_CANDS 梯度收缩，首选位置距沿 SETTLE 秒。
    平稳判据：窗内 RMS 的 IQR / 中值 <= 0.15（小电流用绝对阈值）。
    返回 (start_bin, n_bins) 或 None。
    """
    settle_bins = int(settle * fs / BIN)
    n_total = len(rms_bins)
    s_min = 1  # 最少间距 bin 数（缩小以适配短余量数据）

    for win_s in win_cands:
        win_bins = max(int(round(win_s * fs / BIN)), 1)
        if side == 'post':
            lo = edge_bin + s_min
            hi = n_total - win_bins
            center = edge_bin + settle_bins
        else:  # pre
            lo = 0
            hi = edge_bin - s_min - win_bins
            center = edge_bin - settle_bins - win_bins

        if lo > hi:
            continue
        center = min(max(center, lo), hi)

        # 以 0.5s 步进双向搜索
        step_bins = 5  # 0.5s = 5 * 0.1s
        candidates = [center]
        k = 1
        while True:
            up_ok = center + k * step_bins <= hi
            dn_ok = center - k * step_bins >= lo
            if not up_ok and not dn_ok:
                break
            if up_ok:
                candidates.append(center + k * step_bins)
            if dn_ok:
                candidates.append(center - k * step_bins)
            k += 1

        for c in candidates:
            seg = rms_bins[c:c + win_bins]
            if len(seg) < max(int(win_bins * 0.8), 3):
                continue
            med = float(np.median(seg))
            q25, q75 = np.percentile(seg, [25, 75])
            iqr = float(q75 - q25)
            if med >= 0.10:
                stable = iqr <= 0.15 * med
            else:
                stable = iqr <= 0.03
            if stable:
                return c, win_bins
    return None


def extract_steady_delta(v, i, fs=6400, f0=50.0):
    """从一段单负载 V/I 信号提取稳态差分特征。

    自动检测投切点，在沿前后取稳态窗计算差分。
    返回 {特征名: 值} 字典，共 9 维。
    """
    n = len(i)
    # 检测投切点
    edge_sample = detect_switch_point(i, fs)
    edge_bin = edge_sample // BIN

    # 分箱 RMS
    rms_bins = compute_rms_bins(i, fs)
    if len(rms_bins) < 5:
        return {name: 0.0 for name in FEAT_NAMES}

    # 搜索前后稳态窗
    pre_win = _find_steady_window(rms_bins, edge_bin, 'pre', fs=fs)
    post_win = _find_steady_window(rms_bins, edge_bin, 'post', fs=fs)

    if pre_win is None or post_win is None:
        return {name: 0.0 for name in FEAT_NAMES}

    pre_start, pre_nbins = pre_win
    post_start, post_nbins = post_win

    # 转换为采样点索引
    pre_s = pre_start * BIN
    pre_e = (pre_start + pre_nbins) * BIN
    post_s = post_start * BIN
    post_e = (post_start + post_nbins) * BIN

    # 限制在信号范围内
    pre_e = min(pre_e, n)
    post_e = min(post_e, n)
    pre_s = max(pre_s, 0)
    post_s = max(post_s, 0)

    # 估计工频
    f0_est = est_f0(v[:min(n, 30 * fs)], fs)

    # 预计算参考序列
    nb = np.arange(BIN)
    ref1 = np.exp(-2j * np.pi * f0_est * nb / fs)
    refs_harm = {h: np.exp(-2j * np.pi * h * f0_est * nb / fs) for h in HARMONICS}

    # 对 pre / post 段分别计算逐 bin 相量
    def _segment_features(seg_v, seg_i):
        """计算一段信号的逐 bin 特征，返回中值。"""
        m = len(seg_i) // BIN
        if m == 0:
            return None
        v_seg = seg_v[:m * BIN].reshape(m, BIN)
        i_seg = seg_i[:m * BIN].reshape(m, BIN)

        # RMS
        rms = np.sqrt((i_seg ** 2).mean(axis=1))

        # 基波相量
        v1 = (v_seg * ref1[None, :]).sum(axis=1)
        i1 = (i_seg * ref1[None, :]).sum(axis=1)

        # 导纳 Y1 = I1 / V1
        ok = np.abs(v1) > np.median(np.abs(v1)) * 0.3
        y = np.full(m, np.nan + 1j * np.nan, dtype=complex)
        y[ok] = i1[ok] / v1[ok]
        # 插值填充不可用 bin
        if (~ok).any() and ok.any():
            iok = np.where(ok)[0]
            ibad = np.where(~ok)[0]
            y.real[ibad] = np.interp(ibad, iok, y.real[iok])
            y.imag[ibad] = np.interp(ibad, iok, y.imag[iok])

        # 复功率 S = 0.5 * V1 * conj(I1)（峰值相量）
        s = 0.5 * (2.0 / BIN * v1) * np.conj(2.0 / BIN * i1)
        p = s.real
        q = s.imag

        # 谐波电流幅值
        i_harm = {}
        for h in HARMONICS:
            i_harm[h] = np.abs((i_seg * refs_harm[h][None, :]).sum(axis=1)) * (2.0 / BIN)

        return {
            'rms': float(np.nanmedian(rms)),
            'y_real': float(np.nanmedian(y.real)),
            'y_imag': float(np.nanmedian(y.imag)),
            'y_mag': float(np.nanmedian(np.abs(y))),
            'p': float(np.nanmedian(p)),
            'q': float(np.nanmedian(q)),
            'i3': float(np.nanmedian(i_harm[3])),
            'i5': float(np.nanmedian(i_harm[5])),
            'i7': float(np.nanmedian(i_harm[7])),
        }

    pre_f = _segment_features(v[pre_s:pre_e], i[pre_s:pre_e])
    post_f = _segment_features(v[post_s:post_e], i[post_s:post_e])

    if pre_f is None or post_f is None:
        return {name: 0.0 for name in FEAT_NAMES}

    # 差分 = post - pre
    dy_real = post_f['y_real'] - pre_f['y_real']
    dy_imag = post_f['y_imag'] - pre_f['y_imag']
    result = {
        'ΔIrms': post_f['rms'] - pre_f['rms'],
        'ΔY1实部': dy_real,
        'ΔY1虚部': dy_imag,
        'ΔY1幅值': float(np.hypot(dy_real, dy_imag)),
        'ΔP': post_f['p'] - pre_f['p'],
        'ΔQ': post_f['q'] - pre_f['q'],
        'ΔI3': post_f['i3'] - pre_f['i3'],
        'ΔI5': post_f['i5'] - pre_f['i5'],
        'ΔI7': post_f['i7'] - pre_f['i7'],
    }
    return result


def _load_npz(filepath, channel):
    """加载 npz 文件，返回 (v, i) 数组。"""
    z = np.load(filepath)
    v_key = f'MCB{channel}_V'
    i_key = f'MCB{channel}_I'
    v = z[v_key].astype(np.float64)
    i = z[i_key].astype(np.float64)
    z.close()
    return v, i


def extract_all_steady_deltas():
    """遍历所有单负载切分文件，提取稳态差分特征。

    返回 DataFrame，含列: load_name, label, channel, 9个特征列。
    """
    rows = []
    for load_name, (label, filename, channel) in config.LOAD_FILES.items():
        filepath = os.path.join(config.SPLIT_DIR, filename)
        if not os.path.exists(filepath):
            print(f'  [跳过] 文件不存在: {filename}')
            continue
        try:
            v, i = _load_npz(filepath, channel)
            feats = extract_steady_delta(v, i, fs=FS, f0=F0_DEFAULT)
            row = {'load_name': load_name, 'label': label, 'channel': channel}
            row.update(feats)
            rows.append(row)
            print(f'  [完成] {load_name} ({filename})')
        except Exception as e:
            print(f'  [错误] {load_name}: {e}')
            row = {'load_name': load_name, 'label': label, 'channel': channel}
            row.update({name: np.nan for name in FEAT_NAMES})
            rows.append(row)

    cols = ['load_name', 'label', 'channel'] + FEAT_NAMES
    return pd.DataFrame(rows)[cols]


if __name__ == '__main__':
    df = extract_all_steady_deltas()
    out_path = os.path.join(config.CACHE_DIR, 'steady_delta_features.csv')
    df.to_csv(out_path, index=False, encoding='utf-8-sig')
    print(f'\n稳态差分特征已保存到: {out_path}')
    print(df.to_string())
