"""扩展时域/频域特征（13 维）。

对应硬件资源评估报告中的新增特征：

    时域（5 维）：
        i_dc       去直流前的原始电流均值（直流分量）
        as_ratio   正负半波不对称度 |Irms+ - Irms-| / (Irms+ + Irms-)
        theta_cond 导通角（0~180°，按半个工频周期内 |i| 超阈值的占比折算）
        phi_peak   电流峰值相对电压上升过零点的相位（-180~180°）
        rho_cyc    周期间相关系数（相邻工频周期电流波形 Pearson 相关的均值）

    频域（8 维）：
        hr2/hr4/hr6 偶次谐波含有率（相对基波幅值）
        r_oe        奇偶次谐波能量比
        r_hf        高频段能量比（>=13 次谐波 / >=基波）
        sf          频谱平坦度（几何均值 / 算术均值）
        k_h         谐波衰减斜率（log A_h ~ log h 线性拟合斜率）
        ih          间谐波能量比（非整数次谐波能量占比）

全部特征在事件后的稳态电流/电压段上计算，输入为原始采样（未去直流），
返回值均为 float，异常/退化情况返回 0.0。
"""
import numpy as np

FS_DEFAULT = 7200
F0_DEFAULT = 50.0

WAVEFORM_EXT_NAMES = ['i_dc', 'as_ratio', 'theta_cond', 'phi_peak', 'rho_cyc']
SPECTRAL_EXT_NAMES = ['hr2', 'hr4', 'hr6', 'r_oe', 'r_hf', 'sf', 'k_h', 'ih']
EXT_FEAT_NAMES = WAVEFORM_EXT_NAMES + SPECTRAL_EXT_NAMES

EPS = 1e-12
FFT_N = 512
COND_THR_RATIO = 0.05      # 导通判据：|i| > 5% 周期峰值
FLAT_BAND_HZ = 2000.0      # 频谱平坦度统计上限
IH_BAND_HZ = 1000.0        # 间谐波统计上限
IH_EXCLUDE_BINS = 2        # 谐波峰附近排除的 bin 数


def _safe(v):
    """把 NaN/Inf 归一为 0.0。"""
    v = float(v)
    return v if np.isfinite(v) else 0.0


def _rising_zero_crossings(x, max_n=1):
    """返回信号上升沿过零点的采样索引（相对段首）。"""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return []
    xa = x - np.mean(x)
    sign = np.sign(xa)
    idx = np.where((sign[:-1] <= 0) & (sign[1:] > 0))[0] + 1
    return list(idx[:max_n])


def _cycle_matrix(x, n_cycles, period):
    return x[:n_cycles * period].reshape(n_cycles, period)


def _waveform_features(v, i, fs, f0):
    """时域 5 维特征。"""
    period = int(round(fs / f0))
    n_cyc = min(len(i) // period, len(v) // period)
    if n_cyc < 2:
        return {name: 0.0 for name in WAVEFORM_EXT_NAMES}

    i_dc = _safe(np.mean(i))

    v_c = _cycle_matrix(np.asarray(v, dtype=np.float64), n_cyc, period)
    i_c = _cycle_matrix(np.asarray(i, dtype=np.float64), n_cyc, period)
    i_c = i_c - i_c.mean(axis=1, keepdims=True)

    # 正负半波不对称度（按电压极性划分半波）
    pos = v_c > 0
    as_list = []
    for k in range(n_cyc):
        ip, ineg = i_c[k][pos[k]], i_c[k][~pos[k]]
        if len(ip) < 2 or len(ineg) < 2:
            continue
        rp = float(np.sqrt(np.mean(ip ** 2)))
        rn = float(np.sqrt(np.mean(ineg ** 2)))
        if rp + rn > EPS:
            as_list.append(abs(rp - rn) / (rp + rn))
    as_ratio = _safe(np.mean(as_list)) if as_list else 0.0

    # 导通角：半周期内 |i| 超过峰值的比例折算到 0~180°
    theta_list = []
    half = period // 2
    for k in range(n_cyc):
        cyc = i_c[k]
        peak = float(np.max(np.abs(cyc)))
        if peak < EPS:
            theta_list.append(0.0)
            continue
        for h in range(2):
            seg = cyc[h * half:(h + 1) * half]
            if len(seg) == 0:
                continue
            ratio = float(np.mean(np.abs(seg) > COND_THR_RATIO * peak))
            theta_list.append(np.degrees(ratio * np.pi))
    theta_cond = _safe(np.mean(theta_list)) if theta_list else 0.0

    # 峰值相位：电流峰值相对电压上升过零点的位置（°）
    phi_list = []
    cross = _rising_zero_crossings(np.concatenate([v_c[0], v_c[0]]), max_n=1)
    if cross:
        zc = cross[0] % period
        for k in range(n_cyc):
            cyc = np.roll(i_c[k], -zc)
            if float(np.max(cyc)) <= 0.0:
                continue
            idx = int(np.argmax(cyc))
            phi = 360.0 * idx / period
            if phi > 180.0:
                phi -= 360.0
            phi_list.append(phi)
    phi_peak = _safe(np.mean(phi_list)) if phi_list else 0.0

    # 周期间相关系数
    rho_list = []
    for k in range(1, n_cyc):
        a, b = i_c[k - 1], i_c[k]
        sa, sb = float(np.std(a)), float(np.std(b))
        if sa < EPS or sb < EPS:
            continue
        r = float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb))
        if np.isfinite(r):
            rho_list.append(max(-1.0, min(1.0, r)))
    rho_cyc = _safe(np.mean(rho_list)) if rho_list else 0.0

    return {
        'i_dc': i_dc,
        'as_ratio': as_ratio,
        'theta_cond': theta_cond,
        'phi_peak': phi_peak,
        'rho_cyc': rho_cyc,
    }


def _spectral_features(i, fs, f0):
    """频域 8 维特征（Hann 窗 + 512 点 FFT，0.1s 段）。"""
    x = np.asarray(i, dtype=np.float64)
    if len(x) < 64:
        return {name: 0.0 for name in SPECTRAL_EXT_NAMES}

    x = x[:FFT_N]
    x = x - x.mean()
    win = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * win, FFT_N)) * 2.0 / max(win.sum(), EPS)
    freqs = np.fft.rfftfreq(FFT_N, 1.0 / fs)
    df = fs / FFT_N

    def amp(h):
        k = int(round(h * f0 / df))
        return float(spec[k]) if 0 <= k < len(spec) else 0.0

    a1 = amp(1)
    if a1 < 1e-9:
        a1 = 1e-9

    hr2, hr4, hr6 = amp(2) / a1, amp(4) / a1, amp(6) / a1

    e_odd = sum(amp(h) ** 2 for h in (3, 5, 7, 9, 11))
    e_even = sum(amp(h) ** 2 for h in (2, 4, 6, 8, 10, 12))
    r_oe = _safe(e_odd / (e_even + EPS))

    # 高频段能量比（>=13 次谐波 / >=基波，按功率谱能量）
    base_mask = freqs >= f0
    hf_mask = freqs >= 13 * f0
    p_spec = spec ** 2
    e_base = float(p_spec[base_mask].sum())
    r_hf = _safe(p_spec[hf_mask].sum() / (e_base + EPS))

    # 频谱平坦度
    flat_mask = (freqs >= f0) & (freqs <= FLAT_BAND_HZ)
    band = spec[flat_mask]
    if len(band) > 0:
        sf = _safe(np.exp(np.mean(np.log(band + 1e-12))) /
                   (np.mean(band) + 1e-12))
    else:
        sf = 0.0

    # 谐波衰减斜率
    hs = np.arange(1, 12)
    amps = np.array([amp(h) for h in hs])
    ok = amps > 1e-9
    if np.count_nonzero(ok) >= 3:
        k_h = _safe(np.polyfit(np.log(hs[ok]), np.log(amps[ok]), 1)[0])
    else:
        k_h = 0.0

    # 间谐波能量比
    ih_mask = (freqs >= f0) & (freqs <= IH_BAND_HZ)
    harm_mask = np.zeros_like(ih_mask)
    for h in range(1, int(IH_BAND_HZ / f0) + 1):
        k = int(round(h * f0 / df))
        lo, hi = max(0, k - IH_EXCLUDE_BINS), min(len(freqs), k + IH_EXCLUDE_BINS + 1)
        harm_mask[lo:hi] = True
    e_total = float(p_spec[ih_mask].sum())
    e_inter = float(p_spec[ih_mask & ~harm_mask].sum())
    ih = _safe(e_inter / (e_total + EPS))

    return {
        'hr2': _safe(hr2),
        'hr4': _safe(hr4),
        'hr6': _safe(hr6),
        'r_oe': r_oe,
        'r_hf': r_hf,
        'sf': sf,
        'k_h': k_h,
        'ih': ih,
    }


def extract_extended_features(v, i, fs=FS_DEFAULT, f0=F0_DEFAULT):
    """从一段原始 V/I 采样提取 13 维扩展特征。

    Parameters
    ----------
    v, i : array_like
        电压/电流原始采样（未去直流），长度 >= 2 个工频周期。
    fs : float
        采样率 (Hz)。
    f0 : float
        工频 (Hz)。

    Returns
    -------
    dict
        {特征名: float}，键见 EXT_FEAT_NAMES；数据不足时全部为 0.0。
    """
    v = np.asarray(v, dtype=np.float64)
    i = np.asarray(i, dtype=np.float64)
    period = int(round(fs / f0))
    if len(i) < period * 2 or len(v) < period * 2:
        return {name: 0.0 for name in EXT_FEAT_NAMES}

    feats = _waveform_features(v, i, fs, f0)
    feats.update(_spectral_features(i, fs, f0))
    return feats


if __name__ == '__main__':
    # 自检：合成带直流偏置 + 偶次谐波 + 轻度不对称的电流
    fs, f0 = FS_DEFAULT, 50.0
    t = np.arange(fs, dtype=np.float64) / fs
    v = 311.0 * np.sin(2 * np.pi * f0 * t)
    i = (5.0 * np.sin(2 * np.pi * f0 * t - 0.4)
         + 0.6 * np.sin(2 * np.pi * 2 * f0 * t)
         + 0.4 * np.sin(2 * np.pi * 3 * f0 * t) + 0.3)
    f = extract_extended_features(v, i, fs, f0)
    for name in EXT_FEAT_NAMES:
        print('{:12s} = {:12.6g}'.format(name, f[name]))
