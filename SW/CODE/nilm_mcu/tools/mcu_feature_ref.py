"""MCU 端特征的 Python 参考实现（与 C 代码逐条对应）。

固定 5 个工频周期（640 点 @ 6400Hz），f0 = 50Hz。
所有特征在这里只定义一次，训练、金标生成、C 自测都使用本文件，
从而保证 Python 与 C 的输入/特征/中间量完全一致。

说明：
  - 与旧版 feature_extraction 的区别：
      1) 不再估计 f0，固定 50Hz（640 点正好 5 整周期，DFT 无泄漏）
      2) 5 周期只有 1 个 0.1s 分箱，不做 Otsu 稳态段检测
      3) V-I 主轴角度使用确定性公式 0.5*atan2(2*cov, var_v - var_i)
      4) 谐波相位特征不参与筛选，未实现
"""
import numpy as np

FS = 6400
F0 = 50.0
PERIOD = 128
CYCLES = 5
FRAME_LEN = PERIOD * CYCLES          # 640
BIN = FRAME_LEN                      # 功率积分的单块长度（原为 640）

# 与 models/saved/final/selected_features.txt 顺序一致（LGBM 输入顺序）
FEATURE_NAMES = [
    'y1_mag', 'q_reactive', 'h3_abs', 'v_rms', 'vi_eccentricity',
    'h2_abs', 'hr9', 'h5_abs', 'hr3', 'h9_abs',
    'vi_major_axis_angle', 'vi_symmetry_y', 'vi_aspect_ratio', 'h7_abs', 'hr5',
]
N_FEATURES = len(FEATURE_NAMES)

# V-I 轨迹直方图分辨率
VI_BINS = 128

# 帧内检测门限（与 C 端 nilm_config.h 保持一致）
TH_I_RMS = 0.1          # A，低于此值判无负载
TH_P_ACTIVE = 5.0       # W
TH_WAVEFORM = 1.2       # std / mean(|i|)
TH_CYCLE_DEV = 0.25     # 周期间 RMS 相对偏差，超过判为投切暂态

_T = np.arange(PERIOD)
_COS = np.cos(2.0 * np.pi * _T / PERIOD)
_SIN = np.sin(2.0 * np.pi * _T / PERIOD)


def _dft(v, h):
    """单频点 DFT：sum_n v[n] * exp(-j*2*pi*h*n/128)，返回 (实部, 虚部)。"""
    idx = (h * np.arange(len(v))) % PERIOD
    re = float(np.sum(v * _COS[idx]))
    im = -float(np.sum(v * _SIN[idx]))
    return re, im


def _power_features(v, i):
    """基波相量法功率/导纳特征（对应 C: signal_proc_power）。"""
    v1r, v1i = _dft(v, 1)
    i1r, i1i = _dft(i, 1)
    scale = 2.0 / FRAME_LEN
    v1r *= scale
    v1i *= scale
    i1r *= scale
    i1i *= scale

    # S = 0.5 * V1 * conj(I1)
    p = 0.5 * (v1r * i1r + v1i * i1i)
    q = 0.5 * (v1i * i1r - v1r * i1i)
    s = float(np.hypot(p, q))

    v1_abs = float(np.hypot(v1r, v1i))
    i1_abs = float(np.hypot(i1r, i1i))
    y1_mag = i1_abs / v1_abs if v1_abs > 1e-10 else 0.0

    v_rms = float(np.sqrt(np.mean(v * v)))
    i_rms = float(np.sqrt(np.mean(i * i)))

    return {
        'i_rms': i_rms,
        'v_rms': v_rms,
        'p_active': p,
        'q_reactive': q,
        's_apparent': s,
        'pf': (p / s) if s > 1e-10 else 0.0,
        'y1_mag': y1_mag,
        '_v1': (v1r, v1i),
        '_i1': (i1r, i1i),
    }


def _fft_features(i):
    """谐波绝对幅值与含有率（对应 C: feature_extract_harmonics）。"""
    im = float(np.mean(i))
    ic = i - im
    habs = [0.0] * 11
    for h in range(1, 11):
        re, ima = _dft(ic, h)
        habs[h] = (2.0 / FRAME_LEN) * float(np.hypot(re, ima))
    if habs[1] < 1e-12:
        habs[1] = 1e-12
    hr = [0.0] * 11
    for h in range(2, 11):
        hr[h] = habs[h] / habs[1]
    return habs, hr


def _vi_stats(v, i):
    """V-I 轨迹特征（对应 C: feature_extract_vi）。"""
    vmax = float(np.max(np.abs(v)))
    imax = float(np.max(np.abs(i)))
    if vmax < 1e-12:
        vmax = 1.0
    if imax < 1e-12:
        imax = 1.0
    vn = v / vmax
    inorm = i / imax

    # 直方图分箱：bin = floor((x + 1) * 64)，裁剪到 [0, 127]
    vb = np.floor((vn + 1.0) * (VI_BINS / 2.0)).astype(np.int32)
    ib = np.floor((inorm + 1.0) * (VI_BINS / 2.0)).astype(np.int32)
    np.clip(vb, 0, VI_BINS - 1, out=vb)
    np.clip(ib, 0, VI_BINS - 1, out=ib)

    occ = np.zeros((VI_BINS, VI_BINS), dtype=bool)
    occ[vb, ib] = True

    area = int(occ.sum())

    # 周长：占据格子的四邻域存在空格
    pad = np.zeros((VI_BINS + 2, VI_BINS + 2), dtype=bool)
    pad[1:-1, 1:-1] = occ
    neighbor_empty = (~pad[:-2, 1:-1]) | (~pad[2:, 1:-1]) | \
                     (~pad[1:-1, :-2]) | (~pad[1:-1, 2:])
    perimeter = int((occ & neighbor_empty).sum())

    vb_occ, ib_occ = np.nonzero(occ)
    if area > 0:
        width = (vb_occ.max() - vb_occ.min() + 1) / float(VI_BINS)
        height = (ib_occ.max() - ib_occ.min() + 1) / float(VI_BINS)
    else:
        width = height = 0.0
    aspect = width / height if height > 1e-12 else 0.0

    # 上下翻转（v 轴）对称度
    if area > 0:
        flipped = occ[::-1, :]
        sym_y = float((occ & flipped).sum()) / float(area)
    else:
        sym_y = 0.0

    # PCA（对原始点数集）
    vm = float(np.mean(vn))
    im2 = float(np.mean(inorm))
    dv = vn - vm
    di = inorm - im2
    n = len(vn)
    var_v = float(np.sum(dv * dv) / (n - 1))
    var_i = float(np.sum(di * di) / (n - 1))
    cov = float(np.sum(dv * di) / (n - 1))

    half = 0.5 * (var_v + var_i)
    r = float(np.hypot(0.5 * (var_v - var_i), cov))
    lam1 = half + r
    lam2 = half - r
    if lam1 > 1e-12:
        ecc = float(np.sqrt(max(0.0, 1.0 - lam2 / lam1)))
    else:
        ecc = 0.0
    angle = 0.5 * float(np.arctan2(2.0 * cov, var_v - var_i))

    return {
        'vi_area': float(area),
        'vi_perimeter': float(perimeter),
        'vi_aspect_ratio': aspect,
        'vi_symmetry_y': sym_y,
        'vi_major_axis_angle': angle,
        'vi_eccentricity': ecc,
    }


def extract_all(v, i):
    """返回全部中间量，供调试与金标比对。v/i 长度必须为 640。"""
    v = np.asarray(v, dtype=np.float64)
    i = np.asarray(i, dtype=np.float64)
    if len(v) != FRAME_LEN or len(i) != FRAME_LEN:
        raise ValueError(f'frame length must be {FRAME_LEN}')

    pw = _power_features(v, i)
    habs, hr = _fft_features(i)
    vi = _vi_stats(v, i)

    feats = {
        'y1_mag': pw['y1_mag'],
        'q_reactive': pw['q_reactive'],
        'h3_abs': habs[3],
        'v_rms': pw['v_rms'],
        'vi_eccentricity': vi['vi_eccentricity'],
        'h2_abs': habs[2],
        'hr9': hr[9],
        'h5_abs': habs[5],
        'hr3': hr[3],
        'h9_abs': habs[9],
        'vi_major_axis_angle': vi['vi_major_axis_angle'],
        'vi_symmetry_y': vi['vi_symmetry_y'],
        'vi_aspect_ratio': vi['vi_aspect_ratio'],
        'h7_abs': habs[7],
        'hr5': hr[5],
    }

    return dict(feats=feats,
                power=pw,
                habs=habs,
                hr=hr,
                vi=vi,
                vector=np.array([feats[k] for k in FEATURE_NAMES], dtype=np.float64))


def extract_feature_vector(v, i):
    return extract_all(v, i)['vector']


def cnn_input(i):
    """取中间 1 个工频周期，去均值并按最大绝对值归一化（对应 C: signal_proc_cnn_input）。"""
    i = np.asarray(i, dtype=np.float64)
    n = len(i)
    period = PERIOD
    mid = n // 2
    idx = mid - (mid % period)
    if idx + period > n:
        idx = n - period
    seg = i[idx:idx + period].astype(np.float64).copy()
    seg -= float(np.mean(seg))
    max_abs = float(np.max(np.abs(seg)))
    if max_abs > 1e-12:
        seg /= max_abs
    return seg


def frame_check(v, i):
    """帧内检测（与 C 端 signal_proc_frame_check 一致）。

    返回 (status, info):
        status: 0 正常, 1 无负载, 2 投切暂态/无效
    """
    v = np.asarray(v, dtype=np.float64)
    i = np.asarray(i, dtype=np.float64)

    i_rms = float(np.sqrt(np.mean(i * i)))
    v_rms = float(np.sqrt(np.mean(v * v)))
    p = float(np.mean(v * i))
    i_std = float(np.std(i))
    i_mean_abs = float(np.mean(np.abs(i)))
    waveform = (i_std / i_mean_abs) if i_mean_abs > 1e-8 else 0.0

    if v_rms < 1.0:
        return 2, dict(reason='v_rms', i_rms=i_rms, v_rms=v_rms, p=p, waveform=waveform)

    # 周期间 RMS 相对偏差
    cyc = i.reshape(CYCLES, PERIOD)
    cyc_rms = np.sqrt(np.mean(cyc * cyc, axis=1))
    cmax, cmin = float(cyc_rms.max()), float(cyc_rms.min())
    cmean = float(cyc_rms.mean())
    dev = (cmax - cmin) / cmean if cmean > 1e-12 else 0.0

    if dev > TH_CYCLE_DEV:
        return 2, dict(reason='cycle_dev', i_rms=i_rms, v_rms=v_rms, p=p,
                       waveform=waveform, dev=dev)

    active = (i_rms > TH_I_RMS) and ((p > TH_P_ACTIVE) or (waveform > TH_WAVEFORM))
    if not active:
        return 1, dict(reason='no_load', i_rms=i_rms, v_rms=v_rms, p=p,
                       waveform=waveform, dev=dev)

    return 0, dict(reason='ok', i_rms=i_rms, v_rms=v_rms, p=p,
                   waveform=waveform, dev=dev)
