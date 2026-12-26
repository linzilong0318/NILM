"""数据增强：对单负载原始波形做滑窗、加噪、相移、幅值缩放等扩充。

每个负载只有 1 段原始数据，通过增强方法扩充样本量。
所有方法只返回增强后的原始波形 (v, i)，不做特征提取。
"""
import os
import sys

import numpy as np
from scipy import ndimage

# 将 nilm_algorithm 目录加入 sys.path，以便导入 config
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import *

# 使用新的稳态段检测（不依赖投切点差分）
from feature_extraction.steady_state import find_steady_segment


# ── 稳态段检测 ──────────────────────────────────────────
def _find_steady_region(i, fs=FS, settle=SETTLE, win_len=WIN_LEN):
    """通过 RMS 分箱 + Otsu 阈值找到稳态运行段。

    使用 find_steady_segment（与特征提取模块一致），
    从运行段中间区域取稳态窗。

    Returns
    -------
    start, end : int
        稳态段在原始数组中的起止索引。
    """
    return find_steady_segment(i, fs)


# ── 增强方法 ────────────────────────────────────────────
def slide_window(v, i, fs=FS, step_s=AUG_SLIDE_STEP, win_s=WIN_LEN):
    """滑窗截取稳态段。

    在稳态段内以 step_s 步长滑窗，每窗 win_s 秒，
    返回 list of (v_seg, i_seg)。
    """
    start, end = _find_steady_region(i, fs)
    win_n = int(win_s * fs)
    step_n = int(step_s * fs)

    segments = []
    pos = start
    while pos + win_n <= end:
        segments.append((v[pos:pos + win_n].copy(),
                         i[pos:pos + win_n].copy()))
        pos += step_n

    # 若稳态段不足一个窗口，返回整个稳态段
    if not segments:
        segments.append((v[start:end].copy(), i[start:end].copy()))

    return segments


def add_noise(v, i, snr_db_range=AUG_NOISE_SNR_DB, n=AUG_NOISE_N, rng=None):
    """加高斯白噪。

    对电流加噪，SNR 随机在 snr_db_range 内。
    返回 list of (v, i_noisy)。
    """
    if rng is None:
        rng = np.random.default_rng(42)

    results = []
    signal_std = np.std(i)
    if signal_std < 1e-12:
        signal_std = 1e-6

    for _ in range(n):
        snr = rng.uniform(*snr_db_range)
        noise_std = signal_std / (10 ** (snr / 20))
        noise = rng.normal(0, noise_std, len(i))
        results.append((v.copy(), i + noise))
    return results


def phase_shift(v, i, fs=FS, f0=F0, n=AUG_PHASE_N, rng=None):
    """相位扰动。

    电流波形整体相移 ±0.5 个工频周期。
    用 np.roll 实现循环移位，返回 list of (v, i_shifted)。
    """
    if rng is None:
        rng = np.random.default_rng(42)

    period = int(fs / f0)           # 每周期采样点数
    max_shift = period // 2         # ±0.5 个周期

    results = []
    for _ in range(n):
        shift = rng.integers(-max_shift, max_shift + 1)
        i_shifted = np.roll(i, shift)
        results.append((v.copy(), i_shifted.copy()))
    return results


def amplitude_scale(v, i, scale_range=AUG_SCALE_RANGE, n=AUG_SCALE_N, rng=None):
    """幅值缩放。

    电流幅值乘以随机因子，返回 list of (v, i_scaled)。
    """
    if rng is None:
        rng = np.random.default_rng(42)

    results = []
    for _ in range(n):
        scale = rng.uniform(*scale_range)
        results.append((v.copy(), (i * scale).copy()))
    return results


def vi_rotate(vi_img, angle_range=2, n=AUG_VI_ROT_N, rng=None):
    """V-I 轨迹图旋转/平移增强。

    用 scipy.ndimage.rotate 做小角度旋转。
    返回 list of rotated images。
    """
    if rng is None:
        rng = np.random.default_rng(42)

    results = []
    for _ in range(n):
        angle = rng.uniform(-angle_range, angle_range)
        rotated = ndimage.rotate(vi_img, angle, reshape=False,
                                 mode='constant', order=1)
        results.append(rotated)
    return results


def augment_sample(v, i, fs=FS, rng=None):
    """对单个样本应用全部增强方法。

    组合策略：滑窗取最多3个稳态窗作为不同基准，
    每个基准生成（加噪5 + 相位3 + 幅值3 + 原始1）= 12 个，
    总计最多 ~36 个增强样本。

    Returns
    -------
    list of (v_aug, i_aug)
    """
    if rng is None:
        rng = np.random.default_rng(42)

    # 滑窗截取稳态段，取多个窗作为不同基准
    segs = slide_window(v, i, fs)
    # 最多取 AUG_SLIDE_MAX_WINS 个窗口
    max_wins = AUG_SLIDE_MAX_WINS
    n_wins = min(len(segs), max_wins)

    samples = []
    for win_idx in range(n_wins):
        v_base, i_base = segs[win_idx]
        # 原始稳态段（每个窗口取1个原始）
        samples.append((v_base.copy(), i_base.copy()))
        # 加噪增强
        samples.extend(add_noise(v_base, i_base, rng=rng))
        # 相位扰动
        samples.extend(phase_shift(v_base, i_base, fs=fs, rng=rng))
        # 幅值缩放
        samples.extend(amplitude_scale(v_base, i_base, rng=rng))

    return samples


def augment_all():
    """遍历所有负载文件，生成增强样本。

    读取 SPLIT_DIR 下的 npz 文件，对每个负载调用 augment_sample。

    Returns
    -------
    dict: {load_name: list of (v, i)}
    """
    rng = np.random.default_rng(RANDOM_STATE)
    results = {}

    for load_name, (label, fname, ch_id) in LOAD_FILES.items():
        fpath = os.path.join(SPLIT_DIR, fname)
        if not os.path.exists(fpath):
            print(f'  [跳过] {load_name}: 文件不存在 {fname}')
            continue

        z = np.load(fpath)
        # 切分文件键名格式为 MCBx_V / MCBx_I
        v_key = f'MCB{ch_id}_V'
        i_key = f'MCB{ch_id}_I'
        if v_key not in z.files:
            # 兼容：取第一个 _V 结尾的键
            v_key = [k for k in z.files if k.endswith('_V')][0]
            i_key = v_key.replace('_V', '_I')

        v = z[v_key].astype(np.float64)
        i = z[i_key].astype(np.float64)
        z.close()

        samples = augment_sample(v, i, fs=FS, rng=rng)
        results[load_name] = samples
        print(f'  {load_name}: {len(samples)} 个增强样本')

    return results
