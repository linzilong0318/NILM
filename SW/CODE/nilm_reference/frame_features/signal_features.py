r"""
电流电压波形信号 预处理 + 特征提取 脚本

接口:
  preprocess(u, i)        -> (u_ac, i_ac)  一帧去直流 + 移动平均滤波后的波形 (float32)
  extract_features(u, i)  -> feats_vec     特征组合向量 (float32)
  FEATURE_NAMES           -> list[str]     特征名列表, 与特征向量顺序一一对应

约定:
  - 输入为一帧电流/电压波形 (FRAME_CYCLES 个工频周期) 的 1D 数组, 单位与输入一致
  - extract_features 的输入应为 preprocess 的输出 (预处理后的波形)
  - 所有可调参数集中在配置区全局变量; 浮点精度统一 float32; 仅依赖 numpy
"""
import numpy as np

# ================= 配置区 =================
FS = 7200.0                                        # 采样率 Hz
F_GRID = 50.0                                      # 工频频率 Hz
SAMPLES_PER_CYCLE = int(FS / F_GRID)               # 每周期采样点数 = 144
FRAME_CYCLES = 5                                   # 每帧工频周期数
FRAME_LEN = SAMPLES_PER_CYCLE * FRAME_CYCLES      # 每帧采样点数 = 720
MA_WINDOW = 5                                      # 移动平均FIR窗口点数(奇数); 越大越平滑, 谐波衰减越多
HARM_MAX = 15                                      # 谐波提取的最高次数
DTYPE = np.float32                                 # 统一浮点精度
EPS = np.float32(1e-12)                            # 除零保护
# ==========================================


# ---------------- 预处理 ----------------
def preprocess(u, i):
    """预处理一帧: 截取标准帧长 -> 去直流(整帧减均值) -> 移动平均FIR滤波
    输入: u, i 一帧电压/电流 1D 数组
    输出: (u_ac, i_ac) float32, 长度 FRAME_LEN"""
    u = np.asarray(u, dtype=DTYPE)[:FRAME_LEN]
    i = np.asarray(i, dtype=DTYPE)[:FRAME_LEN]
    kernel = np.full(MA_WINDOW, 1.0 / MA_WINDOW, dtype=DTYPE)
    u_ac = np.convolve(u - np.mean(u), kernel, mode='same').astype(DTYPE)
    i_ac = np.convolve(i - np.mean(i), kernel, mode='same').astype(DTYPE)
    return u_ac, i_ac


# ---------------- 特征辅助函数 (计算超过2行的特征) ----------------
def _hilbert_90(x):
    """FFT法 90° 相位滞后(希尔伯特变换), 用于无功功率计算"""
    X = np.fft.rfft(x)
    X[0] = 0.0                                      # 直流分量为0
    X[1:] *= -1j                                    # 正频率滞后90°, 经共轭对称自动补齐负频率
    return np.fft.irfft(X, n=len(x)).astype(DTYPE)


def cycle_rms_series(x):
    """逐周期RMS序列, 长度 FRAME_CYCLES"""
    m = x.reshape(FRAME_CYCLES, SAMPLES_PER_CYCLE)
    return np.sqrt(np.mean(m * m, axis=1)).astype(DTYPE)


def harmonic_features(x):
    """对整帧(整数周期)FFT, 提取 1..HARM_MAX 次谐波
    返回 (amps_pu[HARM_MAX], phases_rad[HARM_MAX], thd):
      amps_pu  = 各次谐波幅值 / 基波幅值 (标幺, 基波=1)
      phases   = 各次谐波相位 - 基波相位, 卷绕到 [-pi, pi]
      thd      = sqrt(sum(2..HARM_MAX次谐波幅值pu的平方))"""
    X = np.fft.rfft(x)
    k0 = int(round(F_GRID * FRAME_LEN / FS))        # 基波bin索引 (= FRAME_CYCLES)
    mag, pha = np.abs(X), np.angle(X)
    n_need = k0 * HARM_MAX + 1
    if len(mag) < n_need:                           # 高次谐波超出rfft范围时补零
        mag = np.pad(mag, (0, n_need - len(mag)))
        pha = np.pad(pha, (0, n_need - len(pha)))
    amps_pu = (mag[k0::k0][:HARM_MAX] / max(mag[k0], EPS)).astype(DTYPE)
    phases = np.angle(np.exp(1j * (pha[k0::k0][:HARM_MAX] - pha[k0]))).astype(DTYPE)
    thd = np.sqrt(np.sum(amps_pu[1:] ** 2)).astype(DTYPE)
    return amps_pu, phases, thd


def fundamental_freq(x):
    """FFT基波bin附近抛物线插值, 估计基波频率 Hz"""
    mag = np.abs(np.fft.rfft(x))
    k0 = int(round(F_GRID * FRAME_LEN / FS))
    k = k0 - 2 + int(np.argmax(mag[k0 - 2:k0 + 3]))  # 基波附近局部峰bin
    if 0 < k < len(mag) - 1:                         # 抛物线顶点内插
        a, b, c = mag[k - 1], mag[k], mag[k + 1]
        denom = a - 2 * b + c
        k += 0.5 * (a - c) / denom if denom != 0 else 0.0
    return np.float32(k * FS / FRAME_LEN)


def phase_diff(u, i):
    """基波相位差 phi_u - phi_i, 单位 rad"""
    Xu, Xi = np.fft.rfft(u), np.fft.rfft(i)
    k0 = int(round(F_GRID * FRAME_LEN / FS))
    if abs(Xu[k0]) < EPS or abs(Xi[k0]) < EPS:
        return np.float32(0.0)
    return np.angle(Xu[k0] * np.conj(Xi[k0])).astype(DTYPE)


# ---------------- 特征计算 ----------------
def _all_features(u, i):
    """计算全部特征, 返回有序dict {特征名: float}"""
    u_rms = np.sqrt(np.mean(u * u))
    i_rms = np.sqrt(np.mean(i * i))
    u_peak, i_peak = np.max(np.abs(u)), np.max(np.abs(i))
    i_cyc_rms = cycle_rms_series(i)
    i_amps, i_phases, i_thd = harmonic_features(i)
    u_amps, _, u_thd = harmonic_features(u)

    feats = {
        # ---- 统计特征 ----
        'current_mean':              np.mean(i),
        'current_std':               np.std(i),
        'current_rms':               i_rms,
        'current_peak':              i_peak,
        'current_p2p':               np.ptp(i),
        'current_crest_factor':      i_peak / max(i_rms, EPS),
        'voltage_mean':              np.mean(u),
        'voltage_std':               np.std(u),
        'voltage_rms':               u_rms,
        'voltage_peak':              u_peak,
        'voltage_p2p':               np.ptp(u),
        'voltage_crest_factor':     u_peak / max(u_rms, EPS),
        # ---- 功率特征 ----
        'active_power':             np.mean(u * i),
        'reactive_power':           np.mean(_hilbert_90(u) * i),   # 感性(电流滞后)为正
        'apparent_power':           u_rms * i_rms,
        'power_factor':             np.mean(u * i) / max(u_rms * i_rms, EPS),
        'phase_diff_rad':          phase_diff(u, i),
        'fund_freq_hz':             fundamental_freq(u),
        # ---- 谐波特征 ----
        'current_thd':              i_thd,
        'voltage_thd':               u_thd,
        **{f'current_h{h}_amp_pu':    i_amps[h - 1] for h in range(1, HARM_MAX + 1)},
        **{f'current_h{h}_phase_rad': i_phases[h - 1] for h in range(1, HARM_MAX + 1)},
        **{f'voltage_h{h}_amp_pu':    u_amps[h - 1] for h in range(1, HARM_MAX + 1)},
        # ---- 暂态特征 ----
        'current_rms_first':        i_cyc_rms[0],
        'current_rms_last':         i_cyc_rms[-1],
        'current_inrush_ratio':     i_cyc_rms[0] / max(np.mean(i_cyc_rms), EPS),
        'current_rms_delta_max':    np.max(np.abs(np.diff(i_cyc_rms))),
    }
    return feats


def extract_features(u, i):
    """对一帧预处理后的 (u, i) 提取特征, 输出 float32 特征组合向量
    (特征顺序见 FEATURE_NAMES)"""
    u = np.asarray(u, dtype=DTYPE)[:FRAME_LEN]
    i = np.asarray(i, dtype=DTYPE)[:FRAME_LEN]
    feats = _all_features(u, i)
    return np.fromiter(feats.values(), dtype=DTYPE, count=len(feats))


# 特征名列表 (用全零帧生成一次, 保证与特征向量顺序一致)
with np.errstate(invalid='ignore', divide='ignore'):
    FEATURE_NAMES = list(_all_features(np.zeros(FRAME_LEN, DTYPE),
                                       np.zeros(FRAME_LEN, DTYPE)).keys())


# ---------------- 演示: 合成一帧信号自检 ----------------
if __name__ == '__main__':
    t = np.arange(FRAME_LEN, dtype=np.float64) / FS
    # 电压: 基波311V + 3次谐波5V + 直流2V; 电流: 基波5A滞后0.2rad + 5次谐波0.8A + 直流0.5A
    u = 311.0 * np.sin(2 * np.pi * F_GRID * t + 0.3) + 5.0 * np.sin(2 * np.pi * 3 * F_GRID * t) + 2.0
    i = 5.0 * np.sin(2 * np.pi * F_GRID * t + 0.1) + 0.8 * np.sin(2 * np.pi * 5 * F_GRID * t + 1.0) + 0.5

    u_ac, i_ac = preprocess(u, i)
    vec = extract_features(u_ac, i_ac)

    print(f"特征维度: {len(FEATURE_NAMES)}  向量dtype: {vec.dtype}")
    for name, val in zip(FEATURE_NAMES, vec):
        print(f"  {name:28s} = {val:12.6g}")
