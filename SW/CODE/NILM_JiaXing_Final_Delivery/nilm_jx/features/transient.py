# -*- coding: utf-8 -*-
"""暂态特征库（T3 方向，**与稳态特征完全分开、不共用特征集**）。

设计要点
--------
1) 事件窗默认「事件前 0.5 s + 事件后 3.0 s」原始波形（fs=6400Hz，50Hz -> 128 点/周期）。
   0.5 s 正好 25 个整周期，因此事件恰好落在周期边界上，不需要额外相位对齐。
2) 时间量统一 ms；幅值量尽量与稳态量做比（无量纲）；仅保留 1 个绝对量 log|ΔP| 供消融。
3) **两种时间分辨率各司其职**（关键实现细节）：
   - 周期级（20 ms）功率序列 Pc -> 建立时间 / 暂态时长 / 能量；
   - 2.5 ms 电流包络 env（块内 max|i|）-> 上升时间 / 峰值时间 / inrush / 衰减常数。
   原因：吹风机、电磁炉等半波/相控负荷在 2.5 ms 级功率上会 0~2P 剧烈跳动，
   直接用细粒度功率判稳态会把整段判成暂态；而电流包络单调跳变，可分辨快速上升。
4) **方向无关化**：dev_i(t) = sgn(ΔP)·(i(t) − i_pre周期波形)，使「开机/关机」都变成
   0 -> |Δi| 的正向跃迁，上升时间/峰值/时间常数对 ON/OFF 统一定义。
5) 频域用「实测电流 − 稳态平均周期波形」残差做谱，避免基波淹没暂态高频成分。
6) 采样率与后窗长度均为**可调参数**，用于「端侧轻量档」实验（1600 Hz / 0.5 s 窗 / 20 维）。

对外接口
--------
    cycle_stats / detect_steps / scan_segment / extract_window
    transient_scalars(v, i, fs=..., post_cyc=..., fine=...)   -> 35 维暂态标量
    transient_vector(v, i)                                     -> 48 维（35+13 VI几何）
    extract_variant(v, i, decim, post_cyc, dims)                -> 轻量档特征向量
    steady_scalars_own / steady_vector_from_window              -> 24 维稳态特征（独立特征集）
"""
from __future__ import annotations

import numpy as np

from .. import config as C
from ..utils import signal as S

# ---------------------------------------------------------------- 常量
FS = C.FS
F0 = C.F_MAINS
SPC = C.SPC                          # 128
PRE_S = 0.5
POST_S = 3.0
PRE_CYC = int(round(PRE_S * F0))     # 25
POST_CYC = int(round(POST_S * F0))   # 150
EV_OFF = PRE_CYC * SPC               # 3200
WIN_SAMP = (PRE_CYC + POST_CYC) * SPC  # 22400
FINE = 16                            # 细粒度块（2.5 ms）
FINE_DT = FINE / FS                  # 2.5e-3 s

DET_DEFAULTS = dict(thr_abs=10.0, k_med=51, lag=50, min_gap_cyc=75, n_sig=8.0)


# ================================================================ 基础工具

def cycle_stats(v, i, spc: int = SPC):
    """逐周期 P / I_rms / V_rms（尾部不足一周期丢弃）。"""
    v = np.asarray(v, np.float64)
    i = np.asarray(i, np.float64)
    n = (min(v.size, i.size) // spc) * spc
    if n == 0:
        z = np.zeros(0)
        return z, z, z
    vv = v[:n].reshape(-1, spc)
    ii = i[:n].reshape(-1, spc)
    return (vv * ii).mean(axis=1), np.sqrt((ii ** 2).mean(axis=1)), np.sqrt((vv ** 2).mean(axis=1))


def moving_median(x, win: int):
    x = np.asarray(x, np.float64)
    win = int(win)
    if win <= 1 or x.size < win:
        return x.copy()
    pad = win // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    w = np.lib.stride_tricks.sliding_window_view(xp, win)
    return np.median(w, axis=1)[: x.size]


def _ma(x, win):
    return S.moving_average(np.asarray(x, np.float64), int(win))


def _block_mean(x, blk: int):
    n = (x.size // blk) * blk
    return x[:n].reshape(-1, blk).mean(axis=1) if n else np.zeros(0)


def _block_max(x, blk: int):
    n = (x.size // blk) * blk
    return np.abs(x[:n].reshape(-1, blk)).max(axis=1) if n else np.zeros(0)


# ================================================================ 事件检测

def _refine_idx(p, j0: int, half: int = 15):
    """在 j0 附近做 1-D 两段分割（精确变点定位），返回「后状态第一个周期」下标与 ΔP。

    直接用「平滑后 1 周期差分极值」定位会有 1~3 个周期系统偏差，
    导致事件窗内第一个后状态周期仍属前状态、过冲被算成 −1。这里用两段代价最小化替代。
    """
    n = p.size
    a = max(0, j0 - half)
    b = min(n, j0 + half)
    if b - a < 4:
        return j0, 0.0
    left = p[max(0, a - 30):max(1, a)]
    right = p[b:min(n, b + 30)]
    if left.size == 0 or right.size == 0:
        return j0, 0.0
    P_pre = float(np.median(left))
    P_ss = float(np.median(right))
    w = p[a:b]
    c1 = np.abs(w - P_pre)
    c2 = np.abs(w - P_ss)
    cum1 = np.concatenate(([0.0], np.cumsum(c1)))
    cum2 = np.concatenate(([0.0], np.cumsum(c2)))
    cost = cum1 + (c2.sum() - cum2)
    best = int(np.argmin(cost))
    return a + best, float(P_ss - P_pre)


def detect_steps(p, thr_abs: float = 10.0, k_med: int = 51, lag: int = 50,
                 min_gap_cyc: int = 75, n_sig: float = 8.0, edge_cyc: int = 30):
    """在逐周期功率序列上检测阶跃（开/关/状态切换）事件。

    中值滤波抑制周期级噪声 -> 5 点平滑 -> lag 周期差分 d -> 自适应阈值
    -> 非极大值抑制 -> 两段分割精确定位。返回 (events, info)。
    """
    p = np.asarray(p, np.float64)
    n = p.size
    info = {"thr": 0.0, "sigma": 0.0}
    if n < 3 * lag + 5:
        return [], info
    pm = moving_median(p, min(k_med, max(3, n // 10)))
    psi = _ma(pm, 5)
    dif = np.diff(psi)
    sigd = 1.4826 * np.median(np.abs(dif - np.median(dif)))
    d = np.zeros(n)
    d[lag:] = psi[lag:] - psi[:-lag]
    thr = max(thr_abs, n_sig * max(sigd, 1e-3))
    info["thr"] = float(thr)
    info["sigma"] = float(sigd)
    cand = np.where(np.abs(d) > thr)[0]
    ev = []
    if cand.size:
        p_fast = _ma(p, 5)
        order = cand[np.argsort(-np.abs(d[cand]))]
        taken = np.zeros(n, bool)
        for j in order:
            if taken[max(0, j - min_gap_cyc): j + min_gap_cyc].any():
                continue
            taken[j] = True
            lo = max(1, j - lag)
            hi = min(n - 1, j + lag)
            seg = np.abs(np.diff(p_fast[lo: hi + 1]))
            if seg.size == 0:
                continue
            jj = int(lo + int(np.argmax(seg)))
            jj, dp_loc = _refine_idx(p_fast, jj)
            ev.append((jj, float(dp_loc)))
        ev.sort()
    ev = [(k, v) for k, v in ev if edge_cyc <= k < n - edge_cyc]
    return ev, info


def scan_segment(path: str, ch: int, chunk_cycles: int = 4000):
    """流式读取单个 npz，返回逐周期功率/电流序列与时间戳。"""
    ps, irs, vrs, ts = [], [], [], []
    with np.load(path, allow_pickle=True) as z:
        t = z["timestamp"]
        vk, ik = f"MCB{ch}_V", f"MCB{ch}_I"
        if vk not in z.keys():
            cands = [k for k in z.keys() if k.endswith("_I")]
            if not cands:
                raise KeyError(f"{path} 无电流通道")
            ch = int(cands[0][3:4])
            vk, ik = f"MCB{ch}_V", f"MCB{ch}_I"
        v = z[vk]
        i = z[ik]
        n = (t.size // SPC) * SPC
        for s in range(0, n, chunk_cycles * SPC):
            e = min(s + chunk_cycles * SPC, n)
            p, ir, vr = cycle_stats(v[s:e], i[s:e])
            ps.append(p)
            irs.append(ir)
            vrs.append(vr)
            ts.append(t[s:e:SPC])
    return {"p": np.concatenate(ps) if ps else np.zeros(0),
            "irms": np.concatenate(irs) if irs else np.zeros(0),
            "vrms": np.concatenate(vrs) if vrs else np.zeros(0),
            "t": np.concatenate(ts) if ts else np.zeros(0),
            "channel": ch}


def extract_window(v, i, cyc_idx: int, min_post_cyc: int = 2):
    """取以 cyc_idx 为事件周期的原始波形窗（EV_OFF 处为事件点）。

    片段在事件后不足 3 s 时（关断事件常在文件末尾）用**末尾整周期周期延拓**补齐：
    与「关断后保持稳态」的物理事实一致，不污染稳态估计。返回 (v, i, padded)。
    """
    st = int(cyc_idx) * SPC - EV_OFF
    n = min(v.size, i.size)
    en = st + WIN_SAMP
    if st < 0:
        return None
    if en > n:
        if n - st < EV_OFF + min_post_cyc * SPC:
            return None
        vw = np.zeros(WIN_SAMP, np.float32)
        iw = np.zeros(WIN_SAMP, np.float32)
        m = n - st
        vw[:m] = np.asarray(v[st:n], np.float32)
        iw[:m] = np.asarray(i[st:n], np.float32)
        tail_v = vw[m - SPC:m].copy()
        tail_i = iw[m - SPC:m].copy()
        pos = m
        while pos < WIN_SAMP:
            k = min(SPC, WIN_SAMP - pos)
            vw[pos:pos + k] = tail_v[:k]
            iw[pos:pos + k] = tail_i[:k]
            pos += k
        return vw, iw, 1
    return (np.asarray(v[st:en], np.float32), np.asarray(i[st:en], np.float32), 0)


# ================================================================ 暂态标量特征

TRANS_NAMES = [
    "is_on", "t_rise_ms", "t_peak_ms", "overshoot", "t_settle_ms", "t_trans_ms",
    "t_pow_rise_ms", "phase_deg",
    "max_didt_norm", "max_dpdt_norm", "max_d2pdt_norm",
    "dp_peak_ratio", "trans_energy_norm", "trans_energy_s",
    "spec_centroid_hz", "spec_bw_hz", "hf_ratio_1k", "hf_ratio_500",
    "h_gain_2", "h_gain_3", "h_gain_4", "h_gain_5", "h_gain_6", "h_gain_7",
    "thd_trans_max", "thd_ss",
    "env_peak_ratio", "env_tau_ms", "env_crest", "env_auc_norm",
    "log_abs_dp", "dp_over_pon", "i_rms_ratio", "v_dip_ratio", "inrush_dur_ms",
]

# 端侧轻量档：只保留 1600 Hz 仍可算、且区分度高的 20 维
LIGHT_NAMES = [
    "is_on", "t_rise_ms", "t_peak_ms", "overshoot", "t_settle_ms", "t_trans_ms",
    "max_didt_norm", "max_dpdt_norm", "dp_peak_ratio", "trans_energy_norm",
    "spec_centroid_hz", "h_gain_2", "h_gain_3", "thd_trans_max",
    "env_peak_ratio", "env_tau_ms", "log_abs_dp", "i_rms_ratio", "inrush_dur_ms",
]
LIGHT_VI = ["v_area", "v_major", "v_aspect", "v_angle", "v_closure", "v_cross"]

CLIP_RANGES = {
    "t_rise_ms": (0.0, 3000.0), "t_peak_ms": (0.0, 1000.0), "overshoot": (-2.0, 10.0),
    "t_settle_ms": (0.0, 3000.0), "t_trans_ms": (0.0, 3000.0), "t_pow_rise_ms": (0.0, 3000.0),
    "phase_deg": (0.0, 360.0),
    "max_didt_norm": (0.0, 120.0), "max_dpdt_norm": (0.0, 20.0), "max_d2pdt_norm": (0.0, 40.0),
    "dp_peak_ratio": (0.0, 10.0), "trans_energy_norm": (0.0, 5.0), "trans_energy_s": (0.0, 10.0),
    "spec_centroid_hz": (0.0, 3200.0), "spec_bw_hz": (0.0, 3200.0),
    "hf_ratio_1k": (0.0, 1.0), "hf_ratio_500": (0.0, 1.0),
    "h_gain_2": (0.0, 20.0), "h_gain_3": (0.0, 20.0), "h_gain_4": (0.0, 20.0),
    "h_gain_5": (0.0, 20.0), "h_gain_6": (0.0, 20.0), "h_gain_7": (0.0, 20.0),
    "thd_trans_max": (0.0, 300.0), "thd_ss": (0.0, 300.0),
    "env_peak_ratio": (0.0, 20.0), "env_tau_ms": (0.0, 2000.0), "env_crest": (0.0, 50.0),
    "env_auc_norm": (0.0, 5.0), "log_abs_dp": (0.0, 12.0), "dp_over_pon": (0.0, 2.0),
    "i_rms_ratio": (-10.0, 10.0), "v_dip_ratio": (0.0, 2.0), "inrush_dur_ms": (0.0, 1000.0),
}


def _clip_features(f: dict):
    for k, (lo, hi) in CLIP_RANGES.items():
        if k in f:
            x = f[k]
            if not np.isfinite(x):
                x = 0.0
            f[k] = float(min(max(x, lo), hi))
    return f


def _harm_amps(x, nh: int = 8, fs: float = FS, f0: float = F0):
    a, _, _ = S.harmonic_phasors(x, fs=fs, f0=f0, n_harm=nh)
    return a


def _first_cross(y, level, start=0):
    idx = np.where(y[start:] >= level)[0]
    return int(idx[0] + start) if idx.size else -1


def _exp_tau(env, k0, k_end, dt):
    """从包络峰值 k0 起拟合 log 线性衰减，返回 τ(秒)；不可拟合返回 0。"""
    seg = np.asarray(env[k0:k_end], np.float64)
    if seg.size < 6:
        return 0.0
    base = float(np.min(seg))
    y = seg - base
    if y[0] <= 0:
        return 0.0
    thr = 0.05 * y[0]
    idx = np.where(y < thr)[0]
    stop = int(idx[0]) if idx.size else y.size
    stop = max(stop, 4)
    y = y[:stop]
    k = np.arange(y.size, dtype=np.float64)
    good = y > 1e-9
    if good.sum() < 4:
        return 0.0
    kk, yy = k[good], np.log(y[good])
    A = np.vstack([kk, np.ones_like(kk)]).T
    sol, *_ = np.linalg.lstsq(A, yy, rcond=None)
    slope = sol[0]
    if slope >= -1e-6:
        return 0.0
    return float(min(max(-1.0 / slope * dt, 0.0), 2.0))


def transient_scalars(v, i, fs: float = FS, f0: float = F0, fine=None,
                      post_cyc: int = POST_CYC, want_fine=False):
    """输入事件窗（事件位于 PRE_CYC 个周期处），输出 35 维暂态标量特征 dict。

    fs / fine / post_cyc 可调，用于「降采样 + 短窗」的端侧轻量档实验。
    """
    v = np.asarray(v, np.float64)
    i = np.asarray(i, np.float64)
    f = {k: 0.0 for k in TRANS_NAMES}
    spc = int(round(fs / f0))
    ev_off = PRE_CYC * spc
    win_samp = (PRE_CYC + post_cyc) * spc
    fine = int(fine) if fine else max(1, int(round(fs * 0.0025)))
    fine_dt = fine / fs
    n = min(v.size, i.size)
    if n < win_samp // 2:
        return (f, {}) if want_fine else f
    v, i = v[:n], i[:n]
    ncyc = n // spc
    if ncyc < PRE_CYC + 5:
        return (f, {}) if want_fine else f
    vv = v[: ncyc * spc].reshape(ncyc, spc)
    ii = i[: ncyc * spc].reshape(ncyc, spc)
    Pc = (vv * ii).mean(axis=1)
    Ic = np.sqrt((ii ** 2).mean(axis=1))
    Vc = np.sqrt((vv ** 2).mean(axis=1))

    e = PRE_CYC
    pre = slice(max(0, e - 20), e)
    post = slice(max(e + 1, ncyc - min(35, max(5, ncyc // 3))), ncyc)
    P_pre = float(np.median(Pc[pre]))
    P_ss = float(np.median(Pc[post]))
    I_pre = float(np.median(Ic[pre]))
    I_ss = float(np.median(Ic[post]))
    V_pre = float(np.median(Vc[pre]))
    dP = P_ss - P_pre
    adP = abs(dP)
    I_ref = max(I_pre, I_ss, 1e-3)
    scale = max(adP, 5.0)
    f["is_on"] = 1.0 if dP > 0 else 0.0
    f["log_abs_dp"] = float(np.log(adP + 1.0))
    f["dp_over_pon"] = float(adP / (max(abs(P_ss), abs(P_pre)) + 1.0))
    f["i_rms_ratio"] = float(np.log((I_ss + 1e-3) / (I_pre + 1e-3)))

    # ---------------- 周期级（20 ms）功率
    Pc_post = Pc[e:]
    rel = np.abs(Pc_post - P_pre) / scale
    k10 = _first_cross(rel, 0.10, 0)
    k90 = _first_cross(rel, 0.90, 0)
    if k10 >= 0 and k90 >= 0:
        f["t_pow_rise_ms"] = float((k90 - k10) * 1000.0 / f0)
    dev = np.abs(Pc_post - P_ss)
    if dev.size > 2:
        n_pk = int(min(dev.size, 1.0 * f0))
        kpk = 2 + int(np.argmax(dev[2:n_pk])) if n_pk > 2 else 0
        f["dp_peak_ratio"] = float(np.abs(Pc_post[kpk] - P_pre) / scale)
    bad = dev > 0.05 * scale
    if bad.any():
        f["t_settle_ms"] = float((int(np.where(bad)[0][-1]) + 1) * 1000.0 / f0)
    bad2 = dev > 0.10 * scale
    if bad2.any():
        f["t_trans_ms"] = float((int(np.where(bad2)[0][-1]) + 1) * 1000.0 / f0)
    en = float(np.sum(dev) * (1.0 / f0))
    T = max(Pc_post.size * (1.0 / f0), 1e-6)
    f["trans_energy_norm"] = float(en / (scale * T))
    f["trans_energy_s"] = float(en / scale)
    if Pc_post.size > 4:
        dPc = np.diff(Pc)
        d2Pc = np.diff(dPc)
        seg1 = dPc[e:]
        seg2 = d2Pc[e:]
        if seg1.size:
            f["max_dpdt_norm"] = float(np.max(np.abs(seg1)) / scale)
        if seg2.size:
            f["max_d2pdt_norm"] = float(np.max(np.abs(seg2)) / scale)

    # ---------------- 2.5 ms 电流包络（增量口径，方向无关）
    k_e = int(round(ev_off / fine))
    sgn = 1.0 if dP > 0 else -1.0
    c_pre = ii[pre].mean(axis=0) if ii[pre].size else np.zeros(spc)
    if c_pre.size != spc:
        c_pre = np.zeros(spc)
    reps = int(np.ceil(n / spc))
    i_dev = sgn * (i - np.tile(c_pre, reps)[:n])
    env_dev = _block_max(i_dev, fine)
    env_abs = _block_max(i, fine)
    if env_dev.size <= k_e + 6:
        _clip_features(f)
        return (f, {}) if want_fine else f
    env_post = env_dev[k_e:]
    env_ss_dev = float(np.median(env_dev[max(k_e + 100, env_dev.size - 100):]))
    if env_ss_dev < 1e-4:
        env_ss_dev = float(np.percentile(env_post, 90))
    amp = max(env_ss_dev, 1e-4)
    env_s = _ma(env_post, 2)
    j10 = _first_cross(env_s / amp, 0.10, 0)
    j90 = _first_cross(env_s / amp, 0.90, 0)
    if j10 >= 0 and j90 >= 0 and j90 >= j10:
        f["t_rise_ms"] = float((j90 - j10) * fine_dt * 1000.0)
    n_pk = int(min(env_post.size, max(1, 0.5 // fine_dt)))
    ipk = int(np.argmax(env_post[:n_pk]))
    f["t_peak_ms"] = float(ipk * fine_dt * 1000.0)
    f["overshoot"] = float(env_post[ipk] / amp - 1.0)
    f["env_crest"] = float(env_post[ipk] / (env_post.mean() + 1e-9))
    f["env_auc_norm"] = float(np.sum(env_post) * fine_dt
                              / (env_post[ipk] * env_post.size * fine_dt + 1e-9))
    k_end = min(env_post.size, ipk + int(0.6 // fine_dt))
    f["env_tau_ms"] = float(_exp_tau(env_post, ipk, k_end, fine_dt) * 1000.0)
    above = env_post > 1.5 * amp
    if above.any():
        f["inrush_dur_ms"] = float((int(np.where(above)[0][-1]) + 1) * fine_dt * 1000.0)
    I_on = max(I_pre, I_ss, 1e-4)
    if env_abs.size > k_e + 6:
        n_pk2 = int(min(env_abs.size - k_e, max(1, 0.5 // fine_dt)))
        f["env_peak_ratio"] = float(np.max(env_abs[k_e:k_e + n_pk2]) / I_on)

    # ---------------- 最大 di/dt（原始采样率，归一化到 I_ref·ω）
    lo_s = max(1, ev_off - spc)
    hi_s = min(i.size - 1, ev_off + 2 * spc)
    if hi_s > lo_s + 2:
        di = np.diff(i[lo_s:hi_s]) * fs
        f["max_didt_norm"] = float(np.max(np.abs(di)) / (I_ref * 2 * np.pi * f0 + 1e-9))

    # ---------------- 起始相位角
    a0 = max(0, ev_off - 2 * spc)
    seg_i = i[a0: min(i.size, ev_off + spc)]
    seg_v = v[a0: min(v.size, ev_off + spc)]
    if seg_i.size > 4 and seg_v.size > 4:
        kk = int(np.argmax(np.abs(np.diff(seg_i)))) + 1
        t_ev = a0 + kk
        zc = S.find_zero_crossings(seg_v, rising=True)
        if zc.size:
            abs_zc = zc + a0
            before = abs_zc[abs_zc <= t_ev]
            z0 = float(before[-1]) if before.size else float(abs_zc[0])
            f["phase_deg"] = float((360.0 * (t_ev - z0) * f0 / fs) % 360.0)

    # ---------------- 频域：稳态残差谱
    c_ref = ii[post].mean(axis=0) if ii[post].size else np.zeros(spc)
    n_res = int(min(0.5 * fs, i.size - ev_off))
    if n_res > 128 and c_ref.size == spc:
        rep = int(np.ceil(n_res / spc))
        ref = np.tile(c_ref, rep)[:n_res]
        res = i[ev_off:ev_off + n_res] - ref
        freqs, amps = S.spectrum(res, fs)
        sh = S.spectral_shape(amps, freqs)
        f["spec_centroid_hz"] = float(sh["sc_centroid"])
        f["spec_bw_hz"] = float(sh["sc_bandwidth"])
        epow = amps ** 2
        tot = float(epow.sum()) + 1e-15
        f["hf_ratio_1k"] = float(epow[freqs > 1000].sum() / tot)
        f["hf_ratio_500"] = float(epow[freqs > 500].sum() / tot)

    # ---------------- 谐波暂态幅值（2~7 次，滑动 5 周期窗取最大）
    post_i = ii[post].reshape(-1)
    post_i = post_i[:(post_i.size // (5 * spc)) * 5 * spc]
    ref_amp = _harm_amps(post_i, 8, fs, f0) if post_i.size >= 5 * spc else np.zeros(8)
    fund = max(float(ref_amp[0]), 1e-6)
    f["thd_ss"] = float(S.thd(ref_amp))
    hmax = np.zeros(8)
    thdmax = 0.0
    nwin = 0
    for k in range(e, min(e + 45, ncyc - 4)):
        x = ii[k:k + 5].reshape(-1)
        am = _harm_amps(x, 8, fs, f0)
        hmax = np.maximum(hmax, am)
        thdmax = max(thdmax, S.thd(am))
        nwin += 1
    if nwin:
        for h in range(2, 8):
            f[f"h_gain_{h}"] = float(hmax[h - 1] / fund)
        f["thd_trans_max"] = float(thdmax)

    # ---------------- 电压跌落
    vt = Vc[e:]
    if vt.size and V_pre > 1e-6:
        f["v_dip_ratio"] = float(np.min(vt) / V_pre)

    _clip_features(f)
    if want_fine:
        return f, {"Pc": Pc, "Ic": Ic, "Vc": Vc, "P_pre": P_pre, "P_ss": P_ss,
                   "I_pre": I_pre, "I_ss": I_ss, "i_dev_env": env_dev}
    return f


# ================================================================ 稳态特征（独立特征集）

STEADY_NAMES = [
    "s_log_P", "s_q_over_p", "s_log_S", "s_pf", "s_vrms", "s_log_irms",
    "s_thd", "s_h2", "s_h3", "s_h4", "s_h5", "s_h6", "s_h7",
    "s_form_factor", "s_crest", "s_band0", "s_band1", "s_band2", "s_band3", "s_band4",
    "s_env_cv", "s_spec_flat", "s_spec_centroid", "s_spec_rolloff",
]


def steady_scalars_own(v, i):
    """稳态特征（与暂态特征不共用任何一维）。输入稳态窗原始波形（>= 5 整周期）。"""
    f = {k: 0.0 for k in STEADY_NAMES}
    v = np.asarray(v, np.float64)
    i = np.asarray(i, np.float64)
    n = min(v.size, i.size)
    if n < SPC * 3:
        return f
    n = (n // SPC) * SPC
    vv = v[:n].reshape(-1, SPC)
    ii = i[:n].reshape(-1, SPC)
    P = float(np.mean(vv * ii))
    Vr = float(np.sqrt(np.mean(vv ** 2)))
    Ir = float(np.sqrt(np.mean(ii ** 2)))
    Ssum = Vr * Ir
    Q = float(np.sqrt(max(Ssum ** 2 - P ** 2, 0.0)))
    f["s_log_P"] = float(np.log(abs(P) + 1.0))
    f["s_q_over_p"] = float(Q / (abs(P) + 1.0))
    f["s_log_S"] = float(np.log(Ssum + 1.0))
    f["s_pf"] = float(P / (Ssum + 1e-9))
    f["s_vrms"] = Vr
    f["s_log_irms"] = float(np.log(Ir + 1e-4))
    x = ii.reshape(-1)
    x = x[:(x.size // (5 * SPC)) * 5 * SPC]
    amps = _harm_amps(x, 8) if x.size else np.zeros(8)
    f["s_thd"] = float(S.thd(amps))
    for h in range(2, 8):
        f[f"s_h{h}"] = float(amps[h - 1] / (amps[0] + 1e-9))
    imean = float(np.mean(np.abs(ii)))
    f["s_form_factor"] = float(Ir / (imean + 1e-12))
    f["s_crest"] = float(np.max(np.abs(ii)) / (Ir + 1e-12))
    freqs, am = S.spectrum(x, FS)
    be = S.band_energy(freqs, am, S.freq_bands_default(FS))
    for k in range(min(5, be.size)):
        f[f"s_band{k}"] = float(be[k])
    es = S.env_stats(x)
    f["s_env_cv"] = float(es["env_cv"])
    sh = S.spectral_shape(am, freqs)
    f["s_spec_flat"] = float(sh["sc_flat"])
    f["s_spec_centroid"] = float(sh["sc_centroid"])
    f["s_spec_rolloff"] = float(sh["sc_rolloff"])
    return f


# ================================================================ 组合向量

def transient_vector(v_win, i_win, include_vi=True):
    """暂态完整特征向量 = 暂态标量(35) [+ V-I 暂态几何(13)]。"""
    from . import vi_traj as VT
    d = transient_scalars(v_win, i_win)
    vals = [d[k] for k in TRANS_NAMES]
    names = list(TRANS_NAMES)
    if include_vi:
        g = VT.vi_geometry_ext(np.asarray(i_win, np.float64), np.asarray(v_win, np.float64),
                               EV_OFF, EV_OFF + 3 * SPC)
        vals += [g[k] for k in VT.VI_NAMES]
        names += ["t" + k for k in VT.VI_NAMES]
    return np.asarray(vals, np.float64), names


def steady_vector_from_window(v_win, i_win):
    """从事件窗尾部（事件后 2.5~3.0 s）取稳态特征向量（24 维）。"""
    v = np.asarray(v_win, np.float64)
    i = np.asarray(i_win, np.float64)
    n = min(v.size, i.size)
    st = max(0, n - 25 * SPC)
    d = steady_scalars_own(v[st:], i[st:])
    return np.asarray([d[k] for k in STEADY_NAMES], np.float64)


# ================================================================ 端侧轻量档
def decimate_pair(v, i, decim: int = 4):
    """抽取 decim 倍：先 decim 点滑动平均抗混叠，再每 decim 点取样。

    decim=4 -> 1600 Hz（32 点/周期，整数，无周期漂移）；decim=5 -> 1280 Hz
    （25.6 点/周期，会引入周期漂移，故不采用）。
    """
    if decim <= 1:
        return np.asarray(v, np.float64), np.asarray(i, np.float64)
    vf = _ma(np.asarray(v, np.float64), decim)
    iv = _ma(np.asarray(i, np.float64), decim)
    return vf[::decim], iv[::decim]


def extract_variant(v_win, i_win, decim: int = 4, post_cyc: int = POST_CYC,
                    dims: str = "full"):
    """按「降采样 × 后窗长度 × 维度档」抽取暂态特征（端侧轻量档实验用）。

    decim   : 1=6400Hz, 2=3200Hz, 4=1600Hz
    post_cyc: 后窗周期数（150=3 s, 25=0.5 s）
    dims    : 'full'=48 维 / 'light'=25 维（19 标量 + 6 V-I 几何）
    """
    from . import vi_traj as VT
    n_use = (PRE_CYC + post_cyc) * SPC
    v = np.asarray(v_win, np.float64)[:n_use]
    i = np.asarray(i_win, np.float64)[:n_use]
    vd, idc = decimate_pair(v, i, decim)
    fs2 = FS / decim
    spc2 = int(round(fs2 / F0))
    ev2 = PRE_CYC * spc2
    ft = transient_scalars(vd, idc, fs=fs2, post_cyc=post_cyc)
    g = VT.vi_geometry_ext(idc, vd, ev2, min(ev2 + 3 * spc2, idc.size))
    if dims == "light":
        vals = [ft[k] for k in LIGHT_NAMES] + [g[k] for k in LIGHT_VI]
        names = list(LIGHT_NAMES) + ["t" + k for k in LIGHT_VI]
    else:
        vals = [ft[k] for k in TRANS_NAMES] + [g[k] for k in VT.VI_NAMES]
        names = list(TRANS_NAMES) + ["t" + k for k in VT.VI_NAMES]
    return np.asarray(vals, np.float64), names
