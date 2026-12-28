# -*- coding: utf-8 -*-
"""稳态窗构建 + 稳态特征库（时域/频域/时-频/谐波/V-I 几何）。

对外主接口
----------
SteadyConfig                  : 稳态窗扫描与采样参数
on_threshold(p)               : 由 1 Hz 功率序列估计"关机/待机底噪"与"运行态"门限
scan_windows(v, i)            : 对整个片段扫描 1 s 窗，给出稳态掩码/功率族统计
window_features(v, i, ...)    : 单个稳态窗 -> 有序特征 dict + 2x128 周期平均波形
build_dataset(cfg, verbose)   : 遍历单负载片段 + 多负载稳态片段 -> 特征库
load_external_features(...)   : ★外部（T3 暂态）特征矩阵拼接接口，按 sample id 对齐
save_dataset / load_dataset   : 特征库落盘/读取（npz）

稳态判据（"剔除开/关暂态段"的实现）
----------------------------------
一个 1 s 窗被判为"稳态运行窗"需同时满足：
  1) 运行态：窗功率 P > on_threshold（= 关机底噪 + max(5 W, 15%)）——排除关机/待机窗；
  2) 窗内平稳：窗内 5 个 0.2 s 子块的功率变异系数 < cfg.within_rel_std_max（默认 3%）；
  3) 邻窗平稳：与左右相邻窗的功率相对差 < cfg.neighbor_dp_rel（默认 15%）——排除阶跃/斜坡；
  4) 电压有效（V_rms > 20 V，避免通道未接入）。
另记录 dominant 标记：|P - 该片段稳态功率中位数| / 中位数 <= cfg.dominant_dp_rel（默认 15%），
即任务书"与整段中位功率偏离 >15%"的口径。主库保留全部稳态运行窗（多档负荷的次要档位
也是合法的稳态运行态），dominant 作为元数据供"仅主档位"敏感性实验过滤。

特征分 8 组共 105 维（见 FEATURE_GROUPS / outputs/features/steady_feature_spec.md）：
  power(10) current(7) harm(44) tf(19) shape(5) wave(7) env(3) vi(9)
"""
from __future__ import annotations

import json
import os

import numpy as np

from .. import config as C
from ..io import loader as L
from ..utils import signal as S
from . import spectro as SP

# ============================================================ 特征清单

def _harmonic_names(n_harm: int = 15):
    out = []
    for k in range(2, n_harm + 1):
        out += [f"h{k}_ratio", f"h{k}_cos", f"h{k}_sin"]
    out += ["thd_i", "odd_even"]
    return out


FEATURE_GROUPS = {
    # 功率族（log 压缩，避免量纲支配距离；选择阶段可再筛）
    "power": ["logP", "logS", "logQ", "pf", "abs_pf", "q_over_s",
              "p_rel_std", "p_skew", "dp_ratio", "p_peak_rel"],
    # 电流电压标量与波形因子
    "current": ["logI", "logIpeak", "v_rms_pu", "crest_i", "form_i",
                "dc_ratio", "crest_v"],
    # 谐波：2~15 次相对基波幅值 + 时移不变相位（cos/sin）+ THD + 奇偶次比
    "harm": _harmonic_names(15),
    # 时-频：FFT 频带能量占比/谱熵 + 小波 5 层频带 + STFT 频带与调制指数
    "tf": ["band1", "band2", "band3", "band4", "band5", "band6", "spec_entropy",
           "w_d1", "w_d2", "w_d3", "w_d4", "w_d5", "w_a5",
           "stft_b1", "stft_b2", "stft_b3", "stft_b4", "stft_b5", "stft_mod"],
    # 频谱形态（频率轴 f/nyq 归一）
    "shape": ["sc_centroid", "sc_bandwidth", "sc_skew", "sc_flat", "sc_rolloff"],
    # 波形形态（整周期平均波形）
    "wave": ["zero_frac", "halfwave", "conduction_angle", "peak_phase",
             "cycle_rms_cv", "cycle_p_cv", "cyc_ok"],
    # 包络统计
    "env": ["env_mean_rel", "env_cv", "env_p95_rel"],
    # V-I 轨迹几何（I_rms/V_rms 双归一，无量纲）
    "vi": ["vi_major", "vi_minor", "vi_aspect", "vi_angle", "vi_symmetry",
           "vi_q1", "vi_q2", "vi_q3", "vi_q4"],
}
FEATURE_NAMES = [n for g in FEATURE_GROUPS.values() for n in g]
FEATURE_INDEX = {n: k for k, n in enumerate(FEATURE_NAMES)}

# 建模类别集合：单负载类别表 + 多负载片段里出现的冰箱（CLASS_GROUP 有定义）
TARGET_CLASSES = sorted(set(C.SINGLE_LOAD_CLASSES.values()) | {"冰箱"})


# ============================================================ 配置

class SteadyConfig:
    """稳态窗扫描/采样参数（全部可覆盖，便于敏感性实验）。"""

    def __init__(self, win_s: float = 1.0, step_s: float = 0.5, sub_win_s: float = 0.2,
                 within_rel_std_max: float = 0.03, neighbor_dp_rel: float = 0.15,
                 dominant_dp_rel: float = 0.15, on_floor_w: float = 8.0,
                 on_margin_w: float = 5.0,
                 max_win_single: int = 60, max_win_split: int = 20,
                 min_sep_s: float = 2.0, max_per_class: int = 250,
                 seed: int = 0):
        self.win_s = float(win_s)
        self.step_s = float(step_s)
        self.sub_win_s = float(sub_win_s)
        self.within_rel_std_max = float(within_rel_std_max)
        self.neighbor_dp_rel = float(neighbor_dp_rel)
        self.dominant_dp_rel = float(dominant_dp_rel)
        self.on_floor_w = float(on_floor_w)
        self.on_margin_w = float(on_margin_w)
        self.max_win_single = int(max_win_single)
        self.max_win_split = int(max_win_split)
        self.min_sep_s = float(min_sep_s)
        self.max_per_class = int(max_per_class)
        self.seed = int(seed)

    def to_dict(self):
        return {k: v for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d):
        obj = cls()
        for k, v in (d or {}).items():
            if hasattr(obj, k):
                setattr(obj, k, v)
        return obj


# ============================================================ 运行态门限

def on_threshold(p, floor_w: float = 8.0, margin_w: float = 5.0):
    """从 1 Hz 功率序列估计 (关机底噪 off_floor, 运行态门限 on_thr)。

    工程判据：本测量链路的关机/待机底噪在 1.7~5 W；若片段里存在小于 floor_w 的低功率窗
    （占比 >2%），则把低功率窗的 10 分位当作底噪，运行门限 = 底噪 + max(margin, 15%)；
    否则认为整段都处于运行态（如恒开的风扇/路由器），不设门限。
    """
    p = np.asarray(p, dtype=np.float64)
    p = p[np.isfinite(p)]
    if p.size == 0:
        return 0.0, 0.0
    low = p < floor_w
    if low.mean() > 0.02:
        off = float(np.percentile(p[low], 10))
        thr = off + max(margin_w, 0.15 * off)
    else:
        off, thr = 0.0, 0.0
    return off, thr


# ============================================================ 窗扫描

def _read_channel(path: str, ch: int):
    """读取单支路 V/I（容错：文件损坏返回 None）。"""
    try:
        z = L.load_npz(path, keys=[f"MCB{ch}_V", f"MCB{ch}_I"])
    except Exception:  # noqa: BLE001
        return None
    vk, ik = f"MCB{ch}_V", f"MCB{ch}_I"
    if vk not in z or ik not in z:
        return None
    v = np.asarray(z[vk], dtype=np.float64)
    i = np.asarray(z[ik], dtype=np.float64)
    n = min(v.size, i.size)
    return v[:n], i[:n]


def _cum(x):
    return np.concatenate(([0.0], np.cumsum(x)))


def scan_windows(v, i, fs: int = C.FS, cfg: SteadyConfig | None = None):
    """对整个片段按 win_s/step_s 扫描 1 s 窗，返回功率族统计与稳态掩码。"""
    cfg = cfg or SteadyConfig()
    n = min(v.size, i.size)
    win = int(round(cfg.win_s * fs))
    step = int(round(cfg.step_s * fs))
    sub = int(round(cfg.sub_win_s * fs))
    z = np.zeros(0)
    if n < win or win < 8:
        return {"starts": np.zeros(0, dtype=np.int64), "P": z, "Irms": z, "Vrms": z,
                "p_rel_std": z, "p_skew": z, "p_peak_rel": z, "steady": np.zeros(0, bool),
                "on": np.zeros(0, bool), "dominant": np.zeros(0, bool),
                "off_floor": 0.0, "on_thr": 0.0, "base_p": 0.0, "win": win, "step": step}
    v = v[:n]
    i = i[:n]
    c_vi, c_i2, c_v2 = _cum(v * i), _cum(i * i), _cum(v * v)
    starts = np.arange(0, n - win + 1, step, dtype=np.int64)
    e = starts + win
    P = (c_vi[e] - c_vi[starts]) / win
    Irms = np.sqrt(np.maximum(c_i2[e] - c_i2[starts], 0.0) / win)
    Vrms = np.sqrt(np.maximum(c_v2[e] - c_v2[starts], 0.0) / win)

    # 窗内子块功率（win 必须能被 sub 整除；1.0s/0.2s -> 5 块）
    nb = max(1, win // sub)
    blocks = np.zeros((starts.size, nb))
    for k in range(nb):
        a = np.minimum(starts + k * sub, n - 1)
        b = np.minimum(a + sub, n)
        blocks[:, k] = (c_vi[b] - c_vi[a]) / np.maximum(b - a, 1)
    mu = blocks.mean(axis=1)
    sd = blocks.std(axis=1)
    p_rel_std = sd / (np.abs(mu) + 1e-9)
    p_skew = np.array([SP.skewness(r) for r in blocks])
    p_peak_rel = blocks.max(axis=1) / (np.abs(mu) + 1e-9)

    off, thr = on_threshold(P, cfg.on_floor_w, cfg.on_margin_w)
    on = P > thr
    # 邻窗平稳：与左右窗功率相对差
    dp = np.zeros(starts.size)
    if starts.size > 1:
        dprev = np.abs(np.diff(P, prepend=P[0])) / (np.abs(P) + 1.0)
        dnext = np.abs(np.diff(P, append=P[-1])) / (np.abs(P) + 1.0)
        dp = np.maximum(dprev, dnext)
    steady = on & (p_rel_std < cfg.within_rel_std_max) & (dp < cfg.neighbor_dp_rel) & (Vrms > 20.0)
    if steady.any():
        base_p = float(np.median(P[steady]))
    elif on.any():
        base_p = float(np.median(P[on]))
    else:
        base_p = 0.0
    dev = np.abs(P - base_p) / (abs(base_p) + 1.0)
    dominant = steady & (dev <= cfg.dominant_dp_rel)
    return {"starts": starts, "P": P, "Irms": Irms, "Vrms": Vrms,
            "p_rel_std": p_rel_std, "p_skew": p_skew, "p_peak_rel": p_peak_rel,
            "blocks": blocks, "steady": steady, "on": on, "dominant": dominant,
            "dp": dp, "off_floor": off, "on_thr": thr, "base_p": base_p,
            "win": win, "step": step}


# ============================================================ 单窗特征

def window_features(v: np.ndarray, i: np.ndarray, P: float | None = None,
                    Irms: float | None = None, Vrms: float | None = None,
                    p_rel_std: float = 0.0, p_skew: float = 0.0,
                    p_peak_rel: float = 1.0, base_p: float = 0.0,
                    fs: int = C.FS):
    """单个稳态窗 -> (feat_dict[按 FEATURE_NAMES 顺序], cyc_i(128,), cyc_v(128,))。"""
    v = np.asarray(v, dtype=np.float64)
    i = np.asarray(i, dtype=np.float64)
    n = min(v.size, i.size)
    v, i = v[:n], i[:n]
    if Vrms is None:
        Vrms = S.rms(v)
    if Irms is None:
        Irms = S.rms(i)
    if P is None:
        P = float(np.mean(v * i))
    vc = v - v.mean()
    ic = i - i.mean()
    S_ = float(Vrms * Irms)
    Q = float(np.sqrt(max(S_ ** 2 - P ** 2, 0.0)))
    pf = float(P / S_) if S_ > 1e-9 else 0.0
    i_abs = np.abs(ic)
    i_peak = float(i_abs.max()) if i_abs.size else 0.0

    ca = SP.cycle_average(vc, ic)
    if ca["ok"]:
        cyc_i = ca["ic"] / (Irms + 1e-12)
        cyc_v = ca["vc"] / (Vrms + 1e-12)
    else:
        cyc_i = np.zeros(C.SPC)
        cyc_v = np.zeros(C.SPC)

    f = {}
    # ---- power
    f["logP"] = float(np.log10(max(P, 1e-3)))
    f["logS"] = float(np.log10(max(S_, 1e-3)))
    f["logQ"] = float(np.log10(abs(Q) + 0.1))
    f["pf"] = pf
    f["abs_pf"] = abs(pf)
    f["q_over_s"] = float(abs(Q) / (S_ + 1e-12))
    f["p_rel_std"] = SP._f(p_rel_std)
    f["p_skew"] = SP._f(p_skew)
    f["dp_ratio"] = SP._f((P - base_p) / (abs(base_p) + 1.0))
    f["p_peak_rel"] = SP._f(p_peak_rel)
    # ---- current
    f["logI"] = float(np.log10(max(Irms, 1e-4)))
    f["logIpeak"] = float(np.log10(max(i_peak, 1e-4)))
    f["v_rms_pu"] = SP._f(Vrms / 230.0)
    f["crest_i"] = SP._f(i_peak / (Irms + 1e-12))
    f["form_i"] = SP._f(Irms / (i_abs.mean() + 1e-12))
    f["dc_ratio"] = SP._f(i.mean() / (Irms + 1e-12))
    f["crest_v"] = SP._f(np.abs(vc).max() / (Vrms + 1e-12))
    # ---- harm
    f.update(SP.harmonic_feats(ca["ic"] if ca["ok"] else ic, 15))
    # ---- tf
    f.update(SP.band_feats(ic))
    f.update(SP.wavelet_feats(ic))
    f.update(SP.stft_feats(ic))
    # ---- shape
    f.update(SP.shape_feats(ic))
    # ---- wave
    wf = SP.waveform_feats(vc, ic, ca=ca)
    for k in ("zero_frac", "halfwave", "conduction_angle", "peak_phase",
              "cycle_rms_cv", "cycle_p_cv", "cyc_ok"):
        f[k] = wf[k]
    # ---- env
    f.update(SP.envelope_feats(ic))
    # ---- vi
    f.update(SP.vi_feats(vc, ic))
    feat = {k: f[k] for k in FEATURE_NAMES}
    return feat, cyc_i.astype(np.float32), cyc_v.astype(np.float32)


def feature_matrix(records):
    """list[dict] -> (X[n,F], feat_names)。"""
    names = FEATURE_NAMES
    X = np.zeros((len(records), len(names)), dtype=np.float64)
    for r, rec in enumerate(records):
        for k, nm in enumerate(names):
            X[r, k] = rec.get(nm, 0.0)
    return X, names


# ============================================================ 片段 -> 样本

def _split_label_to_classes(label: str):
    """多负载片段文件名里的活跃设备集合 -> 规范类名集合。

    'LED1~3' -> {LED照明}; '卧室空调' -> {空调}; '洗衣机+水泵' -> {洗衣机, 水泵}
    无法映射到 TARGET_CLASSES 的（路由器/显示器/苹果PD20 等配件）返回 None。
    """
    s = str(label).replace("～", "~")
    toks = [t for t in s.split("+") if t]
    out = set()
    for t in toks:
        t = t.strip()
        if not t:
            continue
        if t.startswith("LED"):
            out.add("LED照明")
            continue
        if t in ("卧室空调", "空调"):
            out.add("空调")
            continue
        if t == "电视机":
            t = "电视"
        cls = C.SINGLE_LOAD_CLASSES.get(t, t)
        if cls in TARGET_CLASSES:
            out.add(cls)
        else:
            return None
    return out or None


def _select_indices(idx, max_n: int):
    """在候选窗下标中均匀取最多 max_n 个（时间上等间隔）。"""
    idx = np.asarray(idx)
    if idx.size == 0:
        return idx
    if idx.size <= max_n:
        return idx
    sel = np.linspace(0, idx.size - 1, int(max_n))
    return np.unique(idx[np.round(sel).astype(int)])


def _process_segment(path, ch, cls, group, source, cfg: SteadyConfig, verbose=False):
    """处理一个片段 -> (records list, waveforms list, info dict)。"""
    data = _read_channel(path, ch)
    if data is None:
        return [], [], {"path": path, "status": "unreadable"}
    v, i = data
    sw = scan_windows(v, i, cfg=cfg)
    idx = np.where(sw["steady"])[0]
    max_n = cfg.max_win_single if source == "single" else cfg.max_win_split
    sel = _select_indices(idx, max_n)
    if sel.size and cfg.min_sep_s > 0:
        sep_steps = max(1, int(round(cfg.min_sep_s / max(cfg.step_s, 1e-6))))
        keep, last = [], -10 ** 9
        for j in sel:
            if j - last >= sep_steps:
                keep.append(j)
                last = j
        sel = np.asarray(keep, dtype=int)
    recs, waves = [], []
    win = sw["win"]
    for j in sel:
        s = int(sw["starts"][j])
        vw = v[s:s + win]
        iw = i[s:s + win]
        feat, cyc_i, cyc_v = window_features(
            vw, iw, P=float(sw["P"][j]), Irms=float(sw["Irms"][j]), Vrms=float(sw["Vrms"][j]),
            p_rel_std=float(sw["p_rel_std"][j]), p_skew=float(sw["p_skew"][j]),
            p_peak_rel=float(sw["p_peak_rel"][j]), base_p=float(sw["base_p"]))
        recs.append({"feat": feat, "cls": cls, "group": group, "source": source,
                     "path": path, "t_center": float(s) / C.FS + cfg.win_s / 2,
                     "p_w": float(sw["P"][j]), "dominant": bool(sw["dominant"][j]),
                     "v_rms": float(sw["Vrms"][j]), "i_rms": float(sw["Irms"][j])})
        waves.append((cyc_i, cyc_v))
    info = {"path": path, "status": "ok", "n_win": int(sw["starts"].size),
            "n_steady": int(idx.size), "n_used": int(sel.size),
            "off_floor": float(sw["off_floor"]), "on_thr": float(sw["on_thr"]),
            "base_p": float(sw["base_p"]), "n_dominant": int(sw["dominant"].sum())}
    if verbose:
        print(f"    [{source}] {os.path.basename(path)[:34]:36s} cls={cls:8s} "
              f"win={info['n_win']:>4d} steady={info['n_steady']:>4d} used={info['n_used']:>3d} "
              f"P~{sw['base_p']:.1f}W")
    return recs, waves, info


def _cap_per_class(records, waves, max_per_class: int, seed: int = 0):
    """按类别分层下采样，控制类别不平衡（类别内随机，seed 固定可复现）。"""
    if not records:
        return records, waves
    rng = np.random.default_rng(seed)
    by = {}
    for k, r in enumerate(records):
        by.setdefault(r["cls"], []).append(k)
    keep = []
    for cls, ks in by.items():
        ks = np.asarray(ks)
        if ks.size > max_per_class:
            ks = np.sort(rng.choice(ks, size=max_per_class, replace=False))
        keep.extend(ks.tolist())
    keep = np.sort(np.asarray(keep, dtype=int))
    return [records[k] for k in keep], [waves[k] for k in keep]


def build_dataset(cfg: SteadyConfig | None = None, verbose: bool = True):
    """构建稳态特征库（返回 dict，字段见模块 docstring）。"""
    cfg = cfg or SteadyConfig()
    records, waves, infos = [], [], []
    # 1) 单负载片段（25 个）
    for s in L.list_single_load_segments():
        cls = s["cls"]
        if cls not in TARGET_CLASSES:
            continue
        grp = "single:" + os.path.splitext(os.path.basename(s["path"]))[0]
        recs, wav, info = _process_segment(s["path"], s["channel"], cls, grp,
                                           "single", cfg, verbose)
        info["source"] = "single"
        info["label"] = s["label"]
        records.extend(recs); waves.extend(wav); infos.append(info)
    # 2) 多负载稳态片段（仅保留活跃设备集合可唯一映射到单一类别的片段）
    for m in L.list_multiload_split_segments():
        cls_set = _split_label_to_classes(m["label"])
        if not cls_set or len(cls_set) != 1:
            continue
        cls = next(iter(cls_set))
        grp = "split:" + m["session"] + "/" + m["stem"]
        recs, wav, info = _process_segment(m["path"], m["channel"], cls, grp,
                                           "split", cfg, verbose)
        info["source"] = "split"
        info["label"] = m["label"]
        records.extend(recs); waves.extend(wav); infos.append(info)
    records, waves = _cap_per_class(records, waves, cfg.max_per_class, cfg.seed)

    X, names = feature_matrix([r["feat"] for r in records])
    y = np.asarray([r["cls"] for r in records], dtype=object)
    group = np.asarray([r["group"] for r in records], dtype=object)
    source = np.asarray([r["source"] for r in records], dtype=object)
    path = np.asarray([r["path"] for r in records], dtype=object)
    t_center = np.asarray([r["t_center"] for r in records], dtype=np.float64)
    p_w = np.asarray([r["p_w"] for r in records], dtype=np.float64)
    v_rms = np.asarray([r["v_rms"] for r in records], dtype=np.float64)
    i_rms = np.asarray([r["i_rms"] for r in records], dtype=np.float64)
    dominant = np.asarray([r["dominant"] for r in records], dtype=bool)
    chunk = np.asarray([f"{r['group']}#{int(r['t_center'] // 10)}" for r in records], dtype=object)
    Xw = np.zeros((len(records), 2, C.SPC), dtype=np.float32)
    for k, (ci, cv) in enumerate(waves):
        Xw[k, 0] = ci
        Xw[k, 1] = cv
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X = np.clip(X, -1e6, 1e6)
    return {"X": X, "y": y, "feat_names": names, "group": group, "chunk": chunk,
            "source": source, "path": path, "t_center": t_center, "p_w": p_w,
            "v_rms": v_rms, "i_rms": i_rms, "dominant": dominant, "Xw": Xw,
            "info": infos, "cfg": cfg.to_dict()}


# ============================================================ 落盘 / 读取

def save_dataset(path: str, d: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(
        path,
        X=d["X"].astype(np.float64), y=d["y"].astype(str),
        feat_names=np.asarray(d["feat_names"], dtype=object),
        group=d["group"].astype(str), chunk=d["chunk"].astype(str),
        source=d["source"].astype(str), path=d["path"].astype(str),
        t_center=d["t_center"], p_w=d["p_w"], v_rms=d["v_rms"], i_rms=d["i_rms"],
        dominant=d["dominant"], Xw=d["Xw"],
        ids=d.get("ids", make_sample_ids(d)).astype(str),
        cfg_json=np.asarray(json.dumps(d.get("cfg", {}), ensure_ascii=False)),
        info_json=np.asarray(json.dumps(d.get("info", []), ensure_ascii=False)),
    )
    return path


def load_dataset(path: str):
    with np.load(path, allow_pickle=True) as z:
        d = {k: z[k] for k in z.keys()}
    d["feat_names"] = [str(x) for x in d["feat_names"].tolist()]
    d["y"] = np.asarray(d["y"], dtype=object)
    d["group"] = np.asarray(d["group"], dtype=object)
    d["chunk"] = np.asarray(d["chunk"], dtype=object)
    d["source"] = np.asarray(d["source"], dtype=object)
    d["path"] = np.asarray(d["path"], dtype=object)
    d["cfg"] = json.loads(str(d.pop("cfg_json", "{}")))
    d["info"] = json.loads(str(d.pop("info_json", "[]")))
    d["ids"] = np.asarray([str(x) for x in d.get("ids", [])], dtype=object)
    return d


# ============================================================ 特征文档

def feature_docs():
    """特征名 -> (含义, 归一化/量纲, 分组)，供生成 steady_feature_spec.md。"""
    d = {}
    power_doc = {
        "logP": ("窗有功 P 的 log10，压缩量纲", "log10(W)", "power"),
        "logS": ("视在功率 S=Vrms*Irms 的 log10", "log10(VA)", "power"),
        "logQ": ("无功 Q=sqrt(S^2-P^2) 的 log10(|Q|+0.1)", "log10(var)", "power"),
        "pf": ("功率因数 P/S（带符号，反送为负）", "[-1,1]", "power"),
        "abs_pf": ("|功率因数|", "[0,1]", "power"),
        "q_over_s": ("|Q|/S，无功占比", "[0,1]", "power"),
        "p_rel_std": ("窗内 5 个 0.2 s 子块功率的变异系数", "无量纲", "power"),
        "p_skew": ("窗内 0.2 s 子块功率偏度", "无量纲", "power"),
        "dp_ratio": ("(P - 片段稳态基值)/基值，(功率相对基线增量)", "无量纲", "power"),
        "p_peak_rel": ("子块最大功率/平均功率", "无量纲", "power"),
    }
    d.update(power_doc)
    d.update({
        "logI": ("窗电流 RMS 的 log10", "log10(A)", "current"),
        "logIpeak": ("窗电流峰值 |I|max 的 log10", "log10(A)", "current"),
        "v_rms_pu": ("电压 RMS 标幺值（/230V）", "无量纲", "current"),
        "crest_i": ("电流峰值因子 Ipk/Irms", "无量纲", "current"),
        "form_i": ("电流波形因子 Irms/mean|I|", "无量纲", "current"),
        "dc_ratio": ("电流直流分量/ Irms（含传感器零漂）", "无量纲", "current"),
        "crest_v": ("电压峰值因子 Vpk/Vrms", "无量纲", "current"),
    })
    for k in range(2, 16):
        d[f"h{k}_ratio"] = (f"{k} 次电流谐波幅值 / 基波幅值", "无量纲", "harm")
        d[f"h{k}_cos"] = (f"{k} 次谐波相对基波的时移不变相位差 cos", "[-1,1]", "harm")
        d[f"h{k}_sin"] = (f"{k} 次谐波相对基波的时移不变相位差 sin", "[-1,1]", "harm")
    d.update({
        "thd_i": ("电流总谐波畸变率（相对基波 RMS）", "无量纲", "harm"),
        "odd_even": ("奇次谐波能量 / 偶次谐波能量", "无量纲", "harm"),
        "band1": ("FFT 0-50 Hz 频带能量占比", "[0,1]", "tf"),
        "band2": ("FFT 50-150 Hz 频带能量占比", "[0,1]", "tf"),
        "band3": ("FFT 150-350 Hz 频带能量占比", "[0,1]", "tf"),
        "band4": ("FFT 350-750 Hz 频带能量占比", "[0,1]", "tf"),
        "band5": ("FFT 750-1500 Hz 频带能量占比", "[0,1]", "tf"),
        "band6": ("FFT 1500-3200 Hz 频带能量占比", "[0,1]", "tf"),
        "spec_entropy": ("归一化谱熵（能量分布的平坦程度）", "[0,1]", "tf"),
        "w_d1": ("db4 小波第 1 层细节（1600-3200 Hz）能量占比", "[0,1]", "tf"),
        "w_d2": ("db4 小波第 2 层细节（800-1600 Hz）能量占比", "[0,1]", "tf"),
        "w_d3": ("db4 小波第 3 层细节（400-800 Hz）能量占比", "[0,1]", "tf"),
        "w_d4": ("db4 小波第 4 层细节（200-400 Hz）能量占比", "[0,1]", "tf"),
        "w_d5": ("db4 小波第 5 层细节（100-200 Hz）能量占比", "[0,1]", "tf"),
        "w_a5": ("db4 小波第 5 层近似（0-100 Hz）能量占比", "[0,1]", "tf"),
        "stft_b1": ("STFT 0-50 Hz 平均能量占比", "[0,1]", "tf"),
        "stft_b2": ("STFT 50-150 Hz 平均能量占比", "[0,1]", "tf"),
        "stft_b3": ("STFT 150-350 Hz 平均能量占比", "[0,1]", "tf"),
        "stft_b4": ("STFT 350-750 Hz 平均能量占比", "[0,1]", "tf"),
        "stft_b5": ("STFT 750-3200 Hz 平均能量占比", "[0,1]", "tf"),
        "stft_mod": ("帧能量调制指数 std/mean（幅值起伏）", "无量纲", "tf"),
        "sc_centroid": ("谱质心 f/fnyq", "[0,1]", "shape"),
        "sc_bandwidth": ("谱带宽（以质心为二阶矩）", "无量纲", "shape"),
        "sc_skew": ("谱偏度", "无量纲", "shape"),
        "sc_flat": ("谱平坦度（几何均值/算术均值）", "[0,1]", "shape"),
        "sc_rolloff": ("谱滚降点（累计能量 85% 对应频率）", "[0,1]", "shape"),
        "zero_frac": ("|I| < 2% 峰值的采样点占比（导通死区）", "[0,1]", "wave"),
        "halfwave": ("半波不对称度 mean|i(t)+i(t+T/2)|/Irms", "无量纲", "wave"),
        "conduction_angle": ("平均周期波形中 |I|>10% 峰值的占比（导通角/2pi）", "[0,1]", "wave"),
        "peak_phase": ("平均周期波形峰值相位（/2pi，电压过零点为 0）", "[0,1]", "wave"),
        "cycle_rms_cv": ("逐周期 RMS 的变异系数", "无量纲", "wave"),
        "cycle_p_cv": ("逐周期有功的变异系数", "无量纲", "wave"),
        "cyc_ok": ("是否成功切出整周期（质量标志）", "{0,1}", "wave"),
        "env_mean_rel": ("Hilbert 包络均值/Irms", "无量纲", "env"),
        "env_cv": ("Hilbert 包络变异系数", "无量纲", "env"),
        "env_p95_rel": ("Hilbert 包络 95 分位/Irms", "无量纲", "env"),
        "vi_major": ("V-I 轨迹点云协方差主轴长（I/V 双归一后）", "无量纲", "vi"),
        "vi_minor": ("V-I 轨迹点云次轴长", "无量纲", "vi"),
        "vi_aspect": ("短轴/长轴（轨迹细长程度）", "[0,1]", "vi"),
        "vi_angle": ("主轴旋转角（/180deg）", "[-1,1]", "vi"),
        "vi_symmetry": ("i>0 与 i<0 面积比（正负半波对称性）", "[0,1]", "vi"),
        "vi_q1": ("V-I 平面第一象限点占比", "[0,1]", "vi"),
        "vi_q2": ("V-I 平面第二象限点占比", "[0,1]", "vi"),
        "vi_q3": ("V-I 平面第三象限点占比", "[0,1]", "vi"),
        "vi_q4": ("V-I 平面第四象限点占比", "[0,1]", "vi"),
    })
    return d


# ============================================================ ★外部暂态特征拼接接口

def load_external_features(path: str, sample_ids=None, id_key: str = "ids",
                           feat_key: str = "X", name_key: str | None = "feat_names"):
    """读取外部（如 T3 暂态特征）矩阵，并按 sample id 对齐到本特征库。

    参数
    ----
    path       : npz 路径，约定键 'ids'（与 make_sample_ids 生成的 id 一致）、
                 'X' 特征矩阵、'feat_names'（可选）外部特征名。
    sample_ids : 目标样本 id 数组（长度 = 本库样本数）。为 None 时按原顺序返回。
    id_key/feat_key/name_key : 键名，可覆盖以适配 T3 的命名。

    返回 (X_ext[n, F_ext], ext_names)。缺失样本填 0，由调用方决定是否用掩码。
    """
    with np.load(path, allow_pickle=True) as z:
        keys = set(z.keys())
        X = np.asarray(z[feat_key], dtype=np.float64)
        names = ([str(x) for x in z[name_key].tolist()]
                 if name_key and name_key in keys else [f"ext{k}" for k in range(X.shape[1])])
        ids = ([str(x) for x in z[id_key].tolist()] if id_key in keys else None)
    if sample_ids is None or ids is None:
        return X, names
    pos = {sid: k for k, sid in enumerate(ids)}
    out = np.zeros((len(sample_ids), X.shape[1]), dtype=np.float64)
    for r, sid in enumerate(sample_ids):
        j = pos.get(str(sid))
        if j is not None:
            out[r] = X[j]
    return out, names


def concat_feature_blocks(X: np.ndarray, names, X_ext: np.ndarray, ext_names):
    """把稳态特征与外部（暂态）特征沿列拼接，返回 (X_new, names_new)。"""
    X = np.asarray(X, dtype=np.float64)
    X_ext = np.asarray(X_ext, dtype=np.float64)
    Xn = np.hstack([X, X_ext])
    return Xn, list(names) + list(ext_names)


def make_sample_ids(d: dict):
    """构造样本 id（跨库对齐用）：group@t_center。"""
    return np.asarray([f"{g}@{t:.2f}" for g, t in zip(d["group"], d["t_center"])],
                      dtype=object)
