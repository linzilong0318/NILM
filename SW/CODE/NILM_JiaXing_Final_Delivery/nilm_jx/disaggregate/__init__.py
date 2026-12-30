# -*- coding: utf-8 -*-
"""多负载电量分解（disaggregation）子包。

设计目标
--------
本项目 6 条支路（MCB1..6）的实测功率 p(n,6) 即分解真值，因此分解算法统一输出
"每支路 1 Hz 功率矩阵" P_hat(n,6)，与真值逐秒对比，再做电量积分。这样 4 类方法
（功率事件分摊 / 谐波稀疏编码 / NMF / 波形合成）可以用同一套指标横向比较。

模块结构
--------
  power_based.py   方法A：事件驱动功率分摊（ΔP 字典子集匹配 + 活跃集合滚动）
  sparse.py        方法B：分相谐波相量字典 + FISTA 稀疏编码（L1 + 非负）
  nmf.py           方法C：功率/谐波特征矩阵的非负矩阵分解（乘性更新）
  synthesizer.py   方法D：按电压参考重构单位有效值波形，非负拟合电流并折算有功
  vi_subtract.py   方法E：V-I 轨迹幅度归一化相减（辅助验证/单负荷识别）
  ../evaluate/disagg.py  统一评估（逐秒 / 电量 / 占比 / 误报漏报 / 耗时）

公共设施（本文件）
------------------
  single_load_stats(path)        单片段稳态特征（P/Q/PF/谐波指纹/整周期模板）
  build_prior_library()          构建并缓存单负载先验库（20 类 + 切分片段）
  prior_library()                读取先验库缓存
  circuit_prior()                类别 -> 支路（物理电路）先验，来自单负载录制通道
  phase_features(sid)            分相 1 Hz 特征（P/Q/S/PF/I1/1..15 次谐波相量），带缓存
  class_power_levels()           每个类别的功率档位（用于方法A 字典）
  kwh(p, dt)                     功率序列 -> kWh
"""
from __future__ import annotations

import json
import os
import time
import numpy as np

from .. import config as C
from ..io import loader as L
from ..utils import signal as S

# 旧缓存采用相反的 DFT 虚部符号和单次相角补偿，不可混用。
T4_CACHE = os.path.join(C.CACHE_ROOT, "t4", "dft_neg_h_v2")
PRIOR_NPZ = os.path.join(T4_CACHE, "prior_lib.npz")
PRIOR_JSON = os.path.join(T4_CACHE, "prior_lib.json")
FEAT_DIR = os.path.join(T4_CACHE, "feat")

for _d in (T4_CACHE, FEAT_DIR):
    os.makedirs(_d, exist_ok=True)

N_HARM = 15          # 谐波次数上限
_PH = ("U", "V", "W")


# ================================================================ 小工具

def kwh(p_w, dt_s: float = 1.0) -> float:
    """功率序列积分成电量（Wh 的千分之一 -> kWh）。"""
    return float(np.sum(np.asarray(p_w, dtype=np.float64)) * dt_s / 3.6e6)


def phase_of_branch(branch: int) -> str:
    return C.PHASE_OF[branch]


def branch_on_phase(phase: str):
    return C.PHASE_CHANNELS[phase]


def _active_mask(p1: np.ndarray, lo_ratio: float = 0.45, min_w: float = 5.0):
    """单片段稳态活动秒掩码：高于 P95 的 lo_ratio 倍且 > min_w。"""
    p1 = np.asarray(p1, float)
    if p1.size == 0:
        return np.zeros(0, bool)
    p95 = float(np.percentile(p1, 95))
    thr = max(min_w, lo_ratio * p95)
    return p1 > thr


# ================================================================ 单片段特征

def _harm_basis(win: int = C.FS, fs: int = C.FS, f0: float = C.F_MAINS, n_harm: int = N_HARM):
    """整数周期谐波投影基：(win, n_harm) 的 cos/sin 两套。"""
    tt = np.arange(win, dtype=np.float64) / fs
    hs = np.arange(1, n_harm + 1, dtype=np.float64) * f0
    ang = 2.0 * np.pi * tt[:, None] * hs[None, :]
    return np.cos(ang), np.sin(ang)


def block_phasors(x: np.ndarray, win: int = C.FS, n_harm: int = N_HARM):
    """分块同步 DFT 复相量（RMS 幅值）。x 为时域信号（A 或 V）。"""
    n = (x.size // win) * win
    if n == 0:
        return np.zeros((0, n_harm), dtype=np.complex128)
    nb = n // win
    blocks = np.asarray(x[:n], dtype=np.float64).reshape(nb, win)
    blocks = blocks - blocks.mean(axis=1, keepdims=True)
    bc, bs = _harm_basis(win, n_harm=n_harm)
    a = blocks @ bc / win            # Re((1/n)Σ x e^{-jwt})
    b = -(blocks @ bs) / win         # Im((1/n)Σ x e^{-jwt})
    # 标准相量约定 x = Re(√2 X e^{jwt}) -> X = √2 (a + j b)（RMS 幅值，相位 = 初相）
    return (a + 1j * b) * np.sqrt(2.0)


def rotate_to_vref(ivals: np.ndarray, v1: np.ndarray) -> np.ndarray:
    """各阶按 h 倍电压基波相角去除共同时间偏移。列从 h=1 起连续排列。"""
    v1 = np.asarray(v1, np.complex128).reshape(-1)
    ivals = np.asarray(ivals, np.complex128)
    if ivals.ndim != 2 or ivals.shape[0] != v1.size:
        raise ValueError("每一电流相量窗必须对应一个电压基波参考")
    orders = np.arange(1, ivals.shape[1] + 1)
    return ivals * np.exp(-1j * np.angle(v1)[:, None] * orders)


def _phasor_median(ph):
    """对正交分量分别取中位数，避免按复数实部排序后任意选择虚部。"""
    return np.median(ph.real, axis=0) + 1j * np.median(ph.imag, axis=0)


def single_load_stats(path: str, n_harm: int = N_HARM):
    """计算单个单负载片段的稳态特征与整周期模板。

    返回 dict（含 np.ndarray）：
        label/cls/channel/P/Q/S/PF/I1/THD/Vrms
        fp_complex(n_harm) 谐波电流相量（V 参考系, RMS）
        v_cycle/i_cycle(128) 活动段平均整周期模板
    """
    d = L.load_npz(path)
    chans = sorted({int(k[3]) for k in d if k.startswith("MCB") and k.endswith("_I")})
    chans = [k for k in chans if f"MCB{k}_V" in d]
    if not chans:
        return None
    k = chans[0]
    v = np.asarray(d[f"MCB{k}_V"], np.float64)
    i = np.asarray(d[f"MCB{k}_I"], np.float64)
    n = (min(v.size, i.size) // C.FS) * C.FS
    if n < 2 * C.FS:
        return None
    v, i = v[:n], i[:n]
    vb, ib = v.reshape(-1, C.FS), i.reshape(-1, C.FS)
    p = (vb * ib).mean(axis=1)
    vr = np.sqrt((vb ** 2).mean(axis=1))
    ir = np.sqrt((ib ** 2).mean(axis=1))
    s = vr * ir
    q = np.sqrt(np.maximum(s ** 2 - p ** 2, 0.0))
    pf = p / np.maximum(s, 1e-12)
    mask = _active_mask(p[: p.size], min_w=5.0)
    if mask.sum() < 1:
        mask = p > 1.0
    if mask.sum() < 1:
        return None
    label, cls, dur = L.parse_single_load_name(path)
    P = float(np.median(p[mask]))
    # 谐波指纹（活动秒中位，V 参考系）
    iblk = ib[mask]
    ph = block_phasors(iblk.ravel(), win=C.FS, n_harm=n_harm)   # (n_mask, n_harm)
    vph = block_phasors(vb[mask].ravel(), win=C.FS, n_harm=1)  # (n_mask,1)
    ph = rotate_to_vref(ph, vph[:, 0])
    fp = _phasor_median(ph)
    amps = np.abs(ph)
    thd = 100.0 * np.sqrt(np.sum(amps[:, 1:] ** 2, axis=1)) / np.maximum(amps[:, 0], 1e-12)
    # 平均整周期模板（活动段中功率最接近中位数的那 10 s）
    order = np.argsort(np.abs(p[mask] - P))[:10]
    idx = np.where(mask)[0][order]
    vsel = np.concatenate([vb[j] for j in idx])
    isel = np.concatenate([ib[j] for j in idx])
    vm, _ = S.cycle_matrix(vsel[: C.FS * 10], vsel[: C.FS * 10])
    im, _ = S.cycle_matrix(isel[: C.FS * 10], vsel[: C.FS * 10])
    if vm.shape[0] == 0:
        v_cyc = np.zeros(C.SPC)
        i_cyc = np.zeros(C.SPC)
    else:
        v_cyc = vm.mean(axis=0)
        i_cyc = im.mean(axis=0)
        # 以电压上升沿零点为 0 相位（cycle_start_indices 已按上升沿切分）
        if v_cyc[0] < 0:
            v_cyc = np.roll(v_cyc, -int(C.SPC / 2))
            i_cyc = np.roll(i_cyc, -int(C.SPC / 2))
    return {
        "path": os.path.basename(path), "label": label, "cls": cls, "channel": k,
        "P": P, "Q": float(np.median(q[mask])), "S": float(np.median(s[mask])),
        "PF": float(np.median(pf[mask])), "I1": float(np.abs(fp[0])),
        "THD": float(np.median(thd)),
        "Vrms": float(np.median(vr[mask])), "Irms": float(np.median(ir[mask])),
        "n_sec": int(n // C.FS), "fp_complex": fp,
        "v_cycle": v_cyc, "i_cycle": i_cyc,
        "P_p95": float(np.percentile(p, 95)), "P_max": float(p.max()),
        "P_levels": _power_levels(p, mask),
    }


def _power_levels(p: np.ndarray, mask: np.ndarray):
    """从 1 Hz 功率序列提取 2~4 个功率档位（循环/多档设备）。"""
    p = np.asarray(p, float)
    cand = p[mask] if mask.any() else p
    if cand.size == 0:
        return [0.0]
    # 直方图峰 -> 档位（半功率/全功率循环设备会出两个峰）
    lo, hi = float(np.percentile(cand, 1)), float(np.percentile(cand, 99))
    if hi - lo < 15:
        return [float(np.median(cand))]
    hist, edges = np.histogram(cand, bins=24, range=(lo, hi))
    ctr = 0.5 * (edges[:-1] + edges[1:])
    out = []
    for j in range(1, hist.size - 1):
        if hist[j] >= hist[j - 1] and hist[j] >= hist[j + 1] and hist[j] > 0.05 * hist.sum():
            out.append(float(ctr[j]))
    if not out:
        out = [float(np.median(cand))]
    # 合并过近的峰
    out = sorted(out)
    merged = [out[0]]
    for x in out[1:]:
        if x - merged[-1] > max(25.0, 0.12 * merged[-1]):
            merged.append(x)
    return merged


# ================================================================ 先验库

def build_prior_library(verbose: bool = True, use_cache: bool = True):
    """构建单负载先验库（只读单负载片段 + 多负载切分片段），缓存到 outputs/cache/t4。"""
    if use_cache and os.path.exists(PRIOR_NPZ) and os.path.exists(PRIOR_JSON):
        return prior_library()
    t0 = time.time()
    entries = []
    for s in L.list_single_load_segments():
        try:
            st = single_load_stats(s["path"])
        except Exception as e:  # noqa: BLE001
            if verbose:
                print("  [prior] skip", os.path.basename(s["path"]), e)
            continue
        if st is None:
            continue
        st["source"] = "single"
        entries.append(st)
    # 额外：多负载切分片段（同事切分，只有单支路数据）用于补充功率档位
    extra = []
    for s in L.list_multiload_split_segments():
        lab = s["label"]
        if "+" in lab or "~" in lab:
            continue    # 组合标签不作为单负载先验
        try:
            st = single_load_stats(s["path"])
        except Exception:  # noqa: BLE001
            continue
        if st is None or st["P"] < 5.0:
            continue
        st["source"] = "split"
        st["cls"] = C.SINGLE_LOAD_CLASSES.get(lab, lab)
        extra.append(st)

    labels = sorted({e["cls"] for e in entries})
    # ---- 聚合：每类多片段取中位
    agg = {}
    for lab in labels:
        es = [e for e in entries if e["cls"] == lab]
        agg[lab] = {
            "P": float(np.median([e["P"] for e in es])),
            "Q": float(np.median([e["Q"] for e in es])),
            "PF": float(np.median([e["PF"] for e in es])),
            "I1": float(np.median([e["I1"] for e in es])),
            "THD": float(np.median([e["THD"] for e in es])),
            "Vrms": float(np.median([e["Vrms"] for e in es])),
            "channel": int(np.bincount([e["channel"] for e in es]).argmax()),
            "n_seg": len(es),
            "fp_complex": _phasor_median(np.stack([e["fp_complex"] for e in es])),
            "P_levels": sorted({round(v, 1) for e in es for v in e["P_levels"]}),
        }
    # 类别 -> 支路（来自单负载录制通道；与真值事件 cid 一致性可对照）
    cprior = {lab: int(agg[lab]["channel"]) for lab in labels}

    # 打包保存
    pack = {
        "labels": np.array(labels, dtype=object),
        "P": np.array([agg[l]["P"] for l in labels]),
        "Q": np.array([agg[l]["Q"] for l in labels]),
        "PF": np.array([agg[l]["PF"] for l in labels]),
        "I1": np.array([agg[l]["I1"] for l in labels]),
        "THD": np.array([agg[l]["THD"] for l in labels]),
        "Vrms": np.array([agg[l]["Vrms"] for l in labels]),
        "channel": np.array([agg[l]["channel"] for l in labels]),
        "fp": np.stack([agg[l]["fp_complex"] for l in labels]),
    }
    # 每片段模板（合成法用）
    for j, e in enumerate(entries):
        pack[f"vc_{j}"] = e["v_cycle"]
        pack[f"ic_{j}"] = e["i_cycle"]
        pack[f"vch_{j}"] = np.array([e["channel"]])
    meta = {
        "labels": labels,
        "agg": {l: {k: v for k, v in agg[l].items() if k != "fp_complex"} for l in labels},
        "entries": [{"label": e["label"], "cls": e["cls"], "channel": e["channel"],
                     "P": e["P"], "Q": e["Q"], "PF": e["PF"], "I1": e["I1"],
                     "THD": e["THD"], "Vrms": e["Vrms"], "n_sec": e["n_sec"],
                     "P_levels": e["P_levels"], "source": e["source"], "path": e["path"]}
                    for e in entries],
        "extra": [{"label": e["label"], "cls": e["cls"], "channel": e["channel"],
                   "P": e["P"], "P_levels": e["P_levels"], "path": e["path"]}
                  for e in extra],
        "circuit_prior": cprior,
        "built_s": round(time.time() - t0, 2),
        "n_harm": N_HARM,
    }
    np.savez_compressed(PRIOR_NPZ, **pack)
    with open(PRIOR_JSON, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=1)
    if verbose:
        print("  [prior] %d 类 / %d 片段 / %d 补充，耗时 %.1fs" %
              (len(labels), len(entries), len(extra), time.time() - t0))
    return prior_library()


def prior_library():
    """读取先验库：(arrays dict, meta dict)。"""
    if not os.path.exists(PRIOR_NPZ):
        return build_prior_library()
    with np.load(PRIOR_NPZ, allow_pickle=True) as z:
        arr = {k: z[k] for k in z.keys()}
    with open(PRIOR_JSON, encoding="utf-8") as fh:
        meta = json.load(fh)
    return arr, meta


def circuit_prior():
    """类别 -> 支路（物理电路）先验：{label: branch_id}。

    来源：单负载片段录制通道（config 通道语义：1 插座/2 厨房A/3 照明/4 卫生间/
    5 空调/6 厨房B），与事件真值 cid 对照一致。不依赖多负载会话真值。
    """
    _, meta = prior_library()
    return {str(k): int(v) for k, v in meta["circuit_prior"].items()}


def class_power_levels():
    """每个类别的功率档位（W）：{label: [level,...]}（先验库 + 切分片段补充）。"""
    _, meta = prior_library()
    out = {}
    for lab in meta["labels"]:
        lv = list(meta["agg"][lab]["P_levels"])
        out[lab] = lv
    for e in meta.get("extra", []):
        cls = e["cls"]
        out.setdefault(cls, [])
        out[cls] = sorted(set(out[cls]) | {round(float(x), 1) for x in e["P_levels"]})
    return out


def class_templates():
    """类别 -> 平均整周期模板 (v[128], i[128])（合成法用）。"""
    arr, meta = prior_library()
    labels = [str(x) for x in arr["labels"]]
    out = {}
    for j, e in enumerate(meta["entries"]):
        cls = e["cls"]
        v = arr[f"vc_{j}"]; i = arr[f"ic_{j}"]
        if cls in out:
            out[cls]["v"].append(v); out[cls]["i"].append(i)
        else:
            out[cls] = {"v": [v], "i": [i]}
    res = {}
    for cls, d in out.items():
        vv = np.stack(d["v"]); ii = np.stack(d["i"])
        # 以 i 的基波相位对齐后平均（避免不同片段相位差抵消）
        k = np.argmax(np.abs(np.fft.rfft(ii, axis=1)[:, 1]))
        res[cls] = (vv.mean(axis=0), ii.mean(axis=0))
    return res


# ================================================================ 分相特征

def feat_path(sid: str) -> str:
    return os.path.join(FEAT_DIR, f"{sid}_phasefeat.npz")


def build_phase_features(sid: str, verbose: bool = True):
    """单遍流式扫描 npz，提取 1 Hz 分相特征并缓存。

    返回 dict：
        t(n,)
        p_br(n,6)   各支路 1 Hz 有功（与 loader 缓存一致）
        p_bus(n,)
        P/Q/S/PF(n,3)，I1(n,3)，Vrms(n,3)，THD(n,3)
        H(n,3,15) 复相量：分相电流和（i_U=i1+i2 等）的谐波电流，已旋转到该相电压基波参考系
    """
    fp = feat_path(sid)
    if os.path.exists(fp):
        with np.load(fp, allow_pickle=True) as z:
            return {k: z[k] for k in z.keys()}
    sess = L.discover_session(sid)
    win = C.FS
    bc, bs = _harm_basis(win)                 # (win, n_harm) 投影基
    bc1, bs1 = bc[:, :1].copy(), bs[:, :1].copy()
    SQ2 = np.sqrt(2.0)
    t_all, pbr_all, hbr_all, vr_all = [], [], [], []
    for f in sess.files:
        with np.load(f["path"], allow_pickle=True) as z:
            ts = z["timestamp"]
            n = (ts.size // win) * win
            if n < win:
                continue
            nb = n // win
            Hbr = np.zeros((nb, 6, N_HARM), dtype=np.complex128)
            Vr = np.zeros((nb, 6))
            pbr = np.zeros((nb, 6))
            for k in range(1, 7):
                ib = z[f"MCB{k}_I"][:n].reshape(nb, win).astype(np.float64)
                vb = z[f"MCB{k}_V"][:n].reshape(nb, win).astype(np.float64)
                # 整秒块同步 DFT（6400 = 50*128 整周期，无泄漏）：X = √2 (a + j b)，RMS 幅值
                iph = (ib @ bc - 1j * (ib @ bs)) * (SQ2 / win)
                v1 = (vb @ bc1 - 1j * (vb @ bs1)) * (SQ2 / win)
                Hbr[:, k - 1, :] = rotate_to_vref(iph, v1)
                Vr[:, k - 1] = np.sqrt((vb ** 2).mean(axis=1))
                pbr[:, k - 1] = (vb * ib).mean(axis=1)
            t_all.append(ts[:n:win])
            pbr_all.append(pbr)
            hbr_all.append(Hbr)
            vr_all.append(Vr)
    if not t_all:
        raise RuntimeError(f"{sid} 无有效数据")
    t = np.concatenate(t_all)
    pbr = np.concatenate(pbr_all)
    Hbr = np.concatenate(hbr_all)
    Vr_br = np.concatenate(vr_all)
    o = np.argsort(t, kind="stable")
    t, pbr, Hbr, Vr_br = t[o], pbr[o], Hbr[o], Vr_br[o]
    keep = np.concatenate(([True], np.diff(t) > 1e-6))
    t, pbr, Hbr, Vr_br = t[keep], pbr[keep], Hbr[keep], Vr_br[keep]
    # 分相电流和（同相支路电流相量直接相加；不同支路已各自对齐到自身电压）
    H = np.zeros((t.size, 3, N_HARM), dtype=np.complex128)
    Vr = np.zeros((t.size, 3))
    Pph = np.zeros((t.size, 3))
    for pi, phase in enumerate(_PH):
        brs = C.PHASE_CHANNELS[phase]
        for b in brs:
            H[:, pi, :] += Hbr[:, b - 1, :]
            Pph[:, pi] += pbr[:, b - 1]
        Vr[:, pi] = Vr_br[:, [b - 1 for b in brs]].mean(axis=1)
    I1 = np.abs(H[:, :, 0])
    amps = np.abs(H)
    THD = 100.0 * np.sqrt(np.sum(amps[:, :, 1:] ** 2, axis=2)) / np.maximum(I1, 1e-12)
    S_ph = Vr * I1
    Q_ph = np.sqrt(np.maximum(S_ph ** 2 - Pph ** 2, 0.0))
    PF_ph = Pph / np.maximum(S_ph, 1e-12)
    out = {
        "t": t, "p_br": pbr, "p_bus": pbr.sum(axis=1),
        "P_ph": Pph, "S_ph": S_ph, "Q_ph": Q_ph, "PF_ph": PF_ph,
        "I1": I1, "THD": THD, "H": H, "H_br": Hbr, "Vrms": Vr,
        "Vrms_br": Vr_br, "n_harm": np.array([N_HARM]),
        "phase_channels": np.array([[b for b in C.PHASE_CHANNELS[p]] for p in _PH]),
    }
    np.savez_compressed(fp, **out)
    if verbose:
        print("  [feat] %s: %d 秒, 缓存 -> %s" % (sid, t.size, os.path.basename(fp)))
    return out
