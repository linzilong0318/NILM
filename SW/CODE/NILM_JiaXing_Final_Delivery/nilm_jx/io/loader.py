# -*- coding: utf-8 -*-
"""数据读取层：会话索引、npz 读取、总线合成、功率序列缓存。

关键约定（务必保持）
--------------------
* npz 通道列：MCB{k}_V / MCB{k}_I，k=1..6；另有 UaN_I/UbN_I/UcN_I 为同相内 KCL 电流和。
* 第 7 号通道「备用」不落盘，总线由 6 条支路合成：
    - 单相等效总线电流 i_bus = sum_k i_k          （manifest 规定的工程口径）
    - 总线有功        p_bus = sum_k p_k            （逐支路算功率再相加，物理可加）
    - 总线电压参考    v_bus = v_1                  （1 号支路所在 U 相）
* 三相互相瞬时电流不可直接相加，跨相分析请用 p_bus / 分相电流。
* 通道未接入时 V 恒 0、I 为标定偏置，valid 掩码标记。
"""
from __future__ import annotations

import os
import glob
import json
import functools
import numpy as np

from .. import config as C

# ------------------------------------------------------------------ 数据结构

class SessionIndex:
    """一个采集批次（会话）的索引。"""

    def __init__(self, session_id: str, dirpath: str, files, manifest=None):
        self.session_id = session_id
        self.dirpath = dirpath
        self.files = files            # [{"path","t0","t1","rows"}]
        self.manifest = manifest or {}
        self.fs = int(self.manifest.get("fs", C.FS))
        self._t0 = np.array([f["t0"] for f in self.files], dtype=float)
        self._t1 = np.array([f["t1"] for f in self.files], dtype=float)

    # ---- 基本属性
    @property
    def t_start(self) -> float:
        return float(self._t0.min())

    @property
    def t_end(self) -> float:
        return float(self._t1.max())

    @property
    def duration_s(self) -> float:
        return self.t_end - self.t_start

    @property
    def total_rows(self) -> int:
        return int(sum(f["rows"] for f in self.files))

    def __repr__(self) -> str:
        return (f"SessionIndex({self.session_id}, files={len(self.files)}, "
                f"dur={self.duration_s:.0f}s, rows={self.total_rows})")

    # ---- 窗口定位
    def locate(self, t0: float, t1: float):
        """返回与 [t0,t1] 有交集的文件下标列表。"""
        idx = np.where((self._t1 >= t0) & (self._t0 <= t1))[0]
        return [int(i) for i in idx]

    def read_window(self, t0: float, t1: float, channels=("bus",)) -> dict:
        """按时间窗读取（跨 npz 文件自动拼接）。"""
        return read_window(self, t0, t1, channels)


# ------------------------------------------------------------------ 索引构建

def _read_manifest(dirpath: str):
    cands = glob.glob(os.path.join(dirpath, "manifest_*.json"))
    if not cands:
        return {}
    # 取 session_start 与目录名最接近的一个
    best = sorted(cands)[0]
    try:
        return json.load(open(best, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _build_files(dirpath: str):
    files = []
    for p in sorted(glob.glob(os.path.join(dirpath, "*.npz"))):
        base = os.path.basename(p)[:-4]
        parts = base.split("_")
        # 形如 MCB_NB2LE_80ZT_20261127_132048_108_941_20261127_132542_148_xxx
        ts_parts = [s for s in parts if s.isdigit()]
        if len(ts_parts) >= 12:
            t0 = _stamp_to_epoch(ts_parts[6:10])
            t1 = _stamp_to_epoch(ts_parts[12:16]) if len(ts_parts) >= 16 else t0
        else:
            t0 = t1 = 0.0
        try:
            with np.load(p, allow_pickle=True) as z:
                ts = z["timestamp"]
                if ts.size:
                    t0 = float(ts[0]) if t0 == 0.0 else t0
                    t1 = float(ts[-1]) if t1 == 0.0 else t1
                rows = int(ts.size)
        except Exception:  # noqa: BLE001
            continue
        files.append({"path": p, "t0": t0, "t1": t1, "rows": rows})
    files.sort(key=lambda d: d["t0"])
    return files


def _stamp_to_epoch(dt_parts):
    """'20261127','132048','108','941' -> epoch 秒（本地时区）。"""
    try:
        import datetime as _dt
        date_s = dt_parts[0]
        hms = dt_parts[1]
        ms = dt_parts[3]
        y, mo, d = int(date_s[:4]), int(date_s[4:6]), int(date_s[6:8])
        hh, mm, ss = int(hms[:2]), int(hms[2:4]), int(hms[4:6])
        micro = int(ms) * 1000
        naive = _dt.datetime(y, mo, d, hh, mm, ss, micro)
        return naive.timestamp()
    except Exception:  # noqa: BLE001
        return 0.0


@functools.lru_cache(maxsize=32)
def discover_session(session_id: str) -> SessionIndex:
    dirpath = C.MULTILOAD_SESSIONS[session_id]
    manifest = _read_manifest(dirpath)
    files = _build_files(dirpath)
    return SessionIndex(session_id, dirpath, files, manifest)


def discover_sessions():
    """返回 {session_id: SessionIndex}，仅含非空会话。"""
    out = {}
    for sid in C.MULTILOAD_SESSIONS:
        try:
            s = discover_session(sid)
        except Exception:  # noqa: BLE001
            continue
        if s.files:
            out[sid] = s
    return out


# ------------------------------------------------------------------ 单负载片段

def parse_single_load_name(fname: str):
    """'洗衣机含水泵_2159s.npz' -> ('洗衣机含水泵', '洗衣机', 2159)"""
    stem = os.path.basename(fname)
    if stem.endswith(".npz"):
        stem = stem[:-4]
    parts = stem.rsplit("_", 1)
    name = parts[0]
    dur = None
    if len(parts) == 2 and parts[1].endswith("s"):
        try:
            dur = int(float(parts[1][:-1]))
        except ValueError:
            dur = None
    cls = C.SINGLE_LOAD_CLASSES.get(name, name)
    return name, cls, dur


def list_single_load_segments():
    """单负载切分片段清单。"""
    out = []
    for p in sorted(glob.glob(os.path.join(C.SINGLE_LOAD_DIR, "*.npz"))):
        name, cls, dur = parse_single_load_name(p)
        ch = _peek_channel(p)
        out.append({
            "path": p, "label": name, "cls": cls, "group": C.CLASS_GROUP.get(cls, "其他"),
            "duration_hint_s": dur, "channel": ch,
        })
    return out


def _peek_channel(path: str):
    """从 npz 里找出实际有数据的 MCB 通道号。"""
    try:
        with np.load(path, allow_pickle=True) as z:
            for k in z.keys():
                if k.endswith("_I"):
                    return int(k[3:4])
    except Exception:  # noqa: BLE001
        pass
    return None


def list_multiload_split_segments():
    """同事切分的多负载稳态片段（每个文件只含单支路数据）。"""
    out = []
    if not os.path.isdir(C.MULTILOAD_SPLIT_DIR):
        return out
    for d in sorted(os.listdir(C.MULTILOAD_SPLIT_DIR)):
        dd = os.path.join(C.MULTILOAD_SPLIT_DIR, d)
        if not os.path.isdir(dd):
            continue
        for p in sorted(glob.glob(os.path.join(dd, "*.npz"))):
            stem = os.path.basename(p)[:-4]
            # 形如 'LED1~3_CH3_120s_2' / '洗衣机_CH4_94s'
            label, ch, dur = _parse_split_name(stem)
            out.append({"path": p, "session": d, "label": label, "channel": ch,
                        "duration_s": dur, "stem": stem})
    return out


def _parse_split_name(stem: str):
    parts = stem.split("_")
    label = parts[0] if parts else stem
    ch = None
    dur = None
    for s in parts[1:]:
        if s.startswith("CH") and s[2:].isdigit():
            ch = int(s[2:])
        elif s.endswith("s") and s[:-1].isdigit():
            dur = int(s[:-1])
    return label, ch, dur


# ------------------------------------------------------------------ npz 读取

def load_npz(path: str, keys=None):
    """读取单个 npz，返回 dict of ndarray。"""
    with np.load(path, allow_pickle=True) as z:
        if keys is None:
            return {k: z[k] for k in z.keys()}
        return {k: z[k] for k in keys if k in z.keys()}


def _empty_window():
    return {"t": np.zeros(0), "v": np.zeros(0), "i": np.zeros(0)}


def read_window(sess: SessionIndex, t0: float, t1: float, channels=("bus",)) -> dict:
    """读取会话在 [t0,t1] 内的波形。

    返回 dict：
        t   : 时间戳（秒）
        bus : {"v","i"}   合成总线（单相等效口径）
        ch1..ch6 : {"v","i"} 各支路
        phaseU/V/W : 同相电流和（若 UaN_I 存在）
    """
    idxs = sess.locate(t0, t1)
    out = {}
    for i in idxs:
        f = sess.files[i]
        with np.load(f["path"], allow_pickle=True) as z:
            ts = z["timestamp"]
            m = (ts >= t0) & (ts <= t1)
            if not m.any():
                continue
            seg = {"t": ts[m]}
            seg["_ch"] = {}
            for k in range(1, 7):
                vk, ik = f"MCB{k}_V", f"MCB{k}_I"
                if vk in z.keys() and ik in z.keys():
                    seg["_ch"][k] = (z[vk][m], z[ik][m])
            for pk in ("UaN_I", "UbN_I", "UcN_I"):
                if pk in z.keys():
                    seg[pk] = z[pk][m]
        out.setdefault("_parts", []).append(seg)

    parts = out.pop("_parts", [])
    if not parts:
        res = {"t": np.zeros(0)}
        return res
    res = {"t": np.concatenate([p["t"] for p in parts])}
    # 支路
    for k in range(1, 7):
        vs, is_ = [], []
        for p in parts:
            if k in p["_ch"]:
                v, i = p["_ch"][k]
                vs.append(v); is_.append(i)
        if vs:
            res[f"ch{k}"] = {"v": np.concatenate(vs), "i": np.concatenate(is_)}
    # 总线
    ivs = [res[f"ch{k}"]["i"] for k in range(1, 7) if f"ch{k}" in res]
    if ivs:
        n = min(a.size for a in ivs)
        ibus = np.zeros(n)
        for a in ivs:
            ibus += a[:n]
        vref = res.get(f"ch{C.BUS_REF_CH}", {}).get("v")
        if vref is None:
            vref = next((res[f"ch{k}"]["v"] for k in range(1, 7) if f"ch{k}" in res))
        res["bus"] = {"v": vref[:n], "i": ibus}
    for pk, ph in (("UaN_I", "U"), ("UbN_I", "V"), ("UcN_I", "W")):
        arrs = [p[pk] for p in parts if pk in p]
        if arrs:
            res[f"phase{ph}"] = np.concatenate(arrs)
    return res


# ------------------------------------------------------------------ 功率序列

def _block_stats(v, i, win):
    """按 win 采样点分块，返回 (p, irms, vrms, valid)。"""
    n = (v.size // win) * win
    if n == 0:
        return (np.zeros(0),) * 4
    vv = v[:n].reshape(-1, win)
    ii = i[:n].reshape(-1, win)
    p = (vv * ii).mean(axis=1)
    irms = np.sqrt((ii ** 2).mean(axis=1))
    vrms = np.sqrt((vv ** 2).mean(axis=1))
    valid = vrms > 20.0          # V 有效值太小视为通道未接入
    p = np.where(valid, p, 0.0)
    return p, irms, vrms, valid.astype(np.int8)


def build_power_series(sess: SessionIndex, win: int = C.POWER_WIN,
                       fine_win: int = C.FINE_WIN, verbose: bool = True):
    """流式构建会话功率序列（1 Hz + 5 Hz）。

    返回 dict：
        t        : (n,)      1 Hz 时间戳
        p        : (n,6)     各支路有功
        p_bus    : (n,)      总线有功
        i_bus    : (n,)      总线电流标量（等于 sum p / v_rms 的近似；见下）
        irms     : (n,6)
        valid    : (n,6)
        t_fine, p_fine (n5,6), p_bus_fine (n5,)
    """
    t_all, p_all, irms_all, valid_all = [], [], [], []
    tf_all, pf_all = [], []
    for f in sess.files:
        with np.load(f["path"], allow_pickle=True) as z:
            ts = z["timestamp"]
            if ts.size < win:
                continue
            p_ch = np.zeros((ts.size // win, 6), dtype=np.float64)
            ir_ch = np.zeros_like(p_ch)
            va_ch = np.zeros_like(p_ch)
            for k in range(1, 7):
                vk, ik = f"MCB{k}_V", f"MCB{k}_I"
                if vk not in z.keys() or ik not in z.keys():
                    continue
                p, ir, vr, vd = _block_stats(z[vk], z[ik], win)
                p_ch[:, k - 1] = p
                ir_ch[:, k - 1] = ir
                va_ch[:, k - 1] = vr
            n = p_ch.shape[0]
            nb = (n * win)
            t_all.append(ts[:nb:win])
            p_all.append(p_ch)
            irms_all.append(ir_ch)
            valid_all.append((va_ch > 20.0).astype(np.int8))
            # 细粒度
            nf = (ts.size // fine_win)
            if nf > 0:
                pf = np.zeros((nf, 6), dtype=np.float64)
                for k in range(1, 7):
                    vk, ik = f"MCB{k}_V", f"MCB{k}_I"
                    if vk not in z.keys() or ik not in z.keys():
                        continue
                    pk, _, vrk, _ = _block_stats(z[vk], z[ik], fine_win)
                    pf[:pk.size, k - 1] = np.where(vrk > 20.0, pk, 0.0)
                tf_all.append(ts[:nf * fine_win:fine_win])
                pf_all.append(pf)
        if verbose:
            print(f"    [{sess.session_id}] {os.path.basename(f['path'])[:48]} rows={ts.size}")

    if not t_all:
        raise RuntimeError(f"会话 {sess.session_id} 无有效数据")
    t = np.concatenate(t_all)
    p = np.concatenate(p_all)
    irms = np.concatenate(irms_all)
    valid = np.concatenate(valid_all)
    order = np.argsort(t, kind="stable")
    t, p, irms, valid = t[order], p[order], irms[order], valid[order]
    # 去重（相邻文件可能重叠）
    keep = np.concatenate(([True], np.diff(t) > 1e-6))
    t, p, irms, valid = t[keep], p[keep], irms[keep], valid[keep]
    p_bus = p.sum(axis=1)
    i_bus = irms.sum(axis=1)

    tf = np.concatenate(tf_all) if tf_all else np.zeros(0)
    pf = np.concatenate(pf_all) if pf_all else np.zeros((0, 6))
    if tf.size:
        o = np.argsort(tf, kind="stable")
        tf, pf = tf[o], pf[o]
        kp = np.concatenate(([True], np.diff(tf) > 1e-6))
        tf, pf = tf[kp], pf[kp]
    p_bus_fine = pf.sum(axis=1) if pf.size else np.zeros(0)
    return {
        "t": t, "p": p, "p_bus": p_bus, "i_bus": i_bus, "irms": irms, "valid": valid,
        "t_fine": tf, "p_fine": pf, "p_bus_fine": p_bus_fine,
    }


def cache_path(session_id: str) -> str:
    return os.path.join(C.CACHE_ROOT, "series", f"{session_id}_p{C.FS}hz_{C.CACHE_VERSION}.npz")


def get_power_series(session_id: str, force: bool = False, verbose: bool = True):
    """带缓存的功率序列获取。"""
    os.makedirs(os.path.join(C.CACHE_ROOT, "series"), exist_ok=True)
    cp = cache_path(session_id)
    if os.path.exists(cp) and not force:
        with np.load(cp, allow_pickle=True) as z:
            return {k: z[k] for k in z.keys()}
    sess = discover_session(session_id)
    data = build_power_series(sess, verbose=verbose)
    np.savez_compressed(cp, **data)
    return data


# ------------------------------------------------------------------ 便捷函数

def power_at(series: dict, t_epoch: float, branch: int | None = None) -> float:
    """查询某个时刻的功率（最近 1 s 窗）。"""
    t = series["t"]
    j = int(np.searchsorted(t, t_epoch) - 1)
    j = max(0, min(j, len(t) - 1))
    if branch is None:
        return float(series["p_bus"][j])
    return float(series["p"][j, branch - 1])
