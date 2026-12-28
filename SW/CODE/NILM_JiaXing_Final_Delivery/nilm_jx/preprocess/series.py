# -*- coding: utf-8 -*-
"""单负载片段的功率序列构建（T1）。

单负载切分 npz 只有一路 MCB{k}_V / MCB{k}_I。本模块按 1 s / 0.2 s 窗流式分块
计算有功功率，结构与 loader.get_power_series 返回的 bus 字段一致，便于复用检测器：

    {"t": (n,), "p": (n,1), "i_bus": (n,), "irms": (n,1),
     "t_fine": (n5,), "p_fine": (n5,1)}

缓存写到 outputs/cache/t1/single_<stem>.npz。
"""
from __future__ import annotations

import os
import numpy as np

from .. import config as C


def _cache_dir():
    d = os.path.join(C.CACHE_ROOT, "t1")
    os.makedirs(d, exist_ok=True)
    return d


def cache_path(path: str) -> str:
    stem = os.path.basename(path)
    if stem.endswith(".npz"):
        stem = stem[:-4]
    return os.path.join(_cache_dir(), "single_" + stem + ".npz")


def _block_power(v, i, win):
    n = (v.size // win) * win
    if n == 0:
        return np.zeros(0), np.zeros(0)
    vv = v[:n].reshape(-1, win)
    ii = i[:n].reshape(-1, win)
    p = (vv * ii).mean(axis=1)
    ir = np.sqrt((ii ** 2).mean(axis=1))
    return p, ir


def build_single_load_series(path: str, win: int = C.POWER_WIN,
                             fine_win: int = C.FINE_WIN, force: bool = False):
    """读取单负载 npz 并构建 1 Hz / 5 Hz 功率序列（带缓存）。"""
    cp = cache_path(path)
    if os.path.exists(cp) and not force:
        with np.load(cp, allow_pickle=True) as z:
            return {k: z[k] for k in z.keys()}
    with np.load(path, allow_pickle=True) as z:
        keys = list(z.keys())
        ts = np.asarray(z["timestamp"], float)
        ck = [k for k in keys if k.endswith("_I")]
        if not ck:
            raise RuntimeError(f"{path} 无电流通道")
        k = int(ck[0][3])
        v = np.asarray(z[f"MCB{k}_V"], float)
        i = np.asarray(z[f"MCB{k}_I"], float)
    p, ir = _block_power(v, i, win)
    n = p.size
    t = ts[: n * win: win]
    pf, irf = _block_power(v, i, fine_win)
    nf = pf.size
    tf = ts[: nf * fine_win: fine_win]
    data = {
        "t": t, "p": p.reshape(-1, 1), "p_bus": p.astype(float),
        "i_bus": ir.astype(float), "irms": ir.reshape(-1, 1),
        "valid": np.ones(p.size, dtype=np.int8).reshape(-1, 1),
        "t_fine": tf, "p_fine": pf.reshape(-1, 1),
        "p_bus_fine": pf.astype(float),
        "channel": np.array([k]), "path": np.array([path]),
    }
    np.savez_compressed(cp, **data)
    return data


def list_single_load_series(force: bool = False, verbose: bool = False):
    """全部单负载片段的功率序列。返回 list[dict]。"""
    from ..io import loader as L
    out = []
    for seg in L.list_single_load_segments():
        try:
            ser = build_single_load_series(seg["path"], force=force)
        except Exception as exc:  # noqa: BLE001
            if verbose:
                print("  [warn]", seg["path"], exc)
            continue
        ser = dict(ser)
        ser.update({"label": seg["label"], "cls": seg["cls"],
                    "group": seg["group"], "path": seg["path"],
                    "duration_s": float(ser["t"][-1] - ser["t"][0]) if ser["t"].size else 0.0})
        out.append(ser)
    return out
