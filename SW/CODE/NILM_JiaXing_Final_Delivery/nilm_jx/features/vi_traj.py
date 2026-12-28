# -*- coding: utf-8 -*-
"""V-I 轨迹二维特征（T3 方向）：几何量 + 64x64 归一化灰度图。

设计要点
--------
1) 所有几何量都在 **归一化坐标** x=i/Irms, y=v/Vrms 下计算，因此与功率量级无关；
   唯一保留量纲的是「物理面积 = 有功功率」。归一化面积等价于功率因数 PF。
2) 交叉点数 / 闭合度用自实现的「栅格路径重访统计」：把轨迹量化到 grid×grid 网格，
   统计每个格子的访问次数与访问段（run）数——多值性（单向导通、相控、整流）会
   表现为同一格子被多段访问，从而达到「轨迹自交」的等效刻画（无 shapely 依赖）。
3) 灰度图采用固定坐标范围 [-3.2, 3.2]（单位 RMS 归一化），使不同负荷的图可直接
   送 2D-CNN；量级信息由额外 3 个标量（log|P|、log I_rms、PF）补足。

对外接口
--------
    vi_geometry_ext(i, v, i0=None, i1=None) -> dict   13 维几何量
    vi_image(i, v, grid=64)                 -> (img, aux)
    VI_NAMES
"""
from __future__ import annotations

import numpy as np

from .. import config as C
from ..utils import signal as S

VI_NAMES = [
    "v_area", "v_major", "v_minor", "v_aspect", "v_angle", "v_closure",
    "v_revisit", "v_cross", "v_curv", "v_qent", "v_coff", "v_len", "v_sym",
]

VI_RANGE = 3.2      # 归一化坐标的固定显示范围（单位 RMS）


def _seg(i, v, i0, i1):
    i = np.asarray(i, np.float64)
    v = np.asarray(v, np.float64)
    n = min(i.size, v.size)
    i, v = i[:n], v[:n]
    if i0 is not None:
        a = max(0, int(i0))
        b = min(n, int(i1)) if i1 is not None else n
        i, v = i[a:b], v[a:b]
    return i, v


def _runs(cell_seq):
    """把序列中每个不同元素切成连续段，返回 {cell: 段数}。"""
    if cell_seq.size == 0:
        return {}
    runs = {}
    prev = None
    for c in cell_seq:
        c = int(c)
        if c != prev:
            runs[c] = runs.get(c, 0) + 1
            prev = c
    return runs


def vi_geometry_ext(i, v, i0=None, i1=None, grid: int = 64):
    """V-I 轨迹几何特征（13 维，全部无量纲，v_area 为归一化面积=PF）。"""
    out = {k: 0.0 for k in VI_NAMES}
    i, v = _seg(i, v, i0, i1)
    n = i.size
    if n < 32:
        return out
    Ir = float(np.sqrt(np.mean(i ** 2)))
    Vr = float(np.sqrt(np.mean(v ** 2)))
    if Ir < 1e-9 or Vr < 1e-9:
        return out
    x = i / Ir
    y = v / Vr
    out["v_area"] = float(np.mean(x * y))            # = PF
    # 协方差主轴
    cx, cy = float(np.mean(x)), float(np.mean(y))
    xc, yc = x - cx, y - cy
    cov = np.array([[np.mean(xc * xc), np.mean(xc * yc)],
                    [np.mean(xc * yc), np.mean(yc * yc)]])
    evals, evecs = np.linalg.eigh(cov)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]
    major = float(np.sqrt(max(evals[0], 0.0)))
    minor = float(np.sqrt(max(evals[1], 0.0)))
    out["v_major"] = major
    out["v_minor"] = minor
    out["v_aspect"] = float(minor / (major + 1e-12))
    out["v_angle"] = float(np.degrees(np.arctan2(evecs[1, 0], evecs[0, 0])))
    out["v_coff"] = float(np.hypot(cx, cy))
    # 轨迹长度 / 闭合度
    dx, dy = np.diff(x), np.diff(y)
    step = np.hypot(dx, dy)
    L = float(step.sum())
    out["v_len"] = float(L / (2 * np.pi + 1e-9))
    out["v_closure"] = float(np.hypot(x[-1] - x[0], y[-1] - y[0]) / (L + 1e-12))
    # 曲率（转角均值，归一化到 π）
    ang = np.arctan2(dy, dx)
    dth = np.diff(ang)
    dth = (dth + np.pi) % (2 * np.pi) - np.pi
    w = step[1:] + 1e-12
    out["v_curv"] = float(np.sum(np.abs(dth) * w) / (np.sum(w) * np.pi + 1e-12))
    # 四象限占比熵
    q = np.zeros(4)
    q[0] = np.mean((x > 0) & (y > 0))
    q[1] = np.mean((x < 0) & (y > 0))
    q[2] = np.mean((x < 0) & (y < 0))
    q[3] = np.mean((x > 0) & (y < 0))
    p = q / (q.sum() + 1e-12)
    out["v_qent"] = float(-np.sum(p * np.log(p + 1e-12)) / np.log(4.0))
    # 对称度
    ap = float(np.sum(np.maximum(i, 0)))
    an = float(np.sum(np.maximum(-i, 0)))
    out["v_sym"] = float(min(ap, an) / (max(ap, an) + 1e-12))
    # 栅格重访（等效自交/多值性）
    gx = np.clip(((x + VI_RANGE) / (2 * VI_RANGE) * grid).astype(int), 0, grid - 1)
    gy = np.clip(((y + VI_RANGE) / (2 * VI_RANGE) * grid).astype(int), 0, grid - 1)
    cell = gx * grid + gy
    runs = _runs(cell)
    nd = len(runs)
    n_rev = sum(1 for c, r in runs.items() if r >= 2)
    n_cross = sum(1 for c, r in runs.items() if r >= 3)
    out["v_revisit"] = float(n_rev / (nd + 1e-12))
    out["v_cross"] = float(np.log1p(n_cross))
    return out


def vi_image(i, v, grid: int = 64, irange=None, vrange=None):
    """归一化 V-I 灰度图（固定坐标范围，单位 RMS 归一化）。

    返回 (img[grid,grid] float32, aux dict{log_P, log_Irms, pf})
    """
    i = np.asarray(i, np.float64)
    v = np.asarray(v, np.float64)
    n = min(i.size, v.size)
    i, v = i[:n], v[:n]
    Ir = float(np.sqrt(np.mean(i ** 2))) if n else 0.0
    Vr = float(np.sqrt(np.mean(v ** 2))) if n else 0.0
    if n < 32 or Ir < 1e-9 or Vr < 1e-9:
        return np.zeros((grid, grid), np.float32), {"log_P": 0.0, "log_Irms": 0.0, "pf": 0.0}
    x = i / Ir
    y = v / Vr
    r = VI_RANGE if irange is None else irange
    hist, _, _ = np.histogram2d(x, y, bins=grid, range=[[-r, r], [-r, r]])
    img = np.log1p(hist.T).astype(np.float32)
    m = float(img.max())
    if m > 0:
        img /= m
    P = float(np.mean(v * i))
    aux = {"log_P": float(np.log(abs(P) + 1.0)), "log_Irms": float(np.log(Ir + 1e-4)),
           "pf": float(np.mean(x * y))}
    return img, aux


def vi_image_steady(i, v, n_cycles: int = 5, spc: int = C.SPC, grid: int = 64):
    """稳态 V-I 图：取末尾 n_cycles 个整周期。"""
    n = min(np.asarray(i).size, np.asarray(v).size)
    n = (n // spc) * spc
    if n == 0:
        return np.zeros((grid, grid), np.float32), {"log_P": 0.0, "log_Irms": 0.0, "pf": 0.0}
    st = max(0, n - n_cycles * spc)
    return vi_image(np.asarray(i)[st:n], np.asarray(v)[st:n], grid=grid)
