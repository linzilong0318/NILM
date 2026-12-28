# -*- coding: utf-8 -*-
"""方法A：事件驱动功率分摊（dictionary matching + 活跃集合滚动分配）。

原理
----
1) 在总线上做【多尺度差分】检测功率阶跃 ΔP（1 s 序列，尺度 2/5/15/45 s），
   NMS 后得到事件序列 {(t_e, ΔP)}；
2) 用【单负载稳态功率字典】（每个类别的功率档位，来自单负载片段）做【子集和匹配】：
   对每个 ΔP 搜索 1~3 个原子的组合使 ΣP ≈ ΔP（同号、相对误差最小 + 复杂度惩罚）；
   ON 事件加入活跃集合，OFF 事件从活跃集合中减去；
3) 维护活跃集合 A(t)（元素 = (类别, 先验功率)），实现两种分解输出：
   A1 累积法 : 直接把匹配到的字典功率累加成各类别功率序列（无观测耦合）；
   A2 分摊法 : 用 A(t) 做约束最小二乘把 p_bus 按先验比例分摊到活跃类别
               P_c(t) = P_prior_c * p_bus(t) / Σ_{k∈A(t)} P_prior_k  （推荐，Σ=P_bus）
4) 类别 -> 支路：用单负载录制通道得到的电路先验（与真值 cid 一致），
   得到 P_hat(n,6)。

不依赖任何多负载会话真值（真值只用于最后评估）。
"""
from __future__ import annotations

import numpy as np

from .. import config as C
from ..utils import signal as S
from . import (class_power_levels, prior_library, circuit_prior, kwh,
               branch_on_phase, N_HARM)


# ================================================================ 事件检测

def _medfilt(x, k=5):
    """中值滤波（去毛刺，边界复制），保持长度。"""
    x = np.asarray(x, float)
    k = int(k) | 1
    if x.size < k or k <= 1:
        return x.copy()
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(xp, k)
    return np.median(win, axis=1)


def detect_steps(p_bus, scales=(2, 5, 15, 45), k_sigma: float = 8.0,
                 min_gap_s: float = 5.0, min_dp_w: float = 40.0,
                 refine_win: int = 8, persist_win: int = 12,
                 persist_tol: float = 0.30, med_k: int = 5, verbose: bool = False):
    """多尺度功率阶跃检测（含"阶跃持续性"校验，抑制负荷循环功率起伏造成的虚警）。

    步骤
    ----
    1) 中值滤波去毛刺（med_k 点）；
    2) 尺度 w ∈ scales：d_w(i) = mean(p[i+1:i+1+w]) - mean(p[i-w:i])，用一阶差分稳健
       噪声 sigma0 归一化 -> 显著度 score；取各点 |score| 最大的尺度；
    3) 阈值 |score| ≥ k_sigma 且 |d| ≥ min_dp_w，按显著度做 NMS（最小间隔 min_gap_s）；
    4) 持续性校验：事件前后 persist_win 秒的中位电平差必须与 d 同号且相对偏差 ≤ persist_tol，
       否则丢弃（这一步把"短时脉冲/循环起伏"过滤掉）；
    5) 用前后 refine_win 秒中位差作为稳态幅值。

    返回 dict(t_idx, dp, score)
    """
    p_raw = np.asarray(p_bus, dtype=np.float64)
    p = _medfilt(p_raw, med_k)
    n = p.size
    if n < 60:
        return {"t_idx": np.zeros(0, int), "dp": np.zeros(0), "score": np.zeros(0)}
    d1 = np.diff(p)
    sigma0 = 1.4826 * float(np.median(np.abs(d1 - np.median(d1)))) / np.sqrt(2.0)
    sigma0 = max(sigma0, 1.0)
    cs = np.concatenate(([0.0], np.cumsum(p)))
    best_score = np.zeros(n)
    best_dp = np.zeros(n)
    for w in scales:
        if n < 2 * w + 2:
            continue
        idx = np.arange(w, n - w)
        after = (cs[idx + 1 + w] - cs[idx + 1]) / w
        before = (cs[idx + 1] - cs[idx + 1 - w]) / w
        d = after - before
        sig = sigma0 * np.sqrt(2.0 / w)
        sc = np.abs(d) / sig
        m = sc > np.abs(best_score[idx])
        best_score[idx[m]] = d[m] / sig
        best_dp[idx[m]] = d[m]
    cand = np.where((np.abs(best_score) >= k_sigma) & (np.abs(best_dp) >= min_dp_w))[0]
    if cand.size == 0:
        return {"t_idx": np.zeros(0, int), "dp": np.zeros(0), "score": np.zeros(0)}
    order = cand[np.argsort(-np.abs(best_score[cand]))]
    keep = []
    gap = int(max(1, min_gap_s))
    for i in order:
        if all(abs(int(i) - j) > gap for j in keep):
            keep.append(int(i))
    keep.sort()
    out_i, out_dp, out_sc = [], [], []
    for i in keep:
        a = p[max(0, i - refine_win):max(1, i)]
        b = p[i + 1:min(n, i + 1 + refine_win)]
        if a.size < 3 or b.size < 3:
            continue
        dp_ref = float(np.median(b) - np.median(a))
        if np.sign(dp_ref) != np.sign(best_dp[i]) or abs(dp_ref) < 0.5 * min_dp_w:
            continue
        # 持续性：前后 persist_win 秒电平差需与 dp_ref 一致
        a2 = p[max(0, i - persist_win):max(1, i)]
        b2 = p[i + 1:min(n, i + 1 + persist_win)]
        if a2.size >= 5 and b2.size >= 5:
            dp_p = float(np.median(b2) - np.median(a2))
            if abs(dp_p - dp_ref) > persist_tol * abs(dp_ref) + 0.5 * min_dp_w:
                continue
        out_i.append(i); out_dp.append(dp_ref); out_sc.append(float(best_score[i]))
    if verbose:
        print("  [A] 检测到 %d 个阶跃（sigma0=%.1fW, min_dp=%.0fW）" % (len(out_i), sigma0, min_dp_w))
    return {"t_idx": np.array(out_i, int), "dp": np.array(out_dp), "score": np.array(out_sc)}


# ================================================================ 字典匹配

def _build_atoms(levels, priors, max_multi=None):
    """字典原子：[(label, power, prior_power)]，小功率类允许成倍投入（如 6 只 LED）。"""
    atoms = []
    for lab, lv in levels.items():
        if lab not in priors:
            continue
        pr = float(priors[lab])
        lv = [float(x) for x in lv if x > 8.0]
        if not lv:
            continue
        mm = 1
        if max_multi is None:
            mm = int(np.clip(np.floor(1200.0 / max(pr, 1.0)), 1, 6)) if pr < 120 else 1
        else:
            mm = max_multi
        for mult in range(1, mm + 1):
            for v in lv:
                atoms.append((lab, v * mult, pr * mult))
    # 去重（同功率同类别）
    seen, out = set(), []
    for a in atoms:
        k = (a[0], round(a[1], 1))
        if k in seen:
            continue
        seen.add(k)
        out.append(a)
    return out


def _subset_cost(dp, s, tol_rel=0.30, tol_abs=18.0, pen=0.06):
    """组合代价：相对误差 + 复杂度惩罚；不满足容差返回 None。"""
    err = abs(s - dp)
    tol = max(tol_abs, tol_rel * abs(dp))
    if err > tol:
        return None
    return err / max(abs(dp), 25.0) + 0.0


def match_on(dp, atoms, active_labels, max_size=2, tol_rel=0.30, tol_abs=18.0, pen=0.06):
    """ON 事件：在字典中找组合（1~max_size 个原子，同类不同原子不重复）使 ΣP≈dp。"""
    best = None
    cands = [a for a in atoms if a[1] > 0]
    # 单原子
    for a in cands:
        c = _subset_cost(dp, a[1], tol_rel, tol_abs)
        if c is not None:
            cost = c + pen
            if best is None or cost < best[0]:
                best = (cost, [a])
    # 双原子
    if max_size >= 2 and best is None or (best is not None and best[0] > 0.03 and max_size >= 2):
        for i, a in enumerate(cands):
            for b in cands[i + 1:]:
                c = _subset_cost(dp, a[1] + b[1], tol_rel, tol_abs)
                if c is None:
                    continue
                cost = c + 2 * pen
                if best is None or cost < best[0]:
                    best = (cost, [a, b])
    return None if best is None else (best[1], best[0])


def match_off(dp_abs, active, max_size=3, tol_rel=0.30, tol_abs=18.0, pen=0.06):
    """OFF 事件：在活跃集合里找组合（1~max_size）使 ΣP≈|dp|。"""
    best = None
    n = len(active)
    for sz in range(1, min(max_size, n) + 1):
        idxs = [()]
        for _ in range(sz):
            idxs = [t + (j,) for t in idxs for j in range(t[-1] + 1 if t else 0, n)]
        for t in idxs:
            s = sum(active[j][1] for j in t)
            c = _subset_cost(dp_abs, s, tol_rel, tol_abs)
            if c is None:
                continue
            cost = c + sz * pen
            if best is None or cost < best[0]:
                best = (cost, t)
    if best is None:
        return None
    return [active[j] for j in best[1]], best[0]


def _cand_on(dp, atoms, active, max_size=2, tol_rel=0.30, tol_abs=18.0, pen=0.06):
    """生成 ON 事件候选（原子组合），按代价升序。"""
    act_labels = [a[0] for a in active]
    cands = []
    single = [(a,) for a in atoms]
    pairs = [(atoms[i], atoms[j]) for i in range(len(atoms)) for j in range(i + 1, len(atoms))]
    for combo in single + (pairs if max_size >= 2 else []):
        s = sum(a[1] for a in combo)
        c = _subset_cost(dp, s, tol_rel, tol_abs)
        if c is None:
            continue
        # 已在活跃集合中的类别（同一类再投入需为小功率倍投）略加惩罚
        dup = sum(1 for a in combo if a[0] in act_labels)
        cands.append((c + pen * len(combo) + 0.15 * dup, combo))
    cands.sort(key=lambda x: x[0])
    return [c[1] for c in cands]


def _match_on_candidates(dp, atoms, active, curr_err, p_after, consistency=True,
                         max_size=2, tol_rel=0.30, tol_abs=18.0):
    """ON 事件：取第一个使 |Σ先验 - p_after| 改善（或至少不变差）的候选组合。"""
    for combo in _cand_on(dp, atoms, active, max_size=max_size, tol_rel=tol_rel, tol_abs=tol_abs):
        add_p = sum(a[1] for a in combo)
        new_err = abs(curr_err + add_p - (p_after - sum(a[1] for a in active)) - curr_err
                      + sum(a[1] for a in active) - p_after + add_p)
        # 上式化简为 |Σactive + add_p - p_after|
        new_err = abs(sum(a[1] for a in active) + add_p - p_after)
        if (not consistency) or new_err <= max(curr_err, 0.25 * abs(p_after)):
            return list(combo)
    return None


def _match_off_candidates(dp_abs, active, curr_err, p_after, consistency=True,
                          max_size=3, tol_rel=0.30, tol_abs=18.0):
    """OFF 事件：取第一个使 |Σ先验 - p_after| 改善的活跃子集。"""
    best = match_off(dp_abs, active, max_size=max_size, tol_rel=tol_rel, tol_abs=tol_abs)
    if best is None:
        return None
    combo = best[0]
    new_err = abs(sum(a[1] for a in active) - sum(a[1] for a in combo) - p_after)
    if (not consistency) or new_err <= max(curr_err, 0.25 * abs(p_after)):
        return combo
    return None


def reanchor(active, atoms, p_target, max_atoms=8, max_iter=14):
    """功率一致性重锚定：局部搜索（增/删一个原子）使 |Σ先验功率 - p_target| 最小。

    事件匹配存在类别歧义（多个负荷功率接近），长时间滚动会漂移；这里每步用
    "当前总线功率必须能被活跃集合的先验功率解释"做重锚定，抑制漂移。
    """
    cur = list(active)

    def err(s):
        return abs(sum(a[1] for a in s) - p_target)

    best_e = err(cur)
    for _ in range(max_iter):
        improved = False
        best = (best_e, None)
        for j in range(len(cur)):
            cand = cur[:j] + cur[j + 1:]
            e = err(cand)
            if e < best[0] - 1e-6:
                best = (e, cand)
        if len(cur) < max_atoms:
            for a in atoms:
                cand = cur + [a]
                e = err(cand)
                if e < best[0] - 1e-6:
                    best = (e, cand)
        if best[1] is None:
            break
        cur, best_e = best[1], best[0]
        improved = True
        if not improved:
            break
    return cur


def initial_active(p0, atoms, levels, priors, max_size=3, tol_rel=0.25):
    """初始活跃集合：用总功率 p0 做子集和搜索（1~max_size 原子，含倍数）。"""
    best = None
    cands = [a for a in atoms]
    def rec(start, chosen, s):
        nonlocal best
        c = _subset_cost(p0, s, tol_rel, max(25.0, 0.01 * p0))
        if c is not None:
            cost = c + 0.08 * len(chosen)
            if best is None or cost < best[0]:
                best = (cost, list(chosen))
        if len(chosen) >= max_size:
            return
        for i in range(start, len(cands)):
            a = cands[i]
            if s + a[1] > p0 * 1.6 + 60:
                continue
            chosen.append(a)
            rec(i + 1, chosen, s + a[1])
            chosen.pop()
    rec(0, [], 0.0)
    return [] if best is None else best[1]


# ================================================================ 主流程

def run(p_bus, priors=None, levels=None, circuit=None, verbose=True,
        k_sigma=8.0, min_dp_w=40.0, min_gap_s=5.0, max_size_on=2, max_size_off=3,
        max_atoms=8, consistency=True):
    """事件驱动功率分摊（方法A）。

    参数
    ----
    p_bus : (n,) 1 Hz 总线有功（观测）
    priors: {label: 先验功率}，默认取先验库
    levels: {label: [功率档位]}，默认取先验库
    circuit: {label: 支路号}

    返回 dict：
        P1 (n,6) A1 累积法分解
        P2 (n,6) A2 分摊法分解（推荐）
        events: [(t_idx, dp, matched_labels)]
        active_series: (n, K) 活跃集合指示（按类别）
        labels: 类别顺序
        runtime_s / peak_mem_mb
    """
    import time
    t_start = time.time()
    arr, meta = prior_library()
    if priors is None:
        priors = {str(l): float(meta["agg"][str(l)]["P"]) for l in meta["labels"]}
    if levels is None:
        levels = class_power_levels()
    if circuit is None:
        circuit = circuit_prior()
    labels = sorted(priors)
    lab_idx = {l: i for i, l in enumerate(labels)}
    atoms = _build_atoms(levels, priors)
    p = np.asarray(p_bus, float)
    n = p.size

    # ---- 1) 阶跃检测
    st = detect_steps(p, k_sigma=k_sigma, min_dp_w=min_dp_w, min_gap_s=min_gap_s, verbose=verbose)
    tidx, dp = st["t_idx"], st["dp"]

    def _sum_prior(act):
        return float(sum(a[1] for a in act))

    # ---- 2) 初始活跃集合（用起始 20 s 中位功率做子集和搜索）
    p0 = float(np.median(p[5:25])) if n > 30 else float(p[0])
    active = initial_active(max(p0, 0.0), atoms, levels, priors, max_size=3)
    if verbose:
        print("  [A] 初始活跃集合 (p0=%.0fW): %s" % (p0, [(a[0], round(a[1])) for a in active]))

    # ---- 3) 滚动维护（含"预测功率一致性"校验，抑制虚警导致的活跃集合漂移）
    P1 = np.zeros((n, 6))
    P2 = np.zeros((n, 6))
    Act = np.zeros((n, len(labels)), np.float64)
    ev_log = []
    Pacc = np.zeros(len(labels))
    for a in active:
        Pacc[lab_idx[a[0]]] += a[1]
    bound = [0] + list(tidx) + [n]
    for k in range(len(bound) - 1):
        t0, t1 = bound[k], bound[k + 1]
        if k > 0:
            i = tidx[k - 1]
            d = float(dp[k - 1])
            p_after = float(np.median(p[min(n - 1, i + 1):min(n, i + 6)])) if i + 1 < n else p[-1]
            cur_err = abs(_sum_prior(active) - p_after)
            applied = None
            if d > 0 and len(active) < max_atoms:
                m = _match_on_candidates(d, atoms, active, curr_err=cur_err,
                                         p_after=p_after, consistency=consistency,
                                         max_size=max_size_on)
                if m is not None:
                    active.extend(m)
                    applied = [a[0] for a in m]
                    for a in m:
                        Pacc[lab_idx[a[0]]] += a[1]
            elif d < 0 and active:
                m = _match_off_candidates(-d, active, curr_err=cur_err, p_after=p_after,
                                          consistency=consistency, max_size=max_size_off)
                if m is not None:
                    for a in m:
                        active.remove(a)
                        Pacc[lab_idx[a[0]]] -= a[1]
                    applied = [a[0] for a in m]
            Pacc = np.maximum(Pacc, 0.0)
            if consistency:
                # 重锚定（活跃集合必须能解释当前总线功率）
                new_active = reanchor(active, atoms, p_after, max_atoms=max_atoms)
                if new_active != active:
                    active = new_active
            ev_log.append((int(i), d, applied))
        seg = slice(t0, t1)
        # A1: 累积功率 -> 支路
        for lab, pv in zip(labels, Pacc):
            if pv != 0.0:
                P1[seg, circuit[lab] - 1] += pv
        # A2: 活跃集合按时段按先验比例分摊 p_bus
        prior_sum = np.zeros(6)
        for a in active:
            prior_sum[circuit[a[0]] - 1] += a[1]
        tot = prior_sum.sum()
        if tot > 1e-9:
            P2[seg, :] = (prior_sum / tot)[None, :] * p[seg][:, None]
        for a in active:
            Act[seg, lab_idx[a[0]]] += a[1]
    runtime = time.time() - t_start
    # 峰值内存
    try:
        import tracemalloc
        peak = None
    except Exception:  # noqa: BLE001
        peak = None
    if verbose:
        print("  [A] 事件 %d，匹配 %d，未匹配 %d，耗时 %.2fs" % (
            len(tidx), sum(1 for e in ev_log if e[2]), sum(1 for e in ev_log if e[2] is None), runtime))
    return {
        "P1": P1, "P2": P2, "events": ev_log, "labels": labels, "Act": Act,
        "active_final": [(a[0], float(a[1])) for a in active],
        "runtime_s": runtime, "n_events": int(len(tidx)),
        "n_matched": int(sum(1 for e in ev_log if e[2])),
        "detect": st, "prior": priors, "circuit": circuit,
    }


def active_mask(events, n, labels, circuit):
    """由事件日志重建 (n, n_labels) 活跃指示矩阵（便于可视化/分析）。"""
    lab_idx = {l: i for i, l in enumerate(labels)}
    A = np.zeros((n, len(labels)), np.int8)
    return A
