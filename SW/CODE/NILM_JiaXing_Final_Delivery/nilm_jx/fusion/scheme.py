# -*- coding: utf-8 -*-
"""需求对齐的多路径融合算子（轻量、可独立调用，纯 numpy）。

对应甲方《技术指标与验收要求表》中的四类融合：
  1) 边缘 30 次谐波特征扩展与电压 THD 评估；
  2) 识别侧物理规则 + 稳态/暂态/V-I + 开放集的异构路径融合；
  3) 事件检测侧 mean_shift / CUSUM / 暂态能量的三路投票与时间归并；
  4) 电量分解侧多方法（A2/B_sparse/C_nmf/D_synth）鲁棒中位 + 总线归一。

本模块只放可复用算子；实验与指标计算在 scripts/s39_fusion_requirements.py。
"""
from __future__ import annotations

import logging
from bisect import bisect_left, bisect_right

import numpy as np

from ..features import spectro as SP

LOG = logging.getLogger("nilm.events")

__all__ = [
    "harmonic_features_ext",
    "voltage_thd_pct",
    "fuse_disagg_median",
    "merge_detection_votes",
    "merge_detection_votes_robust",
    "postprocess_events",
    "group_events_by_time",
    "soft_vote_proba",
]


def harmonic_features_ext(ic: np.ndarray, n_harm: int = 30):
    """单周期电流波形 -> 2..n_harm 次谐波特征（复用主库 harmonic_feats 的同一 DFT 约定）。

    返回 dict：h{k}_ratio / h{k}_cos / h{k}_sin（k=2..n_harm）+ thd_i + odd_even。
    6400 Hz、128 点/周期下 Nyquist 为 64 次谐波，n_harm<=63 均无混叠。
    """
    return SP.harmonic_feats(np.asarray(ic, dtype=np.float64), int(n_harm))


def voltage_thd_pct(v_cycle: np.ndarray, n_harm: int = 30) -> float:
    """单周期电压波形的 THD（%，相对基波，2..n_harm 次）。"""
    v = np.asarray(v_cycle, dtype=np.float64)
    if v.size < 16:
        return 0.0
    amps, _ = SP._dft_single_cycle(v, int(n_harm))
    a1 = max(float(amps[0]), 1e-12)
    return float(100.0 * np.sqrt(np.sum(amps[1:] ** 2)) / a1)


def fuse_disagg_median(power_dict: dict, bus: np.ndarray, clip_nonneg: bool = True,
                       *, return_unassigned: bool = False):
    """融合各方法的 (时刻, 支路) 功率矩阵，bus 为同一时间轴上的一维功率。

    逐单元仅用有限估计计算中位数。各支路均有估计且合计为正时按总线归一。
    某支路全部缺测时只允许缩减已有估计，避免把缺口转嫁给其他支路。
    空和或总线缺测时支路输出零。默认裁剪负分量并只返回支路功率矩阵。
    return_unassigned=True 时另返回非负总线与已分配功率的差值，缺测总线标为 NaN。
    """
    vals = [np.asarray(v, dtype=np.float64) for v in power_dict.values()]
    if not vals:
        raise ValueError("power_dict 为空")
    stack = np.stack(vals, axis=0)
    b = np.asarray(bus, dtype=np.float64)
    if stack.ndim != 3 or stack.shape[2] == 0 or b.shape != (stack.shape[1],):
        raise ValueError("各方法须为同形状 (n, K) 矩阵，K > 0，bus 须为 (n,)")
    valid_bus = np.isfinite(b)
    b = np.maximum(b, 0.0)
    finite = np.isfinite(stack)
    missing = ~finite.any(axis=0)
    if finite.all():
        med = np.median(stack, axis=0)
    else:
        stack[~finite] = np.nan
        stack[:, missing] = 0.0  # 全部缺测的单元不参与分摊，也不触发空切片警告
        med = np.nanmedian(stack, axis=0)
    if clip_nonneg:
        med = np.maximum(med, 0.0)
    s = med.sum(axis=1)
    usable = valid_bus & (s > 1e-9)
    budget = np.where(missing.any(axis=1), np.minimum(s, b), b)
    out = np.zeros_like(med)
    out[usable] = med[usable] / s[usable, None] * budget[usable, None]
    if return_unassigned:
        return out, np.where(valid_bus, b - np.where(usable, budget, 0.0), np.nan)
    return out


def merge_detection_votes(det_lists, tol_s: float = 4.0, min_votes: int = 2,
                          prefer_index: int = 0):
    """把多路检测器事件按时间聚类后投票融合。

    det_lists : list of [(t, dp), ...]，顺序即路径顺序；prefer_index 指定优先取哪一路的
        (t, dp)（默认第 0 路，通常为双边均值差）。
    min_votes : 至少几路在 ±tol_s 内有事件才保留（2=多数投票，3=全票）。
    返回 sorted list[(t, dp)]（一次事件只输出一条）。
    """
    allv = []
    for i, lst in enumerate(det_lists):
        for t, dp in lst:
            allv.append((float(t), float(dp), int(i)))
    allv.sort(key=lambda x: x[0])
    used = [False] * len(allv)
    out = []
    for i, (t, dp, k) in enumerate(allv):
        if used[i]:
            continue
        grp = [(t, dp, k)]
        used[i] = True
        for j in range(i + 1, len(allv)):
            if used[j]:
                continue
            if allv[j][0] - t > tol_s:
                break
            if allv[j][2] != k:
                grp.append(allv[j])
                used[j] = True
        paths = set(g[2] for g in grp)
        if len(paths) >= min_votes:
            pref = [g for g in grp if g[2] == prefer_index]
            if pref:
                out.append((pref[0][0], pref[0][1]))
            else:
                out.append((float(np.median([g[0] for g in grp])),
                            float(np.median([g[1] for g in grp]))))
    return sorted(out)


def merge_detection_votes_robust(det_lists, tol_s: float = 6.0, min_votes: int = None,
                                 prefer_index: int = 0, sign_consistent: bool = True,
                                 ratio_min: float = 0.05, span_factor: float = 1.5):
    """多路径事件全局聚类投票（优化版，取代按种子时间贪心的旧实现）。

    与旧 `merge_detection_votes` 的差异：
      1) 枚举每个事件作为锚点，为每条路径选择 ±tol_s 内最近的“同向 + 幅值不矛盾”事件，
         组成跨路径簇；要求簇内时间跨度 <= span_factor * tol_s；
      2) 按“路径数多优先 → 时间跨度小 → 残差小”全局贪心选取，避免早到的小事件
         抢占多路一致的大事件投票（旧实现会吞掉同刻 3 路一致事件）；
      3) 同向门限（sign_consistent）与最小/最大幅值比（ratio_min）剔除跨路误配；
      4) 输出时刻优先取 prefer_index 路径，幅值取簇内各路径中位数。
    仅当 `min_votes == len(det_lists)`（全部路径一致）时保留；默认 min_votes 即全票。
    返回 sorted list[(t, dp)]。
    """
    npath = len(det_lists)
    if min_votes is None:
        min_votes = npath
    if min_votes != npath:
        raise ValueError("merge_detection_votes_robust 仅支持 min_votes == len(det_lists)，"
                         "当前 min_votes=%s len=%d" % (min_votes, npath))
    evs = [(float(t), float(dp), k) for k, lst in enumerate(det_lists) for t, dp in lst]
    if not evs:
        LOG.debug("FUSION_R start npath=%d n_events=0 -> empty", npath)
        return []
    # 保留原始索引处理等时间差，查找只访问容差窗内的同路径候选。
    by_path = [[] for _ in det_lists]
    for j, (tj, dpj, kj) in enumerate(evs):
        if np.isfinite(tj) and np.isfinite(dpj):
            by_path[kj].append((tj, j, dpj))
    for path in by_path:
        path.sort()
    times = [[r[0] for r in path] for path in by_path]
    cand = {}
    n_reject_sign = n_reject_ratio = n_reject_time = n_reject_span = 0
    for i, (ti, dpi, ki) in enumerate(evs):
        if not (np.isfinite(ti) and np.isfinite(dpi)):
            continue
        members = {ki: (i, ti, dpi, 0.0)}
        ok = True
        for k in range(npath):
            if k == ki:
                continue
            best = None
            start = bisect_left(times[k], ti - tol_s)
            stop = bisect_right(times[k], ti + tol_s)
            for tj, j, dpj in by_path[k][start:stop]:
                dt = abs(tj - ti)
                if dt > tol_s:
                    continue
                if sign_consistent and np.sign(dpj) != np.sign(dpi):
                    n_reject_sign += 1
                    continue
                if ratio_min > 0 and min(abs(dpj), abs(dpi)) < ratio_min * max(abs(dpj), abs(dpi)):
                    n_reject_ratio += 1
                    continue
                if best is None or (dt, j) < best[:2]:
                    best = (dt, j, tj, dpj)
            if best is None:
                ok = False
                break
            members[k] = (best[1], best[2], best[3], best[0])
        if not ok:
            n_reject_time += 1
            continue
        ts = [m[1] for m in members.values()]
        span = max(ts) - min(ts)
        if span > span_factor * tol_s + 1e-9:
            n_reject_span += 1
            LOG.debug("FUSION_R_DROP_SPAN anchor=%.2f span=%.2f > %.2f", ti, span, span_factor * tol_s)
            continue
        key = tuple(sorted(m[0] for m in members.values()))
        if key in cand:
            continue
        cand[key] = dict(members=members, npath=len(members), span=span,
                         resid=sum(m[3] for m in members.values()))
    cl = sorted(cand.values(), key=lambda c: (-c["npath"], c["span"], c["resid"]))
    used = set()
    out = []
    for c in cl:
        ids = set(m[0] for m in c["members"].values())
        if ids & used:
            LOG.debug("FUSION_R_DROP_OVERLAP span=%.2f resid=%.2f member_ids=%s",
                      c["span"], c["resid"], sorted(ids))
            continue
        used |= ids
        dps = [m[2] for m in c["members"].values()]
        ts = [m[1] for m in c["members"].values()]
        pref = c["members"].get(prefer_index)
        tt = pref[1] if pref is not None else float(np.median(ts))
        dp = float(np.median(dps))
        LOG.debug("FUSION_R_ACCEPT t=%.2f dp=%+.1f span=%.2f members=%s",
                  tt, dp, c["span"],
                  {k: (round(m[1], 2), round(m[2], 1)) for k, m in sorted(c["members"].items())})
        out.append((tt, dp))
    out.sort()
    LOG.info("FUSION_R done: npath=%d n_candidates=%d n_out=%d reject(time=%d sign=%d ratio=%d span=%d)",
             npath, len(cand), len(out), n_reject_time, n_reject_sign, n_reject_ratio, n_reject_span)
    return out


def postprocess_events(events, series=None, min_abs_dp: float = 20.0, nms_gap_s: float = 5.0,
                       step_min_w: float = 0.0, step_alpha: float = 0.0,
                       step_windows=((-4.0, -1.0), (1.0, 4.0)), sign_check: bool = True):
    """事件融合后的通用后处理：幅值门限 → 可选平台阶跃一致性 → 时间 NMS。

    events: list[(t, dp)]（与 merge_detection_votes* 的输出一致）。
    series: 传入时可用 5 Hz 总线功率验证事件前后中位阶跃（step_min_w / step_alpha）。
    nms_gap_s: 相邻事件小于该间隔只保留 |ΔP| 最大者（抑制同一跳变重复触发）；
        <=0 关闭。每步拒绝都写入 DEBUG 日志（带 reason），供漏检/误检排查。
    返回 sorted list[(t, dp)]。
    """
    kept = []
    n_dp = n_step = n_sign = n_nms = n_nowin = 0
    t5 = p5 = None
    if series is not None and (step_min_w > 0 or step_alpha > 0):
        t5 = series.get("t_fine")
        p5 = series.get("p_bus_fine")
        if t5 is None or p5 is None or len(p5) < 20:
            t5 = np.asarray(series["t"], float)
            p5 = np.asarray(series["p_bus"], float)
        t5 = np.asarray(t5, float)
        p5 = np.asarray(p5, float)
    for t, dp in events:
        t, dp = float(t), float(dp)
        if not (np.isfinite(t) and np.isfinite(dp)) or abs(dp) < min_abs_dp:
            n_dp += 1
            LOG.debug("POST_DROP_DP t=%.2f dp=%+.1f |dp|<%.1f", t, dp, min_abs_dp)
            continue
        if t5 is not None:
            pre, post = [p5[np.searchsorted(t5, t + left):
                             np.searchsorted(t5, t + right, side="right")]
                         for left, right in step_windows]
            if min(pre.size, post.size) < 2 or not (np.isfinite(pre).all() and np.isfinite(post).all()):
                n_nowin += 1
                LOG.debug("POST_DROP_WINDOW t=%.2f dp=%+.1f no_window", t, dp)
                continue
            step = float(np.median(post) - np.median(pre))
            need = max(step_min_w, step_alpha * abs(dp))
            if abs(step) < need or (sign_check and np.sign(step) != np.sign(dp)):
                if abs(step) < need:
                    n_step += 1
                    LOG.debug("POST_DROP_STEP t=%.2f dp=%+.1f bus_step=%+.1f need=%.1f", t, dp, step, need)
                else:
                    n_sign += 1
                    LOG.debug("POST_DROP_SIGN t=%.2f dp=%+.1f bus_step=%+.1f", t, dp, step)
                continue
        kept.append((t, dp))
    if nms_gap_s and nms_gap_s > 0 and kept:
        order = sorted(range(len(kept)), key=lambda i: -abs(kept[i][1]))
        sel = []
        for i in order:
            hit = [j for j in sel if abs(kept[i][0] - kept[j][0]) < nms_gap_s]
            if hit:
                n_nms += 1
                LOG.debug("POST_NMS_DROP t=%.2f dp=%+.1f suppressed_by t=%.2f dp=%+.1f gap=%.2f",
                          kept[i][0], kept[i][1], kept[hit[0]][0], kept[hit[0]][1],
                          abs(kept[i][0] - kept[hit[0]][0]))
            else:
                sel.append(i)
        sel.sort()
        kept = [kept[i] for i in sel]
        LOG.info("POST_NMS done: n_in=%d n_keep=%d n_drop=%d gap=%.1f", len(order), len(kept), n_nms, nms_gap_s)
    kept.sort()
    LOG.info("POST done: n_in=%d n_out=%d drop(dp=%d step=%d sign=%d nowindow=%d nms=%d)",
             len(events), len(kept), n_dp, n_step, n_sign, n_nowin, n_nms)
    return kept


def group_events_by_time(events, tol_s: float = 2.0):
    """把同一时刻多个分支的阶跃真值按时间合并为一条总线事件（ΔP 求和）。

    用于支路级完备真值的总线口径：多支路同时投切在总线上只有一个台阶，逐个分支
    匹配会人为压低召回、抬高误报。
    """
    ev = sorted([(float(t), float(dp)) for t, dp in events], key=lambda x: x[0])
    if not ev:
        return []
    out = []
    cur = [ev[0]]
    for t, dp in ev[1:]:
        if t - cur[-1][0] <= tol_s:
            cur.append((t, dp))
        else:
            out.append((float(np.mean([x[0] for x in cur])),
                        float(np.sum([x[1] for x in cur]))))
            cur = [(t, dp)]
    out.append((float(np.mean([x[0] for x in cur])),
                float(np.sum([x[1] for x in cur]))))
    return out


def soft_vote_proba(proba_list, weights=None, classes=None):
    """多模型概率级软投票（类别列对齐后加权平均）。

    proba_list : [P1, P2, ...]，每项 (n, K_i) 且带各自 classes 列表时用 classes 参数
        传 [(classes_1), (classes_2), ...]；否则要求各矩阵列已对齐到同一 classes。
    返回对齐后的 (n, K) 概率与预测类别索引。
    """
    Ps = proba_list
    if classes is not None:
        all_cls = sorted(set().union(*[set(map(str, c)) for c in classes]))
        align = []
        for P, cls in zip(Ps, classes):
            A = np.zeros((P.shape[0], len(all_cls)))
            idx = {c: i for i, c in enumerate(all_cls)}
            for j, c in enumerate(map(str, cls)):
                A[:, idx[c]] += P[:, j]
            align.append(A)
        Ps = align
    else:
        all_cls = None
    w = np.ones(len(Ps)) if weights is None else np.asarray(weights, float)
    Pv = sum(P * wi for P, wi in zip(Ps, w)) / max(w.sum(), 1e-9)
    return Pv, np.argmax(Pv, axis=1), all_cls
