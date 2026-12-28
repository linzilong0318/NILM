# -*- coding: utf-8 -*-
"""稳态/暂态分段状态机 + 事件类型/状态切换判定（NILM T1）。

流程
----
1) segment_event    : 对单条事件定位暂态区间 [t0,t1]、稳态起点、稳态功率；
2) annotate_events  : 重建电平栈，给出 level_before/level_after 与 ON/OFF/MODE 类型；
3) detect_cycles    : 在事件序列上识别"恒温循环/间歇加热"类周期性状态切换；
4) run_state_machine: 以上三者组合，一次调用完成全部标注。
"""
from __future__ import annotations

import numpy as np

from .events import NAN, robust_sigma

# 分段默认参数
SEG_DEFAULTS = {
    "pre_win_s": 8.0,        # 事件前稳态估计窗
    "post_win_s": (2.0, 8.0),  # 事件后稳态估计窗（相对事件时刻）
    "steady_win_s": 1.0,     # 稳态判据滚动窗
    "std_floor_w": 3.0,      # 稳态标准差下限
    "std_k": 3.0,            # 稳态标准差 = max(下限, std_k*噪声)
    "mean_tol_frac": 0.25,   # |均值-目标| < max(5W, frac*|dp|)
    "hold_s": 1.0,           # 稳态需持续时长
    "max_transient_s": 30.0, # 暂态最长
    "lead_s": 1.0,           # 暂态起点 = 事件时刻 - lead
}


def _series_res(t5, t):
    if t5 is not None and np.asarray(t5).size > 2:
        return float(np.median(np.diff(t5)))
    return 1.0


def _isel(t, t0):
    return int(np.searchsorted(t, t0))


def estimate_series_noise(series):
    """5 Hz 序列逐样本噪声（差分 MAD / sqrt2）。"""
    t5 = series.get("t_fine")
    p5 = series.get("p_bus_fine")
    if t5 is None or p5 is None or len(p5) < 10:
        p = np.asarray(series["p_bus"], float)
        return robust_sigma(np.diff(p)) / np.sqrt(2.0)
    return robust_sigma(np.diff(np.asarray(p5, float))) / np.sqrt(2.0)


def segment_event(series, ev, cfg=None):
    """给单条事件填充暂态/稳态字段（原地修改并返回 ev）。

    输出字段
        t_transient_start : 事件前 lead_s 秒
        t_transient_end   : 功率进入稳态判据带并保持 hold_s 的首个时刻
        t_steady_start    : 同 t_transient_end
        steady_power      : 稳态段 [t_steady_start, +5s] 均值
        steady_std        : 该段标准差
        transient_s       : t_transient_end - t_transient_start
    """
    c = dict(SEG_DEFAULTS)
    if cfg:
        c.update(cfg)
    t5 = series.get("t_fine")
    p5 = series.get("p_bus_fine")
    if t5 is None or p5 is None or np.asarray(p5).size < 20:
        t5 = np.asarray(series["t"], float)
        p5 = np.asarray(series["p_bus"], float)
    t5 = np.asarray(t5, float)
    p5 = np.asarray(p5, float)
    res = _series_res(t5, series["t"])
    j = _isel(t5, ev.t)
    j = min(max(j, 1), p5.size - 2)

    noise = estimate_series_noise(series)
    # 稳态判据阈值
    std_thr = max(c["std_floor_w"], c["std_k"] * noise * np.sqrt(res))  # 窗内均值的标准差 ~ noise/sqrt(n)
    std_thr = max(c["std_floor_w"], c["std_k"] * noise)
    mean_tol = max(5.0, c["mean_tol_frac"] * abs(ev.dp))

    # 事件后目标电平（2~8 s 中位数）
    a0 = j + int(round(c["post_win_s"][0] / res))
    a1 = j + int(round(c["post_win_s"][1] / res))
    a1 = min(a1, p5.size)
    if a1 - a0 < 2:
        a0 = min(j + 1, p5.size - 2)
        a1 = min(a0 + 5, p5.size)
    post_level = float(np.median(p5[a0:a1]))

    # 从事件后开始，找首个满足"滚动窗 std<thr 且 |mean-post|<=tol"并持续 hold 的点
    hold_n = max(2, int(round(c["hold_s"] / res)))
    win_n = max(2, int(round(c["steady_win_s"] / res)))
    max_n = min(p5.size, j + int(round(c["max_transient_s"] / res)))
    steady_idx = None
    for s in range(max(2, j), max(2, max_n - hold_n)):
        seg = p5[s:s + hold_n]
        if seg.size < hold_n:
            break
        if float(np.std(seg)) > std_thr:
            continue
        # 滚动窗均值与目标电平一致性
        w0 = max(0, s - win_n + 1)
        if abs(float(np.mean(p5[w0:s + 1])) - post_level) > mean_tol:
            continue
        steady_idx = s
        break
    reached = steady_idx is not None
    if steady_idx is None:
        steady_idx = min(p5.size - 2, j + int(round(c["max_transient_s"] / res)))

    t_start = ev.t - c["lead_s"]
    t_end = float(t5[steady_idx])
    s0 = steady_idx
    s1 = min(p5.size, s0 + max(2, int(round(5.0 / res))))
    steady_power = float(np.mean(p5[s0:s1]))
    steady_std = float(np.std(p5[s0:s1]))

    ev.t_transient_start = float(t_start)
    ev.t_transient_end = t_end
    ev.t_steady_start = t_end
    ev.steady_power = steady_power
    ev.steady_std = steady_std
    ev.transient_s = float(t_end - t_start)
    ev.meta["steady_reached"] = bool(reached)
    ev.meta["post_level"] = post_level
    ev.meta["noise"] = float(noise)
    return ev


# ---------------------------------------------------------------- 电平栈 / 事件类型

def _levels_at(t, p, t_query, win_s=8.0):
    """事件前后稳态电平（1 Hz 序列、中位数）。"""
    j = _isel(t, t_query)
    n = p.size
    k = max(2, int(round(win_s / max(1e-6, float(np.median(np.diff(t)))))))
    pre = p[max(0, j - k):max(1, j - max(1, k // 3))]
    post = p[min(n, j + max(1, k // 3)):min(n, j + k)]
    pre_l = float(np.median(pre)) if pre.size else NAN
    post_l = float(np.median(post)) if post.size else NAN
    return pre_l, post_l


def reconstruct_levels(events, series, tol_frac=0.3, tol_abs=6.0):
    """电平栈重建：返回 (levels_after_list, types)。

    规则
        dp > 0 : 压栈（新增负载或档位上调） -> ON
        dp < 0 : 若新电平落在栈中某个已有电平（容差内） -> OFF（回退），并弹栈到该电平
                 否则 -> MODE（状态切换，未回到既有电平）
    """
    t = np.asarray(series["t"], float)
    p = np.asarray(series["p_bus"], float)
    base = float(np.percentile(p, 5))
    stack = [base]
    types, levels_before, levels_after = [], [], []
    for ev in events:
        lb, la = _levels_at(t, p, ev.t)
        lb = float(lb) if np.isfinite(lb) else stack[-1]
        la = float(la) if np.isfinite(la) else lb + ev.dp
        tol = max(tol_abs, tol_frac * abs(ev.dp))
        if ev.dp >= 0:
            typ = "ON"
            stack.append(la)
        else:
            hit = None
            for kk in range(len(stack) - 1, -1, -1):
                if abs(la - stack[kk]) <= tol:
                    hit = kk
                    break
            if hit is not None:
                typ = "OFF"
                del stack[hit + 1:]
            else:
                typ = "MODE"
                if stack:
                    stack[-1] = la
        types.append(typ)
        levels_before.append(lb)
        levels_after.append(la)
        ev.meta["level_before"] = lb
        ev.meta["level_after"] = la
    return types, levels_before, levels_after


# ---------------------------------------------------------------- 周期状态切换

def detect_cycles(events, min_period_s=15.0, max_period_s=900.0, amp_tol_frac=0.2,
                  min_repeats=3, period_tol_frac=0.35):
    """在事件序列上识别周期性状态切换（恒温循环 / 间歇加热 / 除霜等）。

    做法：把相邻的 (升, 降) 事件配成一次循环脉冲，若连续 >= min_repeats 个脉冲的
    幅值接近（误差 < amp_tol_frac）且周期接近（误差 < period_tol_frac），则标记为周期状态。
    返回 list[dict]: {start, end, period_s, amplitude_w, n_cycles, member_idx}
    """
    ev = list(events)
    n = len(ev)
    pulses = []
    i = 0
    while i < n - 1:
        if ev[i].dp > 0 and ev[i + 1].dp < 0:
            amp = 0.5 * (ev[i].dp - ev[i + 1].dp)
            per = ev[i + 1].t - ev[i].t
            if amp > 5.0 and min_period_s <= per <= max_period_s:
                pulses.append({"on": i, "off": i + 1, "amp": amp, "per": per})
        i += 1
    runs = []
    k = 0
    while k < len(pulses):
        run = [pulses[k]]
        for m in range(k + 1, len(pulses)):
            if pulses[m]["on"] != run[-1]["off"] + 1:
                break
            if abs(pulses[m]["amp"] - run[-1]["amp"]) > amp_tol_frac * run[-1]["amp"]:
                break
            if abs(pulses[m]["per"] - run[-1]["per"]) > period_tol_frac * run[-1]["per"]:
                break
            run.append(pulses[m])
        if len(run) >= min_repeats:
            amps = np.array([q["amp"] for q in run])
            pers = np.array([q["per"] for q in run])
            member = set()
            for q in run:
                member.add(q["on"])
                member.add(q["off"])
            runs.append({
                "start": float(ev[min(member)].t),
                "end": float(ev[max(member)].t),
                "period_s": float(np.median(pers)),
                "amplitude_w": float(np.median(amps)),
                "n_cycles": int(len(run)),
                "member_idx": sorted(member),
            })
            for idx in member:
                ev[idx].meta["cycle"] = True
                ev[idx].meta["cycle_period_s"] = float(np.median(pers))
                ev[idx].meta["cycle_amp_w"] = float(np.median(amps))
            k += len(run)
        else:
            k += 1
    return runs


def run_state_machine(events, series, seg_cfg=None, cyc_cfg=None):
    """对检测到的事件序列执行：分段 -> 电平栈 -> 周期识别。原地修改并返回 events。

    返回 (events, info)：info 含 types/levels/cycles。
    """
    for ev in events:
        segment_event(series, ev, seg_cfg)
    types, lb, la = reconstruct_levels(events, series)
    cycles = detect_cycles(events, **(cyc_cfg or {}))
    for ev, typ in zip(events, types):
        ev.state_label = typ
        ev.is_state_switch = (typ == "MODE") or bool(ev.meta.get("cycle"))
        if ev.meta.get("cycle") and typ != "MODE":
            ev.state_label = "CYCLE_" + typ
    info = {"types": types, "level_before": lb, "level_after": la, "cycles": cycles}
    return events, info

# ---------------------------------------------------------------- 支路状态序列

def branch_state_runs(series, branch: int, min_step_w: float = 8.0,
                      min_dwell_s: float = 2.0, lag_s: float = 2.0,
                      win_s: int = 5):
    """由单条支路功率重建"状态序列"（电平运行段）。

    做法：把 5 Hz 支路功率降到 1 Hz -> 复用 MeanShiftDetector 找台阶 ->
          用台阶后的稳态电平重建运行段 -> 合并相近电平。
    返回 [{"t0","t1","power","dwell_s"}]（t 为 epoch 秒）。
    """
    from .events import MeanShiftDetector
    t5 = np.asarray(series["t_fine"], float)
    pf = np.asarray(series["p_fine"], float)
    p5 = pf[:, int(branch) - 1]
    res = float(np.median(np.diff(t5)))
    step = max(1, int(round(1.0 / res)))
    n1 = p5.size // step
    if n1 < 10:
        return []
    p1 = p5[:n1 * step].reshape(n1, step).mean(axis=1)
    t1 = t5[:n1 * step:step]
    pseudo = {"t": t1, "p_bus": p1, "t_fine": t5, "p_bus_fine": p5}
    det = MeanShiftDetector(win_s=win_s, lag_s=int(lag_s), k_sigma=4.0,
                            abs_floor=min_step_w, min_gap_s=max(3.0, min_dwell_s))
    evs = det.detect(pseudo)
    # 用台阶后的稳态电平重建运行段
    runs = []
    t_cur = float(t1[0])
    lvl = float(np.median(p1[:max(3, min(10, p1.size))]))
    for ev in evs:
        j = int(np.searchsorted(t1, ev.t))
        a = min(p1.size, j + int(round(1.0)))
        b = min(p1.size, j + int(round(4.0)))
        if b - a < 2:
            continue
        new_lvl = float(np.median(p1[a:b]))
        if abs(new_lvl - lvl) < 0.5 * min_step_w:
            continue
        runs.append({"t0": t_cur, "t1": float(t1[min(j, t1.size - 1)]),
                     "power": lvl, "dwell_s": float(t1[min(j, t1.size - 1)] - t_cur)})
        t_cur = float(t1[min(j, t1.size - 1)])
        lvl = new_lvl
    runs.append({"t0": t_cur, "t1": float(t1[-1]), "power": lvl,
                 "dwell_s": float(t1[-1] - t_cur)})
    # 合并相近电平的相邻段
    merged = []
    for r in runs:
        if merged and abs(r["power"] - merged[-1]["power"]) < 0.5 * min_step_w:
            merged[-1]["t1"] = r["t1"]
            merged[-1]["dwell_s"] = merged[-1]["t1"] - merged[-1]["t0"]
        else:
            merged.append(dict(r))
    return [r for r in merged if r["dwell_s"] >= min_dwell_s]


def label_branch_states(runs, branch_truth_records, branch: int = None):
    """用真值支路事件给运行段打设备标签（ON 之后归该设备，OFF 之后归 off）。"""
    if branch is None:
        branch = int(runs[0]["branch"]) if runs else 0
    recs = sorted([r for r in branch_truth_records if int(r.get("cid") or 0) == int(branch)],
                  key=lambda x: x["t"])
    out = []
    for r in runs:
        active, last = None, None
        for tr in recs:
            if tr["t"] <= r["t0"]:
                last = tr
            else:
                break
        if last is not None:
            active = last.get("cls") or last["device"]
        just = None
        for tr in recs:
            if abs(tr["t"] - r["t0"]) <= 8.0 and abs(tr["t"] - r["t1"]) <= 1e9:
                just = tr
                break
        out.append({**r, "branch": branch, "device": active or "off",
                    "device_at_start": just["device"] if just else ""})
    return out