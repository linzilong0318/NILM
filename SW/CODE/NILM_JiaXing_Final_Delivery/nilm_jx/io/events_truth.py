# -*- coding: utf-8 -*-
"""事件真值解析：analysis_*.json -> EventRecord（带绝对时间戳）。

analysis_*.json 由采集方脚本生成，字段含义
--------------------------------------------
scenario : 场景名（可能为空）
t0       : 会话墙钟起点 "HH:MM:SS.mmm"
events[] : {device, cid, rec(记录/人工上报时刻), det(脚本检出时刻),
            err_s, step_w(阶跃功率), win, verdict(PASS/FAIL/LOW)}
steady[] : {win(窗口名), cid, p_w, valid_s, span_s}
fs       : 采样率
"""
from __future__ import annotations

import os
import json
import datetime as _dt
import numpy as np

from .. import config as C


# 事件动作分类（中文关键词）
_ACTION_KEYS = [
    ("开", "ON"), ("启动", "ON"), ("插上", "ON"), ("接入", "ON"), ("复开", "ON"),
    ("关", "OFF"), ("停", "OFF"), ("拔下", "OFF"), ("关闭", "OFF"), ("完毕", "OFF"), ("取消", "OFF"),
    ("切", "MODE"), ("转", "MODE"), ("提速", "MODE"), ("档", "MODE"),
]


class EventRecord:
    """一条真值事件。"""

    __slots__ = ("session", "device", "tokens", "action", "cid", "t_rec", "t_det",
                 "step_w", "verdict", "raw", "t_rec_raw", "t_det_raw")

    def __init__(self, session, device, cid, t_rec, t_det, step_w, verdict, raw=None):
        self.session = session
        self.device = device
        self.tokens = tokenize_device(device)
        self.action = classify_action(device)
        self.cid = cid
        self.t_rec = t_rec
        self.t_det = t_det
        self.step_w = step_w
        self.verdict = verdict
        self.raw = raw or {}

    @property
    def is_composite(self) -> bool:
        return len(self.tokens) > 1

    @property
    def label(self) -> str:
        return "+".join(self.tokens) if self.tokens else self.device

    def __repr__(self) -> str:
        return (f"Event({self.session}, {self.device!r}, cid={self.cid}, "
                f"t={fmt_clock(self.t_rec)}, dP={self.step_w}, {self.verdict})")


def tokenize_device(device: str):
    """把 '洗衣机+水泵(第一轮) 停' 拆成规范类名列表。"""
    if not device:
        return []
    s = device
    for sep in ("（", "(", " "):
        if sep in s:
            s = s.split(sep)[0]
    parts = [p for p in s.replace("～", "~").split("+") if p]
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # LED1~3 之类
        if p.startswith("LED"):
            out.append("LED照明")
            continue
        # 电视机 -> 电视
        if p == "电视机":
            p = "电视"
        if p == "台式机":
            p = "台式机"
        out.append(C.SINGLE_LOAD_CLASSES.get(p, p))
    # 去重保序
    seen, uniq = set(), []
    for t in out:
        if t not in seen:
            seen.add(t)
            uniq.append(t)
    return uniq


def classify_action(device: str) -> str:
    tail = device or ""
    for kw, act in _ACTION_KEYS:
        if kw in tail:
            return act
    return "UNKNOWN"


def fmt_clock(epoch: float) -> str:
    if epoch is None or not np.isfinite(epoch):
        return "--:--:--"
    return _dt.datetime.fromtimestamp(float(epoch)).strftime("%H:%M:%S")


def _clock_seconds(s: str) -> float:
    """'13:51:00.000' -> 49860.0"""
    if not s:
        return float("nan")
    s = s.strip()
    if " " in s:  # 可能带日期
        s = s.split(" ")[-1]
    hh, mm, ss = s.split(":")
    return int(hh) * 3600 + int(mm) * 60 + float(ss)


def _day_base(epoch_ref: float) -> float:
    """epoch_ref 所在自然日 00:00:00 的 epoch（本地时区）。"""
    d = _dt.datetime.fromtimestamp(epoch_ref)
    return _dt.datetime(d.year, d.month, d.day).timestamp()


def session_t0_epoch(session_id: str) -> float:
    """会话首个采样点的 epoch 秒（用于把墙钟时间映射到 epoch）。"""
    from .loader import discover_session
    sess = discover_session(session_id)
    return sess.t_start


def _load_json(path: str):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------- 时间标定
#
# 【重要发现】采集器写入的采样时间戳相对人工记录的墙钟存在系统性滞后：
#   信号时间 ≈ 人工记录时间 + offset，offset 在 +3 ~ +25 s 之间（各批次不同）。
#   原因：采集端存在 backlog 缓冲（manifest 里 backlog_s 最大 24 s）。
#   此外人工记录本身是"计划时刻"，量化到 :00/:30，残余抖动 MAD ≈ 8 ~ 30 s。
# 因此事件匹配必须用较大时间容差（建议 ≥ 60 s）+ ΔP 一致性双重判据。

OFFSET_CACHE = os.path.join(C.METRIC_ROOT, "time_offsets.json")


def _branch_fine(session_id: str, cid: int):
    from .loader import get_power_series
    ser = get_power_series(session_id, verbose=False)
    return ser["t_fine"], ser["p_fine"][:, cid - 1]


def estimate_time_offset(session_id: str, verbose: bool = False) -> float:
    """估计会话的"信号时间 − 人工记录时间"偏移（秒）。

    做法：对每个 PASS 事件，在其所报支路上找 ±窗口内最显著功率阶跃，
    取 (阶跃时刻 − 记录时刻) 的中位数（MAD 截尾后）。
    """
    ev = load_truth_events(session_id, corrected=False)
    ev = [e for e in ev if e.verdict == "PASS" and e.cid and e.step_w]
    if not ev:
        return 0.0
    try:
        delays = []
        cache = {}
        for e in ev:
            cid = int(e.cid)
            if cid not in cache:
                cache[cid] = _branch_fine(session_id, cid)
            t5, p = cache[cid]
            m = (t5 >= e.t_rec - 45) & (t5 <= e.t_rec + 150)
            if m.sum() < 20:
                continue
            pp, tt = p[m], t5[m]
            d = np.diff(pp)
            k = int(np.argmax(np.abs(d)))
            if k + 4 >= pp.size or k < 4:
                continue
            dp = float(pp[k + 1:k + 3].mean() - pp[k - 3:k - 1].mean())
            if abs(dp) < 0.5 * abs(e.step_w) or np.sign(dp) != np.sign(e.step_w):
                continue
            delays.append(tt[k + 1] - e.t_rec)
        if len(delays) < 3:
            return 0.0
        a = np.asarray(delays, float)
        med = float(np.median(a))
        mad = float(np.median(np.abs(a - med)))
        keep = np.abs(a - med) <= max(3.0 * mad, 5.0)
        off = float(np.median(a[keep])) if keep.any() else med
        if verbose:
            print(f"  offset[{session_id}] = {off:+.1f}s (n={a.size}, inlier={int(keep.sum())}, MAD={mad:.1f}s)")
        return off
    except Exception:  # noqa: BLE001
        return 0.0


def get_time_offsets(force: bool = False, verbose: bool = False):
    """全部会话的时间偏移（带 JSON 缓存）。"""
    if not force and os.path.exists(OFFSET_CACHE):
        try:
            with open(OFFSET_CACHE, encoding="utf-8") as fh:
                d = json.load(fh)
            return {k: float(v) for k, v in d.items()}
        except Exception:  # noqa: BLE001
            pass
    offsets = {}
    for sid in C.TRUTH_FILES:
        offsets[sid] = estimate_time_offset(sid, verbose=verbose)
    try:
        with open(OFFSET_CACHE, "w", encoding="utf-8") as fh:
            json.dump(offsets, fh, ensure_ascii=False, indent=2)
    except Exception:  # noqa: BLE001
        pass
    return offsets


def load_truth_events(session_id: str, only_pass: bool = False, corrected: bool = True):
    """读取某个会话的事件真值（带绝对 epoch 时间）。

    corrected=True 时，t_rec/t_det 已加上采集器时钟偏移校正（见 estimate_time_offset），
    使其与信号时间一致；原始值保留在 t_rec_raw / t_det_raw。

    FAIL 表示采集方脚本未检出（功率变化过小），仍然可能是真实事件；
    默认保留，由调用方按 verdict 过滤。
    """
    path = C.TRUTH_FILES.get(session_id)
    if not path or not os.path.exists(path):
        return []
    d = _load_json(path)
    t0_clock = _clock_seconds(d.get("t0", "00:00:00"))
    try:
        t0_epoch = session_t0_epoch(session_id)
    except Exception:  # noqa: BLE001
        return []
    base_day = _day_base(t0_epoch)
    events = []
    for e in d.get("events", []):
        if only_pass and e.get("verdict") not in ("PASS",):
            continue
        clock = _clock_seconds(e.get("rec", ""))
        if not np.isfinite(clock):
            continue
        # 跨天处理：若墙钟比 t0 早 12h 以上，认为进入次日
        delta = clock - t0_clock
        if delta < -12 * 3600:
            delta += 24 * 3600
        t_rec = t0_epoch + delta
        td = _clock_seconds(e.get("det", "")) if e.get("det") else float("nan")
        if np.isfinite(td):
            dd = td - t0_clock
            if dd < -12 * 3600:
                dd += 24 * 3600
            t_det = t0_epoch + dd
        else:
            t_det = float("nan")
        rec = EventRecord(
            session=session_id,
            device=e.get("device"),
            cid=e.get("cid"),
            t_rec=t_rec,
            t_det=t_det,
            step_w=e.get("step_w"),
            verdict=e.get("verdict"),
            raw=e,
        )
        rec.t_rec_raw = t_rec
        rec.t_det_raw = t_det
        events.append(rec)
    if corrected:
        off = get_time_offsets().get(session_id, 0.0)
        for rec in events:
            rec.t_rec = rec.t_rec_raw + off
            if np.isfinite(rec.t_det_raw):
                rec.t_det = rec.t_det_raw + off
    events.sort(key=lambda x: x.t_rec)
    return events


def load_all_truth_events(only_pass: bool = False):
    out = {}
    for sid in C.TRUTH_FILES:
        ev = load_truth_events(sid, only_pass=only_pass)
        if ev:
            out[sid] = ev
    return out


def truth_event_matches(session_id: str, tol_s: float = 90.0, min_dp_ratio: float = 0.5,
                        verbose: bool = False):
    """把每条真值事件与其支路上"真实发生的阶跃"对齐。

    背景：人工记录时刻与信号时刻存在系统性偏移（已校正）且残余抖动 MAD ≈ 8~30 s，
    所以不能直接在记录时刻取差值，必须在 ±tol_s 窗口内找与 step_w 同号、幅值
    ≥ min_dp_ratio*|step_w| 的最显著阶跃。

    返回 list[dict]: {device, cid, t_truth, t_step, dt, dp_truth, dp_actual, matched, verdict}
    """
    from .loader import get_power_series
    ser = get_power_series(session_id, verbose=False)
    t5, pf = ser["t_fine"], ser["p_fine"]
    out = []
    cache = {}
    for e in load_truth_events(session_id):
        if not e.cid or e.step_w is None:
            continue
        cid = int(e.cid)
        if cid not in cache:
            cache[cid] = pf[:, cid - 1]
        p = cache[cid]
        m = (t5 >= e.t_rec - tol_s) & (t5 <= e.t_rec + tol_s)
        rec = {"device": e.device, "cid": cid, "t_truth": e.t_rec,
               "t_step": None, "dt": None, "dp_truth": float(e.step_w),
               "dp_actual": None, "matched": False, "verdict": e.verdict}
        if m.sum() >= 20:
            pp, tt = p[m], t5[m]
            d = np.diff(pp)
            k = int(np.argmax(np.abs(d)))
            if 4 <= k < pp.size - 4:
                dp = float(pp[k + 1:k + 3].mean() - pp[k - 3:k - 1].mean())
                ok = (abs(dp) >= min_dp_ratio * abs(e.step_w)) and (np.sign(dp) == np.sign(e.step_w))
                rec.update({"t_step": float(tt[k + 1]), "dt": float(tt[k + 1] - e.t_rec),
                            "dp_actual": dp, "matched": bool(ok)})
        out.append(rec)
    if verbose:
        n = len(out)
        nm = sum(1 for r in out if r["matched"])
        print(f"  truth_event_matches[{session_id}]: {n} 条, 支路阶跃可对齐 {nm} "
              f"({nm/max(n,1)*100:.0f}%)")
    return out


def _detect_steps_on_branch(p, t, thr_w=10.0, nms_s=6.0, smooth=3):
    """在单支路 5 Hz 功率序列上检测显著阶跃（非极大抑制），返回 [(t_step, dp)]。"""
    p = np.asarray(p, float)
    if p.size < 8:
        return []
    ps = np.convolve(p, np.ones(smooth) / smooth, mode="same")
    d = np.zeros_like(ps)
    d[3:] = ps[3:] - ps[:-3]
    thr = max(thr_w, 4.0 * float(np.median(np.abs(d - np.median(d)))))
    idx = np.where(np.abs(d) > thr)[0]
    out = []
    if idx.size == 0:
        return out
    order = idx[np.argsort(-np.abs(d[idx]))]
    taken = []
    for k in order:
        if any(abs(t[k] - t[j]) < nms_s for j in taken):
            continue
        taken.append(k)
    for k in sorted(taken):
        out.append((float(t[k]), float(d[k])))
    return out


def align_truth_events(session_id: str, tol_s: float = 120.0, dp_rel_tol: float = 0.75,
                       verbose: bool = False):
    """把真值事件与信号里【真实发生的阶跃】一一对齐（按支路、顺序保持）。

    这是本项目所有"事件级样本"的基准：对齐后的 t_event 就是信号里的真实事件时刻，
    后续特征窗、暂态窗都应以它为准（人工记录时刻有 ~10~30 s 抖动）。

    返回 list[dict]：session, device, tokens, action, cid, t_truth, t_event,
                      dp_truth, dp_actual, matched, verdict
    """
    from .loader import get_power_series
    ser = get_power_series(session_id, verbose=False)
    t5, pf = ser["t_fine"], ser["p_fine"]
    events = [e for e in load_truth_events(session_id) if e.cid and e.step_w is not None]
    out = []
    by_branch = {}
    for e in events:
        by_branch.setdefault(int(e.cid), []).append(e)
    for cid, evs in by_branch.items():
        evs.sort(key=lambda x: x.t_rec)
        steps = _detect_steps_on_branch(pf[:, cid - 1], t5)
        # 1) 生成全部候选配对 (cost, 事件下标, 阶跃下标)
        cands = []
        for ei, e in enumerate(evs):
            for si, (ts, dp) in enumerate(steps):
                dt = abs(ts - e.t_rec)
                if dt > tol_s or np.sign(dp) != np.sign(e.step_w):
                    continue
                rel = abs(dp - e.step_w) / max(abs(e.step_w), 20.0)
                if rel > dp_rel_tol:
                    continue
                cands.append((dt / tol_s + rel, ei, si))
        cands.sort()
        # 2) 全局贪心按代价升序分配（不强制顺序，兼容真值漏记/合并）
        used_s, used_e = set(), set()
        assign = {}
        for cost, ei, si in cands:
            if ei in used_e or si in used_s:
                continue
            used_e.add(ei)
            used_s.add(si)
            assign[ei] = si
        for ei, e in enumerate(evs):
            rec = {"session": session_id, "device": e.device, "tokens": e.tokens,
                   "action": e.action, "cid": cid, "t_truth": e.t_rec, "t_event": None,
                   "dp_truth": float(e.step_w), "dp_actual": None, "matched": False,
                   "verdict": e.verdict}
            if ei in assign:
                ts, dp = steps[assign[ei]]
                rec.update({"t_event": ts, "dp_actual": dp, "matched": True})
            out.append(rec)
    out.sort(key=lambda r: (r["t_truth"] if r["t_event"] is None else r["t_event"]))
    if verbose:
        nm = sum(1 for r in out if r["matched"])
        print(f"  align_truth_events[{session_id}]: {len(out)} 条, 对齐 {nm} ({nm/max(len(out),1)*100:.0f}%)")
    return out


def load_steady_labels(session_id: str):
    """稳态功率标注（用于校验功率计算与特征）。"""
    path = C.TRUTH_FILES.get(session_id)
    if not path or not os.path.exists(path):
        return []
    d = _load_json(path)
    return d.get("steady", [])


def truth_summary():
    """真值汇总：每个会话的事件数、涉及设备数、PASS 率。"""
    rows = []
    for sid in C.TRUTH_FILES:
        ev = load_truth_events(sid)
        if not ev:
            continue
        n = len(ev)
        npass = sum(1 for e in ev if e.verdict == "PASS")
        classes = sorted({t for e in ev for t in e.tokens})
        rows.append({
            "session": sid,
            "n_events": n,
            "n_pass": npass,
            "pass_rate": round(npass / n, 3) if n else None,
            "n_classes": len(classes),
            "classes": "|".join(classes),
            "duration_min": round((max(e.t_rec for e in ev) - min(e.t_rec for e in ev)) / 60, 1),
        })
    return rows
