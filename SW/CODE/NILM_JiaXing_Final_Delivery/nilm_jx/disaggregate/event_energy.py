# -*- coding: utf-8 -*-
"""事件驱动分类电量分解（Event-driven Class Energy Disaggregation）。

核心思想
--------
根据**事件检测记录**（时间 t、功率阶跃 ΔP、方向 ON/OFF/MODE）和**负荷种类识别结果**
（每个事件对应的类别标签；未识别/拒识记为“未知”），维护各类负荷的活跃实例状态，
在相邻事件之间对各类有功功率做时间积分，得到：

1) 逐事件归因表；
2) 逐日历周期（日/周/月/年）的分类电量（kWh）；
3) 各类负荷在观测时间段内的平均电量：
   - 日历周期均值：总电量 / 有监测覆盖的日/周/月/年桶数量；
   - 时长折算均值：总电量 / 有效监测小时数 × 一天/一周/一月/一年小时数（适用于短时段数据折算）。

算法
----
- ON 事件：为对应类别新增一个活跃实例（功率 = |ΔP|）；6
- OFF 事件：优先在同类活跃实例中按功率最接近原则匹配并移除；若识别为未知，
  则在全类别活跃实例中按功率容差匹配（容差 = max(abs_tol, rel_tol·max(P,|ΔP|))）；
- MODE/STEP 事件：对对应类别活跃实例做功率增量更新（ΔP 可正可负）；
- 未知/拒识类事件：默认忽略并计数，track 模式下单独统计未知实例；
- 在相邻事件时刻（以及会话观测起止边界）之间，按各类活跃实例功率和积分：
  E_c = Σ P_c(t)·Δt / 3.6e6（kWh），跨日界线时按本地时区日切分后归入日/周/月/年桶。

所有时间戳按可配置时区（默认 Asia/Shanghai = UTC+8）换算日历周期。
"""
from __future__ import annotations

import logging
import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

PERIODS = ("day", "week", "month", "year")
PERIOD_SECONDS = {
    "day": 86400.0,
    "week": 7.0 * 86400.0,
    "month": 30.0 * 86400.0,
    "year": 365.0 * 86400.0,
}
DEFAULT_UNKNOWN = "未知"
PREDICTION_COLS = ("pred_class", "recognized_class", "cls_pred", "top1_label")
logger = logging.getLogger("nilm.event_energy")


@dataclass
class ActiveInstance:
    cls: str
    power_w: float
    t_on: float
    event_index: int
    session: str


@dataclass
class EventRecord:
    session: str
    t: float
    dp: float
    direction: str = ""
    label: str = ""
    accepted: bool = True
    raw: Dict[str, Any] = field(default_factory=dict)


def _split_pipe(val: Any) -> List[str]:
    if val is None:
        return []
    s = str(val).strip()
    if not s or s.lower() in ("nan", "none", "null"):
        return []
    return [x.strip() for x in s.split("|") if x.strip()]


def _first_nonempty(row: Dict[str, Any], cols: Sequence[str]) -> str:
    for c in cols:
        if c in row:
            v = row.get(c)
            if v is None:
                continue
            s = str(v).strip()
            if s and s.lower() not in ("nan", "none", "null"):
                return s
    return ""


def _to_bool(v: Any, default: bool = True) -> bool:
    if v is None:
        return default
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    s = str(v).strip().lower()
    if s in ("", "nan", "none", "null"):
        return default
    if s in ("0", "false", "no", "n", "reject", "rejected"):
        return False
    if s in ("1", "true", "yes", "y", "accept", "accepted"):
        return True
    return default


def normalize_direction(direction: Any, dp: float) -> str:
    s = "" if direction is None else str(direction).strip().upper()
    if any(k in s for k in ("OFF", "关", "断")):
        return "OFF"
    if any(k in s for k in ("MODE", "STEP", "模式", "档位")):
        return "MODE"
    if any(k in s for k in ("ON", "开", "合")):
        return "ON"
    return "ON" if float(dp) >= 0.0 else "OFF"


def _accepted(row):
    return all(_to_bool(row.get(col)) for col in ("accepted", "guard_accepted", "is_accepted", "rec_ok"))


def event_label_columns(rows):
    """按整表选择标签来源，不能用标注填补缺失预测。"""
    keys = {k for row in rows for k in row}
    if keys.intersection(PREDICTION_COLS):
        return PREDICTION_COLS
    if "class_label" in keys or "label" in keys:
        return ("class_label", "label")
    return ("cls_truth",)


def parse_event_rows(rows: Iterable[Dict[str, Any]], label_cols: Sequence[str] = (),
                     direction_col: str = "direction", t_col: str = "t",
                     dp_col: str = "dp", session_col: str = "session",
                     unknown_label: str = DEFAULT_UNKNOWN) -> List[EventRecord]:
    """把 CSV/dict 行解析为 EventRecord；label_cols 依次取第一个非空列作为识别类别。"""
    if not label_cols:
        rows = list(rows)
        label_cols = event_label_columns(rows)
    out: List[EventRecord] = []
    for i, r in enumerate(rows):
        if session_col not in r and t_col not in r:
            continue
        try:
            t = float(r.get(t_col, "nan"))
            dp = float(r.get(dp_col, "nan"))
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(t) and math.isfinite(dp)):
            continue
        sess = str(r.get(session_col, "") or "").strip()
        raw_label = _first_nonempty(r, label_cols)
        lb = raw_label.strip()
        if lb.lower() in ("", "nan", "none", "null", "unknown", "未知", "unrecognized", "reject"):
            lb = unknown_label
        accepted = _accepted(r)
        if not accepted:
            lb = unknown_label
        direction = normalize_direction(r.get(direction_col, ""), dp)
        out.append(EventRecord(session=sess, t=t, dp=dp, direction=direction,
                               label=lb or unknown_label, accepted=accepted,
                               raw=dict(r)))
    return out


def _pair_by_time(events, records, tol_s):
    """按时序一对一匹配，先最大化匹配数，再最小化总时间偏差。"""
    records.sort()
    times = [t for t, _, _ in records]
    # 树状数组存储前缀最优链，只枚举容差内的候选，不建立全量距离矩阵。
    best = [(0, 0.0, None)] * (len(records) + 1)

    def prefix(j):
        result = best[0]
        while j:
            if best[j][:2] > result[:2]:
                result = best[j]
            j -= j & -j
        return result

    for t, i, eid in sorted(events):
        # 倒序处理，保证本事件的候选不会接到自身。
        for k in reversed(range(bisect_left(times, t - tol_s), bisect_right(times, t + tol_s))):
            tr, ri, rid = records[k]
            if eid and rid:  # 双方均有编号时只允许精确关联
                continue
            n, score, prev = prefix(k)
            candidate = (n + 1, score - abs(t - tr), (i, ri, prev))
            j = k + 1
            while j < len(best):
                if candidate[:2] > best[j][:2]:
                    best[j] = candidate
                j += j & -j
    link = prefix(len(records))[2]
    while link is not None:
        i, ri, link = link
        yield i, ri


def merge_recognition(events: List[Dict[str, Any]], rec_rows: Iterable[Dict[str, Any]],
                      label_cols: Sequence[str] = ("pred_class", "recognized_class",
                                                   "class_label", "cls_pred", "top1_label"),
                      session_col: str = "session", t_col: str = "t",
                      tol_s: float = 2.0) -> List[Dict[str, Any]]:
    """优先使用会话内唯一事件号，其余在同会话内一对一关联。未匹配的事件标为未知。"""
    if not math.isfinite(tol_s) or tol_s < 0:
        raise ValueError("recognition tolerance must be finite and nonnegative")
    recs = list(rec_rows)
    def index(rows):
        by_id, global_ids = defaultdict(list), defaultdict(list)
        for i, row in enumerate(rows):
            eid = _first_nonempty(row, ("event_id",))
            if eid:
                by_id[_first_nonempty(row, (session_col,)), eid].append(i)
                global_ids[eid].append(i)
        return by_id, global_ids

    event_ids, all_events = index(events)
    rec_ids, all_recs = index(recs)
    matches = {}
    for (session, eid), indices in event_ids.items():
        candidates = rec_ids.get((session, eid), [])
        if not candidates and len(all_events[eid]) == len(all_recs[eid]) == 1:
            # 只有全局唯一的编号才能用于缺少会话列的识别表。
            if not session or ("", eid) in rec_ids:
                candidates = all_recs[eid]
        if len(indices) == len(candidates) == 1:
            matches[indices[0]] = candidates[0]

    def unpaired(rows, used, ids):
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            session = _first_nonempty(row, (session_col,))
            eid = _first_nonempty(row, ("event_id",))
            if i in used or (eid and len(ids[session, eid]) > 1):
                continue
            try:
                t = float(row.get(t_col))
            except (TypeError, ValueError):
                continue
            if math.isfinite(t):
                groups[session].append((t, i, eid))
        return groups

    erows = unpaired(events, matches, event_ids)
    rrows = unpaired(recs, set(matches.values()), rec_ids)
    for session in erows.keys() & rrows.keys():
        matches.update(_pair_by_time(erows[session], rrows[session], tol_s))
    for i, e in enumerate(events):
        r = recs[matches[i]] if i in matches else {}
        e["pred_class"] = _first_nonempty(r, label_cols) or DEFAULT_UNKNOWN
        e["accepted"] = i in matches and _accepted(r)
        e["recognition_matched"] = i in matches
    return events


def _tz(offset_hours: float) -> timezone:
    return timezone(timedelta(hours=float(offset_hours)))


def _local_time(ts: float, tz: timezone) -> datetime:
    # 相对秒起点为 0 时，本地日历桶可能早于 Unix 纪元，Windows 的 fromtimestamp 会拒绝。
    return (datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=ts)).astimezone(tz)


def _local_midnight_ts(ts: float, tz: timezone) -> float:
    dt = _local_time(ts, tz)
    return datetime(dt.year, dt.month, dt.day, tzinfo=tz).timestamp()


def bucket_key(ts: float, period: str, tz: timezone) -> Tuple[str, float, float]:
    """返回 (key, start_ts, end_ts)，按本地时区日历周期。"""
    dt = _local_time(ts, tz)
    if period == "day":
        start = datetime(dt.year, dt.month, dt.day, tzinfo=tz)
        end = start + timedelta(days=1)
        key = start.strftime("%Y-%m-%d")
    elif period == "week":
        d0 = dt - timedelta(days=dt.weekday())
        start = datetime(d0.year, d0.month, d0.day, tzinfo=tz)
        end = start + timedelta(days=7)
        iso = dt.isocalendar()
        key = "%04d-W%02d" % (iso[0], iso[1])
    elif period == "month":
        start = datetime(dt.year, dt.month, 1, tzinfo=tz)
        if dt.month == 12:
            end = datetime(dt.year + 1, 1, 1, tzinfo=tz)
        else:
            end = datetime(dt.year, dt.month + 1, 1, tzinfo=tz)
        key = "%04d-%02d" % (dt.year, dt.month)
    elif period == "year":
        start = datetime(dt.year, 1, 1, tzinfo=tz)
        end = datetime(dt.year + 1, 1, 1, tzinfo=tz)
        key = "%04d" % dt.year
    else:
        raise ValueError("unknown period: %s" % period)
    return key, start.timestamp(), end.timestamp()


def _iso_local(ts: float, tz: timezone) -> str:
    return _local_time(ts, tz).isoformat()


def _covered_keys(start: float, end: float, tz: timezone) -> Dict[str, set]:
    out = {p: set() for p in PERIODS}
    if end <= start:
        return out
    cur = _local_midnight_ts(start, tz)
    while cur < end:
        for p in PERIODS:
            out[p].add(bucket_key(cur, p, tz)[0])
        cur += 86400.0
    return out


def _pick_instance(active: List[ActiveInstance], cls: Optional[str], dp_abs: float,
                   match_tol_rel: float, match_tol_abs: float,
                   unknown_label: str = DEFAULT_UNKNOWN,
                   off_match_policy: str = "safe"):
    """按类别/功率匹配活跃实例。

    返回 (index, diff, mode, meta)：
      mode ∈ {same_class, known_off_to_unknown, cross_class_legacy,
              unknown_off_to_unknown, unknown_off_to_any, none}
    off_match_policy:
      - legacy：旧行为：同类无匹配时允许跨类匹配任意活跃实例（可能误移除其他已知类实例）；
      - safe：已知类别 OFF 仅匹配同类或“未知”实例，禁止抢占其他已知类别实例；
              未知 OFF 优先匹配未知实例，再按功率容差匹配任意实例。
    """
    meta: Dict[str, Any] = {}

    def within(pool, mode):
        cand = []
        for i, a in pool:
            tol = max(float(match_tol_abs),
                      float(match_tol_rel) * max(a.power_w, dp_abs, 1e-9))
            diff = abs(a.power_w - dp_abs)
            if diff <= tol:
                cand.append((i, diff, a, tol))
        if not cand:
            return None
        i, diff, inst, tol = min(cand, key=lambda x: (x[1], -x[2].t_on))
        meta.update({"tol": round(float(tol), 3), "matched_class": inst.cls})
        return (i, diff, mode, meta)

    def nearest_meta():
        if not active:
            return
        ni = min(range(len(active)), key=lambda i: abs(active[i].power_w - dp_abs))
        na = active[ni]
        meta.update({
            "nearest_class": na.cls,
            "nearest_power_w": round(na.power_w, 2),
            "nearest_diff_w": round(abs(na.power_w - dp_abs), 2),
            "nearest_tol_w": round(max(float(match_tol_abs), float(match_tol_rel) * max(na.power_w, dp_abs, 1e-9)), 2),
        })

    if off_match_policy == "legacy":
        # 严格复现旧逻辑：同类优先，否则在全部 active 中按功率容差最近匹配
        if cls is not None:
            same = [(i, a) for i, a in enumerate(active) if a.cls == cls]
            if same:
                i, inst = min(same, key=lambda x: (abs(x[1].power_w - dp_abs), -x[1].t_on))
                meta.update({"tol": 0.0, "matched_class": inst.cls})
                return i, abs(inst.power_w - dp_abs), "same_class", meta
            res = within(list(enumerate(active)), "cross_class_legacy")
            if res:
                return res
        else:
            res = within(list(enumerate(active)), "unknown_off_to_any")
            if res:
                return res
        nearest_meta()
        return None, None, "none", meta

    # safe 策略
    if cls is not None:
        same = [(i, a) for i, a in enumerate(active) if a.cls == cls]
        if same:
            i, inst = min(same, key=lambda x: (abs(x[1].power_w - dp_abs), -x[1].t_on))
            meta.update({"tol": 0.0, "matched_class": inst.cls})
            return i, abs(inst.power_w - dp_abs), "same_class", meta
        unk = [(i, a) for i, a in enumerate(active) if a.cls == unknown_label]
        res = within(unk, "known_off_to_unknown")
        if res:
            return res
        nearest_meta()
        return None, None, "none", meta

    # 未知 OFF：优先匹配未知实例，再按功率容差匹配任意活跃实例
    unk = [(i, a) for i, a in enumerate(active) if a.cls == unknown_label]
    res = within(unk, "unknown_off_to_unknown")
    if res:
        return res
    res = within(list(enumerate(active)), "unknown_off_to_any")
    if res:
        return res
    nearest_meta()
    return None, None, "none", meta


def _fmt_active(active: List[ActiveInstance], max_n: int = 8) -> str:
    if not active:
        return "[]"
    items = sorted(active, key=lambda a: (a.cls, a.t_on))
    parts = ["%s:%.1fW@%.0f" % (a.cls, a.power_w, a.t_on) for a in items[:max_n]]
    if len(items) > max_n:
        parts.append("...(+%d)" % (len(items) - max_n))
    return "[" + ", ".join(parts) + "]"


def _fmt_powers(powers: Dict[str, float]) -> str:
    return "{" + ", ".join("%s:%.1fW" % (k, v) for k, v in sorted(powers.items())) + "}"


def event_energy_disaggregate(
    events: Iterable[EventRecord],
    windows: Optional[Dict[str, Tuple[float, float]]] = None,
    tz_offset_hours: float = 8.0,
    unknown_label: str = DEFAULT_UNKNOWN,
    match_tol_rel: float = 0.5,
    match_tol_abs: float = 20.0,
    min_power_w: float = 0.0,
    off_match_policy: str = "safe",
    unknown_policy: str = "ignore",
) -> Dict[str, Any]:
    """事件驱动分类电量分解核心。

    参数
    ----
    events : EventRecord 序列（含 session,t,dp,direction,label,accepted）
    windows : {session: (t_start, t_end)} 观测窗口；未给出时用该会话事件最早/最晚时刻
    tz_offset_hours : 本地时区相对 UTC 偏移（默认 +8，Asia/Shanghai）
    unknown_label : 未识别/拒识事件归入的类别名
    match_tol_rel / match_tol_abs : 跨类/未知 OFF 匹配功率容差
    min_power_w : 小于该功率的活跃实例忽略
    off_match_policy : legacy（允许已知 OFF 跨类匹配，旧行为）| safe（已知 OFF 仅匹配同类或未知实例）
    unknown_policy : track（未知事件建立“未知”活跃实例并计入电量，旧行为）| ignore（未知事件不建立/不积分，仅记录日志与计数）

    返回 dict：event_rows, period_rows, class_summary, sessions, summary, open_instances, diagnostics
    """
    if off_match_policy not in ("legacy", "safe"):
        raise ValueError("off_match_policy must be legacy or safe")
    if unknown_policy not in ("track", "ignore"):
        raise ValueError("unknown_policy must be track or ignore")
    tz = _tz(tz_offset_hours)
    evs = list(events)
    sessions = sorted(set([e.session for e in evs] + list((windows or {}).keys())))
    by_sess: Dict[str, List[EventRecord]] = {s: [] for s in sessions}
    for e in evs:
        by_sess.setdefault(e.session, []).append(e)
    for s in sessions:
        # 同一时刻先处理 OFF/MODE，再处理 ON：确保 ON+OFF 同刻替换时先关闭旧实例，
        # 避免刚新建的实例被同刻 OFF 立即匹配/移除。
        _prio = {"OFF": 0, "MODE": 1, "ON": 2}
        by_sess[s].sort(key=lambda e: (e.t, _prio.get(e.direction, 1)))

    period_energy: Dict[str, Dict[str, Dict[str, float]]] = {p: {} for p in PERIODS}
    period_meta: Dict[str, Dict[str, Tuple[float, float]]] = {p: {} for p in PERIODS}
    covered = {p: set() for p in PERIODS}
    session_rows = []
    event_rows = []
    open_rows = []
    total_event_counts = {"input": len(evs), "ON": 0, "OFF": 0, "MODE": 0,
                          "attributed": 0, "unknown": 0, "unmatched_off": 0,
                          "ignored_unknown": 0}
    class_event_counts: Dict[str, Dict[str, int]] = {}
    session_energy: Dict[str, Dict[str, float]] = {}
    unmatched_by_session: Dict[str, int] = {}
    unmatched_by_reason: Dict[str, int] = {}
    same_class_off_outside_tol = 0
    cross_day_splits_by_session: Dict[str, int] = {}
    cross_day_energy_by_class: Dict[str, float] = {}
    ignored_unknown_by_session: Dict[str, int] = {}

    def bump_cls(cls: str, key: str, n: int = 1):
        class_event_counts.setdefault(cls, {})[key] = class_event_counts.get(cls, {}).get(key, 0) + n

    for sess in sessions:
        sevs_all = by_sess.get(sess, [])
        if windows and sess in windows:
            t_start, t_end = float(windows[sess][0]), float(windows[sess][1])
        elif sevs_all:
            t_start, t_end = min(e.t for e in sevs_all), max(e.t for e in sevs_all)
        else:
            continue
        if t_end <= t_start:
            continue
        sevs = [e for e in sevs_all if t_start - 1e-6 <= e.t <= t_end + 1e-6]
        n_out = len(sevs_all) - len(sevs)
        logger.info("[session start] session=%s window=[%s, %s] duration=%.1fs events=%d (outside_window=%d)",
                    sess, _iso_local(t_start, tz), _iso_local(t_end, tz), t_end - t_start, len(sevs), n_out)
        if _local_midnight_ts(t_start, tz) != _local_midnight_ts(t_end, tz):
            logger.info("[session window spans midnight] session=%s start_day=%s end_day=%s",
                        sess, datetime.fromtimestamp(t_start, tz).strftime("%Y-%m-%d"),
                        datetime.fromtimestamp(t_end, tz).strftime("%Y-%m-%d"))
        # 监测覆盖桶
        ck = _covered_keys(t_start, t_end, tz)
        for p in PERIODS:
            covered[p] |= ck[p]
        active: List[ActiveInstance] = []
        session_energy[sess] = {}
        last_t = t_start
        cross_day_splits_by_session.setdefault(sess, 0)
        ignored_unknown_by_session.setdefault(sess, 0)

        def current_power() -> Dict[str, float]:
            d: Dict[str, float] = {}
            for a in active:
                d[a.cls] = d.get(a.cls, 0.0) + max(a.power_w, 0.0)
            return d

        def add_energy(a: float, b: float, powers: Dict[str, float]):
            nonlocal cross_day_splits_by_session
            if b <= a or not powers:
                return
            cur = a
            while cur < b - 1e-9:
                day_end = _local_midnight_ts(cur, tz) + 86400.0
                seg_end = min(b, day_end)
                seg_s = seg_end - cur
                if seg_s <= 0:
                    break
                crossed = (seg_end < b - 1e-9)
                if crossed:
                    cross_day_splits_by_session[sess] = cross_day_splits_by_session.get(sess, 0) + 1
                    logger.debug("[cross-day split] session=%s split_at=%s seg_s=%.1f interval=[%s, %s] powers=%s",
                                 sess, _iso_local(seg_end, tz), seg_s,
                                 _iso_local(a, tz), _iso_local(b, tz), _fmt_powers(powers))
                for cls, pw in powers.items():
                    if pw <= 0:
                        continue
                    e_kwh = pw * seg_s / 3.6e6
                    session_energy[sess][cls] = session_energy[sess].get(cls, 0.0) + e_kwh
                    if crossed:
                        cross_day_energy_by_class[cls] = cross_day_energy_by_class.get(cls, 0.0) + e_kwh
                    for p in PERIODS:
                        key, bs, be = bucket_key(cur, p, tz)
                        bucket = period_energy[p].setdefault(key, {})
                        bucket[cls] = bucket.get(cls, 0.0) + e_kwh
                        period_meta[p].setdefault(key, (bs, be))
                cur = seg_end

        for idx, ev in enumerate(sevs):
            # 事件前积分
            add_energy(last_t, ev.t, current_power())
            last_t = ev.t
            dp = float(ev.dp)
            dp_abs = abs(dp)
            direction = normalize_direction(ev.direction, dp)
            if direction == "MODE":
                total_event_counts["MODE"] += 1
            elif direction == "OFF":
                total_event_counts["OFF"] += 1
            else:
                total_event_counts["ON"] += 1
            label = ev.label if (ev.label and ev.label != unknown_label) else None
            if not ev.accepted:
                label = None
            cls_used = label if label else unknown_label
            status = "attributed"
            matched_power = None
            diff = None
            note = ""
            match_mode = ""

            logger.debug("[event] session=%s idx=%d t=%s direction=%s dp=%.2f label=%s accepted=%s active=%s",
                         sess, idx, _iso_local(ev.t, tz), direction, dp, ev.label, ev.accepted, _fmt_active(active))

            if direction == "ON":
                if label is None and unknown_policy == "ignore":
                    status = "ignored_unknown"
                    cls_used = unknown_label
                    note = "unknown_policy=ignore"
                    total_event_counts["ignored_unknown"] += 1
                    ignored_unknown_by_session[sess] = ignored_unknown_by_session.get(sess, 0) + 1
                    logger.warning("[ON ignored-unknown] session=%s idx=%d t=%s dp=%.2f (policy=ignore, active unchanged=%d)",
                                   sess, idx, _iso_local(ev.t, tz), dp, len(active))
                elif dp_abs > min_power_w:
                    active.append(ActiveInstance(cls=cls_used, power_w=dp_abs, t_on=ev.t,
                                                 event_index=idx, session=sess))
                    status = "attributed" if label else "unknown"
                    if label is None:
                        logger.warning("[ON unknown-tracked] session=%s idx=%d t=%s dp=%.2f active_unknown=%d total_active=%d",
                                       sess, idx, _iso_local(ev.t, tz), dp,
                                       sum(1 for a in active if a.cls == unknown_label), len(active))
                    else:
                        logger.debug("[ON open] session=%s idx=%d cls=%s power=%.2f active=%d",
                                     sess, idx, cls_used, dp_abs, len(active))
                else:
                    note = "power below min_power_w"
                    logger.debug("[ON skipped] session=%s idx=%d dp=%.2f < min_power", sess, idx, dp)
            elif direction == "OFF":
                if label is None and unknown_policy == "ignore":
                    status = "ignored_unknown"
                    cls_used = unknown_label
                    note = "unknown_policy=ignore"
                    total_event_counts["ignored_unknown"] += 1
                    ignored_unknown_by_session[sess] = ignored_unknown_by_session.get(sess, 0) + 1
                    logger.warning("[OFF ignored-unknown] session=%s idx=%d t=%s dp=%.2f (policy=ignore, active unchanged=%d)",
                                   sess, idx, _iso_local(ev.t, tz), dp, len(active))
                    mi = mdiff = mmode = None
                    meta = {}
                else:
                    mi, mdiff, mmode, meta = _pick_instance(
                        active, label, dp_abs, match_tol_rel, match_tol_abs,
                        unknown_label=unknown_label, off_match_policy=off_match_policy)
                if status == "ignored_unknown":
                    pass
                elif mi is not None:
                    inst = active.pop(mi)
                    cls_used = inst.cls
                    matched_power = inst.power_w
                    diff = mdiff
                    match_mode = mmode
                    status = "attributed" if inst.cls != unknown_label else "unknown"
                    off_tol = max(float(match_tol_abs),
                                  float(match_tol_rel) * max(inst.power_w, dp_abs, 1e-9))
                    if mmode == "same_class" and mdiff > off_tol:
                        same_class_off_outside_tol += 1
                        logger.info("[OFF same-class outside tolerance] session=%s idx=%d t=%s label=%s "
                                    "matched_power=%.2f dp=%.2f diff=%.2f tol=%.2f",
                                    sess, idx, _iso_local(ev.t, tz), ev.label,
                                    inst.power_w, dp_abs, mdiff, off_tol)
                    if mdiff > max(50.0, 0.5 * max(inst.power_w, dp_abs)):
                        note = "power_mismatch_w=%.1f" % mdiff
                    if mmode not in ("same_class",):
                        logger.info("[OFF matched-%s] session=%s idx=%d t=%s dp=%.2f label=%s -> class=%s power=%.2f diff=%.2f tol=%s active_after=%d",
                                    mmode, sess, idx, _iso_local(ev.t, tz), dp, ev.label,
                                    cls_used, inst.power_w, mdiff, meta.get("tol"), len(active))
                    else:
                        logger.debug("[OFF close] session=%s idx=%d cls=%s dp=%.2f matched_power=%.2f diff=%.2f held=%.1fs active_after=%d",
                                     sess, idx, cls_used, dp, inst.power_w, mdiff, ev.t - inst.t_on, len(active))
                else:
                    status = "unmatched_off"
                    cls_used = label if label else unknown_label
                    note = "no_active_instance"
                    reason = ("no_same_class_instance" if label is not None else "unknown_off_no_active")
                    if meta.get("nearest_class") is not None:
                        reason += ";nearest_only"
                    unmatched_by_session[sess] = unmatched_by_session.get(sess, 0) + 1
                    unmatched_by_reason[reason] = unmatched_by_reason.get(reason, 0) + 1
                    logger.warning("[OFF unmatched] session=%s idx=%d t=%s dp=%.2f label=%s policy=%s active=%s meta=%s",
                                   sess, idx, _iso_local(ev.t, tz), dp, ev.label, off_match_policy,
                                   _fmt_active(active), meta)
            else:  # MODE / STEP
                if label is None and unknown_policy == "ignore":
                    status = "ignored_unknown"
                    cls_used = unknown_label
                    note = "unknown_policy=ignore"
                    total_event_counts["ignored_unknown"] += 1
                    ignored_unknown_by_session[sess] = ignored_unknown_by_session.get(sess, 0) + 1
                    logger.warning("[MODE ignored-unknown] session=%s idx=%d t=%s dp=%.2f (policy=ignore)",
                                   sess, idx, _iso_local(ev.t, tz), dp)
                    candidates = []
                else:
                    # 已知类别 MODE 只作用于同类实例；未知 MODE（track）只作用于未知实例，
                    # 禁止通过兜底匹配修改其他已知类别实例的功率。
                    probe_cls = cls_used if label is not None else unknown_label
                    candidates = [(i, a) for i, a in enumerate(active) if a.cls == probe_cls]
                if status == "ignored_unknown":
                    pass
                elif candidates and dp < 0:
                    # 功率下调要求目标实例有足够功率；优先匹配功率最接近 |dp| 的充足实例。
                    suff = [(i, a) for i, a in candidates if a.power_w + dp > min_power_w]
                    if suff:
                        mi, inst = min(suff,
                                       key=lambda x: (abs(x[1].power_w - dp_abs), -x[1].t_on))
                        new_p = inst.power_w + dp
                        matched_power = inst.power_w
                        cls_used = inst.cls
                        diff = abs(dp)
                        if new_p <= min_power_w:
                            active.pop(mi)
                        else:
                            inst.power_w = new_p
                        status = "attributed" if cls_used != unknown_label else "unknown"
                        logger.debug("[MODE update] session=%s idx=%d t=%s label=%s dp=%.2f class=%s -> power=%.2f",
                                     sess, idx, _iso_local(ev.t, tz), ev.label, dp, cls_used,
                                     inst.power_w if new_p > min_power_w else 0.0)
                    else:
                        status = "unmatched_off"
                        note = "mode_insufficient_power"
                        unmatched_by_session[sess] = unmatched_by_session.get(sess, 0) + 1
                        unmatched_by_reason["mode_insufficient_power"] = unmatched_by_reason.get("mode_insufficient_power", 0) + 1
                        logger.warning("[MODE unmatched] session=%s idx=%d t=%s dp=%.2f label=%s active=%s reason=insufficient_power",
                                       sess, idx, _iso_local(ev.t, tz), dp, ev.label, _fmt_active(active))
                elif candidates:
                    mi, inst = max(candidates, key=lambda x: x[1].t_on)
                    new_p = inst.power_w + dp
                    matched_power = inst.power_w
                    if new_p <= min_power_w:
                        active.pop(mi)
                        cls_used = inst.cls
                        diff = abs(new_p)
                    else:
                        inst.power_w = new_p
                        cls_used = inst.cls
                        diff = abs(dp)
                    status = "attributed" if cls_used != unknown_label else "unknown"
                    logger.debug("[MODE update] session=%s idx=%d t=%s label=%s dp=%.2f class=%s -> power=%.2f",
                                 sess, idx, _iso_local(ev.t, tz), ev.label, dp, cls_used,
                                 inst.power_w if new_p > min_power_w else 0.0)
                elif dp > min_power_w:
                    active.append(ActiveInstance(cls=cls_used, power_w=dp, t_on=ev.t,
                                                 event_index=idx, session=sess))
                    status = "attributed" if label else "unknown"
                    logger.debug("[MODE open] session=%s idx=%d t=%s label=%s dp=%.2f class=%s active=%d",
                                 sess, idx, _iso_local(ev.t, tz), ev.label, dp, cls_used, len(active))
                else:
                    status = "unmatched_off"
                    note = "mode_no_active_instance"
                    reason = "mode_no_active_instance"
                    unmatched_by_session[sess] = unmatched_by_session.get(sess, 0) + 1
                    unmatched_by_reason[reason] = unmatched_by_reason.get(reason, 0) + 1
                    logger.warning("[MODE unmatched] session=%s idx=%d t=%s dp=%.2f label=%s active=%s",
                                   sess, idx, _iso_local(ev.t, tz), dp, ev.label, _fmt_active(active))

            # 统计
            if status == "attributed":
                total_event_counts["attributed"] += 1
            elif status == "unknown":
                total_event_counts["unknown"] += 1
            elif status == "ignored_unknown":
                pass
            else:
                total_event_counts["unmatched_off"] += 1
            bump_cls(cls_used, status)
            bump_cls(cls_used, direction)
            event_rows.append({
                "session": sess,
                "event_index": idx,
                "t": ev.t,
                "t_local": _iso_local(ev.t, tz),
                "direction": direction,
                "dp_w": dp,
                "input_label": ev.label,
                "class_used": cls_used,
                "status": status,
                "match_mode": match_mode,
                "matched_power_w": "" if matched_power is None else round(float(matched_power), 3),
                "power_diff_w": "" if diff is None else round(float(diff), 3),
                "active_power_after_w": round(sum(current_power().values()), 3),
                "note": note,
            })

        # 事件后积分到会话结束
        add_energy(last_t, t_end, current_power())
        if cross_day_splits_by_session.get(sess, 0) > 0:
            logger.info("[cross-day summary] session=%s splits=%d cross_day_energy_kwh=%s",
                        sess, cross_day_splits_by_session[sess],
                        {k: round(v, 6) for k, v in session_energy.get(sess, {}).items()})
        else:
            logger.info("[session end] session=%s cross_day_splits=0 (session within one local day)", sess)
        open_list = [{"session": sess, "class": a.cls, "power_w": round(a.power_w, 2),
                      "t_on": a.t_on, "t_on_local": _iso_local(a.t_on, tz)}
                     for a in active if a.power_w > 0]
        if open_list:
            logger.info("[session end] session=%s open_instances=%d open_power_w=%.1f detail=%s",
                        sess, len(open_list), sum(o["power_w"] for o in open_list),
                        "[" + ", ".join("%s:%.1fW@%s" % (o["class"], o["power_w"], o["t_on_local"][11:19]) for o in open_list) + "]")
            unk_open = [o for o in open_list if o["class"] == unknown_label]
            if unk_open:
                logger.warning("[session end] session=%s open_unknown_instances=%d open_unknown_power_w=%.1f",
                               sess, len(unk_open), sum(o["power_w"] for o in unk_open))
        open_rows.extend(open_list)
        session_rows.append({
            "session": sess,
            "t_start": t_start, "t_end": t_end,
            "t_start_local": _iso_local(t_start, tz), "t_end_local": _iso_local(t_end, tz),
            "observed_seconds": round(t_end - t_start, 3),
            "observed_hours": round((t_end - t_start) / 3600.0, 4),
            "energy_by_class_kwh": {k: round(v, 6) for k, v in sorted(session_energy.get(sess, {}).items())},
            "attributed_total_kwh": round(sum(session_energy.get(sess, {}).values()), 6),
            "open_instances": open_list,
            "n_events": len(sevs),
            "n_events_outside_window": n_out,
            "cross_day_splits": cross_day_splits_by_session.get(sess, 0),
            "ignored_unknown_events": ignored_unknown_by_session.get(sess, 0),
            "unmatched_off_events": unmatched_by_session.get(sess, 0),
        })

    # 周期长表
    period_rows = []
    for p in PERIODS:
        for key in sorted(period_energy[p].keys()):
            bs, be = period_meta[p][key]
            vals = period_energy[p][key]
            total = sum(vals.values())
            for cls in sorted(vals.keys()):
                v = vals[cls]
                if v <= 0:
                    continue
                period_rows.append({
                    "period_type": p, "period_key": key,
                    "period_start": _iso_local(bs, tz), "period_end": _iso_local(be, tz),
                    "class": cls, "energy_kwh": round(v, 6), "energy_wh": round(v * 1000.0, 3),
                    "share_pct": round(100.0 * v / total, 3) if total > 0 else 0.0,
                })

    # 分类汇总
    total_by_class: Dict[str, float] = {}
    for p in PERIODS:
        for vals in period_energy[p].values():
            for cls, v in vals.items():
                if p == "day":
                    total_by_class[cls] = total_by_class.get(cls, 0.0) + v
    total_all = sum(total_by_class.values())
    monitored_seconds = sum(r["observed_seconds"] for r in session_rows)
    covered_counts = {p: len(covered[p]) for p in PERIODS}
    classes = sorted(set(list(total_by_class.keys()) + list(class_event_counts.keys())))
    class_summary = []
    for cls in classes:
        tot = total_by_class.get(cls, 0.0)
        ec = class_event_counts.get(cls, {})
        row = {
            "class": cls,
            "total_kwh": round(tot, 6),
            "total_wh": round(tot * 1000.0, 3),
            "share_pct": round(100.0 * tot / total_all, 3) if total_all > 0 else 0.0,
            "events_on": ec.get("ON", 0),
            "events_off": ec.get("OFF", 0),
            "events_mode": ec.get("MODE", 0),
            "events_attributed": ec.get("attributed", 0),
            "events_unknown": ec.get("unknown", 0),
            "events_ignored_unknown": ec.get("ignored_unknown", 0),
            "events_unmatched_off": ec.get("unmatched_off", 0),
            "open_instances_end": sum(1 for o in open_rows if o["class"] == cls),
            "avg_kwh_per_day": round(tot / max(covered_counts["day"], 1), 6),
            "avg_kwh_per_week": round(tot / max(covered_counts["week"], 1), 6),
            "avg_kwh_per_month": round(tot / max(covered_counts["month"], 1), 6),
            "avg_kwh_per_year": round(tot / max(covered_counts["year"], 1), 6),
            "norm_avg_kwh_per_day": round(tot / max(monitored_seconds, 1e-9) * PERIOD_SECONDS["day"], 6),
            "norm_avg_kwh_per_week": round(tot / max(monitored_seconds, 1e-9) * PERIOD_SECONDS["week"], 6),
            "norm_avg_kwh_per_month": round(tot / max(monitored_seconds, 1e-9) * PERIOD_SECONDS["month"], 6),
            "norm_avg_kwh_per_year": round(tot / max(monitored_seconds, 1e-9) * PERIOD_SECONDS["year"], 6),
        }
        class_summary.append(row)

    known_total = sum(v for c, v in total_by_class.items() if c != unknown_label)
    unknown_total = total_by_class.get(unknown_label, 0.0)
    summary = {
        "n_events_input": total_event_counts["input"],
        "n_events_by_direction": {"ON": total_event_counts["ON"],
                                  "OFF": total_event_counts["OFF"],
                                  "MODE": total_event_counts["MODE"]},
        "n_events_by_status": {"attributed": total_event_counts["attributed"],
                               "unknown": total_event_counts["unknown"],
                               "unmatched_off": total_event_counts["unmatched_off"],
                               "ignored_unknown": total_event_counts["ignored_unknown"]},
        "monitored_seconds": round(monitored_seconds, 3),
        "monitored_hours": round(monitored_seconds / 3600.0, 4),
        "covered_buckets": {p: {"count": covered_counts[p], "keys": sorted(covered[p])}
                            for p in PERIODS},
        "total_kwh_attributed": round(total_all, 6),
        "total_kwh_known_classes": round(known_total, 6),
        "total_kwh_unknown": round(unknown_total, 6),
        "unknown_share_pct": round(100.0 * unknown_total / total_all, 3) if total_all > 0 else 0.0,
        "open_instances_end": len(open_rows),
        "timezone_offset_hours": float(tz_offset_hours),
        "unknown_label": unknown_label,
        "match_tol_rel": float(match_tol_rel),
        "match_tol_abs": float(match_tol_abs),
        "off_match_policy": off_match_policy,
        "unknown_policy": unknown_policy,
    }
    diagnostics = {
        "unmatched_off_by_session": dict(sorted(unmatched_by_session.items())),
        "unmatched_off_by_reason": dict(sorted(unmatched_by_reason.items())),
        "ignored_unknown_by_session": dict(sorted(ignored_unknown_by_session.items())),
        "ignored_unknown_total": int(total_event_counts["ignored_unknown"]),
        "same_class_off_outside_tolerance": int(same_class_off_outside_tol),
        "unknown_energy_events": {"unknown_on_events": int(sum(1 for r in event_rows if r["direction"] == "ON" and r["status"] == "unknown")),
                                  "unknown_off_events": int(sum(1 for r in event_rows if r["direction"] == "OFF" and r["status"] == "unknown"))},
        "open_instances_by_class": {},
        "cross_day_splits_by_session": dict(sorted(cross_day_splits_by_session.items())),
        "cross_day_splits_total": int(sum(cross_day_splits_by_session.values())),
        "cross_day_energy_by_class_kwh": {k: round(v, 6) for k, v in sorted(cross_day_energy_by_class.items())},
    }
    for o in open_rows:
        diagnostics["open_instances_by_class"][o["class"]] = diagnostics["open_instances_by_class"].get(o["class"], 0) + 1
    logger.info("[summary] events=%d status=%s total_kwh=%.4f unknown_kwh=%.4f unknown_share=%.2f%% open_instances=%d cross_day_splits=%d",
                total_event_counts["input"], summary["n_events_by_status"], total_all,
                unknown_total, summary["unknown_share_pct"], len(open_rows),
                diagnostics["cross_day_splits_total"])
    return {
        "event_rows": event_rows,
        "period_rows": period_rows,
        "class_summary": class_summary,
        "sessions": session_rows,
        "open_instances": open_rows,
        "summary": summary,
        "diagnostics": diagnostics,
    }


def _step_hold_energy_kwh(t: np.ndarray, p: np.ndarray, start: float, end: float):
    """按零阶保持（前一点保持到下一采样点）在 [start, end] 上积分总线功率。

    返回覆盖区间内的电量 kWh；若窗口与总线采样覆盖范围无交集则返回 None。
    典型实测 1Hz/5Hz 总线序列相邻点间隔内功率视为常数，避免在窗口边界无采样点时
    误用中位采样间隔乘以全序列功率总和。
    """
    if t.size < 2 or p.size != t.size or end <= start:
        return None
    mask = np.isfinite(t) & np.isfinite(p)
    t, p = t[mask], p[mask]
    if t.size < 2:
        return None
    order = np.argsort(t, kind="stable")
    t, p = t[order], p[order]
    total = 0.0
    covered = False
    for i in range(t.size - 1):
        a = max(float(t[i]), float(start))
        b = min(float(t[i + 1]), float(end))
        if b > a:
            total += float(p[i]) * (b - a)
            covered = True
    if not covered:
        return None
    return total / 3.6e6


def attach_bus_comparison(result: Dict[str, Any], bus_series: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """（可选）把事件归因电量与实测总线总电量对比，写入 sessions 与 summary。

    bus_series: {session: {"t": array, "p_bus": array}}（W，至少 2 点）。
    总线电量按零阶保持仅在会话监测窗口与总线序列覆盖的交集区间内积分。
    """
    for row in result.get("sessions", []):
        sess = row["session"]
        s = bus_series.get(sess)
        if not s:
            continue
        t = np.asarray(s.get("t", []), float)
        p = np.asarray(s.get("p_bus", []), float)
        if t.size < 2 or p.size != t.size:
            continue
        e_kwh = _step_hold_energy_kwh(t, p, float(row["t_start"]), float(row["t_end"]))
        if e_kwh is None:
            continue
        row["bus_total_kwh"] = round(e_kwh, 6)
        row["attributed_share_of_bus_pct"] = round(
            100.0 * row.get("attributed_total_kwh", 0.0) / e_kwh, 3) if e_kwh > 1e-12 else None
        row["unattributed_residual_kwh"] = round(e_kwh - row.get("attributed_total_kwh", 0.0), 6)
    sess_rows = result.get("sessions", [])
    bus_rows = [r for r in sess_rows if r.get("bus_total_kwh") is not None]
    bus_tot = sum(r.get("bus_total_kwh", 0.0) for r in bus_rows)
    result["summary"]["bus_compared_sessions"] = len(bus_rows)
    result["summary"]["session_abs_residual_kwh"] = round(
        sum(abs(r["unattributed_residual_kwh"]) for r in bus_rows), 6)
    result["summary"]["overallocated_sessions"] = sum(
        r["unattributed_residual_kwh"] < 0 for r in bus_rows)
    if bus_tot > 0:
        # 仅统计参与了总线对比的会话归因电量，避免未提供总线序列的会话混入分子。
        attr_bus = sum(r.get("attributed_total_kwh", 0.0) for r in bus_rows)
        result["summary"]["bus_total_kwh"] = round(bus_tot, 6)
        result["summary"]["attributed_share_of_bus_pct"] = round(100.0 * attr_bus / bus_tot, 3)
        result["summary"]["unattributed_residual_kwh"] = round(bus_tot - attr_bus, 6)
    return result


def validate_truth(result: Dict[str, Any], truth_labels: Dict[Tuple[str, int], str]) -> Dict[str, Any]:
    """（可选）按事件真值类别检查归因类别一致率（仅对两侧均非未知的事件）。"""
    n = ok = 0
    for r in result.get("event_rows", []):
        key = (r["session"], int(r["event_index"]))
        if key not in truth_labels:
            continue
        tr = truth_labels[key]
        if not tr or tr == DEFAULT_UNKNOWN:
            continue
        if r["status"] not in ("attributed", "unknown"):
            continue
        n += 1
        if r["class_used"] == tr:
            ok += 1
    return {"n_checked": n, "n_match": ok,
            "accuracy": round(ok / n, 4) if n else None}


def synthetic_validation(verbose: bool = False) -> Dict[str, Any]:
    """合成跨年事件流自检：验证多实例、模式切换、跨日切分与日/周/月/年平均。

    场景：2026-01-01 00:00:00 至 2026-12-31 23:59:59（UTC+8，365 天）
      - A 类：1000 W，每天 08:00-10:00 → 2.0 kWh/day，全年 730 kWh
      - B 类：500 W，每天 00:30-01:00（跨日测试另设 23:30-00:30? 这里 00:30-01:00）
        为覆盖跨日，设 B 类每天 23:30 开启，次日 00:30 关闭 → 每天仍 0.5 kWh，跨日拆分
      - C 类：100 W 开启后 MODE +200 W 运行 1 h 再关闭 → 0.3 kWh/day
    """
    tz = timezone(timedelta(hours=8))
    t0 = datetime(2026, 1, 1, 0, 0, 0, tzinfo=tz).timestamp()
    t_end = datetime(2026, 12, 31, 23, 59, 59, tzinfo=tz).timestamp()
    events: List[EventRecord] = []
    for d in range(365):
        day0 = datetime(2026, 1, 1, tzinfo=tz) + timedelta(days=d)
        ts = lambda hh, mm, s=0: day0.replace(hour=hh, minute=mm, second=s).timestamp()
        events.append(EventRecord("syn", ts(8, 0), 1000.0, "ON", "A"))
        events.append(EventRecord("syn", ts(10, 0), -1000.0, "OFF", "A"))
        # B: 23:30 ON -> 次日 00:30 OFF（跨日）
        events.append(EventRecord("syn", ts(23, 30), 500.0, "ON", "B"))
        nxt = day0 + timedelta(days=1)
        events.append(EventRecord("syn", nxt.replace(hour=0, minute=30).timestamp(), -500.0, "OFF", "B"))
        # C: 12:00 ON 100W, 12:10 MODE +200W, 13:10 OFF -300W
        events.append(EventRecord("syn", ts(12, 0), 100.0, "ON", "C"))
        events.append(EventRecord("syn", ts(12, 10), 200.0, "MODE", "C"))
        events.append(EventRecord("syn", ts(13, 10), -300.0, "OFF", "C"))
    events.sort(key=lambda e: (e.t, 0 if e.direction == "ON" else 1))
    res = event_energy_disaggregate(events, windows={"syn": (t0, t_end + 1.0)},
                                    tz_offset_hours=8.0)
    by_cls = {r["class"]: r for r in res["class_summary"]}
    checks = {}
    # 全年电量：A 1000W*2h*365=730 kWh；
    # B 跨日 500W：首日缺前一日 ON，仅 364 个完整 1h 对 + 末日 23:30~24:00 的 0.5h
    #   = 364*0.5 + 0.25 = 182.25 kWh（同时验证跨日切分不重复不遗漏）；
    # C 每天 100W*(10/60)h + 300W*1h = 0.3166667 kWh → *365 = 115.5833 kWh
    exp = {"A": 730.0, "B": 182.25, "C": 115.5833333}
    for c, v in exp.items():
        got = by_cls.get(c, {}).get("total_kwh", 0.0)
        checks[f"total_{c}"] = {"expected": round(v, 4), "actual": round(got, 4),
                                "pass": abs(got - v) <= 0.05}
    # 平均校验（跨日 B 不应漏记；日/周/月/年日历桶均值）
    for c, v_daily in (("A", 2.0), ("B", 0.5), ("C", 115.5833333 / 365.0)):
        r = by_cls.get(c, {})
        checks[f"avg_day_{c}"] = {"expected": round(v_daily, 4),
                                  "actual": r.get("avg_kwh_per_day"),
                                  "pass": abs((r.get("avg_kwh_per_day") or 0.0) - v_daily) <= 0.002}
        checks[f"norm_week_{c}"] = {"expected": round(v_daily * 7, 4),
                                    "actual": r.get("norm_avg_kwh_per_week"),
                                    "pass": abs((r.get("norm_avg_kwh_per_week") or 0.0) - v_daily * 7) <= 0.01}
    cov = res["summary"]["covered_buckets"]
    checks["covered_days_365"] = {"actual": cov["day"]["count"], "pass": cov["day"]["count"] == 365}
    checks["covered_weeks_53"] = {"actual": cov["week"]["count"], "pass": cov["week"]["count"] == 53}
    checks["covered_months_12"] = {"actual": cov["month"]["count"], "pass": cov["month"]["count"] == 12}
    checks["covered_years_1"] = {"actual": cov["year"]["count"], "pass": cov["year"]["count"] == 1}
    out = {"all_pass": all(v["pass"] for v in checks.values()),
           "checks": checks,
           "class_totals_kwh": {c: by_cls.get(c, {}).get("total_kwh") for c in exp},
           "covered": {p: cov[p]["count"] for p in PERIODS},
           "monitored_hours": res["summary"]["monitored_hours"]}
    if verbose:
        print("[synthetic validation]", out["all_pass"], out["class_totals_kwh"], out["covered"])
    return out
