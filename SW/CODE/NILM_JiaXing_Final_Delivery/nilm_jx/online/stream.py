# -*- coding: utf-8 -*-
"""在线（流式）事件检测与状态跟踪。

与离线算法的区别（本模块的设计约束，报告 §9.2 有完整说明）：

1. **严格因果**：push() 每次只接收一个采样点，任何判决只使用「已到达」的数据。
2. **有界前瞻**：窗口类判决需要「变化后 D 秒」的数据才能给出 ΔP 估计，因此在
   D 秒内只缓存不判决——这就是线上允许的固定延迟预算（decision latency）。
   离线算法的 5 s 双侧中值差在线上等价于 D=5 s 的延迟版本。
3. **O(1) 每样本**：滑动中位数用定长环形缓冲 + numpy.median（W≤300 点），
   每样本 ~10 us；无全序列回溯、无未来数据。

对外接口：
    det = OnlineDetector(mode="cusum" | "thresh", dt=0.2, post_s=5.0, ...)
    for t, p in stream:            # 逐样本推送
        ev = det.push(t, p)        # 返回一个事件 dict 或 None
"""
from __future__ import annotations

import numpy as np


class Ring(object):
    """定长环形缓冲（滑动中位数/窗口统计用）。"""

    __slots__ = ("n", "buf", "i", "count")

    def __init__(self, n):
        self.n = max(int(n), 2)
        self.buf = np.zeros(self.n, dtype=np.float64)
        self.i = 0
        self.count = 0

    def push(self, v):
        self.buf[self.i] = v
        self.i = (self.i + 1) % self.n
        if self.count < self.n:
            self.count += 1

    def values(self):
        if self.count < self.n:
            return self.buf[: self.count]
        return np.concatenate((self.buf[self.i:], self.buf[: self.i]))

    def median(self):
        v = self.values()
        return float(np.median(v)) if v.size else float("nan")

    def mean(self):
        v = self.values()
        return float(np.mean(v)) if v.size else float("nan")


class OnlineDetector(object):
    """在线事件检测器。

    参数
    ----
    mode : "cusum" 累积和（Page, 1954）；"thresh" 相对前窗中值的阈值触发
    dt : 采样间隔（s）
    base_s : 基线窗口（滑动中位数）
    k_w : CUSUM 漂移项（W）；h_ws : CUSUM 判决门限（W·s）
    thr_w : thresh 模式触发门限（W）
    min_dp_w : 事件最小 |ΔP|（W）
    pre_s / post_s : ΔP 估计的前/后窗长（s）；post_s 即延迟预算 D
    nms_s : 事件最小间隔（s）
    back_s : 变化点回溯搜索范围（s）
    """

    def __init__(self, mode="cusum", dt=0.2, base_s=60.0, k_w=4.0, h_ws=25.0,
                 thr_w=30.0, min_dp_w=8.0, pre_s=5.0, post_s=5.0, nms_s=8.0,
                 back_s=3.0, confirm=False, flat_cv=0.25, flat_abs_w=3.0,
                 max_events=None):
        self.confirm = bool(confirm)
        self.flat_cv = float(flat_cv)
        self.flat_abs_w = float(flat_abs_w)
        self.mode = mode
        self.dt = float(dt)
        self.base = Ring(round(base_s / dt))
        self.pre_n = max(int(round(pre_s / dt)), 2)
        self.post_n = max(int(round(post_s / dt)), 1)
        self.back_n = max(int(round(back_s / dt)), 1)
        self.min_dp = float(min_dp_w)
        self.k_w = float(k_w)
        self.h_ws = float(h_ws)
        self.thr_w = float(thr_w)
        self.nms = float(nms_s)
        self.max_events = max_events
        # 历史缓存：足够覆盖 pre + back + post
        self.hist = Ring(self.pre_n + self.back_n + self.post_n + 4)
        self.sp = 0.0
        self.sn = 0.0
        self.pending = None
        self.last_event_t = -1e9
        self.t_last = None
        self.n_push = 0
        self.warm = round(base_s / dt) * 0.5   # 基线预热一半即可工作

    # ------------------------------------------------------------------ 内部
    def _estimate_dp(self, t_trigger):
        """用触发点附近的缓存估计 ΔP 与变化时刻（因果：只用已到达样本）。"""
        v = self.hist.values()
        n = v.size
        need = self.pre_n + self.post_n
        if n < need:
            pre = v[: max(1, n - self.post_n)]
            post = v[-self.post_n:]
        else:
            pre = v[-(self.pre_n + self.post_n): -self.post_n]
            post = v[-self.post_n:]
        if pre.size < 2 or post.size < 1:
            return None
        dp = float(np.median(post) - np.median(pre))
        post_std = float(np.std(post))
        if self.confirm:
            # 平台确认：后窗必须“平”（相对跳动小），否则判为波动而非状态跃变
            band = max(self.flat_cv * abs(dp), self.flat_abs_w)
            if not (post_std <= band):
                return None
        # 变化点回溯：在 [t_trigger - back_s, t_trigger] 内找 1 s 窗跳跃最大处
        w = max(int(round(1.0 / self.dt)), 2)
        t_change = t_trigger
        best = -1.0
        for j in range(max(w, n - self.back_n - w), min(n - w, n - 1) + 1):
            a = float(np.median(v[j - w: j]))
            b = float(np.median(v[j: j + w]))
            if abs(b - a) > best:
                best = abs(b - a)
                t_change = float(self.t_last - (n - 1 - j) * self.dt)
        return dp, t_change

    # ------------------------------------------------------------------ 推送
    def push(self, t, p):
        """推送一个样本；返回事件 dict（含 t_change/t_decision/dp）或 None。"""
        self.n_push += 1
        self.t_last = float(t)
        self.base.push(p)
        self.hist.push(p)
        ev = None

        if self.base.count >= max(10, int(self.warm)):
            b = self.base.median()
            if self.mode == "cusum":
                dev = p - b
                self.sp = max(0.0, self.sp + (dev - self.k_w) * self.dt)
                self.sn = max(0.0, self.sn + (-dev - self.k_w) * self.dt)
                trig = self.sp > self.h_ws or self.sn > self.h_ws
            else:
                trig = abs(p - b) > self.thr_w
                self.sp = self.sn = 0.0

            if trig and self.pending is None and (t - self.last_event_t) >= self.nms:
                self.pending = {"t_trigger": float(t), "sign": 1 if (p - b) >= 0 else -1}
            self.sp = 0.0 if not trig and self.mode == "cusum" and self.sp < 1e-9 else self.sp

        # 待判事件：等 post_s 数据到齐再估计 ΔP（=延迟预算）
        if self.pending is not None and (t - self.pending["t_trigger"]) >= (self.post_n - 1) * self.dt:
            est = self._estimate_dp(self.pending["t_trigger"])
            self.pending = None
            self.sp = self.sn = 0.0
            if est is not None:
                dp, t_change = est
                if abs(dp) >= self.min_dp:
                    ev = {
                        "t_change": t_change,
                        "t_decision": float(t),
                        "dp": dp,
                        "sign": 1 if dp > 0 else -1,
                        "latency": float(t - t_change),
                    }
                    self.last_event_t = float(t)
        return ev

    def state_bytes(self):
        return int(self.base.buf.nbytes + self.hist.buf.nbytes + 128)
