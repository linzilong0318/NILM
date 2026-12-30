# -*- coding: utf-8 -*-
"""总线事件检测 + 稳态/暂态分段（NILM T1，纯 numpy）。

三个检测器，统一接口 detect(series) -> list[Event]：

    1) MeanShiftDetector       滑窗双边均值差 + 局域 MAD 自适应阈值
    2) CusumDetector           双边 CUSUM（上/下跳变各一路）
    3) TransientEnergyDetector 5 Hz 高频能量触发（补小 ΔP 事件）

约定
----
* series 为 nilm_jx.io.loader.get_power_series 的返回值：
  t/p_bus（1 Hz）与 t_fine/p_bus_fine（5 Hz）。
* 事件时刻统一用 5 Hz 序列局部 argmax|ΔP| 精修到 0.2 s。
* 判据全部基于中位数/MAD，抗暂态尖峰。
* 量纲：功率 W，时间 epoch 秒。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
import logging

import numpy as np

NAN = float("nan")
LOG = logging.getLogger("nilm.events")


# ---------------------------------------------------------------- 基础工具

def robust_sigma(x, k: float = 3.5, iters: int = 3) -> float:
    """MAD 稳健标准差估计（迭代剔除离群点）。"""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 5:
        return 0.0
    med = float(np.median(x))
    sig = 1.4826 * float(np.median(np.abs(x - med)))
    for _ in range(iters):
        if sig <= 1e-12:
            break
        m = np.abs(x - med) <= k * sig
        if m.sum() < 5:
            break
        med = float(np.median(x[m]))
        sig = 1.4826 * float(np.median(np.abs(x[m] - med)))
    return sig


def median_filter3(x):
    """宽度 3 的中值滤波（矢量化，边界复制）。"""
    x = np.asarray(x, float)
    n = x.size
    if n < 3:
        return x.copy()
    pad = np.concatenate(([x[0]], x, [x[-1]]))
    w = np.stack((pad[:-2], pad[1:-1], pad[2:]), axis=1)
    return np.median(w, axis=1)


def movmean(x, w: int):
    """滑动均值（因果窗 [i-w+1, i]），前 w-1 个点为 nan。"""
    x = np.asarray(x, float)
    n = x.size
    out = np.full(n, np.nan)
    if w <= 0 or n == 0:
        return out
    w = int(min(w, n))
    c = np.concatenate(([0.0], np.cumsum(x, dtype=float)))
    idx = np.arange(w - 1, n)
    out[idx] = (c[idx + 1] - c[idx + 1 - w]) / w
    return out


def rolling_median(x, w: int):
    """滑动中值（居中窗）。"""
    x = np.asarray(x, float)
    n = x.size
    if n == 0:
        return x.copy()
    w = int(max(1, min(w, n)))
    if w == 1:
        return x.copy()
    from numpy.lib.stride_tricks import sliding_window_view
    h = w // 2
    xp = np.concatenate((np.full(h, x[0]), x, np.full(w - 1 - h, x[-1])))
    return np.median(sliding_window_view(xp, w), axis=1)


def rolling_mad(x, w: int):
    """滑动 MAD（居中窗，未乘 1.4826）。"""
    x = np.asarray(x, float)
    med = rolling_median(x, w)
    return rolling_median(np.abs(x - med), w)


def _split_stat(pm, W: int, lag: int):
    """双边均值差统计量 s[i] = mean(pm[i+lag:i+lag+W]) - mean(pm[i-lag-W:i-lag])。"""
    n = pm.size
    c = np.concatenate(([0.0], np.cumsum(pm, dtype=float)))
    s = np.zeros(n)
    i = np.arange(n)
    ok = (i + lag >= 0) & (i + lag + W <= n) & (i - lag - W >= 0) & (i - lag <= n)
    ii = i[ok]
    ipv = ii + lag
    imv = ii - lag
    post = (c[ipv + W] - c[ipv]) / W
    pre = (c[imv] - c[imv - W]) / W
    s[ii] = post - pre
    return s, ok


def _group_peaks(mask, stat, t, min_gap_s: float, thr=None):
    """超阈点的局部极大 + 按统计量/阈值比值的非极大抑制。返回 [(idx, t, stat)]。

    注意：不能用"连续超阈段取一个峰"的做法——遇到方波式循环负载
    （如恒温加热通断）统计量会长时间超阈，整段会被压成一个事件。
    """
    n = stat.size
    v = np.abs(stat)
    cand = np.where(mask)[0]
    if cand.size == 0:
        return []
    peaks = []
    for k in cand:
        if (k == 0 or v[k] >= v[k - 1]) and (k == n - 1 or v[k] > v[k + 1]):
            peaks.append(int(k))
    if not peaks:
        peaks = [int(k) for k in cand]
    # 排序键：统计量/阈值（跨尺度可比）
    if thr is not None:
        keys = {k: float(v[k] / max(thr[k], 1e-9)) if np.isfinite(thr[k]) else 0.0
                for k in peaks}
    else:
        keys = {k: float(v[k]) for k in peaks}
    peaks.sort(key=lambda k: -keys[k])
    keep = []
    for k in peaks:
        if all(abs(t[k] - t[j]) >= min_gap_s for j in keep):
            keep.append(k)
    keep.sort()
    return [(k, float(t[k]), float(stat[k])) for k in keep]


def refine_event_time(t_fine, p_fine, t_event: float, win_s: float = 3.0):
    """用 5 Hz 序列在 ±win_s 内找最大 |ΔP| 位置，返回精修时刻与幅值。"""
    if t_fine is None or p_fine is None or np.asarray(t_fine).size < 10:
        return float(t_event), NAN
    # 时间轴按采集顺序排列，闭区间与原掩码一致。
    a = np.searchsorted(t_fine, t_event - win_s)
    b = np.searchsorted(t_fine, t_event + win_s, side="right")
    if b - a < 5:
        return float(t_event), NAN
    tt = t_fine[a:b]
    pp = p_fine[a:b]
    d = np.diff(pp)
    if d.size == 0:
        return float(t_event), NAN
    k = int(np.argmax(np.abs(d)))
    return float(tt[k] + 0.5 * (tt[k + 1] - tt[k])), float(d[k])


# ---------------------------------------------------------------- 事件对象

@dataclass
class Event:
    """一条总线事件。"""

    t: float
    dp: float
    direction: str = "ON"
    stat: float = 0.0
    confidence: float = 0.0
    detector: str = ""
    t_transient_start: float = NAN
    t_transient_end: float = NAN
    t_steady_start: float = NAN
    steady_power: float = NAN
    steady_std: float = NAN
    transient_s: float = NAN
    is_state_switch: bool = False
    state_label: str = ""
    meta: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------- 检测器基类

class BaseDetector:
    name = "base"

    def __init__(self, **params):
        self.params = dict(params)
        self.last_info = {}

    def detect(self, series) -> list:
        raise NotImplementedError

    def _finalize(self, series, raw):
        """raw: [(t0, dp, stat, thr)] -> list[Event]"""
        tf = series.get("t_fine")
        pf = series.get("p_bus_fine")
        out = []
        for t0, dp, st, thr in raw:
            w = max(2.0, 2.0 * float(self.params.get("lag_s", 2.0)))
            tr, dpf = refine_event_time(tf, pf, t0, win_s=w)
            if np.isfinite(dpf) and abs(dpf) > 0 and np.sign(dpf) == np.sign(dp):
                dp = 0.5 * dp + 0.5 * dpf
            ratio = abs(st) / max(thr, 1e-9) if np.isfinite(thr) else 1.0
            conf = float(np.clip(0.5 + 0.5 * (ratio - 1.0) / 2.0, 0.05, 1.0))
            LOG.debug("FINALIZE det=%s t0=%.2f t_ref=%.2f dp_in=%+.1f dp_ref=%+.1f %s stat=%+.1f thr=%.1f ratio=%.2f conf=%.3f",
                      self.name, float(t0), float(tr), float(dp), float(dpf),
                      "sign_match" if (np.isfinite(dpf) and abs(dpf) > 0 and np.sign(dpf) == np.sign(dp)) else "fallback",
                      float(st), float(thr), ratio, conf)
            out.append(Event(t=float(tr), dp=float(dp),
                             direction="ON" if dp >= 0 else "OFF",
                             stat=float(st), confidence=conf, detector=self.name))
        out.sort(key=lambda e: e.t)
        return out


# ---------------------------------------------------------------- 1) 滑窗双边均值差

class MeanShiftDetector(BaseDetector):
    """滑窗双边均值差 + 局域 MAD 自适应阈值。

    统计量   s[i] = mean(pm[i+lag:i+lag+W]) - mean(pm[i-lag-W:i-lag])
    局域噪声 sigma_p 由 ±noise_win_s 内一阶差分的 MAD 估计；
    阈值     thr[i] = max(k_sigma * sigma_p * sqrt(2/W), abs_floor)
    """

    name = "mean_shift"

    def __init__(self, win_s=5, lag_s: int = 2, k_sigma: float = 4.0,
                 abs_floor: float = 4.0, min_gap_s: float = 6.0,
                 noise_win_s: int = 41, **kw):
        super().__init__(win_s=win_s, lag_s=lag_s, k_sigma=k_sigma,
                         abs_floor=abs_floor, min_gap_s=min_gap_s,
                         noise_win_s=noise_win_s, **kw)
        self.wins = tuple(int(w) for w in (win_s if isinstance(win_s, (list, tuple)) else (win_s,)))
        self.lag_s = int(lag_s)
        self.k_sigma, self.abs_floor = float(k_sigma), float(abs_floor)
        self.min_gap_s, self.noise_win_s = float(min_gap_s), int(noise_win_s)

    def _prepare(self, series):
        p = np.asarray(series["p_bus"], float)
        pm = median_filter3(p)
        dp_ = np.diff(pm, prepend=pm[0])
        sigma_p = 1.4826 * rolling_mad(dp_, self.noise_win_s) / np.sqrt(2.0)
        return pm, sigma_p

    def _scale_stat(self, pm, sigma_p, win):
        s, ok = _split_stat(pm, win, self.lag_s)
        sigma_s = sigma_p * np.sqrt(2.0 / float(win))
        thr = np.maximum(self.k_sigma * sigma_s, self.abs_floor)
        thr[~ok] = np.inf
        return s, thr

    def stat_series(self, series, win: int = None):
        t = np.asarray(series["t"], float)
        pm, sigma_p = self._prepare(series)
        s, thr = self._scale_stat(pm, sigma_p, int(win or self.wins[0]))
        return t, s, thr, sigma_p

    def detect(self, series) -> list:
        """多尺度：对每个 win_s 求统计量并取局部极大，再跨尺度按 统计量/阈值 做 NMS。"""
        t = np.asarray(series["t"], float)
        LOG.debug("MS start n=%d wins=%s lag_s=%d k_sigma=%.2f abs_floor=%.1f min_gap_s=%.1f noise_win_s=%d",
                  t.size, self.wins, self.lag_s, self.k_sigma, self.abs_floor, self.min_gap_s, self.noise_win_s)
        if t.size == 0:
            return []
        pm, sigma_p = self._prepare(series)
        fin_sig = sigma_p[np.isfinite(sigma_p)]
        noise = float(np.median(fin_sig)) if fin_sig.size else NAN
        cand = []
        for w in self.wins:
            s, thr = self._scale_stat(pm, sigma_p, w)
            mask = np.abs(s) > thr
            peaks = _group_peaks(mask, s, t, self.min_gap_s, thr=thr)
            LOG.debug("MS scale=%ds sigma_p_med=%.2f thr_med=%.2f n_bad_thr=%d n_peaks=%d",
                      w, noise,
                      float(np.median(thr[np.isfinite(thr)])) if np.isfinite(thr).any() else NAN,
                      int((~np.isfinite(thr)).sum()), len(peaks))
            for k, tp, st in peaks:
                cand.append((float(tp), float(st), float(st / max(thr[k], 1e-9))))
                LOG.debug("MS_CAND win=%d t=%.2f stat=%+.1f thr=%.1f ratio=%.2f",
                          w, float(tp), float(st), float(thr[k]), float(st / max(thr[k], 1e-9)))
        # 跨尺度 NMS：按 ratio 降序
        cand.sort(key=lambda r: -r[2])
        keep = []
        for tp, st, ratio in cand:
            hit = [q for q in keep if abs(tp - q[0]) < self.min_gap_s]
            if not hit:
                keep.append((tp, st, ratio))
                LOG.debug("MS_KEEP t=%.2f stat=%+.1f ratio=%.2f", tp, st, ratio)
            else:
                LOG.debug("MS_NMS_DROP t=%.2f stat=%+.1f ratio=%.2f suppressed_by t=%.2f ratio=%.2f gap=%.2f",
                          tp, st, ratio, hit[0][0], hit[0][2], abs(tp - hit[0][0]))
        keep.sort()
        raw = [(tp, st, st, abs(st) / max(ratio, 1e-9)) for tp, st, ratio in keep]
        evs = self._finalize(series, raw)
        self.last_info = {"sigma_p_median": noise,
                          "n_cand": len(cand), "n_keep": len(keep),
                          "n_events": len(evs), "n_nms_drop": len(cand) - len(keep)}
        LOG.info("MS done: n_cand=%d n_keep=%d n_events=%d n_nms_drop=%d",
                 len(cand), len(keep), len(evs), len(cand) - len(keep))
        return evs


# ---------------------------------------------------------------- 2) 双边 CUSUM

class CusumDetector(BaseDetector):
    """双边 CUSUM：上跳变 g+ 与下跳变 g- 各一路。

    g+[i] = max(0, g+[i-1] + (x[i] - ref - slack))
    g-[i] = max(0, g-[i-1] + (ref - x[i] - slack))
    超过 h 触发；触发后重置并更新 ref（基线）。

    参数 local_backtrack=True 时启用优化回溯（默认 False 保持原行为以兼容既有实验）：
      1) 触发后在 [last_trigger+1, i] 内用局部中位阶跃 |step| 最大处定位跳变时刻；
      2) 触发后把 ref 固定为触发时刻后 ref_win_post 秒中位数，并加 hold_s 秒保护期，
         之后只用触发后的样本滚动更新 ref，避免短脉冲把 ref 拉回旧电平而漏掉下降沿。
    """

    name = "cusum"

    def __init__(self, slack_w: float = 5.0, h: float = 20.0, smooth_s: int = 1,
                 min_gap_s: float = 6.0, ref_win_s: int = 20, min_dp_w: float = 6.0,
                 local_backtrack: bool = False, lookback_s: int = 15, wloc: int = 2,
                 ref_win_post: int = 3, hold_s: int = 4, **kw):
        super().__init__(slack_w=slack_w, h=h, smooth_s=smooth_s,
                         min_gap_s=min_gap_s, ref_win_s=ref_win_s,
                         min_dp_w=min_dp_w, local_backtrack=local_backtrack,
                         lookback_s=lookback_s, wloc=wloc, ref_win_post=ref_win_post,
                         hold_s=hold_s, **kw)
        self.slack_w, self.h = float(slack_w), float(h)
        self.smooth_s, self.min_gap_s = int(smooth_s), int(min_gap_s)
        self.ref_win_s, self.min_dp_w = int(ref_win_s), float(min_dp_w)
        self.local_backtrack = bool(local_backtrack)
        self.lookback_s, self.wloc = int(lookback_s), int(wloc)
        self.ref_win_post, self.hold_s = int(ref_win_post), int(hold_s)

    def _nms_filter(self, raw):
        """raw: [(t, dp, stat, thr)] -> 先 |dp| 门限，再按 stat 做时间 NMS。"""
        raw_sorted = sorted(raw, key=lambda r: -r[2])
        keep = []
        for r in raw_sorted:
            if abs(r[1]) < self.min_dp_w:
                LOG.debug("CUSUM_DROP_SMALL t=%.2f dp=%+.1f stat=%.1f |dp|<min_dp_w=%.1f",
                          r[0], r[1], r[2], self.min_dp_w)
                continue
            hit = [q for q in keep if abs(r[0] - q[0]) < self.min_gap_s]
            if hit:
                LOG.debug("CUSUM_NMS_DROP t=%.2f dp=%+.1f stat=%.1f suppressed_by t=%.2f dp=%+.1f gap=%.2f",
                          r[0], r[1], r[2], hit[0][0], hit[0][1], abs(r[0] - hit[0][0]))
                continue
            keep.append(r)
            LOG.debug("CUSUM_KEEP t=%.2f dp=%+.1f stat=%.1f", r[0], r[1], r[2])
        keep.sort(key=lambda r: r[0])
        return keep

    def detect(self, series) -> list:
        t = np.asarray(series["t"], float)
        p = np.asarray(series["p_bus"], float)
        x = movmean(p, self.smooth_s) if self.smooth_s > 1 else p
        n = x.size
        if n < 10:
            return []
        LOG.debug("CUSUM start n=%d slack=%.1f h=%.1f smooth_s=%d min_dp=%.1f min_gap=%.1f "
                  "local_backtrack=%s lookback=%d wloc=%d ref_win_post=%d hold=%d",
                  n, self.slack_w, self.h, self.smooth_s, self.min_dp_w, self.min_gap_s,
                  self.local_backtrack, self.lookback_s, self.wloc, self.ref_win_post, self.hold_s)
        ref = float(np.median(x[: max(5, n // 50)]))
        gp = gn = 0.0
        raw = []
        if not self.local_backtrack:
            for i in range(n):
                xi = x[i]
                if not np.isfinite(xi):
                    continue
                gp = max(0.0, gp + (xi - ref - self.slack_w))
                gn = max(0.0, gn + (ref - xi - self.slack_w))
                if gp > self.h or gn > self.h:
                    # 回溯定位跳变起点：从 i 往前找 |x-ref| 首次超过一半
                    lo = max(0, i - 30)
                    seg = x[lo:i + 1]
                    dev = np.abs(seg - ref)
                    half = 0.5 * float(dev.max()) if dev.size else 0.0
                    cand = np.where(dev >= half)[0]
                    k = lo + int(cand[0]) if cand.size else i
                    if 0 < k and k + 6 <= n:
                        dp = float(np.median(x[k + 1:k + 6]) - np.median(x[max(0, k - 5):k]))
                    else:
                        dp = float(x[i] - ref)
                    LOG.debug("CUSUM_TRIGGER legacy i=%d t=%.2f gp=%.1f gn=%.1f ref=%.1f k=%d t_k=%.2f dp=%+.1f",
                              i, float(t[i]), gp, gn, ref, k, float(t[k]), dp)
                    raw.append((float(t[k]), float(dp), float(max(gp, gn)), self.h))
                    gp = gn = 0.0
                    ref = float(np.median(x[i:min(n, i + 10)]))
                elif gp <= 0.0 and gn <= 0.0:
                    ref = float(np.median(x[max(0, i - self.ref_win_s):i + 1]))
        else:
            wl = max(2, self.wloc)
            step = np.full(n, np.nan)
            for k in range(wl, n):
                step[k] = float(np.median(x[k:min(n, k + wl)]) - np.median(x[k - wl:k]))
            last_i = -1
            guard = -1
            for i in range(n):
                xi = x[i]
                if not np.isfinite(xi):
                    continue
                gp = max(0.0, gp + (xi - ref - self.slack_w))
                gn = max(0.0, gn + (ref - xi - self.slack_w))
                if gp > self.h or gn > self.h:
                    pos = gp > self.h
                    lo = max(wl, last_i + 1, i - self.lookback_s)
                    seg = step[lo:i + 1]
                    cand = np.where(seg > 0)[0] if pos else np.where(seg < 0)[0]
                    if cand.size:
                        kk = lo + int(cand[np.argmax(np.abs(seg[cand]))])
                        dp = float(step[kk])
                    else:
                        kk = i
                        dp = float(x[i] - ref)
                    LOG.debug("CUSUM_TRIGGER i=%d t=%.2f dir=%s gp=%.1f gn=%.1f ref=%.1f "
                              "look_lo=%d kk=%d t_kk=%.2f dp=%+.1f",
                              i, float(t[i]), "UP" if pos else "DOWN", gp, gn, ref,
                              lo, kk, float(t[kk]), dp)
                    raw.append((float(t[kk]), float(dp), float(max(gp, gn)), self.h))
                    gp = gn = 0.0
                    last_i = i
                    guard = i + self.hold_s
                    ref = float(np.median(x[i:min(n, i + self.ref_win_post)]))
                    LOG.debug("CUSUM_RESET i=%d new_ref=%.1f guard_until=%d", i, ref, guard)
                elif gp <= 0.0 and gn <= 0.0 and i >= guard:
                    # 首次触发前 last_i=-1，负索引会得到空窗并污染基准。
                    ref = float(np.median(x[max(0, last_i, i - self.ref_win_s):i + 1]))
        keep = self._nms_filter(raw)
        self.last_info = {"n_trigger": len(raw), "n_keep": len(keep)}
        LOG.info("CUSUM done: n_trigger=%d n_keep=%d", len(raw), len(keep))
        return self._finalize(series, keep)


# ---------------------------------------------------------------- 3) 暂态能量触发

class TransientEnergyDetector(BaseDetector):
    """5 Hz 高频能量/包络突变触发（补小 ΔP 事件）。

    e[i]   = |p5[i] - median(p5[i-hp/2 : i+hp/2])|   （去趋势后的高频残差）
    env[i] = movmean(e, env_win)                      （包络）
    触发   env[i] > max(k*sigma_env, min_energy)，局部极大 + 最小间隔。
    dp     = median(p5[i+lag : i+lag+w]) - median(p5[i-lag-w : i-lag])
    仅 |dp| >= min_abs_w 才输出（滤除无稳态变化的纯尖峰）。
    """

    name = "transient"

    def __init__(self, hp_win_s: float = 1.2, env_win_s: float = 0.6,
                 k_sigma: float = 5.0, min_energy: float = 3.0,
                 min_abs_w: float = 2.5, min_gap_s: float = 6.0,
                 lag_s: float = 1.0, dp_win_s: float = 1.0, **kw):
        super().__init__(hp_win_s=hp_win_s, env_win_s=env_win_s, k_sigma=k_sigma,
                         min_energy=min_energy, min_abs_w=min_abs_w,
                         min_gap_s=min_gap_s, lag_s=lag_s, dp_win_s=dp_win_s, **kw)
        self.hp_win_s, self.env_win_s = float(hp_win_s), float(env_win_s)
        self.k_sigma, self.min_energy = float(k_sigma), float(min_energy)
        self.min_abs_w, self.min_gap_s = float(min_abs_w), float(min_gap_s)
        self.lag_s, self.dp_win_s = float(lag_s), float(dp_win_s)

    def detect(self, series) -> list:
        t5 = np.asarray(series.get("t_fine", np.zeros(0)), float)
        p5 = np.asarray(series.get("p_bus_fine", np.zeros(0)), float)
        if t5.size < 20:
            return []
        res = float(np.median(np.diff(t5))) if t5.size > 2 else 0.2
        hp = max(3, int(round(self.hp_win_s / res)))
        ew = max(1, int(round(self.env_win_s / res)))
        base = rolling_median(p5, hp)
        env = movmean(np.abs(p5 - base), ew)
        env[~np.isfinite(env)] = 0.0
        sig = robust_sigma(env)
        thr = max(self.k_sigma * sig, self.min_energy)
        mask = env > thr
        LOG.debug("TR start n5=%d res=%.3f hp_win_s=%.2f env_win_s=%.2f k_sigma=%.2f "
                  "min_energy=%.2f min_abs_w=%.2f min_gap_s=%.2f sigma_env=%.2f thr=%.2f n_over_thr=%d",
                  t5.size, res, self.hp_win_s, self.env_win_s, self.k_sigma, self.min_energy,
                  self.min_abs_w, self.min_gap_s, sig, thr, int(mask.sum()))
        if not mask.any():
            LOG.info("TR done: no env>thr (sigma_env=%.2f thr=%.2f)", sig, thr)
            self.last_info = {"sigma_env": sig, "thr": thr, "n_peaks": 0, "n_keep": 0, "n_events": 0}
            return []
        peaks = []
        for k in np.where(mask)[0]:
            if 0 < k < env.size - 1 and env[k] >= env[k - 1] and env[k] >= env[k + 1]:
                peaks.append(int(k))
        peaks.sort(key=lambda k: -env[k])
        keep = []
        for k in peaks:
            hit = [j for j in keep if abs(t5[k] - t5[j]) < self.min_gap_s]
            if hit:
                LOG.debug("TR_NMS_DROP t=%.2f env=%.2f suppressed_by t=%.2f env=%.2f gap=%.2f",
                          float(t5[k]), float(env[k]), float(t5[hit[0]]), float(env[hit[0]]),
                          abs(float(t5[k]) - float(t5[hit[0]])))
            else:
                keep.append(k)
        keep.sort()
        raw = []
        lag = max(1, int(round(self.lag_s / res)))
        w = max(2, int(round(self.dp_win_s / res)))
        for k in keep:
            a0 = k + lag
            a1 = a0 + w
            b0 = k - lag - w
            if a0 < 0 or a1 > p5.size or b0 < 0:
                LOG.debug("TR_DROP_WINDOW t=%.2f k=%d a0=%d a1=%d b0=%d", float(t5[k]), k, a0, a1, b0)
                continue
            dp = float(np.median(p5[a0:a1]) - np.median(p5[b0:b0 + w + 1]))
            if abs(dp) < self.min_abs_w:
                LOG.debug("TR_DROP_SMALL t=%.2f dp=%+.2f env=%.2f |dp|<min_abs_w=%.2f",
                          float(t5[k]), dp, float(env[k]), self.min_abs_w)
                continue
            LOG.debug("TR_CAND t=%.2f dp=%+.1f env=%.2f thr=%.2f ratio=%.2f",
                      float(t5[k]), dp, float(env[k]), float(thr), float(env[k] / max(thr, 1e-9)))
            raw.append((float(t5[k]), dp, float(env[k]), float(thr)))
        self.last_info = {"sigma_env": sig, "thr": thr, "n_peaks": len(peaks),
                          "n_keep": len(keep), "n_events": len(raw)}
        LOG.info("TR done: n_over_thr=%d n_peaks=%d n_keep=%d n_events=%d",
                 int(mask.sum()), len(peaks), len(keep), len(raw))
        out = []
        for t0, dp, st, th in raw:
            ratio = abs(st) / max(th, 1e-9)
            conf = float(np.clip(0.5 + 0.5 * (ratio - 1.0) / 2.0, 0.05, 1.0))
            out.append(Event(t=float(t0), dp=float(dp),
                             direction="ON" if dp >= 0 else "OFF",
                             stat=float(st), confidence=conf, detector=self.name))
        out.sort(key=lambda e: e.t)
        return out


# ---------------------------------------------------------------- 融合/去重

def merge_events(event_lists, min_gap_s: float = 4.0,
                 prefer=("mean_shift", "cusum", "transient")):
    """多检测器结果融合：时间间隔 < min_gap_s 视为同一事件，保留置信度最高者。"""
    all_ev = [e for lst in event_lists for e in lst]
    if not all_ev:
        return []
    all_ev.sort(key=lambda e: e.t)
    priority = {n: i for i, n in enumerate(prefer)}
    used = [False] * len(all_ev)
    out = []
    for i, e in enumerate(all_ev):
        if used[i]:
            continue
        group = [i]
        for j in range(i + 1, len(all_ev)):
            if all_ev[j].t - e.t > min_gap_s:
                break
            if not used[j]:
                group.append(j)
        for j in group:
            used[j] = True
        best = max(group, key=lambda j: (all_ev[j].confidence,
                                        -priority.get(all_ev[j].detector, 9)))
        ev = all_ev[best]
        dets = sorted({all_ev[j].detector for j in group})
        ev.meta["detectors"] = dets
        ev.meta["n_detectors"] = len(dets)
        out.append(ev)
    return out

# ---------------------------------------------------------------- 平台确认后处理

def confirm_plateau(series, events, pre_win_s=(10.0, 5.0), post_win_s=(5.0, 10.0),
                    rel_std: float = 0.03, min_std_w: float = 3.0, ratio: float = 0.6,
                    abs_floor_w: float = 5.0):
    """物理有效性判据（不依赖真值）：事件后是否稳定停在一个新平台上。

    判据
        1) 事件后平台 [t+5s, t+10s] 的相对标准差 < rel_std（且绝对 std < max(min_std_w, ...)）
        2) |平台 - 事件前平台| >= max(abs_floor_w, ratio * |ΔP|)
    返回 (flags, info_list)。flags[i] = 1 表示有效事件（真实电平跃变）。
    """
    t5 = series.get("t_fine")
    p5 = series.get("p_bus_fine")
    if t5 is None or p5 is None or len(p5) < 20:
        t5 = np.asarray(series["t"], float)
        p5 = np.asarray(series["p_bus"], float)
    t5 = np.asarray(t5, float)
    p5 = np.asarray(p5, float)
    res = float(np.median(np.diff(t5))) if t5.size > 2 else 1.0
    flags, info = [], []
    for ev in events:
        j = int(np.searchsorted(t5, ev.t))
        j = min(max(j, 1), p5.size - 2)
        pa = j + int(round(post_win_s[0] / res))
        pb = min(p5.size, j + int(round(post_win_s[1] / res)))
        qa = max(0, j - int(round(pre_win_s[0] / res)))
        qb = max(0, j - int(round(pre_win_s[1] / res)))
        if pb - pa < 3:      # 靠近结尾：退回更短的确认窗
            pa = j + max(2, int(round(1.0 / res)))
            pb = min(p5.size, j + max(6, int(round(4.0 / res))))
        if qb - qa < 3:      # 靠近开头
            qa = max(0, j - max(6, int(round(4.0 / res))))
            qb = max(1, j - max(2, int(round(1.0 / res))))
        if pb - pa < 3 or qb - qa < 3:
            flags.append(0)
            info.append({"valid": False, "reason": "no_window"})
            LOG.debug("PLATEAU t=%.2f dp=%+.1f valid=0 reason=no_window pa=%d pb=%d qa=%d qb=%d",
                      float(ev.t), float(ev.dp), pa, pb, qa, qb)
            continue
        post = p5[pa:pb]
        pre = p5[qa:qb]
        lvl_post = float(np.median(post))
        lvl_pre = float(np.median(pre))
        std_post = float(np.std(post))
        step = lvl_post - lvl_pre
        rel = std_post / max(abs(lvl_post), 1.0)
        need = max(abs_floor_w, ratio * abs(ev.dp))
        ok = (rel <= rel_std or std_post <= min_std_w) and abs(step) >= need
        flags.append(1 if ok else 0)
        info.append({"valid": bool(ok), "lvl_pre": lvl_pre, "lvl_post": lvl_post,
                     "std_post": std_post, "rel_std": rel, "step": step, "need": need})
        LOG.debug("PLATEAU t=%.2f dp=%+.1f valid=%d lvl_pre=%.1f lvl_post=%.1f std_post=%.2f "
                  "rel_std=%.4f step=%+.1f need=%.1f thr_rel=%.3f thr_std=%.1f",
                  float(ev.t), float(ev.dp), int(ok), lvl_pre, lvl_post, std_post,
                  rel, step, need, rel_std, min_std_w)
    return flags, info


def filter_confirmed(series, events, **kw):
    """返回 (保留事件列表, 有效标志, 信息)；用于"带确认"的推荐配置。"""
    flags, info = confirm_plateau(series, events, **kw)
    keep = [e for e, f in zip(events, flags) if f]
    for e, f, inf in zip(events, flags, info):
        e.meta["confirmed"] = int(f)
        e.meta["confirm_pre"] = inf.get("lvl_pre")
        e.meta["confirm_post"] = inf.get("lvl_post")
        e.meta["confirm_std"] = inf.get("std_post")
    LOG.info("PLATEAU done: n_in=%d n_keep=%d n_drop=%d", len(events), len(keep), len(events) - len(keep))
    return keep, flags, info
