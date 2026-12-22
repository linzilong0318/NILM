"""纯功率/RMS 阶跃事件检测器。

不依赖任何标签，纯粹基于功率曲线和 RMS 曲线的阶跃变化检测事件。

检测逻辑：
  1. 0.1s 分箱计算 P / RMS
  2. 滑动中位数差分：post窗中位数 - pre窗中位数
  3. |ΔP| >= 阈值(20W) → 候选事件
  4. 不应期：触发后 0.5s 内不再触发
  5. 最小持续时间：事件后功率需保持 ≥0.5s（过滤毛刺）
  6. WBF 融合：2s 内同类型事件加权融合
"""
from __future__ import annotations

import os
import glob
import datetime
from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple

import numpy as np


# ── 数据结构 ──────────────────────────────────────────────

@dataclass
class StepEvent:
    """阶跃事件。"""
    channel: int
    event_type: str          # 'on' or 'off'
    timestamp: float
    bin_index: int
    delta_p: float
    delta_rms: float
    pre_p: float
    post_p: float
    pre_rms: float
    post_rms: float


# ── 检测器 ────────────────────────────────────────────────

class StepDetector:
    """纯阶跃检测器。

    Parameters
    ----------
    fs : int
        采样率 (Hz)。
    bin_size : int
        分箱采样点数（720 = 0.1s @7200Hz）。
    min_power : float
        最小功率变化量 (W)。
    window : int
        前后窗口大小 (bin 数，0.5s = 5 bin)。
    refractory : int
        不应期 (bin 数，0.5s = 5 bin)。
    min_hold : int
        最小持续时间 (bin 数，0.5s = 5 bin)。
    merge_window : int
        WBF 融合窗口 (bin 数，2s = 20 bin)。
    """

    def __init__(
        self,
        fs: int = 7200,
        bin_size: int = 720,
        min_power: float = 20.0,
        window: int = 5,
        refractory: int = 5,
        min_hold: int = 5,
        merge_window: int = 20,
    ):
        self.fs = fs
        self.bin_size = bin_size
        self.min_power = min_power
        self.window = window
        self.refractory = refractory
        self.min_hold = min_hold
        self.merge_window = merge_window
        self.f0 = 50.0
        self.period = int(round(fs / self.f0))

    def detect_channel(
        self, v: np.ndarray, i: np.ndarray, ts: np.ndarray, ch: int
    ) -> List[StepEvent]:
        """检测单通道的阶跃事件。"""
        # 1. 分箱特征
        t_bins, p_bins, rms_bins = self._extract_p_rms(v, i, ts)
        if t_bins is None or len(t_bins) < self.window * 4:
            return []

        # 2. 清理尖峰
        p_clean = self._despike(p_bins)
        rms_clean = self._despike(rms_bins)

        # 3. 滑动中位数差分
        w = self.window
        n = len(p_clean)
        candidates: List[Tuple[int, float, float, float, float, float, float]] = []
        # (bin_idx, dp, drms, pre_p, post_p, pre_rms, post_rms)

        refractory_count = 0
        for k in range(w * 2, n):
            if refractory_count > 0:
                refractory_count -= 1
                continue

            pre_med_p = float(np.median(p_clean[k - w * 2:k - w]))
            post_med_p = float(np.median(p_clean[k - w:k]))
            dp = post_med_p - pre_med_p

            if abs(dp) < self.min_power:
                continue

            # 最小持续时间检查：事件后功率需保持
            hold_end = min(n, k + self.min_hold)
            if hold_end > k + 1:
                hold_med = float(np.median(p_clean[k:hold_end]))
                # 如果保持段功率回弹到事件前水平 → 毛刺，跳过
                if abs(hold_med - post_med_p) > abs(dp) * 0.7 and \
                   abs(hold_med - pre_med_p) < abs(dp) * 0.3:
                    continue

            pre_med_rms = float(np.median(rms_clean[k - w * 2:k - w]))
            post_med_rms = float(np.median(rms_clean[k - w:k]))
            drms = post_med_rms - pre_med_rms

            event_type = 'on' if dp > 0 else 'off'
            candidates.append((
                k, dp, drms, pre_med_p, post_med_p, pre_med_rms, post_med_rms
            ))
            refractory_count = self.refractory

        # 4. 构建事件
        events: List[StepEvent] = []
        for idx, (bin_k, dp, drms, pre_p, post_p, pre_rms, post_rms) in enumerate(candidates):
            event_type = 'on' if dp > 0 else 'off'
            events.append(StepEvent(
                channel=ch,
                event_type=event_type,
                timestamp=float(t_bins[bin_k]),
                bin_index=bin_k,
                delta_p=dp,
                delta_rms=drms,
                pre_p=pre_p,
                post_p=post_p,
                pre_rms=pre_rms,
                post_rms=post_rms,
            ))

        # 5. WBF 融合
        events = self._wbf_merge(events)

        return events

    def detect(
        self,
        v_dict: Dict[int, np.ndarray],
        i_dict: Dict[int, np.ndarray],
        ts: np.ndarray,
        channels: Optional[List[int]] = None,
    ) -> List[StepEvent]:
        """检测所有通道。"""
        if channels is None:
            channels = sorted(v_dict.keys())
        all_events: List[StepEvent] = []
        for ch in channels:
            if ch not in v_dict or ch not in i_dict:
                continue
            all_events.extend(self.detect_channel(v_dict[ch], i_dict[ch], ts, ch))
        all_events.sort(key=lambda e: e.timestamp)
        return all_events

    def detect_from_npz(
        self, npz_path: str, channels: Optional[List[int]] = None
    ) -> List[StepEvent]:
        """从 npz 文件检测。"""
        z = np.load(npz_path)
        ts = z['timestamp']
        v_dict, i_dict = {}, {}
        for ch in range(1, 7):
            kv, ki = 'MCB{}_V'.format(ch), 'MCB{}_I'.format(ch)
            if kv in z and ki in z:
                v_dict[ch] = z[kv]
                i_dict[ch] = z[ki]
        z.close()
        return self.detect(v_dict, i_dict, ts, channels)

    def detect_from_files(
        self, npz_paths: List[str], channels: Optional[List[int]] = None,
        verbose: bool = False,
    ) -> List[StepEvent]:
        """逐文件检测。"""
        all_events: List[StepEvent] = []
        for fi, fp in enumerate(npz_paths, 1):
            if verbose:
                t0 = float(np.load(fp, mmap_mode='r')['timestamp'][0])
                print('  [{}/{}] {} ({}) ...'.format(
                    fi, len(npz_paths), os.path.basename(fp),
                    datetime.datetime.fromtimestamp(t0).strftime('%H:%M:%S')))
            events = self.detect_from_npz(fp, channels)
            all_events.extend(events)
            if verbose:
                print('    {} 个事件'.format(len(events)))
        all_events.sort(key=lambda e: e.timestamp)
        return all_events

    # ------------------------------------------------------------------
    # 特征提取
    # ------------------------------------------------------------------

    def _extract_p_rms(
        self, v: np.ndarray, i: np.ndarray, ts: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
        """提取 0.1s 分箱的 P 和 RMS。"""
        n = len(ts)
        m = n // self.bin_size
        if m < 10:
            return None, None, None

        v = v[:m * self.bin_size].reshape(m, self.bin_size)
        i = i[:m * self.bin_size].reshape(m, self.bin_size)
        ts_bins = ts[:m * self.bin_size].reshape(m, self.bin_size).mean(axis=1)

        # 估计工频
        f0_est = self._est_f0(v[0])
        nb = np.arange(self.bin_size)
        ref1 = np.exp(-2j * np.pi * f0_est * nb / self.fs)

        v1 = (v * ref1).sum(axis=1) * (2.0 / self.bin_size)
        i1 = (i * ref1).sum(axis=1) * (2.0 / self.bin_size)
        s = 0.5 * v1 * np.conj(i1)
        p = s.real.copy()
        rms = np.sqrt((i ** 2).mean(axis=1))

        return ts_bins, p, rms

    def _est_f0(self, v: np.ndarray) -> float:
        """估计工频。"""
        n = len(v)
        x = (v - v.mean()) * np.hanning(n)
        N = 1 << int(np.ceil(np.log2(n * 8)))
        X = np.abs(np.fft.rfft(x, N))
        f = np.fft.rfftfreq(N, 1 / self.fs)
        band = np.where((f > 48) & (f < 52))[0]
        if len(band) == 0:
            return self.f0
        k = band[np.argmax(X[band])]
        if k <= 0 or k >= len(X) - 1:
            return self.f0
        try:
            y0, y1, y2 = np.log(X[k - 1]), np.log(X[k]), np.log(X[k + 1])
            denom = y0 - 2 * y1 + y2
            if abs(denom) < 1e-12:
                return float(f[k])
            d = 0.5 * (y0 - y2) / denom
            return float(f[k] + d * (f[1] - f[0]))
        except Exception:
            return float(f[k])

    # ------------------------------------------------------------------
    # 信号处理
    # ------------------------------------------------------------------

    @staticmethod
    def _despike(x: np.ndarray, ratio: float = 4.0, add: float = 0.5) -> np.ndarray:
        """清理孤立尖峰。"""
        pad = np.pad(x, 2, mode='edge')
        med = np.median(
            np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1
        )
        return np.where(np.abs(x - med) > np.abs(med) * ratio + add, med, x)

    # ------------------------------------------------------------------
    # WBF 融合
    # ------------------------------------------------------------------

    def _wbf_merge(self, events: List[StepEvent]) -> List[StepEvent]:
        """WBF 加权融合：同通道同类型 2s 内的事件融合为一个。"""
        if len(events) <= 1:
            return events

        events_sorted = sorted(events, key=lambda e: (e.channel, e.bin_index))
        merged: List[StepEvent] = []

        for e in events_sorted:
            if not merged:
                merged.append(e)
                continue

            last = merged[-1]
            same_ch = e.channel == last.channel
            close = (e.bin_index - last.bin_index) < self.merge_window
            same_type = e.event_type == last.event_type

            if same_ch and close and same_type:
                # 回溯同组
                group = [last]
                gi = len(merged) - 1
                while gi > 0:
                    prev = merged[gi - 1]
                    if (prev.channel == e.channel and
                        prev.event_type == e.event_type and
                        (merged[gi].bin_index - prev.bin_index) < self.merge_window):
                        group.insert(0, prev)
                        gi -= 1
                    else:
                        break
                group.append(e)
                fused = self._wbf_fuse(group)
                merged = merged[:gi] + [fused]
            else:
                merged.append(e)

        merged.sort(key=lambda e: e.timestamp)
        return merged

    @staticmethod
    def _wbf_fuse(group: List[StepEvent]) -> StepEvent:
        """加权融合一组事件。"""
        if len(group) == 1:
            return group[0]

        weights = np.array([abs(e.delta_p) for e in group])
        w_sum = weights.sum()
        if w_sum < 1e-9 or np.any(np.isnan(weights)):
            return group[0]

        ts_fused = float(sum(w * e.timestamp for w, e in zip(weights, group)) / w_sum)
        bin_fused_raw = sum(w * e.bin_index for w, e in zip(weights, group)) / w_sum
        if np.isnan(bin_fused_raw):
            bin_fused = group[0].bin_index
        else:
            bin_fused = int(round(bin_fused_raw))
        dp_fused = sum(w * e.delta_p for w, e in zip(weights, group)) / w_sum
        drms_fused = sum(w * e.delta_rms for w, e in zip(weights, group)) / w_sum

        best = max(group, key=lambda e: abs(e.delta_p))

        return StepEvent(
            channel=best.channel,
            event_type=best.event_type,
            timestamp=ts_fused,
            bin_index=bin_fused,
            delta_p=dp_fused,
            delta_rms=drms_fused,
            pre_p=best.pre_p,
            post_p=best.post_p,
            pre_rms=best.pre_rms,
            post_rms=best.post_rms,
        )
