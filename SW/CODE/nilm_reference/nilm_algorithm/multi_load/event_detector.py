"""多负载事件检测器。

针对多负载并发场景重新设计的事件检测算法。

核心改进（相比单负载 detectors.py）：
  1. 以有功功率 P 为主要检测特征（替代 RMS / |Y1|）
  2. 自适应滑窗中位数基线（替代全局直方图归一化），适应负载叠加/移除
  3. 全局差分噪声估计（基于 diff(P) 的 MAD），不受电平跳变影响
  4. 双向检测：同时检测开启事件（ΔP > 0）和关断事件（ΔP < 0）
  5. 功率阈值过滤：|ΔP| < 50 W 的事件被丢弃
  6. 支持流式处理：逐文件处理，每文件独立冷启动

算法流程：
  1. 0.1 s 分箱提取 P / Q / RMS / Y1 / 谐波特征
  2. 滑窗中位数基线 B[n]（30 s 窗口）
  3. 残差 R[n] = P[n] - B[n]，全局噪声 σ（diff-MAD 估计）
  4. 归一化 z[n] = R[n] / max(σ, σ_min)
  5. 双窗 GLRT 统计量 G[n]
  6. 峰值检测 + 持续性确认
  7. 稳态 ΔP 精化 + 50 W 阈值过滤
  8. 合并过近事件
"""
from __future__ import annotations

import os
import glob
import datetime
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple

import numpy as np
import pandas as pd

from .config import (
    FS, F0, BIN, BIN_S, POWER_THRESHOLD, GLRT_THRESHOLD, GLRT_WINDOW,
    GLRT_WINDOW_LONG, BASELINE_WINDOW_S, MIN_EVENT_GAP_S, SETTLE_SKIP_S,
    STEADY_WINDOW_S, PERSISTENCE, NUM_CHANNELS,
    CYCLING_MIN_REPEATS, CYCLING_DP_TOL, CYCLING_INTERVAL_TOL,
    CYCLING_MAX_INTERVAL_S,
    MULTI_SIG_WEIGHTS, CH_POWER_THRESHOLDS, CH_GLRT_THRESHOLDS,
)


# ── 数据结构 ──────────────────────────────────────────────

@dataclass
class BinFeatures:
    """0.1 s 分箱特征。"""
    t: np.ndarray           # bin 中心时刻 (epoch seconds)
    p: np.ndarray           # 有功功率 (W)
    q: np.ndarray           # 无功功率 (var)
    rms: np.ndarray         # 电流 RMS (A)
    y_real: np.ndarray      # 基波导纳实部
    y_imag: np.ndarray      # 基波导纳虚部
    i3: np.ndarray          # 3 次谐波电流 (A)
    i5: np.ndarray          # 5 次谐波电流 (A)
    i7: np.ndarray          # 7 次谐波电流 (A)


@dataclass
class DetectedEvent:
    """检测到的投切事件。"""
    channel: int             # 通道号 1-6
    event_type: str          # 'on' 或 'off'
    timestamp: float         # 事件时刻 (epoch seconds)
    bin_index: int           # 在分箱特征数组中的索引
    delta_p: float           # 有功功率变化量 (W)
    delta_q: float           # 无功功率变化量 (var)
    delta_rms: float         # 电流 RMS 变化量 (A)
    pre_p: float             # 事件前稳态有功 (W)
    post_p: float            # 事件后稳态有功 (W)
    pre_q: float             # 事件前稳态无功 (var)
    post_q: float            # 事件后稳态无功 (var)
    pre_rms: float           # 事件前稳态 RMS (A)
    post_rms: float          # 事件后稳态 RMS (A)
    glrt_score: float        # GLRT 统计量
    pre_bin_range: Tuple[int, int] = (0, 0)
    post_bin_range: Tuple[int, int] = (0, 0)


# ── 事件检测器 ────────────────────────────────────────────

class MultiLoadEventDetector:
    """多负载事件检测器。

    Parameters
    ----------
    fs : int
        采样率 (Hz)。
    f0 : float
        工频 (Hz)。
    bin_size : int
        分箱采样点数（默认 720 = 0.1 s @7200 Hz）。
    power_threshold : float
        功率变化阈值 (W)，低于此值的事件被丢弃。
    glrt_threshold : float
        GLRT 检测阈值 (σ)。
    glrt_window : int
        GLRT 前后窗大小 (bin 数)。
    baseline_window_s : float
        自适应基线滑窗长度 (s)。
    min_event_gap_s : float
        同通道最小事件间隔 (s)。
    settle_skip_s : float
        事件后跳过的过渡时间 (s)。
    steady_window_s : float
        稳态测量窗口长度 (s)。
    persistence : int
        触发持续性要求 (bin 数)。
    """

    def __init__(
        self,
        fs: int = FS,
        f0: float = F0,
        bin_size: int = BIN,
        power_threshold: float = POWER_THRESHOLD,
        glrt_threshold: float = GLRT_THRESHOLD,
        glrt_window: int = GLRT_WINDOW,
        baseline_window_s: float = BASELINE_WINDOW_S,
        min_event_gap_s: float = MIN_EVENT_GAP_S,
        settle_skip_s: float = SETTLE_SKIP_S,
        steady_window_s: float = STEADY_WINDOW_S,
        persistence: int = PERSISTENCE,
    ):
        self.fs = fs
        self.f0 = f0
        self.bin_size = bin_size
        self.power_threshold = power_threshold
        self.glrt_threshold = glrt_threshold
        self.glrt_window = glrt_window
        self.baseline_bins = max(5, int(baseline_window_s * fs / bin_size))
        self.min_event_gap_bins = max(1, int(min_event_gap_s * fs / bin_size))
        self.settle_skip_bins = max(1, int(settle_skip_s * fs / bin_size))
        self.steady_bins = max(2, int(steady_window_s * fs / bin_size))
        self.persistence = persistence
        self._sigma_min = 1.0  # 最小噪声 (W)
        # 多信号融合权重
        self.sig_weights = MULTI_SIG_WEIGHTS
        # 通道自适应功率阈值
        self.ch_power_thresholds = CH_POWER_THRESHOLDS
        # 通道自适应 GLRT 阈值
        self.ch_glrt_thresholds = CH_GLRT_THRESHOLDS
        # 长窗口 GLRT（软启动检测）
        self.glrt_window_long = GLRT_WINDOW_LONG
        # 周期性循环抑制参数
        self.cycling_min_repeats = CYCLING_MIN_REPEATS
        self.cycling_dp_tol = CYCLING_DP_TOL
        self.cycling_interval_tol = CYCLING_INTERVAL_TOL
        self.cycling_max_interval_s = CYCLING_MAX_INTERVAL_S

    # ------------------------------------------------------------------
    # 公共接口
    # ------------------------------------------------------------------

    def detect(
        self,
        v_dict: Dict[int, np.ndarray],
        i_dict: Dict[int, np.ndarray],
        ts: np.ndarray,
        channels: Optional[List[int]] = None,
    ) -> List[DetectedEvent]:
        """检测所有通道的事件。

        Parameters
        ----------
        v_dict : {ch: voltage_array}
        i_dict : {ch: current_array}
        ts : timestamp array (epoch seconds)
        channels : 通道列表，默认处理 1-6

        Returns
        -------
        List[DetectedEvent]，按时间排序
        """
        if channels is None:
            channels = sorted(v_dict.keys())

        all_events: List[DetectedEvent] = []
        for ch in channels:
            if ch not in v_dict or ch not in i_dict:
                continue
            events = self.detect_channel(v_dict[ch], i_dict[ch], ts, ch)
            all_events.extend(events)

        all_events.sort(key=lambda e: e.timestamp)

        # 后处理：周期性循环抑制（序列匹配 + 功率聚类）
        all_events = self._suppress_cycling(all_events)
        all_events = self._suppress_cycling_by_clustering(all_events)

        return all_events

    def detect_channel(
        self,
        v: np.ndarray,
        i: np.ndarray,
        ts: np.ndarray,
        ch: int,
    ) -> List[DetectedEvent]:
        """检测单通道事件。

        V4 优化：P 为主 GLRT + Q/RMS 辅助检测 + 通道自适应阈值 + 软启动。
        """
        # 1. 提取分箱特征
        feat = self._extract_features(v, i, ts)
        if feat is None or len(feat.t) < self.baseline_bins + self.glrt_window * 2:
            return []

        # 2. 清理尖峰
        p_clean = self._despike(feat.p)
        q_clean = self._despike(feat.q)
        rms_clean = self._despike(feat.rms)

        # 3. 自适应基线
        baseline_p = self._rolling_median(p_clean, self.baseline_bins)
        baseline_q = self._rolling_median(q_clean, self.baseline_bins)
        baseline_rms = self._rolling_median(rms_clean, self.baseline_bins)

        # 4. 噪声估计
        sigma_p = self._estimate_noise(p_clean)
        sigma_q = self._estimate_noise(q_clean)
        sigma_rms = self._estimate_noise(rms_clean)

        # 5. 归一化残差
        z_p = (p_clean - baseline_p) / max(sigma_p, self._sigma_min)
        z_q = (q_clean - baseline_q) / max(sigma_q, self._sigma_min)
        z_rms = (rms_clean - baseline_rms) / max(sigma_rms, self._sigma_min)

        # 6. GLRT 统计量
        # 短窗口（1s）：快速跳变
        glrt_p = self._two_window_stat(z_p, self.glrt_window, self.glrt_window)
        glrt_q = self._two_window_stat(z_q, self.glrt_window, self.glrt_window)
        glrt_rms = self._two_window_stat(z_rms, self.glrt_window, self.glrt_window)

        # 长窗口（3s）：软启动 / 缓慢爬升
        # 仅对低阈值通道启用（CH1/CH3 有软启动负载如跑步机/电视）
        ch_threshold = self.ch_power_thresholds.get(ch, self.power_threshold)
        candidates_p_long = []
        if ch_threshold < self.power_threshold:
            glrt_p_long = self._two_window_stat(z_p, self.glrt_window_long, self.glrt_window_long)
            candidates_p_long = self._find_candidates_custom(glrt_p_long, threshold=6.0)

        # 7. 候选事件融合
        # P 为主信号（通道自适应 GLRT 阈值）
        ch_glrt_thr = self.ch_glrt_thresholds.get(ch, self.glrt_threshold)
        candidates_p = self._find_candidates_custom(glrt_p, ch_glrt_thr)

        # Q/RMS 辅助检测：阈值 8.0σ
        candidates_q = self._find_candidates_custom(glrt_q, threshold=8.0)
        candidates_rms = self._find_candidates_custom(glrt_rms, threshold=8.0)
        aux_candidates = candidates_q + candidates_rms

        # 合并候选：以 bin_index 去重，保留最高分
        all_candidates = {}
        for cand_bin, score in candidates_p + candidates_p_long + aux_candidates:
            if cand_bin not in all_candidates or abs(score) > abs(all_candidates[cand_bin]):
                all_candidates[cand_bin] = score
        candidates = sorted(all_candidates.items())

        # 8. 通道自适应功率阈值（已在上方计算）

        # 9. 精化与过滤
        events: List[DetectedEvent] = []
        for cand_bin, cand_score in candidates:
            event = self._refine_event(
                cand_bin, cand_score, feat, p_clean, ch,
                power_threshold=ch_threshold,
            )
            if event is not None:
                events.append(event)

        # 10. 合并过近事件
        events = self._merge_close(events)

        return events

    def detect_from_npz(
        self, npz_path: str, channels: Optional[List[int]] = None
    ) -> List[DetectedEvent]:
        """从 npz 文件加载并检测事件。"""
        z = np.load(npz_path)
        ts = z['timestamp']
        v_dict, i_dict = {}, {}
        for ch in range(1, NUM_CHANNELS + 1):
            key_v = f'MCB{ch}_V'
            key_i = f'MCB{ch}_I'
            if key_v in z and key_i in z:
                v_dict[ch] = z[key_v]
                i_dict[ch] = z[key_i]
        z.close()
        return self.detect(v_dict, i_dict, ts, channels)

    def detect_from_files(
        self,
        npz_paths: List[str],
        channels: Optional[List[int]] = None,
        verbose: bool = False,
    ) -> List[DetectedEvent]:
        """逐文件检测事件（流式冷启动模式）。"""
        all_events: List[DetectedEvent] = []
        for fi, fp in enumerate(npz_paths, 1):
            if verbose:
                t0_str = datetime.datetime.fromtimestamp(
                    float(np.load(fp, mmap_mode='r')['timestamp'][0])
                ).strftime('%H:%M:%S')
                print(f'  [{fi}/{len(npz_paths)}] {os.path.basename(fp)} ({t0_str}) ...')
            events = self.detect_from_npz(fp, channels)
            all_events.extend(events)
            if verbose:
                print(f'    检测到 {len(events)} 个事件')
        all_events.sort(key=lambda e: e.timestamp)

        # 后处理：周期性循环抑制（序列匹配 + 功率聚类）
        all_events = self._suppress_cycling(all_events)
        all_events = self._suppress_cycling_by_clustering(all_events)

        return all_events
    # ------------------------------------------------------------------

    def _extract_features(
        self, v: np.ndarray, i: np.ndarray, ts: np.ndarray
    ) -> Optional[BinFeatures]:
        """提取 0.1 s 分箱特征。

        每箱计算：
          P, Q   — 基波有功/无功功率 (S = 0.5·V1·conj(I1))
          RMS    — 电流 RMS
          Y1     — 基波复导纳 I1/V1
          i3/i5/i7 — 3/5/7 次谐波电流幅值
        """
        n = len(ts)
        m = n // self.bin_size
        if m < 5:
            return None

        # 截取完整箱并 reshape
        v = v[:m * self.bin_size].reshape(m, self.bin_size)
        i = i[:m * self.bin_size].reshape(m, self.bin_size)
        ts_bins = ts[:m * self.bin_size].reshape(m, self.bin_size).mean(axis=1)

        # 估计工频（用第一箱电压）
        f0_est = self._est_f0(v[0])

        # 参考信号
        nb = np.arange(self.bin_size)
        ref1 = np.exp(-2j * np.pi * f0_est * nb / self.fs)
        ref3 = np.exp(-2j * np.pi * 3 * f0_est * nb / self.fs)
        ref5 = np.exp(-2j * np.pi * 5 * f0_est * nb / self.fs)
        ref7 = np.exp(-2j * np.pi * 7 * f0_est * nb / self.fs)

        # 基波 DFT 系数（峰值相量）
        v1 = (v * ref1).sum(axis=1) * (2.0 / self.bin_size)
        i1 = (i * ref1).sum(axis=1) * (2.0 / self.bin_size)

        # 复功率 S = 0.5 · V1 · conj(I1)，P=Re(S)，Q=Im(S)
        s = 0.5 * v1 * np.conj(i1)
        p = s.real.copy()
        q = s.imag.copy()

        # RMS
        rms = np.sqrt((i ** 2).mean(axis=1))

        # 导纳 Y1 = I1 / V1
        v1_mag = np.abs(v1)
        v1_thr = np.median(v1_mag) * 0.3
        ok = v1_mag > v1_thr
        y = np.full(m, np.nan + 1j * np.nan)
        y[ok] = i1[ok] / v1[ok]
        if (~ok).any():
            iok = np.where(ok)[0]
            ibad = np.where(~ok)[0]
            if len(iok) > 1:
                y[ibad] = (
                    np.interp(ibad, iok, y[iok].real)
                    + 1j * np.interp(ibad, iok, y[iok].imag)
                )

        # 谐波电流幅值
        i3 = np.abs((i * ref3).sum(axis=1)) * (2.0 / self.bin_size)
        i5 = np.abs((i * ref5).sum(axis=1)) * (2.0 / self.bin_size)
        i7 = np.abs((i * ref7).sum(axis=1)) * (2.0 / self.bin_size)

        return BinFeatures(
            t=ts_bins, p=p, q=q, rms=rms,
            y_real=y.real, y_imag=y.imag,
            i3=i3, i5=i5, i7=i7,
        )

    def _est_f0(self, v: np.ndarray) -> float:
        """由电压谱峰估计工频。"""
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
        y0, y1, y2 = np.log(X[k - 1]), np.log(X[k]), np.log(X[k + 1])
        denom = y0 - 2 * y1 + y2
        if abs(denom) < 1e-12:
            return float(f[k])
        d = 0.5 * (y0 - y2) / denom
        return float(f[k] + d * (f[1] - f[0]))

    # ------------------------------------------------------------------
    # 信号处理
    # ------------------------------------------------------------------

    @staticmethod
    def _despike(x: np.ndarray, ratio: float = 3.0, add: float = 0.5) -> np.ndarray:
        """清理孤立尖峰（5 点中位数替换异常值）。"""
        pad = np.pad(x, 2, mode='edge')
        med = np.median(
            np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1
        )
        return np.where(np.abs(x - med) > np.abs(med) * ratio + add, med, x)

    @staticmethod
    def _rolling_median(x: np.ndarray, window: int) -> np.ndarray:
        """滑窗中位数（居中窗口）。"""
        s = pd.Series(x)
        return s.rolling(window, center=True, min_periods=1).median().values

    def _estimate_noise(self, p: np.ndarray) -> float:
        """全局噪声估计（基于 diff(P) 的 MAD）。

        diff(P) 消除电平跳变影响，其 MAD 反映纯噪声水平。
        σ = 1.4826 · median(|diff(P)|) / √2
        """
        dp = np.diff(p)
        if len(dp) < 10:
            return self._sigma_min
        mad = np.median(np.abs(dp - np.median(dp)))
        sigma = 1.4826 * mad / np.sqrt(2)
        return max(sigma, self._sigma_min)

    @staticmethod
    def _two_window_stat(z: np.ndarray, w1: int, w2: int) -> np.ndarray:
        """因果双窗 GLRT 统计量。

        pre = mean(z[i-w1-w2 : i-w2])
        post = mean(z[i-w2 : i])
        stat = (post - pre) / sqrt(1/w1 + 1/w2)

        输入 z 应已归一化（零均值、单位标准差）。
        """
        n = len(z)
        stat = np.zeros(n)
        if n <= w1 + w2:
            return stat
        c = np.concatenate([[0.0], np.cumsum(z)])
        idx = np.arange(w1 + w2, n)
        pre = (c[idx - w2] - c[idx - w1 - w2]) / w1
        post = (c[idx] - c[idx - w2]) / w2
        stat[idx] = (post - pre) / np.sqrt(1.0 / w1 + 1.0 / w2)
        return stat

    # ------------------------------------------------------------------
    # 事件检测与精化
    # ------------------------------------------------------------------

    def _find_candidates(
        self, glrt: np.ndarray
    ) -> List[Tuple[int, float]]:
        """从 GLRT 统计量中找到事件候选（使用默认阈值）。"""
        return self._find_candidates_custom(glrt, self.glrt_threshold)

    def _find_candidates_custom(
        self, glrt: np.ndarray, threshold: float
    ) -> List[Tuple[int, float]]:
        """从 GLRT 统计量中找到事件候选（自定义阈值）。

        加入不应期机制：检测到一个峰值后，跳过 2×GLRT 窗口长度
        再寻找下一个峰值，避免同一跳变产生多个候选。

        返回 [(bin_index, glrt_score), ...]
        """
        above = np.abs(glrt) > threshold
        refractory = 2 * self.glrt_window  # 不应期 (bin 数)
        candidates: List[Tuple[int, float]] = []
        n = len(above)
        i = 0
        while i < n:
            if above[i]:
                j = i
                while j < n and above[j]:
                    j += 1
                # 持续性检查
                if j - i >= self.persistence:
                    segment = np.abs(glrt[i:j])
                    peak_off = int(np.argmax(segment))
                    peak_idx = i + peak_off
                    candidates.append((peak_idx, float(glrt[peak_idx])))
                    # 不应期：跳过峰值后的 refractory 个 bin
                    i = peak_idx + refractory
                    continue
                i = j
            else:
                i += 1
        return candidates

    def _refine_event(
        self,
        peak_bin: int,
        peak_score: float,
        feat: BinFeatures,
        p_clean: np.ndarray,
        ch: int,
        power_threshold: Optional[float] = None,
    ) -> Optional[DetectedEvent]:
        """精化事件：提取稳态 ΔP，过滤小功率事件。

        Parameters
        ----------
        power_threshold : 可选，通道自适应功率阈值。
                         None 时使用全局默认值。
        """
        if power_threshold is None:
            power_threshold = self.power_threshold
        settle = self.settle_skip_bins
        steady = self.steady_bins

        pre_start = peak_bin - settle - steady
        pre_end = peak_bin - settle
        post_start = peak_bin + settle
        post_end = peak_bin + settle + steady

        # 边界检查
        if pre_start < 0 or post_end >= len(p_clean):
            # 尝试缩短窗口
            pre_start = max(0, peak_bin - settle - max(2, steady // 2))
            pre_end = max(1, peak_bin - settle)
            post_start = min(len(p_clean) - 1, peak_bin + settle)
            post_end = min(len(p_clean), peak_bin + settle + max(2, steady // 2))
            if pre_end <= pre_start or post_end <= post_start:
                return None

        pre_p = float(np.median(p_clean[pre_start:pre_end]))
        post_p = float(np.median(p_clean[post_start:post_end]))
        delta_p = post_p - pre_p

        # 功率阈值过滤
        if abs(delta_p) < self.power_threshold:
            return None

        event_type = 'on' if delta_p > 0 else 'off'

        pre_q = float(np.median(feat.q[pre_start:pre_end]))
        post_q = float(np.median(feat.q[post_start:post_end]))
        pre_rms = float(np.median(feat.rms[pre_start:pre_end]))
        post_rms = float(np.median(feat.rms[post_start:post_end]))

        return DetectedEvent(
            channel=ch,
            event_type=event_type,
            timestamp=float(feat.t[peak_bin]),
            bin_index=peak_bin,
            delta_p=delta_p,
            delta_q=post_q - pre_q,
            delta_rms=post_rms - pre_rms,
            pre_p=pre_p,
            post_p=post_p,
            pre_q=pre_q,
            post_q=post_q,
            pre_rms=pre_rms,
            post_rms=post_rms,
            glrt_score=peak_score,
            pre_bin_range=(pre_start, pre_end),
            post_bin_range=(post_start, post_end),
        )

    def _merge_close(self, events: List[DetectedEvent]) -> List[DetectedEvent]:
        """合并同通道、同类型、过近的事件。

        同通道同类型事件在 min_event_gap 内的，保留 |ΔP| 更大的。
        不同类型事件（on vs off）即使距离很近也保留，因为可能是快速投切。
        """
        if len(events) <= 1:
            return events
        # 按通道和 bin_index 排序
        events_sorted = sorted(events, key=lambda e: (e.channel, e.bin_index))
        merged: List[DetectedEvent] = []
        for e in events_sorted:
            if not merged:
                merged.append(e)
                continue
            last = merged[-1]
            same_ch = e.channel == last.channel
            close = (e.bin_index - last.bin_index) < self.min_event_gap_bins
            same_type = e.event_type == last.event_type
            if same_ch and close and same_type:
                if abs(e.delta_p) > abs(last.delta_p):
                    merged[-1] = e
            else:
                merged.append(e)
        # 恢复时间排序
        merged.sort(key=lambda e: e.timestamp)
        return merged

    def _suppress_cycling(
        self, events: List[DetectedEvent]
    ) -> List[DetectedEvent]:
        """抑制温控负载的周期性循环事件（基于 on-off 配对）。

        检测逻辑：
          1. 按通道分组，按时间排序
          2. 配对 on-off 事件（同通道、on 在 off 之前、间隔 < 180s）
          3. 如果连续 3+ 对配对具有相似的 |ΔP_on| 和 |ΔP_off|，
             则判定为循环序列
          4. 循环序列中保留第一个 on 和最后一个 off，中间事件全部抑制

        这种方法不会误杀真实的大功率投切事件（因为真实事件的 ΔP
        不会与循环序列相似），也不会漏检首次开启和最终关断。
        """
        if len(events) < self.cycling_min_repeats * 2:
            return events

        # 按通道分组
        by_ch: Dict[int, List[DetectedEvent]] = {}
        for e in events:
            by_ch.setdefault(e.channel, []).append(e)

        suppressed = set()
        for ch, ch_events in by_ch.items():
            ch_events.sort(key=lambda e: e.timestamp)

            # 配对 on-off
            pairs = []
            used_off = set()
            for i, e in enumerate(ch_events):
                if e.event_type != 'on':
                    continue
                # 找最近的后续 off
                for j in range(i + 1, len(ch_events)):
                    if j in used_off:
                        continue
                    if ch_events[j].event_type != 'off':
                        continue
                    interval = ch_events[j].timestamp - e.timestamp
                    if interval > self.cycling_max_interval_s:
                        break
                    if interval < 0.5:
                        continue
                    pairs.append((e, ch_events[j], interval))
                    used_off.add(j)
                    break

            if len(pairs) < self.cycling_min_repeats:
                continue

            # 扫描连续配对序列
            i = 0
            while i < len(pairs):
                group = [pairs[i]]
                j = i + 1
                while j < len(pairs):
                    prev_on, prev_off, prev_int = group[-1]
                    curr_on, curr_off, curr_int = pairs[j]

                    # 间隔检查
                    gap = curr_on.timestamp - prev_off.timestamp
                    if gap > self.cycling_max_interval_s:
                        break
                    if gap < 0:
                        # 重叠，跳过
                        j += 1
                        continue

                    # ΔP 相似性（on 和 off 都要相似）
                    dp_on_ref = abs(prev_on.delta_p)
                    dp_on_cur = abs(curr_on.delta_p)
                    dp_off_ref = abs(prev_off.delta_p)
                    dp_off_cur = abs(curr_off.delta_p)

                    if dp_on_ref < self.power_threshold or dp_off_ref < self.power_threshold:
                        break

                    # 与组内中位数比较
                    dp_ons = [abs(p[0].delta_p) for p in group]
                    dp_offs = [abs(p[1].delta_p) for p in group]
                    dp_on_med = float(np.median(dp_ons))
                    dp_off_med = float(np.median(dp_offs))

                    on_similar = abs(dp_on_cur - dp_on_med) / max(dp_on_med, 1e-9) <= self.cycling_dp_tol
                    off_similar = abs(dp_off_cur - dp_off_med) / max(dp_off_med, 1e-9) <= self.cycling_dp_tol

                    if on_similar and off_similar:
                        group.append(pairs[j])
                        j += 1
                    else:
                        break

                # 如果组长度 >= min_repeats，抑制中间事件，保留首 on 和末 off
                if len(group) >= self.cycling_min_repeats:
                    # 保留第一个 on 和最后一个 off
                    first_on = group[0][0]
                    last_off = group[-1][1]
                    for k, (on_e, off_e, _) in enumerate(group):
                        if k > 0:
                            suppressed.add(id(on_e))
                        if k < len(group) - 1:
                            suppressed.add(id(off_e))
                    i = j
                else:
                    i += 1

        return [e for e in events if id(e) not in suppressed]

    def _suppress_cycling_by_clustering(
        self, events: List[DetectedEvent]
    ) -> List[DetectedEvent]:
        """基于功率聚类的循环抑制。

        对同通道的所有 on-off 配对做 ΔP 聚类：
          1. 配对 on-off（间隔 < 180s）
          2. 对配对的 (|ΔP_on|, |ΔP_off|) 做层次聚类
          3. 如果某个聚类有 3+ 个配对，且这些配对在时间上重复出现，
             则判定为循环，全部抑制

        这是对 _suppress_cycling 的补充，处理 ΔP 不严格相似
        但反复出现的循环（如冰箱压缩机、烤箱温控叠加）。

        关键判据：如果同一 (|ΔP_on|, |ΔP_off|) 模式出现 3+ 次，
        且这些配对的总持续时间内有 2+ 个完整 on-off 周期，
        则认为是循环。
        """
        if len(events) < self.cycling_min_repeats * 2:
            return events

        # 按通道分组
        by_ch: Dict[int, List[DetectedEvent]] = {}
        for e in events:
            by_ch.setdefault(e.channel, []).append(e)

        suppressed = set()
        for ch, ch_events in by_ch.items():
            ch_events.sort(key=lambda e: e.timestamp)

            # 配对 on-off
            pairs = []
            used_off = set()
            for i, e in enumerate(ch_events):
                if e.event_type != 'on':
                    continue
                for j in range(i + 1, len(ch_events)):
                    if j in used_off:
                        continue
                    if ch_events[j].event_type != 'off':
                        continue
                    interval = ch_events[j].timestamp - e.timestamp
                    if interval > self.cycling_max_interval_s:
                        break
                    if interval < 0.5:
                        continue
                    pairs.append((e, ch_events[j]))
                    used_off.add(j)
                    break

            if len(pairs) < self.cycling_min_repeats:
                continue

            # 对配对做简单聚类：基于 |ΔP_on| 和 |ΔP_off|
            # 使用相对容差聚类（不需要预设簇数）
            dp_on_all = [abs(p[0].delta_p) for p in pairs]
            dp_off_all = [abs(p[1].delta_p) for p in pairs]

            # 贪心聚类：按 |ΔP_on| 排序，相近的归为一类
            order = np.argsort(dp_on_all)
            clusters = []
            current_cluster = [order[0]]
            for k in range(1, len(order)):
                idx = order[k]
                prev_idx = current_cluster[-1]
                # 相似性：|ΔP_on| 差 < 30%
                dp_on_ratio = abs(dp_on_all[idx] - dp_on_all[prev_idx]) / max(dp_on_all[prev_idx], 1e-9)
                if dp_on_ratio <= self.cycling_dp_tol:
                    current_cluster.append(idx)
                else:
                    clusters.append(current_cluster)
                    current_cluster = [idx]
            clusters.append(current_cluster)

            # 在每个 on 聚类内，进一步按 |ΔP_off| 细分
            final_clusters = []
            for cl in clusters:
                if len(cl) <= 1:
                    final_clusters.append(cl)
                    continue
                # 按 |ΔP_off| 排序细分
                cl_sorted = sorted(cl, key=lambda x: dp_off_all[x])
                sub = [cl_sorted[0]]
                for k in range(1, len(cl_sorted)):
                    idx = cl_sorted[k]
                    prev_idx = sub[-1]
                    dp_off_ratio = abs(dp_off_all[idx] - dp_off_all[prev_idx]) / max(dp_off_all[prev_idx], 1e-9)
                    if dp_off_ratio <= self.cycling_dp_tol:
                        sub.append(idx)
                    else:
                        final_clusters.append(sub)
                        sub = [idx]
                final_clusters.append(sub)

            # 对每个最终聚类，如果有 3+ 个配对，全部抑制
            for cl in final_clusters:
                if len(cl) >= self.cycling_min_repeats:
                    for idx in cl:
                        on_e, off_e = pairs[idx]
                        suppressed.add(id(on_e))
                        suppressed.add(id(off_e))

        return [e for e in events if id(e) not in suppressed]


# ── Ground Truth 解析 ─────────────────────────────────────

@dataclass
class GtEvent:
    """Ground truth 事件。"""
    channel: int
    device: str
    timestamp: float        # epoch seconds
    event_type: str         # 'on' or 'off'
    power: float            # 功率变化量 (W)，正=开，负=关


def parse_ground_truth(csv_path: str, date_str: str, fmt: str) -> List[GtEvent]:
    """解析 ground truth CSV，返回统一的 GtEvent 列表。

    Parameters
    ----------
    csv_path : CSV 文件路径
    date_str : 日期字符串，如 '2026-11-26'
    fmt : 'am_pm' 或 'scenario'
    """
    import re

    def time_to_epoch(t: str) -> Optional[float]:
        t = str(t).strip()
        if not t:
            return None
        # 完整日期时间
        m = re.match(r'\d{4}-\d{2}-\d{2} \d{1,2}:\d{2}:\d{2}', t)
        if m:
            dt = datetime.datetime.strptime(t[:19], '%Y-%m-%d %H:%M:%S')
            return dt.timestamp()
        # 仅时间
        m = re.match(r'\d{1,2}:\d{2}:\d{2}', t)
        if m:
            dt = datetime.datetime.strptime(f'{date_str} {t}', '%Y-%m-%d %H:%M:%S')
            return dt.timestamp()
        return None

    def parse_ch(ch_str: str) -> Optional[int]:
        m = re.search(r'CH(\d+)', str(ch_str))
        return int(m.group(1)) if m else None

    events: List[GtEvent] = []

    if fmt == 'am_pm':
        # AM/PM 格式: start_time, end_time, device, channel, power_est
        with open(csv_path, encoding='utf-8-sig') as f:
            import csv
            reader = csv.DictReader(f)
            for row in reader:
                ch = parse_ch(row.get('channel', ''))
                if ch is None:
                    continue
                device = row.get('device', '').strip()
                if not device:
                    continue
                power_str = row.get('power_est', '0')
                try:
                    power = float(power_str)
                except (ValueError, TypeError):
                    power = 0.0

                t_on = time_to_epoch(row.get('start_time', ''))
                t_off_str = row.get('end_time', '').strip()
                t_off = time_to_epoch(t_off_str) if t_off_str else None

                if t_on is not None:
                    events.append(GtEvent(ch, device, t_on, 'on', power))
                if t_off is not None:
                    events.append(GtEvent(ch, device, t_off, 'off', -power))

    elif fmt == 'scenario':
        # Scenario 格式: actual, ch, device, action, step_w, verdict
        with open(csv_path, encoding='utf-8-sig') as f:
            import csv
            reader = csv.DictReader(f)
            for row in reader:
                verdict = row.get('verdict', '').strip()
                if verdict in ('未投运', '未执行'):
                    continue
                actual = row.get('actual', '').strip()
                if not actual:
                    continue
                t = time_to_epoch(actual)
                if t is None:
                    continue
                ch = parse_ch(row.get('ch', ''))
                if ch is None:
                    continue
                device = row.get('device', '').strip()
                action = row.get('action', '').strip()
                step_w_str = row.get('step_w', '0')
                try:
                    step_w = float(step_w_str)
                except (ValueError, TypeError):
                    step_w = 0.0

                # 判断开/关
                is_open = any(k in action for k in ['开', '启动', '复开', '打开']) and '关' not in action
                is_close = '关' in action and '开' not in action
                # 提速不算独立事件
                if '提速' in action:
                    continue

                if is_open:
                    events.append(GtEvent(ch, device, t, 'on', abs(step_w)))
                elif is_close:
                    events.append(GtEvent(ch, device, t, 'off', -abs(step_w)))

    # 按时间排序
    events.sort(key=lambda e: e.timestamp)
    return events


def filter_gt_by_power(
    gt_events: List[GtEvent], min_power: float = 50.0
) -> List[GtEvent]:
    """过滤 ground truth 中功率低于阈值的事件。"""
    return [e for e in gt_events if abs(e.power) >= min_power]


# ── 评估 ──────────────────────────────────────────────────

def build_gt_windows(
    gt_events: List[GtEvent], min_power: float = 50.0
) -> Dict[int, List[Tuple[float, float, str]]]:
    """从 GT 事件构建时间窗口。

    配对同设备同通道的 on/off 事件，生成 (t_on, t_off, device) 窗口。
    未配对的 on 事件使用下一个同通道 off 事件或数据末尾作为 t_off。

    Returns
    -------
    {ch: [(t_on, t_off, device), ...]}
    """
    gt_filtered = filter_gt_by_power(gt_events, min_power)

    # 按通道分组
    by_ch: Dict[int, List[GtEvent]] = {}
    for e in gt_filtered:
        by_ch.setdefault(e.channel, []).append(e)

    windows: Dict[int, List[Tuple[float, float, str]]] = {}
    for ch, evts in by_ch.items():
        evts.sort(key=lambda e: e.timestamp)
        wins = []
        i = 0
        while i < len(evts):
            if evts[i].event_type == 'on':
                t_on = evts[i].timestamp
                device = evts[i].device
                # 找对应的 off
                t_off = None
                for j in range(i + 1, len(evts)):
                    if (evts[j].event_type == 'off'
                            and evts[j].device == device):
                        t_off = evts[j].timestamp
                        i = j + 1
                        break
                if t_off is None:
                    # 未找到配对 off，用后续 10 分钟或最后一个事件时间
                    if i + 1 < len(evts):
                        t_off = evts[i + 1].timestamp
                    else:
                        t_off = t_on + 600  # 默认 10 分钟
                    i += 1
                wins.append((t_on, t_off, device))
            else:
                i += 1
        windows[ch] = wins

    return windows


def evaluate_events(
    detected: List[DetectedEvent],
    gt: List[GtEvent],
    tol: float = 20.0,
    min_power: float = 50.0,
) -> dict:
    """评估事件检测性能。

    匹配口径（支持子事件分类）：
      TP   检测事件与同通道、同类型的 GT 事件时间差 <= tol
      FN   无匹配的 GT 事件
      FP   与任何同通道 GT 窗口都无重叠的检测事件（真正的误报）
      sub  在某 GT 窗口内但不匹配任何 GT 事件的检测事件
           （如烤箱温控循环、洗衣机间歇启停等子事件）
    """
    gt_filtered = filter_gt_by_power(gt, min_power)
    gt_windows = build_gt_windows(gt_filtered, min_power)

    # 按通道分组
    gt_by_ch: Dict[int, List[GtEvent]] = {}
    for e in gt_filtered:
        gt_by_ch.setdefault(e.channel, []).append(e)

    det_by_ch: Dict[int, List[DetectedEvent]] = {}
    for e in detected:
        det_by_ch.setdefault(e.channel, []).append(e)

    tp = 0
    fp = 0
    fn = 0
    sub = 0
    latencies = []
    missed = []
    false_positives = []
    sub_events = []

    for ch in range(1, NUM_CHANNELS + 1):
        gt_list = gt_by_ch.get(ch, [])
        det_list = det_by_ch.get(ch, [])
        wins = gt_windows.get(ch, [])
        used = set()

        # 1. TP 匹配
        for gi, g in enumerate(gt_list):
            best = None
            best_d = tol + 1
            for di, d in enumerate(det_list):
                if di in used:
                    continue
                if d.event_type != g.event_type:
                    continue
                d_time = abs(d.timestamp - g.timestamp)
                if d_time <= tol and d_time < best_d:
                    best = di
                    best_d = d_time
            if best is not None:
                used.add(best)
                tp += 1
                latencies.append(best_d)
            else:
                fn += 1
                missed.append(f'{g.device}(CH{ch},{g.event_type})')

        # 2. FP / sub 分类
        for di, d in enumerate(det_list):
            if di in used:
                continue
            # 检查是否在任何 GT 窗口内
            in_window = False
            for t_on, t_off, device in wins:
                # 扩展窗口边界（前后各 tol 秒）
                if t_on - tol <= d.timestamp <= t_off + tol:
                    in_window = True
                    break
            if in_window:
                sub += 1
                sub_events.append(
                    f'CH{ch},{d.event_type},ΔP={d.delta_p:.0f}W'
                )
            else:
                fp += 1
                false_positives.append(
                    f'CH{ch},{d.event_type},ΔP={d.delta_p:.0f}W'
                )

    n_gt = len(gt_filtered)
    recall = tp / max(n_gt, 1)
    precision = tp / max(tp + fp, 1)
    lat_arr = np.array(latencies) if latencies else np.array([])

    return {
        'tp': tp,
        'fn': fn,
        'fp': fp,
        'sub': sub,
        'n_gt': n_gt,
        'recall': recall,
        'precision': precision,
        'f1': 2 * recall * precision / max(recall + precision, 1e-9),
        'lat_mean': float(lat_arr.mean()) if len(lat_arr) else float('nan'),
        'lat_med': float(np.median(lat_arr)) if len(lat_arr) else float('nan'),
        'lat_max': float(lat_arr.max()) if len(lat_arr) else float('nan'),
        'missed': missed,
        'false_positives': false_positives,
        'sub_events': sub_events,
    }
