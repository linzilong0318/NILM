"""多负载事件检测器 V5（推倒重设计）。

两阶段架构：宽检测 + 验证过滤。

阶段1 — 宽检测（高召回）：
  多种检测方法并行，取并集，确保不漏检：
    A. 短窗差分：0.1s 分箱 P 的差分，检测快速阶跃
    B. 滑窗方差：滑窗内 P 的 std 超过基线噪声，检测渐变/波动
    C. 长窗中位数差：60s 前后中位数之差，检测缓慢爬升
    D. CUSUM：对 P 残差累积，检测持续小幅漂移
  自适应噪声估计：diff-MAD，逐通道独立
  最小功率变化：默认 4 等效瓦 (新数据口径, 未标定)

分箱特征逐 bin 去直流后计算基波复功率, 通过 power_scale 将 counts^2
换算为等效瓦; 事件时间在候选点 ±refine_radius_s 内按最大稳态 |ΔP| 回退.

阶段2 — 验证过滤（去伪存真）：
    A. 稳态持续性：事件后功率需保持 ≥1s（过滤短暂毛刺）
    B. 谐波变化检验：投切前后 3/5/7 次谐波电流变化量需超过噪声
    C. P-Q 联合检验：真实负载的 ΔP/ΔQ 在合理范围内
  不做循环抑制，全部输出
"""
from __future__ import annotations

import os
import glob
import datetime
from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple

import numpy as np
import pandas as pd

from .config import (
    FS, F0, BIN, BIN_S, NUM_CHANNELS, CH_NAMES,
)


# ── 数据结构 ──────────────────────────────────────────────

@dataclass
class BinFeatures:
    """0.1 s 分箱特征。"""
    t: np.ndarray
    p: np.ndarray
    q: np.ndarray
    rms: np.ndarray
    y_real: np.ndarray
    y_imag: np.ndarray
    i3: np.ndarray
    i5: np.ndarray
    i7: np.ndarray


@dataclass
class DetectedEvent:
    """检测到的投切事件。"""
    channel: int
    event_type: str          # 'on' or 'off'
    timestamp: float
    bin_index: int
    delta_p: float
    delta_q: float
    delta_rms: float
    pre_p: float
    post_p: float
    pre_q: float
    post_q: float
    pre_rms: float
    post_rms: float
    glrt_score: float = 0.0
    pre_bin_range: Tuple[int, int] = (0, 0)
    post_bin_range: Tuple[int, int] = (0, 0)
    detection_method: str = ''  # 'diff', 'variance', 'long', 'cusum'


# ── V5 事件检测器 ──────────────────────────────────────────

class MultiLoadEventDetector:
    """两阶段事件检测器。

    Parameters
    ----------
    fs : int
        采样率 (Hz)。
    f0 : float
        工频 (Hz)。
    bin_size : int
        分箱采样点数（720 = 0.1s @7200Hz）。
    min_power : float
        最小功率变化量 (等效瓦)，默认 4W。
    power_scale : float
        counts^2 -> 等效瓦 的换算系数，默认 1.0（不外标定时）。
    harm_gate_w : float
        低于该等效瓦的事件才做谐波验证，默认 30。
    zero_power_w : float
        前后稳态功率都低于该值时判为零功率伪事件，默认 2。
    refine_radius_s : float
        事件时间回退搜索半径 (s)，默认 2.0。
    min_rel_change : float
        相对功率变化门限，用于抑制高功率负载上的电压波动/温控抖动，
        默认 0.10（10%）；跨零功率的投切不受此限。
    max_gradual_s : float
        最大渐变时间窗 (s)，默认 60s。
    settle_s : float
        事件后跳过的过渡时间 (s)。
    steady_s : float
        稳态测量窗口长度 (s)。
    min_steady_hold_s : float
        验证阶段：事件后功率需保持稳态的最小时间 (s)。
    """

    def __init__(
        self,
        fs: int = FS,
        f0: float = F0,
        bin_size: int = BIN,
        min_power: float = 4.0,
        power_scale: float = 1.0,
        harm_gate_w: float = 30.0,
        zero_power_w: float = 2.0,
        refine_radius_s: float = 2.0,
        min_rel_change: float = 0.10,
        small_bg_w: float = 50.0,
        max_gradual_s: float = 60.0,
        settle_s: float = 1.0,
        steady_s: float = 2.0,
        min_steady_hold_s: float = 1.0,
    ):
        self.fs = fs
        self.f0 = f0
        self.bin_size = bin_size
        self.min_power = min_power
        self.power_scale = float(power_scale)
        self.harm_gate_w = float(harm_gate_w)
        self.zero_power_w = float(zero_power_w)
        self.max_gradual_bins = int(max_gradual_s * fs / bin_size)
        self.settle_bins = max(1, int(settle_s * fs / bin_size))
        self.steady_bins = max(2, int(steady_s * fs / bin_size))
        self.min_steady_hold_bins = max(1, int(min_steady_hold_s * fs / bin_size))
        self.refine_bins = max(1, int(round(refine_radius_s * fs / bin_size)))
        self.min_rel_change = float(min_rel_change)
        self.small_bg_w = float(small_bg_w)
        self.baseline_bins = max(30, int(30.0 * fs / bin_size))  # 30s 基线窗
        self._sigma_min = 0.5  # 最小噪声 (W)

        # 检测参数
        self.short_window = 5       # 短窗差分: 0.5s
        self.diff_refractory = 3    # 差分检测不应期 (bin, 0.3s)
        self.var_window = 10        # 滑窗方差: 1.0s
        self.cusum_k = 0.3          # CUSUM 允许漂移
        self.cusum_h = 8.0          # CUSUM 触发阈值
        self.cusum_stride = 10      # CUSUM 降采样步长 (bin)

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
        """检测所有通道的事件。"""
        if channels is None:
            channels = sorted(v_dict.keys())

        all_events: List[DetectedEvent] = []
        for ch in channels:
            if ch not in v_dict or ch not in i_dict:
                continue
            events = self.detect_channel(v_dict[ch], i_dict[ch], ts, ch)
            all_events.extend(events)

        all_events.sort(key=lambda e: e.timestamp)
        return all_events

    def detect_channel(
        self,
        v: np.ndarray,
        i: np.ndarray,
        ts: np.ndarray,
        ch: int,
    ) -> List[DetectedEvent]:
        """检测单通道事件：特征提取 + 阶段1宽检测 + 阶段2验证。"""
        feat = self._extract_features(v, i, ts)
        return self.detect_features(feat, ch)

    def detect_features(
        self,
        feat: Optional[BinFeatures],
        ch: int,
    ) -> List[DetectedEvent]:
        """基于已有分箱特征检测单通道事件 (流式场景复用增量特征时使用)."""
        if feat is None or len(feat.t) < self.settle_bins + self.steady_bins + 20:
            return []

        p = self._despike(feat.p)
        q = self._despike(feat.q)
        rms = self._despike(feat.rms)

        # ── 噪声估计 ──
        sigma_p = self._estimate_noise(p)
        sigma_q = self._estimate_noise(q)

        # ── 阶段1: 宽检测 ──
        candidates = self._stage1_detect(p, feat, sigma_p)

        # ── 阶段2: 验证 + 精化 ──
        events: List[DetectedEvent] = []
        for cand_bin, score, method in candidates:
            event = self._stage2_validate(
                cand_bin, score, method, feat, p, q, rms, ch
            )
            if event is not None:
                events.append(event)

        # 合并过近事件（同通道同类型 < 2s WBF 融合）
        events = self._merge_close(events, min_gap_bins=20)  # 2.0s WBF 融合窗口

        # 简单状态门限: 抑制高功率负载稳态内的电压波动/温控抖动
        events = self._state_gate(events)

        return events

    def detect_from_npz(
        self, npz_path: str, channels: Optional[List[int]] = None
    ) -> List[DetectedEvent]:
        """从 npz 文件加载并检测。"""
        z = np.load(npz_path)
        ts = z['timestamp']
        v_dict, i_dict = {}, {}
        for ch in range(1, NUM_CHANNELS + 1):
            kv, ki = f'MCB{ch}_V', f'MCB{ch}_I'
            if kv in z and ki in z:
                v_dict[ch] = z[kv]
                i_dict[ch] = z[ki]
        z.close()
        return self.detect(v_dict, i_dict, ts, channels)

    def detect_from_files(
        self,
        npz_paths: List[str],
        channels: Optional[List[int]] = None,
        verbose: bool = False,
    ) -> List[DetectedEvent]:
        """逐文件检测（流式冷启动）。"""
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
        return all_events

    def detect_from_new_npz(
        self, npz_path: str, channel: int = 1
    ) -> List[DetectedEvent]:
        """从新采集数据 npz (timestamp_ms/Ub/Ib/LoadStatus) 检测单支线事件."""
        with np.load(npz_path) as z:
            ts = np.asarray(z['timestamp_ms'], dtype=np.float64) / 1000.0
            v = np.asarray(z['Ub'], dtype=np.float64)
            i = np.asarray(z['Ib'], dtype=np.float64)
        return self.detect({channel: v}, {channel: i}, ts, [channel])

    def detect_from_new_files(
        self,
        npz_paths: List[str],
        channel: int = 1,
        verbose: bool = False,
    ) -> List[DetectedEvent]:
        """逐文件检测新采集数据（单支线流式冷启动）。"""
        all_events: List[DetectedEvent] = []
        for fi, fp in enumerate(npz_paths, 1):
            events = self.detect_from_new_npz(fp, channel)
            all_events.extend(events)
            if verbose:
                print(f'  [{fi}/{len(npz_paths)}] {os.path.basename(fp)} '
                      f'-> {len(events)} 事件')
        all_events.sort(key=lambda e: e.timestamp)
        return all_events

    # ------------------------------------------------------------------
    # 阶段1: 宽检测
    # ------------------------------------------------------------------

    def _stage1_detect(
        self, p: np.ndarray, feat: BinFeatures, sigma: float
    ) -> List[Tuple[int, float, str]]:
        """阶段1：多方法宽检测，返回候选 [(bin_index, score, method)]。

        四种检测方法并行，取并集：
          A. 短窗差分：相邻 0.5s 窗的 P 中位数差
          B. 滑窗方差：滑窗内 P 的 std 超过基线噪声
          C. 长窗中位数差：60s 前后中位数差（渐变检测）
          D. CUSUM：对 P 残差累积
        """
        n = len(p)
        candidates: Dict[int, Tuple[float, str]] = {}  # bin -> (score, method)

        sigma_eff = max(sigma, self._sigma_min)
        # 自适应检测阈值：噪声的 3 倍或 min_power，取较大值
        diff_thr = max(sigma_eff * 3, self.min_power)

        # ── A. 短窗差分（带不应期）──
        w = self.short_window
        refractory = 0  # 不应期计数器
        for k in range(w * 2, n):
            if refractory > 0:
                refractory -= 1
                continue
            pre_med = float(np.median(p[k - w * 2:k - w]))
            post_med = float(np.median(p[k - w:k]))
            dp = post_med - pre_med
            if abs(dp) >= diff_thr:
                if k not in candidates or abs(dp) > abs(candidates[k][0]):
                    candidates[k] = (dp, 'diff')
                refractory = self.diff_refractory  # 触发后进入不应期

        # ── B. 滑窗方差（禁用：在洗衣机等波动段产生过多噪声候选）──
        # vw = self.var_window
        # ...（保留代码但不执行）

        # ── C. 长窗中位数差（渐变检测）──
        lw = min(self.max_gradual_bins, n // 3)
        if lw > 10:
            step = max(5, lw // 6)  # 每 10% 窗长扫描一次
            for k in range(lw * 2, n, step):
                pre_med = float(np.median(p[k - lw * 2:k - lw]))
                post_med = float(np.median(p[k - lw:k]))
                dp = post_med - pre_med
                if abs(dp) >= self.min_power:
                    # 在扫描区间内找精确变化点（最大差分点）
                    seg = p[k - lw:k]
                    inner_diff = np.abs(np.diff(seg))
                    peak_off = int(np.argmax(inner_diff))
                    idx = k - lw + 1 + peak_off
                    if idx not in candidates or abs(dp) > abs(candidates.get(idx, (0, ''))[0]):
                        candidates[idx] = (dp, 'long')

        # ── D. CUSUM ──
        cusum_candidates = self._cusum_detect(p, sigma_eff)
        for idx, score in cusum_candidates:
            if idx not in candidates or abs(score) > abs(candidates.get(idx, (0, ''))[0]):
                candidates[idx] = (score, 'cusum')

        return [(k, v[0], v[1]) for k, v in sorted(candidates.items())]

    def _cusum_detect(
        self, p: np.ndarray, sigma: float
    ) -> List[Tuple[int, float]]:
        """CUSUM 变化点检测。

        对 P 序列做去基线后 CUSUM 累积，检测持续漂移。
        降采样后做 CUSUM 避免自相关问题。
        """
        n = len(p)
        if n < self.cusum_stride * 10:
            return []

        # 降采样
        stride = self.cusum_stride
        m = n // stride
        p_ds = p[:m * stride].reshape(m, stride).mean(axis=1)

        # 去基线（滑窗中位数）
        from pandas import Series
        baseline = Series(p_ds).rolling(
            max(5, self.baseline_bins // stride),
            center=True, min_periods=1
        ).median().values
        z = (p_ds - baseline) / max(sigma, self._sigma_min)

        # CUSUM 双侧
        k = self.cusum_k
        h = self.cusum_h
        gp = 0.0
        gn = 0.0
        results = []
        for i in range(m):
            gp = max(0.0, gp + z[i] - k)
            gn = max(0.0, gn - z[i] - k)
            if gp > h:
                # 过滤零功率段的 CUSUM 漂移: 局部功率极差不足 min_power 则忽略
                if self._local_range(p_ds, i) >= self.min_power:
                    results.append((i * stride, float(gp)))
                gp = 0.0
            elif gn > h:
                if self._local_range(p_ds, i) >= self.min_power:
                    results.append((i * stride, float(-gn)))
                gn = 0.0

        return results

    # ------------------------------------------------------------------
    # 阶段2: 验证 + 精化
    # ------------------------------------------------------------------

    def _stage2_validate(
        self,
        cand_bin: int,
        cand_score: float,
        method: str,
        feat: BinFeatures,
        p: np.ndarray,
        q: np.ndarray,
        rms: np.ndarray,
        ch: int,
    ) -> Optional[DetectedEvent]:
        """阶段2：验证候选事件是否真实。

        三重验证：
          A. 稳态持续性：事件后功率保持稳态 ≥1s
          B. 谐波变化检验：投切前后谐波电流变化 > 噪声
          C. ΔP ≥ min_power (默认 4 等效瓦)
        """
        settle = self.settle_bins
        steady = self.steady_bins

        # ── 事件时间回退: 候选点 ±refine_bins 内取最大稳态 |ΔP| 的跳变沿 ──
        cand_bin = self._refine_step_bin(p, cand_bin)

        # 稳态窗范围
        pre_s = cand_bin - settle - steady
        pre_e = cand_bin - settle
        post_s = cand_bin + settle
        post_e = cand_bin + settle + steady

        # 边界检查
        if pre_s < 0 or post_e >= len(p):
            # 尝试缩短窗口
            pre_s = max(0, cand_bin - settle - max(2, steady // 2))
            pre_e = max(1, cand_bin - settle)
            post_s = max(0, cand_bin + settle)
            post_e = min(len(p), cand_bin + settle + max(2, steady // 2))
            if pre_e <= pre_s or post_e <= post_s:
                return None

        pre_p = float(np.median(p[pre_s:pre_e]))
        post_p = float(np.median(p[post_s:post_e]))
        delta_p = post_p - pre_p

        # ── 验证A0: 跳变沿两侧近端一致性 ──
        # 稳态窗可能跨过邻近的另一次投切, 导致中位数被污染 (典型为 CUSUM
        # 延迟候选或缓慢漂移候选). 要求紧邻跳变沿的 0.5s 电平与稳态窗一致.
        near = max(3, self.short_window)
        pre_ns = max(0, cand_bin - settle - near)
        pre_ne = max(1, cand_bin - settle)
        post_ns = min(len(p) - 1, cand_bin + settle)
        post_ne = min(len(p), cand_bin + settle + near)
        tol = max(self.min_power, 0.6 * abs(delta_p))
        if pre_ne > pre_ns:
            pre_near = float(np.median(p[pre_ns:pre_ne]))
            if abs(pre_near - pre_p) > tol:
                return None
        if post_ne > post_ns:
            post_near = float(np.median(p[post_ns:post_ne]))
            if abs(post_near - post_p) > tol:
                return None

        # 稳态窗内部若还包含另一次大幅跳变, 中位数同样不可信
        step_tol = 0.5 * abs(delta_p)
        for ws, we in ((pre_s, pre_e), (post_s, post_e)):
            if we - ws >= 6:
                mid = (ws + we) // 2
                jump = abs(float(np.median(p[ws:mid]) - np.median(p[mid:we])))
                if jump > step_tol:
                    return None

        # ── 验证C: 功率阈值 ──
        if abs(delta_p) < self.min_power:
            return None

        # ── 验证C2: 零功率伪事件 ──
        # 前后稳态都接近零功率, 说明是空载噪声而非真实投切
        if abs(pre_p) < self.zero_power_w and abs(post_p) < self.zero_power_w:
            return None

        # ── 验证A: 稳态持续性（宽松）──
        # 事件后紧邻的保持段功率不应大幅回弹; 旧实现从 post_e 之后才开始
        # 检查, 遇到"关灯后很快又开"的循环会误判为毛刺.
        hold_s = min(len(p), post_s)
        hold_e = min(len(p), post_s + self.min_steady_hold_bins)
        if hold_e > hold_s:
            hold_med = float(np.median(p[hold_s:hold_e]))
            if abs(hold_med - post_p) > abs(delta_p) * 0.8 and \
               abs(hold_med - pre_p) < abs(delta_p) * 0.3:
                return None

        # ── 验证B: 谐波变化检验（仅过滤极小功率的噪声）──
        # 仅对 ΔP < harm_gate_w 的事件要求谐波变化（过滤纯噪声毛刺）
        # 门限以上的事件即使谐波变化小也保留（可能是阻性负载）
        if abs(delta_p) < self.harm_gate_w:
            harm_pre = np.array([
                float(np.median(feat.i3[pre_s:pre_e])),
                float(np.median(feat.i5[pre_s:pre_e])),
                float(np.median(feat.i7[pre_s:pre_e])),
            ])
            harm_post = np.array([
                float(np.median(feat.i3[post_s:post_e])),
                float(np.median(feat.i5[post_s:post_e])),
                float(np.median(feat.i7[post_s:post_e])),
            ])
            harm_delta = np.abs(harm_post - harm_pre)
            harm_noise = np.array([
                self._estimate_noise(feat.i3),
                self._estimate_noise(feat.i5),
                self._estimate_noise(feat.i7),
            ])
            # 极小功率事件必须有谐波变化
            if not np.any(harm_delta > harm_noise * 2):
                return None

        # ── 构建事件 ──
        event_type = 'on' if delta_p > 0 else 'off'
        pre_q = float(np.median(q[pre_s:pre_e]))
        post_q = float(np.median(q[post_s:post_e]))
        pre_rms = float(np.median(rms[pre_s:pre_e]))
        post_rms = float(np.median(rms[post_s:post_e]))

        return DetectedEvent(
            channel=ch,
            event_type=event_type,
            timestamp=float(feat.t[cand_bin]),
            bin_index=cand_bin,
            delta_p=delta_p,
            delta_q=post_q - pre_q,
            delta_rms=post_rms - pre_rms,
            pre_p=pre_p,
            post_p=post_p,
            pre_q=pre_q,
            post_q=post_q,
            pre_rms=pre_rms,
            post_rms=post_rms,
            glrt_score=cand_score,
            pre_bin_range=(pre_s, pre_e),
            post_bin_range=(post_s, post_e),
            detection_method=method,
        )

    # ------------------------------------------------------------------
    # 信号处理工具
    # ------------------------------------------------------------------

    def _refine_step_bin(self, p: np.ndarray, cand_bin: int) -> int:
        """在候选点 ±refine_bins 内用 0.5s 中位数跳变分定位真实跳变沿.

        与稳态窗不同, 这里允许贴近文件首尾 (短窗), 避免首个/最后一个事件
        因不足 settle+steady 而被钉在候选点上造成 1~2s 时间偏差.
        """
        n = len(p)
        w = max(2, self.short_window)
        lo = max(w, cand_bin - self.refine_bins)
        hi = min(n - w, cand_bin + self.refine_bins + 1)
        if hi <= lo:
            return cand_bin
        best_k, best_score = cand_bin, -1.0
        for k in range(lo, hi):
            pre = float(np.median(p[k - w:k]))
            post = float(np.median(p[k:k + w]))
            score = abs(post - pre)
            if score > best_score:
                best_score, best_k = score, k
        return best_k

    @staticmethod
    def _local_range(x: np.ndarray, i: int, half: int = 10) -> float:
        """局部极差."""
        lo, hi = max(0, i - half), min(len(x), i + half + 1)
        if hi - lo < 2:
            return 0.0
        return float(np.max(x[lo:hi]) - np.min(x[lo:hi]))

    def _state_gate(self, events: List[DetectedEvent]) -> List[DetectedEvent]:
        """简单状态门限: 只保留"投切"或显著档位变化.

        零功率 <-> 带载 的跨零投切直接保留 (保证 4W 小负载可检);
        背景 <= small_bg_w 时按绝对阈值 4W 保留, 保证小背景下的 4W 负载;
        背景 > small_bg_w 时要求相对变化 >= min_rel_change, 以抑制高功率
        负载上的电压波动、温控抖动等非负荷投切.

        背景取事件前功率 (on) 或事件后功率 (off), 即投切后仍在线部分的
        功率; 相对门限对应最小可检测 max(4W, min_rel_change * 背景).
        """
        if self.min_rel_change <= 0:
            return events
        kept: List[DetectedEvent] = []
        for e in events:
            bg = abs(e.pre_p) if e.event_type == 'on' else abs(e.post_p)
            zero_cross = (abs(e.pre_p) < self.zero_power_w or
                          abs(e.post_p) < self.zero_power_w)
            if (zero_cross or bg <= self.small_bg_w or
                    abs(e.delta_p) / max(bg, 1.0) >= self.min_rel_change):
                kept.append(e)
        return kept

    @staticmethod
    def _despike(x: np.ndarray, ratio: float = 4.0, add: float = 0.5) -> np.ndarray:
        """清理孤立尖峰。"""
        pad = np.pad(x, 2, mode='edge')
        med = np.median(
            np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1
        )
        return np.where(np.abs(x - med) > np.abs(med) * ratio + add, med, x)

    @staticmethod
    def _estimate_noise(p: np.ndarray) -> float:
        """全局噪声估计（diff-MAD）。"""
        dp = np.diff(p)
        if len(dp) < 10:
            return 1.0
        mad = np.median(np.abs(dp - np.median(dp)))
        sigma = 1.4826 * mad / np.sqrt(2)
        return max(sigma, 0.5)

    def _merge_close(
        self, events: List[DetectedEvent], min_gap_bins: int = 5
    ) -> List[DetectedEvent]:
        """合并同通道同类型过近事件（WBF 加权框融合）。

        对同通道、同类型、时间间距 < merge_window 的事件组：
          1. 按时间排序，滑动窗口分组
          2. 对每组用 |ΔP| 作为置信度权重，加权融合：
             - timestamp = Σ(w_i * t_i) / Σw_i
             - delta_p   = Σ(w_i * ΔP_i) / Σw_i  （符号一致时加权平均）
             - bin_index 取加权平均后四舍五入
             - pre_p / post_p 等取组内 |ΔP| 最大事件（最可信）
          3. 若组内 ΔP 符号不一致（on/off 混杂），取 |ΔP| 最大者

        merge_window 默认 10 bin (1s)，覆盖同一跳变被多种方法检出的情况。
        """
        if len(events) <= 1:
            return events

        merge_window = min_gap_bins  # WBF 融合窗口 (bin 数)

        # 按通道和时间排序
        events_sorted = sorted(events, key=lambda e: (e.channel, e.bin_index))

        merged: List[DetectedEvent] = []

        for e in events_sorted:
            if not merged:
                merged.append(e)
                continue

            last = merged[-1]
            same_ch = e.channel == last.channel
            close = (e.bin_index - last.bin_index) < merge_window

            if same_ch and close and last.event_type == e.event_type:
                # 同通道、同类型、时间接近：WBF 融合
                # 回溯同通道同类型的连续组
                group = [last]
                gi = len(merged) - 1
                while gi > 0:
                    prev = merged[gi - 1]
                    if (prev.channel == e.channel and
                        prev.event_type == e.event_type and
                        (merged[gi].bin_index - prev.bin_index) < merge_window):
                        group.insert(0, prev)
                        gi -= 1
                    else:
                        break
                # 加入当前事件
                group.append(e)
                fused = self._wbf_fuse(group)
                merged = merged[:gi] + [fused]
            else:
                merged.append(e)

        merged.sort(key=lambda e: e.timestamp)
        return merged

    @staticmethod
    def _wbf_fuse(group: List[DetectedEvent]) -> DetectedEvent:
        """WBF 加权框融合：将一组同通道同类型事件融合为一个。

        权重 = |ΔP|（功率变化越大越可信）。
        """
        if len(group) == 1:
            return group[0]

        # 权重
        weights = np.array([abs(e.delta_p) for e in group])
        w_sum = weights.sum()
        if w_sum < 1e-9:
            # 退化为取第一个
            return group[0]

        # 加权平均 timestamp 和 bin_index
        ts_fused = sum(w * e.timestamp for w, e in zip(weights, group)) / w_sum
        bin_fused = int(round(sum(w * e.bin_index for w, e in zip(weights, group)) / w_sum))
        dp_fused = sum(w * e.delta_p for w, e in zip(weights, group)) / w_sum
        dq_fused = sum(w * e.delta_q for w, e in zip(weights, group)) / w_sum
        drms_fused = sum(w * e.delta_rms for w, e in zip(weights, group)) / w_sum
        score_fused = sum(w * e.glrt_score for w, e in zip(weights, group)) / w_sum

        # pre/post 稳态值取组内 |ΔP| 最大事件（最可信的参考点）
        best = max(group, key=lambda e: abs(e.delta_p))

        return DetectedEvent(
            channel=best.channel,
            event_type=best.event_type,
            timestamp=ts_fused,
            bin_index=bin_fused,
            delta_p=dp_fused,
            delta_q=dq_fused,
            delta_rms=drms_fused,
            pre_p=best.pre_p,
            post_p=best.post_p,
            pre_q=best.pre_q,
            post_q=best.post_q,
            pre_rms=best.pre_rms,
            post_rms=best.post_rms,
            glrt_score=score_fused,
            pre_bin_range=best.pre_bin_range,
            post_bin_range=best.post_bin_range,
            detection_method=','.join(sorted(set(e.detection_method for e in group))),
        )

    # ------------------------------------------------------------------
    # 特征提取
    # ------------------------------------------------------------------

    def _extract_features(
        self, v: np.ndarray, i: np.ndarray, ts: np.ndarray
    ) -> Optional[BinFeatures]:
        """提取 0.1s 分箱特征。"""
        n = len(ts)
        m = n // self.bin_size
        if m < 5:
            return None

        v = v[:m * self.bin_size].reshape(m, self.bin_size).astype(np.float64)
        i = i[:m * self.bin_size].reshape(m, self.bin_size).astype(np.float64)
        ts_bins = ts[:m * self.bin_size].reshape(m, self.bin_size).mean(axis=1)

        # 逐 bin 去直流: Ub/Ib 含大偏置, 不扣除会使 RMS 与功率不可用
        v = v - v.mean(axis=1, keepdims=True)
        i = i - i.mean(axis=1, keepdims=True)

        f0_est = self._est_f0(v[0])
        nb = np.arange(self.bin_size)
        ref1 = np.exp(-2j * np.pi * f0_est * nb / self.fs)
        ref3 = np.exp(-2j * np.pi * 3 * f0_est * nb / self.fs)
        ref5 = np.exp(-2j * np.pi * 5 * f0_est * nb / self.fs)
        ref7 = np.exp(-2j * np.pi * 7 * f0_est * nb / self.fs)

        v1 = (v * ref1).sum(axis=1) * (2.0 / self.bin_size)
        i1 = (i * ref1).sum(axis=1) * (2.0 / self.bin_size)
        s = 0.5 * v1 * np.conj(i1) * self.power_scale
        p = s.real.copy()
        q = s.imag.copy()
        rms = np.sqrt((i ** 2).mean(axis=1))

        v1_mag = np.abs(v1)
        ok = v1_mag > np.median(v1_mag) * 0.3
        y = np.full(m, np.nan + 1j * np.nan)
        y[ok] = i1[ok] / v1[ok]
        if (~ok).any():
            iok, ibad = np.where(ok)[0], np.where(~ok)[0]
            if len(iok) > 1:
                y[ibad] = (np.interp(ibad, iok, y[iok].real) +
                           1j * np.interp(ibad, iok, y[iok].imag))

        i3 = np.abs((i * ref3).sum(axis=1)) * (2.0 / self.bin_size)
        i5 = np.abs((i * ref5).sum(axis=1)) * (2.0 / self.bin_size)
        i7 = np.abs((i * ref7).sum(axis=1)) * (2.0 / self.bin_size)

        return BinFeatures(
            t=ts_bins, p=p, q=q, rms=rms,
            y_real=y.real, y_imag=y.imag, i3=i3, i5=i5, i7=i7,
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
        try:
            y0, y1, y2 = np.log(X[k - 1]), np.log(X[k]), np.log(X[k + 1])
            denom = y0 - 2 * y1 + y2
            if abs(denom) < 1e-12:
                return float(f[k])
            d = 0.5 * (y0 - y2) / denom
            return float(f[k] + d * (f[1] - f[0]))
        except Exception:
            return float(f[k])


# ── Ground Truth 解析（与之前相同，保持兼容） ─────────────

@dataclass
class GtEvent:
    """Ground truth 事件。"""
    channel: int
    device: str
    timestamp: float
    event_type: str
    power: float


def parse_ground_truth(csv_path: str, date_str: str, fmt: str) -> List[GtEvent]:
    """解析 ground truth CSV。"""
    import re

    def time_to_epoch(t: str) -> Optional[float]:
        t = str(t).strip()
        if not t:
            return None
        m = re.match(r'\d{4}-\d{2}-\d{2} \d{1,2}:\d{2}:\d{2}', t)
        if m:
            return datetime.datetime.strptime(t[:19], '%Y-%m-%d %H:%M:%S').timestamp()
        m = re.match(r'\d{1,2}:\d{2}:\d{2}', t)
        if m:
            return datetime.datetime.strptime(f'{date_str} {t}', '%Y-%m-%d %H:%M:%S').timestamp()
        return None

    def parse_ch(ch_str: str) -> Optional[int]:
        m = re.search(r'CH(\d+)', str(ch_str))
        return int(m.group(1)) if m else None

    events: List[GtEvent] = []
    import csv

    if fmt == 'am_pm':
        with open(csv_path, encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            for row in reader:
                ch = parse_ch(row.get('channel', ''))
                if ch is None:
                    continue
                device = row.get('device', '').strip()
                if not device:
                    continue
                try:
                    power = float(row.get('power_est', '0'))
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
        with open(csv_path, encoding='utf-8-sig') as f:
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
                try:
                    step_w = float(row.get('step_w', '0'))
                except (ValueError, TypeError):
                    step_w = 0.0
                is_open = any(k in action for k in ['开', '启动', '复开', '打开']) and '关' not in action
                is_close = '关' in action and '开' not in action
                if '提速' in action:
                    continue
                if is_open:
                    events.append(GtEvent(ch, device, t, 'on', abs(step_w)))
                elif is_close:
                    events.append(GtEvent(ch, device, t, 'off', -abs(step_w)))

    events.sort(key=lambda e: e.timestamp)
    return events


def filter_gt_by_power(
    gt_events: List[GtEvent], min_power: float = 20.0
) -> List[GtEvent]:
    """过滤 ground truth 中功率低于阈值的事件。"""
    return [e for e in gt_events if abs(e.power) >= min_power]


# ── 评估 ──────────────────────────────────────────────────

def build_gt_windows(
    gt_events: List[GtEvent], min_power: float = 20.0
) -> Dict[int, List[Tuple[float, float, str]]]:
    """从 GT 事件构建时间窗口。"""
    gt_filtered = filter_gt_by_power(gt_events, min_power)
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
                t_off = None
                for j in range(i + 1, len(evts)):
                    if (evts[j].event_type == 'off' and evts[j].device == device):
                        t_off = evts[j].timestamp
                        i = j + 1
                        break
                if t_off is None:
                    t_off = t_on + 600 if i + 1 < len(evts) else evts[i + 1].timestamp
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
    min_power: float = 20.0,
) -> dict:
    """评估事件检测性能。"""
    from collections import defaultdict
    gt_filtered = filter_gt_by_power(gt, min_power)
    gt_windows = build_gt_windows(gt_filtered, min_power)
    gt_by_ch: Dict[int, List[GtEvent]] = defaultdict(list)
    for e in gt_filtered:
        gt_by_ch[e.channel].append(e)
    det_by_ch: Dict[int, List[DetectedEvent]] = defaultdict(list)
    for e in detected:
        det_by_ch[e.channel].append(e)

    tp = fp = fn = sub = 0
    latencies = []
    missed = []
    false_positives = []
    sub_events = []

    for ch in range(1, NUM_CHANNELS + 1):
        gt_list = gt_by_ch.get(ch, [])
        det_list = det_by_ch.get(ch, [])
        wins = gt_windows.get(ch, [])
        used = set()

        for g in gt_list:
            best = None
            best_d = tol + 1
            for di, d in enumerate(det_list):
                if di in used or d.event_type != g.event_type:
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

        for di, d in enumerate(det_list):
            if di in used:
                continue
            in_window = any(
                t_on - tol <= d.timestamp <= t_off + tol
                for t_on, t_off, _ in wins
            )
            if in_window:
                sub += 1
                sub_events.append(f'CH{ch},{d.event_type},ΔP={d.delta_p:.0f}W')
            else:
                fp += 1
                false_positives.append(f'CH{ch},{d.event_type},ΔP={d.delta_p:.0f}W')

    n_gt = len(gt_filtered)
    recall = tp / max(n_gt, 1)
    precision = tp / max(tp + fp, 1)
    lat_arr = np.array(latencies) if latencies else np.array([])

    return {
        'tp': tp, 'fn': fn, 'fp': fp, 'sub': sub, 'n_gt': n_gt,
        'recall': recall, 'precision': precision,
        'f1': 2 * recall * precision / max(recall + precision, 1e-9),
        'lat_mean': float(lat_arr.mean()) if len(lat_arr) else float('nan'),
        'lat_med': float(np.median(lat_arr)) if len(lat_arr) else float('nan'),
        'lat_max': float(lat_arr.max()) if len(lat_arr) else float('nan'),
        'missed': missed,
        'false_positives': false_positives,
        'sub_events': sub_events,
    }
