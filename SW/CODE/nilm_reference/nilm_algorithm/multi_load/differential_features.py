"""多负载差分特征提取模块。

从事件检测器输出的 DetectedEvent 中提取投切前后的差分特征。
差分特征代表被投切负载的独立签名，不受同通道其他运行中负载的影响。

输出三路特征：
  1. 传统差分特征（dict）：ΔP, ΔQ, ΔS, ΔPF, ΔY1, ΔI_harm 等
  2. 差分电流波形（144点）：用于 CNN1D
  3. 差分 V-I 轨迹图（128×128）：用于 CNN2D

差分波形通过对齐前后稳态段的电压过零点后相减得到，
代表新增/移除负载的独立电流签名。
"""
from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import FS, F0, BIN, PERIOD, DELTA_PRE_S, DELTA_POST_S
from ..feature_extraction.extended_features import extract_extended_features
from dataclasses import dataclass
from typing import Tuple


# ── 兼容数据结构（不依赖具体检测器实现） ──────────────────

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
    """检测到的事件（兼容 step_detector.StepEvent）。"""
    channel: int
    event_type: str
    timestamp: float
    bin_index: int
    delta_p: float
    delta_q: float = 0.0
    delta_rms: float = 0.0
    pre_p: float = 0.0
    post_p: float = 0.0
    pre_q: float = 0.0
    post_q: float = 0.0
    pre_rms: float = 0.0
    post_rms: float = 0.0
    glrt_score: float = 0.0
    pre_bin_range: Tuple[int, int] = (0, 0)
    post_bin_range: Tuple[int, int] = (0, 0)


# ── 特征名 ──────────────────────────────────────────────

DELTA_FEAT_NAMES = [
    'delta_p', 'delta_q', 'delta_s', 'delta_pf',
    'delta_rms',
    'delta_y_real', 'delta_y_imag', 'delta_y_mag', 'delta_y_angle',
    'delta_i3', 'delta_i5', 'delta_i7',
    'delta_i3_ratio', 'delta_i5_ratio', 'delta_i7_ratio',
    'pre_p', 'post_p', 'pre_q', 'post_q',
    'p_ratio',
]


# ── 差分特征提取器 ────────────────────────────────────────

class DifferentialFeatureExtractor:
    """差分特征提取器。

    从事件检测器的输出中提取投切前后的差分特征。

    Parameters
    ----------
    fs : int
        采样率 (Hz)。
    f0 : float
        工频 (Hz)。
    bin_size : int
        分箱采样点数。
    vi_cycles : int
        V-I 轨迹使用的工频周期数。
    vi_img_size : int
        V-I 轨迹图像尺寸。
    """

    def __init__(
        self,
        fs: int = FS,
        f0: float = F0,
        bin_size: int = BIN,
        vi_cycles: int = 5,
        vi_img_size: int = 128,
    ):
        self.fs = fs
        self.f0 = f0
        self.bin_size = bin_size
        self.vi_cycles = vi_cycles
        self.vi_img_size = vi_img_size
        self.period = int(round(fs / f0))

    def extract(
        self,
        event: DetectedEvent,
        feat: BinFeatures,
        v_raw: np.ndarray,
        i_raw: np.ndarray,
    ) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
        """提取单个事件的差分特征。

        Parameters
        ----------
        event : DetectedEvent
            检测到的事件（含 pre/post bin range）。
        feat : BinFeatures
            分箱特征（含 P, Q, RMS, Y1, 谐波）。
        v_raw : 电压原始采样数据。
        i_raw : 电流原始采样数据。

        Returns
        -------
        delta_features : dict
            差分特征字典。
        waveform : np.ndarray (128,)
            差分电流波形（1 个工频周期，归一化）。
        vi_image : np.ndarray (128, 128)
            差分 V-I 轨迹图。
        """
        # 1. 传统差分特征
        delta_feats = self._compute_delta_features(event, feat)

        # 1b. 扩展时域/频域特征（13维，稳态段绝对值：I_dc/AS/θ_cond/φ_peak/ρ_cyc + 偶次谐波等）
        delta_feats.update(self._compute_extended_features(event, v_raw, i_raw))

        # 2. 差分波形
        waveform = self._extract_diff_waveform(event, v_raw, i_raw)

        # 3. 差分 V-I 轨迹
        vi_image = self._extract_diff_vi_trajectory(event, v_raw, i_raw)

        return delta_feats, waveform, vi_image

    def extract_batch(
        self,
        events: List[DetectedEvent],
        feat: BinFeatures,
        v_raw: np.ndarray,
        i_raw: np.ndarray,
    ) -> Tuple[List[Dict[str, float]], np.ndarray, np.ndarray]:
        """批量提取多个事件的差分特征。

        Returns
        -------
        features : list of dict
        waveforms : np.ndarray (n_events, 128)
        vi_images : np.ndarray (n_events, 128, 128)
        """
        feats_list = []
        waveforms = []
        vi_images = []

        for event in events:
            f, w, v = self.extract(event, feat, v_raw, i_raw)
            feats_list.append(f)
            waveforms.append(w)
            vi_images.append(v)

        waveforms = np.array(waveforms, dtype=np.float32)
        vi_images = np.array(vi_images, dtype=np.float32)

        return feats_list, waveforms, vi_images

    # ------------------------------------------------------------------
    # 传统差分特征
    # ------------------------------------------------------------------

    def _compute_delta_features(
        self, event: DetectedEvent, feat: BinFeatures
    ) -> Dict[str, float]:
        """从分箱特征计算差分特征。"""
        pre_s, pre_e = event.pre_bin_range
        post_s, post_e = event.post_bin_range

        # 防御性检查
        pre_s = max(0, pre_s)
        pre_e = max(pre_s + 1, pre_e)
        post_s = max(0, post_s)
        post_e = max(post_s + 1, post_e)

        # 中位数稳态值
        pre_p = float(np.median(feat.p[pre_s:pre_e]))
        post_p = float(np.median(feat.p[post_s:post_e]))
        pre_q = float(np.median(feat.q[pre_s:pre_e]))
        post_q = float(np.median(feat.q[post_s:post_e]))
        pre_rms = float(np.median(feat.rms[pre_s:pre_e]))
        post_rms = float(np.median(feat.rms[post_s:post_e]))
        pre_yr = float(np.median(feat.y_real[pre_s:pre_e]))
        post_yr = float(np.median(feat.y_real[post_s:post_e]))
        pre_yi = float(np.median(feat.y_imag[pre_s:pre_e]))
        post_yi = float(np.median(feat.y_imag[post_s:post_e]))
        pre_i3 = float(np.median(feat.i3[pre_s:pre_e]))
        post_i3 = float(np.median(feat.i3[post_s:post_e]))
        pre_i5 = float(np.median(feat.i5[pre_s:pre_e]))
        post_i5 = float(np.median(feat.i5[post_s:post_e]))
        pre_i7 = float(np.median(feat.i7[pre_s:pre_e]))
        post_i7 = float(np.median(feat.i7[post_s:post_e]))

        # 差分
        dp = post_p - pre_p
        dq = post_q - pre_q
        ds = float(np.sqrt(dp ** 2 + dq ** 2))
        dpf = dp / max(ds, 1e-9)
        drms = post_rms - pre_rms
        dyr = post_yr - pre_yr
        dyi = post_yi - pre_yi
        dy_mag = float(np.sqrt(dyr ** 2 + dyi ** 2))
        dy_angle = float(np.degrees(np.arctan2(dyi, dyr)))
        di3 = post_i3 - pre_i3
        di5 = post_i5 - pre_i5
        di7 = post_i7 - pre_i7

        # 谐波含有率（相对于基波差分）
        # 用 ΔI1 近似 = ΔS / V_nominal
        di1_approx = abs(dp) / 230.0  # 粗略估计
        di3_ratio = di3 / max(di1_approx, 1e-9)
        di5_ratio = di5 / max(di1_approx, 1e-9)
        di7_ratio = di7 / max(di1_approx, 1e-9)

        # 功率比
        p_ratio = dp / max(abs(post_p), 1e-9)

        return {
            'delta_p': dp,
            'delta_q': dq,
            'delta_s': ds,
            'delta_pf': dpf,
            'delta_rms': drms,
            'delta_y_real': dyr,
            'delta_y_imag': dyi,
            'delta_y_mag': dy_mag,
            'delta_y_angle': dy_angle,
            'delta_i3': di3,
            'delta_i5': di5,
            'delta_i7': di7,
            'delta_i3_ratio': di3_ratio,
            'delta_i5_ratio': di5_ratio,
            'delta_i7_ratio': di7_ratio,
            'pre_p': pre_p,
            'post_p': post_p,
            'pre_q': pre_q,
            'post_q': post_q,
            'p_ratio': p_ratio,
        }

    # ------------------------------------------------------------------
    # 扩展时域/频域特征
    # ------------------------------------------------------------------

    def _compute_extended_features(
        self, event: DetectedEvent, v_raw: np.ndarray, i_raw: np.ndarray
    ) -> Dict[str, float]:
        """在事件后稳态段提取 13 维扩展特征（原始采样，未去直流）。"""
        post_s, post_e = event.post_bin_range
        n = min(len(v_raw), len(i_raw))
        s = max(0, min(post_s * self.bin_size, n - 1))
        e = min(n, max(s + self.period * 2, post_e * self.bin_size))
        return extract_extended_features(v_raw[s:e], i_raw[s:e], self.fs, self.f0)

    # ------------------------------------------------------------------
    # 差分波形
    # ------------------------------------------------------------------

    def _extract_diff_waveform(
        self, event: DetectedEvent, v_raw: np.ndarray, i_raw: np.ndarray
    ) -> np.ndarray:
        """提取 1 个工频周期的差分电流波形。

        流程：
          1. 从 pre/post bin range 转换为采样点范围
          2. 在 pre 和 post 段中分别找电压过零点
          3. 从过零点开始取 1 个周期
          4. 对齐后相减得到差分波形
          5. 归一化
        """
        pre_s, pre_e = event.pre_bin_range
        post_s, post_e = event.post_bin_range

        # 转换为采样点索引
        pre_samp_s = max(0, pre_s * self.bin_size)
        pre_samp_e = min(len(v_raw), pre_e * self.bin_size)
        post_samp_s = max(0, post_s * self.bin_size)
        post_samp_e = min(len(v_raw), post_e * self.bin_size)

        if pre_samp_e - pre_samp_s < self.period * 2:
            return np.zeros(self.period, dtype=np.float32)
        if post_samp_e - post_samp_s < self.period * 2:
            return np.zeros(self.period, dtype=np.float32)

        # 找电压过零点（上升沿）
        pre_zero = self._find_zero_crossing(
            v_raw[pre_samp_s:pre_samp_e]
        )
        post_zero = self._find_zero_crossing(
            v_raw[post_samp_s:post_samp_e]
        )

        if pre_zero is None or post_zero is None:
            # 回退：取段中间
            pre_zero = (pre_samp_e - pre_samp_s) // 2
            post_zero = (post_samp_e - post_samp_s) // 2

        # 取 1 个周期
        pre_start = pre_samp_s + pre_zero
        post_start = post_samp_s + post_zero

        if pre_start + self.period > len(i_raw):
            pre_start = len(i_raw) - self.period
        if post_start + self.period > len(i_raw):
            post_start = len(i_raw) - self.period

        i_pre = i_raw[pre_start:pre_start + self.period].astype(np.float64)
        i_post = i_raw[post_start:post_start + self.period].astype(np.float64)

        # 差分波形
        diff = i_post - i_pre

        # 归一化：减均值除以最大绝对值
        diff = diff - diff.mean()
        max_abs = np.max(np.abs(diff))
        if max_abs > 1e-12:
            diff = diff / max_abs

        return diff.astype(np.float32)

    @staticmethod
    def _find_zero_crossing(v: np.ndarray) -> Optional[int]:
        """找电压的第一个上升沿过零点。"""
        # 去直流
        v_ac = v - v.mean()
        # 找符号变化（负→正）
        sign = np.sign(v_ac)
        for i in range(1, len(sign)):
            if sign[i - 1] <= 0 and sign[i] > 0:
                return i
        return None

    # ------------------------------------------------------------------
    # 差分 V-I 轨迹
    # ------------------------------------------------------------------

    def _extract_diff_vi_trajectory(
        self, event: DetectedEvent, v_raw: np.ndarray, i_raw: np.ndarray
    ) -> np.ndarray:
        """提取差分 V-I 轨迹图。

        使用 post 段的电压 V 和差分电流 ΔI（post - pre），
       绘制 V-ΔI 轨迹图。
        """
        pre_s, pre_e = event.pre_bin_range
        post_s, post_e = event.post_bin_range

        pre_samp_s = max(0, pre_s * self.bin_size)
        pre_samp_e = min(len(v_raw), pre_e * self.bin_size)
        post_samp_s = max(0, post_s * self.bin_size)
        post_samp_e = min(len(v_raw), post_e * self.bin_size)

        n_points = self.vi_cycles * self.period

        if pre_samp_e - pre_samp_s < n_points:
            return np.zeros((self.vi_img_size, self.vi_img_size),
                            dtype=np.float32)
        if post_samp_e - post_samp_s < n_points:
            return np.zeros((self.vi_img_size, self.vi_img_size),
                            dtype=np.float32)

        # 找电压过零点
        pre_zero = self._find_zero_crossing(
            v_raw[pre_samp_s:pre_samp_e]
        )
        post_zero = self._find_zero_crossing(
            v_raw[post_samp_s:post_samp_e]
        )

        if pre_zero is None:
            pre_zero = 0
        if post_zero is None:
            post_zero = 0

        # 取 vi_cycles 个周期
        pre_start = pre_samp_s + pre_zero
        post_start = post_samp_s + post_zero

        if pre_start + n_points > len(i_raw):
            pre_start = max(0, len(i_raw) - n_points)
        if post_start + n_points > len(i_raw):
            post_start = max(0, len(i_raw) - n_points)

        v_seg = v_raw[post_start:post_start + n_points].astype(np.float64)
        i_pre = i_raw[pre_start:pre_start + n_points].astype(np.float64)
        i_post = i_raw[post_start:post_start + n_points].astype(np.float64)
        di = i_post - i_pre

        # 生成 V-ΔI 轨迹图
        return self._make_vi_image(v_seg, di)

    def _make_vi_image(
        self, v: np.ndarray, i: np.ndarray
    ) -> np.ndarray:
        """生成 V-I 轨迹灰度图。"""
        if len(v) < 2 or len(i) < 2:
            return np.zeros((self.vi_img_size, self.vi_img_size),
                            dtype=np.float32)

        v_abs_max = np.max(np.abs(v))
        i_abs_max = np.max(np.abs(i))
        if v_abs_max < 1e-12:
            v_abs_max = 1.0
        if i_abs_max < 1e-12:
            i_abs_max = 1.0

        v_norm = v / v_abs_max
        i_norm = i / i_abs_max

        bins = np.linspace(-1, 1, self.vi_img_size + 1)
        hist, _, _ = np.histogram2d(v_norm, i_norm, bins=[bins, bins])

        if hist.max() > 0:
            hist = hist / hist.max()

        return hist.astype(np.float32)
