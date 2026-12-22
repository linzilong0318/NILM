"""差分信号 + 活跃负载列表原型 (方案验证用).

链路 (按已确认口径):
  1. 事件检测: 保留 v5 两阶段检测, 并行增加电流 RMS 触发通道, 合并去重;
  2. 稳态差分: 事件前/后各取 2 s 稳态窗 (事件后跳过 1 s, 复用 v5 的
     pre_bin_range / post_bin_range), 按电压上升过零对齐后逐点相减;
     按投切方向定向 (off 取反), 使 on/off 都还原为"负载运行签名";
  3. 特征: 在定向后的差分波形上按 v6 同口径重算 59 维特征 + 方向标记
     ev_dir (+1=接入, -1=切除) = 60 维; CNN 输入单周期 144 点差分波形;
  4. 活跃负载列表: on 加入, off 按功率容差 + 标签一致性匹配, 同标签功率
     明显变化判为模式切换更新条目功率, 无匹配标 uncertain.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NILM_DIR = os.path.join(ROOT, 'nilm_algorithm')
for _p in (HERE, ROOT, NILM_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config as C                                   # noqa: E402  (stream_pipeline)
from new_data_adapter import (                      # noqa: E402
    FS, F0, BIN, PERIOD, POWER_SCALE, UNKNOWN, bin_features_new,
)
import new_data_adapter as A                        # noqa: E402
from nilm_algorithm.multi_load.event_detector_v5 import (  # noqa: E402
    MultiLoadEventDetector, BinFeatures, DetectedEvent,
)

# 复用 v6 特征工程与训练辅助 (延迟导入 TensorFlow 较慢, 使用时再 import)
_T = None


def get_T():
    global _T
    if _T is None:
        import train_new_lgbm_cnn_v2 as T
        _T = T
    return _T


# v6 的 59 维特征名 + 方向标记
def feature_names() -> List[str]:
    T = get_T()
    return list(T.ALL_FEATURES) + ['ev_dir']


# ── 设备级标签 (与 v6 一致) ─────────────────────────────

def device_label(label: str) -> str:
    T = get_T()
    return T.CHARGER_MERGE.get(label) or label.split('·')[0]


def build_detector() -> MultiLoadEventDetector:
    """与 v6 训练/回放一致的 v5 检测器 (settle 1s, steady 2s)."""
    return MultiLoadEventDetector(
        fs=A.FS, f0=A.F0, bin_size=A.BIN,
        min_power=4.0, power_scale=A.POWER_SCALE,
        harm_gate_w=30.0, zero_power_w=2.0, refine_radius_s=2.0,
        min_rel_change=0.10, small_bg_w=50.0, steady_s=2.0, settle_s=1.0,
    )


def build_bin_features(rec: dict) -> Tuple[BinFeatures, dict]:
    """由原始波形构造分箱特征 (与 v5 检测器内部口径一致)."""
    n = len(rec['ts'])
    m = n // BIN
    v = rec['v'][:m * BIN].reshape(m, BIN).astype(np.float64)
    i = rec['i'][:m * BIN].reshape(m, BIN).astype(np.float64)
    ts_bins = rec['ts'][:m * BIN].reshape(m, BIN).mean(axis=1)
    v = v - v.mean(axis=1, keepdims=True)
    i = i - i.mean(axis=1, keepdims=True)

    # 与 bin_features_new 同口径的 P/Q/RMS/谐波 (等效瓦)
    f = bin_features_new(rec['v'], rec['i'])
    y_real = np.zeros_like(f['p'])
    y_imag = np.zeros_like(f['p'])
    feat = BinFeatures(
        t=ts_bins, p=f['p'], q=f['q'], rms=f['rms'],
        y_real=y_real, y_imag=y_imag,
        i3=f['i3'], i5=f['i5'], i7=f['i7'],
    )
    return feat, f


# ── 事件检测: v5 + RMS 辅助通道 ─────────────────────────

def _rms_candidates(detector: MultiLoadEventDetector, rms: np.ndarray,
                    p: np.ndarray) -> List[Tuple[int, float]]:
    """RMS 短窗阶跃候选 (仅作 v5 的并行补充触发通道)."""
    rms = detector._despike(np.asarray(rms, dtype=np.float64))
    n = len(rms)
    w = detector.short_window
    if n < 2 * w + 10:
        return []
    sigma = detector._estimate_noise(rms)
    cands = []
    refractory = 0
    for k in range(2 * w, n - w + 1):
        if refractory > 0:
            refractory -= 1
            continue
        pre = float(np.median(rms[k - 2 * w:k - w]))
        post = float(np.median(rms[k - w:k]))
        dr = post - pre
        # 阈值: 噪声门限 + 相对 2% 变化 (抑制阶跃后的振铃毛刺)
        thr = max(5.0 * sigma, 0.02 * max(abs(pre), abs(post), 100.0))
        if abs(dr) >= thr:
            cands.append((k, dr))
            refractory = 15   # 1.5 s 不应期, 避开投切暂态振铃
    return cands


def detect_events(rec: dict, detector: Optional[MultiLoadEventDetector] = None,
                  use_rms: bool = True) -> Tuple[List[DetectedEvent], dict]:
    """v5 检测 + RMS 辅助通道, 返回 (events, info)."""
    if detector is None:
        detector = build_detector()
    feat = detector._extract_features(
        np.asarray(rec['v'], dtype=np.float64),
        np.asarray(rec['i'], dtype=np.float64),
        np.asarray(rec['ts'], dtype=np.float64))
    if feat is None:
        return [], {'n_v5': 0, 'n_rms_added': 0, 'n_events': 0}
    p = detector._despike(feat.p)
    q = detector._despike(feat.q)
    rms = detector._despike(feat.rms)

    v5_events = detector.detect_features(feat, 1)
    info = {'n_v5': len(v5_events), 'n_rms_added': 0,
            'n_events': len(v5_events)}
    if not use_rms:
        return v5_events, info

    # RMS 辅助候选 -> 复用 v5 stage2 验证 (仍受 ΔP>=4W 与稳态/谐波校验约束)
    rms_added: List[DetectedEvent] = []
    for k, dr in _rms_candidates(detector, feat.rms, p):
        kb = detector._refine_step_bin(rms, k)
        ev = detector._stage2_validate(kb, float(dr), 'rms',
                                       feat, p, q, rms, 1)
        if ev is None:
            continue
        # 与 v5 已检出事件过近则丢弃 (避免重复)
        if any(abs(ev.bin_index - e.bin_index) < 15 for e in v5_events):
            continue
        rms_added.append(ev)
    if rms_added:
        events = detector._merge_close(
            sorted(v5_events + rms_added, key=lambda e: e.bin_index),
            min_gap_bins=20)
        events = detector._state_gate(events)
    else:
        events = v5_events
    events.sort(key=lambda e: e.timestamp)
    info['n_rms_added'] = len(rms_added)
    info['n_events'] = len(events)
    return events, info


# ── 稳态差分信号 + 59 维特征 + 144 点 CNN 波形 ──────────

def _extract_features_segment(v_ref: np.ndarray, i_seg: np.ndarray):
    """在已对齐的 (v, i) 片段上按 v6 同口径提取 59 维特征 + 单周期波形.

    与 train_new_lgbm_cnn_v2.extract_window 特征口径一致, 但不要求 ≥10 bin,
    以覆盖事件贴近文件首尾时被 v5 缩短的 1 s 稳态窗.
    """
    T = get_T()
    if len(i_seg) < BIN:
        return None
    v_seg = np.asarray(v_ref, dtype=np.float64)
    i_seg = np.asarray(i_seg, dtype=np.float64)
    v_seg = v_seg - v_seg.mean()
    i_seg = i_seg - i_seg.mean()
    rise = np.where((v_seg[:-1] <= 0) & (v_seg[1:] > 0))[0]
    if len(rise):
        z = int(rise[0]) + 1
        v_seg = np.roll(v_seg, -z)
        i_seg = np.roll(i_seg, -z)

    pf = T.extract_power_features(v_seg, i_seg, fs=A.FS, f0=A.F0,
                                  seg_range=(0, len(i_seg)))
    ff = T.extract_fft_features(i_seg, fs=A.FS, f0=A.F0, n_harmonics=10)
    vi = T.vi_trajectory_stats(v_seg, i_seg)
    feats = {}
    for k in T.BASE_FEATURES:
        feats[k] = pf.get(k, ff.get(k, vi.get(k, 0.0)))
    feats['phase1'] = float(ff.get('phase1', 0.0))
    feats = T.add_derived(feats)

    n_b = len(i_seg) // BIN
    if n_b >= 1:
        vb = v_seg[:n_b * BIN].reshape(n_b, BIN)
        ib = i_seg[:n_b * BIN].reshape(n_b, BIN)
        p_win = (vb * ib).mean(axis=1) * POWER_SCALE
        r_win = np.sqrt((ib * ib).mean(axis=1))
    else:
        p_win = np.array([0.0])
        r_win = np.array([0.0])
    feats = T.add_gear_features(feats, i_seg, p_win, r_win)
    f = {}
    for k in T.ALL_FEATURES:
        val = float(feats.get(k, 0.0))
        f[k] = val if np.isfinite(val) else 0.0
    wave, _ = T.aligned_wave(v_seg, i_seg, cycles=1)
    return f, wave


def _align_zero(v: np.ndarray, i: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    v = np.asarray(v, dtype=np.float64)
    i = np.asarray(i, dtype=np.float64)
    v = v - v.mean()
    i = i - i.mean()
    z = 0
    for k in range(1, len(v)):
        if v[k - 1] <= 0 < v[k]:
            z = k
            break
    return v[z:], i[z:]


def extract_event_sample(rec: dict, ev: DetectedEvent,
                         need_wave: bool = True) -> Optional[dict]:
    """提取单个事件的稳态差分特征 + 单周期 144 点差分波形.

    pre/post 窗口直接使用 v5 的 pre_bin_range / post_bin_range
    (事件后跳过 1 s, 各 2 s 稳态窗). 对 pre/post 分别按电压上升过零对齐,
    逐点相减得到差分电流; off 事件取反, 统一为负载运行签名.
    """
    T = get_T()
    v_raw = np.asarray(rec['v'], dtype=np.float64)
    i_raw = np.asarray(rec['i'], dtype=np.float64)
    pre_s_b, pre_e_b = ev.pre_bin_range
    post_s_b, post_e_b = ev.post_bin_range
    pre_s, pre_e = max(0, pre_s_b) * BIN, max(0, pre_e_b) * BIN
    post_s, post_e = max(0, post_s_b) * BIN, max(0, post_e_b) * BIN
    if pre_e - pre_s < 2 * PERIOD or post_e - post_s < 2 * PERIOD:
        return None
    pre_e = min(pre_e, len(v_raw))
    post_e = min(post_e, len(v_raw))
    if pre_e - pre_s < 2 * PERIOD or post_e - post_s < 2 * PERIOD:
        return None

    vp, ip = _align_zero(v_raw[pre_s:pre_e], i_raw[pre_s:pre_e])
    vq, iq = _align_zero(v_raw[post_s:post_e], i_raw[post_s:post_e])
    n = min(len(vp), len(vq), len(ip), len(iq))
    n = n - (n % PERIOD)
    if n < BIN:
        return None

    v_ref = vq[:n] - vq[:n].mean()
    i_diff_raw = iq[:n] - ip[:n]
    sign = 1.0 if ev.event_type == 'on' else -1.0
    i_diff = sign * i_diff_raw
    i_diff = i_diff - i_diff.mean()

    out = _extract_features_segment(v_ref, i_diff)
    if out is None:
        return None
    f, wave = out
    f['ev_dir'] = sign
    if not need_wave:
        wave = None
    return dict(feats=f, wave=wave,
                event_type=ev.event_type, delta_p=float(ev.delta_p),
                delta_rms=float(ev.delta_rms),
                t=float(ev.timestamp), bin_index=int(ev.bin_index))


# ── 初始稳态探测 / 上电初始化分支 ────────────────────────

def extract_state_sample(rec: dict, s_bin: int, e_bin: int,
                         ev_dir: float = 1.0) -> Optional[dict]:
    """在给定稳态窗 [s_bin, e_bin) 上提取负载签名 (上电初始态).

    录制开始时负载已开启, 无事件前窗可用; 初始稳态窗本身即为负载运行
    签名 (等价于从空载差分且方向为 on), 按与差分特征相同的 v6 口径提取.
    """
    T = get_T()
    v_raw = np.asarray(rec['v'], dtype=np.float64)
    i_raw = np.asarray(rec['i'], dtype=np.float64)
    s = max(0, int(s_bin)) * BIN
    e = min(len(v_raw), int(e_bin) * BIN)
    if e - s < 2 * PERIOD:
        return None
    vq, iq = _align_zero(v_raw[s:e], i_raw[s:e])
    n = min(len(vq), len(iq))
    n = n - (n % PERIOD)
    if n < BIN:
        return None
    v_ref = vq[:n] - vq[:n].mean()
    i_seg = iq[:n] - iq[:n].mean()
    out = _extract_features_segment(v_ref, i_seg)
    if out is None:
        return None
    f, wave = out
    f['ev_dir'] = float(ev_dir)
    return dict(feats=f, wave=wave, event_type='init', t=float(rec['ts'][0]),
                bin_index=0)


def initial_state_probe(rec: dict, events=None,
                        probe_bins: int = 20,
                        min_power: float = 4.0) -> Optional[dict]:
    """上电初始稳态探测: 判定录制开始时是否已有负载开启并提取初始签名.

    条件:
      - 前 probe_bins (2 s) 稳态窗内功率持续 >= min_power;
      - 窗内无“真实” on 事件 (跳变 > 初始功率 30%); 稳态波动产生的
        on 候选不阻止初始负载建立;
      - 若首个事件为 off 且落在探测窗内, 探测窗截止到该 off 前, 仍至少 1 s.

    返回 sample dict (含 feats / wave / power / t / probe_bins) 或 None.
    """
    bins = bin_features_new(rec['v'], rec['i'])
    if bins is None:
        return None
    p = np.asarray(bins['p'], dtype=np.float64)
    n_bins = len(p)
    if n_bins < 10:
        return None
    probe_end = min(int(probe_bins), n_bins)

    # 解析事件 (支持 DetectedEvent 或 dict)
    ev_list = []
    for ev in (events or []):
        if isinstance(ev, dict):
            b, typ = int(ev.get('bin_index', 0)), ev.get('event_type', '')
            dp = abs(float(ev.get('delta_p', 0.0)))
        else:
            b, typ = int(getattr(ev, 'bin_index', 0)), \
                getattr(ev, 'event_type', '')
            dp = abs(float(getattr(ev, 'delta_p', 0.0)))
        ev_list.append((b, typ, dp))
    ev_list.sort()

    # 用前段功率估计初始电平, 只把显著跳变视为真实 on 事件
    med0 = float(np.median(np.abs(p[:probe_end]))) if probe_end else 0.0
    if any(typ == 'on' and b < probe_bins and dp > 0.3 * max(med0, 1e-9)
           for b, typ, dp in ev_list):
        return None
    off_bins = [b for b, typ, _ in ev_list if typ == 'off']
    if off_bins:
        probe_end = min(probe_end, off_bins[0])
    if probe_end < 10:
        return None

    p_seg = np.abs(p[:probe_end])
    med = float(np.median(p_seg))
    frac = float(np.mean(p_seg >= min_power))
    if med < min_power or frac < 0.7:
        return None
    sample = extract_state_sample(rec, 0, probe_end, ev_dir=1.0)
    if sample is None:
        return None
    sample['power'] = med
    sample['probe_bins'] = int(probe_end)
    sample['t'] = float(rec['ts'][0])
    return sample


# ── 活跃负载列表 ────────────────────────────────────────

@dataclass
class ActiveLoad:
    device: str
    power: float
    on_time: float
    confidence: float = 1.0
    uncertain: bool = False
    event_id: int = 0


def _tol(power: float, target: float) -> float:
    return max(4.0, 0.35 * max(abs(power), abs(target)))


class ActiveLoadList:
    """单支线活跃负载列表: 功率容差 + 标签一致性 + 模式切换更新."""

    def __init__(self, min_power: float = 4.0):
        self.min_power = float(min_power)
        self.loads: List[ActiveLoad] = []
        self.history: List[dict] = []
        self._eid = 0

    def seed(self, device: str, power: float, timestamp: float,
             confidence: float = 1.0) -> Optional[ActiveLoad]:
        """上电初始化: 载入录制开始时已存在的稳态负载."""
        if abs(power) < self.min_power:
            return None
        self._eid += 1
        load = ActiveLoad(device=device, power=float(abs(power)),
                          on_time=float(timestamp), confidence=float(confidence),
                          uncertain=confidence < 0.5, event_id=self._eid)
        self.loads.append(load)
        self.history.append({
            'event_id': self._eid, 'timestamp': float(timestamp),
            'event_type': 'init', 'delta_p': float(power),
            'label': device, 'confidence': float(confidence),
            'action': 'init', 'matched_device': device,
            'active_after': [(e.device, round(e.power, 2))
                             for e in self.loads],
        })
        return load

    def update(self, event_type: str, timestamp: float, delta_p: float,
               label: str, confidence: float) -> dict:
        self._eid += 1
        eid = self._eid
        target = abs(float(delta_p))
        action = 'none'
        info: dict = {'event_id': eid, 'timestamp': timestamp,
                      'event_type': event_type, 'delta_p': delta_p,
                      'label': label, 'confidence': confidence}
        if target < self.min_power:
            action = 'ignored'
        elif event_type == 'on':
            same = [e for e in self.loads if e.device == label]
            if same:
                e = same[0]
                if abs(e.power - target) > _tol(e.power, target) and \
                        e.power + delta_p >= self.min_power:
                    # 同设备再次变化且功率明显不同 -> 模式切换/增量更新
                    old = e.power
                    e.power = e.power + delta_p
                    e.confidence = confidence
                    e.uncertain = e.uncertain or confidence < 0.5
                    action = 'mode_switch'
                    info.update(matched_device=e.device, old_power=old,
                                new_power=e.power)
                else:
                    self.loads.append(ActiveLoad(label, target, timestamp,
                                                 confidence, confidence < 0.5,
                                                 eid))
                    action = 'add'
            else:
                self.loads.append(ActiveLoad(label, target, timestamp,
                                             confidence, confidence < 0.5, eid))
                action = 'add'
        else:  # off
            if self.loads:
                # 优先同标签且功率在容差内
                best, best_cost = None, 1e9
                for e in self.loads:
                    diff = abs(e.power - target)
                    tol = _tol(e.power, target)
                    label_pen = 0.0 if e.device == label else 0.5
                    cost = diff / max(tol, 1e-6) + label_pen
                    if cost < best_cost:
                        best, best_cost = e, cost
                # 同标签功率明显变化且仍 >0 -> 模式切换
                same = [e for e in self.loads if e.device == label]
                if same:
                    e = same[0]
                    if len(same) == 1 and \
                            abs(e.power - target) > _tol(e.power, target) and \
                            e.power - target >= self.min_power:
                        old = e.power
                        e.power = e.power - target
                        e.confidence = confidence
                        action = 'mode_switch'
                        info.update(matched_device=e.device, old_power=old,
                                    new_power=e.power)
                    elif best is not None and \
                            abs(best.power - target) <= _tol(best.power, target):
                        self.loads.remove(best)
                        action = 'remove'
                        info.update(matched_device=best.device,
                                    power_diff=abs(best.power - target))
                        info['uncertain'] = (best.device != label or
                                             confidence < 0.5)
                    elif len(same) > 1:
                        total = sum(x.power for x in same)
                        if abs(total - target) <= _tol(total, target):
                            for x in same:
                                self.loads.remove(x)
                            action = 'remove'
                            info.update(matched_device=label,
                                        power_diff=abs(total - target),
                                        merged_entries=len(same))
                        else:
                            action = 'unmatched'
                    else:
                        action = 'unmatched'
                elif best is not None and \
                        abs(best.power - target) <= _tol(best.power, target):
                    self.loads.remove(best)
                    action = 'remove'
                    info.update(matched_device=best.device,
                                power_diff=abs(best.power - target),
                                uncertain=True)
                else:
                    action = 'unmatched'
            else:
                action = 'unmatched'
        info['action'] = action
        info['active_after'] = [(e.device, round(e.power, 2))
                                for e in self.loads]
        self.history.append(info)
        return info
