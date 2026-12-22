"""最新流式 NILM Pipeline (单支线单通道, 7200 Hz).

输入一条完整数据, 按块流式处理:
  信号预处理 (增量分箱 0.1 s, 去直流 -> P/Q/RMS/谐波)
    -> 事件检测 (v5 两阶段: 宽检测 + 验证, 带 6 s 前瞻确认)
    -> 特征提取 (复用同一份 bin 缓冲, 无重复 FFT; P/Q 用差分, RMS/HARM 用 max(pre,post))
    -> 模型推理 (模板匹配, P 尺度地板 5 / Q 30, 距离 > REJECT_DIST 判未知)
    -> 输出 (事件记录: 时间/类型/ΔP/标签/距离/top3 候选)

用法:
  python stream_pipeline/streaming_pipeline.py --file data/.../xxx.npz
  python stream_pipeline/streaming_pipeline.py --file xxx.npz --chunk-bins 20 --json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config as C                      # noqa: E402
import data_loader as DL                # noqa: E402
import load_recognizer as LR            # noqa: E402
from nilm_algorithm.multi_load.event_detector_v5 import (  # noqa: E402
    MultiLoadEventDetector, BinFeatures,
)

# 与 bin_features_new 一致: 每 0.1 s (720 点) 产出一行特征
_BIN_FIELDS = ('t', 'p', 'q', 'rms', 'harm', 'i3', 'i5', 'i7')


class StreamingFeatureExtractor:
    """增量信号预处理: 每 720 个采样点产出一个 bin 特征 (与 bin_features_new 同口径)."""

    def __init__(self, fs=C.FS, bin_size=C.BIN, f0=C.F0,
                 power_scale=C.POWER_SCALE):
        self.fs = fs
        self.bin_size = bin_size
        self.f0 = f0
        self.power_scale = power_scale
        self.k1 = int(round(f0 / (fs / bin_size)))     # 50 Hz 对应 FFT 索引 (5)
        self._v = np.empty(0, dtype=np.float64)
        self._i = np.empty(0, dtype=np.float64)
        self._ts = np.empty(0, dtype=np.float64)

    def push(self, ts: np.ndarray, v: np.ndarray, i: np.ndarray) -> list:
        """喂入一段采样, 返回本次可产出的 bin 特征列表 (dict)."""
        ts = np.asarray(ts, dtype=np.float64)
        v = np.asarray(v, dtype=np.float64)
        i = np.asarray(i, dtype=np.float64)
        if len(self._v):
            v = np.concatenate([self._v, v])
            i = np.concatenate([self._i, i])
            ts = np.concatenate([self._ts, ts])

        n = len(v) // self.bin_size
        if n == 0:
            self._v, self._i, self._ts = v, i, ts
            return []

        m = n * self.bin_size
        V = v[:m].reshape(n, self.bin_size)
        I = i[:m].reshape(n, self.bin_size)
        T = ts[:m].reshape(n, self.bin_size)

        # 逐 bin 去直流
        V = V - V.mean(axis=1, keepdims=True)
        I = I - I.mean(axis=1, keepdims=True)

        rms = np.sqrt((I * I).mean(axis=1))

        fft_i = np.fft.rfft(I, axis=1)
        fft_v = np.fft.rfft(V, axis=1)
        k1 = self.k1
        v1 = fft_v[:, k1] * (2.0 / self.bin_size)
        i1 = fft_i[:, k1] * (2.0 / self.bin_size)
        s = 0.5 * v1 * np.conj(i1) * self.power_scale
        p = s.real
        q = s.imag

        i3 = np.abs(fft_i[:, k1 * 3]) * (2.0 / self.bin_size)
        i5 = np.abs(fft_i[:, k1 * 5]) * (2.0 / self.bin_size)
        i7 = np.abs(fft_i[:, k1 * 7]) * (2.0 / self.bin_size)
        harm = i3 + i5 + i7

        out = [dict(t=float(T[j, 0]), p=float(p[j]), q=float(q[j]),
                    rms=float(rms[j]), harm=float(harm[j]),
                    i3=float(i3[j]), i5=float(i5[j]), i7=float(i7[j]))
               for j in range(n)]

        self._v, self._i, self._ts = v[m:].copy(), i[m:].copy(), ts[m:].copy()
        return out


class StreamingNILMPipeline:
    """流式 NILM 主流程.

    设计要点 (最优排布):
      - 预处理与检测共用同一份增量 bin 缓冲, 事件确认后的特征提取直接切片复用,
        不重复做 FFT / 去直流;
      - 检测只在有新 bin 且达到 update_interval_bins 时运行, 且只输出落在
        lookahead 之前的已确认事件 (保证后稳态窗与时间回退都已就绪);
      - 缓冲超过 max_window_bins 时丢弃最老 bin, 内存有界;
      - 最后 flush() 用完整缓冲补输出尾端事件.
    """

    def __init__(self, templates=None, detector=None,
                 update_interval_bins: int = 10,
                 lookahead_bins: int = 60,
                 max_window_bins: int = 1800):
        self.fx = StreamingFeatureExtractor()
        self.detector = detector or MultiLoadEventDetector(
            fs=C.FS, f0=C.F0, bin_size=C.BIN,
            min_power=C.MIN_POWER_W, power_scale=C.POWER_SCALE,
            harm_gate_w=30.0, zero_power_w=2.0, refine_radius_s=2.0,
            min_rel_change=0.10, steady_s=2.0,
        )
        if templates is None:
            templates = DL.load_single_templates()
        self.bank = LR.build_template_bank(templates)
        self.update_interval_bins = max(1, int(update_interval_bins))
        self.lookahead_bins = int(lookahead_bins)
        self.max_window_bins = int(max_window_bins)
        self.dedupe_gap_bins = 15     # 同类事件跨窗重检去重容差 (1.5 s)

        self._buf = {k: [] for k in _BIN_FIELDS}
        self._bin_start = 0          # 窗口首个 bin 的全局索引
        self._total_bins = 0         # 已接收 bin 总数
        self._last_emit_bin = -1     # 已输出事件的全局 bin 索引
        self._since_detect = 0
        self.events = []
        self._emitted = []           # [(gbin, kind)] 去重用 (跨刷新窗口重检) 

    # ------------------------------------------------------------------
    # 流式接口
    # ------------------------------------------------------------------

    def feed(self, ts: np.ndarray, v: np.ndarray, i: np.ndarray):
        """喂入一段原始采样 (任意长度), 返回本次确认并识别的新事件列表."""
        new = self.fx.push(ts, v, i)
        for b in new:
            for k in _BIN_FIELDS:
                self._buf[k].append(b[k])
        self._total_bins += len(new)
        self._since_detect += len(new)
        if not new:
            return []
        if self._since_detect >= self.update_interval_bins:
            return self._detect_and_recognize(final=False)
        return []

    def flush(self):
        """结束输入: 用剩余缓冲补输出尾端事件."""
        return self._detect_and_recognize(final=True)

    def process_file(self, path: str, chunk_bins: int = 10):
        """整文件按 chunk_bins 块模拟流式输入, 返回全部事件记录."""
        import new_data_adapter as A
        rec = A.load_new_npz(path)
        out = []
        chunk = max(1, int(chunk_bins)) * C.BIN
        for s in range(0, len(rec['ts']), chunk):
            e = min(len(rec['ts']), s + chunk)
            out.extend(self.feed(rec['ts'][s:e], rec['v'][s:e], rec['i'][s:e]))
        out.extend(self.flush())
        return out

    # ------------------------------------------------------------------
    # 事件确认 + 特征提取 + 识别
    # ------------------------------------------------------------------

    def _detect_and_recognize(self, final: bool = False):
        if not self._buf['t']:
            return []
        arr = {k: np.asarray(self._buf[k], dtype=np.float64) for k in _BIN_FIELDS}
        feat = BinFeatures(
            t=arr['t'], p=arr['p'], q=arr['q'], rms=arr['rms'],
            y_real=np.zeros_like(arr['p']), y_imag=np.zeros_like(arr['p']),
            i3=arr['i3'], i5=arr['i5'], i7=arr['i7'],
        )
        evs = self.detector.detect_features(feat, 1)
        confirmed_end = (self._total_bins - 1) if final else (
            self._total_bins - self.lookahead_bins)

        bin_dict = dict(t=arr['t'], p=arr['p'], q=arr['q'],
                        rms=arr['rms'], harm=arr['harm'])
        out = []
        for ev in evs:
            gbin = self._bin_start + ev.bin_index
            if gbin <= self._last_emit_bin or gbin > confirmed_end:
                continue
            # 跨刷新窗口重检可能让同一事件偏移 1~2 bin, 按同类近邻去重
            if any(eb == ev.event_type and abs(gbin - g) <= self.dedupe_gap_bins
                   for g, eb in self._emitted):
                continue
            # 特征提取: 复用同一份 bin 缓冲
            f = LR.delta_features(bin_dict, dict(t=float(feat.t[ev.bin_index])))
            lab, dist, cands = LR.recognize(f, self.bank, 1)
            rec = dict(
                t=float(feat.t[ev.bin_index]),
                event_type=ev.event_type,
                delta_p=float(ev.delta_p),
                pre_p=float(ev.pre_p),
                post_p=float(ev.post_p),
                label=lab,
                distance=float(dist),
                top3=[(float(d), l) for d, l in cands],
            )
            out.append(rec)
            self.events.append(rec)
            self._last_emit_bin = gbin
            self._emitted.append((gbin, ev.event_type))

        self._since_detect = 0
        # 有界缓冲: 丢弃最老 bin
        n = len(self._buf['t'])
        if n > self.max_window_bins:
            drop = n - self.max_window_bins
            for k in self._buf:
                del self._buf[k][:drop]
            self._bin_start += drop
        return out


def main():
    ap = argparse.ArgumentParser(description='最新流式 NILM Pipeline')
    ap.add_argument('--file', required=True, help='单个新数据 npz 路径')
    ap.add_argument('--chunk-bins', type=int, default=10,
                    help='每次喂入的 bin 数 (默认 10 = 1 s)')
    ap.add_argument('--json', action='store_true', help='事件以 JSON 行输出')
    args = ap.parse_args()

    pipe = StreamingNILMPipeline()
    print(f'模板标签 {len(pipe.bank)}, 样本 {sum(len(v) for v in pipe.bank.values())}',
          flush=True)
    recs = pipe.process_file(args.file, chunk_bins=args.chunk_bins)
    for r in recs:
        if args.json:
            print(json.dumps(r, ensure_ascii=False))
        else:
            print(f"t={r['t']:.1f} {r['event_type']:3s} ΔP={r['delta_p']:+8.2f} "
                  f"-> {r['label']} (dist={r['distance']:.3f})")
    print(f'共 {len(recs)} 个事件')


if __name__ == '__main__':
    main()
