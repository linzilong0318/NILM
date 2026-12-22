"""现有方案端到端识别 pipeline (设备级 18 类模型).

链路:
  新数据 npz
  -> v5 两阶段事件检测 (最小 4 等效瓦)
  -> 运行区间估计 (与训练一致的状态机)
  -> 区间内 2 s / 0.5 s 稳态滑窗 (最多 16 窗)
  -> 每窗 59 维特征 (LGBM) + 电压过零对齐单周期波形 (CNN, 单通道)
  -> 窗口概率平均 -> 0.7*LGBM + 0.3*CNN 融合
  -> 输出设备类别 + 等效功率(未标定估算)

模型目录: nilm_algorithm/models/saved/new_lgbm_cnn_v6_device

用法:
  python model_pipeline.py --files a.npz b.npz c.npz
  python model_pipeline.py --limit 3
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import tempfile

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
NILM_DIR = os.path.join(PROJECT_DIR, 'nilm_algorithm')
if NILM_DIR not in sys.path:
    sys.path.insert(0, NILM_DIR)

import train_new_lgbm_cnn_v2 as T      # noqa: E402  (复用训练侧特征/窗口函数)

A = T.A
FUSION_W = 0.7                          # LGBM 权重, CNN 权重 = 1 - FUSION_W
MODEL_TAG = 'new_lgbm_cnn_v6_device'
MODEL_DIR = os.path.join(T.CFG.MODEL_DIR, MODEL_TAG)
CNN_FILE = 'cnn1d_single.keras'         # 单周期 CNN (144 点, 单通道)


def _load_booster(path):
    import lightgbm as lgb
    fd, tmp = tempfile.mkstemp(suffix='.txt')
    os.close(fd)
    try:
        shutil.copy2(path, tmp)
        return lgb.Booster(model_file=tmp)
    finally:
        os.remove(tmp)


def _load_cnn(path):
    fd, tmp = tempfile.mkstemp(suffix='.keras')
    os.close(fd)
    try:
        shutil.copy2(path, tmp)
        return T.keras.models.load_model(tmp, compile=False)
    finally:
        os.remove(tmp)


class ModelRecognizer:
    """设备级 LGBM + 单周期 1DCNN 融合识别器."""

    def __init__(self, model_dir=MODEL_DIR):
        with open(os.path.join(model_dir, 'labels.txt'), encoding='utf-8') as fh:
            self.labels = [line.rstrip('\n').split('\t', 1)[1]
                           for line in fh if line.strip()]
        with open(os.path.join(model_dir, 'feature_names.txt'), encoding='utf-8') as fh:
            self.fcols = [line.strip() for line in fh if line.strip()]
        with open(os.path.join(model_dir, 'config.json'), encoding='utf-8') as fh:
            self.config = json.load(fh)
        self.booster = _load_booster(os.path.join(model_dir, 'lgbm.txt'))
        self.cnn = _load_cnn(os.path.join(model_dir, CNN_FILE))

    def predict(self, feats_list, wave_list):
        """返回 (LGBM 概率, CNN 概率), 均为 (n_window, n_class)."""
        X = np.array([[f[c] for c in self.fcols] for f in feats_list],
                     dtype=np.float64)
        W = T.cnn_input_waves(np.asarray(wave_list, dtype=np.float32), 'single')
        p_lgbm = np.asarray(self.booster.predict(X), dtype=np.float64)
        p_cnn = np.asarray(self.cnn.predict(W[..., None], verbose=0),
                           dtype=np.float64)
        return p_lgbm, p_cnn

    def topk(self, proba, k=3):
        idx = np.argsort(-proba)[:k]
        return [(self.labels[i], float(proba[i])) for i in idx]


def build_detector():
    return T.MultiLoadEventDetector(
        fs=A.FS, f0=A.F0, bin_size=A.BIN,
        min_power=4.0, power_scale=A.POWER_SCALE,
        harm_gate_w=30.0, zero_power_w=2.0, refine_radius_s=2.0,
        min_rel_change=0.10, steady_s=2.0,
    )


def device_label(label):
    """原始模式级标签 -> 设备级标签 (与训练 --merge-devices 一致)."""
    return T.CHARGER_MERGE.get(label) or label.split('·')[0]


def interval_windows(rec, bins, s, e):
    """提取一个运行区间内的稳态滑窗 (与训练 build_dataset 相同策略)."""
    n = len(bins['p'])
    s, e = max(0, int(s)), min(n, int(e))
    s2, e2 = s + T.TRIM_BINS, e - T.TRIM_BINS
    starts = []
    if e2 - s2 >= T.WIN_BINS:
        starts = list(range(s2, e2 - T.WIN_BINS + 1, T.STEP_BINS))
    if not starts and e - s >= 10:
        st = s + max(0, (e - s - T.WIN_BINS) // 2)
        starts = [st]
    if len(starts) > T.MAX_WIN_PER_FILE:
        pick = np.linspace(0, len(starts) - 1,
                           T.MAX_WIN_PER_FILE).astype(int)
        starts = [starts[i] for i in pick]
    feats_list, waves, powers = [], [], []
    for st in starts:
        sample = T.extract_window(rec, bins, st, st + T.WIN_BINS)
        if sample is None:
            continue
        f, wave, _amp = sample
        feats_list.append(f)
        waves.append(wave)
        powers.append(float(f['p_active']))
    return feats_list, waves, powers


def process_file(path, recognizer, detector, verbose=True):
    """单条录制: 检测 -> 区间 -> 窗特征 -> 融合识别 -> 输出结果."""
    rec = A.load_new_npz(path)
    meta = rec['meta']
    gt_label = A.label_of(meta)
    bins = A.bin_features_new(rec['v'], rec['i'])
    n_bins = len(bins['p'])
    events = detector.detect_from_new_npz(path, channel=1)
    intervals = T.on_intervals(bins['p'], events, n_bins)
    if not intervals:
        intervals = [(0, n_bins)]

    if verbose:
        print(f"\n[{os.path.basename(path)}]")
        print(f"  真值(设备级): {device_label(gt_label)} | 时长 {n_bins * A.BIN_S:.1f}s "
              f"| v5 事件 {len(events)} 个")
        for ev in events:
            t_rel = ev.timestamp - float(rec['ts'][0])
            print(f"    - {ev.event_type:3s} @ {t_rel:6.2f}s  ΔP={ev.delta_p:+7.1f} eqW")

    rec_results = []
    for (s, e) in intervals:
        feats_list, waves, powers = interval_windows(rec, bins, s, e)
        if not feats_list:
            continue
        p_l, p_c = recognizer.predict(feats_list, waves)
        mean_l, mean_c = p_l.mean(axis=0), p_c.mean(axis=0)
        mean_f = FUSION_W * mean_l + (1.0 - FUSION_W) * mean_c
        top_l = recognizer.topk(mean_l, 1)[0]
        top_c = recognizer.topk(mean_c, 1)[0]
        top_f = recognizer.topk(mean_f, 3)
        power_eqw = float(np.mean(powers) * A.POWER_SCALE)
        res = dict(
            file=os.path.basename(path), gt_label=device_label(gt_label),
            interval_start_s=round(s * A.BIN_S, 2),
            interval_end_s=round(e * A.BIN_S, 2),
            duration_s=round((e - s) * A.BIN_S, 2),
            n_windows=len(feats_list),
            lgbm_label=top_l[0], lgbm_conf=round(top_l[1], 4),
            cnn_label=top_c[0], cnn_conf=round(top_c[1], 4),
            fused_label=top_f[0][0], fused_conf=round(top_f[0][1], 4),
            power_eqw_uncalibrated=round(power_eqw, 2),
            top3=' | '.join(f'{lab} {p:.3f}' for lab, p in top_f),
        )
        rec_results.append(res)
        if verbose:
            print(f"  区间 [{res['interval_start_s']:.1f}s, {res['interval_end_s']:.1f}s] "
                  f"时长 {res['duration_s']:.1f}s, 窗数 {res['n_windows']}")
            print(f"    LGBM : {top_l[0]} ({top_l[1]:.3f})")
            print(f"    CNN  : {top_c[0]} ({top_c[1]:.3f})")
            print(f"    融合 : {top_f[0][0]} ({top_f[0][1]:.3f})  "
                  f"[{res['top3']}]")
            print(f"    功率 : {power_eqw:.2f} 等效瓦 (未标定估算)")
    return dict(file=os.path.basename(path), gt_label=device_label(gt_label),
                events=events, results=rec_results)


def pick_default_files(limit):
    files = [f for f in A.iter_new_files() if A.is_load_file(A.parse_filename(f))]
    return files[:limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--files', nargs='*', default=None,
                    help='待测试的 npz 路径; 省略时从数据目录取前 --limit 条')
    ap.add_argument('--limit', type=int, default=3)
    ap.add_argument('--out', default=os.path.join(
        BASE_DIR, 'outputs', 'model_pipeline_result.csv'))
    args = ap.parse_args()

    files = args.files or pick_default_files(args.limit)
    if not files:
        raise SystemExit('没有可用数据文件')
    print(f'加载模型: {MODEL_DIR} ({CNN_FILE}, LGBM 融合权重 {FUSION_W})')
    recognizer = ModelRecognizer()
    print(f'  类别数 {len(recognizer.labels)}, 特征数 {len(recognizer.fcols)}')
    detector = build_detector()

    all_rows = []
    for path in files:
        out = process_file(path, recognizer, detector)
        all_rows.extend(out['results'])

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fieldnames = ['file', 'gt_label', 'interval_start_s', 'interval_end_s',
                  'duration_s', 'n_windows', 'lgbm_label', 'lgbm_conf',
                  'cnn_label', 'cnn_conf', 'fused_label', 'fused_conf',
                  'power_eqw_uncalibrated', 'top3']
    with open(args.out, 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for row in all_rows:
            w.writerow(row)
    print(f'\n结果已保存: {args.out} ({len(all_rows)} 条区间结果)')


if __name__ == '__main__':
    main()
