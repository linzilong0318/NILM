"""新数据 LGBM + 1DCNN 泛化优化版 (v2).

相对 v1 的改动:
  数据集:
    - 不再只用 43 个含事件录制, 而是使用全部非待机录制 (稳态录制 + 投切录制);
    - 在设备运行区间内做 2 s / 0.5 s 滑窗, 每文件最多 N 窗, 扩大样本量;
    - 按录制文件分组交叉验证, 测试录制完全不参与训练; 录制级聚合评估.
  信号/特征:
    - 每个窗口逐段去直流;
    - 旧版 52 维稳态特征 + 派生功率无关特征 (y1 角度/归一化、THD、奇次谐波比等);
    - 1DCNN 输入: 3 个工频周期 (432 点) 电压过零对齐波形 + 对数 RMS 幅值通道.
  训练:
    - 训练集做跨功率增强 (功率类特征 ×0.7~1.4, 波形幅值同比缩放);
    - LGBM 按文件样本数加权; CNN 使用类别权重 + 相位/幅值增强.

用法:
  python train_new_lgbm_cnn_v2.py --no-cnn
  python train_new_lgbm_cnn_v2.py --features invariant --epochs 40
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SP_DIR = os.path.join(ROOT, 'stream_pipeline')
for p in (SP_DIR, ROOT, HERE):
    while p in sys.path:
        sys.path.remove(p)
for p in (SP_DIR, ROOT, HERE):
    sys.path.insert(0, p)

import config as CFG                      # noqa: E402
import new_data_adapter as A              # noqa: E402
from nilm_algorithm.multi_load.event_detector_v5 import MultiLoadEventDetector  # noqa: E402
from feature_extraction.steady_state import extract_power_features, POWER_FEAT_NAMES  # noqa: E402
from feature_extraction.fft_features import extract_fft_features  # noqa: E402
from feature_extraction.vi_trajectory import vi_trajectory_stats, STAT_NAMES  # noqa: E402
from models.lgbm_classifier import LGBMClassifier  # noqa: E402

from sklearn.metrics import accuracy_score, f1_score, classification_report  # noqa: E402
from sklearn.utils.class_weight import compute_class_weight  # noqa: E402

import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402

PERIOD = A.PERIOD
WAVE_CYCLES = 3
WAVE_LEN = PERIOD * WAVE_CYCLES          # 432
WIN_BINS = 20                            # 2 s
STEP_BINS = 5                            # 0.5 s
TRIM_BINS = 10                           # 1 s
MAX_WIN_PER_FILE = 16

# 档位/波形形状差分特征: 强化同族设备不同档位、以及非线性电源的区分
GEAR = ['tan_phi', 'q_per_i', 'p_per_i', 'crest_i', 'form_i', 'kurt_i',
        'skew_i', 'dead_frac', 'hr35', 'hr_even_odd', 'dphase35',
        'dphase57', 'dphase1_3', 'dphase1_5', 'p_ripple', 'i_ripple']
GEAR_INVARIANT = ['tan_phi', 'crest_i', 'form_i', 'kurt_i', 'skew_i',
                  'dead_frac', 'hr35', 'hr_even_odd', 'dphase35',
                  'dphase57', 'dphase1_3', 'dphase1_5',
                  'p_ripple', 'i_ripple']
# 档位间功率间距仅 7%~15%, 跨功率增强范围收窄, 避免抹平档位差异
POWER_AUG_RANGE = (0.9, 1.1)
# 数据集缓存版本: 特征算法变化时递增, 避免误用旧缓存
DATASET_VERSION = 'v3'

# 旧版 52 维特征
FFT_NAMES = ([f'h{h}_abs' for h in range(1, 11)] +
             [f'hr{h}' for h in range(2, 11)] +
             [f'phase{h}' for h in range(2, 11)])
BASE_FEATURES = list(POWER_FEAT_NAMES) + FFT_NAMES + list(STAT_NAMES)

# 派生特征 (功率无关/半不变)
DERIVED = ['y1_angle', 'y1_real_norm', 'y1_imag_norm',
           'thd', 'hr_odd', 'log_p', 'log_i']
ALL_FEATURES = BASE_FEATURES + DERIVED

OLD15 = ['y1_mag', 'q_reactive', 'h3_abs', 'v_rms', 'vi_eccentricity',
         'h2_abs', 'hr9', 'h5_abs', 'hr3', 'h9_abs',
         'vi_major_axis_angle', 'vi_symmetry_y', 'vi_aspect_ratio',
         'h7_abs', 'hr5']
INVARIANT = [c for c in ALL_FEATURES
             if c not in (['p_active', 'q_reactive', 's_apparent', 'i_rms',
                           'v_rms', 'y1_mag'] +
                          [f'h{h}_abs' for h in range(1, 11)] +
                          ['vi_area', 'vi_perimeter', 'vi_width', 'vi_height',
                           'vi_cx', 'vi_cy', 'log_p', 'log_i'])]

# 需要按功率缩放的特征 (跨功率增强)
POWER_SCALE_COLS = ['p_active', 'q_reactive', 's_apparent', 'i_rms',
                    'y1_mag', 'y1_real', 'y1_imag'] + \
                   [f'h{h}_abs' for h in range(1, 11)]

# 分组 CV 上更稳的正则化配置
LGBM_OVERRIDE = dict(num_leaves=7, min_child_samples=5,
                     feature_fraction=0.5)

# 可选的标签合并 (品牌 -> 合并类), 通过 --merge-chargers 启用
CHARGER_MERGE = {'戴尔笔记本充电器': '笔记本充电器',
                 '惠普笔记本充电器': '笔记本充电器'}

# 当前训练使用的标签空间 (默认与全量标签一致, 合并后会被替换)
LABELS = list(CFG.LABELS)
LABEL2ID = dict(CFG.LABEL2ID)
ID2LABEL = dict(CFG.ID2LABEL)
NUM_CLASSES = CFG.NUM_CLASSES


def apply_label_merge(df, merge):
    """按映射合并标签并重建本地标签空间, 返回带新 label_id 的副本."""
    global LABELS, LABEL2ID, ID2LABEL, NUM_CLASSES
    df = df.copy()
    df['label'] = df['label'].map(lambda s: merge.get(s, s))
    LABELS = sorted(df['label'].unique())
    LABEL2ID = {lab: i for i, lab in enumerate(LABELS)}
    ID2LABEL = {i: lab for lab, i in LABEL2ID.items()}
    NUM_CLASSES = len(LABELS)
    df['label_id'] = df['label'].map(LABEL2ID).astype(int)
    return df


def feature_cols(key):
    if key == 'old15':
        return OLD15 + ['thd', 'hr_odd', 'y1_angle']
    if key == 'invariant':
        return INVARIANT
    if key == 'base':
        return BASE_FEATURES
    if key == 'invgear':
        return INVARIANT + GEAR_INVARIANT
    if key == 'allgear':
        return ALL_FEATURES + GEAR
    return ALL_FEATURES


def add_derived(feats):
    f = dict(feats)
    y1m = max(abs(f.get('y1_mag', 0.0)), 1e-12)
    f['y1_angle'] = float(np.degrees(np.arctan2(f.get('y1_imag', 0.0),
                                               f.get('y1_real', 0.0))))
    f['y1_real_norm'] = f.get('y1_real', 0.0) / y1m
    f['y1_imag_norm'] = f.get('y1_imag', 0.0) / y1m
    h1 = max(abs(f.get('h1_abs', 0.0)), 1e-12)
    h2_10 = [abs(f.get(f'h{h}_abs', 0.0)) for h in range(2, 11)]
    odd = [abs(f.get(f'h{h}_abs', 0.0)) for h in (3, 5, 7, 9)]
    f['thd'] = float(np.sqrt(np.sum(np.square(h2_10))) / h1)
    f['hr_odd'] = float(np.sqrt(np.sum(np.square(odd))) / h1)
    f['log_p'] = float(np.log10(1.0 + max(f.get('p_active', 0.0), 0.0)))
    f['log_i'] = float(np.log10(1.0 + max(f.get('i_rms', 0.0), 0.0)))
    return f


def _wrap(a):
    return float((a + np.pi) % (2.0 * np.pi) - np.pi)


def add_gear_features(f, i_seg, p_win, r_win):
    """档位/波形差分特征: 无功占比、波形形状、谐波间比值与相位差、功率波动."""
    p = float(f.get('p_active', 0.0))
    q = float(f.get('q_reactive', 0.0))
    irms = max(float(f.get('i_rms', 0.0)), 1e-12)
    seg = np.asarray(i_seg, dtype=np.float64)
    peak = float(np.max(np.abs(seg)))
    abs_mean = float(np.mean(np.abs(seg)))
    std = float(np.std(seg))

    # 电机工作点: 无功/有功 与单位电流的功率
    f['tan_phi'] = abs(q) / max(abs(p), 1e-12)
    f['q_per_i'] = abs(q) / irms
    f['p_per_i'] = abs(p) / irms

    # 波形形状: 峰值因数/波形因数/偏度/峭度/死区占比 (区分正弦电机 vs 整流电源)
    f['crest_i'] = peak / irms
    f['form_i'] = irms / max(abs_mean, 1e-12)
    f['dead_frac'] = (float(np.mean(np.abs(seg) < 0.1 * peak))
                      if peak > 1e-12 else 0.0)
    if std > 1e-12:
        z = (seg - seg.mean()) / std
        f['skew_i'] = float(np.mean(z ** 3))
        f['kurt_i'] = float(np.mean(z ** 4) - 3.0)
    else:
        f['skew_i'] = 0.0
        f['kurt_i'] = 0.0

    # 谐波间差分: 3/5 次比值、奇偶次能量比、相邻奇次相位差
    hr3 = abs(float(f.get('hr3', 0.0)))
    hr5 = abs(float(f.get('hr5', 0.0)))
    f['hr35'] = hr3 / max(hr5, 1e-6)
    even = sum(abs(float(f.get(f'hr{h}', 0.0))) for h in (2, 4, 6, 8, 10))
    odd = sum(abs(float(f.get(f'hr{h}', 0.0))) for h in (3, 5, 7, 9))
    f['hr_even_odd'] = even / max(odd, 1e-6)
    f['dphase35'] = _wrap(float(f.get('phase3', 0.0)) - float(f.get('phase5', 0.0)))
    f['dphase57'] = _wrap(float(f.get('phase5', 0.0)) - float(f.get('phase7', 0.0)))
    # 相对基波相位: 电压过零对齐后才有物理意义
    ph1 = float(f.get('phase1', 0.0))
    f['dphase1_3'] = _wrap(float(f.get('phase3', 0.0)) - 3.0 * ph1)
    f['dphase1_5'] = _wrap(float(f.get('phase5', 0.0)) - 5.0 * ph1)

    # 窗内波动: 充电器等负载随充电阶段漂移, 风扇运行平稳
    pw = np.asarray(p_win, dtype=np.float64)
    rw = np.asarray(r_win, dtype=np.float64)
    f['p_ripple'] = (float(np.std(pw) / max(abs(np.mean(pw)), 1e-12))
                     if len(pw) > 1 else 0.0)
    f['i_ripple'] = (float(np.std(rw) / max(abs(np.mean(rw)), 1e-12))
                     if len(rw) > 1 else 0.0)
    return f


def aligned_wave(v_seg, i_seg, cycles=WAVE_CYCLES):
    """电压上升过零点对齐, 取 cycles 个周期, 返回 (shape[-1,1], amp_raw)."""
    n = cycles * PERIOD
    v = v_seg - v_seg.mean()
    i = i_seg - i_seg.mean()
    z = None
    for k in range(1, len(v)):
        if v[k - 1] <= 0 < v[k]:
            z = k
            break
    if z is None:
        z = max(0, len(i) // 2)
    if z + n > len(i):
        z = max(0, len(i) - n)
    seg = i[z:z + n].astype(np.float64)
    amp = float(np.sqrt(np.mean(seg ** 2)))
    seg = seg - seg.mean()
    m = np.max(np.abs(seg))
    if m > 1e-12:
        seg = seg / m
    return seg.astype(np.float32), amp


def on_intervals(bins_p, events, n):
    """根据 v5 事件估计设备运行区间 (bin)."""
    if not events:
        return [(0, n)]
    evs = sorted(events, key=lambda e: e.bin_index)
    state_on = (evs[0].event_type == 'off')
    start = 0 if state_on else None
    out = []
    for ev in evs:
        b = int(np.clip(ev.bin_index, 0, n))
        if ev.event_type == 'on':
            if not state_on:
                start = b
                state_on = True
        else:
            if state_on and start is not None:
                if b - start >= TRIM_BINS * 2:
                    out.append((start, b))
                state_on = False
                start = None
    if state_on and start is not None:
        out.append((start, n))
    return out


def extract_window(rec, bins, s_bin, e_bin):
    n = len(bins['p'])
    s = max(0, s_bin)
    e = min(n, e_bin)
    if e - s < 10:
        return None
    vs = s * A.BIN
    ve = min(len(rec['v']), e * A.BIN)
    if ve - vs < PERIOD * WAVE_CYCLES:
        return None
    v_seg = rec['v'][vs:ve].astype(np.float64)
    i_seg = rec['i'][vs:ve].astype(np.float64)
    v_seg -= v_seg.mean()
    i_seg -= i_seg.mean()
    # 电压上升过零对齐: 未对齐时谐波相位随窗口起点随机, 对齐后才可用于区分
    rise = np.where((v_seg[:-1] <= 0) & (v_seg[1:] > 0))[0]
    if len(rise):
        z = int(rise[0]) + 1
        v_seg = np.roll(v_seg, -z)
        i_seg = np.roll(i_seg, -z)

    pf = extract_power_features(v_seg, i_seg, fs=A.FS, f0=A.F0,
                                seg_range=(0, len(i_seg)))
    ff = extract_fft_features(i_seg, fs=A.FS, f0=A.F0, n_harmonics=10)
    vi = vi_trajectory_stats(v_seg, i_seg)
    feats = {}
    for k in BASE_FEATURES:
        feats[k] = pf.get(k, ff.get(k, vi.get(k, 0.0)))
    feats['phase1'] = float(ff.get('phase1', 0.0))
    feats = add_derived(feats)
    feats = add_gear_features(feats, i_seg, bins['p'][s:e], bins['rms'][s:e])
    for k in ALL_FEATURES + GEAR:
        val = float(feats.get(k, 0.0))
        feats[k] = val if np.isfinite(val) else 0.0
    wave, amp = aligned_wave(v_seg, i_seg)
    return feats, wave, amp


def build_dataset(out_dir, rebuild=False, need_cols=None):
    csv_path = os.path.join(out_dir, f'dataset_{DATASET_VERSION}.csv')
    wave_path = os.path.join(out_dir, f'waves_{DATASET_VERSION}.npy')
    amp_path = os.path.join(out_dir, f'amps_{DATASET_VERSION}.npy')
    if not rebuild and all(os.path.exists(p) for p in (csv_path, wave_path, amp_path)):
        df = pd.read_csv(csv_path)
        missing = [c for c in (need_cols or []) if c not in df.columns]
        if missing:
            print(f'缓存缺少 {len(missing)} 个特征列, 重新构建数据集')
        else:
            print(f'加载缓存: {len(df)} 个窗口 / {df["file"].nunique()} 个文件')
            return df, np.load(wave_path), np.load(amp_path)

    os.makedirs(out_dir, exist_ok=True)
    detector = MultiLoadEventDetector(
        fs=A.FS, f0=A.F0, bin_size=A.BIN,
        min_power=4.0, power_scale=A.POWER_SCALE,
        harm_gate_w=30.0, zero_power_w=2.0, refine_radius_s=2.0,
        min_rel_change=0.10, steady_s=2.0,
    )

    rows, waves, amps = [], [], []
    files = A.iter_new_files()
    skipped = 0
    for idx, f in enumerate(files, 1):
        rec = A.load_new_npz(f)
        meta = rec['meta']
        action = meta.get('action') or ''
        if not A.is_load_file(meta):
            continue
        # 排除含模式切换的录制, 避免同一文件内不同模式被同一标签污染
        if ('进入' in action and '模式' in action) or ('到达' in action and '保温' in action):
            skipped += 1
            continue
        label = A.label_of(meta)
        if label not in CFG.LABEL2ID:
            continue
        bins = A.bin_features_new(rec['v'], rec['i'])
        if bins is None:
            continue
        try:
            events = detector.detect_from_new_npz(f, channel=1)
        except Exception as exc:
            print(f'  [skip] {os.path.basename(f)}: {exc}')
            continue

        intervals = on_intervals(bins['p'], events, len(bins['p']))
        # 有开关动作但检测不到运行区间 -> 跳过
        if not intervals and meta.get('action_type') in ('on_off', 'toggle'):
            skipped += 1
            continue
        if not intervals:
            intervals = [(0, len(bins['p']))]

        starts = []
        for s, e in intervals:
            s2 = s + TRIM_BINS
            e2 = e - TRIM_BINS
            if e2 - s2 < WIN_BINS:
                continue
            for st in range(s2, e2 - WIN_BINS + 1, STEP_BINS):
                starts.append(st)
        if not starts:
            skipped += 1
            continue
        if len(starts) > MAX_WIN_PER_FILE:
            pick = np.linspace(0, len(starts) - 1, MAX_WIN_PER_FILE).astype(int)
            starts = [starts[i] for i in pick]

        n_file_win = 0
        for st in starts:
            sample = extract_window(rec, bins, st, st + WIN_BINS)
            if sample is None:
                continue
            feats, wave, amp = sample
            row = {'file': os.path.basename(f), 'label': label,
                   'label_id': CFG.LABEL2ID[label], 'win_bin': int(st)}
            row.update(feats)
            rows.append(row)
            waves.append(wave)
            amps.append(amp)
            n_file_win += 1
        if n_file_win == 0:
            skipped += 1

        if idx % 10 == 0 or idx == len(files):
            print(f'  ... {idx}/{len(files)} 文件, 累计 {len(rows)} 窗口')

    df = pd.DataFrame(rows)
    wav = np.asarray(waves, dtype=np.float32)
    amp = np.asarray(amps, dtype=np.float32)
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    np.save(wave_path, wav)
    np.save(amp_path, amp)
    print(f'数据集: {len(df)} 窗口 / {df["file"].nunique()} 文件 / '
          f'{df["label"].nunique()} 标签; 跳过 {skipped} 个文件')
    return df, wav, amp


def assign_folds(files_labels, n_splits, seed=42):
    rng = np.random.default_rng(seed)
    by_label = {}
    for f, lab in files_labels.items():
        by_label.setdefault(lab, []).append(f)
    fold_files = [[] for _ in range(n_splits)]
    has = [set() for _ in range(n_splits)]
    for lab in sorted(by_label, key=lambda x: -len(by_label[x])):
        fs = list(by_label[lab])
        rng.shuffle(fs)
        for f in fs:
            cand = [k for k in range(n_splits) if lab not in has[k]]
            if not cand:
                cand = list(range(n_splits))
            k = min(cand, key=lambda x: len(fold_files[x]))
            fold_files[k].append(f)
            has[k].add(lab)
    out = {}
    for k, fs in enumerate(fold_files):
        for f in fs:
            out[f] = k
    return out


def metrics(y_true, y_pred, labels_present):
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'f1_macro': float(f1_score(y_true, y_pred, average='macro',
                                   labels=labels_present, zero_division=0)),
        'f1_weighted': float(f1_score(y_true, y_pred, average='weighted',
                                      labels=labels_present, zero_division=0)),
    }


def aug_power_features(X, cols, rng, n_copies=2):
    """对功率相关列做 0.7~1.4 缩放, 生成增强副本."""
    idx = [cols.index(c) for c in POWER_SCALE_COLS if c in cols]
    out = [X]
    for _ in range(n_copies):
        z = X.copy()
        scale = rng.uniform(*POWER_AUG_RANGE, size=(len(z), 1))
        z[:, idx] = z[:, idx] * scale
        out.append(z)
    return np.vstack(out)


def run_lgbm_group(df, fcols, n_splits, fold_map, seed=42):
    """分组 CV 训练 LGBM, 返回窗口级概率与录制级可评估标记."""
    df = df.copy()
    df['fold'] = df['file'].map(fold_map)
    n_win = df.groupby('file')['file'].transform('size').values
    w_base = 1.0 / n_win
    X = df[fcols].values.astype(np.float64)
    y = df['label_id'].values.astype(np.int32)
    files = df['file'].values
    oof = np.zeros((len(df), NUM_CLASSES), dtype=np.float64)
    ev_rec = {}

    import lightgbm as lgb
    for k in range(n_splits):
        tr = (df['fold'] != k).values
        te = (df['fold'] == k).values
        labels_tr = set(int(v) for v in np.unique(y[tr]))
        rng = np.random.default_rng(seed + k)
        Xa = aug_power_features(X[tr], fcols, rng, n_copies=2)
        ya = np.tile(y[tr], 3)
        wa = np.tile(w_base[tr], 3) / 3.0
        cw = compute_class_weight('balanced', classes=np.unique(ya), y=ya)
        cw_map = {int(c): float(w) for c, w in zip(np.unique(ya), cw)}
        sw = np.array([wa[i] * cw_map[int(ya[i])] for i in range(len(ya))])
        params = dict(CFG.LGBM_PARAMS)
        params.update(LGBM_OVERRIDE)
        params.update(num_class=NUM_CLASSES, objective='multiclass',
                      metric='multi_logloss', verbosity=-1)
        booster = lgb.train(params, lgb.Dataset(Xa, label=ya, weight=sw))
        oof[te] = booster.predict(X[te])
        for f in sorted(set(files[te])):
            lab = int(y[te][files[te] == f][0])
            ev_rec[f] = lab in labels_tr
    return oof, ev_rec


def cnn_input_waves(waves, mode):
    """CNN 波形输入: 3 周期 / 中间单周期 / 3 周期平均 (后两者 144 点)."""
    w = np.asarray(waves, dtype=np.float32)
    if mode == '3cyc':
        return w
    cyc = w.reshape(len(w), WAVE_CYCLES, PERIOD)
    if mode == 'single':
        out = cyc[:, WAVE_CYCLES // 2, :]
    elif mode == 'avg':
        out = cyc.mean(axis=1)
    else:
        raise ValueError(f'未知 CNN 输入模式: {mode}')
    m = np.max(np.abs(out), axis=1, keepdims=True)
    m[m < 1e-12] = 1.0
    return (out / m).astype(np.float32)


def build_cnn_1ch(input_len=PERIOD):
    """可嵌入式部署的轻量 1DCNN.

    - 不使用 BatchNormalization: 部署端 NNoM 不支持, 若推理时换成 1x1 Conv
      等价实现, 会多出 32x32+64x64+128x128 的权重（约 21 KB）。
    - 通道 24/48/96: 参数从 52,978 降到 29,568。
    - GlobalAveragePooling 换成长度 36 的平均池化 + Flatten, NNoM 免 scratch。
    """
    inp = keras.Input(shape=(input_len, 1))
    x = keras.layers.Conv1D(24, 8, activation='relu', padding='same')(inp)
    x = keras.layers.MaxPool1D(2)(x)
    x = keras.layers.Conv1D(48, 4, activation='relu', padding='same')(x)
    x = keras.layers.MaxPool1D(2)(x)
    x = keras.layers.Conv1D(96, 3, activation='relu', padding='same')(x)
    x = keras.layers.AveragePooling1D(36, 36)(x)
    x = keras.layers.Flatten()(x)
    x = keras.layers.Dense(96, activation='relu')(x)
    x = keras.layers.Dropout(0.35)(x)
    out = keras.layers.Dense(NUM_CLASSES, activation='softmax')(x)
    return keras.Model(inp, out)


def run_cnn_group(df, waves, n_splits, epochs, fold_map, mode='avg', seed=42):
    """分组 CV 训练 1DCNN (仅归一化波形单通道), 训练集做相位增强."""
    df = df.copy()
    df['fold'] = df['file'].map(fold_map)
    y = df['label_id'].values.astype(np.int32)
    files = df['file'].values
    n_win = df.groupby('file')['file'].transform('size').values
    file_label = df.groupby('file')['label'].first().to_dict()
    waves = cnn_input_waves(waves, mode)
    input_len = int(waves.shape[1])
    oof = np.zeros((len(df), NUM_CLASSES), dtype=np.float64)
    ev_rec = {}

    for k in range(n_splits):
        tr = (df['fold'] != k).values
        te = (df['fold'] == k).values
        labels_tr = set(int(v) for v in np.unique(y[tr]))

        rng = np.random.default_rng(seed + k)
        n_tr = int(tr.sum())
        shift = rng.integers(0, input_len, size=n_tr)
        aug_shape = np.stack([np.roll(w, int(s))
                              for w, s in zip(waves[tr], shift)])

        x_tr = np.concatenate([waves[tr], aug_shape], axis=0)[..., None]
        x_te = waves[te][..., None]
        y_tr = np.tile(y[tr], 2)

        # 权重: 按标签录制数平衡, 再按每文件窗口数归一
        files_tr = sorted(set(files[tr]))
        lab_count = {}
        for f in files_tr:
            lab = file_label[f]
            lab_count[lab] = lab_count.get(lab, 0) + 1
        n_lab = len(lab_count)
        n_file = len(files_tr)
        cw_lab = {lab: n_file / (n_lab * c) for lab, c in lab_count.items()}
        w_win = np.array([cw_lab[file_label[f]] / n_win[tr][files[tr] == f][0]
                          for f in files[tr]])
        w_tr = np.tile(w_win, 2)

        tf.keras.backend.clear_session()
        tf.random.set_seed(seed + k)
        model = build_cnn_1ch(input_len)
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=7e-4),
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
        model.fit(x_tr, y_tr, batch_size=64, epochs=epochs, verbose=0,
                  sample_weight=w_tr,
                  callbacks=[keras.callbacks.EarlyStopping(
                      monitor='loss', patience=25, restore_best_weights=True,
                      verbose=0)])
        oof[te] = model.predict(x_te, verbose=0)
        for f in sorted(set(files[te])):
            lab = int(y[te][files[te] == f][0])
            ev_rec[f] = lab in labels_tr
    return oof, ev_rec


def aggregate_recording(df, y, proba, ev_rec, name):
    rec_true, rec_pred, rec_eval = [], [], []
    for f, g in df.groupby('file'):
        idx = g.index.values
        p = proba[idx].mean(axis=0)
        rec_true.append(int(y[idx[0]]))
        rec_pred.append(int(np.argmax(p)))
        rec_eval.append(bool(ev_rec.get(f, False)))
    rec_true = np.array(rec_true)
    rec_pred = np.array(rec_pred)
    rec_eval = np.array(rec_eval)
    labs = sorted(set(rec_true[rec_eval].tolist()))
    m = metrics(rec_true[rec_eval], rec_pred[rec_eval], labs)
    print(f'{name:8s} 录制级: acc={m["accuracy"]:.4f} '
          f'F1m={m["f1_macro"]:.4f} F1w={m["f1_weighted"]:.4f} '
          f'({rec_eval.sum()}/{len(rec_eval)} 录制可评估)')
    return m, rec_true, rec_pred, rec_eval, labs


FOCUS_LABELS = ['TCL电风扇·1档', 'TCL电风扇·2档', 'TCL电风扇·3档',
                'TCL电风扇', '戴尔笔记本充电器', '惠普笔记本充电器',
                '笔记本充电器']


def focus_report(rt, rp, re, name):
    """打印关注类 (风扇档位/笔记本充电器) 的录制级正确数与错判去向."""
    names_t = [ID2LABEL[int(v)] for v in rt]
    names_p = [ID2LABEL[int(v)] for v in rp]
    lines = []
    for lab in FOCUS_LABELS:
        if lab not in LABEL2ID:
            continue
        idx = [i for i, n in enumerate(names_t) if n == lab and re[i]]
        if not idx:
            continue
        preds = {}
        for i in idx:
            if names_p[i] != lab:
                preds[names_p[i]] = preds.get(names_p[i], 0) + 1
        correct = len(idx) - sum(preds.values())
        detail = ', '.join(f'{k}×{v}' for k, v in
                           sorted(preds.items(), key=lambda x: -x[1]))
        lines.append(f'  {lab}: {correct}/{len(idx)}'
                     + (f'  错判-> {detail}' if detail else ''))
    if lines:
        print(f'[{name}] 关注类录制级:')
        print('\n'.join(lines))


def save_rec_oof(df, rt, rp, re, path):
    rows = []
    for f, t, p, e in zip(df.groupby('file').groups.keys(), rt, rp, re):
        rows.append({'file': f, 'true': ID2LABEL[int(t)],
                     'pred': ID2LABEL[int(p)], 'evaluable': bool(e)})
    pd.DataFrame(rows).to_csv(path, index=False, encoding='utf-8-sig')


def save_final_v2(df, waves, fcols, epochs, out_dir, fold_map,
                  tag='new_lgbm_cnn_v2', cnn_modes=('single', 'avg'), seed=42):
    model_dir = os.path.join(CFG.MODEL_DIR, tag)
    os.makedirs(model_dir, exist_ok=True)
    X = df[fcols].values.astype(np.float64)
    y = df['label_id'].values.astype(np.int32)
    n_win = df.groupby('file')['file'].transform('size').values
    w_base = 1.0 / n_win

    # LGBM 全量 + 功率增强
    rng = np.random.default_rng(seed)
    Xa = aug_power_features(X, fcols, rng, n_copies=2)
    ya = np.tile(y, 3)
    wa = np.tile(w_base, 3) / 3.0
    cw = compute_class_weight('balanced', classes=np.unique(ya), y=ya)
    cw_map = {int(c): float(w) for c, w in zip(np.unique(ya), cw)}
    sw = np.array([wa[i] * cw_map[int(ya[i])] for i in range(len(ya))])
    import lightgbm as lgb
    params = dict(CFG.LGBM_PARAMS)
    params.update(LGBM_OVERRIDE)
    params.update(num_class=NUM_CLASSES, objective='multiclass',
                  metric='multi_logloss', verbosity=-1)
    booster = lgb.train(params, lgb.Dataset(Xa, label=ya, weight=sw))
    tmp = tempfile.NamedTemporaryFile(suffix='.txt', delete=False)
    tmp.close()
    try:
        booster.save_model(tmp.name)
        shutil.copy2(tmp.name, os.path.join(model_dir, 'lgbm.txt'))
    finally:
        os.remove(tmp.name)

    # CNN 全量 + 相位增强 (每个输入变体分别训练保存)
    file_label = df.groupby('file')['label'].first().to_dict()
    lab_count = {}
    for f in sorted(set(df['file'])):
        lab = file_label[f]
        lab_count[lab] = lab_count.get(lab, 0) + 1
    n_lab, n_file = len(lab_count), len(set(df['file']))
    cw_lab = {lab: n_file / (n_lab * c) for lab, c in lab_count.items()}
    w_win = np.array([cw_lab[file_label[f]] / n_win[df['file'].values == f][0]
                      for f in df['file']])
    ww = np.tile(w_win, 2)

    for mode in cnn_modes:
        w = cnn_input_waves(waves, mode)
        input_len = int(w.shape[1])
        rng = np.random.default_rng(seed)
        shift = rng.integers(0, input_len, size=len(df))
        aug_shape = np.stack([np.roll(x, int(s)) for x, s in zip(w, shift)])
        x = np.concatenate([w, aug_shape], axis=0)[..., None]
        yy = np.tile(y, 2)

        tf.keras.backend.clear_session()
        tf.random.set_seed(seed)
        model = build_cnn_1ch(input_len)
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=7e-4),
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
        model.fit(x, yy, batch_size=64, epochs=epochs, verbose=0,
                  sample_weight=ww,
                  callbacks=[keras.callbacks.EarlyStopping(
                      monitor='loss', patience=25, restore_best_weights=True,
                      verbose=0)])
        tmp = tempfile.NamedTemporaryFile(suffix='.keras', delete=False)
        tmp.close()
        try:
            model.save(tmp.name)
            shutil.copy2(tmp.name,
                         os.path.join(model_dir, f'cnn1d_{mode}.keras'))
        finally:
            os.remove(tmp.name)

    with open(os.path.join(model_dir, 'feature_names.txt'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(fcols))
    with open(os.path.join(model_dir, 'labels.txt'), 'w',
              encoding='utf-8') as fh:
        for i, lab in enumerate(LABELS):
            fh.write(f'{i}\t{lab}\n')
    with open(os.path.join(model_dir, 'config.json'), 'w',
              encoding='utf-8') as fh:
        json.dump({'num_classes': NUM_CLASSES,
                   'cnn_modes': list(cnn_modes),
                   'cnn_input': ('1ch: 电压过零对齐电流波形 '
                                 '(single=中间单周期, avg=3周期平均)'),
                   'wave_len': PERIOD,
                   'features': fcols,
                   'note': '设备级(负载种类)识别; 滑窗数据集; 事件检测v5; 相位增强'},
                  fh, ensure_ascii=False, indent=2)
    print(f'\n最终模型已保存: {model_dir}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--features', choices=['old15', 'invariant', 'base', 'all',
                                          'invgear', 'allgear'],
                    default='invariant')
    ap.add_argument('--rebuild', action='store_true')
    ap.add_argument('--no-cnn', action='store_true')
    ap.add_argument('--epochs', type=int, default=250,
                    help='CNN 训练轮数; 无 BN 的轻量结构需要 ~250 轮才能收敛')
    ap.add_argument('--merge-chargers', action='store_true',
                    help='把戴尔/惠普笔记本充电器合并为"笔记本充电器"一类')
    ap.add_argument('--merge-devices', action='store_true',
                    help='按设备合并所有模式/档位 (只做负载种类识别)')
    ap.add_argument('--cnn-modes', default='single,avg',
                    help='CNN 波形输入变体: single=中间单周期, avg=3周期平均, '
                         '3cyc=3周期原始 (逗号分隔)')
    ap.add_argument('--tag', default='new_lgbm_cnn_v2',
                    help='模型保存子目录名')
    ap.add_argument('--out-dir', default=os.path.join(
        CFG.OUTPUT_DIR, 'new_lgbm_cnn_v2'))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    fcols = feature_cols(args.features)
    print('步骤1: 构建滑窗数据集 (全部非待机录制)')
    df, waves, amps = build_dataset(args.out_dir, rebuild=args.rebuild,
                                    need_cols=fcols)
    if df.empty:
        raise SystemExit('无可用窗口')
    if args.merge_devices:
        # 含 "·" 的标签去掉模式后缀; 充电器品牌无后缀, 单独合并
        mapping = {lab: (CHARGER_MERGE.get(lab) or lab.split('·')[0])
                   for lab in df['label'].unique()}
        df = apply_label_merge(df, mapping)
        print(f'已按设备合并模式/档位 -> {NUM_CLASSES} 类')
    elif args.merge_chargers:
        df = apply_label_merge(df, CHARGER_MERGE)
        print(f'已合并标签: {CHARGER_MERGE} -> {NUM_CLASSES} 类')
    print(f'窗口 {len(df)}, 文件 {df.file.nunique()}, 标签 {df.label.nunique()}')
    print(df.groupby('label')['file'].nunique().sort_values(ascending=False).to_string())

    file_label = df.groupby('file')['label'].first().to_dict()
    fold_map = assign_folds(file_label, args.folds, seed=42)
    y = df['label_id'].values.astype(np.int32)

    print(f'\n步骤2: LGBM 分组 CV (特征集={args.features}, {len(fcols)} 维)')
    oof_l, ev_rec = run_lgbm_group(df, fcols, args.folds, fold_map)
    m_l, rt, rp, re, labs = aggregate_recording(
        df, y, oof_l, ev_rec, 'LGBM')
    focus_report(rt, rp, re, 'LGBM')
    merge_suffix = ('_devmerge' if args.merge_devices else
                    ('_merge' if args.merge_chargers else ''))
    save_rec_oof(df, rt, rp, re, os.path.join(
        args.out_dir, f'oof_recording_{args.features}{merge_suffix}.csv'))

    results = {'LGBM': m_l}
    cnn_modes = [m.strip() for m in args.cnn_modes.split(',') if m.strip()]
    if not args.no_cnn:
        for mode in cnn_modes:
            print(f'\n步骤3: 1DCNN 分组 CV (输入={mode}, 单通道波形, 相位增强)')
            oof_c, ev_rec_c = run_cnn_group(
                df, waves, args.folds, args.epochs, fold_map, mode=mode)
            m_c, rt_c, rp_c, re_c, _ = aggregate_recording(
                df, y, oof_c, ev_rec_c, f'CNN_{mode}')
            results[f'CNN_{mode}'] = m_c
            save_rec_oof(df, rt_c, rp_c, re_c, os.path.join(
                args.out_dir,
                f'oof_recording_{args.features}{merge_suffix}_cnn_{mode}.csv'))

            print(f'\n步骤4: 加权融合 (LGBM + CNN_{mode})')
            for w in (0.5, 0.7, 0.8):
                p = w * oof_l + (1.0 - w) * oof_c
                m_f, rt_f, rp_f, re_f, labs_f = aggregate_recording(
                    df, y, p, ev_rec_c, f'Fusion_{mode}_{w:.1f}')
                results[f'Fusion_{mode}_{w:.1f}'] = m_f
                focus_report(rt_f, rp_f, re_f, f'Fusion_{mode}{w:.1f}')
                if w == 0.7:
                    target = [ID2LABEL[i] for i in labs_f]
                    print(f'\n融合({mode} 0.7/0.3)录制级分类报告:')
                    print(classification_report(rt_f[re_f], rp_f[re_f],
                                                labels=labs_f,
                                                target_names=target,
                                                zero_division=0))

    with open(os.path.join(args.out_dir, 'v2_metrics.json'), 'w',
              encoding='utf-8') as fh:
        json.dump({'n_windows': int(len(df)),
                   'n_recordings': int(df['file'].nunique()),
                   'n_labels': int(df['label'].nunique()),
                   'feature_set': args.features,
                   'label_merge': (mapping if args.merge_devices else
                                   (CHARGER_MERGE if args.merge_chargers else {})),
                   'cnn_modes': cnn_modes,
                   'n_features': len(fcols),
                   'results': results},
                  fh, ensure_ascii=False, indent=2)

    if not args.no_cnn:
        print('\n步骤5: 全量重训最终模型')
        save_final_v2(df, waves, fcols, args.epochs,
                      args.out_dir, fold_map, tag=args.tag,
                      cnn_modes=cnn_modes)


if __name__ == '__main__':
    main()