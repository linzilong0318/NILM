"""基于新数据 (单支线, 7200 Hz) 的 LGBM + 1DCNN 负荷识别训练与评估。

流程:
  1. 新版 v5 事件检测 (每录制文件)
  2. 旧版特征方案: 52 维稳态特征 (功率/导纳 9 + 谐波 28 + V-I 统计 15)
     + 144 点稳态周期波形 (1DCNN 输入)
  3. 按录制文件分组做 5 折交叉验证 (同一文件的事件不跨训练/测试)
  4. LGBM / 1DCNN / 加权融合的识别性能 (事件级)
  5. 用全部样本重训最终模型并保存

说明:
  - 特征取自事件后(ON)或事件前(OFF)的设备运行稳态段, 与旧版“单负载稳态特征”一致;
  - 新数据 Ub/Ib 含直流偏置, 提取特征前逐段去均值;
  - 功率类特征沿用旧版原始 counts^2 量纲, 仅用于模型内部比较。

用法:
  python train_new_lgbm_cnn.py
  python train_new_lgbm_cnn.py --folds 5 --epochs 30 --rebuild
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
for p in (HERE, ROOT, SP_DIR):
    while p in sys.path:
        sys.path.remove(p)
for p in (SP_DIR, ROOT, HERE):
    sys.path.insert(0, p)

import config as CFG                      # noqa: E402  (nilm_algorithm/config.py)
import new_data_adapter as A              # noqa: E402
from nilm_algorithm.multi_load.event_detector_v5 import MultiLoadEventDetector  # noqa: E402
from feature_extraction.steady_state import extract_power_features, POWER_FEAT_NAMES  # noqa: E402
from feature_extraction.fft_features import extract_fft_features  # noqa: E402
from feature_extraction.vi_trajectory import vi_trajectory_stats, STAT_NAMES  # noqa: E402
from models.lgbm_classifier import LGBMClassifier  # noqa: E402

from sklearn.metrics import (accuracy_score, f1_score,
                             classification_report, confusion_matrix)  # noqa: E402
from sklearn.utils.class_weight import compute_class_weight  # noqa: E402

import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402
from models.cnn_1d import build_cnn1d  # noqa: E402

# 52 维特征名
FFT_NAMES = ([f'h{h}_abs' for h in range(1, 11)] +
             [f'hr{h}' for h in range(2, 11)] +
             [f'phase{h}' for h in range(2, 11)])
FEATURE_NAMES = list(POWER_FEAT_NAMES) + FFT_NAMES + list(STAT_NAMES)

# 旧版最终筛选的 15 维特征 (models/saved/final/selected_features.txt)
OLD15 = ['y1_mag', 'q_reactive', 'h3_abs', 'v_rms', 'vi_eccentricity',
         'h2_abs', 'hr9', 'h5_abs', 'hr3', 'h9_abs',
         'vi_major_axis_angle', 'vi_symmetry_y', 'vi_aspect_ratio',
         'h7_abs', 'hr5']

# 功率无关子集: 去掉绝对功率/电流/电压/谐波幅值, 保留比值/相位/V-I 形状
_ABS_COLS = (['p_active', 'q_reactive', 's_apparent', 'i_rms', 'v_rms',
              'y1_mag'] +
             [f'h{h}_abs' for h in range(1, 11)] +
             ['vi_area', 'vi_perimeter', 'vi_width', 'vi_height',
              'vi_cx', 'vi_cy'])
INVARIANT = [c for c in FEATURE_NAMES if c not in _ABS_COLS]


def feature_cols(key: str):
    if key == 'old15':
        return OLD15
    if key == 'invariant':
        return INVARIANT
    return FEATURE_NAMES

PERIOD = A.PERIOD            # 144
SETTLE_BINS = 10             # 1 s
STEADY_BINS = 30             # 3 s


def one_period(i_seg: np.ndarray) -> np.ndarray:
    """从稳态段中间取 1 个工频周期并归一化 (旧版 CNN1D 输入)."""
    if len(i_seg) < PERIOD:
        wave = np.zeros(PERIOD, dtype=np.float64)
        wave[:len(i_seg)] = i_seg
    else:
        mid = len(i_seg) // 2
        idx = mid - (mid % PERIOD)
        if idx + PERIOD > len(i_seg):
            idx = len(i_seg) - PERIOD
        wave = i_seg[idx:idx + PERIOD].astype(np.float64)
    wave = wave - wave.mean()
    m = np.max(np.abs(wave))
    if m > 1e-12:
        wave = wave / m
    return wave


def extract_event_sample(rec, bins, ev):
    """提取一个事件的特征和稳态波形; 返回 (feat_dict, waveform) 或 None."""
    n = len(bins['p'])
    j = int(ev.bin_index)
    if ev.event_type == 'on':
        s = j + SETTLE_BINS
        e = j + SETTLE_BINS + STEADY_BINS
    else:
        s = j - SETTLE_BINS - STEADY_BINS
        e = j - SETTLE_BINS
    s = max(0, s)
    e = min(n, e)
    if e - s < 10:
        return None

    vs = s * A.BIN
    ve = min(len(rec['v']), e * A.BIN)
    if ve - vs < A.BIN:
        return None
    v_seg = rec['v'][vs:ve].astype(np.float64)
    i_seg = rec['i'][vs:ve].astype(np.float64)
    # 新数据 Ub/Ib 含直流偏置, 先逐段去均值
    v_seg = v_seg - v_seg.mean()
    i_seg = i_seg - i_seg.mean()

    pf = extract_power_features(v_seg, i_seg, fs=A.FS, f0=A.F0,
                                seg_range=(0, len(i_seg)))
    ff = extract_fft_features(i_seg, fs=A.FS, f0=A.F0, n_harmonics=10)
    vi = vi_trajectory_stats(v_seg, i_seg)

    feats = {}
    for k in FEATURE_NAMES:
        if k in pf:
            feats[k] = pf[k]
        elif k in ff:
            feats[k] = ff[k]
        elif k in vi:
            feats[k] = vi[k]
        else:
            feats[k] = 0.0
    for k in FEATURE_NAMES:
        v = float(feats[k])
        if not np.isfinite(v):
            v = 0.0
        feats[k] = v
    return feats, one_period(i_seg)


def build_dataset(out_dir: str, rebuild: bool = False):
    """跑 v5 检测 + 旧版特征提取, 构建事件级数据集."""
    csv_path = os.path.join(out_dir, 'dataset.csv')
    wave_path = os.path.join(out_dir, 'waveforms.npy')
    if not rebuild and os.path.exists(csv_path) and os.path.exists(wave_path):
        df = pd.read_csv(csv_path)
        waves = np.load(wave_path)
        print(f'加载缓存数据集: {len(df)} 个事件')
        return df, waves

    os.makedirs(out_dir, exist_ok=True)
    detector = MultiLoadEventDetector(
        fs=A.FS, f0=A.F0, bin_size=A.BIN,
        min_power=4.0, power_scale=A.POWER_SCALE,
        harm_gate_w=30.0, zero_power_w=2.0, refine_radius_s=2.0,
        min_rel_change=0.10, steady_s=2.0,
    )

    files = A.iter_new_files()
    rows, waves = [], []
    skipped = 0
    for idx, f in enumerate(files, 1):
        rec = A.load_new_npz(f)
        meta = rec['meta']
        label = A.label_of(meta)
        if label not in CFG.LABEL2ID:
            continue
        bins = A.bin_features_new(rec['v'], rec['i'])
        if bins is None:
            continue
        try:
            events = detector.detect_from_new_npz(f, channel=1)
        except Exception as exc:      # 防御: 单文件失败不影响整体
            print(f'  [skip] {os.path.basename(f)}: {exc}')
            continue

        for ev in events:
            sample = extract_event_sample(rec, bins, ev)
            if sample is None:
                skipped += 1
                continue
            feats, wave = sample
            row = {
                'file': os.path.basename(f),
                'label': label,
                'label_id': CFG.LABEL2ID[label],
                'event_type': ev.event_type,
                'event_ts': float(ev.timestamp),
                'delta_p': float(ev.delta_p),
            }
            row.update(feats)
            rows.append(row)
            waves.append(wave)

        if idx % 20 == 0 or idx == len(files):
            print(f'  ... {idx}/{len(files)} 文件, 累计 {len(rows)} 个事件')

    df = pd.DataFrame(rows)
    wav = np.asarray(waves, dtype=np.float32)
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    np.save(wave_path, wav)
    print(f'数据集: {len(df)} 个事件, {df["file"].nunique()} 个文件, '
          f'{df["label"].nunique()} 个标签; 跳过 {skipped} 个窗口不足事件')
    return df, wav


def assign_folds(df: pd.DataFrame, n_splits: int, seed: int = 42):
    """按录制文件分折, 并把同一标签的多个文件尽量分散到不同折."""
    rng = np.random.default_rng(seed)
    file_label = df.groupby('file')['label'].first().to_dict()
    by_label = {}
    for f, lab in file_label.items():
        by_label.setdefault(lab, []).append(f)

    fold_files = [[] for _ in range(n_splits)]
    fold_has_label = [set() for _ in range(n_splits)]

    # 标签文件数从多到少处理, 每个标签尽量一折一个文件
    for lab in sorted(by_label, key=lambda x: -len(by_label[x])):
        files = list(by_label[lab])
        rng.shuffle(files)
        for f in files:
            candidates = [k for k in range(n_splits) if lab not in fold_has_label[k]]
            if not candidates:
                candidates = list(range(n_splits))
            k = min(candidates, key=lambda x: len(fold_files[x]))
            fold_files[k].append(f)
            fold_has_label[k].add(lab)

    # 平衡文件数
    file_fold = {}
    for k, fs in enumerate(fold_files):
        for f in fs:
            file_fold[f] = k
    counts = [len(x) for x in fold_files]
    return file_fold, counts


def fit_lgbm(X_train, y_train, X_test):
    model = LGBMClassifier()
    model.fit(X_train, y_train)
    return model.predict_proba(X_test)


def build_cnn1d_2ch(input_len=PERIOD, num_classes=CFG.NUM_CLASSES):
    """1DCNN: 通道0=归一化周期波形(旧版), 通道1=对数电流幅值(区分功率等级)."""
    inp = keras.Input(shape=(input_len, 2))
    x = keras.layers.Conv1D(32, 8, activation='relu', padding='same')(inp)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.MaxPool1D(2)(x)
    x = keras.layers.Conv1D(64, 4, activation='relu', padding='same')(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.MaxPool1D(2)(x)
    x = keras.layers.Conv1D(128, 3, activation='relu', padding='same')(x)
    x = keras.layers.BatchNormalization()(x)
    x = keras.layers.GlobalAveragePooling1D()(x)
    x = keras.layers.Dense(128, activation='relu')(x)
    x = keras.layers.Dropout(0.4)(x)
    out = keras.layers.Dense(num_classes, activation='softmax')(x)
    return keras.Model(inp, out)


def fit_cnn(wave_train, amp_train, y_train, wave_test, amp_test,
            epochs: int, seed: int = 42):
    """训练 1DCNN (波形 + 对数幅值通道), 返回测试集概率."""
    tf.keras.backend.clear_session()
    tf.random.set_seed(seed)
    np.random.seed(seed)

    # 训练集统计量标准化对数幅值
    amp_train = np.asarray(amp_train, dtype=np.float64)
    amp_test = np.asarray(amp_test, dtype=np.float64)
    mu = float(amp_train.mean())
    sd = float(amp_train.std())
    if sd < 1e-9:
        sd = 1.0
    a_tr = (amp_train - mu) / sd
    a_te = (amp_test - mu) / sd

    x_tr = np.stack([wave_train,
                     np.repeat(a_tr.reshape(-1, 1), PERIOD, axis=1)], axis=-1)
    x_te = np.stack([wave_test,
                     np.repeat(a_te.reshape(-1, 1), PERIOD, axis=1)], axis=-1)

    model = build_cnn1d_2ch(PERIOD, CFG.NUM_CLASSES)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=7e-4),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    classes = np.unique(y_train)
    cw = compute_class_weight('balanced', classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, cw)}
    callbacks = [keras.callbacks.EarlyStopping(
        monitor='loss', patience=8, restore_best_weights=True, verbose=0)]
    model.fit(x_tr, y_train, batch_size=32, epochs=epochs, verbose=0,
              class_weight=class_weight, callbacks=callbacks)
    return model.predict(x_te, verbose=0)


def metrics_block(y_true, y_pred, labels_present):
    return {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'f1_macro': float(f1_score(y_true, y_pred, average='macro',
                                   labels=labels_present, zero_division=0)),
        'f1_weighted': float(f1_score(y_true, y_pred, average='weighted',
                                      labels=labels_present, zero_division=0)),
    }


def run_cv(df, waves, n_splits: int, epochs: int, out_dir: str,
           split: str = 'group', feat_cols=None):
    df = df.copy()
    if feat_cols is None:
        feat_cols = FEATURE_NAMES
    X = df[feat_cols].values.astype(np.float64)
    y = df['label_id'].values.astype(np.int32)
    wav = waves.astype(np.float32)
    amp = np.log10(1.0 + np.maximum(df['i_rms'].values.astype(np.float64), 0.0))

    if split == 'sample':
        from sklearn.model_selection import StratifiedKFold
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        folds = list(skf.split(X, y))
        counts = [len(te) for _, te in folds]
    else:
        file_fold, counts = assign_folds(df, n_splits)
        df['fold'] = df['file'].map(file_fold)
        folds = []
        for k in range(n_splits):
            te = np.where((df['fold'] == k).values)[0]
            tr = np.where((df['fold'] != k).values)[0]
            folds.append((tr, te))

    print(f'\n折划分: {split}, 测试事件数 {counts}')

    oof_lgbm = np.zeros((len(df), CFG.NUM_CLASSES), dtype=np.float64)
    oof_cnn = np.zeros((len(df), CFG.NUM_CLASSES), dtype=np.float64)
    evaluable = np.zeros(len(df), dtype=bool)
    fold_ids = np.full(len(df), -1, dtype=int)

    for k, (tr, te) in enumerate(folds):
        y_tr, y_te = y[tr], y[te]
        train_labels = set(int(v) for v in np.unique(y_tr))
        evaluable[te] = np.array([int(v) in train_labels for v in y_te])
        fold_ids[te] = k

        print(f'\n[Fold {k + 1}/{n_splits}] 训练 {len(tr)} 事件 / '
              f'测试 {len(te)} 事件, 训练标签 {len(train_labels)} 个')

        p_l = fit_lgbm(X[tr], y_tr, X[te])
        p_c = fit_cnn(wav[tr], amp[tr], y_tr, wav[te], amp[te], epochs)
        oof_lgbm[te] = p_l
        oof_cnn[te] = p_c

        if evaluable[te].any():
            m = evaluable[te]
            print(f'  可评估 {m.sum()}/{len(te)} 事件')
            for name, p in (('LGBM', p_l), ('CNN1D', p_c)):
                pred = np.argmax(p, axis=1)
                mt = metrics_block(y_te[m], pred[m],
                                   sorted(set(int(v) for v in y_te[m])))
                print(f'  {name}: acc={mt["accuracy"]:.3f} '
                      f'F1m={mt["f1_macro"]:.3f}')

    # 融合: 沿用旧方案权重比例 (lgbm 0.4 : cnn1d 0.3)
    w_l, w_c = 0.4 / 0.7, 0.3 / 0.7
    p_fused = w_l * oof_lgbm + w_c * oof_cnn
    pred_l = np.argmax(oof_lgbm, axis=1)
    pred_c = np.argmax(oof_cnn, axis=1)
    pred_f = np.argmax(p_fused, axis=1)

    y_eval = y[evaluable]
    labels_present = sorted(set(int(v) for v in y_eval))
    print(f'\n{"=" * 72}')
    print(f'交叉验证汇总: 总事件 {len(df)}, 可评估 {int(evaluable.sum())} '
          f'({evaluable.mean():.1%})')
    results = {}
    for name, pred in (('LGBM', pred_l), ('CNN1D', pred_c), ('Fusion', pred_f)):
        mt = metrics_block(y_eval, pred[evaluable], labels_present)
        results[name] = mt
        print(f'{name:8s}: acc={mt["accuracy"]:.4f} '
              f'F1_macro={mt["f1_macro"]:.4f} F1_weighted={mt["f1_weighted"]:.4f}')

    target_names = [CFG.ID2LABEL[i] for i in labels_present]
    print('\n融合分类报告 (可评估事件):')
    print(classification_report(y_eval, pred_f[evaluable],
                                labels=labels_present,
                                target_names=target_names, zero_division=0))

    # 混淆对 Top
    cm = confusion_matrix(y_eval, pred_f[evaluable], labels=labels_present)
    pairs = []
    for i in range(len(labels_present)):
        for j in range(len(labels_present)):
            if i != j and cm[i, j] > 0:
                pairs.append((cm[i, j],
                              target_names[i], target_names[j]))
    pairs.sort(reverse=True)
    if pairs:
        print('主要混淆对 (真值 -> 预测):')
        for n, a, b in pairs[:8]:
            print(f'  {n:2d}  {a} -> {b}')

    # 保存 OOF 明细
    rows = []
    for i in range(len(df)):
        rows.append({
            'file': df['file'].iloc[i],
            'label': df['label'].iloc[i],
            'event_type': df['event_type'].iloc[i],
            'event_ts': df['event_ts'].iloc[i],
            'fold': int(fold_ids[i]),
            'evaluable': bool(evaluable[i]),
            'pred_lgbm': CFG.ID2LABEL[int(pred_l[i])],
            'pred_cnn1d': CFG.ID2LABEL[int(pred_c[i])],
            'pred_fusion': CFG.ID2LABEL[int(pred_f[i])],
            'correct_fusion': bool(pred_f[i] == y[i]),
        })
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, 'oof_predictions.csv'),
                              index=False, encoding='utf-8-sig')
    with open(os.path.join(out_dir, 'cv_metrics.json'), 'w',
              encoding='utf-8') as fh:
        json.dump({'coverage': float(evaluable.mean()),
                   'n_events': int(len(df)),
                   'n_evaluable': int(evaluable.sum()),
                   'results': results,
                   'fold_file_counts': counts,
                   'confusion_top': [[int(n), a, b] for n, a, b in pairs[:15]]},
                  fh, ensure_ascii=False, indent=2)
    return results, evaluable


def save_final_models(df, waves, epochs: int, out_dir: str, feat_cols=None):
    model_dir = os.path.join(CFG.MODEL_DIR, 'new_lgbm_cnn')
    os.makedirs(model_dir, exist_ok=True)
    if feat_cols is None:
        feat_cols = FEATURE_NAMES
    X = df[feat_cols].values.astype(np.float64)
    y = df['label_id'].values.astype(np.int32)
    wav = waves.astype(np.float32)
    amp = np.log10(1.0 + np.maximum(df['i_rms'].values.astype(np.float64), 0.0))
    mu, sd = float(amp.mean()), float(amp.std())
    if sd < 1e-9:
        sd = 1.0
    amp_n = (amp - mu) / sd
    x2 = np.stack([wav, np.repeat(amp_n.reshape(-1, 1), PERIOD, axis=1)], axis=-1)

    lgbm = LGBMClassifier()
    lgbm.fit(X, y)
    lgbm.save(os.path.join(model_dir, 'lgbm.txt'))

    tf.keras.backend.clear_session()
    tf.random.set_seed(42)
    model = build_cnn1d_2ch(PERIOD, CFG.NUM_CLASSES)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=7e-4),
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    classes = np.unique(y)
    cw = compute_class_weight('balanced', classes=classes, y=y)
    class_weight = {int(c): float(w) for c, w in zip(classes, cw)}
    model.fit(x2, y, batch_size=32, epochs=epochs,
              verbose=0, class_weight=class_weight)
    tmp = tempfile.NamedTemporaryFile(suffix='.keras', delete=False)
    tmp.close()
    try:
        model.save(tmp.name)
        shutil.copy2(tmp.name, os.path.join(model_dir, 'cnn1d.keras'))
    finally:
        os.remove(tmp.name)

    with open(os.path.join(model_dir, 'feature_names.txt'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(feat_cols))
    with open(os.path.join(model_dir, 'labels.txt'), 'w',
              encoding='utf-8') as fh:
        for i, lab in enumerate(CFG.LABELS):
            fh.write(f'{i}\t{lab}\n')
    with open(os.path.join(model_dir, 'config.json'), 'w',
              encoding='utf-8') as fh:
        json.dump({'num_classes': CFG.NUM_CLASSES,
                   'wave_len': PERIOD,
                   'cnn_input': '2ch: normalized waveform + standardized log10(1+i_rms)',
                   'amp_log_mean': mu,
                   'amp_log_std': sd,
                   'fusion_weights': {'lgbm': 0.4 / 0.7, 'cnn1d': 0.3 / 0.7},
                   'note': '特征为旧版稳态特征(见 feature_names.txt); 事件检测为v5'},
                  fh, ensure_ascii=False, indent=2)

    # LGBM 特征重要性
    imp = lgbm.feature_importance()
    order = np.argsort(imp)[::-1]
    with open(os.path.join(out_dir, 'feature_importance.csv'), 'w',
              encoding='utf-8-sig', newline='') as fh:
        fh.write('feature,gain\n')
        for i in order:
            fh.write(f'{feat_cols[i]},{float(imp[i]):.6f}\n')
    print(f'\n最终模型已保存: {model_dir}')
    print('LGBM Top-15 特征:')
    for i in order[:15]:
        print(f'  {feat_cols[i]:24s} {float(imp[i]):.3f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--split', choices=['group', 'sample'], default='group',
                    help='group=按录制文件分组(严格泛化); sample=事件级分层(旧方案口径)')
    ap.add_argument('--features', choices=['old15', 'all52', 'invariant'],
                    default='old15',
                    help='old15=旧版筛选特征; all52=全部旧版特征; invariant=功率无关子集')
    ap.add_argument('--rebuild', action='store_true')
    ap.add_argument('--out-dir', default=os.path.join(
        CFG.OUTPUT_DIR, 'new_lgbm_cnn'))
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    print('步骤1: 构建事件级数据集 (v5 检测 + 旧版特征)')
    df, waves = build_dataset(args.out_dir, rebuild=args.rebuild)
    if df.empty:
        raise SystemExit('没有可用事件样本')

    print(f'\\n事件分布: {len(df)} 个事件, '
          f'{df["label"].nunique()} 个标签, {df["file"].nunique()} 个文件')
    print('每标签文件数:')
    cnt = df.groupby('label')['file'].nunique().sort_values(ascending=False)
    for lab, n in cnt.items():
        print(f'  {lab:24s} {n}')

    print(f'\n步骤2: 交叉验证 (LGBM + 1DCNN), 特征集={args.features}')
    fcols = feature_cols(args.features)
    print(f'特征维度: {len(fcols)}')
    run_cv(df, waves, args.folds, args.epochs, args.out_dir,
           split=args.split, feat_cols=fcols)

    print('\n步骤3: 全量重训最终模型')
    save_final_models(df, waves, args.epochs, args.out_dir, feat_cols=fcols)


if __name__ == '__main__':
    main()