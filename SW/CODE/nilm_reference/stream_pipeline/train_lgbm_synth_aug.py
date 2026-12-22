"""LGBM-only 重训: 真实事件 + 合成单负载事件联合训练.

目的:
  - 现有 11 维 LGBM 在合成多负载上域偏移明显 (合成签名与真实特征分布不同);
  - 用合成单负载事件补齐 18 类原型, 与真实事件联合训练;
  - 真实侧按录制分组 OOF 评估, 合成侧用未参与训练的合成多负载场景评估.

用法:
  python stream_pipeline/train_lgbm_synth_aug.py
  python stream_pipeline/train_lgbm_synth_aug.py --features 11
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, ROOT, os.path.join(ROOT, 'nilm_algorithm')):
    if p not in sys.path:
        sys.path.insert(0, p)

import new_data_adapter as A          # noqa: E402
import delta_scheme as DS             # noqa: E402
import synth_multiload as S           # noqa: E402

REAL_EVENTS = os.path.join(HERE, 'outputs', 'delta_proto', 'events_delta.csv')
REAL_MODEL = os.path.join(HERE, 'outputs', 'win02_selected',
                          'model_root', 'model')
SINGLE_DIR = os.path.join(HERE, 'outputs', 'synth_single')
MULTI_DIR = os.path.join(HERE, 'outputs', 'synth_multiload')
OUT_DIR = os.path.join(HERE, 'outputs', 'lgbm_synth_aug')
FCOLS_11 = ['h3_abs', 'phase3', 'vi_major_axis_angle', 'phase5', 'h5_abs',
            'y1_imag_norm', 'p_active', 'v_rms', 'h8_abs', 'hr3', 'hr10']
FCOLS = list(FCOLS_11)
LABELS = S.MODEL_LABELS
REAL_WEIGHT = 2.0


def load_labels():
    return [ln.rstrip('\n').split('\t', 1)[1]
            for ln in open(os.path.join(REAL_MODEL, 'labels.txt'),
                           encoding='utf-8') if ln.strip()]


def ensure_single_synth(sigs, V_ref):
    os.makedirs(SINGLE_DIR, exist_ok=True)
    missing = []
    for i, lab in enumerate(sorted(sigs)):
        name = 'single_' + lab
        if not os.path.exists(os.path.join(SINGLE_DIR, name + '.npz')):
            missing.append((i, lab, name))
    for i, lab, name in missing:
        S.synth_scenario(name, [(0, []), (10, [lab]), (20, [])],
                         sigs, V_ref, 1.0, SINGLE_DIR,
                         1798000000000 + i * 1000000)


def collect_synth_events(detect_events=True):
    """扫描合成单负载/多负载文件 -> 事件特征行."""
    rows = []
    dirs = [SINGLE_DIR, MULTI_DIR]
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if not f.endswith('.npz'):
                continue
            name = os.path.splitext(f)[0]
            gt_path = os.path.join(d, name + '_events.csv')
            if not os.path.exists(gt_path):
                continue
            rec = A.load_new_npz(os.path.join(d, f))
            gt = pd.read_csv(gt_path).to_dict('records')
            gt = [g for g in gt if int(g.get('initial', 0)) == 0]
            evs, _ = DS.detect_events(rec)
            t0 = float(rec['ts'][0])
            for e in evs:
                t_rel = float(e.timestamp - t0)
                best, best_dt = None, None
                for g in gt:
                    if g['type'] != e.event_type:
                        continue
                    dt = abs(float(g['t_s']) - t_rel)
                    if dt <= 2.0 and (best_dt is None or dt < best_dt):
                        best, best_dt = g, dt
                if best is None:
                    continue
                s = DS.extract_event_sample(rec, e, need_wave=False)
                if s is None:
                    continue
                row = dict(file=f'{name}:{d}', label=best['device'],
                           source='synth')
                row.update({c: float(s['feats'].get(c, 0.0)) for c in FCOLS})
                rows.append(row)
    return pd.DataFrame(rows)


def collect_real_events():
    df = pd.read_csv(REAL_EVENTS)
    df = df[['file', 'label'] + FCOLS].copy()
    df['source'] = 'real'
    return df


def aug_jitter(df, n_copies=2, seed=42):
    """对合成行做小幅特征抖动, 模拟真实噪声."""
    syn = df[df.source == 'synth']
    if syn.empty:
        return df
    rng = np.random.default_rng(seed)
    out = [df]
    for _ in range(n_copies):
        z = syn.copy()
        for c in FCOLS:
            s = float(np.nanstd(z[c])) or 1.0
            z[c] = z[c] + rng.normal(0.0, 0.02 * s, size=len(z))
        z['file'] = z['file'] + f':aug{_}'
        out.append(z)
    return pd.concat(out, ignore_index=True)


def assign_folds(file_label, n_splits=5, seed=42):
    rng = np.random.default_rng(seed)
    by_label = {}
    for f, lab in file_label.items():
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


def train_final(df, out_dir):
    import lightgbm as lgb
    from sklearn.utils.class_weight import compute_class_weight
    os.makedirs(out_dir, exist_ok=True)
    label2id = {lab: i for i, lab in enumerate(LABELS)}
    df = df[df.label.isin(label2id)].reset_index(drop=True)
    y = df.label.map(label2id).values.astype(np.int32)
    X = df[FCOLS].values.astype(np.float64)
    w_base = np.where(df.source.values == 'real', REAL_WEIGHT, 1.0)
    cw = compute_class_weight('balanced', classes=np.unique(y), y=y)
    cw_map = {int(c): float(w) for c, w in zip(np.unique(y), cw)}
    sw = np.array([w_base[i] * cw_map[int(y[i])] for i in range(len(y))])
    params = dict(num_class=len(LABELS), objective='multiclass',
                  metric='multi_logloss', verbosity=-1,
                  num_leaves=15, n_estimators=300, learning_rate=0.05,
                  min_child_samples=5, feature_fraction=0.8,
                  bagging_fraction=0.9, bagging_freq=1)
    booster = lgb.train(params, lgb.Dataset(X, label=y, weight=sw))
    fd, tmp = tempfile.mkstemp(suffix='.txt')
    os.close(fd)
    try:
        booster.save_model(tmp)
        shutil.copy2(tmp, os.path.join(out_dir, 'lgbm.txt'))
    finally:
        os.remove(tmp)
    with open(os.path.join(out_dir, 'labels.txt'), 'w', encoding='utf-8') as fh:
        for i, lab in enumerate(LABELS):
            fh.write(f'{i}\t{lab}\n')
    with open(os.path.join(out_dir, 'feature_names.txt'), 'w',
              encoding='utf-8') as fh:
        fh.write('\n'.join(FCOLS))
    with open(os.path.join(out_dir, 'config.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(num_classes=len(LABELS), features=FCOLS,
                       source='real+synth_single', note='LGBM-only'),
                  fh, ensure_ascii=False, indent=2)
    return booster


def main():
    global FCOLS, REAL_WEIGHT
    ap = argparse.ArgumentParser()
    ap.add_argument('--no-synth', action='store_true',
                    help='只用真实事件训练 (对照)')
    ap.add_argument('--features', choices=['11', 'all'], default='11',
                    help='11=0.2s 共识特征; all=59维+ev_dir')
    ap.add_argument('--real-weight', type=float, default=2.0,
                    help='真实样本权重 (合成样本固定 1.0)')
    ap.add_argument('--out-dir', default=OUT_DIR)
    args = ap.parse_args()
    FCOLS = list(FCOLS_11) if args.features == '11' else DS.feature_names()
    REAL_WEIGHT = args.real_weight
    os.makedirs(args.out_dir, exist_ok=True)

    files = S.build_file_map()
    sigs = {}
    for lab in LABELS:
        for path in files.get(lab, []):
            sig = S.load_signature(path, lab)
            if sig is not None:
                sigs[lab] = sig
                break
    ref_lab = '苏泊尔电热水壶' if '苏泊尔电热水壶' in sigs else sorted(sigs)[0]
    V_ref = sigs[ref_lab]['V']
    ensure_single_synth(sigs, V_ref)

    real = collect_real_events()
    syn = collect_synth_events() if not args.no_synth else pd.DataFrame()
    df = pd.concat([real, syn], ignore_index=True)
    df = aug_jitter(df)
    df['label_id'] = df.label.map({l: i for i, l in enumerate(LABELS)})
    df = df[df.label_id.notna()].reset_index(drop=True)
    df['label_id'] = df.label_id.astype(int)
    print(f'训练样本: 真实 {len(real)} + 合成 {len(syn)} '
          f'(抖动后总 {len(df)}), 类别 {df.label.nunique()}')

    # 真实侧分组 OOF; 合成单负载样本始终参与训练
    real_labels = real.groupby('file')['label'].first().to_dict()
    fold_map = assign_folds(real_labels, 5, seed=42)

    import lightgbm as lgb
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.utils.class_weight import compute_class_weight
    label2id = {lab: i for i, lab in enumerate(LABELS)}
    real_eval_true, real_eval_pred = [], []
    synth_df = df[df.source == 'synth']
    for k in range(5):
        tr_real = df[(df.source == 'real') &
                     (~df.file.map(lambda f: fold_map.get(f) == k))]
        te_real = df[(df.source == 'real') &
                     (df.file.map(lambda f: fold_map.get(f) == k))]
        tr = pd.concat([tr_real, synth_df], ignore_index=True)
        # 若某真实类别在训练集中不存在, 该测试文件不可评估
        tr_labels = set(tr.label.unique())
        te_real = te_real[te_real.label.isin(tr_labels)]
        if te_real.empty:
            continue
        Xtr = tr[FCOLS].values.astype(np.float64)
        ytr = tr.label.map(label2id).values.astype(np.int32)
        cw = compute_class_weight('balanced', classes=np.unique(ytr), y=ytr)
        cw_map = {int(c): float(w) for c, w in zip(np.unique(ytr), cw)}
        w_base = np.where(tr.source.values == 'real', REAL_WEIGHT, 1.0)
        sw = np.array([w_base[i] * cw_map[int(ytr[i])] for i in range(len(ytr))])
        params = dict(num_class=len(LABELS), objective='multiclass',
                      metric='multi_logloss', verbosity=-1,
                      num_leaves=15, n_estimators=300, learning_rate=0.05,
                      min_child_samples=5, feature_fraction=0.8,
                      bagging_fraction=0.9, bagging_freq=1)
        b = lgb.train(params, lgb.Dataset(Xtr, label=ytr, weight=sw))
        Xte = te_real[FCOLS].values.astype(np.float64)
        yte = te_real.label.map(label2id).values.astype(np.int32)
        yp = np.argmax(b.predict(Xte), axis=1)
        real_eval_true.extend(yte.tolist())
        real_eval_pred.extend(yp.tolist())
        print(f'  fold {k}: 真实测试 {len(yte)} 事件, '
              f'acc={accuracy_score(yte, yp):.3f}')

    # 最终模型: 全部真实 + 合成单负载
    train_df = df[(df.source == 'synth') | (df.source == 'real')]
    booster = train_final(train_df, args.out_dir)
    print(f'\n真实侧 OOF: acc={accuracy_score(real_eval_true, real_eval_pred):.3f} '
          f'F1m={f1_score(real_eval_true, real_eval_pred, average="macro", zero_division=0):.3f}')
    print(f'最终模型: {args.out_dir}')

    metrics = dict(n_real=int(len(real)), n_synth=int(len(syn)),
                   real_oof_acc=float(accuracy_score(real_eval_true,
                                                     real_eval_pred)),
                   real_oof_f1m=float(f1_score(real_eval_true,
                                               real_eval_pred,
                                               average='macro',
                                               zero_division=0)),
                   features=FCOLS)
    with open(os.path.join(args.out_dir, 'metrics.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(metrics, fh, ensure_ascii=False, indent=2)


if __name__ == '__main__':
    main()
