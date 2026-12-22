"""0.2 s 差分窗 + 折内特征筛选 + LGBM/CNN 重训实验.

- 前/后窗：事件后跳过 1 s，前窗 [ev-1.2s, ev-1.0s)，后窗 [ev+1.0s, ev+1.2s)
- 特征：59 维 + ev_dir（与 2 s 方案同口径，在 0.2 s 差分波形上重算）
- 特征筛选：每个外层训练折内做 LGBM gain 排序 + |rho|>=0.95 去冗余，
  再用内层分组 CV 自动选 Top-K；验证折不参与筛选
- 模型：选中特征训练 LGBM；CNN 仍用单周期 144 点；评估两者及融合
"""
from __future__ import annotations

import os
import sys
import json
import itertools

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, ROOT, os.path.join(ROOT, 'nilm_algorithm')):
    if p not in sys.path:
        sys.path.insert(0, p)

import new_data_adapter as A
import delta_scheme as DS
import train_delta_models as TD
from sklearn.utils.class_weight import compute_class_weight

T = DS.get_T()

OUT = os.path.join(HERE, 'outputs', 'win02_selected')
os.makedirs(OUT, exist_ok=True)

SETTLE_BINS = 10          # 1 s
HALF_WIN_BINS = 2         # 0.2 s
PERIOD = A.PERIOD
SEED = 42
N_FOLDS = 5
K_CANDIDATES = [8, 10, 12, 15, 18, 20, 25, 30, 35, 40, 50, 60]
CORR_THRESHOLD = 0.95


def load_labels():
    p = os.path.join(HERE, 'outputs', 'delta_proto', 'model_root', 'model',
                     'labels.txt')
    labels = []
    with open(p, encoding='utf-8') as fh:
        for line in fh:
            if line.strip():
                labels.append(line.rstrip('\n').split('\t', 1)[1])
    return labels


def build_02_dataset():
    df = pd.read_csv(os.path.join(HERE, 'outputs', 'delta_proto',
                                  'events_delta.csv'))
    labels = load_labels()
    label2id = {lab: i for i, lab in enumerate(labels)}
    files = {os.path.basename(p): p for p in A.iter_new_files()}
    rows, waves = [], []
    skipped = 0
    for f, g in df.groupby('file'):
        path = files.get(f)
        if path is None:
            skipped += len(g)
            continue
        rec = A.load_new_npz(path)
        total_bins = len(rec['ts']) // A.BIN
        for _, r in g.iterrows():
            ev_bin = int(r['bin_index'])
            pre_s = ev_bin - SETTLE_BINS - HALF_WIN_BINS
            pre_e = ev_bin - SETTLE_BINS
            post_s = ev_bin + SETTLE_BINS
            post_e = ev_bin + SETTLE_BINS + HALF_WIN_BINS
            pre_s = max(0, pre_s)
            post_e = min(total_bins, post_e)
            if pre_e - pre_s < 1 or post_e - post_s < 1:
                skipped += 1
                continue
            vp, ip = DS._align_zero(
                rec['v'][pre_s * A.BIN:pre_e * A.BIN],
                rec['i'][pre_s * A.BIN:pre_e * A.BIN])
            vq, iq = DS._align_zero(
                rec['v'][post_s * A.BIN:post_e * A.BIN],
                rec['i'][post_s * A.BIN:post_e * A.BIN])
            n = min(len(vp), len(vq), len(ip), len(iq))
            n -= n % PERIOD
            if n < PERIOD * 3:
                skipped += 1
                continue
            v_ref = vq[:n] - vq[:n].mean()
            sign = 1.0 if r['event_type'] == 'on' else -1.0
            i_diff = sign * (iq[:n] - ip[:n])
            i_diff -= i_diff.mean()
            feats, wave = DS._extract_features_segment(v_ref, i_diff)
            f = {k: float(feats.get(k, 0.0)) for k in T.ALL_FEATURES}
            f['ev_dir'] = sign
            row = r.to_dict()
            row['label_id'] = int(label2id[row['label']])
            row['n_cycles'] = n // PERIOD
            row.update(f)
            rows.append(row)
            waves.append(wave.astype(np.float32))
    df2 = pd.DataFrame(rows).reset_index(drop=True)
    waves = np.asarray(waves, dtype=np.float32)
    print(f'0.2s 事件样本: {len(df2)} / 跳过 {skipped}; '
          f'文件 {df2["file"].nunique()} 类 {df2["label"].nunique()}')
    print(f'对齐后周期数: min={df2["n_cycles"].min()} '
          f'median={df2["n_cycles"].median()} max={df2["n_cycles"].max()}')
    df2.to_csv(os.path.join(OUT, 'events_02.csv'),
               index=False, encoding='utf-8-sig')
    np.save(os.path.join(OUT, 'waves.npy'), waves)
    return df2, waves, labels


def quick_lgbm_params(n_class):
    p = dict(T.CFG.LGBM_PARAMS)
    p.update(num_class=n_class, objective='multiclass',
             metric='multi_logloss', verbosity=-1,
             num_leaves=15, n_estimators=200, min_child_samples=5,
             feature_fraction=0.8)
    return p


def train_quick(X, y, w, params):
    import lightgbm as lgb
    return lgb.train(params, lgb.Dataset(X, label=y, weight=w))


def redundancy_select(fcols, X, importance):
    """按重要性保留特征，剔除与已保留特征 |rho| >= 0.95 的冗余项."""
    order = np.argsort(-importance)
    keep = []
    for idx in order:
        if importance[idx] <= 0:
            continue
        j = int(idx)
        if np.std(X[:, j]) < 1e-12:
            continue
        ok = True
        for k in keep:
            a = X[:, j]
            b = X[:, k]
            sa, sb = a.std(), b.std()
            if sa < 1e-12 or sb < 1e-12:
                continue
            rho = abs(float(np.corrcoef(a, b)[0, 1]))
            if rho >= CORR_THRESHOLD:
                ok = False
                break
        if ok:
            keep.append(j)
    return [fcols[j] for j in keep]


def select_k_inner(df_tr, Xtr, ytr, fcols, fold_files, n_class):
    """内层按文件分组 3 折，自动选 Top-K."""
    file_label = df_tr.groupby('file')['label'].first().to_dict()
    inner = T.assign_folds(file_label, 3, seed=SEED + 7)
    n_win = df_tr.groupby('file')['file'].transform('size').values
    w_base = 1.0 / n_win

    params = quick_lgbm_params(n_class)
    best_k, best_score = None, -1.0
    scores = {}
    for K in K_CANDIDATES:
        cols = fcols[:K]
        if not cols:
            continue
        idx = [fcols.index(c) for c in cols]
        f1s = []
        for k in range(3):
            tr = (df_tr['file'].map(inner) != k).values
            te = (df_tr['file'].map(inner) == k).values
            if tr.sum() == 0 or te.sum() == 0:
                continue
            cw = compute_class_weight('balanced', classes=np.unique(ytr[tr]),
                                      y=ytr[tr])
            cmap = {int(c): float(w) for c, w in zip(np.unique(ytr[tr]), cw)}
            sw = np.array([w_base[tr][i] * cmap[int(ytr[tr][i])]
                           for i in range(tr.sum())])
            booster = train_quick(Xtr[tr][:, idx], ytr[tr], sw, params)
            proba = booster.predict(Xtr[te][:, idx])
            yp = np.argmax(proba, axis=1)
            present = sorted(set(ytr[te].tolist()))
            from sklearn.metrics import f1_score
            f1s.append(f1_score(ytr[te], yp, average='macro',
                                labels=present, zero_division=0))
        s = float(np.mean(f1s)) if f1s else -1.0
        scores[K] = s
        if s > best_score:
            best_score, best_k = s, K
    return fcols[:best_k], scores


def run_selected_lgbm(df, X, y, fcols, n_splits, fold_map, n_class,
                      file_eval):
    import lightgbm as lgb
    df = df.copy()
    df['fold'] = df['file'].map(fold_map)
    n_win = df.groupby('file')['file'].transform('size').values
    w_base = 1.0 / n_win
    oof = np.zeros((len(df), n_class), dtype=np.float64)
    fold_info = []

    for k in range(n_splits):
        tr = (df['fold'] != k).values
        te = (df['fold'] == k).values
        Xtr, ytr = X[tr], y[tr]
        wtr = w_base[tr]

        # 1) 全特征重要性
        params_sel = quick_lgbm_params(n_class)
        sel_model = train_quick(Xtr, ytr, wtr, params_sel)
        imp = sel_model.feature_importance(importance_type='gain')

        # 2) 相关性去冗余
        kept = redundancy_select(fcols, Xtr, imp)
        kept_idx = [fcols.index(c) for c in kept]

        # 3) 内层 CV 自动选 K
        df_tr = df[tr].reset_index(drop=True)
        cols, scores = select_k_inner(df_tr, Xtr[:, kept_idx], ytr, kept,
                                      None, n_class)
        idx = [fcols.index(c) for c in cols]

        # 4) 外层训练（与现有 LGBM 配方一致：功率增强 + 文件/类别权重）
        rng = np.random.default_rng(SEED + k)
        Xa = T.aug_power_features(Xtr[:, idx], cols, rng, n_copies=2)
        ya = np.tile(ytr, 3)
        wa = np.tile(wtr, 3) / 3.0
        cw = compute_class_weight('balanced', classes=np.unique(ya), y=ya)
        cw_map = {int(c): float(w) for c, w in zip(np.unique(ya), cw)}
        sw = np.array([wa[i] * cw_map[int(ya[i])] for i in range(len(ya))])
        params = dict(T.CFG.LGBM_PARAMS)
        params.update(T.LGBM_OVERRIDE)
        params.update(num_class=n_class, objective='multiclass',
                      metric='multi_logloss', verbosity=-1)
        booster = lgb.train(params, lgb.Dataset(Xa, label=ya, weight=sw))
        oof[te] = booster.predict(X[te][:, idx])

        fold_info.append(dict(fold=k, n_kept=len(kept), n_selected=len(cols),
                              selected=cols, inner_scores=scores))
        print(f'  fold {k}: kept={len(kept)} selected={len(cols)} '
              f'({", ".join(cols[:8])}...)')
    return oof, fold_info


def main():
    labels = load_labels()
    T.LABELS = list(labels)
    T.LABEL2ID = {lab: i for i, lab in enumerate(labels)}
    T.ID2LABEL = {i: lab for lab, i in T.LABEL2ID.items()}
    T.NUM_CLASSES = len(labels)
    T.CHARGER_MERGE = {}

    df, waves, labels = build_02_dataset()
    y = df['label_id'].values.astype(np.int32)
    fcols = list(T.ALL_FEATURES) + ['ev_dir']
    X = df[fcols].values.astype(np.float64)
    file_label = df.groupby('file')['label'].first().to_dict()
    fold_map = T.assign_folds(file_label, N_FOLDS, seed=SEED)
    df['fold'] = df['file'].map(fold_map)

    labels_tr_by_fold = {}
    for k in range(N_FOLDS):
        tr_files = [f for f, fk in fold_map.items() if fk != k]
        labels_tr_by_fold[k] = set(file_label[f] for f in tr_files)
    file_eval = {f: file_label[f] in labels_tr_by_fold[fold_map[f]]
                 for f in file_label}
    ev_eval = df['file'].map(file_eval).values
    print(f'可评估事件 {int(ev_eval.sum())}/{len(df)}, '
          f'可评估录制 {sum(file_eval.values())}/{len(file_eval)}')

    print('\n[LGBM] 折内特征筛选')
    oof_l, fold_info = run_selected_lgbm(
        df, X, y, fcols, N_FOLDS, fold_map, len(labels), file_eval)

    print('\n[CNN] 0.2s 单周期 144 点')
    oof_c, _ = T.run_cnn_group(
        df[['file', 'label', 'label_id', 'fold']], waves, N_FOLDS, 120,
        fold_map, mode='3cyc', seed=SEED)

    res = {}
    res['LGBM_02_event'] = TD.event_metrics(y, oof_l, 'LGBM_02',
                                            mask=ev_eval)
    res['LGBM_02_rec'] = TD.recording_metrics(
        df, y, oof_l, file_eval, 'LGBM_02')[0]
    res['CNN_02_event'] = TD.event_metrics(y, oof_c, 'CNN_02',
                                           mask=ev_eval)
    res['CNN_02_rec'] = TD.recording_metrics(
        df, y, oof_c, file_eval, 'CNN_02')[0]
    for w in (0.5, 0.7, 0.8):
        p = w * oof_l + (1 - w) * oof_c
        res[f'Fusion_{w:.1f}_02_event'] = TD.event_metrics(
            y, p, f'Fusion_{w:.1f}_02', mask=ev_eval)
        res[f'Fusion_{w:.1f}_02_rec'] = TD.recording_metrics(
            df, y, p, file_eval, f'Fusion_{w:.1f}_02')[0]

    old = json.load(open(os.path.join(HERE, 'outputs', 'delta_proto',
                                      'delta_metrics.json'), encoding='utf-8'))
    res['2s_baseline'] = {
        'LGBM': old['metrics'].get('LGBM', {}),
        'CNN': old['metrics'].get('CNN', {}),
        'Fusion_0.7': old['metrics'].get('Fusion_0.7_event', {}),
    }

    # 统计各折入选特征
    from collections import Counter
    cnt = Counter()
    for fi in fold_info:
        cnt.update(fi['selected'])
    res['selected_features'] = {
        'fold_details': fold_info,
        'frequency': dict(cnt.most_common()),
    }
    with open(os.path.join(OUT, 'metrics.json'), 'w', encoding='utf-8') as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2,
                  default=lambda o: o.item() if hasattr(o, 'item') else list(o))
    print('\n结果:', os.path.join(OUT, 'metrics.json'))


if __name__ == '__main__':
    main()
