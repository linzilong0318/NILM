"""0.5 s 差分窗下 V-I 轨迹 CNN 与单周期 CNN 对比实验.

- 事件集合沿用 delta_proto/events_delta.csv
- 0.5 s 窗: pre=[ev-1.5s, ev-1.0s), post=[ev+1.0s, ev+1.5s)
- V-I 轨迹: 后窗电压 v_ref 与定向差分电流 i_diff 的 128x128 轨迹图
- 单周期 CNN: 同一 0.5 s 差分波形取 1 个工频周期 (144 点)
- 两者使用相同的按录制分组 5 折 CV 与事件/录制级指标
"""
from __future__ import annotations

import os
import sys
import json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, ROOT, os.path.join(ROOT, 'nilm_algorithm')):
    if p not in sys.path:
        sys.path.insert(0, p)

import config as C
import new_data_adapter as A
import delta_scheme as DS
import train_delta_models as TD
from nilm_algorithm.feature_extraction.vi_trajectory import vi_trajectory_image

T = DS.get_T()
OUT = os.path.join(HERE, 'outputs', 'vi_05_compare')
os.makedirs(OUT, exist_ok=True)

SETTLE_BINS = 10          # 1 s
HALF_WIN_BINS = 5         # 0.5 s
PERIOD = A.PERIOD
IMG = 128


def load_labels():
    p = os.path.join(HERE, 'outputs', 'delta_proto', 'model_root', 'model',
                     'labels.txt')
    labels = []
    with open(p, encoding='utf-8') as fh:
        for line in fh:
            if line.strip():
                labels.append(line.rstrip('\n').split('\t', 1)[1])
    return labels


def build_05_dataset():
    df = pd.read_csv(os.path.join(HERE, 'outputs', 'delta_proto',
                                  'events_delta.csv'))
    labels = load_labels()
    label2id = {lab: i for i, lab in enumerate(labels)}
    files = {os.path.basename(p): p for p in A.iter_new_files()}
    rows, imgs, waves = [], [], []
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
            if pre_e - pre_s < 2 or post_e - post_s < 2:
                skipped += 1
                continue
            pre_s = max(0, pre_s)
            post_e = min(total_bins, post_e)
            if pre_e - pre_s < 2 or post_e - post_s < 2:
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
            if n < PERIOD * 5:
                skipped += 1
                continue
            v_ref = vq[:n] - vq[:n].mean()
            sign = 1.0 if r['event_type'] == 'on' else -1.0
            i_diff = sign * (iq[:n] - ip[:n])
            i_diff -= i_diff.mean()
            img = vi_trajectory_image(v_ref, i_diff, IMG)
            wave, _amp = T.aligned_wave(v_ref, i_diff, cycles=1)
            row = r.to_dict()
            row['label_id'] = int(label2id[row['label']])
            row['n_cycles'] = n // PERIOD
            rows.append(row)
            imgs.append(img.astype(np.float32))
            waves.append(wave.astype(np.float32))
    df2 = pd.DataFrame(rows).reset_index(drop=True)
    imgs = np.asarray(imgs, dtype=np.float32)
    waves = np.asarray(waves, dtype=np.float32)
    print(f'0.5s 事件样本: {len(df2)} / 跳过 {skipped}; '
          f'文件 {df2["file"].nunique()} 类 {df2["label"].nunique()}')
    print(f'窗口周期数: min={df2["n_cycles"].min()} '
          f'median={df2["n_cycles"].median()} max={df2["n_cycles"].max()}')
    np.save(os.path.join(OUT, 'vi_images.npy'), imgs)
    np.save(os.path.join(OUT, 'waves.npy'), waves)
    df2.to_csv(os.path.join(OUT, 'events_05.csv'),
               index=False, encoding='utf-8-sig')
    return df2, imgs, waves, labels


def build_cnn2d(input_size=IMG, n_cls=18):
    from tensorflow import keras
    inp = keras.Input((input_size, input_size, 1))
    x = keras.layers.Conv2D(8, 5, padding='same', activation='relu')(inp)
    x = keras.layers.MaxPooling2D(2)(x)
    x = keras.layers.Conv2D(16, 3, padding='same', activation='relu')(x)
    x = keras.layers.MaxPooling2D(2)(x)
    x = keras.layers.Conv2D(32, 3, padding='same', activation='relu')(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dense(32, activation='relu')(x)
    x = keras.layers.Dropout(0.4)(x)
    out = keras.layers.Dense(n_cls, activation='softmax')(x)
    return keras.Model(inp, out)


def run_cnn2d_group(df, imgs, n_splits, epochs, fold_map, seed=42):
    import tensorflow as tf
    from tensorflow import keras
    df = df.copy()
    df['fold'] = df['file'].map(fold_map)
    y = df['label_id'].values.astype(np.int32)
    files = df['file'].values
    n_win = df.groupby('file')['file'].transform('size').values
    file_label = df.groupby('file')['label'].first().to_dict()
    oof = np.zeros((len(df), 18), dtype=np.float64)

    for k in range(n_splits):
        tr = (df['fold'] != k).values
        te = (df['fold'] == k).values
        files_tr = sorted(set(files[tr]))
        lab_count = {}
        for f in files_tr:
            lab = file_label[f]
            lab_count[lab] = lab_count.get(lab, 0) + 1
        n_lab, n_file = len(lab_count), len(files_tr)
        cw_lab = {lab: n_file / (n_lab * c)
                  for lab, c in lab_count.items()}
        w_win = np.array([cw_lab[file_label[f]] / n_win[tr][files[tr] == f][0]
                          for f in files[tr]])
        w_tr = w_win
        tf.keras.backend.clear_session()
        tf.random.set_seed(seed + k)
        model = build_cnn2d()
        model.compile(optimizer=keras.optimizers.Adam(learning_rate=5e-4),
                      loss='sparse_categorical_crossentropy',
                      metrics=['accuracy'])
        model.fit(imgs[tr][..., None], y[tr], batch_size=32,
                  epochs=epochs, verbose=0, sample_weight=w_win,
                  callbacks=[keras.callbacks.EarlyStopping(
                      monitor='loss', patience=20, restore_best_weights=True,
                      verbose=0)])
        oof[te] = model.predict(imgs[te][..., None], verbose=0)
    return oof


def main():
    labels = load_labels()
    T.LABELS = list(labels)
    T.LABEL2ID = {lab: i for i, lab in enumerate(labels)}
    T.ID2LABEL = {i: lab for lab, i in T.LABEL2ID.items()}
    T.NUM_CLASSES = len(labels)
    T.CHARGER_MERGE = {}

    df, imgs, waves, labels = build_05_dataset()
    y = df['label_id'].values.astype(np.int32)
    file_label = df.groupby('file')['label'].first().to_dict()
    fold_map = T.assign_folds(file_label, 5, seed=42)
    df['fold'] = df['file'].map(fold_map)

    labels_tr_by_fold = {}
    for k in range(5):
        tr_files = [f for f, fk in fold_map.items() if fk != k]
        labels_tr_by_fold[k] = set(file_label[f] for f in tr_files)
    file_eval = {f: file_label[f] in labels_tr_by_fold[fold_map[f]]
                 for f in file_label}
    ev_eval = df['file'].map(file_eval).values
    print(f'可评估事件 {int(ev_eval.sum())}/{len(df)}, '
          f'可评估录制 {sum(file_eval.values())}/{len(file_eval)}')

    res = {'per_seed': []}
    seeds = [42, 43, 44]
    for sd in seeds:
        print(f'\n===== seed {sd} =====')
        print('[1D CNN] 0.5s 单周期 144 点')
        oof_1d, _ = T.run_cnn_group(
            df[['file', 'label', 'label_id', 'fold']], waves, 5, 120,
            fold_map, mode='3cyc', seed=sd)
        m1e = TD.event_metrics(y, oof_1d, 'CNN1D_05', mask=ev_eval)
        m1r = TD.recording_metrics(df, y, oof_1d, file_eval,
                                   'CNN1D_05')[0]

        print('[2D CNN] 0.5s V-I 轨迹 128x128')
        oof_2d = run_cnn2d_group(df, imgs, 5, 120, fold_map, seed=sd)
        m2e = TD.event_metrics(y, oof_2d, 'CNN2D_05', mask=ev_eval)
        m2r = TD.recording_metrics(df, y, oof_2d, file_eval,
                                   'CNN2D_05')[0]
        res['per_seed'].append(dict(seed=sd, cnn1d_event=m1e,
                                    cnn1d_rec=m1r, cnn2d_event=m2e,
                                    cnn2d_rec=m2r))

    def avg(key_sub):
        vals = [r[key_sub] for r in res['per_seed']]
        out = {}
        for k in ('accuracy', 'f1_macro', 'f1_weighted'):
            out[k] = float(np.mean([v[k] for v in vals]))
            out[k + '_std'] = float(np.std([v[k] for v in vals]))
        return out

    res['CNN1D_05_event_mean'] = avg('cnn1d_event')
    res['CNN1D_05_rec_mean'] = avg('cnn1d_rec')
    res['CNN2D_05_event_mean'] = avg('cnn2d_event')
    res['CNN2D_05_rec_mean'] = avg('cnn2d_rec')
    print('\n===== 多 seed 平均 =====')
    for k in ('CNN1D_05_event_mean', 'CNN1D_05_rec_mean',
              'CNN2D_05_event_mean', 'CNN2D_05_rec_mean'):
        print(k, res[k])

    # 2s 单周期基线 (已有差分原型数据)
    old = json.load(open(os.path.join(HERE, 'outputs', 'delta_proto',
                                      'delta_metrics.json'), encoding='utf-8'))
    res['CNN1D_2s_event_baseline'] = old['metrics'].get('CNN', {})
    print('\n[2s 单周期基线]', res['CNN1D_2s_event_baseline'])

    with open(os.path.join(OUT, 'metrics.json'), 'w', encoding='utf-8') as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2,
                  default=lambda o: o.item() if hasattr(o, 'item') else list(o))
    print('\n结果:', os.path.join(OUT, 'metrics.json'))


if __name__ == '__main__':
    main()
