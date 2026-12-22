"""差分信号方案原型: 数据集构建 + LGBM/CNN 训练评估 + 活跃列表回放.

流程:
  1. 95 个新数据录制 -> v5+RMS 检测 -> 事件级差分特征(60维) + 144点差分波形;
  2. 按录制分组 5 折 CV 训练 LGBM / 1DCNN, 输出事件级 + 录制级指标;
  3. 与 v6 区间绝对量基线对比; 回放活跃负载列表并统计更新动作.

用法: python stream_pipeline/train_delta_models.py
"""
from __future__ import annotations

import os
import sys
import csv
import json
import glob
import time
import argparse

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT, os.path.join(ROOT, 'nilm_algorithm')):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import config as C
import new_data_adapter as A
import delta_scheme as DS
import eval_new_data as E
from sklearn.metrics import (accuracy_score, f1_score,
                             classification_report, confusion_matrix)

OUT_DIR = os.path.join(HERE, 'outputs', 'delta_proto')
MODEL_DIR = os.path.join(OUT_DIR, 'model_root', 'model')
V6_MODEL_DIR = os.path.join(ROOT, 'nilm_algorithm', 'models', 'saved',
                            'new_lgbm_cnn_v6_device')
V6_METRICS = os.path.join(ROOT, 'nilm_algorithm', 'outputs',
                          'new_lgbm_cnn_v6_device', 'v2_metrics.json')


def load_v6_labels():
    labels = []
    with open(os.path.join(V6_MODEL_DIR, 'labels.txt'), encoding='utf-8') as fh:
        for line in fh:
            if line.strip():
                labels.append(line.rstrip('\n').split('\t', 1)[1])
    return labels


def detection_compare():
    """v5 与 v5+RMS 在 95 个文件上的弱真值事件检测对比."""
    det = DS.build_detector()
    files = A.iter_new_files()
    out = {}
    for use_rms in (False, True):
        tp = fp = fn = 0
        idle_files = idle_fp = 0
        mode_gt = mode_hit = mode_extra = 0
        for path in files:
            rec = A.load_new_npz(path)
            ok, _ = A.check_alignment_new(rec['ts'], rec['v'], rec['i'])
            if not ok:
                continue
            evs, _info = DS.detect_events(rec, det, use_rms=use_rms)
            gts = A.file_events(rec)
            cat = E.classify(rec)
            if cat == 'event':
                pairs, fns, fps = E.match(gts, evs, tol=2.0)
                tp += len(pairs)
                fn += len(fns)
                fp += len(fps)
            elif cat == 'idle':
                idle_files += 1
                idle_fp += len(evs)
            elif cat == 'mode':
                sw = [g for g in gts if g['type'] == 'switch']
                pairs, fns, fps = E.match(sw, evs, tol=2.0)
                mode_gt += len(sw)
                mode_hit += len(pairs)
                mode_extra += len(fps)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec_ = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec_ / (prec + rec_) if prec + rec_ else 0.0
        out['v5' if not use_rms else 'v5+rms'] = dict(
            tp=tp, fp=fp, fn=fn, precision=prec, recall=rec_, f1=f1,
            idle_files=idle_files, idle_fp=idle_fp,
            mode_gt=mode_gt, mode_hit=mode_hit, mode_extra=mode_extra)
    print('\n[事件检测对比] v5 vs v5+RMS')
    for k, v in out.items():
        print(f"  {k:7s}: TP={v['tp']} FP={v['fp']} FN={v['fn']} "
              f"P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f} | "
              f"idle误报={v['idle_fp']}/{v['idle_files']} | "
              f"mode命中={v['mode_hit']}/{v['mode_gt']} 额外={v['mode_extra']}")
    return out


def build_event_dataset(use_rms: bool = True):
    """遍历可作识别的录制, 构建事件级差分数据集."""
    det = DS.build_detector()
    labels = load_v6_labels()
    label2id = {lab: i for i, lab in enumerate(labels)}
    fcols = DS.feature_names()
    rows, waves = [], []
    files = A.iter_new_files()
    skipped = []
    for idx, f in enumerate(files, 1):
        rec = A.load_new_npz(f)
        meta = rec['meta']
        if not A.is_load_file(meta):
            continue
        action = meta.get('action') or ''
        if ('进入' in action and '模式' in action) or \
                ('到达' in action and '保温' in action):
            continue
        lab = DS.device_label(A.label_of(meta))
        if lab not in label2id:
            continue
        evs, info = DS.detect_events(rec, det, use_rms=use_rms)
        n_ok = 0
        for ev in evs:
            s = DS.extract_event_sample(rec, ev, need_wave=True)
            if s is None:
                continue
            row = {
                'file': os.path.basename(f), 'label': lab,
                'label_id': label2id[lab],
                'event_type': ev.event_type,
                'delta_p': float(ev.delta_p),
                'delta_rms': float(ev.delta_rms),
                't_rel': float(ev.timestamp - rec['ts'][0]),
                'bin_index': int(ev.bin_index),
                'det_method': ev.detection_method,
            }
            row.update(s['feats'])
            rows.append(row)
            waves.append(s['wave'])
            n_ok += 1
        if n_ok == 0:
            skipped.append((os.path.basename(f), lab, len(evs)))
        if idx % 20 == 0 or idx == len(files):
            print(f'  ... {idx}/{len(files)} 文件, 累计事件 {len(rows)}')

    df = pd.DataFrame(rows)
    wav = np.asarray(waves, dtype=np.float32)
    os.makedirs(OUT_DIR, exist_ok=True)
    df.to_csv(os.path.join(OUT_DIR, 'events_delta.csv'),
              index=False, encoding='utf-8-sig')
    np.save(os.path.join(OUT_DIR, 'wave_delta.npy'), wav)
    print(f'事件数据集: {len(df)} 事件 / {df["file"].nunique()} 文件 / '
          f'{df["label"].nunique()} 类; 无有效事件跳过 {len(skipped)} 文件')
    if skipped:
        print('  跳过明细:', skipped[:10])
    print('  事件类型分布:', df['event_type'].value_counts().to_dict())
    print('  类别事件数:\n',
          df.groupby('label')['file'].nunique().sort_values(ascending=False).to_string())
    return df, wav, fcols, labels


def event_metrics(y, proba, name, mask=None):
    if mask is not None:
        y = y[mask]
        proba = proba[mask]
    present = sorted(set(y.tolist()))
    yp = np.argmax(proba, axis=1)
    m = {
        'accuracy': float(accuracy_score(y, yp)),
        'f1_macro': float(f1_score(y, yp, average='macro',
                                   labels=present, zero_division=0)),
        'f1_weighted': float(f1_score(y, yp, average='weighted',
                                      labels=present, zero_division=0)),
        'n_events': int(len(y)),
    }
    print(f'{name:16s} 事件级: acc={m["accuracy"]:.4f} '
          f'F1m={m["f1_macro"]:.4f} F1w={m["f1_weighted"]:.4f} '
          f'({m["n_events"]} 事件)')
    return m


def recording_metrics(df, y, proba, file_eval, name):
    rows = []
    for f, g in df.groupby('file'):
        if not file_eval.get(f, False):
            continue
        idx = g.index.values
        p = proba[idx].mean(axis=0)
        rows.append((f, int(y[idx[0]]), int(np.argmax(p)), p))
    rt = np.array([r[1] for r in rows])
    rp = np.array([r[2] for r in rows])
    labs = sorted(set(rt.tolist()))
    m = {
        'accuracy': float(accuracy_score(rt, rp)),
        'f1_macro': float(f1_score(rt, rp, average='macro',
                                   labels=labs, zero_division=0)),
        'f1_weighted': float(f1_score(rt, rp, average='weighted',
                                      labels=labs, zero_division=0)),
        'n_rec': len(rows),
    }
    print(f'{name:16s} 录制级: acc={m["accuracy"]:.4f} '
          f'F1m={m["f1_macro"]:.4f} F1w={m["f1_weighted"]:.4f} '
          f'({m["n_rec"]} 录制)')
    return m, rows


def replay_active_list(df, proba, labels, name='Fusion',
                       initial_info=None):
    """用 OOF 预测逐文件回放活跃负载列表更新; initial_info 为初始探测种子."""
    action_cnt = {}
    leftover = 0
    off_files = 0
    off_empty = 0
    per_file = []
    for f, g in df.groupby('file'):
        g = g.sort_values('t_rel')
        mgr = DS.ActiveLoadList()
        if initial_info and f in initial_info:
            seed = initial_info[f]
            mgr.seed(seed['label'], seed['power'], seed['t'],
                     seed.get('confidence', 1.0))
        for idx, row in g.iterrows():
            pred = labels[int(np.argmax(proba[idx]))]
            conf = float(np.max(proba[idx]))
            info = mgr.update(row['event_type'], float(row['t_rel']),
                              float(row['delta_p']), pred, conf)
            action_cnt[info['action']] = action_cnt.get(info['action'], 0) + 1
        if len(mgr.loads) > 0:
            leftover += 1
            per_file.append((f, [(e.device, round(e.power, 1)) for e in mgr.loads]))
        evs = g['event_type'].tolist()
        if evs and evs[-1] == 'off':
            off_files += 1
            if not mgr.loads:
                off_empty += 1
    print(f'\n[活跃负载列表回放 {name}] 动作统计: {action_cnt}; '
          f'末态非空文件 {leftover}; '
          f'末事件为off且列表清空 {off_empty}/{off_files}')
    if per_file:
        print('  末态非空样例:', per_file[:8])
    return dict(actions=action_cnt, leftover_files=leftover,
                off_end_files=off_files, off_end_cleared=off_empty,
                leftover_detail=per_file[:20])


def compute_initial_probes(df):
    """对所有含事件的录制做上电初始稳态探测."""
    path_map = {os.path.basename(p): p for p in A.iter_new_files()}
    probes = {}
    for f, g in df.groupby('file'):
        path = path_map.get(f)
        if path is None:
            continue
        rec = A.load_new_npz(path)
        evs = [{'event_type': r['event_type'],
                'bin_index': int(r['bin_index']),
                'delta_p': float(r['delta_p'])}
               for _, r in g.sort_values('t_rel').iterrows()]
        sample = DS.initial_state_probe(rec, events=evs)
        if sample is not None:
            probes[f] = sample
    return probes


def _load_model(model_dir, fcols):
    import tempfile
    import shutil
    import lightgbm as lgb
    fd, tmp = tempfile.mkstemp(suffix='.txt')
    os.close(fd)
    shutil.copy2(os.path.join(model_dir, 'lgbm.txt'), tmp)
    booster = lgb.Booster(model_file=tmp)
    os.remove(tmp)
    from tensorflow import keras
    fd, tmp = tempfile.mkstemp(suffix='.keras')
    os.close(fd)
    shutil.copy2(os.path.join(model_dir, 'cnn1d_3cyc.keras'), tmp)
    cnn = keras.models.load_model(tmp, compile=False)
    os.remove(tmp)
    return booster, cnn


def predict_probes(model_dir, probes, labels, fcols, fusion_w=0.7):
    """用保存的全量模型预测初始探测样本的标签."""
    if not probes:
        return {}
    booster, cnn = _load_model(model_dir, fcols)
    files = list(probes.keys())
    X = np.array([[probes[f]['feats'][c] for c in fcols]
                  for f in files], dtype=np.float64)
    W = np.array([probes[f]['wave'] for f in files], dtype=np.float32)[..., None]
    p_l = np.asarray(booster.predict(X), dtype=np.float64)
    p_c = np.asarray(cnn.predict(W, verbose=0), dtype=np.float64)
    p = fusion_w * p_l + (1.0 - fusion_w) * p_c
    out = {}
    for i, f in enumerate(files):
        idx = int(np.argmax(p[i]))
        out[f] = dict(label=labels[idx], confidence=float(p[i, idx]),
                      power=probes[f]['power'], t=probes[f]['t'])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=150)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--no-rms', action='store_true')
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    print('=' * 64)
    print('步骤0: 事件检测 v5 vs v5+RMS 对比')
    det_cmp = detection_compare()

    print('\n' + '=' * 64)
    print('步骤1: 构建事件级差分数据集')
    df, waves, fcols, labels = build_event_dataset(use_rms=not args.no_rms)
    if df.empty:
        raise SystemExit('无有效事件样本')
    label2id = {lab: i for i, lab in enumerate(labels)}
    # 仅保留有效标签
    mask = df['label'].isin(label2id).values
    if not mask.all():
        df = df[mask].reset_index(drop=True)
        waves = waves[mask]
    df['label_id'] = df['label'].map(label2id).astype(int)

    # 覆盖 T 的标签空间为设备级 18 类
    T = DS.get_T()
    T.LABELS = list(labels)
    T.LABEL2ID = dict(label2id)
    T.ID2LABEL = {i: lab for lab, i in label2id.items()}
    T.NUM_CLASSES = len(labels)
    T.CHARGER_MERGE = {}

    y = df['label_id'].values.astype(np.int32)
    present = sorted(set(y.tolist()))
    file_label = df.groupby('file')['label'].first().to_dict()
    fold_map = T.assign_folds(file_label, args.folds, seed=42)
    df['fold'] = df['file'].map(fold_map)
    print(f'事件 {len(df)}, 文件 {len(file_label)}, 类别 {len(present)}')

    # 与 v6 录制级口径一致: 某文件的标签在所有训练折中都不存在时不可评估
    labels_tr_by_fold = {}
    for k in range(args.folds):
        tr_files = [f for f, fk in fold_map.items() if fk != k]
        labels_tr_by_fold[k] = set(file_label[f] for f in tr_files)
    file_eval = {f: file_label[f] in labels_tr_by_fold[fold_map[f]]
                 for f in file_label}
    ev_eval = df['file'].map(file_eval).values
    df['evaluable'] = ev_eval
    print(f'可评估事件 {int(ev_eval.sum())}/{len(df)}, '
          f'可评估录制 {sum(file_eval.values())}/{len(file_eval)}')

    print('\n步骤2: LGBM 分组 CV')
    t0 = time.time()
    oof_l, _ = T.run_lgbm_group(df[['file', 'label_id'] + fcols + ['fold']],
                                fcols, args.folds, fold_map, seed=42)
    print(f'  耗时 {time.time() - t0:.1f}s')
    res = {}
    res['LGBM'] = event_metrics(y, oof_l, 'LGBM', mask=ev_eval)

    print('\n步骤3: 1DCNN 分组 CV (单周期 144 点差分波形)')
    t0 = time.time()
    oof_c, _ = T.run_cnn_group(df[['file', 'label', 'label_id', 'fold']],
                               waves, args.folds, args.epochs,
                               fold_map, mode='3cyc', seed=42)
    print(f'  耗时 {time.time() - t0:.1f}s')
    res['CNN'] = event_metrics(y, oof_c, 'CNN', mask=ev_eval)

    print('\n步骤4: 加权融合 (LGBM + CNN)')
    best_oof = None
    for w in (0.5, 0.7, 0.8):
        p = w * oof_l + (1.0 - w) * oof_c
        nm = f'Fusion_{w:.1f}'
        me = event_metrics(y, p, nm, mask=ev_eval)
        res[nm + '_event'] = me
        mr, rows = recording_metrics(df, y, p, file_eval, nm)
        res[nm + '_rec'] = mr
        if w == 0.7:
            best_oof = p
    yp = np.argmax(best_oof, axis=1)
    y_eval, yp_eval = y[ev_eval], yp[ev_eval]
    present = sorted(set(y_eval.tolist()))
    print('\n融合(0.7/0.3)事件级分类报告:')
    labs = [labels[i] for i in present]
    print(classification_report(y_eval, yp_eval, labels=present,
                                target_names=labs, zero_division=0))

    # 与 v6 录制级基线对比
    v6m = json.load(open(V6_METRICS, encoding='utf-8'))
    v6_best = v6m['results'].get('Fusion_single_0.7', {})
    res['v6_baseline_recording'] = v6_best
    print(f"\n[v6 区间绝对量基线 录制级] "
          f"acc={v6_best.get('accuracy', 0):.4f} "
          f"F1m={v6_best.get('f1_macro', 0):.4f} "
          f"F1w={v6_best.get('f1_weighted', 0):.4f}")

    print('\n步骤5: 活跃负载列表回放 (无上电初始化, 基线)')
    act = replay_active_list(df, best_oof, labels, 'Fusion_0.7')
    # 用真值标签回放, 隔离识别误差影响
    truth_proba = np.zeros((len(df), len(labels)), dtype=np.float64)
    for i, v in enumerate(y):
        truth_proba[i, v] = 1.0
    replay_active_list(df, truth_proba, labels, 'TruthLabel')

    # 保存模型 (全量训练)
    print('\n步骤6: 全量训练并保存模型')
    T.CFG.MODEL_DIR = os.path.join(OUT_DIR, 'model_root')
    T.save_final_v2(df, waves, fcols, args.epochs, OUT_DIR, fold_map,
                    tag='model', cnn_modes=('3cyc',), seed=42)

    print('\n步骤7: 上电初始稳态探测 + 活跃列表初始化')
    probes = compute_initial_probes(df)
    print(f'  触发初始探测的文件 {len(probes)}/{df["file"].nunique()}')
    first_type = (df.sort_values('t_rel').groupby('file')['event_type']
                  .first().to_dict())
    off_first = sorted(f for f, t in first_type.items() if t == 'off')
    hit_off = [f for f in off_first if f in probes]
    print(f'  首事件为 off 的文件 {len(off_first)} 个, 初始探测命中 {len(hit_off)} 个')
    for f in off_first:
        if f in probes:
            print(f'    [命中] {f} 初始功率={probes[f]["power"]:.1f} eqW '
                  f'窗口={probes[f]["probe_bins"]} bins')
        else:
            print(f'    [未命中] {f}')

    # 初始探测识别: 用保存的全量模型
    pred_init = predict_probes(MODEL_DIR, probes, labels, fcols)
    truth_init = {f: {'label': file_label[f], 'power': probes[f]['power'],
                      't': probes[f]['t'], 'confidence': 1.0}
                  for f in probes}
    if probes:
        ok = sum(1 for f in probes if pred_init[f]['label'] == file_label[f])
        print(f'  初始探测识别(全量模型): 正确 {ok}/{len(probes)} '
              f'= {ok / len(probes):.3f}')
        for f in sorted(probes):
            p = pred_init[f]
            mark = 'OK' if p['label'] == file_label[f] else 'ERR'
            print(f'    {mark} {f}: 真值={file_label[f]} 预测={p["label"]} '
                  f'({p["confidence"]:.2f}) 功率={p["power"]:.1f}')

    # 加入初始探测后回放 (模型预测标签 / 真值标签)
    act_init_model = replay_active_list(
        df, best_oof, labels, 'Fusion_0.7+InitModel', initial_info=pred_init)
    act_init_truth = replay_active_list(
        df, truth_proba, labels, 'TruthLabel+InitTruth', initial_info=truth_init)

    summary = dict(detection_compare=det_cmp, metrics=res,
                   active_list=act,
                   active_list_init_model=act_init_model,
                   active_list_init_truth=act_init_truth,
                   initial_probe=dict(
                       n_probed=len(probes),
                       n_off_first=len(off_first),
                       n_off_first_hit=len(hit_off),
                       n_correct=sum(1 for f in probes
                                     if pred_init[f]['label'] == file_label[f]),
                       details={f: {'truth': file_label[f],
                                    'pred': pred_init[f]['label'],
                                    'conf': pred_init[f]['confidence'],
                                    'power': probes[f]['power'],
                                    'probe_bins': probes[f]['probe_bins']}
                                for f in probes}),
                   n_events=int(len(df)), n_files=int(df['file'].nunique()),
                   fcols=fcols, labels=labels)
    with open(os.path.join(OUT_DIR, 'delta_metrics.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)
    df.to_csv(os.path.join(OUT_DIR, 'events_delta.csv'),
              index=False, encoding='utf-8-sig')
    np.save(os.path.join(OUT_DIR, 'wave_delta.npy'), waves)
    print('\n完成, 结果目录:', OUT_DIR)


if __name__ == '__main__':
    main()
