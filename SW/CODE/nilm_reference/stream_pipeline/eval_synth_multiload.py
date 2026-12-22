"""合成多负载回放评估: 事件检测 + 设备识别 + 活跃列表 + 电量.

评估口径:
  - 事件检测严格指标只统计“检测包络内”的真值事件:
      背景 <= 50 eqW 时保证 4W; 背景 > 50 eqW 时要求 |ΔP|/背景 >= 10%.
    包络外事件单独统计命中/漏检, 不计入严格 P/R/F1.
  - 识别: 对已匹配到真值的检测事件, 用 0.2s 差分特征 + 11 维 LGBM 预测设备,
    统计事件级准确率.
  - 活跃列表/电量: 用预测标签回放 ActiveLoadList, 初始态用 initial_state_probe,
    事件间按活跃列表功率积分得到分项 eqWh, 与真值区间积分比较.

用法:
  python stream_pipeline/eval_synth_multiload.py
"""
from __future__ import annotations

import argparse
import os
import sys
import json
import csv
from collections import defaultdict

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, ROOT, os.path.join(ROOT, 'nilm_algorithm')):
    if p not in sys.path:
        sys.path.insert(0, p)

import new_data_adapter as A          # noqa: E402
import delta_scheme as DS             # noqa: E402

SYNTH_DIR = os.path.join(HERE, 'outputs', 'synth_multiload')
MODEL_DIR = os.path.join(HERE, 'outputs', 'win02_selected',
                         'model_root', 'model')
OUT_DIR = os.path.join(HERE, 'outputs', 'synth_eval')
TOL_S = 2.0
SMALL_BG_W = 50.0
MIN_POWER_W = 4.0
MIN_REL = 0.10


def load_model(model_dir=MODEL_DIR):
    import lightgbm as lgb
    import shutil
    import tempfile
    with open(os.path.join(model_dir, 'feature_names.txt'),
              encoding='utf-8') as fh:
        fcols = [ln.strip() for ln in fh if ln.strip()]
    with open(os.path.join(model_dir, 'labels.txt'), encoding='utf-8') as fh:
        labels = [ln.rstrip('\n').split('\t', 1)[1] for ln in fh if ln.strip()]
    # LightGBM 在 Windows 下不能直接打开含中文的路径，先复制到临时 ASCII 路径
    fd, tmp = tempfile.mkstemp(suffix='.txt')
    os.close(fd)
    try:
        shutil.copy2(os.path.join(model_dir, 'lgbm.txt'), tmp)
        booster = lgb.Booster(model_file=tmp)
    finally:
        os.remove(tmp)
    return booster, fcols, labels


def predict(booster, fcols, labels, feats):
    X = np.array([[float(feats.get(c, 0.0)) for c in fcols]], dtype=np.float64)
    p = np.asarray(booster.predict(X))[0]
    k = int(np.argmax(p))
    return labels[k], float(p[k])


def match_events(gts, dets, tol=TOL_S):
    """贪心匹配同类型事件; 返回 (gt_idx->det_idx, unmatched_gt, unmatched_det)."""
    pairs = {}
    used = set()
    for gi, g in enumerate(sorted(gts, key=lambda x: x['t_s'])):
        best, best_dt = None, None
        for di, d in enumerate(dets):
            if di in used or d.event_type != g['type']:
                continue
            dt = abs(d.t_rel - g['t_s'])
            if dt <= tol and (best_dt is None or dt < best_dt):
                best, best_dt = di, dt
        if best is None:
            continue
        used.add(best)
        pairs[gi] = best
    # 注意: gts 已排序, 但 pairs 的 key 应对应排序后的索引
    unordered_gt = sorted(gts, key=lambda x: x['t_s'])
    unmatched_gt = [i for i in range(len(unordered_gt)) if i not in pairs]
    unmatched_det = [i for i in range(len(dets)) if i not in used]
    return pairs, unmatched_gt, unmatched_det, unordered_gt


def gt_background(intervals, t, device):
    bg = 0.0
    for r in intervals:
        if r['device'] == device:
            continue
        if r['t_on_s'] <= t < r['t_off_s']:
            bg += abs(r['power_eqw'])
    return bg


def in_envelope(power, bg):
    p = abs(power)
    if p < MIN_POWER_W:
        return False
    if bg <= SMALL_BG_W:
        return True
    return p / max(bg, 1.0) >= MIN_REL


def reconcile(mgr, measured_power):
    """残余功率校正: 活跃和明显大于实测总功率时, 从小到大移除陈旧负载."""
    tol = max(10.0, 0.15 * abs(measured_power))
    total = sum(ld.power for ld in mgr.loads)
    for ld in sorted(list(mgr.loads), key=lambda x: x.power):
        if total <= abs(measured_power) + tol:
            break
        mgr.loads.remove(ld)
        total -= ld.power


def integrate_energy_live(events, mgr, total_s):
    """回放事件时逐段积分; 返回 (per-device eqWh, 末态 active 列表)."""
    energy = defaultdict(float)
    last_t = 0.0
    for ev in sorted(events, key=lambda x: x.t_rel):
        dt = max(0.0, ev.t_rel - last_t)
        for ld in mgr.loads:
            energy[ld.device] += ld.power * dt / 3600.0
        last_t = max(last_t, ev.t_rel)
    dt = max(0.0, total_s - last_t)
    for ld in mgr.loads:
        energy[ld.device] += ld.power * dt / 3600.0
    return dict(energy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', default=MODEL_DIR)
    ap.add_argument('--out-dir', default=OUT_DIR)
    args = ap.parse_args()
    booster, fcols, labels = load_model(args.model_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted([f for f in os.listdir(SYNTH_DIR) if f.endswith('.npz')])
    if not files:
        raise SystemExit(f'未找到合成数据: {SYNTH_DIR}')

    all_rows = []
    summary = []
    tp = fp = fn = 0
    out_tp = out_n = 0
    rec_true, rec_pred = [], []

    for fnpz in files:
        name = os.path.splitext(fnpz)[0]
        rec = A.load_new_npz(os.path.join(SYNTH_DIR, fnpz))
        t0 = float(rec['ts'][0])
        total_s = float(rec['ts'][-1] - t0)
        gt = pd.read_csv(os.path.join(SYNTH_DIR, f'{name}_events.csv'))
        gt = gt.to_dict('records')
        intervals = pd.read_csv(os.path.join(
            SYNTH_DIR, f'{name}_intervals.csv')).to_dict('records')

        dets, info = DS.detect_events(rec)
        for d in dets:
            d.t_rel = float(d.timestamp - t0)

        gt_all = [g for g in gt if int(g.get('initial', 0)) == 0]
        for g in gt_all:
            g['t_s'] = float(g['t_s'])
            g['power_eqw'] = float(g['power_eqw'])
            g['bg'] = gt_background(intervals, g['t_s'], g['device'])
            g['env'] = in_envelope(g['power_eqw'], g['bg'])

        pairs, un_gt, un_det, gt_sorted = match_events(gt_all, dets)
        env_idx = set(i for i, g in enumerate(gt_sorted) if g['env'])
        hit_env = sum(1 for i in pairs if i in env_idx)
        hit_out = sum(1 for i in pairs if i not in env_idx)
        miss_env = [i for i in un_gt if i in env_idx]
        miss_out = [i for i in un_gt if i not in env_idx]
        tp += hit_env
        fn += len(miss_env)
        fp += len(un_det)
        out_tp += hit_out
        out_n += hit_out + len(miss_out)

        # 识别: 对匹配到真值的事件做预测
        for gi, di in pairs.items():
            g = gt_sorted[gi]
            if not g['env']:
                continue
            try:
                s = DS.extract_event_sample(rec, dets[di], need_wave=False)
            except Exception:
                s = None
            if s is None:
                continue
            pred, conf = predict(booster, fcols, labels, s['feats'])
            rec_true.append(g['device'])
            rec_pred.append(pred)
            all_rows.append(dict(scenario=name, t_s=round(g['t_s'], 2),
                                 type=g['type'], truth=g['device'],
                                 pred=pred, confidence=round(conf, 3),
                                 delta_p=round(float(dets[di].delta_p), 1),
                                 env=int(g['env'])))

        # 初始态 + 活跃列表 + 电量
        mgr = DS.ActiveLoadList()
        probe = DS.initial_state_probe(rec, events=dets)
        init_label = None
        if probe is not None:
            init_label, init_conf = predict(booster, fcols, labels,
                                            probe['feats'])
            mgr.seed(init_label, probe['power'], 0.0, init_conf)
        pred_energy = defaultdict(float)
        last_t = 0.0
        for d in sorted(dets, key=lambda x: x.t_rel):
            dt = max(0.0, d.t_rel - last_t)
            for ld in mgr.loads:
                pred_energy[ld.device] += ld.power * dt / 3600.0
            last_t = max(last_t, d.t_rel)
            s = DS.extract_event_sample(rec, d, need_wave=False)
            if s is None:
                continue
            pred, conf = predict(booster, fcols, labels, s['feats'])
            mgr.update(d.event_type, d.t_rel, d.delta_p, pred, conf)
            reconcile(mgr, d.post_p)
        dt = max(0.0, total_s - last_t)
        for ld in mgr.loads:
            pred_energy[ld.device] += ld.power * dt / 3600.0
        pred_energy = dict(pred_energy)

        # 真值电量
        gt_energy = defaultdict(float)
        for r in intervals:
            gt_energy[r['device']] += float(r['energy_eqwh'])
        gt_total = sum(gt_energy.values())
        pred_total = sum(pred_energy.values())
        rel_total = abs(pred_total - gt_total) / max(gt_total, 1e-9)
        per_dev = []
        for dev in sorted(set(gt_energy) | set(pred_energy)):
            gv = gt_energy.get(dev, 0.0)
            pv = pred_energy.get(dev, 0.0)
            per_dev.append(dict(device=dev, gt_eqwh=round(gv, 3),
                                pred_eqwh=round(pv, 3),
                                rel_err=round(abs(pv - gv) / max(gv, 1e-9), 3)))
        final_gt = sorted([x['device'] for x in intervals
                           if x['t_on_s'] <= total_s < x['t_off_s']])
        final_state = sorted([ld.device for ld in mgr.loads])

        summary.append(dict(
            scenario=name, total_s=round(total_s, 1),
            n_gt=len(gt_all), n_env=len(env_idx), n_det=len(dets),
            tp_env=hit_env, fn_env=len(miss_env), fp=len(un_det),
            out_env_hit=hit_out, out_env_total=hit_out + len(miss_out),
            init_label=init_label,
            final_pred=final_state,
            final_gt=final_gt,
            energy_gt_eqwh=round(gt_total, 3),
            energy_pred_eqwh=round(pred_total, 3),
            energy_rel_err=round(rel_total, 3),
            per_device=per_dev,
        ))

    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    acc = (sum(1 for a, b in zip(rec_true, rec_pred) if a == b) /
           len(rec_true)) if rec_true else 0.0

    print('=' * 72)
    print(f'场景 {len(files)}')
    print(f'[包络内事件] TP={tp} FP={fp} FN={fn}  '
          f'Precision={prec:.3f} Recall={rec:.3f} F1={f1:.3f}')
    print(f'[包络外事件] 命中={out_tp}/{out_n} (不计入严格 P/R)')
    print(f'[设备识别] 事件级 acc={acc:.3f} ({len(rec_true)} 个已匹配包络内事件)')
    print('\n场景明细:')
    for s in summary:
        print(f"  {s['scenario']:24s} GT={s['n_gt']:2d} 包络内={s['n_env']:2d} "
              f"TP={s['tp_env']} FN={s['fn_env']} FP={s['fp']} "
              f"包络外={s['out_env_hit']}/{s['out_env_total']} "
              f"识别acc? 电量误差={s['energy_rel_err']:.3f}")
    print('\n分场景电量/末态:')
    for s in summary:
        print(f"  {s['scenario']:24s} 电量 GT={s['energy_gt_eqwh']:.2f} "
              f"PRED={s['energy_pred_eqwh']:.2f} eqWh | "
              f"末态 PRED={s['final_pred']} GT={s['final_gt']}")

    with open(os.path.join(args.out_dir, 'synth_metrics.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(dict(event=dict(tp=tp, fp=fp, fn=fn, precision=prec,
                                  recall=rec, f1=f1),
                       out_envelope=dict(hit=out_tp, total=out_n),
                       recognition=dict(accuracy=acc, n=len(rec_true)),
                       scenarios=summary), fh, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out_dir, 'synth_events.csv'), 'w',
              newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=list(all_rows[0].keys()) if all_rows
                           else ['scenario'])
        w.writeheader()
        w.writerows(all_rows)
    print(f'\n结果已写入 {args.out_dir}')


if __name__ == '__main__':
    main()
