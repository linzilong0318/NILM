"""新采集数据 (95 个单支线 npz) 事件检测回放评估.

以 LoadStatus 脉冲为弱真值:
    0=开, 1=关, 16/2=模式切换 (只比时间), 18=加热时段 (不视为投切事件)

文件分三类:
    event  : 含 0/1 脉冲, 统计 P/R 与时间误差
    idle   : 待机/稳态文件且无脉冲, 检出即误报 (GT 为空)
    mode   : 仅含 16/2/18 脉冲, 单独统计模式切换匹配, 其余检出单独列出
    unscored: 有开关动作但无任何脉冲标注, 无法评估

用法: python stream_pipeline/eval_new_data.py
"""
from __future__ import annotations

import os
import sys
import csv

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from new_data_adapter import (  # noqa: E402
    iter_new_files, load_new_npz, file_events, check_alignment_new,
    POWER_SCALE, FS, BIN,
)
from nilm_algorithm.multi_load.event_detector_v5 import MultiLoadEventDetector  # noqa: E402

TOL_S = 2.0          # 弱真值脉冲与检测事件的时间匹配容差
OUT_CSV = os.path.join(HERE, 'outputs', 'metrics', 'eval_new_data.csv')


def classify(rec) -> str:
    """按动作类型与 LS 脉冲给文件分类."""
    ev = file_events(rec)
    has_onoff = any(e['type'] in ('on', 'off') for e in ev)
    has_mode = any(e['type'] == 'switch' for e in ev)
    at = rec['meta']['action_type']
    if has_onoff:
        return 'event'
    if has_mode:
        return 'mode'
    if at in ('standby', 'steady'):
        return 'idle'
    return 'unscored'


def match(gts, dets, tol=TOL_S):
    """贪心时间匹配; 返回 (tp列表[(gt,det)], fn列表, fp列表)."""
    used = [False] * len(dets)
    pairs, fn = [], []
    for g in sorted(gts, key=lambda x: x['t']):
        best, best_dt = None, None
        for j, d in enumerate(dets):
            if used[j]:
                continue
            if g['type'] == 'on' and d.event_type != 'on':
                continue
            if g['type'] == 'off' and d.event_type != 'off':
                continue
            dt = abs(d.timestamp - g['t'])
            if dt <= tol and (best_dt is None or dt < best_dt):
                best, best_dt = j, dt
        if best is None:
            fn.append(g)
        else:
            used[best] = True
            pairs.append((g, dets[best]))
    fp = [d for j, d in enumerate(dets) if not used[j]]
    return pairs, fn, fp


def main():
    det = MultiLoadEventDetector(
        fs=FS, bin_size=BIN, min_power=4.0, power_scale=POWER_SCALE,
    )
    files = iter_new_files()
    rows = []
    tp = fp = fn = 0
    dts = []
    idle_files = idle_fp = 0
    mode_gt = mode_hit = mode_extra = 0
    unscored = []
    bad_files = []

    for fi, path in enumerate(files, 1):
        rec = load_new_npz(path)
        ok, msg = check_alignment_new(rec['ts'], rec['v'], rec['i'])
        if not ok:
            print(f'[skip] {os.path.basename(path)}: {msg}')
            continue
        evs = det.detect({1: rec['v'].astype(np.float64)},
                         {1: rec['i'].astype(np.float64)},
                         rec['ts'], [1])
        gts = file_events(rec)
        cat = classify(rec)
        n_gt, n_det = len(gts), len(evs)
        n_tp = n_fn = n_fp = 0
        med_dt = ''

        if cat == 'event':
            pairs, fns, fps = match(gts, evs)
            n_tp, n_fn, n_fp = len(pairs), len(fns), len(fps)
            tp += n_tp; fn += n_fn; fp += n_fp
            if pairs:
                errs = [abs(d.timestamp - g['t']) for g, d in pairs]
                dts.extend(errs)
                med_dt = f'{np.median(errs):.2f}'
            if n_fn or n_fp:
                bad_files.append((os.path.basename(path), n_gt, n_det, n_tp,
                                  n_fn, n_fp, med_dt))
        elif cat == 'idle':
            idle_files += 1
            idle_fp += n_det
            if n_det:
                bad_files.append((os.path.basename(path), 0, n_det, 0, 0, n_det, ''))
        elif cat == 'mode':
            sw = [g for g in gts if g['type'] == 'switch']
            pairs, fns, fps = match(sw, evs)
            mode_gt += len(sw); mode_hit += len(pairs); mode_extra += len(fps)
            if fns:
                bad_files.append((os.path.basename(path), len(sw), n_det,
                                  len(pairs), len(fns), len(fps), ''))
        else:
            unscored.append((os.path.basename(path), n_gt, n_det))

        rows.append(dict(
            file=os.path.basename(path), branch=rec['meta']['branch'],
            category=rec['meta']['category'], device=rec['meta']['device_key'],
            mode=rec['meta']['mode'], action=rec['meta']['action_type'],
            kind=cat, n_gt=n_gt, n_det=n_det, tp=n_tp, fn=n_fn, fp=n_fp,
            median_abs_dt_s=med_dt,
        ))
        if fi % 20 == 0 or fi == len(files):
            print(f'  ... {fi}/{len(files)}')

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    prec = tp / (tp + fp) if tp + fp else 0.0
    rec_ = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec_ / (prec + rec_) if prec + rec_ else 0.0

    print('\n' + '=' * 72)
    print(f'文件总数 {len(files)}')
    print(f'[事件文件] TP={tp} FP={fp} FN={fn}  '
          f'Precision={prec:.3f} Recall={rec_:.3f} F1={f1:.3f}')
    if dts:
        dts = np.asarray(dts)
        print(f'  时间误差 |Δt|: 中位数 {np.median(dts):.2f}s, '
              f'P90 {np.percentile(dts, 90):.2f}s, 最大 {dts.max():.2f}s')
    print(f'[空载/稳态] {idle_files} 个文件, 误报 {idle_fp} 个')
    print(f'[模式切换] GT={mode_gt} 命中={mode_hit} 额外检出={mode_extra}')
    print(f'[无标注] {len(unscored)} 个文件 (未计入 P/R)')
    for bn, ng, nd in unscored:
        print(f'    {bn}  GT={ng} DET={nd}')

    if bad_files:
        print('\n有 FN/FP 的文件:')
        for bn, ng, nd, t, fnn, fpp, md in bad_files:
            print(f'  GT={ng:2d} DET={nd:2d} TP={t:2d} FN={fnn:2d} FP={fpp:2d} '
                  f'|Δt|中位={md:>4s}s  {bn}')
    print(f'\n明细已写入 {OUT_CSV}')


if __name__ == '__main__':
    main()
