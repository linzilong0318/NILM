"""端到端流式 NILM 主流程 (轻量原型).

用法:
  python stream_pipeline.py --scene AM          # 单场景
  python stream_pipeline.py --all               # 5 场景

链路: 原始波形 -> bin_store -> 总功率多阈值事件检测 -> GT波形真值修正 ->
      差分特征+模板匹配识别 -> 分项电量 -> 逐流4合1图 -> HTML报告
"""
from __future__ import annotations
import argparse
import csv
import os
import sys
import numpy as np
import config as C
import data_loader as DL
import gt_parser as GT
import event_detector as ED
import load_recognizer as LR
import energy_stats as ES
import visualize as V
import report as R

# v5 两阶段检测器 (P0 已按新数据校准: 去直流/等效瓦/跳变沿回退/零功率过滤)
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.append(_ROOT)
from nilm_algorithm.multi_load.event_detector_v5 import MultiLoadEventDetector

_V5 = MultiLoadEventDetector(
    fs=C.FS, f0=C.F0, bin_size=C.BIN,
    min_power=C.MIN_POWER_W, power_scale=C.POWER_SCALE,
    harm_gate_w=30.0, zero_power_w=2.0, refine_radius_s=2.0,
    min_rel_change=0.10, steady_s=2.0,
)


def _detect_v5(scene):
    """用 v5 检测器逐文件检测 (新数据单支线单通道).

    场景未给 files (旧 raw_dirs 场景) 时回退到旧的总功率多阈值检测.
    """
    files = scene.get('files') or []
    if not files:
        tot = ED.total_power_series(ED.build_bin_store(scene))
        return ED.detect_events(tot['t'], tot['p'])
    det = []
    for f in files:
        for e in _V5.detect_from_new_npz(f, channel=1):
            det.append(dict(t=e.timestamp, kind=e.event_type,
                            delta_p=e.delta_p, pre_p=e.pre_p,
                            post_p=e.post_p, ch=e.channel, method='v5'))
    det.sort(key=lambda x: x['t'])
    return det


def process_scene(scene, templates, verbose=True):
    name = scene['name']
    if verbose:
        print(f'[{name}] 构建分箱流...', flush=True)
    bins = ED.build_bin_store(scene)
    if not bins:
        print(f'[{name}] 无数据', flush=True)
        return None
    tot = ED.total_power_series(bins)
    if verbose:
        print(f'[{name}] 总功率 bins={len(tot["t"])}', flush=True)

    # 事件检测 (v5)
    det = _detect_v5(scene)
    if verbose:
        print(f'[{name}] 检测事件 {len(det)}', flush=True)

    # GT 真值修正 (F: 波形验证 + 补漏)
    gt = GT.parse_gt(scene)
    truth = GT.wave_verify_and_augment(scene, gt, bins)
    gt_rows = [e for e in truth if e.get('source') != 'wave']
    ev_metrics = ED.match_events(det, truth)

    # 识别: 每个检测事件 -> 差分特征 -> 模板匹配
    bank = LR.build_template_bank(templates)
    recs = []
    energy_evs = []
    for ev in det:
        # 找事件通道: 用前后稳态差 (而非单 bin 差分, 避免选错通道)
        ch = None
        best = -1
        win = max(2, int(C.STEADY_S / C.BIN_S))
        settle = max(1, int(C.SETTLE_S / C.BIN_S))
        for c, d in bins.items():
            t = d['t']
            j = int(np.searchsorted(t, ev['t']))
            if j < settle + win or j >= len(t) - settle - win:
                continue
            if abs(t[j] - ev['t']) > C.EVAL_TOL_S:
                continue
            pre = float(np.median(d['p'][j - settle - win:j - settle]))
            post = float(np.median(d['p'][j + settle:j + settle + win]))
            jump = abs(post - pre)
            if jump > best:
                best, ch = jump, c
        if ch is None:
            # v5 事件自带通道 (单支线); 贴近文件首尾时跳变窗不足, 直接采用该通道
            ch = ev.get('ch')
        if ch is None or ch not in bins:
            continue
        f = LR.delta_features(bins[ch], ev)
        lab, dist, cands = LR.recognize(f, bank, ch)
        recs.append(dict(t=ev['t'], label=lab, dist=dist, ch=ch))
        energy_evs.append(dict(t=ev['t'], label=lab, kind=ev['kind'],
                               power=ev.get('delta_p', 0), ch=ch))

    # 事件匹配标注 (用于可视化)
    matched_t = set()
    for d in det:
        for g in truth:
            if abs(d['t'] - g['t']) <= C.EVAL_TOL_S:
                matched_t.add(d['t'])
                break
    for ev in det:
        ev['matched'] = ev['t'] in matched_t

    # 电量 (按场景独立保存, 避免多场景覆盖)
    energy = ES.compute_energy(energy_evs)
    ES.save_energy(energy, C.OUTPUT_DIR, scene=name)

    # 可视化 (每条数据流 = 一个场景的拼接流)
    fig_path = os.path.join(C.FIG_DIR, f'{name}_stream.png')
    # 原始电流: 取任一通道中长度最长的文件流 (用 bins 的 rms 代表电流波形包络)
    ch0 = min(bins, key=lambda c: abs(np.median(bins[c]['rms']) - 0.5))
    i_wave = bins[ch0]['rms']
    V.plot_stream(fig_path, dict(name=name, t=tot['t'], i=i_wave,
                                 rms=bins[ch0]['rms'], p=tot['p'],
                                 events=det, recognitions=recs, scene=name))

    # 识别评估: 仅对有设备标签的真值事件评估; 识别结果限制在这些真值时间窗内
    # (波形补漏事件无设备名, 不参与识别评估, 否则 FP 虚高)
    truth_lab = [dict(t=e['t'], label=e['device']) for e in truth
                 if e['device'] and not e['device'].startswith('(')]
    eval_recs = [r for r in recs
                 if any(abs(r['t'] - g['t']) <= C.EVAL_TOL_S for g in truth_lab)]
    rec_metrics = LR.match_events_label(eval_recs, truth_lab, C.EVAL_TOL_S)

    # 保存明细
    with open(os.path.join(C.METRIC_DIR, f'{name}_events.csv'), 'w',
              newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=['t', 'kind', 'delta_p', 'pre_p', 'post_p',
                                           'method', 'matched'])
        w.writeheader()
        for e in det:
            w.writerow({k: e.get(k, '') for k in w.fieldnames})
    with open(os.path.join(C.METRIC_DIR, f'{name}_truth.csv'), 'w',
              newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=['t', 'ch', 'device', 'power', 'kind',
                                           'source', 'verified', 'wave_jump'],
                           extrasaction='ignore')
        w.writeheader()
        for e in truth:
            w.writerow(e)
    if verbose:
        print(f'[{name}] P={ev_metrics["precision"]:.3f} R={ev_metrics["recall"]:.3f} '
              f'F1={ev_metrics["f1"]:.3f} | 识别F1={rec_metrics["f1"]:.3f} '
              f'| 电量={energy["total_kwh"]:.4f} kWh', flush=True)
    return dict(name=name, event_metrics=dict(scene=name, **ev_metrics),
                rec_metrics=dict(scene=name, **rec_metrics),
                energy=dict(total_kwh=energy['total_kwh'], by_device=energy['by_device']),
                energy_full=energy,
                figures=[fig_path], bins=bins, det=det, truth=truth, recs=recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', default=None)
    ap.add_argument('--all', action='store_true')
    args = ap.parse_args()
    scenes = C.SCENARIOS if args.all else [s for s in C.SCENARIOS if s['name'] == (args.scene or 'AM')]
    print('加载单设备模板库...', flush=True)
    templates = DL.load_single_templates()
    print(f'  模板类别 {len(templates)}, 模板样本 {sum(len(v) for v in templates.values())}', flush=True)
    results = []
    for sc in scenes:
        r = process_scene(sc, templates)
        if r:
            results.append(r)
    # 全场景电量汇总表
    ES.save_energy_summary({r['name']: r['energy_full'] for r in results}, C.OUTPUT_DIR)
    ctx = dict(event_metrics=[r['event_metrics'] for r in results],
               rec_metrics=dict(folds=[r['rec_metrics'] for r in results]),
               energy={r['name']: r['energy'] for r in results},
               figures=[f for r in results for f in r['figures']])
    R.build_report(os.path.join(C.OUTPUT_DIR, 'report.html'), ctx)
    summary = dict(event=[r['event_metrics'] for r in results],
                   rec=[r['rec_metrics'] for r in results],
                   energy={r['name']: r['energy']['total_kwh'] for r in results})
    with open(os.path.join(C.METRIC_DIR, 'summary.json'), 'w', encoding='utf-8') as fh:
        __import__('json').dump(summary, fh, ensure_ascii=False, indent=2)
    print('报告:', os.path.join(C.OUTPUT_DIR, 'report.html'), flush=True)


if __name__ == '__main__':
    main()
