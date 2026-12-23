"""V5 事件检测测试脚本。"""
import os
import sys
import glob
import datetime
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from nilm_algorithm.multi_load.config import (
    SCENARIOS, CH_NAMES,
)
from nilm_algorithm.multi_load.event_detector_v5 import (
    MultiLoadEventDetector,
    parse_ground_truth,
    filter_gt_by_power,
    evaluate_events,
)

EVAL_TOL_S = 20.0
EVAL_POWER_FILTER = 20.0  # V5: 20W 阈值


def find_npz_files(dirs):
    files = []
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for p in sorted(glob.glob(os.path.join(d, '*.npz'))):
            files.append(p)
    return files


def fmt_ts(ts):
    return datetime.datetime.fromtimestamp(ts).strftime('%H:%M:%S')


def main():
    detector = MultiLoadEventDetector()
    print('V5 事件检测器已初始化')
    print('  最小功率: {}W  最大渐变窗: {}s'.format(
        detector.min_power, detector.max_gradual_bins * 0.1))
    print('  评估功率阈值: {}W  时间容差: {}s'.format(EVAL_POWER_FILTER, EVAL_TOL_S))

    all_metrics = []
    all_detected = []
    all_gt = []

    for scenario in SCENARIOS:
        name = scenario['name']
        label = scenario['label']
        print('\n' + '=' * 70)
        print('  {}: {}'.format(name, label))
        print('=' * 70)

        if not os.path.exists(scenario['csv']):
            print('  [跳过] CSV 不存在')
            continue

        gt_events = parse_ground_truth(scenario['csv'], scenario['date'], scenario['format'])
        gt_filtered = filter_gt_by_power(gt_events, EVAL_POWER_FILTER)
        print('  GT: {} 总, {} 过滤后(>={}W)'.format(
            len(gt_events), len(gt_filtered), EVAL_POWER_FILTER))

        npz_files = find_npz_files(scenario['dirs'])
        if not npz_files:
            continue
        print('  数据文件: {} 个'.format(len(npz_files)))

        t0 = time.time()
        detected = detector.detect_from_files(npz_files, verbose=True)
        elapsed = time.time() - t0
        print('  检测耗时: {:.1f}s  事件数: {}'.format(elapsed, len(detected)))

        metrics = evaluate_events(detected, gt_events, tol=EVAL_TOL_S, min_power=EVAL_POWER_FILTER)
        print('\n  TP:{} FN:{} FP:{} sub:{} 召回率:{:.1%} 精确率:{:.1%} F1:{:.1%}'.format(
            metrics['tp'], metrics['fn'], metrics['fp'], metrics['sub'],
            metrics['recall'], metrics['precision'], metrics['f1']))
        if not np.isnan(metrics['lat_med']):
            print('  时延 中位:{:.1f}s 最大:{:.1f}s'.format(metrics['lat_med'], metrics['lat_max']))
        if metrics['missed']:
            print('  漏检({}): {}'.format(len(metrics['missed']),
                  ', '.join(metrics['missed'][:8])))

        all_metrics.append((name, metrics))
        all_detected.extend(detected)
        all_gt.extend(gt_filtered)

    # 汇总
    print('\n' + '=' * 70)
    print('  汇总')
    print('=' * 70)
    print('  {:<16s}{:>5s}{:>5s}{:>5s}{:>5s}{:>5s}{:>8s}{:>8s}{:>8s}'.format(
        '场景', 'GT', 'TP', 'FN', 'FP', 'sub', '召回率', '精确率', 'F1'))
    print('  ' + '-' * 65)
    t_tp = t_fn = t_fp = t_gt = t_sub = 0
    for name, m in all_metrics:
        print('  {:<16s}{:>5d}{:>5d}{:>5d}{:>5d}{:>5d}{:>8.1%}{:>8.1%}{:>8.1%}'.format(
            name, m['n_gt'], m['tp'], m['fn'], m['fp'], m['sub'],
            m['recall'], m['precision'], m['f1']))
        t_tp += m['tp']; t_fn += m['fn']; t_fp += m['fp']
        t_gt += m['n_gt']; t_sub += m['sub']
    r = t_tp / max(t_gt, 1)
    p = t_tp / max(t_tp + t_fp, 1)
    f = 2 * r * p / max(r + p, 1e-9)
    print('  ' + '-' * 65)
    print('  {:<16s}{:>5d}{:>5d}{:>5d}{:>5d}{:>5d}{:>8.1%}{:>8.1%}{:>8.1%}'.format(
        '合计', t_gt, t_tp, t_fn, t_fp, t_sub, r, p, f))

    # 按通道
    print('\n  按通道:')
    print('  {:<12s}{:>5s}{:>5s}{:>5s}{:>5s}{:>5s}{:>8s}{:>8s}'.format(
        '通道', 'GT', 'TP', 'FN', 'FP', 'sub', '召回率', '精确率'))
    print('  ' + '-' * 55)
    from collections import defaultdict
    for ch in range(1, 7):
        gt_ch = [e for e in all_gt if e.channel == ch]
        det_ch = [e for e in all_detected if e.channel == ch]
        m = evaluate_events(det_ch, gt_ch, tol=EVAL_TOL_S, min_power=EVAL_POWER_FILTER)
        print('  {:<12s}{:>5d}{:>5d}{:>5d}{:>5d}{:>5d}{:>8.1%}{:>8.1%}'.format(
            CH_NAMES.get(ch, ''), m['n_gt'], m['tp'], m['fn'], m['fp'], m['sub'],
            m['recall'], m['precision']))

    print('\nV5 事件检测测试完成。')


if __name__ == '__main__':
    main()
