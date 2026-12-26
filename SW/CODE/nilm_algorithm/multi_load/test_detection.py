"""多负载事件检测测试脚本。

在 5 个多负载场景上运行事件检测器，与 ground truth 对比，输出评估指标。

用法:
    python -m nilm_algorithm.multi_load.test_detection
    python test_detection.py
"""
import os
import sys
import glob
import datetime
import time

import numpy as np

from .config import SCENARIOS, EVAL_TOL_S, EVAL_POWER_FILTER, CH_NAMES
from .event_detector import (
    MultiLoadEventDetector,
    parse_ground_truth,
    filter_gt_by_power,
    evaluate_events,
    build_gt_windows,
    DetectedEvent,
    GtEvent,
)


def find_npz_files(dirs):
    """查找目录中的所有 npz 文件，按文件名排序。"""
    files = []
    for d in dirs:
        if not os.path.isdir(d):
            continue
        for p in sorted(glob.glob(os.path.join(d, '*.npz'))):
            files.append(p)
    return files


def format_ts(ts):
    """epoch → HH:MM:SS"""
    return datetime.datetime.fromtimestamp(ts).strftime('%H:%M:%S')


def print_scenario_header(name, label):
    print('\n' + '=' * 70)
    print(f'  {name}: {label}')
    print('=' * 70)


def print_gt_events(gt_events):
    """打印 ground truth 事件。"""
    print(f'\n  Ground Truth 事件 ({len(gt_events)} 个, 功率 >= {EVAL_POWER_FILTER}W):')
    for e in gt_events:
        if abs(e.power) >= EVAL_POWER_FILTER:
            print(f'    {format_ts(e.timestamp)}  CH{e.channel}  {e.event_type:>3s}  '
                  f'{e.device:<12s}  {e.power:>8.0f}W')


def print_detected_events(events):
    """打印检测到的事件。"""
    print(f'\n  检测到 {len(events)} 个事件:')
    for e in events:
        print(f'    {format_ts(e.timestamp)}  CH{e.channel}  {e.event_type:>3s}  '
              f'ΔP={e.delta_p:>8.1f}W  ΔQ={e.delta_q:>8.1f}var  '
              f'score={e.glrt_score:>6.1f}')


def print_metrics(m):
    """打印评估指标。"""
    print(f'\n  评估结果:')
    print(f'    GT 事件数:    {m["n_gt"]}')
    print(f'    TP:           {m["tp"]}')
    print(f'    FN:           {m["fn"]}')
    print(f'    FP:           {m["fp"]}')
    print(f'    子事件(GT窗口内): {m["sub"]}')
    print(f'    召回率:       {m["recall"]:.2%}')
    print(f'    精确率:       {m["precision"]:.2%}')
    print(f'    F1:           {m["f1"]:.2%}')
    if not np.isnan(m['lat_mean']):
        print(f'    时延 均值:    {m["lat_mean"]:.1f}s')
        print(f'    时延 中位:    {m["lat_med"]:.1f}s')
        print(f'    时延 最大:    {m["lat_max"]:.1f}s')
    if m['missed']:
        print(f'    漏检 ({len(m["missed"])}):')
        for s in m['missed']:
            print(f'      - {s}')
    if m['false_positives']:
        print(f'    误报 ({len(m["false_positives"])}):')
        for s in m['false_positives'][:10]:
            print(f'      - {s}')
        if len(m['false_positives']) > 10:
            print(f'      ... 共 {len(m["false_positives"])} 个')


def main():
    """主流程：逐场景运行检测并评估。"""
    # 初始化检测器
    detector = MultiLoadEventDetector()
    print('多负载事件检测器已初始化')
    print(f'  功率阈值: {detector.power_threshold}W')
    print(f'  GLRT阈值: {detector.glrt_threshold}σ')
    print(f'  基线窗口: {detector.baseline_bins * 0.1:.0f}s')
    print(f'  GLRT窗口: {detector.glrt_window * 0.1:.1f}s')

    all_metrics = []
    all_detected = []
    all_gt = []

    for scenario in SCENARIOS:
        name = scenario['name']
        label = scenario['label']
        print_scenario_header(name, label)

        # 检查 CSV 是否存在
        if not os.path.exists(scenario['csv']):
            print(f'  [跳过] CSV 不存在: {scenario["csv"]}')
            continue

        # 解析 ground truth
        gt_events = parse_ground_truth(
            scenario['csv'], scenario['date'], scenario['format']
        )
        gt_filtered = filter_gt_by_power(gt_events, EVAL_POWER_FILTER)
        print(f'  GT 事件总数: {len(gt_events)} (过滤后 >= {EVAL_POWER_FILTER}W: {len(gt_filtered)})')
        print_gt_events(gt_filtered)

        # 查找 npz 文件
        npz_files = find_npz_files(scenario['dirs'])
        if not npz_files:
            print(f'  [跳过] 未找到 npz 文件')
            continue
        print(f'\n  数据文件: {len(npz_files)} 个')

        # 运行检测
        t0 = time.time()
        detected = detector.detect_from_files(npz_files, verbose=True)
        elapsed = time.time() - t0
        print(f'\n  检测耗时: {elapsed:.1f}s')
        print_detected_events(detected)

        # 评估
        metrics = evaluate_events(
            detected, gt_events,
            tol=EVAL_TOL_S,
            min_power=EVAL_POWER_FILTER,
        )
        print_metrics(metrics)

        all_metrics.append((name, metrics))
        all_detected.extend(detected)
        all_gt.extend(gt_filtered)

    # 汇总
    print('\n' + '=' * 70)
    print('  汇总')
    print('=' * 70)
    print(f'  {"场景":<16s}{"GT":>5s}{"TP":>5s}{"FN":>5s}{"FP":>5s}{"子":>5s}'
          f'{"召回率":>8s}{"精确率":>8s}{"F1":>8s}')
    print('  ' + '-' * 67)

    total_tp = total_fn = total_fp = total_gt = total_sub = 0
    for name, m in all_metrics:
        print(f'  {name:<16s}{m["n_gt"]:>5d}{m["tp"]:>5d}{m["fn"]:>5d}{m["fp"]:>5d}{m["sub"]:>5d}'
              f'{m["recall"]:>8.1%}{m["precision"]:>8.1%}{m["f1"]:>8.1%}')
        total_tp += m['tp']
        total_fn += m['fn']
        total_fp += m['fp']
        total_gt += m['n_gt']
        total_sub += m['sub']

    total_recall = total_tp / max(total_gt, 1)
    total_precision = total_tp / max(total_tp + total_fp, 1)
    total_f1 = 2 * total_recall * total_precision / max(
        total_recall + total_precision, 1e-9
    )

    print('  ' + '-' * 67)
    print(f'  {"合计":<16s}{total_gt:>5d}{total_tp:>5d}{total_fn:>5d}{total_fp:>5d}{total_sub:>5d}'
          f'{total_recall:>8.1%}{total_precision:>8.1%}{total_f1:>8.1%}')

    # 按通道统计
    print(f'\n  按通道统计:')
    print(f'  {"通道":<12s}{"GT":>5s}{"TP":>5s}{"FN":>5s}{"FP":>5s}{"子":>5s}{"召回率":>8s}{"精确率":>8s}')
    print('  ' + '-' * 55)
    for ch in range(1, 7):
        gt_ch = [e for e in all_gt if e.channel == ch]
        det_ch = [e for e in all_detected if e.channel == ch]
        m = evaluate_events(det_ch, gt_ch, tol=EVAL_TOL_S,
                            min_power=EVAL_POWER_FILTER)
        ch_name = CH_NAMES.get(ch, f'CH{ch}')
        print(f'  {ch_name:<12s}{m["n_gt"]:>5d}{m["tp"]:>5d}{m["fn"]:>5d}{m["fp"]:>5d}{m["sub"]:>5d}'
              f'{m["recall"]:>8.1%}{m["precision"]:>8.1%}')

    print('\n事件检测测试完成。')


if __name__ == '__main__':
    main()
