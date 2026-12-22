"""在本轮数据上运行 A / B / C / D / C+B+A 五种事件检测方案并对比性能。

用法：
    python run_eval.py            # 首次运行会提取特征并缓存 features_cache.npz
    python run_eval.py --refresh  # 强制重新提取特征
"""
import argparse
import datetime
import os
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import common
from common import evaluate, gt_epoch
import detectors as D

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 20.0          # 事件匹配容差 (s)


def matched_times(events_by_ch, gt):
    """每个真值事件在各方案下的检出时刻（未检出为 NaN）。"""
    used = {ch: set() for ch in range(1, 7)}
    out = []
    for ch, name, on, off in gt:
        det = events_by_ch.get(ch, [])
        best = None
        for j, (a, b) in enumerate(det):
            if j in used[ch]:
                continue
            d = abs(a - on)
            if d <= TOL and (best is None or d < best[0]):
                best = (d, j)
        if best is None:
            out.append((ch, name, on, np.nan))
        else:
            used[ch].add(best[1])
            out.append((ch, name, on, det[best[1]][0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--refresh', action='store_true', help='强制重新提取特征')
    args = ap.parse_args()

    print('读取/提取特征 ...')
    t0 = time.time()
    F = common.extract_features(force=args.refresh)
    t, rms, y = F.t, F.rms, F.y
    print(f'特征就绪：{len(t)} 个 0.1s 分箱，用时 {time.time() - t0:.1f}s')

    schemes = {
        'A 自适应阈值+双窗GLRT': lambda: D.detect_A(t, rms),
        'B CUSUM': lambda: D.detect_B(t, rms),
        'C 背景扣除+残差': lambda: D.detect_C(t, y),
        'D 多尺度检验': lambda: D.detect_D(t, rms),
        'C+B+A 融合': lambda: D.detect_fusion(t, y),
    }

    gt = gt_epoch()
    span_h = (t[-1] - t[0]) / 3600.0
    rows = []
    details = {}
    events_all = {}
    for name, fn in schemes.items():
        st = time.time()
        ev = fn()
        cost = time.time() - st
        events_all[name] = ev
        m = evaluate(ev, tol=TOL)
        rows.append(dict(方案=name, TP=m['TP'], FN=m['FN'], FP=m['FP'],
                         召回率=round(m['recall'], 3), 精确率=round(m['precision'], 3),
                         窗口内子事件=m['sub'],
                         平均时延s=round(m['lat_mean'], 1), 中位时延s=round(m['lat_med'], 1),
                         最大时延s=round(m['lat_max'], 1),
                         误报每小时=round(m['FP'] / span_h, 2),
                         处理耗时s=round(cost, 2)))
        details[name] = matched_times(ev, gt)
        print(f'  {name}: TP={m["TP"]} FN={m["FN"]} FP={m["FP"]} '
              f'召回={m["recall"]:.2f} 用时 {cost:.2f}s')

    res = pd.DataFrame(rows)
    pd.set_option('display.width', 220)
    print('\n===== 性能对比（容差 ±%.0f s，总时长 %.2f h）=====' % (TOL, span_h))
    print(res.to_string(index=False))
    res.to_csv(os.path.join(HERE, '性能对比.csv'), index=False, encoding='utf-8-sig')

    # 逐事件明细
    detail = pd.DataFrame({
        '通道': [f'CH{c}' for c, _, _, _ in gt],
        '负载': [n for _, n, _, _ in gt],
        '真值开启': [datetime.datetime.fromtimestamp(on).strftime('%H:%M:%S.%f')[:-3]
                 for _, _, on, _ in gt]})
    for name in schemes:
        detail[f'{name}_检出'] = [datetime.datetime.fromtimestamp(v).strftime('%H:%M:%S.%f')[:-3]
                                if not np.isnan(v) else '未检出'
                                for _, _, _, v in details[name]]
        detail[f'{name}_时延s'] = [round(v - on, 1) if not np.isnan(v) else np.nan
                                 for (_, _, on, _), (_, _, _, v) in zip(gt, details[name])]
    detail.to_csv(os.path.join(HERE, '逐事件明细.csv'), index=False, encoding='utf-8-sig')

    # 对比图
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5), constrained_layout=True)
    names = [r['方案'] for r in rows]
    axes[0].bar(names, [r['召回率'] for r in rows], color='C0')
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title('召回率（25 个负载开启事件）')
    axes[0].tick_params(axis='x', rotation=20)
    axes[1].bar(names, [r['平均时延s'] for r in rows], color='C1')
    axes[1].set_title('平均检出时延 (s)')
    axes[1].tick_params(axis='x', rotation=20)
    axes[2].bar(names, [r['误报每小时'] for r in rows], color='C2')
    axes[2].set_title('误报/小时（GT 窗口外）')
    axes[2].tick_params(axis='x', rotation=20)
    axes[3].bar(names, [r['窗口内子事件'] for r in rows], color='C4')
    axes[3].set_title('GT 窗口内子事件数（间歇启停分裂）')
    axes[3].tick_params(axis='x', rotation=20)
    for ax in axes:
        ax.grid(alpha=0.3, axis='y')
    fig.suptitle('事件检测方案性能对比（2026-11-13 下午轮，6 通道，1.89 h，'
                 '三级判停：背景快速 + 相对快速 + 相对水平慢速）')
    fig.savefig(os.path.join(HERE, '性能对比.png'), dpi=140)
    print('\n已保存：性能对比.csv / 逐事件明细.csv / 性能对比.png')

    for name in schemes:
        m = evaluate(events_all[name], tol=TOL)
        print(f'{name} 漏检: ' + ('无' if not m['missed'] else ', '.join(m['missed'])))


if __name__ == '__main__':
    main()
