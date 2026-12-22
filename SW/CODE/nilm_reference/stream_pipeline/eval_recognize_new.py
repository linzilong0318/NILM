r"""新数据识别层回放: 留一录制文件的模板匹配准确率.

链路: new_data_adapter 标签体系 -> data_loader 模板库 -> load_recognizer 匹配.
每个录制文件贡献一个运行态特征向量; 评估时从模板库中剔除该文件自身
(同标签的其他录制仍保留). 只有 1 个录制的标签无法留一, 计为不可评估,
不计入准确率分母. 该指标反映闭集可分性, 不等于跨设备泛化.

用法: python stream_pipeline/eval_recognize_new.py
"""
import os
import csv
from collections import Counter, defaultdict

import numpy as np

import config as C
import data_loader as DL
import load_recognizer as LR
import new_data_adapter as A

OUT_CSV = os.path.join(C.METRIC_DIR, 'eval_recognize_new.csv')


def _query(tpl):
    """运行态模板 -> 识别特征 (单设备录制: 稳态值即相对空闲的差分)."""
    return dict(d_p=tpl['p'], d_q=tpl['q'], d_rms=tpl['rms'], d_harm=tpl['harm'])


def _event_query(rel):
    """用 LoadStatus 弱真值的首个 on 边沿计算差分特征 (走 delta_features 链路)."""
    rec = A.load_new_npz(os.path.join(A.DATA_DIR, rel))
    f = A.bin_features_new(rec['v'], rec['i'])
    n = len(f['p'])
    f['t'] = rec['ts'][:n * A.BIN:A.BIN]
    ons = [e for e in A.file_events(rec) if e['type'] in ('on', 'off')]
    if not ons:
        return None
    return LR.delta_features(f, dict(t=ons[0]['t']))


def main():
    templates = DL.load_single_templates()
    samples = [(lab, tpl) for lab, lst in templates.items() for tpl in lst]
    print(f'模板样本 {len(samples)}, 标签 {len(templates)}', flush=True)

    # 全部样本按标签分组, 用于留一重建
    by_label = defaultdict(list)
    for lab, tpl in samples:
        by_label[lab].append(tpl)

    rows = []
    for lab, tpl in samples:
        bank = {}
        for other_lab, lst in by_label.items():
            keep = [t for t in lst if t is not tpl]
            if keep:
                bank[other_lab] = np.array([LR.template_vector(t) for t in keep])
        pred, dist, cands = LR.recognize(_query(tpl), bank)
        meta = A.parse_filename(tpl['file'])
        rows.append(dict(file=os.path.basename(tpl['file']),
                         category=meta['category'], label=lab, pred=pred,
                         dist=dist, correct=int(pred == lab),
                         evaluable=int(len(by_label[lab]) > 1),
                         top2=cands[1][1] if len(cands) > 1 else ''))

    ev = [r for r in rows if r['evaluable']]
    n = len(ev)
    acc = sum(r['correct'] for r in ev) / n if n else 0.0
    unk = sum(1 for r in ev if r['pred'] == C.UNKNOWN)
    print(f'可留一录制 {n}/{len(rows)} (单录制标签 {len(rows) - n} 个不可评估)')
    print(f'留一录制 top-1 准确率 {acc:.3f} ({sum(r["correct"] for r in ev)}/{n})'
          f' | 拒识为未知 {unk}', flush=True)

    # 分类别
    cat = defaultdict(lambda: [0, 0])
    for r in ev:
        cat[r['category']][1] += 1
        cat[r['category']][0] += r['correct']
    print('分类别:')
    for c, (ok, tot) in sorted(cat.items()):
        print(f'  {c:6s} {ok}/{tot} = {ok / tot:.3f}')

    # 标签级召回
    lab_stat = defaultdict(lambda: [0, 0])
    for r in ev:
        lab_stat[r['label']][1] += 1
        lab_stat[r['label']][0] += r['correct']
    bad = [(l, ok, tot) for l, (ok, tot) in lab_stat.items() if ok < tot]
    if bad:
        print('未全对的标签:')
        for l, ok, tot in sorted(bad, key=lambda x: x[1] / x[2]):
            print(f'  {l:24s} {ok}/{tot}')

    # 混淆对
    conf = Counter((r['label'], r['pred']) for r in ev if not r['correct'])
    if conf:
        print('主要混淆 (真实 -> 预测):')
        for (a, b), k in conf.most_common(10):
            print(f'  {a} -> {b}: {k}')

    with open(OUT_CSV, 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=['file', 'category', 'label', 'pred',
                                           'dist', 'correct', 'evaluable', 'top2'])
        w.writeheader()
        for r in sorted(rows, key=lambda x: (x['label'], x['file'])):
            w.writerow({k: (round(v, 4) if k == 'dist' else v) for k, v in r.items()})
    print('明细已写入', OUT_CSV)

    # ── 事件链: LoadStatus on 边沿 -> 差分特征 -> 识别 ──
    ev_rows = []
    for lab, tpl in samples:
        if len(by_label[lab]) < 2:      # 单录制标签无可留一模板
            continue
        try:
            q = _event_query(tpl['file'])
        except Exception as exc:      # 个别文件缺字段/时间异常
            print('  [跳过]', tpl['file'], exc)
            continue
        if q is None:
            continue
        bank = {}
        for other_lab, lst in by_label.items():
            keep = [t for t in lst if t is not tpl]
            if keep:
                bank[other_lab] = np.array([LR.template_vector(t) for t in keep])
        pred, dist, _ = LR.recognize(q, bank)
        ev_rows.append((lab, pred, dist, q['d_p'], tpl['p']))

    if ev_rows:
        ok = sum(1 for r in ev_rows if r[0] == r[1])
        print(f'事件链 (LoadStatus on 边沿) 可评估 {len(ev_rows)} 条, '
              f'top-1 {ok}/{len(ev_rows)} = {ok / len(ev_rows):.3f}')
        dp_err = [abs(r[3] - r[4]) for r in ev_rows]
        print(f'  差分功率与模板功率偏差: 中位 {np.median(dp_err):.1f} eqW, '
              f'P90 {np.percentile(dp_err, 90):.1f} eqW')
        miss = [(a, b, round(d, 2)) for a, b, d, _, _ in ev_rows if a != b]
        if miss:
            print('  事件链误判:', miss[:10])


if __name__ == '__main__':
    main()
