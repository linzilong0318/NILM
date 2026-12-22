"""负荷识别: 事件差分特征 + 单负载模板匹配 (用户确认 D/a).

- LED1~6 合并为 LED灯
- 台式机/显示器: 由组合事件拆两类 (按通道先验 + 模板功率差)
- 通道先验硬约束
- 距离超过 REJECT_DIST -> 未知类
- 场景 LOHO 评估 (用户确认 E/b: 仅识别模型按场景 LOHO)
"""
from __future__ import annotations
import numpy as np
import config as C


def delta_features(bin_dict, ev):
    """从事件前后稳态窗提取差分特征 ΔP/ΔQ/ΔRMS/ΔHARM."""
    t = bin_dict['t']
    if len(t) < 5:
        return None
    # 定位事件 bin
    j = int(np.searchsorted(t, ev['t']))
    w = max(2, int(C.STEADY_S / C.BIN_S))
    pre = slice(max(0, j - w - int(C.SETTLE_S / C.BIN_S)), max(0, j - int(C.SETTLE_S / C.BIN_S)))
    post = slice(min(len(t), j + int(C.SETTLE_S / C.BIN_S)),
                 min(len(t), j + int(C.SETTLE_S / C.BIN_S) + w))
    if pre.stop <= pre.start or post.stop <= post.start:
        return None
    f = {}
    for k in ('p', 'q', 'rms', 'harm'):
        a = np.median(bin_dict[k][pre])
        b = np.median(bin_dict[k][post])
        f['d_' + k] = float(b - a)
        if k == 'harm':
            f['pre_harm'] = float(a)
            f['post_harm'] = float(b)
        if k == 'rms':
            f['pre_rms'] = float(a)
            f['post_rms'] = float(b)
    return f


def template_vector(tpl):
    """模板 -> 特征向量 (单负载稳态值视作 Δ 特征)."""
    return np.array([tpl['p'], abs(tpl['q']), tpl['rms'], tpl['harm']])


def feature_vector(f):
    """特征向量: P/Q 用差分绝对值 (投切方向无关); RMS/HARM 取前后稳态较大值 (与模板绝对稳态值对齐, on/off 均取设备运行态)."""
    harm = max(f.get('pre_harm', 0), f.get('post_harm', abs(f['d_harm'])))
    rms = max(f.get('pre_rms', 0), f.get('post_rms', abs(f['d_rms'])))
    return np.array([abs(f['d_p']), abs(f['d_q']), rms, harm])


def build_template_bank(templates, scene_name=None):
    """templates: dict[label] -> list[tpl]; 返回 {label: ndarray(k,4)}.

    保留同一标签下的全部样本 (不同功率/档位), 识别时取最近样本距离.
    """
    bank = {}
    for lab, lst in templates.items():
        if lst:
            bank[lab] = np.array([template_vector(t) for t in lst])
    return bank


def recognize(f, bank, ch=None):
    """单事件识别 -> (label, dist, candidates).

    用相对尺度归一化: 大功率设备容忍更大绝对误差, 小功率设备更敏感.
    新数据为单支线单通道, 不使用通道先验.
    """
    if f is None:
        return C.UNKNOWN, 1.0, []
    v = feature_vector(f)
    cands = []
    for lab, tv in bank.items():
        # 相对尺度: 以模板幅值为基准, 下限防止小模板放大噪声
        scale = np.array([
            max(float(np.max(np.abs(tv[:, 0]))) * 0.35, 5.0),
            max(float(np.max(np.abs(tv[:, 1]))) * 0.5, 30.0),
            max(float(np.max(np.abs(tv[:, 2]))) * 0.35, 0.3),
            max(float(np.max(np.abs(tv[:, 3]))) * 0.5, 0.05),
        ])
        d = float(np.min(np.sqrt(np.mean(((tv - v) / scale) ** 2, axis=1))))
        cands.append((d, lab))
    cands.sort()
    if not cands:
        return C.UNKNOWN, 1.0, []
    d, lab = cands[0]
    if d > C.REJECT_DIST:
        return C.UNKNOWN, d, cands[:3]
    return lab, d, cands[:3]


def loho_evaluate(templates_by_scene, events_by_scene, bins_by_scene):
    """5 折场景 LOHO: 每折用其余场景模板识别当前场景事件, 汇总 P/R/F1."""
    from event_detector import match_events
    all_scenes = sorted(templates_by_scene.keys())
    recs = []
    for hold in all_scenes:
        train = {}
        for s in all_scenes:
            if s == hold:
                continue
            for lab, lst in templates_by_scene[s].items():
                train.setdefault(lab, []).extend(lst)
        bank = build_template_bank(train)
        evs = events_by_scene.get(hold, [])
        truth = []
        pred = []
        for ev in evs:
            lab = ev.get('device', '(波形补漏)')
            if lab.startswith('('):
                continue
            truth.append(dict(t=ev['t'], label=lab))
            ch = ev['ch']
            if ch not in bins_by_scene.get(hold, {}):
                continue
            f = delta_features(bins_by_scene[hold][ch], ev)
            pl, dist, cands = recognize(f, bank, ch)
            pred.append(dict(t=ev['t'], label=pl))
        m = match_events_label(pred, truth, C.EVAL_TOL_S)
        recs.append(dict(scene=hold, **m))
    # 汇总
    tp = sum(r['tp'] for r in recs)
    fp = sum(r['fp'] for r in recs)
    fn = sum(r['fn'] for r in recs)
    prec = tp / (tp + fp) if tp + fp else 0
    rec = tp / (tp + fn) if tp + fn else 0
    return dict(folds=recs, tp=tp, fp=fp, fn=fn,
                precision=prec, recall=rec,
                f1=2 * prec * rec / (prec + rec) if prec + rec else 0)


def match_events_label(pred, truth, tol):
    used = set()
    tp = 0
    for d in pred:
        best = None
        for k, g in enumerate(truth):
            if k in used or abs(d['t'] - g['t']) > tol:
                continue
            if d['label'] == g['label']:
                best = (abs(d['t'] - g['t']), k)
                break
        if best:
            tp += 1
            used.add(best[1])
    fp, fn = len(pred) - tp, len(truth) - tp
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    return dict(tp=tp, fp=fp, fn=fn, precision=p, recall=r,
                f1=2 * p * r / (p + r) if p + r else 0)
