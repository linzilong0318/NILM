"""流式总功率突变事件检测 (用户确认: 总功率突变即可, 多阈值/多信号融合).

要求:
  - 4W 等效瓦阈值 (MIN_POWER_W), 不基于单一阈值
  - 检测到事件后继续处理后续数据 (流式, 不 reset)
  - 同通道同向事件在 MERGE_GAP_S 内合并
  - 多阶段负载分别计数 (不做循环抑制)
"""
from __future__ import annotations
import numpy as np
import config as C


def build_bin_store(scene):
    """构建场景级分箱序列 dict[ch] = {t,p,q,rms,harm}.

    跨原始文件按 t 排序拼接; 同一 ch 的相邻文件接缝处去重叠.
    """
    from data_loader import iter_raw_bins
    acc = {ch: dict(t=[], p=[], q=[], rms=[], harm=[]) for ch in range(1, 7)}
    for f, ch, feats, msg in iter_raw_bins(scene):
        if feats is None:
            continue
        d = acc[ch]
        d['t'].append(feats['t'])
        d['p'].append(feats['p'])
        d['q'].append(feats['q'])
        d['rms'].append(feats['rms'])
        d['harm'].append(feats['harm'])
    out = {}
    for ch, d in acc.items():
        if not d['t']:
            continue
        t = np.concatenate(d['t'])
        order = np.argsort(t)
        t = t[order]
        dd = {k: np.concatenate(d[k])[order] for k in ('p', 'q', 'rms', 'harm')}
        # 去重: 时间戳重复 bin (相邻文件接缝) 保留首个
        keep = np.concatenate(([True], np.diff(t) > 0))
        out[ch] = dict(t=t[keep], **{k: v[keep] for k, v in dd.items()})
    return out


def total_power_series(bin_store):
    """总功率序列 = 6 通道 P 之和 (按时间戳对齐到公共网格)."""
    if not bin_store:
        return dict(t=np.array([]), p=np.array([]))
    t0 = max(d['t'][0] for d in bin_store.values())
    t1 = min(d['t'][-1] for d in bin_store.values())
    if t1 <= t0:
        ch = list(bin_store.keys())[0]
        return dict(t=bin_store[ch]['t'], p=bin_store[ch]['p'])
    grid = np.arange(t0, t1, C.BIN_S)
    p = np.zeros(len(grid))
    for ch, d in bin_store.items():
        p += np.interp(grid, d['t'], d['p'])
    return dict(t=grid, p=p)


def _mad_sigma(x):
    med = np.median(x)
    return 1.4826 * np.median(np.abs(x - med)) + 1e-6


def _refine_step(p, j, win, settle):
    """在候选点附近搜索最佳阶跃点, 返回 (idx, dp, pre, post).

    用前后稳态中位数之差作为真实功率变化 (抗噪声/抗渐变).
    """
    n = len(p)
    lo = max(settle + win, j - int(2.0 / C.BIN_S))
    hi = min(n - settle - win, j + int(2.0 / C.BIN_S) + 1)
    best = None
    for k in range(lo, hi):
        pre = float(np.median(p[k - settle - win:k - settle]))
        post = float(np.median(p[k + settle:k + settle + win]))
        dp = post - pre
        if best is None or abs(dp) > abs(best[1]):
            best = (k, dp, pre, post)
    return best


def detect_events(t, p, min_power=C.MIN_POWER_W):
    """多信号融合检测: 短窗差分 + 滑窗方差突变 + CUSUM + 精细阶跃验证.

    - 多方法产生候选 (宽检测, 高召回)
    - 候选点附近搜索真实稳态阶跃 (去伪)
    - 仅保留 |ΔP| >= min_power 的事件
    - 同窗口 (MERGE_GAP_S) 内合并去重; 多阶段分别计数
    """
    if len(p) < 40:
        return []
    p = np.asarray(p, dtype=np.float64)
    sig = _mad_sigma(p)
    # 仅剔除孤立尖峰: 单点偏离两侧均值且两侧彼此接近时替换.
    # (不加此约束会把长期处于 ON 的方波信号整体压平, 例如占空比 >50% 的开关录制)
    if len(p) > 4:
        thr = 12 * sig
        mid = 0.5 * (p[:-2] + p[2:])
        spike = (np.abs(p[1:-1] - mid) > thr) & (np.abs(p[:-2] - p[2:]) < 0.5 * thr)
        q = p.copy()
        q[1:-1][spike] = mid[spike]
        p = q
    sigma = _mad_sigma(np.diff(p))
    win = max(2, int(C.STEADY_S / C.BIN_S))
    settle = max(1, int(C.SETTLE_S / C.BIN_S))
    cands = set()

    # A: 短窗差分 (前后 SHORT_WIN bins 中位数差)
    w = C.SHORT_WIN
    for j in range(w + settle, len(p) - w - settle):
        d = abs(np.median(p[j:j + w]) - np.median(p[j - w:j]))
        if d >= min_power * 0.5:
            cands.add(j)
    # B: 滑窗方差突变 (方差的差分, 而非绝对高方差)
    vw = C.VAR_WIN
    if len(p) > 4 * vw:
        pad = np.pad(p, (vw, vw), mode='edge')
        winv = np.lib.stride_tricks.sliding_window_view(pad, 2 * vw)
        rstd = np.sqrt(np.maximum(0, np.mean(winv * winv, axis=1) - np.mean(winv, axis=1) ** 2))
        dstd = np.abs(np.diff(rstd))
        thr = max(min_power / 4, 2.5 * _mad_sigma(dstd))
        for k in np.where(dstd > thr)[0]:
            cands.add(k + vw)
    # C: CUSUM (持续小幅漂移)
    resid = np.diff(p)
    pos = np.zeros(len(p) + 1)
    neg = np.zeros(len(p) + 1)
    k = C.CUSUM_K * sigma
    for j in range(1, len(resid) + 1):
        pos[j] = max(0, pos[j - 1] + resid[j - 1] - k)
        neg[j] = max(0, neg[j - 1] - resid[j - 1] - k)
        if pos[j] > C.CUSUM_H * sigma or neg[j] > C.CUSUM_H * sigma:
            cands.add(j)
            pos[j] = 0
            neg[j] = 0
    # 精细验证 + 合并
    events = []
    for j in sorted(cands):
        ref = _refine_step(p, j, win, settle)
        if ref is None:
            continue
        k, dp, pre, post = ref
        if abs(dp) < min_power:
            continue
        kind = 'on' if dp > 0 else 'off'
        if events and abs(k - events[-1]['_idx']) <= C.MERGE_GAP_S / C.BIN_S:
            if abs(dp) > abs(events[-1]['delta_p']):
                events[-1].update(t=float(t[k]), kind=kind, delta_p=float(dp),
                                  pre_p=pre, post_p=post, _idx=k)
            continue
        events.append(dict(t=float(t[k]), kind=kind, delta_p=float(dp),
                           pre_p=pre, post_p=post, _idx=k))
    for e in events:
        e.pop('_idx', None)
    return events


def match_events(detect, truth, tol=C.EVAL_TOL_S):
    """事件匹配 (P/R/F1). truth 与 detect 均为 dict 列表, 按 t 排序."""
    used = set()
    tp = 0
    for d in detect:
        best = None
        for k, g in enumerate(truth):
            if k in used:
                continue
            if abs(d['t'] - g['t']) <= tol:
                if best is None or abs(d['t'] - g['t']) < best[0]:
                    best = (abs(d['t'] - g['t']), k)
        if best:
            tp += 1
            used.add(best[1])
    fp = len(detect) - tp
    fn = len(truth) - tp
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=prec, recall=rec, f1=f1)
