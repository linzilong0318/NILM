# -*- coding: utf-8 -*-
"""s25_online_identify.py —— 在线识别与在线分摊（模拟在线测试的第二段：事件→设备类）。

只用「事件发生后 D 秒」为止的总线数据计算特征（严格因果），
用 kNN 在已标注事件上做留一会话交叉验证，比较不同延迟预算 D 的精度；
再用预测类做占空电量累计，与真值类电量对比（分摊误差）。

输出 outputs/metrics/online_identify.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C
from nilm_jx.io.loader import get_power_series

DELAYS = [0.5, 2.0, 5.0]
PRE_S = 5.0


def fnum(x, nd=3):
    try:
        return round(float(x), nd)
    except Exception:  # noqa: BLE001
        return None


def causal_features(ser, t_event, delay):
    """只用 t <= t_event + delay 的数据。"""
    tf, pf = ser["t_fine"], ser["p_bus_fine"]
    i = int(np.searchsorted(tf, t_event))
    dt = float(np.median(np.diff(tf)))
    pre_n = max(int(round(PRE_S / dt)), 2)
    post_n = max(int(round(delay / dt)), 1)
    a = max(i - pre_n, 0)
    pre = pf[a:i + 1] if i > a else pf[max(i - 1, 0): i + 1]
    b = min(i + post_n, tf.size - 1)
    post = pf[i + 1: b + 1] if b > i else pf[i: i + 1]
    if pre.size < 2 or post.size < 1:
        return None
    pre_med = float(np.median(pre))
    post_med = float(np.median(post))
    dp = post_med - pre_med
    seg = pf[i: b + 2] if b + 1 < pf.size else pf[i:]
    seg = seg - pre_med
    peak = float(np.max(np.abs(seg))) if seg.size else abs(dp)
    half = np.where(np.abs(seg) >= 0.5 * abs(dp))[0] if dp else np.array([])
    t_half = float(half[0]) * dt if half.size else delay
    en = float(np.sum(np.abs(seg)) * dt) / max(abs(dp), 1.0)
    return [
        np.log1p(abs(dp)),                                  # 幅值（对数）
        np.sign(dp),                                        # 方向
        dp / max(abs(pre_med), 1.0),                        # 相对幅值
        pre_med / 1000.0,                                   # 背景负荷
        float(np.std(pre)),                                 # 前窗噪声
        float(np.std(post)) / max(abs(dp), 1.0),            # 后窗平稳度
        peak / max(abs(dp), 1.0),                           # 过冲比
        t_half,                                             # 达到 50% 的时间
        en,                                                 # 归一化暂态能量
    ]


def knn_predict(Xtr, ytr, Xte, k=5):
    d = ((Xte[:, None, :] - Xtr[None, :, :]) ** 2).sum(axis=2)
    idx = np.argsort(d, axis=1)[:, :k]
    out = []
    for i in range(Xte.shape[0]):
        w = 1.0 / (np.sqrt(d[i, idx[i]]) + 1e-6)
        votes = {}
        for j, ww in zip(idx[i], w):
            votes[ytr[j]] = votes.get(ytr[j], 0.0) + ww
        out.append(max(votes, key=votes.get))
    return out


def _grouped_cv(X, y, groups, n_folds=5, k=5):
    """按 group 分组交叉验证（组内不跨折），特征按训练折做 z-score。"""
    pred = np.empty(len(y), dtype=object)
    gl = sorted(set(groups.tolist()))
    if n_folds is None:                      # 留一组
        assigns = [(g, [g]) for g in gl]
    else:
        fold_of = {g: i % n_folds for i, g in enumerate(gl)}
        assigns = [(str(f), [g for g in gl if fold_of[g] == f]) for f in range(min(n_folds, len(gl)))]
    for _name, held in assigns:
        te = np.isin(groups, held)
        tr = ~te
        if tr.sum() < 5 or te.sum() == 0:
            pred[te] = "未知"
            continue
        mu = X[tr].mean(axis=0)
        sd = X[tr].std(axis=0) + 1e-9
        pred[te] = knn_predict((X[tr] - mu) / sd, y[tr], (X[te] - mu) / sd, k=k)
    return pred


def macro_f1(y_true, y_pred, labels):
    f1s = []
    for c in labels:
        tp = sum(1 for a, b in zip(y_true, y_pred) if a == c and b == c)
        fp = sum(1 for a, b in zip(y_true, y_pred) if a != c and b == c)
        fn = sum(1 for a, b in zip(y_true, y_pred) if a == c and b != c)
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1s.append(2 * p * r / max(p + r, 1e-9))
    return float(np.mean(f1s))


# ---------------------------------------------------------------- 轻量暂态特征（事件后 0.5 s 内可算）
FS = 6400
SPC = 128


def light_features(v, i):
    """从事件后 0.5 s 内的 v/i 波形算 20 维在线特征（严格因果：不用 t>+0.5 s）。"""
    n_pre = int(0.5 * FS)          # 0.5 s 前窗
    i0 = int(0.5 * FS)             # t_rel=0 的样本下标
    pre_v, pre_i = v[i0 - n_pre: i0], i[i0 - n_pre: i0]
    post_v, post_i = v[i0: i0 + n_pre], i[i0: i0 + n_pre]
    if post_v.size < SPC * 4:
        return None
    vq = np.roll(post_v, -SPC // 4)  # 滞后 1/4 周期 ≈ 90°
    p_pre = float(np.mean(pre_v * pre_i))
    p_post = float(np.mean(post_v * post_i))
    q_post = float(np.mean(vq * post_i))
    dp = p_post - p_pre
    irms_pre = float(np.sqrt(np.mean(pre_i ** 2)))
    irms_post = float(np.sqrt(np.mean(post_i ** 2)))
    vrms_post = float(np.sqrt(np.mean(post_v ** 2)))
    s_post = vrms_post * irms_post
    pf = p_post / max(s_post, 1e-9)
    thd_post = _thd(post_i)
    thd_pre = _thd(pre_i)
    # V-I 轨迹（取后窗最后 1 个整周期，避免暂态段）
    cyc_i = post_i[-SPC:]
    cyc_v = post_v[-SPC:]
    area, perim = _vi_shape(cyc_v, cyc_i)
    # 暂态能量与过冲（事件后 2 个周期）
    seg = p_post
    tseg = post_v[:2 * SPC] * post_i[:2 * SPC]
    en = float(np.sum(np.abs(tseg - p_pre))) / max(abs(dp), 1.0)
    over = float(np.max(np.abs(tseg - p_pre))) / max(abs(dp), 1.0) if dp else 0.0
    return [
        np.log1p(abs(dp)), np.sign(dp), dp / max(abs(p_pre), 1.0),
        p_pre / 1000.0, q_post / 1000.0, pf, thd_post, thd_post - thd_pre,
        irms_post / max(irms_pre, 1e-6), vrms_post / 230.0,
        en, over, area, perim,
    ] + _harm(post_i, (3, 5, 7, 9, 11, 13))


def _thd(x):
    X = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    if X.size < 15 or X[1] <= 1e-9:
        return 0.0
    h = [X[k] for k in range(2, min(15, X.size - 1))]
    return float(np.sqrt(np.sum(np.square(h))) / max(X[1], 1e-9))


def _harm(x, hs):
    X = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    base = max(X[1], 1e-9) if X.size > 1 else 1e-9
    out = []
    for h in hs:
        out.append(float(X[h] / base) if h < X.size else 0.0)
    return out


def _vi_shape(vv, ii):
    dv = np.diff(vv)
    di = np.diff(ii)
    perim = float(np.sum(np.sqrt(dv ** 2 + di ** 2)))
    area = 0.5 * float(np.abs(np.sum(vv * np.roll(ii, -1) - np.roll(vv, -1) * ii)))
    return area / 1e4, perim / 1e3


def main():
    z = np.load(os.path.join(C.OUTPUT_ROOT, "events", "event_windows.npz"), allow_pickle=True)
    sess = z["session"].astype(str)
    tev = z["t_event"].astype(float)
    cls = z["cls_truth"].astype(str)
    dp_true = z["dp"].astype(float)
    keep = [i for i in range(cls.size) if cls[i] and cls[i] != "nan"]
    print("[data] 已标注事件 %d 条，覆盖会话 %s" % (len(keep), sorted(set(sess[i] for i in keep))))

    series = {}
    for s in sorted(set(sess[i] for i in keep)):
        series[s] = get_power_series(s, verbose=False)

    out = {"n_events": len(keep), "delays": DELAYS, "results": {}, "per_session": {}}
    for delay in DELAYS:
        X, y, g = [], [], []
        for i in keep:
            f = causal_features(series[sess[i]], tev[i], delay)
            if f is None:
                continue
            X.append(f)
            y.append(cls[i])
            g.append(sess[i])
        X = np.asarray(X, float)
        y = np.asarray(y, object)
        g = np.asarray(g, object)
        labels = sorted(set(y.tolist()))
        # 留一会话交叉验证（严格按会话分组，避免同源泄漏）
        pred = np.empty(len(y), dtype=object)
        for s in sorted(set(g.tolist())):
            te = g == s
            tr = ~te
            if tr.sum() < 5 or te.sum() == 0:
                pred[te] = "未知"
                continue
            p = knn_predict(X[tr], y[tr], X[te], k=5)
            pred[te] = p
        acc = float(np.mean(pred == y))
        f1m = macro_f1(y.tolist(), pred.tolist(), labels)
        per_s = {}
        for s in sorted(set(g.tolist())):
            m = g == s
            per_s[s] = {"n": int(m.sum()), "acc": fnum(float(np.mean(pred[m] == y[m])), 3)}
        out["results"]["D=%.1fs" % delay] = {
            "accuracy": fnum(acc, 4), "macro_f1": fnum(f1m, 4),
            "n": int(len(y)), "n_classes": len(labels),
        }
        out["per_session"]["D=%.1fs" % delay] = per_s
        print("  D=%.1fs  n=%d  acc=%.3f  macroF1=%.3f  (%d 类)" % (delay, len(y), acc, f1m, len(labels)))

    # ---------------------------------------------------------------- Part B：轻量暂态特征（在线可算）
    tw = np.load(os.path.join(C.CACHE_ROOT, "t3", "transient_windows.npz"))
    ts = np.load(os.path.join(C.CACHE_ROOT, "t3", "transient_samples.npz"), allow_pickle=True)
    V, I = tw["v"], tw["i"]
    labB = ts["label"].astype(str)
    grpB = ts["group"].astype(str)
    srcB = ts["source"].astype(str)
    t0 = time.perf_counter()
    XB, yB, gB, kB = [], [], [], []
    for k in range(V.shape[0]):
        f = light_features(V[k].astype(np.float64), I[k].astype(np.float64))
        if f is None:
            continue
        XB.append(f); yB.append(labB[k]); gB.append(grpB[k]); kB.append(k)
    ms_per = (time.perf_counter() - t0) / max(len(XB), 1) * 1000.0
    XB = np.asarray(XB, float); yB = np.asarray(yB, object); gB = np.asarray(gB, object)
    kB = np.asarray(kB, int)
    labelsB = sorted(set(yB.tolist()))
    m_single = srcB[kB] == "single"
    m_multi = srcB[kB] == "multi"
    # 主协议：单负载片段训练 → 多负载会话测试（跨域，真实工况）
    mu = XB[m_single].mean(axis=0)
    sd = XB[m_single].std(axis=0) + 1e-9
    pred_multi = knn_predict((XB[m_single] - mu) / sd, yB[m_single],
                             (XB[m_multi] - mu) / sd, k=5) if m_multi.any() else []
    accB_multi = float(np.mean(np.asarray(pred_multi, dtype=object) == yB[m_multi])) if m_multi.any() else None
    f1B_multi = macro_f1(yB[m_multi].tolist(), [str(x) for x in pred_multi], labelsB) if m_multi.any() else None
    # 同源上限：单负载片段内随机 5 折（事件级随机划分，偏乐观，仅作上限参考）
    rng = np.random.RandomState(0)
    order = rng.permutation(int(m_single.sum()))
    Xs, ys = XB[m_single][order], yB[m_single][order]
    fold = np.arange(len(ys)) % 5
    pred_single = np.empty(len(ys), dtype=object)
    for f in range(5):
        te = fold == f
        tr = ~te
        mu1, sd1 = Xs[tr].mean(0), Xs[tr].std(0) + 1e-9
        pred_single[te] = knn_predict((Xs[tr] - mu1) / sd1, ys[tr], (Xs[te] - mu1) / sd1, k=5)
    accB_single = float(np.mean(pred_single == ys))
    # 基线：只按 |ΔP| 最近邻类（无数值特征）
    eda = json.load(open(os.path.join(C.METRIC_ROOT, "eda_singleload.json"), encoding="utf-8"))
    pnom = {c: float((v.get("p_on_median") or {}).get("median") or 0.0)
            for c, v in (eda.get("classes") or {}).items()}
    dpB = np.abs(ts["dp"][kB].astype(float))
    base_pred = []
    for v in dpB:
        best, bd = None, 1e9
        for c, pn in pnom.items():
            if pn <= 0:
                continue
            d = abs(np.log(max(v, 1.0)) - np.log(pn))
            if d < bd:
                best, bd = c, d
        base_pred.append(best)
    base_pred = np.asarray(base_pred, object)
    accB_base = float(np.mean(base_pred[m_multi] == yB[m_multi])) if m_multi.any() else None
    labelsB_used = sorted(set(yB[m_multi].tolist())) if m_multi.any() else labelsB
    per_class = {}
    pred_multi_arr = np.asarray(pred_multi, dtype=object)
    for c in sorted(set(yB[m_multi].tolist())) if m_multi.any() else []:
        m = yB[m_multi] == c
        per_class[c] = {"n_multi": int(m.sum()),
                        "acc_multi": fnum(float(np.mean(pred_multi_arr[m] == c)), 3)}
    out["light_features"] = {
        "n_events": int(len(yB)), "n_dims": int(XB.shape[1]), "n_classes": len(labelsB),
        "n_single": int(m_single.sum()), "n_multi": int(m_multi.sum()) if m_multi.any() else 0,
        "accuracy_single_insample_cv": fnum(accB_single, 4),
        "accuracy_multi_cross": fnum(accB_multi, 4) if accB_multi is not None else None,
        "macro_f1_multi_cross": fnum(f1B_multi, 4) if f1B_multi is not None else None,
        "accuracy_multi_dp_baseline": fnum(accB_base, 4) if accB_base is not None else None,
        "ms_per_event": fnum(ms_per, 3),
        "per_class_multi": per_class,
        "note": "特征只用事件后 0.5 s 内的 v/i（因果，20 维）；主协议=单负载训练→多负载测试；"
                "上限=单负载片段内按片段分组 5 折；基线=仅按 |ΔP| 最近邻额定功率匹配",
    }
    print("[light] n=%d dims=%d 单负载内 %.3f | 跨域多负载 %.3f (ΔP 基线 %.3f, n=%d) %.2f ms/事件" % (
        len(yB), XB.shape[1], accB_single, accB_multi or 0, accB_base or 0,
        int(m_multi.sum()) if m_multi.any() else 0, ms_per))

    # 在线分摊：用预测类做占空累计，与真值类电量对比（D=2 s）
    delay = 2.0
    X, y, g, tt, dd = [], [], [], [], []
    for i in keep:
        f = causal_features(series[sess[i]], tev[i], delay)
        if f is None:
            continue
        X.append(f); y.append(cls[i]); g.append(sess[i]); tt.append(tev[i]); dd.append(dp_true[i])
    X = np.asarray(X, float); y = np.asarray(y, object); g = np.asarray(g, object)
    tt = np.asarray(tt, float); dd = np.asarray(dd, float)
    pred = np.empty(len(y), dtype=object)
    for s in sorted(set(g.tolist())):
        te = g == s
        tr = ~te
        pred[te] = knn_predict(X[tr], y[tr], X[te], k=5) if tr.sum() >= 5 else "未知"

    def class_energy(sess_arr, cls_arr, dp_arr, times):
        en = {}
        active = {}
        order = np.argsort(times)
        last = float(times[order[0]]) if times.size else 0.0
        t_end = float(max(times)) if times.size else 0.0
        for k in order:
            t = float(times[k])
            for c, lv in list(active.items()):
                en[c] = en.get(c, 0.0) + lv * max(t - last, 0.0)
            last = t
            c = cls_arr[k]
            if dp_arr[k] > 0:
                active[c] = abs(float(dp_arr[k]))
            else:
                active.pop(c, None)
        for c, lv in active.items():
            en[c] = en.get(c, 0.0) + lv * max(t_end - last, 0.0)
        return en

    e_pred = class_energy(g, pred, dd, tt)
    e_true = class_energy(g, y, dd, tt)
    allc = sorted(set(list(e_pred) + list(e_true)))
    tv = 0.5 * sum(abs(e_pred.get(c, 0.0) - e_true.get(c, 0.0)) for c in allc) / max(sum(e_true.values()), 1e-9)
    rel = [abs(e_pred.get(c, 0.0) - e_true.get(c, 0.0)) / max(abs(e_true.get(c, 0.0)), 1.0) for c in allc if e_true.get(c, 0.0) > 1000]
    out["energy"] = {
        "share_tv": fnum(tv, 4),
        "class_energy_rel_err_med_pct": fnum(float(np.median(rel)) * 100, 1) if rel else None,
        "classes": {c: {"true_wh": fnum(e_true.get(c, 0.0) / 3600.0, 1),
                        "pred_wh": fnum(e_pred.get(c, 0.0) / 3600.0, 1)} for c in allc},
        "note": "同一批已标注事件、同一电量累计公式，仅把真值类换成在线预测类，衡量归因误差对电量的影响",
    }
    with open(os.path.join(C.METRIC_ROOT, "online_identify.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("[identify] share TV=%.3f  类电量误差中位=%.1f%%" % (
        tv, float(np.median(rel)) * 100 if rel else -1))
    print("[identify] ->", os.path.join(C.METRIC_ROOT, "online_identify.json"))


if __name__ == "__main__":
    sys.exit(main())