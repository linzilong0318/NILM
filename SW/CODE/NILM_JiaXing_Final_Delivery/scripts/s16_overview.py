# -*- coding: utf-8 -*-
"""S16 · 数据集总览图表（报告 §0/§1 用）。

产物（outputs/figures/overview/）：
  fig01_sessions.png        6 个会话的总线功率曲线 + 真值事件标记
  fig02_event_dp.png        真值事件 ΔP 分布（开/关）与各支路事件数
  fig03_load_profile.png    20 类单负载的 P / Q / PF / THD 画像
  fig04_harmonics.png       典型负荷的 1~15 次谐波指纹（相对基波）
  fig05_vi_steady.png       典型负荷稳态 V-I 轨迹（64×64 灰度）
  fig06_vi_transient.png    典型负荷暂态 V-I 轨迹
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from nilm_jx import config as C  # noqa: E402
from nilm_jx.io import loader as L  # noqa: E402
from nilm_jx.io import events_truth as T  # noqa: E402
from nilm_jx.utils import signal as S  # noqa: E402
from nilm_jx.utils import plot as PL  # noqa: E402

FIG = os.path.join(C.FIG_ROOT, "overview")
os.makedirs(FIG, exist_ok=True)

REPRESENTATIVE = ["LED照明", "电视", "电风扇", "吸尘器", "微波炉", "电磁炉",
                  "烧水壶", "电饭煲", "空调", "洗衣机", "洗碗机", "水泵"]


def fig_sessions():
    ims = []
    for sid in L.discover_sessions():
        ser = L.get_power_series(sid, verbose=False)
        t = ser["t"] - ser["t"][0]
        p = ser["p_bus"]
        s1 = (t, p, {"label": f"{sid} 总线功率", "width": 1})
        series = [s1]
        # 真值事件标记（画成竖线段的近似：散点太重，这里用 ΔP 尖峰示意）
        ev = T.load_truth_events(sid)
        if ev:
            et = np.array([e.t_rec - ser["t"][0] for e in ev])
            ed = np.array([abs(e.step_w or 0) for e in ev])
            # 用两条短序列表示标记位置（在 0 与 |ΔP| 之间画竖线）
            for k in range(0, min(len(et), 60), 1):
                series.append((np.array([et[k], et[k]]), np.array([0, ed[k]]),
                               {"color": (214, 39, 40), "width": 1}))
        ims.append(PL.line_plot(series, title=f"{sid}  ({ser['t'].size} s, 事件 {len(ev)})",
                                xlabel="时间 (s)", ylabel="功率 (W)", size=(560, 300), fs=11))
    PL.save(PL.grid(ims, cols=2), os.path.join(FIG, "fig01_sessions.png"))


def fig_event_dp():
    on_dp, off_dp, per_branch, per_cls = [], [], {}, {}
    for sid in C.TRUTH_FILES:
        for e in T.load_truth_events(sid):
            if e.step_w is None:
                continue
            (on_dp if e.step_w > 0 else off_dp).append(abs(e.step_w))
            per_branch[int(e.cid or 0)] = per_branch.get(int(e.cid or 0), 0) + 1
            for tok in e.tokens:
                per_cls[tok] = per_cls.get(tok, 0) + 1
    im1 = PL.histogram(np.log10(np.array(on_dp) + 1), bins=30, title="开机事件 ΔP 分布(log10)",
                       xlabel="log10(ΔP+1)", color=(44, 160, 44))
    im2 = PL.histogram(np.log10(np.array(off_dp) + 1), bins=30, title="关机事件 |ΔP| 分布(log10)",
                       xlabel="log10(|ΔP|+1)", color=(214, 39, 40))
    br = sorted(per_branch)
    im3 = PL.bar_plot([per_branch[b] for b in br], labels=[f"CH{b}" for b in br],
                      title="各支路事件数", ylabel="事件数")
    cls = sorted(per_cls.items(), key=lambda x: -x[1])[:15]
    im4 = PL.bar_plot([c[1] for c in cls], labels=[c[0] for c in cls], horizontal=True,
                      title="事件数 Top15 负荷", xlabel="事件数", size=(900, 460))
    PL.save(PL.grid([im1, im2, im3, im4], cols=2), os.path.join(FIG, "fig02_event_dp.png"))


def _on_segment(seg, dur_s=6.0):
    """取片段中"负载处于开机稳态"的 6 s 波形（而非任意中段）。"""
    d = L.load_npz(seg["path"])
    ch = seg["channel"]
    v, i = d[f"MCB{ch}_V"], d[f"MCB{ch}_I"]
    n = int(dur_s * C.FS)
    if v.size < 2 * n:
        s = max(0, v.size // 2 - n // 2)
        return v[s:s + n], i[s:s + n]
    # 1 s 窗功率序列，取高功率平台（top 10% 的连续段）
    nw = v.size // C.FS
    vv = v[: nw * C.FS].reshape(nw, C.FS)
    ii = i[: nw * C.FS].reshape(nw, C.FS)
    pw = (vv * ii).mean(axis=1)
    thr = np.percentile(pw, 90)
    cand = np.where(pw >= thr)[0]
    if cand.size == 0:
        s = max(0, v.size // 2 - n // 2)
        return v[s:s + n], i[s:s + n]
    # 找最长连续段
    splits = np.split(cand, np.where(np.diff(cand) != 1)[0] + 1)
    best = max(splits, key=len)
    a = int(best[0]) * C.FS
    b = min(int(best[-1] + 1) * C.FS, v.size)
    if b - a < n:
        a = max(0, a - (n - (b - a)) // 2)
        b = min(v.size, a + n)
    mid = (a + b) // 2
    s = max(0, mid - n // 2)
    return v[s:s + n], i[s:s + n]


def fig_load_profile():
    segs = L.list_single_load_segments()
    # 每个类别取一个代表片段（优先时长最长的）
    by_cls = {}
    for s in segs:
        cur = by_cls.get(s["cls"])
        if cur is None or (s["duration_hint_s"] or 0) > (cur["duration_hint_s"] or 0):
            by_cls[s["cls"]] = s
    rows = []
    for cls, s in by_cls.items():
        v, i = _on_segment(s)
        cp = S.cycle_power(v, i)
        amps, _, _ = S.harmonic_phasors(i, n_harm=15)
        rows.append({"cls": cls, "P": float(np.mean(cp["P"])), "Q": float(np.mean(cp["Q"])),
                     "PF": float(np.mean(cp["PF"])), "THD": S.thd(amps),
                     "Irms": float(np.mean(cp["Irms"])), "amps": amps, "seg": s})
    rows.sort(key=lambda r: -r["P"])
    ims = [
        PL.bar_plot([r["P"] for r in rows], labels=[r["cls"] for r in rows], horizontal=True,
                    title="稳态有功 P (W)", xlabel="W", size=(900, 560)),
        PL.bar_plot([r["Q"] for r in rows], labels=[r["cls"] for r in rows], horizontal=True,
                    title="稳态无功 Q (var)", xlabel="var", size=(900, 560), colors=[(255, 127, 14)] * 12),
        PL.bar_plot([r["PF"] for r in rows], labels=[r["cls"] for r in rows], horizontal=True,
                    title="功率因数 PF", xlabel="PF", size=(900, 560), colors=[(44, 160, 44)] * 12),
        PL.bar_plot([r["THD"] for r in rows], labels=[r["cls"] for r in rows], horizontal=True,
                    title="电流 THD (%)", xlabel="%", size=(900, 560), colors=[(148, 103, 189)] * 12),
    ]
    PL.save(PL.grid(ims, cols=4), os.path.join(FIG, "fig03_load_profile.png"))
    return rows


def fig_harmonics(prof):
    """典型负荷的谐波指纹（相对基波）。"""
    want = ["LED照明", "电视", "电风扇", "吸尘器", "微波炉", "电磁炉", "烧水壶", "电饭煲"]
    by = {r["cls"]: r for r in prof}
    ims = []
    for cls in want:
        r = by.get(cls)
        if not r:
            continue
        a = r["amps"]
        rel = a / max(a[0], 1e-9)
        x = np.arange(2, 16)
        ims.append(PL.line_plot([(x, rel[1:], {"label": cls, "width": 2})],
                                title=f"{cls}  P={r['P']:.0f}W THD={r['THD']:.0f}%",
                                xlabel="谐波次数", ylabel="相对基波", size=(460, 280), fs=10,
                                ylim=(0, max(0.05, float(rel[1:].max()) * 1.15))))
    PL.save(PL.grid(ims, cols=4), os.path.join(FIG, "fig04_harmonics.png"))


def fig_vi(prof):
    want = ["LED照明", "电视", "电风扇", "吸尘器", "微波炉", "电磁炉", "烧水壶", "电饭煲",
            "空调", "洗衣机", "洗碗机", "水泵"]
    by = {r["cls"]: r for r in prof}
    ims_s, ims_t = [], []
    for cls in want:
        r = by.get(cls)
        if not r:
            continue
        v, i = _on_segment(r["seg"])
        img, meta = S.vi_trajectory(i, v, grid=64)
        ims_s.append(PL.heatmap(img, title=f"{cls} 稳态 V-I", xlabel="I (A)", ylabel="V (V)",
                                size=(360, 360), fs=9, cmap="hot"))
        # 暂态：取片段起始 0.35 s
        d = L.load_npz(r["seg"]["path"])
        ch = r["seg"]["channel"]
        vt = d[f"MCB{ch}_V"][: int(0.35 * C.FS)]
        it = d[f"MCB{ch}_I"][: int(0.35 * C.FS)]
        img2, _ = S.vi_trajectory(it, vt, grid=64)
        ims_t.append(PL.heatmap(img2, title=f"{cls} 暂态 V-I(0.35s)", xlabel="I (A)", ylabel="V (V)",
                                size=(360, 360), fs=9, cmap="hot"))
    PL.save(PL.grid(ims_s, cols=4), os.path.join(FIG, "fig05_vi_steady.png"))
    PL.save(PL.grid(ims_t, cols=4), os.path.join(FIG, "fig06_vi_transient.png"))


def main():
    print("=" * 90)
    print("S16 数据集总览图表")
    print("=" * 90)
    print("[1/5] 会话功率曲线…")
    fig_sessions()
    print("[2/5] 事件 ΔP 分布…")
    fig_event_dp()
    print("[3/5] 单负载画像…")
    prof = fig_load_profile()
    print("[4/5] 谐波指纹…")
    fig_harmonics(prof)
    print("[5/5] V-I 轨迹…")
    fig_vi(prof)

    # 类别画像表（报告用）
    import csv
    rows = [{k: v for k, v in r.items() if k not in ("amps", "seg")} for r in prof]
    p = os.path.join(C.METRIC_ROOT, "load_profile.csv")
    with open(p, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["cls", "P", "Q", "PF", "THD", "Irms"])
        w.writeheader()
        w.writerows(rows)
    print(f"\n→ 图表 {FIG}")
    print(f"→ 画像表 {p}")
    for r in rows:
        print(f"  {r['cls']:10s} P={r['P']:8.1f}W Q={r['Q']:8.1f}var PF={r['PF']:.3f} "
              f"THD={r['THD']:6.1f}% Irms={r['Irms']:.3f}A")


if __name__ == "__main__":
    main()
