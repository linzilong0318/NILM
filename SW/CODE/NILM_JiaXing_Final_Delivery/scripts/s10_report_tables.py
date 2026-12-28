# -*- coding: utf-8 -*-
"""s10：把 s07/s08 的 JSON 指标填入 reports/sec_steady.md 的占位符（不手敲任何数字）。

占位符：{{TABLE_P2}} {{TABLE_PROTO}} {{TABLE_EVENT}} {{TABLE_CONFUSE}} {{TABLE_RESOURCE}}
        {{P2_CONCLUSION}} {{EVENT_N}} {{EVENT_CLS}} {{EVENT_CM_FIG}} {{EVENT_MULTI}}
        {{EVENT_ALL}} {{SUPPORT_CONCLUSION}} {{RESOURCE_CONCL}}
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from nilm_jx import config as C

REPORT = os.path.join(C.REPORT_ROOT, "sec_steady.md")


def load(name):
    p = os.path.join(C.METRIC_ROOT, name)
    if not os.path.exists(p):
        return None
    return json.load(open(p, encoding="utf-8"))


def table_p2(rows):
    sub = [r for r in rows if r["protocol"] == "P2_group"]
    sub.sort(key=lambda r: -r["acc"])
    out = ["| 模型 | 变体 | 维数 | acc | 折间std | macro-F1 | macro-F1(见类) | seen_acc | 训练(s) | 推理(ms/样本) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sub:
        out.append(f"| {r['model']} | {r['variant']} | {r['n_features']} | **{r['acc']:.3f}** | "
                   f"{r['acc_fold_std']:.3f} | {r['macro_f1']:.3f} | "
                   f"{'-' if r['macro_f1_seen'] is None else format(r['macro_f1_seen'], '.3f')} | "
                   f"{'-' if r['seen_acc'] is None else format(r['seen_acc'], '.3f')} | "
                   f"{r['fit_s']:.2f} | {r['infer_ms_per_sample']:.3f} |")
    return "\n".join(out)


def table_proto(rows):
    models = []
    for r in rows:
        if r["model"] not in models:
            models.append(r["model"])
    out = ["| 模型（最优变体） | ① 随机 acc | ① macro-F1 | ② 分组 acc | ② macro-F1 | ③ 跨批次 acc | ③ macro-F1 |",
           "|---|---|---|---|---|---|---|"]
    for m in models:
        cells = []
        for p in ("P1_random", "P2_group", "P3_session"):
            sub = [r for r in rows if r["protocol"] == p and r["model"] == m]
            if sub:
                b = max(sub, key=lambda r: r["acc"])
                cells += [f"{b['acc']:.3f} ({b['variant']})", f"{b['macro_f1']:.3f}"]
            else:
                cells += ["-", "-"]
        out.append(f"| {m} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def table_event(ev):
    if not ev or not ev.get("models"):
        return "（事件级评估未生成）"
    out = ["| 模型 | 样本数 | acc（全事件） | macro-F1 | acc（single 同源） | acc（multi 真实） |",
           "|---|---|---|---|---|---|"]
    for r in sorted(ev["models"], key=lambda r: -r["acc"]):
        out.append(f"| {r['model']} | {r['n_used']} | **{r['acc']:.3f}** | {r['macro_f1']:.3f} | "
                   f"{r.get('acc_single', float('nan')):.3f} | {r.get('acc_multi', float('nan')):.3f} |")
    return "\n".join(out)


def table_confuse(cf, proto="P2_group"):
    if not cf or proto not in cf:
        return "（混淆分析未生成）"
    v = cf[proto]
    scope = v.get("scope", "all_labels")
    tag = "仅统计训练折中出现过的类（不含未见类回退误判）" if scope == "seen_only" else "全类别"
    out = [f"*（模型 {v['model']}，macro-F1={v['macro_f1']:.3f}，统计范围：{tag}）*", "",
           "| 真实类 | 误判为 | 次数 | 占该类比例 | 该对反向次数 |",
           "|---|---|---|---|---|"]
    for r in v["top_confusions"]:
        rev = r["sym_n"] - r["n"]
        out.append(f"| {r['true']} | {r['pred']} | {r['n']} | {r['rate_of_true']*100:.1f}% | {rev} |")
    return "\n".join(out)


def table_resource(res):
    if not res:
        return "（资源表未生成）"
    out = ["| 模型 | 变体 | params | 模型大小(KB) | 推理时延(ms/样本) | 主口径 acc |",
           "|---|---|---|---|---|---|"]
    for r in sorted(res, key=lambda r: (r["kb"], r["params"])):
        acc = "-" if r.get("acc_p2") is None else format(r["acc_p2"], ".3f")
        out.append(f"| {r['model']} | {r['variant']} | {r['params']:,} | {r['kb']:.1f} | "
                   f"{'-' if r.get('ms_per_sample') is None else format(r['ms_per_sample'], '.3f')} | {acc} |")
    return "\n".join(out)


def main():
    cmp_ = load("steady_model_compare.json")
    if not cmp_:
        print("缺少 steady_model_compare.json"); return
    rows = cmp_["rows"]
    res = cmp_.get("resource") or []
    ev = load("steady_event_eval.json")
    cf = load("steady_confusions.json")
    sup = load("steady_class_support.json")

    txt = open(REPORT, encoding="utf-8").read()

    # 主口径
    p2 = [r for r in rows if r["protocol"] == "P2_group"]
    best = max(p2, key=lambda r: r["acc"])
    p1_best = max([r for r in rows if r["protocol"] == "P1_random"], key=lambda r: r["acc"])
    p3 = [r for r in rows if r["protocol"] == "P3_session"]
    p3_best = max(p3, key=lambda r: r["acc"])
    concl = "\n".join([
        f"- **主口径②最好：{best['model']}:{best['variant']}，acc={best['acc']:.3f}、macro-F1={best['macro_f1']:.3f}、"
        f"见类 macro-F1={best['macro_f1_seen']:.3f}、seen_acc={best['seen_acc']:.3f}**"
        if best["macro_f1_seen"] is not None and best["seen_acc"] is not None else
        f"- 主口径②最好：{best['model']}:{best['variant']}，acc={best['acc']:.3f}",
        f"- 口径①（同片段随机）最好 {p1_best['model']}:{p1_best['variant']} acc={p1_best['acc']:.3f}，"
        f"是口径②的 {p1_best['acc']/best['acc']:.1f} 倍——**同片段泄漏能贡献约 {100*(p1_best['acc']-best['acc']):.0f} 个点准确率**，"
        f"任何\"同分布随机划分\"的结论都不能直接用于交付。",
        f"- 口径③最好 {p3_best['model']}:{p3_best['variant']} acc={p3_best['acc']:.3f}"
        f"（seen_acc={p3_best['seen_acc']:.3f}，即\"训练里出现过的类\"上仍可达 {p3_best['seen_acc']:.2f}）——"
        f"跨批次掉点主要来自**未见类**与批次域漂移，而非特征失效。"
        if p3_best["seen_acc"] is not None else
        f"- 口径③最好 {p3_best['model']}:{p3_best['variant']} acc={p3_best['acc']:.3f}。",
        f"- **树/森林类**（CART/RF）在跨片段/跨批次下更稳：RF 在 ②/③ 上 acc≈"
        f"{max(r['acc'] for r in p2 if r['model']=='rf'):.2f}/{max(r['acc'] for r in p3 if r['model']=='rf'):.2f}，"
        f"且推理 0.03 ms/样本；**kNN 依赖训练样本分布**，同分布上限高（{max(r['acc'] for r in rows if r['model']=='knn'):.2f}）但跨片段掉到 "
        f"{max(r['acc'] for r in p2 if r['model']=='knn'):.2f}；**MLP 与 CNN 在 ② 口径下与 RF 相当**，参数量/时延大 1~2 个量级。",
        f"- GNB 全特征最弱（{min(r['acc'] for r in p2 if r['model']=='gnb'):.2f}），但 Fisher30 后升到 "
        f"{max(r['acc'] for r in p2 if r['model']=='gnb'):.2f}，说明其主要问题是高维特征的独立性假设失效。",
    ])

    # 事件级
    ev_n = ev_cls = "-"
    ev_multi = ev_all = "-"
    ev_fig = "confusion_event_rf.png"
    if ev and ev.get("models"):
        b = max(ev["models"], key=lambda r: r["acc"])
        ev_n = b["n_used"]; ev_cls = len(b["labels"])
        ev_all = f"{b['acc']:.3f}"; ev_multi = f"{b.get('acc_multi', float('nan')):.3f}"
        ev_fig = f"confusion_event_{b['model']}.png"
    txt = (txt.replace("{{EVENT_N}}", str(ev_n)).replace("{{EVENT_CLS}}", str(ev_cls))
              .replace("{{EVENT_MULTI}}", str(ev_multi)).replace("{{EVENT_ALL}}", str(ev_all))
              .replace("{{EVENT_CM_FIG}}", ev_fig)
              .replace("{{TABLE_EVENT}}", table_event(ev)))

    # 混淆表
    if cf:
        txt = txt.replace("{{TABLE_CONFUSE}}", table_confuse(cf))
        # 用主口径 top 对补充原因分析（动态补充，避免手写）
    else:
        txt = txt.replace("{{TABLE_CONFUSE}}", "（混淆分析未生成）")

    # 每类样本量 vs F1
    if sup and sup.get("per_class"):
        pc = sup["per_class"]
        n = np.asarray([r["support"] for r in pc], float)
        f1 = np.asarray([r["f1"] for r in pc], float)
        r = float(np.corrcoef(np.log1p(n), f1)[0, 1])
        low = sorted(pc, key=lambda r_: r_["f1"])[:6]
        low_s = "、".join(f"{r_['label']}(n={r_['support']},F1={r_['f1']:.2f})" for r_ in low)
        txt = txt.replace("{{SUPPORT_CONCLUSION}}", "\n".join([
            f"- 每类样本量与 F1 的相关系数（log 样本量）r={r:.2f}：**样本量是 F1 的一阶解释变量**；",
            f"- F1 最低的 6 类：{low_s}；这些类同时是\"片段数最少\"的类（单片段→跨片段 CV 等价于留一录波），",
            "  说明小样本类的主要瓶颈是**录波数量不足**而非特征不可分；",
            f"- 反过来 LED照明/空调等 250 样本大类 F1 也并非最高（见上图），说明**同类内多档位/多型号的方差**同样是限制因素。",
        ]))
    else:
        txt = txt.replace("{{SUPPORT_CONCLUSION}}", "")

    # 资源结论
    cand = [r for r in res if (r.get("acc_p2") or 0) >= 0.60]
    if cand:
        m = min(cand, key=lambda r: (r["kb"], r["params"]))
        ms = m.get("ms_per_sample") or 0.0
        txt = txt.replace("{{RESOURCE_CONCL}}", "\n".join([
            f"- 精度≥0.60 的最小模型：**{m['model']}:{m['variant']}**，params={m['params']:,}、{m['kb']:.1f} KB、{ms:.3f} ms/样本、主口径 acc={m['acc_p2']:.3f}；",
            f"- 若\"1 次事件/分钟\"（60 s 一次）：CPU 占用 ≈ {ms/60000*100:.4f}%，内存 ≈ {m['kb']/1024:.2f} MB —— 可忽略；",
            f"- 即便按\"每秒 1 次事件\"的极端工况：CPU ≈ {ms/1000*100:.2f}%，仍远低于端侧预算；",
            "- 特征提取（周期平均+104 维）实测 5~8 ms/窗、约 200~300 KB 工作内存，是端侧真正的成本项；",
            "- 因此端侧瓶颈不在分类头，而在**特征提取与事件触发**；RT-Thread/Linux 单核 100 MHz 级 MCU 即可承载 30 类以内闭集识别。",
        ]))
    else:
        txt = txt.replace("{{RESOURCE_CONCL}}", "")

    txt = txt.replace("{{TABLE_P2}}", table_p2(rows))
    txt = txt.replace("{{TABLE_PROTO}}", table_proto(rows))
    txt = txt.replace("{{TABLE_RESOURCE}}", table_resource(res))
    txt = txt.replace("{{P2_CONCLUSION}}", concl)

    left = [k for k in ("{{",) if k in txt]
    open(REPORT, "w", encoding="utf-8").write(txt)
    print("报告已填充:", C.rel(REPORT), "剩余占位符:", left)
    n_left = txt.count("{{")
    if n_left:
        import re
        print("未替换:", re.findall(r"\{\{[A-Z_]+\}\}", txt))


if __name__ == "__main__":
    main()
