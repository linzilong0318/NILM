# -*- coding: utf-8 -*-
"""s04：构建稳态特征库（单负载 25 片段 + 多负载稳态片段）。

产物
----
outputs/cache/t2/steady_feats.npz       特征库（X/y/group/feat_names/Xw/元数据）
outputs/features/steady_feature_spec.md  特征规格说明（自动生成）
outputs/metrics/steady_dataset.json      数据集统计（各类样本数/片段统计/耗时）
outputs/figures/t2/class_counts.png      各类样本量柱状图

可独立重跑：
    python scripts/s04_steady_features.py [--max-per-class 250] [--max-win-single 60]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from nilm_jx import config as C
from nilm_jx.features import steady as ST
from nilm_jx.utils import plot as PL


def class_counts(y):
    vals, cnt = np.unique(np.asarray(y).astype(str), return_counts=True)
    order = np.argsort(cnt)[::-1]
    return {str(vals[i]): int(cnt[i]) for i in order}


def write_spec(path, cfg, d, counts, source_counts):
    docs = ST.feature_docs()
    lines = []
    lines.append("# 稳态特征规格说明（T2）")
    lines.append("")
    lines.append("本文件由 scripts/s04_steady_features.py 自动生成，记录稳态特征库的"
                 "特征定义、归一化方式与样本构造口径。")
    lines.append("")
    lines.append("## 1. 样本构造")
    lines.append("")
    lines.append("- 数据源：")
    lines.append("  - 单负载切分片段 25 个（config.SINGLE_LOAD_DIR，13~2159 s，ch1~ch6）")
    lines.append("  - 多负载稳态片段 213 个（L.list_multiload_split_segments()），"
                 "仅保留**活跃设备集合可唯一映射到单一类别**的片段（如 LED1~3、洗衣机、"
                 "卧室空调），多设备组合片段留作 T4 分解/组合验证，不进入单负载分类训练集。")
    lines.append("- 窗：1 s（6400 点）滑窗，步进 0.5 s；每个片段最多取 "
                 f"max_win_single={cfg.max_win_single}（单负载）/ "
                 f"max_win_split={cfg.max_win_split}（多负载）个窗，时间上等间隔采样，"
                 f"窗间最小间隔 {cfg.min_sep_s} s。")
    lines.append("- 稳态判据（剔除开/关暂态）：")
    lines.append("  1. 运行态：窗功率 P > on_thr = 关机底噪 + max(5 W, 15%)，"
                 "底噪取片段内 <8 W 低功率窗的 10 分位；无低功率窗的片段视为恒开，不设门限。")
    lines.append(f"  2. 窗内平稳：窗内 5 个 0.2 s 子块功率变异系数 < {cfg.within_rel_std_max:.0%}")
    lines.append(f"  3. 邻窗平稳：与左右相邻窗的功率相对差 < {cfg.neighbor_dp_rel:.0%}"
                 "（排除阶跃/斜坡）")
    lines.append("  4. 电压有效：V_rms > 20 V")
    lines.append(f"- dominant 标记：|P - 片段稳态功率中位数|/中位数 <= {cfg.dominant_dp_rel:.0%}，"
                 "即任务书\"与整段中位功率偏离>15%\"口径；主库保留全部稳态运行窗"
                 "（多档负荷的次要档位也是合法稳态运行态），该标记用于\"仅主档位\"敏感性实验。")
    lines.append(f"- 类别下采样：每类最多 {cfg.max_per_class} 个窗（分层随机，seed={cfg.seed}）。")
    lines.append(f"- 总样本数：{len(d['y'])}；类别数：{len(counts)}；"
                 f"片段组数：{len(set(d['group'].tolist()))}")
    lines.append("")
    lines.append("## 2. 特征表（共 %d 维）" % len(ST.FEATURE_NAMES))
    lines.append("")
    lines.append("| # | 特征名 | 分组 | 含义 | 归一化/量纲 |")
    lines.append("|---|---|---|---|---|")
    for i, name in enumerate(ST.FEATURE_NAMES):
        grp = next((g for g, ns in ST.FEATURE_GROUPS.items() if name in ns), "-")
        desc, unit, _ = docs.get(name, ("-", "-", grp))
        lines.append(f"| {i + 1} | {name} | {grp} | {desc} | {unit} |")
    lines.append("")
    lines.append("## 3. 分组统计")
    lines.append("")
    lines.append("| 分组 | 维数 |")
    lines.append("|---|---|")
    for g, ns in ST.FEATURE_GROUPS.items():
        lines.append(f"| {g} | {len(ns)} |")
    lines.append(f"| **合计** | **{len(ST.FEATURE_NAMES)}** |")
    lines.append("")
    lines.append("## 4. 各类样本量")
    lines.append("")
    lines.append("| 类别 | 样本数 | 单负载来源 | 多负载片段来源 |")
    lines.append("|---|---|---|---|")
    src = d["source"]
    for cls, n in counts.items():
        ns_single = int(((d["y"] == cls) & (src == "single")).sum())
        ns_split = int(((d["y"] == cls) & (src == "split")).sum())
        lines.append(f"| {cls} | {n} | {ns_single} | {ns_split} |")
    lines.append("")
    lines.append("## 5. 与暂态特征拼接的接口（供 T3 使用）")
    lines.append("")
    lines.append("特征库已预留外部特征矩阵拼接接口，T3 产出暂态特征后可直接合并训练：")
    lines.append("")
    lines.append("    from nilm_jx.features import steady as ST")
    lines.append("    d = ST.load_dataset('outputs/cache/t2/steady_feats.npz')")
    lines.append("    ids = ST.make_sample_ids(d)        # 样本 id = group@t_center")
    lines.append("    Xe, ext_names = ST.load_external_features(")
    lines.append("        'outputs/cache/t3/transient_feats.npz', sample_ids=ids)   # 按 id 对齐")
    lines.append("    X, names = ST.concat_feature_blocks(d['X'], d['feat_names'], Xe, ext_names)")
    lines.append("")
    lines.append("约定：外部 npz 至少含键 ids（与 make_sample_ids 一致）、X（n x F_ext），"
                 "可选 feat_names；缺失样本填 0。")
    lines.append("")
    lines.append("## 6. 特征库 npz 字段")
    lines.append("")
    lines.append("| 键 | 说明 |")
    lines.append("|---|---|")
    lines.append("| X | (n, %d) float64 稳态特征矩阵 |" % len(ST.FEATURE_NAMES))
    lines.append("| y | (n,) 规范类名（config.SINGLE_LOAD_CLASSES + 冰箱）|")
    lines.append("| feat_names | (F,) 特征名，顺序同 X 列 |")
    lines.append("| group | (n,) 片段级分组 id（分组 CV 防泄漏）|")
    lines.append("| chunk | (n,) 片段内 10 s 块 id（片段内分隔敏感性协议）|")
    lines.append("| source | (n,) single / split |")
    lines.append("| path / t_center / p_w / v_rms / i_rms | 样本溯源元数据 |")
    lines.append("| dominant | (n,) bool，是否主档位窗 |")
    lines.append("| Xw | (n, 2, 128) float32 周期平均 I/V 波形（幅值归一，供 1D-CNN）|")
    lines.append("| ids | (n,) str 样本 id = group@t_center（跨库对齐用）|")
    lines.append("| cfg_json / info_json | 扫描参数 / 每片段统计 |")
    lines.append("")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return path


def main():
    ap = argparse.ArgumentParser(description="构建稳态特征库")
    ap.add_argument("--max-per-class", type=int, default=250)
    ap.add_argument("--max-win-single", type=int, default=60)
    ap.add_argument("--max-win-split", type=int, default=20)
    ap.add_argument("--out", type=str,
                    default=os.path.join(C.CACHE_ROOT, "t2", "steady_feats.npz"))
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    cfg = ST.SteadyConfig(max_per_class=args.max_per_class,
                          max_win_single=args.max_win_single,
                          max_win_split=args.max_win_split)
    t0 = time.time()
    print("=" * 78)
    print("s04 稳态特征库构建")
    print("=" * 78)
    d = ST.build_dataset(cfg, verbose=not args.quiet)
    dt = time.time() - t0
    counts = class_counts(d["y"])
    source_counts = {s: int((d["source"] == s).sum()) for s in ("single", "split")}
    X = d["X"]
    print("-" * 78)
    print(f"样本数 {len(d['y'])}  特征维数 {X.shape[1]}  类别数 {len(counts)}  "
          f"片段组数 {len(set(d['group'].tolist()))}  耗时 {dt:.1f}s")
    print(f"来源: {source_counts}  主档位窗占比: {float(d['dominant'].mean()):.2f}")
    print("各类样本数: " + ", ".join(f"{k}:{v}" for k, v in counts.items()))
    n_bad = int((~np.isfinite(X)).any(axis=1).sum())
    print(f"非有限值样本: {n_bad}")

    ST.save_dataset(args.out, d)
    print(f"特征库已保存: {args.out}  ({os.path.getsize(args.out) / 1e6:.2f} MB)")
    spec = write_spec(os.path.join(C.CODE_ROOT, "outputs", "features",
                                   "steady_feature_spec.md"),
                      cfg, d, counts, source_counts)
    print(f"特征规格说明: {spec}")

    infos = d["info"]
    ok = [i for i in infos if i.get("status") == "ok"]
    unreadable = [i["path"] for i in infos if i.get("status") != "ok"]
    keep_keys = ("path", "status", "source", "label", "n_win", "n_steady", "n_used",
                 "off_floor", "on_thr", "base_p", "n_dominant")
    ds_stats = {
        "n_samples": int(len(d["y"])),
        "n_features": int(X.shape[1]),
        "n_classes": int(len(counts)),
        "n_groups": int(len(set(d["group"].tolist()))),
        "n_segments_total": len(infos),
        "n_segments_ok": len(ok),
        "n_segments_no_steady": int(sum(1 for i in ok if i["n_used"] == 0)),
        "unreadable_segments": unreadable,
        "class_counts": counts,
        "source_counts": source_counts,
        "dominant_frac": float(d["dominant"].mean()),
        "n_nonfinite": n_bad,
        "feat_groups": {g: len(ns) for g, ns in ST.FEATURE_GROUPS.items()},
        "cfg": cfg.to_dict(),
        "elapsed_s": round(dt, 1),
        "files": {"features": C.rel(args.out), "spec": C.rel(spec)},
        "segment_info": [{k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in i.items() if k in keep_keys} for i in infos],
    }
    mp = os.path.join(C.METRIC_ROOT, "steady_dataset.json")
    with open(mp, "w", encoding="utf-8") as fh:
        json.dump(ds_stats, fh, ensure_ascii=False, indent=1)
    print(f"数据集统计: {mp}")

    fig_dir = os.path.join(C.FIG_ROOT, "t2")
    os.makedirs(fig_dir, exist_ok=True)
    labels = list(counts.keys())[::-1]
    vals = [counts[k] for k in labels]
    im = PL.bar_plot(vals, labels=labels, title="稳态样本量（按类别，n=%d）" % len(d["y"]),
                     xlabel="样本数", horizontal=True, size=(760, 620))
    PL.save(im, os.path.join(fig_dir, "class_counts.png"))
    print(f"图: {os.path.join(fig_dir, 'class_counts.png')}")
    print("s04 完成")


if __name__ == "__main__":
    main()
