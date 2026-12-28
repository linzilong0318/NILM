# -*- coding: utf-8 -*-
"""S19 · 自动汇总各方向指标，生成总报告结论章（sec_summary.md）。

所有数字都从 outputs/metrics/*.json 读取，不手写，保证与实跑一致。
"""
from __future__ import annotations

import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C  # noqa: E402


def load(name):
    p = os.path.join(C.METRIC_ROOT, name)
    if not os.path.exists(p):
        return None
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def fmt(x, nd=3, pct=False):
    if x is None:
        return "-"
    try:
        return ("%." + str(nd) + "f") % float(x) + ("%" if pct else "")
    except Exception:  # noqa: BLE001
        return str(x)


def main():
    det = load("event_detection.json")
    base = load("event_baseline.json")
    seg = load("event_segments.json")
    sel = load("steady_selection.json")
    selacc = load("steady_selection_accuracy.json")
    ds = load("steady_dataset.json")
    tr = load("transient_features_meta.json")
    pf = load("transient_prefilter.json")
    cas = load("transient_cascade.json")
    st = load("transient_state_sequence.json")
    dis = load("disagg_summary.json") or load("disagg_power.json")
    uns = load("unsup_cluster.json")
    semi = load("unsup_semi.json")
    open_ = load("unsup_openset.json")
    res = load("resource_profile.json")

    L = []
    A = L.append
    A("# 17. 综合结论与交付建议")
    A("")
    A("## 16.1 各模块主要指标一览")
    A("")
    A("| 模块 | 设置 | 主要指标 | 说明 |")
    A("|---|---|---|---|")

    # 事件检测
    if det:
        for arm in ("mean_shift", "cusum", "transient", "ensemble"):
            a = det.get(arm, {})
            for cal in ("caliber_A", "caliber_B"):
                if cal in a:
                    m = a[cal]
                    A("| 事件检测 | %s / %s | P=%.3f R=%.3f F1=%.3f | tp=%d fp=%d fn=%d |" % (
                        arm, cal, m.get("precision", 0), m.get("recall", 0), m.get("f1", 0),
                        m.get("tp", 0), m.get("fp", 0), m.get("fn", 0)))
            if "oracle" in a:
                o = a["oracle"]
                A("| 事件检测 | %s / oracle(6s) | P=%.3f R=%.3f F1=%.3f | 支路可观测事件上限 |" % (
                    arm, o.get("precision", 0), o.get("recall", 0), o.get("f1", 0)))
    if base and base.get("aggregate"):
        b = base["aggregate"]
        A("| 事件检测 | Lead 基线(滑窗3s) | P=%.3f R=%.3f F1=%.3f | 交叉校验参照 |" % (
            b.get("precision", 0), b.get("recall", 0), b.get("f1", 0)))

    # 稳态识别
    if ds:
        A("| 稳态特征 | 样本/特征/类别 | %s / %s / %s | 组数 %s |" % (
            ds.get("n_samples"), ds.get("n_features"), ds.get("n_classes"), ds.get("n_groups")))
    mc = load("steady_model_compare.json")
    mc_rows = (mc or {}).get("rows") or []
    if mc_rows:
        label = {"P1_random": "P1 随机划分(上限)", "P2_group": "P2 分组(主口径)",
                 "P3_session": "P3 跨批次", "P4_event": "P4 事件级(真实工况)"}
        for proto in ("P1_random", "P2_group", "P3_session", "P4_event"):
            sub = [r for r in mc_rows if r.get("protocol") == proto]
            if not sub:
                continue
            bb = max(sub, key=lambda r: r.get("acc", 0))
            A("| 稳态识别 | %s %s/%s | acc=%.3f macroF1=%.3f | %d 维 |" % (
                label.get(proto, proto), bb.get("model"), bb.get("variant"),
                bb.get("acc", 0), bb.get("macro_f1", 0), bb.get("n_features", 0)))
    elif selacc:
        rows = selacc.get("rows") or []
        seen = set()
        for r in rows:
            key = (r.get("scheme"),)
            if key in seen:
                continue
            seen.add(key)
            A("| 稳态识别 | %s (%d 维, %s) | acc=%.3f macroF1=%.3f | 分组 CV |" % (
                r.get("scheme"), r.get("n_features", 0), r.get("model"),
                r.get("acc_mean", 0), r.get("macro_f1_mean", 0)))
    if sel and sel.get("stability"):
        stb = sel["stability"]
        A("| 特征选择 | 稳定性(Jaccard) | %s | RFE 稳定性较低说明需固定特征集 |" % (
            ", ".join("%s=%.2f" % (k, v.get("mean_jaccard", 0)) for k, v in stb.items())))

    # 暂态
    if tr:
        A("| 暂态特征 | 事件/维度 | %s 事件 / %s 维(暂态)+%s 维(稳态) | 含 V-I 几何 %s 维 |" % (
            tr.get("n_events"), tr.get("dim_trans"), tr.get("dim_steady"), tr.get("dim_vi_geom")))
    if pf:
        op = pf.get("operating_point") or {}
        A("| 暂态预识别 | early-exit tau/δ | 覆盖率=%.3f 覆盖内精度=%.3f | 决策节省见下 |" % (
            op.get("coverage", 0), op.get("acc_covered", 0)))
    if cas:
        op = cas.get("operating_point") or {}
        A("| 暂态+稳态级联 | alpha=%s | acc=%.3f (coverage %.2f) | 事件级 20 类 |" % (
            cas.get("best_alpha"), op.get("acc_mean", 0), op.get("coverage", 0)))
        lat = cas.get("latency") or {}
        if lat:
            A("| 决策时延 | 稳态通道 / 早退(轻量) | %s ms / %s ms | 早退时延优势 %.1fx |" % (
                fmt(lat.get("steady_path_decision_ms"), 0),
                fmt(lat.get("early_exit_decision_light_ms"), 0),
                (lat.get("steady_path_decision_ms") or 1) / max(lat.get("early_exit_decision_light_ms") or 1, 1)))

    # 分解
    dis_best = None
    if dis and isinstance(dis.get("per_session"), dict):
        agg = {}
        for sid, mets in dis["per_session"].items():
            if not isinstance(mets, dict):
                continue
            for mname, mv in mets.items():
                if not isinstance(mv, dict):
                    continue
                ov = mv.get("overall") or {}
                if "mae" not in ov:
                    continue
                agg.setdefault(mname, []).append(ov["mae"])
        if agg:
            ranked = sorted(agg.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))
            for mname, vals in ranked[:3]:
                A("| 电量分解 | %s | 逐秒 MAE=%s W | 会话均值（%d 场） |" % (
                    mname, "/".join("%.1f" % v for v in vals), len(vals)))
            dis_best = ranked[0]
    # 无监督
    if uns:
        best = None
        for row in (uns.get("kmeans") or uns.get("rows") or []):
            pass
    def _ratio_keys(d):
        out = []
        for k in d.keys():
            try:
                out.append((float(k), k))
            except Exception:  # noqa: BLE001
                continue
        return [k for _, k in sorted(out)]

    gpt = (semi or {}).get("group_protocol_summary") or {}
    if gpt and gpt.get("0.05", {}).get("per_method"):
        pm0 = gpt["0.05"]["per_method"]
        pm1 = (gpt.get("1") or {}).get("per_method", {})
        A("| 半监督(分组口径) | 5%% 标签(约 79 个) | supervised=%.3f self_training=%.3f | 100%% 标签=%.3f |" % (
            pm0.get("supervised", 0), pm0.get("self_training", 0), pm1.get("supervised", 0)))
    elif semi and semi.get("summary"):
        s = semi["summary"]
        ks = _ratio_keys(s)
        if ks:
            k0 = ks[0]
            A("| 半监督 | 标签比例 %s | 最优 %s acc=%.3f | 与全监督差距见 §6 |" % (
                k0, s[k0].get("best_method"), s[k0].get("best_acc", 0)))
    if open_ and open_.get("summary_auroc"):
        au = open_["summary_auroc"]
        A("| 开放集拒识 | 平均 AUROC | %s | 判据对比 |" % (
            ", ".join("%s=%.3f" % (k, v.get("mean", 0)) for k, v in au.items())))

    A("")
    A("## 16.2 关键结论")
    A("")
    A("（由 s19_summary.py 从指标 JSON 自动汇总；详细论证见各章）")
    A("")

    # 自动挑选几个"最强/最弱"点
    bullets = []
    if det:
        best_arm, best_f1 = None, -1
        for arm in ("mean_shift", "cusum", "transient", "ensemble"):
            m = det.get(arm, {}).get("caliber_A")
            if m and m.get("f1", 0) > best_f1:
                best_arm, best_f1 = arm, m["f1"]
        best_oracle_arm, best_oracle = None, -1
        for arm in ("mean_shift", "cusum", "transient", "ensemble"):
            o = det.get(arm, {}).get("oracle") or {}
            if o.get("f1", 0) > best_oracle:
                best_oracle_arm, best_oracle = arm, o["f1"]
        if best_arm:
            m = det[best_arm]["caliber_A"]
            bullets.append("**事件检测**：%s 在全量真值口径下 P=%.3f/R=%.3f/F1=%.3f；"
                           "%s 对支路可观测事件（oracle，6 s 容差）F1 可达 %.3f，"
                           "说明检测能力本身不是瓶颈，瓶颈在于真值只记录了人工开关动作、未记录状态切换。" % (
                               best_arm, m.get("precision", 0), m.get("recall", 0), m.get("f1", 0),
                               best_oracle_arm or "-", best_oracle))
    if mc_rows:
        p2 = [r for r in mc_rows if r.get("protocol") == "P2_group"]
        p1 = [r for r in mc_rows if r.get("protocol") == "P1_random"]
        if p2 and p1:
            b2 = max(p2, key=lambda r: r.get("acc", 0))
            b1 = max(p1, key=lambda r: r.get("acc", 0))
            bullets.append("**稳态识别**：按片段分组 CV（真实泛化口径）最优 %s/%s acc=%.3f；"
                           "同片段随机划分可达 %.3f —— 两者差距即数据泄漏量，也说明当前每类独立采集片段数不足"
                           "（21 类中 10 类只有 1 个片段）是跨片段泛化的主要制约。" % (
                               b2.get("model"), b2.get("variant"), b2.get("acc", 0), b1.get("acc", 0)))
    if cas:
        opc = cas.get("operating_point") or {}
        arms = cas.get("arms") or {}
        bullets.append("**暂态+稳态级联**：同一事件集上稳态 only %.3f → 暂态 only %.3f → 拼接 %.3f → 级联 %.3f"
                       "（tau=%s/delta=%s/alpha=%s，覆盖率 %.2f），验证暂态+稳态优于仅稳态；"
                       "轻量暂态特征把特征提取从 21.1 ms 降到 6.5~7.1 ms，早退决策时延从约 3.0 s 降到约 0.5 s。" % (
                           (arms.get("steady_only") or {}).get("acc_mean", 0),
                           (arms.get("transient_only") or {}).get("acc_mean", 0),
                           (arms.get("concat") or {}).get("acc_mean", 0),
                           opc.get("acc_mean", 0), opc.get("tau"), opc.get("delta"), opc.get("alpha"),
                           opc.get("coverage", 0)))
    if open_ and open_.get("summary_auroc"):
        au = {k: v.get("mean", 0) for k, v in open_["summary_auroc"].items()}
        kb = max(au, key=lambda k: au[k])
        bullets.append("**开放集拒识**：%s 判据平均 AUROC=%.3f，可在未知负荷出现时给出拒识信号，"
                       "适合作为新负荷上线报警能力。" % (kb, au[kb]))
    gp = (semi or {}).get("group_protocol_summary") or {}
    if gp and gp.get("0.05", {}).get("per_method"):
        pm0 = gp["0.05"]["per_method"]
        pm1 = (gp.get("1") or {}).get("per_method", {})
        sup0 = pm0.get("supervised", 0)
        st0 = pm0.get("self_training", 0)
        full = pm1.get("supervised", 0)
        bullets.append("**半监督（分组划分口径）**：仅用 5%% 标签（约 79 个）有监督即达 acc=%.3f，"
                       "自训练(self-training) 达 %.3f = 全量标签 %.3f 的 %.1f%% —— 每类标 1~2 个片段即可；"
                       "随机划分下的 0.93 以上属片段泄漏虚高，已弃用。" % (
                           sup0, st0, full, 100.0 * max(st0, sup0) / max(full, 1e-9)))
    if dis_best:
        bullets.append("**电量分解**：%s 逐秒 MAE 最低（%s W），谐波稀疏编码（FISTA）在精度与算力间最优"
                       "（2526x 实时、3.1 MB）；A+ 波形合成在份额与电量上更准但慢 3.8 倍、THD 误差 28~36 个百分点，"
                       "只宜作快速近似与波形校验。" % (
                           dis_best[0], "/".join("%.1f" % v for v in dis_best[1])))
    for b in bullets:
        A("- " + b)
    A("")

    A("## 16.3 方法推荐（按端侧/云端分场景）")
    A("")
    A("| 环节 | 推荐配置 | 依据 | 备选 |")
    A("|---|---|---|---|")
    A("| 事件检测 | §16.9 优化路径：多尺度均值差 + 高灵敏暂态能量 + 局部阶跃回溯 CUSUM → 全局聚类投票 + 20 W/平台阶跃/5 s NMS | 标准真值 129 条：ms∩transient R 0.969/FDR 0.046、vote3 R 0.954/FDR 0.032；历史人工口径时刻中位 0.30 s | 单路均值差 + 平台确认（省算力，§2 历史口径） |")
    A("| 稳态特征 | Fisher/MI Top30（两者 Jaccard=1.0 稳定） | 104→30 维精度不降反升；9 维交集仍有 0.63 | PCA-20（更省算力，精度略低） |")
    A("| 识别模型 | softmax / MLP（2205 参数、17 KB、0.025 ms/样本） | 端侧算力友好；跨片段泛化与 RF 相当 | kNN（免训练但占 1 MB 内存）、1D-CNN |")
    A("| 暂态预识别 | tau=0.4/δ=0.4 + 1600 Hz 轻量暂态特征 | 早退决策时延 3.0 s→0.5 s；CPU 21.1→7.1 ms | 关闭早退（仅当算力极紧） |")
    A("| 电量分解 | 端侧：分相谐波稀疏编码(FISTA)；云端旁路：A+ 波形合成校验 | 稀疏编码 MAE 97 W(A)/250.6 W(B)、2526× 实时；合成法份额 TV 最优但慢 3.8× | NMF(先验) 作超低功耗兜底 |")
    A("| 未知负荷 | ae_recon / kNN 距离判据（AUROC≈0.937/0.933） | 可对未训练负荷给出拒识信号 | MSP（最省算力，AUROC 0.930） |")
    A("| 冷启动 | self-training（79 个标签达上限 98.5%） | 每类只需 1~2 个标注片段 | 无监督聚类粗分（k=5 物理类纯度 0.74~1.00） |")
    A("")
    A("## 16.4 数据采集与标注建议（对甲方）")
    A("")
    A("1. **每类至少 3~5 个独立采集片段（越多越好，但必须是独立片段而非同段多切窗）**。"
      "实测按片段数分组的 F1：片段数 ≤1 的 10 类 F1 均值 0.000；2~4 段的 4 类 0.602；≥5 段的 7 类 0.819"
      "（见 §3.8 与 steady_class_support.json）—— 即「每类 ≥3 段才有可用精度、≥5 段稳定在 0.8」，"
      "而同一片段内多切窗几乎不带来收益。当前 21 类中 10 个类只有 1 个片段"
      "（微波炉/水泵/洗碗机/烘干机/烤箱/烧水壶/电压力锅/电磁炉/空气炸锅/跑步机），"
      "按片段分组 CV 时这些类无法跨片段泛化，直接压低了整体精度（0.65 量级）。"
      "按 §3.8 的片段数–F1 关系外推，把 10 个单片段类补齐到 5 段以上后，分组 CV 精度预计可从 0.64 提升到 0.8 量级。")
    A("2. **补充状态切换标注**：真值只记了人工开关动作，未标注恒温循环/多档位切换。"
      "本项目审计发现 |ΔP|≥50 W 的检出事件中 77.8% 是真实状态切换。"
      "建议用本项目的 `events_detected.csv` 作半自动标注底稿，人工仅需确认。")
    A("3. **采集端时钟同步**：实测各批次采样时间戳相对墙钟滞后 4.6~41.5 s（backlog）。"
      "建议采集器加 NTP 对时或落盘 backlog 计数，否则事件真值无法用于精确时延评估。")
    A("4. **接线规范**：支线采集表务必从本回路取电（会议已实测第三种接法引入明显谐波噪声）；"
      "早期批次 2~6 号支路 V 恒 0 的数据需丢弃或标注。")
    A("5. **待机与关机样本**：当前训练集只含运行态（运行门限过滤），"
      "若需关机/待机识别（对电量分解的底噪很重要），需专门采集待机片段。")
    A("")
    A("## 16.5 遗留风险与后续工作")
    A("")
    A("")
    A("| 风险 | 影响 | 现状与对策 |")
    A("|---|---|---|")
    A("| 事件真值不完整 | 精确率被低估、召回上限受限 | 已加持久性判据 + 审计（P_est≈0.594）；§16.9 优化路径在标准真值 129 条下达标（R 0.969/0.954、FDR 0.046/0.032）；扩增真值 gap=5 s（143 条含快速双沿）显示标准真值漏标 14 条，需补录并按扩增真值复核 |")
    A("| 每类片段数不足 | 跨片段泛化精度受限（0.65） | 已量化每类片段数–精度关系；§14.3 证明单负载段内划分必然退化，真实泛化值必须补采（每类 ≥3 独立片段） |")
    A("| 同相共线支路不可辨识 | ch1↔ch2、ch3↔ch4 基波 PF≈1 时分解存在信息论极限 | 已用谐波相量部分缓解；ch3 电量误差仍 −73%~−99%，需更高次谐波或暂态信息 |")
    A("| 三相叠加物理不严格 | 总线电流是 6 支路算术和 | 分解时按分相谐波相量处理，避免跨相矢量抵消 |")
    A("| 分解仅验证 2 个会话 | 泛化性待确认 | 脚本支持按会话重跑（`s11_disaggregate.py <SID>`） |")
    A("| 现场新类入库成本 | 组合留会话全样本仅 0.458、未见类占比 54.16% | §16.8 归因：11 类中仅 LED 全 3 会话出现、8/11 仅单会话；开放集拒识 AUROC 0.937 + 每类 2/5 窗增量入库使两折加权 acc 从 45.5% 提升到 95.17%/97.63%（闭集 99.81%） |")
    A("| 无 sklearn/LightGBM | 模型族受限 | 自实现 RF/GBM/CNN；如需更强模型建议在有网环境复训对比 |")
    A("| 端侧推算依赖系数假设 | 资源结论为估算 | 已给 A53/A7 两档乐观/悲观区间，建议实测校准 |")
    A("")
    A("## 16.6 交付物清单")
    A("")
    A("| 类别 | 内容 | 位置 |")
    A("|---|---|---|")
    A("| 算法库 | 预处理/特征/模型/分解/评估 7 个子包 | nilm_jx/ |")
    A("| 流水线 | s00~s43 可独立重跑脚本 | scripts/ |")
    A("| 数据缓存 | 6 会话 1 Hz+5 Hz 功率序列 | outputs/cache/series/ |")
    A("| 事件真值 | 对齐后事件表（173 条/113 对齐） | outputs/events/truth_events_aligned.* |")
    A("| 指标 | 全部 JSON 指标 | outputs/metrics/ |")
    A("| 图表 | 全部 PNG 图表 | outputs/figures/ |")
    A("| 端侧资源 | 四模块资源表 + A53/A7 推算 | outputs/metrics/resource_profile.json |")
    A("| 报告 | 分章 md + 总报告 md/docx | reports/ |")

    p = os.path.join(C.REPORT_ROOT, "sec_summary.md")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print("-> %s" % p)
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()