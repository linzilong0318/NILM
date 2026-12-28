# -*- coding: utf-8 -*-
"""s35_experiments.py —— 生成 §13「实验设置、完整特征清单与全部指标对照」。

补三样此前分散在各章、读者要翻很多页才能拼起来的东西：
1. 完整特征清单：稳态 104 维 + 暂态 48 维（逐维给名称、所属域、定义、单位、是否入 Fisher-30）；
2. 训练/验证/测试的划分：识别（单/多负载四口径）、事件（22 类 574 窗）、分解（两场）、在线（6 场）逐项给出样本数与折划分；
3. 全部指标对照列表：识别 13 组合 × 三口径、事件检测 4 检测器 × 3 口径、事件级识别 4 模型、分解 6 方法 × 2 场、无监督/半监督/开放集、在线 6 配置、端侧资源。
训练收敛曲线复用 train_curves.json 的逐轮数据（本章给出裁剪后的逐轮数值表）。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C

REP = os.path.join(C.REPORT_ROOT, "sec_experiments.md")
FIG = "../outputs/figures/t7"
MODEL_CN = {"knn": "kNN", "gnb": "高斯NB", "tree": "决策树", "rf": "随机森林", "mlp": "MLP", "cnn1d": "1D-CNN"}
PROTO_CN = {"P1_random": "P1 随机划分", "P2_group": "P2 分组划分（主口径）", "P3_session": "P3 留一批次", "P4_event": "P4 事件级"}
DH = chr(10)


def load(name):
    with open(os.path.join(C.METRIC_ROOT, name), encoding="utf-8") as f:
        return json.load(f)


HARM = {2: "2 次", 3: "3 次", 4: "4 次", 5: "5 次", 6: "6 次", 7: "7 次", 8: "8 次",
        9: "9 次", 10: "10 次", 11: "11 次", 12: "12 次", 13: "13 次", 14: "14 次", 15: "15 次"}
BANDS = ["0~50 Hz", "50~150 Hz", "150~350 Hz", "350~750 Hz", "750~1500 Hz", "1500~3200 Hz"]
SBANDS = ["0~50 Hz", "50~150 Hz", "150~350 Hz", "350~750 Hz", "750~3200 Hz"]
EXPLICIT = {
    "logP": ("功率", "有功功率对数 log10(P+1)", "log W"),
    "logS": ("功率", "视在功率对数 log10(S+1)", "log VA"),
    "logQ": ("功率", "无功功率对数 log10(abs(Q)+1)", "log var"),
    "pf": ("功率", "功率因数 P/S（带符号）", "-"),
    "abs_pf": ("功率", "功率因数绝对值 abs(P)/S", "-"),
    "q_over_s": ("功率", "无功占比 Q/S", "-"),
    "p_rel_std": ("功率", "窗内有功标准差 / 均值", "-"),
    "p_skew": ("功率", "窗内有功偏度（三阶矩标准化）", "-"),
    "dp_ratio": ("功率", "窗内功率极差 / 均值", "-"),
    "p_peak_rel": ("功率", "窗内 P95 / 均值", "-"),
    "logI": ("电流", "电流有效值对数 log10(I+1)", "log A"),
    "logIpeak": ("电流", "峰值电流对数 log10(Ipk+1)", "log A"),
    "v_rms_pu": ("电压", "电压有效值标幺（相对 220 V）", "pu"),
    "crest_i": ("波形", "电流峰值因数 Ipk/I_rms", "-"),
    "form_i": ("波形", "电流波形因数 I_rms/I_avg", "-"),
    "dc_ratio": ("波形", "电流直流分量占比 abs(I_dc)/I_rms", "-"),
    "crest_v": ("波形", "电压峰值因数 Vpk/V_rms", "-"),
    "thd_i": ("谐波", "电流总谐波畸变率（2~15 次）", "-"),
    "odd_even": ("谐波", "奇次谐波能量 / 偶次谐波能量", "-"),
    "band1": ("频带", "整窗 FFT 能量占比 " + BANDS[0], "-"),
    "band2": ("频带", "整窗 FFT 能量占比 " + BANDS[1], "-"),
    "band3": ("频带", "整窗 FFT 能量占比 " + BANDS[2], "-"),
    "band4": ("频带", "整窗 FFT 能量占比 " + BANDS[3], "-"),
    "band5": ("频带", "整窗 FFT 能量占比 " + BANDS[4], "-"),
    "band6": ("频带", "整窗 FFT 能量占比 " + BANDS[5], "-"),
    "spec_entropy": ("频带", "归一化谱熵（能量分布均匀度）", "-"),
    "w_d1": ("小波", "db4 一级细节能量占比", "-"),
    "w_d2": ("小波", "db4 二级细节能量占比", "-"),
    "w_d3": ("小波", "db4 三级细节能量占比", "-"),
    "w_d4": ("小波", "db4 四级细节能量占比", "-"),
    "w_d5": ("小波", "db4 五级细节能量占比", "-"),
    "w_a5": ("小波", "db4 五级近似能量占比", "-"),
    "stft_b1": ("时频", "STFT 帧均能量占比 " + SBANDS[0], "-"),
    "stft_b2": ("时频", "STFT 帧均能量占比 " + SBANDS[1], "-"),
    "stft_b3": ("时频", "STFT 帧均能量占比 " + SBANDS[2], "-"),
    "stft_b4": ("时频", "STFT 帧均能量占比 " + SBANDS[3], "-"),
    "stft_b5": ("时频", "STFT 帧均能量占比 " + SBANDS[4], "-"),
    "stft_mod": ("时频", "帧能量调制指数（标准差/均值）", "-"),
    "sc_centroid": ("谱形", "谱质心（能量重心频率）", "Hz"),
    "sc_bandwidth": ("谱形", "谱带宽（二阶矩）", "Hz"),
    "sc_skew": ("谱形", "谱偏度", "-"),
    "sc_flat": ("谱形", "谱平坦度（几何均/算术均）", "-"),
    "sc_rolloff": ("谱形", "谱滚降频率（85% 能量点）", "Hz"),
    "zero_frac": ("波形", "过零率（每周期过零次数/2）", "-"),
    "halfwave": ("波形", "半波不对称度（正负半周能量差/和）", "-"),
    "conduction_angle": ("波形", "导通角（电流非零区间占比×360）", "deg"),
    "peak_phase": ("波形", "电流峰值相对电压的相位", "deg"),
    "cycle_rms_cv": ("周期", "逐周期电流有效值的变异系数", "-"),
    "cycle_p_cv": ("周期", "逐周期有功的变异系数", "-"),
    "cyc_ok": ("周期", "整周期对齐是否成功（0/1）", "-"),
    "env_mean_rel": ("包络", "电流包络均值 / 窗内均值", "-"),
    "env_cv": ("包络", "包络变异系数（起伏强度）", "-"),
    "env_p95_rel": ("包络", "包络 P95 / 均值（尖峰程度）", "-"),
    "vi_major": ("V-I 轨迹", "轨迹凸包长轴（归一化）", "-"),
    "vi_minor": ("V-I 轨迹", "轨迹凸包短轴（归一化）", "-"),
    "vi_aspect": ("V-I 轨迹", "长短轴比（形状狭长度）", "-"),
    "vi_angle": ("V-I 轨迹", "主轴倾角", "deg"),
    "vi_symmetry": ("V-I 轨迹", "轨迹中心对称度", "-"),
    "vi_q1": ("V-I 轨迹", "第一象限轨迹面积占比", "-"),
    "vi_q2": ("V-I 轨迹", "第二象限轨迹面积占比", "-"),
    "vi_q3": ("V-I 轨迹", "第三象限轨迹面积占比", "-"),
    "vi_q4": ("V-I 轨迹", "第四象限轨迹面积占比", "-"),
    "inrush_dur_ms": ("暂态", "启动冲击电流持续时长", "ms"),
    "tv_area": ("V-I 轨迹", "轨迹包围面积（归一化）", "-"),
    "tv_major": ("V-I 轨迹", "轨迹主轴长度", "-"),
    "tv_minor": ("V-I 轨迹", "轨迹次轴长度", "-"),
    "tv_aspect": ("V-I 轨迹", "主轴/次轴比", "-"),
    "tv_angle": ("V-I 轨迹", "主轴倾角（相对电压轴）", "deg"),
    "tv_closure": ("V-I 轨迹", "轨迹闭合度（起点终点距离）", "-"),
    "tv_revisit": ("V-I 轨迹", "轨迹重复率（重叠单元格比例）", "-"),
    "tv_cross": ("V-I 轨迹", "轨迹自交次数（归一化）", "-"),
    "tv_curv": ("V-I 轨迹", "轨迹平均曲率", "-"),
    "tv_qent": ("V-I 轨迹", "四象限分布熵", "-"),
    "tv_coff": ("V-I 轨迹", "轨迹重心偏移量", "-"),
    "tv_len": ("V-I 轨迹", "轨迹总长度（归一化）", "-"),
    "tv_sym": ("V-I 轨迹", "轨迹对称度", "-"),
}


def explain_steady(name):
    if name in EXPLICIT:
        return EXPLICIT[name]
    if name.startswith("h") and "_" in name:
        try:
            k = int(name[1:name.index("_")])
            kind = name[name.index("_") + 1:]
            h = HARM.get(k, "%d 次" % k)
            if kind == "ratio":
                return ("谐波", h + "谐波幅值占比 I_h/I_1", "-")
            if kind == "cos":
                return ("谐波", h + "谐波有功分量系数（cos 相位投影）", "-")
            if kind == "sin":
                return ("谐波", h + "谐波无功分量系数（sin 相位投影）", "-")
        except ValueError:
            pass
    return ("其他", "—", "-")


TRANS_HINT = {
    "is_on": "开机/关机方向（1=投入）",
    "phase_deg": "切换时刻相对电压的相位",
    "t_rise_ms": "10%→90% 上升时间",
    "t_peak_ms": "到峰值时间",
    "t_settle_ms": "到稳定时间（±5%）",
    "t_trans_ms": "暂态持续时长",
    "t_pow_rise_ms": "功率上升时间",
    "overshoot": "超调量（峰值/稳态）",
    "dp_peak_ratio": "峰值 ΔP / 稳态 ΔP",
    "trans_energy_norm": "暂态段能量 / 稳态功率×时长",
    "trans_energy_s": "暂态段能量（秒·W 归一）",
    "spec_centroid_hz": "暂态段谱质心",
    "spec_bw_hz": "暂态段谱带宽",
    "hf_ratio_1k": "1 kHz 以上能量占比",
    "hf_ratio_500": "500 Hz 以上能量占比",
    "thd_trans_max": "暂态段 THD 峰值",
    "thd_ss": "稳态段 THD",
    "env_peak_ratio": "包络峰值/均值",
    "env_tau_ms": "包络衰减时间常数",
    "env_crest": "包络峰值因数",
    "env_auc_norm": "包络面积（归一化）",
    "log_abs_dp": "abs(ΔP) 的对数",
    "dp_over_pon": "ΔP / 投入后功率",
    "i_rms_ratio": "投入前后电流有效值比",
    "inrush_dur_ms": "启动冲击电流持续时长（ms）",
}


def explain_trans(name):
    if name in TRANS_HINT:
        return TRANS_HINT[name]
    if name.startswith("max_") and name.endswith("_norm"):
        base = name[4:-5]
        return "归一化最大 " + base.replace("_", "/")
    if name.startswith("h_gain_"):
        return "%s 次谐波增益（暂态/稳态）" % name.split("_")[-1]
    if name.startswith("vi_") or name.startswith("tv_"):
        return "V-I 轨迹几何量：" + name[3:]
    if name.startswith("v_"):
        return "电压相关量：" + name[2:]
    return "—"


def main():
    sm = load("sm_split.json")
    tc = load("train_curves.json")
    mc = load("steady_model_compare.json")
    ev = load("steady_event_eval.json")
    ed = load("event_detection.json")
    dsum = load("disagg_summary.json")
    op = load("unsup_openset.json")
    semi = load("unsup_semi.json")
    clus = load("unsup_cluster.json")
    osim = load("online_sim.json")
    res = load("resource_profile.json")
    tm = load("transient_features_meta.json")
    sel = load("steady_selection.json")
    L = []

    def A(s=""):
        L.append(s)

    def img(name, caption):
        A("![%s](%s/%s)" % (caption, FIG, name))
        A("")

    z = np.load(os.path.join(C.CACHE_ROOT, "t2", "steady_feats.npz"), allow_pickle=True)
    feat_names = [str(n) for n in z["feat_names"]]
    fisher_top = sel["fisher"]["top"]
    fisher_set = set((x.get("name") if isinstance(x, dict) else str(x)) for x in fisher_top)
    if not fisher_set:
        fisher_set = set(sel.get("selected_names") or [])
    A("## §13 实验设置、完整特征清单与全部指标对照")
    A("")
    A("> 本章是“可以照着复现”的一章：把**用了哪些特征、怎么划分训练/验证/测试、训练收敛到什么程度、"
      "一共跑了哪些实验、每个实验的指标是多少**集中列全。前十一章是按任务讲的，本章是按“实验对象”讲的，"
      "两边数字一致（同源 JSON），只是组织方式不同。")
    A("")

    A("### §13.1 稳态特征清单（104 维，含Fisher-30 标记）")
    A("")
    A("| # | 特征名 | 所属域 | 定义 / 计算方式 | 单位 | Fisher-30 |")
    A("|---|---|---|---|---|---|")
    for i, nm in enumerate(feat_names):
        dom, desc, unit = explain_steady(nm)
        A("| %d | `%s` | %s | %s | %s | %s |" % (
            i + 1, nm, dom, desc, unit, "●" if nm in fisher_set else ""))
    A("")
    A("> 说明：谐波类 2~15 次各 3 维（幅值比、有功分量、无功分量），合计 42 维；频带 6 维、小波 6 维、"
      "STFT 6 维、谱形 5 维、V-I 几何 9 维。104 维的完整定义与实现在 `nilm_jx/features/steady.py`、"
      "`spectro.py`；Fisher-30 的排序见 §3.4 与 `steady_selection.json`。")
    A("")

    A("### §13.2 暂态特征清单（48 维 = 35 标量 + 13 几何）")
    A("")
    trans_names = tm["feature_names_trans"]
    A("| # | 特征名 | 定义 / 含义 |")
    A("|---|---|---|")
    for i, nm in enumerate(trans_names):
        A("| %d | `%s` | %s |" % (i + 1, nm, explain_trans(nm)))
    A("")
    A("> 事件窗结构：对齐时刻前 0.1 s、后 1.0 s 的 2×128 周期波形（`event_windows`，缺失侧补零），"
      "另有 24 维稳态特征用于级联；22 类、574 个事件窗（来源：多负载 113 / 单负载 461），"
      "可分类子集 213 个（`n_use_cls`）。")
    A("")

    A("### §13.3 训练 / 验证 / 测试的划分")
    A("")
    A("**表 13-1 四类任务的划分一览**")
    A("")
    A("| 任务 | 数据 | 训练 / 验证 / 测试 | 类别数 | 分组数 | 划分方式 | 备注 |")
    A("|---|---|---|---|---|---|---|")
    A("| 稳态识别（§3.6 P2 主口径） | 稳态窗 2133 | 5 折交替（每折约 1706 / 427） | 21 | 121 | 按片段分组、5 折轮转 | 主口径：同片段不跨折 |")
    A("| 稳态识别（§11.5 训练曲线） | 稳态窗 2133 | %d / %d | 21 | 121 | 每类留一组片段（单组类按时间 8:2） | 无片段泄漏 |" % (
        tc["steady_split"]["n_train"], tc["steady_split"]["n_val"]))
    A("| 单负载内识别（§12.3） | 单负载 990 | 5 折（约 792 / 198） | 20 | 25 段 | 每类留片段（单组类按时间均分） | 上限口径 |")
    A("| 多负载内识别（§12.3） | 多负载 1143 | 5 折（约 914 / 229） | 11 | 96 窗组 | 窗口组 5 折 | 闭集 |")
    A("| 多负载留会话（§12.3） | 多负载 1143 | 5 折（3 场会话，留 1 场） | 11 | 3 会话 | 留一会话 | 含未见类 |")
    A("| 事件窗识别（§4.6） | 事件窗 213（可分类） | 5 折（约 170 / 43） | 22 | — | 按类分层随机 | 事件级 |")
    A("| 事件窗训练曲线（§11.5） | 事件窗 574 | %d / %d | 22 | — | 按类分层随机 8:2 | 只观察收敛 |" % (
        tc["event_split"]["n_train"], tc["event_split"]["n_val"]))
    A("| 半监督（§6.3） | 稳态窗 2133 | 65% 训练 / 35% 测试 | 21 | 121 | 按采样分层 + 分组口径各一套 | 标签比例 5%~100% |")
    A("| 开放集（§6.4） | 稳态窗 2133 | 65% / 35%（已知/未知按配置） | 21 | 121 | 三套未知类配置 cfgA/B/C | AUROC |")
    A("| 电量分解（§5） | 逐秒功率（A/B 两场） | 单负载 25 段建先验 → 多负载逐秒评估 | 6 支路 | — | 时间序列顺序评估 | 无训练集概念 |")
    A("| 在线测试（§9） | 6 场多负载会话 | 逐秒流式回放（前 10% 预热） | — | 6 会话 | 因果，不用未来数据 | 检测+状态+识别 |")
    A("")
    img("fig_split_diagram.png", "图 13-1 四类任务的训练/验证/测试划分示意（每格面积不严格按样本数）")
    A("**读图**：稳态识别是“按片段分组”的五折轮转（同一片段的窗永远在同一折）；§11.5 的训练曲线用"
      "“每类留一组片段”的 8:2 留出；事件窗识别是 22 类分层随机五折；分解与在线是时间序列顺序评估，"
      "**没有随机划分**。三种划分对应三种问题（跨片段泛化 / 收敛诊断 / 事件级泛化），不能互相替代。")
    A("")

    A("### §13.4 训练收敛过程（逐轮数值 + 曲线）")
    A("")
    label = {"mlp_fisher30": "MLP（Fisher-30）", "mlp_full104": "MLP（104 维）",
             "cnn1d_wave": "1D-CNN（2×256 波形）", "cnn2d_vi": "2D-CNN（64×64 V-I 图）"}
    A("**表 13-2 四个神经网络配置（多种子均值）**")
    A("")
    A("| 配置 | 结构 | 参数量 | 轮数 | 学习率 | 早停 | 训练耗时 | 最佳验证 acc |")
    A("|---|---|---|---|---|---|---|---|")
    A("| MLP（Fisher-30） | 30-64-32-21 | 13,589 | %d | 2e-3 余弦退火 | 15 | %.1f s | %.3f ± %.3f |" % (
        max(tc["configs"]["mlp_fisher30"]["epochs_run"]), tc["configs"]["mlp_fisher30"]["elapsed_s"],
        tc["configs"]["mlp_fisher30"]["best_val_acc_mean"], tc["configs"]["mlp_fisher30"]["best_val_acc_std"]))
    A("| MLP（104 维） | 104-64-32-21 | 23,061 | %d | 2e-3 余弦退火 | 15 | %.1f s | %.3f ± %.3f |" % (
        max(tc["configs"]["mlp_full104"]["epochs_run"]), tc["configs"]["mlp_full104"]["elapsed_s"],
        tc["configs"]["mlp_full104"]["best_val_acc_mean"], tc["configs"]["mlp_full104"]["best_val_acc_std"]))
    A("| 1D-CNN（波形） | 3×Conv1d+BN+池化 | 10,406 | %d | 1e-3 | 15 | %.1f s | %.3f ± %.3f |" % (
        max(tc["configs"]["cnn1d_wave"]["epochs_run"]), tc["configs"]["cnn1d_wave"]["elapsed_s"],
        tc["configs"]["cnn1d_wave"]["best_val_acc_mean"], tc["configs"]["cnn1d_wave"]["best_val_acc_std"]))
    A("| 2D-CNN（V-I 图） | 2×(Conv2d+BN)+FC | 138,454 | %d | 2e-3 | 12 | %.1f s | %.3f ± %.3f |" % (
        max(tc["configs"]["cnn2d_vi"]["epochs_run"]), tc["configs"]["cnn2d_vi"]["elapsed_s"],
        tc["configs"]["cnn2d_vi"]["best_val_acc_mean"], tc["configs"]["cnn2d_vi"]["best_val_acc_std"]))
    A("")
    for key, fig_name, cap in (("mlp_fisher30", "fig_curve_mlp_fisher30.png", "图 13-2 MLP（Fisher-30）训练/验证损失与精度"),
                               ("mlp_full104", "fig_curve_mlp_full104.png", "图 13-3 MLP（104 维）训练/验证损失与精度"),
                               ("cnn1d_wave", "fig_curve_cnn1d.png", "图 13-4 1D-CNN（事件窗波形）训练/验证曲线"),
                               ("cnn2d_vi", "fig_curve_cnn2d.png", "图 13-5 2D-CNN（V-I 轨迹图）训练/验证曲线")):
        cfg = tc["configs"][key]
        img(fig_name, cap)
        h = cfg["history"]
        step = 1 if len(h["epoch"]) <= 25 else 4
        A("**表 13-%d %s 逐轮数值（多种子均值，每 %d 轮取一行）**" % (3 + list(tc["configs"]).index(key), label[key], step))
        A("")
        A("| epoch | train_loss | train_acc | val_loss | val_acc |")
        A("|---|---|---|---|---|")
        for i in range(0, len(h["epoch"]), step):
            A("| %d | %.4f | %.4f | %.4f | %.4f |" % (
                int(h["epoch"][i]), h["train_loss"][i], h["train_acc"][i], h["val_loss"][i], h["val_acc"][i]))
        A("")
    A("**收敛诊断**：MLP 在 20~21 轮见底后验证损失回升（典型过拟合）；1D-CNN 用满 80 轮、训练与验证同步上升"
      "（几乎不过拟合）；2D-CNN 的两个种子分别在 19 / 45 轮早停（耐心 12），纯 V-I 输入下验证精度停在 0.561。"
      "逐轮表是曲线的数值版（多种子均值、长度取最短种子），可用于复核早停点。")
    A("")

    A("### §13.5 全部指标对照列表")
    A("")
    A("#### 13.5.1 识别：13 个（模型 × 特征集）组合 × P2 主口径")
    A("")
    A("| 模型 | 特征集 | 维数 | acc | macro-F1（全类） | macro-F1（seen） | 单样本推理 ms | 训练耗时 s | 模型大小 KB |")
    A("|---|---|---|---|---|---|---|---|---|")
    p2 = [r for r in mc["rows"] if r["protocol"] == "P2_group"]
    p2.sort(key=lambda r: -r["acc"])
    for r in p2:
        A("| %s | %s | %d | %.4f | %.4f | %.4f | %.4f | %.3f | %.1f |" % (
            MODEL_CN.get(r["model"], r["model"]), r.get("variant"), r["n_features"], r["acc"],
            r["macro_f1"], r.get("macro_f1_seen") or 0.0, r.get("infer_ms_per_sample") or 0.0,
            r.get("fit_s") or 0.0, r.get("kb") or 0.0))
    A("")
    A("#### 13.5.2 识别：四档评估口径（每组取该模型最优特征集；\"—\" 表示该组合未跑该口径）")
    A("")
    A("| 模型 | P1 随机划分 | P2 分组划分（主） | P3 留一批次 | P4 事件级 |")
    A("|---|---|---|---|---|")
    prot = {}
    for r in mc["rows"]:
        prot.setdefault(r["protocol"], []).append(r)
    for m in ("knn", "gnb", "tree", "rf", "mlp", "cnn1d"):
        cells = []
        for pr in ("P1_random", "P2_group", "P3_session", "P4_event"):
            rs = [r for r in prot.get(pr, []) if r["model"] == m]
            cells.append("%.4f" % max(r["acc"] for r in rs) if rs else "—")
        A("| %s | %s |" % (MODEL_CN.get(m, m), " | ".join(cells)))
    A("")
    A("#### 13.5.3 事件检测：7 个检测器/配置 × 3 个口径")
    A("")
    A("| 检测器 | 口径 A P/R/F1 | 口径 B P/R/F1 | 口径 C P/R/F1 | 时刻误差中位 s |")
    A("|---|---|---|---|---|")
    for det in ("mean_shift", "cusum", "transient", "ensemble", "mean_shift_confirmed", "cusum_confirmed", "transient_confirmed"):
        d = ed[det]
        ca, cb, cc = d["caliber_A"], d["caliber_B"], d["caliber_C"]
        tb = (d.get("time_error_B") or {}).get("median_s")
        A("| %s | %.3f/%.3f/%.3f | %.3f/%.3f/%.3f | %.3f/%.3f/%.3f | %s |" % (
            det, ca["precision"], ca["recall"], ca["f1"], cb["precision"], cb["recall"], cb["f1"],
            cc["precision"], cc["recall"], cc["f1"], ("%.2f" % tb) if tb is not None else "—"))
    A("")
    A("#### 13.5.4 事件级识别（22 类，可分类 213 窗）")
    A("")
    A("| 模型 | 特征集 | 使用样本 | acc | macro-F1 | weighted-F1 |")
    A("|---|---|---|---|---|---|")
    for r in ev["models"]:
        A("| %s | %s | %d | %.4f | %.4f | %.4f |" % (
            MODEL_CN.get(r["model"], r["model"]), r.get("variant"), r["n_used"], r["acc"], r["macro_f1"], r["weighted_f1"]))
    A("")
    A("#### 13.5.5 电量分解：6 方法 × 2 场（逐秒）")
    A("")
    A("| 方法 | A: MAE W | A: R² | A: 总电量误差 % | A: 逐支路均值 % | A: 份额 TV | A: 活跃 F1 | B: MAE W | B: R² | B: 总电量误差 % | B: 逐支路均值 % | B: 份额 TV | B: 活跃 F1 |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    dsa = load("disagg_PM_1127_A.json")
    dsb = load("disagg_PM_1127_B.json")

    def _branch_mean(ds, method):
        br = [b for b in ds["methods"][method]["per_second"]["branches"] if b["branch"] != "ch5"]
        return float(np.mean([abs(b["energy_rel_pct"]) for b in br])) if br else float("nan")

    for m in ("A1_accum", "A2_share", "B_sparse", "C_nmf_prior", "C_nmf_rnd", "D_synth"):
        a = dsum["per_session"]["PM_1127_A"][m]["overall"]
        av = dsum["per_session"]["PM_1127_A"][m]
        b = dsum["per_session"]["PM_1127_B"][m]["overall"]
        bv = dsum["per_session"]["PM_1127_B"][m]
        A("| %s | %.1f | %.3f | %.2f | %.1f | %.3f | %.3f | %.1f | %.3f | %.2f | %.1f | %.3f | %.3f |" % (
            m, a["mae"], a["r2"], a["energy_rel_pct"], _branch_mean(dsa, m), av["share_tv"], av["active_f1"],
            b["mae"], b["r2"], b["energy_rel_pct"], _branch_mean(dsb, m), bv["share_tv"], bv["active_f1"]))
    A("")
    A("> **口径提醒**：`总电量误差` 一列中，A2/B_sparse/C_nmf/D_synth 的 0.00% 是"
      "“按实测总线功率缩放”的构造性质，**不是精度**；只有 A1_accum 不受该约束，所以它的 B 场 +211.4% "
      "才是真实发散。逐支路均值 = 5 条有效支路（排除 ch5，实测仅 5 W）的绝对电量相对误差均值，"
      "与 §5.3 的逐支路表一致。")
    A("")
    A("#### 13.5.6 无监督 / 半监督 / 开放集")
    A("")
    A("| 实验 | 设置 | 主要指标 |")
    A("|---|---|---|")
    A("| 无监督聚类 | k=21（轮廓/CH 选 k） | purity 0.767、ARI 0.582、NMI 0.814 |")
    s5 = semi["group_protocol_summary"]["0.05"]["per_method"]
    gk = sorted([k for k in semi["group_protocol_summary"] if k.replace(".", "").isdigit()], key=lambda x: -float(x))
    s100 = semi["group_protocol_summary"][gk[0]]["per_method"]
    sk = sorted([k for k in semi["summary"] if k.replace(".", "").isdigit()], key=lambda x: -float(x))
    s100r = semi["summary"][sk[0]]["per_method"]
    A("| 半监督 | 5%% 标签（约 79 个） | supervised %.3f → self-training %.3f；100%% 标签 %.3f |" % (
        s5.get("supervised", 0), s5.get("self_training", 0), s100.get("all_labels", 0)))
    A("| 半监督（同源随机划分） | 5%% 标签 | supervised %.3f；100%% 标签 %.3f（偏乐观） |" % (
        semi["summary"]["0.05"]["per_method"].get("supervised", 0), s100r.get("all_labels", 0)))
    auroc_sorted = sorted(op["summary_auroc"].items(), key=lambda kv: -(kv[1]["mean"] if isinstance(kv[1], dict) else kv[1]))
    A("| 开放集拒识 | cfgA/B/C 三套未知类 | " + "、".join("%s AUROC %.3f" % (k, (v["mean"] if isinstance(v, dict) else v)) for k, v in auroc_sorted[:6]) + " |")
    A("")
    A("#### 13.5.7 模拟在线（6 场多负载会话流式回放）")
    A("")
    A("| 配置 | P | R | F1 | 时刻误差中位 s | 决策时延中位 s | ΔP 相对误差中位 | 每样本 μs |")
    A("|---|---|---|---|---|---|---|---|")
    for c in osim["configs"]:
        A("| %s | %.3f | %.3f | %.3f | %.2f | %.1f | %.3f | %.1f |" % (
            c["name"], c["precision"], c["recall"], c["f1"], c.get("time_err_med_s") or 0.0,
            c.get("decision_lat_med_s") or 0.0, c.get("dp_rel_err_med") or 0.0, c.get("cpu_us_per_sample") or 0.0))
    A("")
    A("#### 13.5.8 端侧资源占用")
    A("")
    A("| 项 | 数值 | 说明 |")
    A("|---|---|---|")
    rb = res["realtime_budget"]
    pm = rb["per_minute_ms"]
    fe = pm.get("特征提取(稳态)", 0.0)
    tot = rb.get("total_ms_per_minute", 0.0)
    A("| 特征提取（稳态） | 每窗 %.2f ms（120 窗/分钟共 %.0f ms） | 占端侧总耗时 %.1f%% |" % (
        fe / 120.0, fe, 100.0 * fe / max(tot, 1e-9)))
    A("| 事件检测 | %.2f ms/分钟 | 1 Hz 流（含非极大值抑制） |" % pm.get("事件检测", 0.0))
    A("| 识别（softmax / MLP） | %.2f / %.2f ms/分钟 | 每个稳态窗各一次（120 次/分钟） |" % (
        pm.get("识别(softmax, 120 样本)", 0.0), pm.get("识别(MLP, 120 样本)", 0.0)))
    A("| 电量分解 | %.2f ms/分钟（NMF 窗版 %.2f） | 1 Hz 流式 |" % (
        pm.get("电量分解", 0.0), pm.get("电量分解(NMF 10s 窗×6)", 0.0)))
    A("| **合计** | **%.1f ms/分钟（单核 %.2f%%，余量 %.1f×）** | 实时预算 60 s/分钟 |" % (
        tot, rb.get("cpu_utilization_pct_of_one_core", 0.0), rb.get("headroom_x", 0.0)))
    fe_mod = res.get("modules", {}).get("feature_extraction", {})
    A("| 内存 | %.2f MB（特征提取模块峰值）；模型 %.1f KB | 端侧推算见 §6.5 |" % (
        fe_mod.get("measured_peak_mem_mb") or 0.0, (fe_mod.get("disk_kb") or 16.95)))
    A("")
    A("**端侧折算**：上表是本机（Xeon + numpy）实测；按 §6.5 的 ARM 系数（Cortex-A7 约 ×45、A53 约 ×8~9）折算，"
      "A53 单核每分钟约 10~11 s（占单核 17%~19%），A7 约 55 s（接近 1 分钟预算边界），因此推荐 A53 及以上。")
    A("")
    A("#### 13.5.9 特征组消融：104 维里哪些物理域真正有用")
    A("")
    ab = load("feature_ablation.json")
    A("统一用 P2 分组 5 折（全部 2133 窗、21 类，混合口径，与 §3.5 同一划分），**组内不做 Fisher 选择**，"
      "因此测的是该域本身的信息量；模型为 kNN(k=5) 与随机森林(120 棵)。")
    A("")
    A("| 特征域 | 维数 | kNN acc | kNN macro-F1 | RF acc | RF macro-F1 |")
    A("|---|---|---|---|---|---|")
    for g in ("power", "current", "harm", "tf", "shape", "wave", "env", "vi"):
        info = ab["groups"][g]
        k = ab["single"]["knn"][g]
        r = ab["single"]["rf"][g]
        A("| %s（%s） | %d | %.4f | %.4f | %.4f | %.4f |" % (
            g, info["cn"], info["n_features"], k["acc"], k["macro_f1"], r["acc"], r["macro_f1"]))
    af = ab["all_features"]
    A("| **全部特征** | %d | **%.4f** | **%.4f** | **%.4f** | **%.4f** |" % (
        ab["n_features"], af["knn"]["acc"], af["knn"]["macro_f1"], af["rf"]["acc"], af["rf"]["macro_f1"]))
    A("")
    A("![图 13-6 单域特征消融（左 kNN，右 随机森林；P2 分组 5 折）](../outputs/figures/t7/fig_feat_ablation.png)")
    A("")
    cum = ab["cumulative"]
    A("**累积消融**（按 power → current → harm → tf → shape → wave → env → vi 顺序逐域加入）：")
    A("")
    A("| 累积到 | 维数 | kNN acc | RF acc |")
    A("|---|---|---|---|")
    for g in ("power", "current", "harm", "tf", "shape", "wave", "env", "vi"):
        A("| +%s | %d | %.4f | %.4f |" % (
            g, cum["knn"][g]["n_features"], cum["knn"][g]["acc"], cum["rf"][g]["acc"]))
    A("")
    A("**结论**：")
    A("")
    A("1. **10 维功率域（logP/logS/logQ/pf/…）单独就有 0.636（kNN）/ 0.654（RF）**，已经接近 Fisher-30 的 0.642；"
      "44 维谐波域为 0.643/0.627，V-I 9 维对 RF 最好（0.646）。**识别信息主要来自功率与谐波，而不是维度越多越好。**")
    A("2. **朴素拼接会掉点**：power 单独 0.636，加入 current 后 kNN 掉到 0.542；加到全 104 维也只有 0.602（kNN）/ 0.614（RF）。"
      "原因是 kNN 的欧氏距离被大量相关/噪声维稀释——这正是 §3.4/§11.2 必须做 Fisher/MI 选择、"
      "而不是“把所有特征喂给模型”的直接证据。")
    A("3. **工程含义**：端侧若算力极紧，可只保留功率 10 维 + 少量谐波/波形特征；"
      "若用树模型，V-I 几何 9 维性价比最高；**不要用“全 104 维”当默认配置**。")
    A("")
    A("")
    A("### §13.6 实验清单（脚本 → 产物 → 章节）")
    A("")
    A("| 步骤 | 脚本 | 主要产物 | 章节 |")
    A("|---|---|---|---|")
    for row in [("索引与时基", "s00/s01/s02/s02b", "index_sessions、time_offsets、truth_events_aligned", "§0"),
                ("事件检测", "s03_event_detect", "event_detection、event_calibration、event_segments", "§2"),
                ("稳态特征", "s04_steady_features / s07_select_reduce", "steady_feats、steady_selection、steady_cv_P1~P3", "§3.3~3.6"),
                ("暂态与 V-I", "s05/s06/s09/s10", "transient_*、vi_*、cascade", "§4"),
                ("电量分解", "s11_disaggregate", "disagg_PM_1127_A/B、disagg_summary", "§5"),
                ("无监督/开放集", "s12/s13/s14", "unsup_cluster/semi/openset、resource_profile", "§6"),
                ("逐批次与流程复盘", "s21/s22", "eda_*、各阶段汇总", "§7/§8"),
                ("离线+在线测试", "s23/s24/s25", "online_sim、online_identify", "§9"),
                ("特征选择与曲线", "s27/s28/s28b/s30", "t7_analysis、train_curves", "§11"),
                ("单/多负载分离验证", "s31/s32/s33", "sm_split", "§12"),
                ("特征组消融", "s36_feature_ablation", "feature_ablation", "§13.5.9"),
                ("本章（实验设置与总表）", "s35_experiments", "sec_experiments.md", "§13")]:
        A("| %s | %s | %s | %s |" % row)
    A("")

    with open(REP, "w", encoding="utf-8") as f:
        f.write(DH.join(L) + DH)
    print("[experiments] ->", REP, "lines:", len(L))


if __name__ == "__main__":
    sys.exit(main())
