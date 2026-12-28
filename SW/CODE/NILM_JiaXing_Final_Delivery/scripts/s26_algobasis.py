# -*- coding: utf-8 -*-
"""s26_algobasis.py —— 生成 §10「算法依据与文献/专利对照」与附录 D「参考文献」。

引用来自 outputs/metrics/references.json：R001~R140 为语料库（专利/文献卡片）筛选结果，
R141~R178 为方法原始文献与标准。表格按“算法 → 本项目实现 → 依据”组织。
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C

SEC = os.path.join(C.REPORT_ROOT, "sec_algobasis.md")
APD = os.path.join(C.REPORT_ROOT, "appendix_d_refs.md")


def short(s, n=42):
    s = (s or "").strip()
    return s if len(s) <= n else s[:n] + "…"


def main():
    d = json.load(open(os.path.join(C.METRIC_ROOT, "references.json"), encoding="utf-8"))
    corpus = d.get("corpus", [])
    classic = d.get("classic", [])
    by_rid = {x["rid"]: x for x in corpus + classic}
    by_topic = {}
    for x in corpus:
        for t in (x.get("topics") or []):
            by_topic.setdefault(t, []).append(x["rid"])

    def cite(rids):
        out = []
        seen = set()
        for r in rids:
            if r in seen:
                continue
            seen.add(r)
            x = by_rid.get(r)
            if x:
                out.append("[%s]" % r)
        return " ".join(out)

    def topic(t, n=3):
        return cite(by_topic.get(t, [])[:n])

    def find(*keys):
        hits = []
        for x in classic:
            blob = (x.get("title", "") + " " + x.get("used", "") + " " + x.get("author", "")).lower()
            if all(k.lower() in blob for k in keys):
                hits.append(x["rid"])
        return hits[:2]

    L = []
    A = L.append
    A("# 10. 算法依据与文献/专利对照")
    A("")
    A("> 本章回答“每个算法凭什么这么做”。引用体系分三层：")
    A("> ")
    A("> - **[R001]~[R140] 专利/文献语料**：从项目收集的 691 张技术卡片中按 18 个技术主题筛选出的 140 篇，")
    A(">   每篇都有公开号、申请人、公开日与技术要点（原始卡片索引见附录 D 说明）；")
    A("> - **[R141]~[R178] 方法原始文献与标准**：CUSUM、NMF、NNLS、FISTA、Fisher、mRMR、RFE、kNN、Ward、")
    A(">   K-means、EM、Adam、CNN 等原始文献，以及 IEC/DL/T/Q/GDW 相关标准；")
    A("> - 页码级映射：下方每张表的“依据”列给出具体编号，附录 D 给完整条目。")
    A("")
    A("## 10.1 事件检测与分段")
    A("")
    A("| 算法/做法（本项目实现） | 关键公式或判据 | 依据 |")
    A("|---|---|---|")
    A("| 5 s 双侧中值差事件检测（§2.4） | ΔP = median(p[t, t+5s]) − median(p[t−5s, t]) | %s |" % topic("事件检测-变点/滑窗", 4))
    A("| 暂态起点 + 稳态起点双判据（§2.4） | 先用 <10 ms 的差分峰值定位暂态起点，再用平台平稳度确认稳态 | %s |" % topic("事件检测-暂态/稳态起点", 2))
    A("| CUSUM 流式变点检测（§9.2） | s+_t = max(0, s+_{t−1} + (p_t − b_t − k)Δt)，s+ > h 报警 | %s |" % cite(find("continuous inspection") + find("cusum")))
    A("| 局部极大值 + 按统计量 NMS（§2.4 方波负荷） | 只在 abs(ΔP) 为 ±8 s 邻域极大值处保留事件 | %s |" % topic("状态切换/多阶段", 3))
    A("| 中值滤波 + MAD 稳健噪声尺度（§2.2） | σ̂ = 1.4826·MAD(Δp)，门限取 kσ̂ | %s |" % topic("数据质量/噪声", 3))
    A("| 谐波有功功率求和（§0.3、§3.3） | P = Σ_h V_h I_h cos(φv_h − φi_h) | %s |" % (topic("稳态特征-谐波", 2) + " " + cite(find("1459"))))
    A("")
    A("**说明**：本项目把“检测”和“分段”拆成两步（先定位变化点，再判平台），对应 [R001] 的暂态/稳态两套起点判据；")
    A("[R002][R003] 的“混合功率判据/两段抬升”思路用于解释为什么单看 |ΔP| 会错判（本项目在 §2.5 也观察到同类现象：")
    A("同一 |ΔP| 可能来自不同设备的不同阶段）。")
    A("")
    A("## 10.2 稳态特征工程与特征选择")
    A("")
    A("| 算法/做法 | 说明 | 依据 |")
    A("|---|---|---|")
    A("| 谐波比 h3/h5/h7/h9 + THD（§3.3） | 抗背景负荷漂移的“形状类”特征 | %s |" % topic("稳态特征-谐波", 4))
    A("| 功率因数/有功无功组合 | 区分阻性 vs 感性/容性负荷 | %s |" % topic("多负载/组合识别", 3))
    A("| V-I 轨迹几何量（面积/周长/质心/对称性，§3.3） | 把波形形状压成可解释标量 | %s |" % topic("V-I 轨迹", 3))
    A("| STFT 频带能量（§3.3） | 开关电源类负荷的高频指纹 | %s |" % topic("暂态特征", 3))
    A("| Fisher 判别比排序（§3.4） | 单变量类间/类内方差比，选 30 维 | %s |" % cite(find("fisher")))
    A("| 互信息 / mRMR（对照） | 相关性 + 冗余度联合准则 | %s |" % topic("特征选择/降维", 2))
    A("| RFE 递归剔除（对照） | 逐步剔除最弱特征 | %s |" % cite(find("rfe") + find("recursive feature")))
    A("| 方差过滤 + 标准化 | 去掉常数列，按训练折统计量标准化 | %s |" % topic("特征选择/降维", 3))
    A("")
    A("## 10.3 暂态特征、V-I 二维表征与级联早退")
    A("")
    A("| 算法/做法 | 说明 | 依据 |")
    A("|---|---|---|")
    A("| 48 维暂态特征（上升时间/过冲/建立时间/暂态能量/2.5 ms 块统计，§4.3） | 只取事件后 0.5~3 s 的波形 | %s |" % topic("暂态特征", 4))
    A("| db4 小波各尺度能量 | 多分辨率刻画暂态 | %s |" % cite(find("daubechies") + find("wavelet")))
    A("| V-I 轨迹 64×64 灰度图 + 2D-CNN（§4.5） | 把轨迹当图像做卷积 | %s |" % (topic("V-I 轨迹", 2) + " " + cite(find("krizhevsky") + find("imagenet"))))
    A("| 稳态/暂态/V-I 三路特征拼接与级联（§4.6） | 先粗判再精判，早退省算力 | %s |" % topic("端侧部署/算力", 3))
    A("| 置信度阈值早退（τ/δ/α） | 概率超过 τ 且间隔超过 δ 才早退 | %s |" % topic("分类器/深度学习", 3))
    A("")
    A("**与会议结论的对应**：会议明确要求“暂态、稳态特征单独提取不共用；暂态区分度大时用于预识别早退以省算力”。")
    A("本项目据此把三套特征分开提取（代价分别 6.5~7.1 ms / 21.1 ms / 8.9 ms），并实现级联：暂态先判，")
    A("置信度高则早退，否则再算稳态特征。实测决策时延 3.0 s → 0.5 s（§4.7）。")
    A("")
    A("## 10.4 有监督识别模型")
    A("")
    A("| 模型 | 用途与结论（§3.5/§4.6） | 依据 |")
    A("|---|---|---|")
    A("| kNN（k=5，Fisher-30） | 分组留出最优 0.642，作为基线 | %s |" % cite(find("nearest neighbor") + find("cover")))
    A("| 高斯朴素贝叶斯 | 特征近似独立时的快速对照 | %s |" % topic("分类器/深度学习", 2))
    A("| MLP（64/32，手写 Adam） | 0.60 量级，对特征尺度敏感 | %s |" % cite(find("adam") + find("rumelhart") + find("backpropagation")))
    A("| 1D-CNN | 事件窗原始波形直接分类（事件级 0.688） | %s |" % cite(find("lecun") + find("gradient-based learning")))
    A("| 2D-CNN（V-I 图） | 0.590（与 1D 相当，融合后 0.651） | %s |" % cite(find("krizhevsky") + find("imagenet")))
    A("| 随机森林/GBM | 0.663，特征重要性可解释 | %s |" % topic("分类器/深度学习", 3))
    A("| LDA/QDA | 有监督降维与二次判别对照 | %s |" % cite(find("fisher")))
    A("| 状态指纹 + HMM 式跟踪 | 借“超状态”概念处理多阶段负荷 | %s |" % topic("状态切换/多阶段", 3))
    A("")
    A("## 10.5 无监督、半监督与开放集")
    A("")
    A("| 算法/做法 | 结论（§6） | 依据 |")
    A("|---|---|---|")
    A("| K-means（k 扫描 2~40） | k=21 纯度 0.767、ARI 0.582 | %s |" % cite(find("k-means") + find("macqueen")))
    A("| 层次聚类（Ward + Lance-Williams） | k=5 分组纯度 1.00/0.98/0.74 | %s |" % cite(find("ward") + find("lance")))
    A("| GMM + EM | 软聚类，处理同一负荷多状态 | %s |" % cite(find("dempster") + find("maximum likelihood")))
    A("| 轮廓系数/silhouette 选 k | 无标签选 k 的唯一可行准则 | %s |" % cite(find("rousseeuw") + find("silhouettes")))
    A("| ARI/NMI/纯度评价 | 聚类外部指标 | %s |" % cite(find("hubert") + find("arabie")))
    A("| 自训练（5%% 标签起步） | 0.866 = 全量上限 0.879 的 98.5%% | %s |" % (topic("半监督/增量学习", 3) + " " + cite(find("label propagation") + find("zhu"))))
    A("| 开放集拒识（ae_recon / knn / msp / energy） | AUROC 0.937 / 0.933 / 0.930 / 0.381 | %s |" % (topic("开放集/拒识", 3) + " " + cite(find("hendrycks") + find("out-of-distribution"))))
    A("")
    A("## 10.6 电量分解与非侵入式分解")
    A("")
    A("| 算法/做法 | 结论（§5） | 依据 |")
    A("|---|---|---|")
    A("| 累积/峰值分解（A1，基线） | PM_1127_A 可用、PM_1127_B 发散（R²=−5.74） | %s |" % topic("电量分解/负荷分解", 3))
    A("| 稀疏 NNLS 分解（A2/B_sparse） | 逐支路 MAE 97.0/250.6 W，2526× 实时 | %s |" % cite(find("lawson") + find("hanson")))
    A("| NMF 字典分解（对照） | 非负约束下的载荷分解 | %s |" % (topic("分解-矩阵分解", 2) + " " + cite(find("lee") + find("seung"))))
    A("| FISTA 加速求解 | 迭代次数减少、精度不降 | %s |" % cite(find("beck") + find("fast gradient")))
    A("| 波形合成式分解（D_synth） | 份额 TV 0.129/0.144，逐支路电量误差 36.7%%/38.2%% | %s |" % topic("波形合成/叠加", 3))
    A("| 真值使用边界（只用总线推理） | 评测时用逐支路真值，推理时不看真值 | %s |" % topic("单相/三相与接线", 3))
    A("")
    A("## 10.7 端侧部署与在线实现")
    A("")
    A("| 算法/做法 | 结论（§6.5、§9） | 依据 |")
    A("|---|---|---|")
    A("| 轻量特征 + 模型压缩 | 特征提取 21.1 → 6.5~7.1 ms，模型 138k 参数 | %s |" % topic("端侧部署/算力", 4))
    A("| 因果流式检测（环形缓冲 + O(1)） | 30~50 µs/样本，延迟 1.8~5.0 s 可调 | %s |" % cite(find("continuous inspection")))
    A("| 端云分工（端侧检测 + 云端复用特征） | 单核占用 2.06%%，余量 48.5× | %s |" % topic("端侧部署/算力", 4))
    A("")
    A("## 10.8 与文献做法的差异（本项目的取舍）")
    A("")
    A("1. **不做“总电量守恒”式的分解评价**：文献常以总电量误差报告分解效果，本项目实测同一分解算法在 PM_1127_A 与")
    A("   PM_1127_B 上的总电量误差都很小、但逐支路误差 36%~38%，因此主指标一律用逐支路 MAE/R²/份额 TV（§5.3）。")
    A("2. **坚持“信号为准”的真值对齐**：人工记录有 10~30 s 抖动，文献多数直接按记录时刻配对；本项目用“信号里真实发生的阶跃”")
    A("   作为评价基准，并把不可观测事件单列（173 条中 113 条可对齐），避免把不可观测算成漏检。")
    A("3. **暂态/稳态分特征而非共用**：多数文献用一套特征做全部识别；按会议结论分开提取后，级联早退能把决策时延压到 0.5 s，")
    A("   但 CPU 收益为负（§4.7 已如实记录），因此只在端侧 NPU/GPU 或高采样率场景推荐。")
    A("4. **在线识别不强求端侧闭环**：跨域漂移使 20 维轻量特征在多负载上只有 0.13，故推荐“端侧检测 + ΔP 指纹归因（0.42）+ 云端复核”。")
    A("")
    with open(SEC, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))
    print("[algobasis] ->", SEC, "lines:", len(L))

    # ---------------------------------------------------------------- 附录 D
    D = []
    B = D.append
    B("# 附录 D · 参考文献与专利清单")
    B("")
    B("本附录是 §10 与正文各处 [Rxxx] 引用的完整条目。语料库部分（R001~R140）来自项目收集的 691 张技术卡片")
    B("（`Refs/` 目录，卡片索引 `outputs/metrics/literature_map.json`），按 18 个技术主题筛选；经典部分（R141~R178）")
    B("为方法原始文献与相关标准。专利条目给出公开号、名称、申请人与公开日；文献条目给出作者、标题、出处与年份。")
    B("")
    B("## D.1 专利与文献语料（按公开号/主题筛选，共 %d 条）" % len(corpus))
    B("")
    B("| 编号 | 公开号 | 名称 | 申请人 | 公开日 |")
    B("|---|---|---|---|---|")
    for x in corpus:
        B("| %s | %s | %s | %s | %s |" % (
            x["rid"], x.get("code") or "—",
            short(x.get("title", ""), 40),
            short(x.get("applicant") or "—", 16), x.get("date") or "—"))
    B("")
    B("## D.2 方法原始文献与标准（共 %d 条）" % len(classic))
    B("")
    B("| 编号 | 条目 | 用途 |")
    B("|---|---|---|")
    for x in classic:
        if x.get("kind") == "standard" or "IEC" in (x.get("title", "") + x.get("author", "")):
            ent = "%s %s" % (x.get("author", ""), x.get("title", ""))
        elif x.get("author"):
            ent = "%s, %s, %s, %s" % (x.get("author", ""), x.get("title", ""), x.get("source", ""), x.get("year", ""))
        else:
            ent = "%s %s" % (x.get("title", ""), x.get("source", ""))
        B("| %s | %s | %s |" % (x["rid"], short(ent, 92), short(x.get("used", ""), 34)))
    B("")
    with open(APD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(D))
    print("[appendixD] ->", APD, "lines:", len(D))


if __name__ == "__main__":
    sys.exit(main())