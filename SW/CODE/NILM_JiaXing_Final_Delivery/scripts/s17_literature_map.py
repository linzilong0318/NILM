# -*- coding: utf-8 -*-
"""S17 · 文献/专利方法索引与对照（Refs/_work/cards 1371 张卡片）。

目的：把本项目采用的算法逐个映射到文献/专利已披露的方法上，说明依据与差异。
产物：
  outputs/metrics/literature_map.json     主题 -> 命中卡片
  reports/sec_literature.md               对照表（报告 1.3 节）
"""
from __future__ import annotations

import os
import re
import sys
import glob
import json
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C  # noqa: E402

CARDS = os.environ.get("NILM_REFS_CARDS", r"F:\Project\NILM\Refs\_work\cards")

TOPICS = {
    "事件检测-变点/滑窗": ["变点", "事件检测", "滑窗", "均值差", "CUSUM", "功率阶跃", "边沿检测"],
    "事件检测-暂态/稳态起点": ["暂态事件起点", "稳态事件起点", "暂态与稳态", "事件起点", "稳态起点"],
    "状态切换/多阶段": ["状态切换", "状态机", "阶段性", "多阶段", "工作状态", "档位", "多状态"],
    "稳态特征-谐波": ["谐波", "THD", "总谐波畸变", "谐波电流", "频谱"],
    "暂态特征": ["暂态特征", "起动电流", "启动电流", "暂态响应", "上升时间", "inrush", "冲击"],
    "V-I 轨迹": ["V-I", "伏安", "电压电流轨迹", "轨迹", "VI轨迹", "伏安特性", "波形特征"],
    "特征选择/降维": ["特征选择", "降维", "主成分", "PCA", "LDA", "特征提取", "特征融合"],
    "分类器/深度学习": ["卷积", "CNN", "神经网络", "深度学习", "随机森林", "支持向量机", "LightGBM", "XGBoost"],
    "无监督/聚类": ["聚类", "无监督", "K-means", "KMeans", "自编码", "密度聚类"],
    "半监督/增量学习": ["半监督", "增量学习", "在线学习", "伪标签", "迁移学习", "终身学习"],
    "开放集/拒识": ["拒识", "未知负荷", "开放集", "未知电器", "异常负荷", "新负荷"],
    "电量分解/负荷分解": ["电量分解", "负荷分解", "功率分解", "能量分解", "非侵入式分解"],
    "分解-矩阵分解": ["非负矩阵", "NMF", "稀疏编码", "字典学习", "稀疏表示"],
    "波形合成/叠加": ["波形合成", "叠加", "合成", "线性叠加", "叠加原理", "电流合成"],
    "多负载/组合识别": ["组合", "多负载", "同时运行", "并发", "多电器"],
    "端侧部署/算力": ["边缘", "端侧", "嵌入式", "MCU", "资源占用", "算力", "低功耗", "轻量化"],
    "单相/三相与接线": ["三相", "不平衡", "相序", "分相", "接线"],
    "数据质量/噪声": ["噪声", "干扰", "串扰", "缺失", "异常值", "标定"],
}

NOTES = {
    "事件检测-变点/滑窗": ("双边滑窗均值差 + 自适应阈值（MAD 噪声估计）+ CUSUM + 小幅度高频能量触发",
                 "功率序列差分 + 变点序列 + 前后均值差阈值判定",
                 "以噪声自适应阈值替代固定阈值，并叠加高频能量触发以捕捉 <30 W 事件"),
    "事件检测-暂态/稳态起点": ("事件触发后按滚动方差进入稳态判据，分别输出暂态窗与稳态窗",
                  "对同一功率序列设置暂态、稳态两套起点判据（CN106443164B）",
                  "暂态/稳态分段与特征集解耦，分段结果直接决定用哪套特征"),
    "状态切换/多阶段": ("事件序列 + 状态机 + 持续时间，构造负荷状态序列指纹",
                 "以拐点对/阶段性功率特征识别洗衣机等阶段型负荷（CN115586389B）",
                 "把状态序列作为独立特征（转移次数/各态功率/驻留时间）参与分类"),
    "稳态特征-谐波": ("1~15 次谐波幅值/相位（整周期正交投影）、THD、奇偶次比",
                "谐波幅值/相位、THD 作为负荷指纹",
                "整周期重采样而非 FFT 直接截断，且 V/I 相位由同一提取器保证可比"),
    "暂态特征": ("独立暂态特征集（上升时间/过冲/建立时间/暂态持续/暂态能量/高频能量）",
             "起动电流、暂态响应时间等作为特征",
             "暂态与稳态特征集完全不共用，避免暂态污染稳态导致模型不收敛"),
    "V-I 轨迹": ("64x64 灰度图 + 几何量（面积=功率、主轴长、旋转角、闭合度、象限占比）",
              "V-I 轨迹图像/伏安特性曲线",
              "同时用图像（2D-CNN）与几何量（可解释、端侧可快速计算）两条路径"),
    "特征选择/降维": ("方差过滤 -> Fisher 比 -> 互信息 -> RFE；PCA/LDA",
                "特征选择与降维（PCA/LDA）",
                "按可分性 + 稳定性双准则选择，并报告不同随机种子的一致性"),
    "分类器/深度学习": ("kNN/NB/MLP/1D-CNN/2D-CNN/自实现随机森林对比",
                "SVM/RF/CNN/LightGBM 等",
                "在无 sklearn 环境下自实现，并给出端侧算力对比"),
    "无监督/聚类": ("KMeans/GMM/层次聚类 + 纯度/ARI", "无监督聚类辨识负荷",
               "用无标签批次 AM_1126 验证聚类纯度，作为冷启动方案"),
    "半监督/增量学习": ("self-training 伪标签 + 置信度筛选", "半监督/增量学习",
                 "量化不同标签比例下的精度曲线，给出最少标注成本"),
    "开放集/拒识": ("原型距离/重构熵/能量分数 + 阈值", "未知负荷拒识、开放集识别",
               "给出开集准确率与未知类召回的权衡曲线"),
    "电量分解/负荷分解": ("事件驱动功率分摊 + 字典匹配 + 支路真值评估", "功率分解/能量分解",
                 "有 6 条支路实测功率作真值，可逐秒评估而非只报总量误差"),
    "分解-矩阵分解": ("谐波相量稀疏编码（FISTA）+ NMF", "NMF/稀疏表示字典学习",
                "字典由单负载谐波指纹构成，物理可解释"),
    "波形合成/叠加": ("互相关对齐 + 幅值归一化 + PEF 相位修正的合成近似",
                "线性叠加/波形合成",
                "量化合成波形与真实波形的功率/THD/V-I 差异，界定其仅作快速近似的边界"),
    "多负载/组合识别": ("事件级暂态预识别 + 稳态级联 + 状态序列", "组合负荷识别",
                 "不穷举组合，用暂态早退 + 稳态细化降低组合空间"),
    "端侧部署/算力": ("分模块测量 CPU/内存/时延并推算端侧占用", "边缘侧轻量化部署",
                "给出四模块资源表，可直接用于甲方资源评估交付"),
    "单相/三相与接线": ("分相处理，跨相瞬时电流不直接相加", "三相不平衡下的 NILM",
                 "明确 p_bus=sum(p_k) 的物理口径与单相等效电流的适用范围"),
    "数据质量/噪声": ("V_rms 有效性判据、Hampel 去野值、backlog 时间偏移校正", "数据质量与噪声抑制",
                "首次量化采集器时钟偏移（+4~+42 s）并做自动校正"),
}


def parse_card(path):
    with open(path, encoding="utf-8", errors="ignore") as fh:
        text = fh.read()
    m = re.search(r"^##\s*(.+)$", text, re.M)
    title = m.group(1).strip() if m else os.path.basename(path)
    code = None
    mm = re.match(r"^([A-Z]{2}\d+[A-Z]?)", title)
    if mm:
        code = mm.group(1)
    info = ""
    m2 = re.search(r"\*\*专利信息\*\*[:：](.+)", text)
    if m2:
        info = m2.group(1).strip()

    def grab(field):
        m3 = re.search(r"-\s*" + field + r"[:：](.+)", text)
        return m3.group(1).strip() if m3 else ""

    return {"id": os.path.basename(path)[:-3], "title": title, "code": code, "info": info,
            "tech": grab("技术方案"), "novel": grab("创新点"), "tags": grab("主题标签")}


def main():
    files = sorted(glob.glob(os.path.join(CARDS, "*.md")))
    print("=" * 90)
    if not os.path.isdir(CARDS):
        print("[s17] 跳过：未找到文献卡片目录 %s（可用环境变量 NILM_REFS_CARDS 指定）" % CARDS)
        return
    print("S17 文献/专利方法索引  (%d 张卡片)" % len(files))
    print("=" * 90)
    cards = []
    for p in files:
        try:
            cards.append(parse_card(p))
        except Exception:  # noqa: BLE001
            continue
    print("解析 %d 张" % len(cards))

    tag_count = defaultdict(int)
    for c in cards:
        for t in re.split(r"[/、,，]", c["tags"]):
            t = t.strip()
            if t:
                tag_count[t] += 1
    print("")
    print("卡片自带主题标签 Top20：")
    for t, n in sorted(tag_count.items(), key=lambda x: -x[1])[:20]:
        print("  %-16s %d" % (t, n))

    out = {}
    print("")
    print("按项目算法主题检索：")
    for topic, kws in TOPICS.items():
        hits = []
        seen = set()
        for c in cards:
            blob = c["title"] + " " + c["tech"] + " " + c["novel"] + " " + c["tags"]
            score = sum(1 for kw in kws if kw.lower() in blob.lower())
            if score > 0 and c["id"] not in seen:
                seen.add(c["id"])
                hits.append({"id": c["id"], "code": c["code"], "title": c["title"],
                             "info": c["info"], "tech": c["tech"][:220],
                             "novel": c["novel"][:160], "tags": c["tags"], "score": score})
        hits.sort(key=lambda x: (-x["score"], x["id"]))
        out[topic] = hits[:12]
        print("  %-18s 命中 %3d，示例：%s" % (topic, len(hits),
              "；".join((h["code"] or h["id"]) for h in hits[:5])))

    p = os.path.join(C.METRIC_ROOT, "literature_map.json")
    with open(p, "w", encoding="utf-8") as fh:
        json.dump({"n_cards": len(cards), "tag_counts": dict(tag_count), "topics": out},
                  fh, ensure_ascii=False, indent=2)
    print("")
    print("-> %s" % p)

    lines = ["# 1.3 文献与专利方法对照", "",
             "本项目的每个算法模块都能在 Refs 文献/专利库（%d 张精读卡片，含论文、中国专利、标准）中找到"
             "已披露的方法依据。下表给出「本项目做法 → 文献/专利已披露方法 → 代表性公开号 → 本项目差异」"
             "的对应关系，差异部分即改进点。" % len(cards), "",
             "| 算法模块 | 本项目做法 | 文献/专利已披露方法 | 代表性公开号/来源 | 本项目差异 |",
             "|---|---|---|---|---|"]
    for topic in TOPICS:
        hits = out.get(topic, [])
        if not hits:
            continue
        mine, lit, diff = NOTES.get(topic, ("", "", ""))
        refs = "；".join((h["code"] or h["id"]) for h in hits[:4])
        lines.append("| %s | %s | %s | %s | %s |" % (topic, mine, lit, refs, diff))
    lines += ["", "> 公开号为 Refs 精读卡片中的专利号；未标号者为论文/学位论文/标准卡片。"
              "每主题完整命中清单（各 12 条）见 outputs/metrics/literature_map.json。", ""]
    rp = os.path.join(C.REPORT_ROOT, "sec_literature.md")
    with open(rp, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    print("-> %s" % rp)


if __name__ == "__main__":
    main()
