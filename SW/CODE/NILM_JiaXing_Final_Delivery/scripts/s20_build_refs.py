# -*- coding: utf-8 -*-
"""s20_build_refs.py —— 构建参考文献注册表（文献/专利/标准），供 §9 与附录 D 引用。

输入：F:\\Project\\NILM\\Refs 下已整理的文献卡片索引（outputs/metrics/literature_map.json，由 s17 生成）
输出：outputs/metrics/references.json
      - corpus：从 691 张卡片中筛选出的 140 篇文献/专利（R001~R140，含专利号、申请人、公开日、技术要点）
      - classic：方法原始文献与标准（R141~，Hart/CUSUM/FISTA/NMF/kNN/Ward/... 与 IEC、DL/T、Q/GDW 标准）
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C

MAP = os.path.join(C.METRIC_ROOT, "literature_map.json")
OUT = os.path.join(C.METRIC_ROOT, "references.json")

# ---------------------------------------------------------------- 语料库引用
def parse_info(info):
    if not info:
        return "", ""
    parts = [p.strip() for p in str(info).split("｜")]
    applicant = parts[0] if parts else ""
    date = parts[1] if len(parts) > 1 else ""
    applicant = "" if applicant in ("申请人未标注", "未标注") else applicant
    return applicant, date


def clean_title(code, title):
    t = title or ""
    if code and t.startswith(code):
        t = t[len(code):]
    t = t.lstrip("｜| ").strip()
    return t


def build_corpus():
    data = json.load(open(MAP, encoding="utf-8"))
    topics = data.get("topics") or {}
    merged = {}
    for topic, refs in topics.items():
        for r in refs:
            key = r.get("id")
            if not key:
                continue
            rec = merged.setdefault(key, {
                "card": key, "code": r.get("code", ""), "title": "",
                "applicant": "", "date": "", "tech": "", "novel": "",
                "topics": [], "kind": "patent" if str(r.get("code", "")).startswith(("CN", "cn", "20")) else "paper",
            })
            if not rec["title"]:
                rec["title"] = clean_title(r.get("code", ""), r.get("title", ""))
            if not rec["applicant"]:
                rec["applicant"], rec["date"] = parse_info(r.get("info", ""))
            rec["tech"] = rec["tech"] or (r.get("tech") or "")
            rec["novel"] = rec["novel"] or (r.get("novel") or "")
            if topic not in rec["topics"]:
                rec["topics"].append(topic)
    out = []
    for i, key in enumerate(sorted(merged), 1):
        rec = merged[key]
        rec["rid"] = "R%03d" % i
        out.append(rec)
    return out


# ---------------------------------------------------------------- 方法原始文献与标准
CLASSIC = [
    # (类型, 著者/机构, 标题, 出处, 年份, 用在哪)
    ("paper", "Hart, G. W.", "Nonintrusive Appliance Load Monitoring", "Proceedings of the IEEE, 80(12): 1870-1891", "1992", "NILM 奠基：事件驱动 + 稳态功率阶跃的负荷辨识框架（本项目 §2/§3 的整体范式）"),
    ("paper", "Zeifman, M.; Roth, K.", "Nonintrusive Appliance Load Monitoring: Review and Outlook", "IEEE Transactions on Consumer Electronics, 57(1): 76-84", "2011", "NILM 方法分类（事件式/非事件式、稳态/暂态特征）与工程约束"),
    ("paper", "Kolter, J. Z.; Johnson, M. J.", "REDD: A Public Data Set for Energy Disaggregation Research", "SustKDD Workshop", "2011", "事件式分解与逐支路真值评估的数据组织方式"),
    ("paper", "Paris, J.; Henao, M.; Johnson, M.; et al.", "NILMTK: An Open Source Toolkit for Non-intrusive Load Monitoring", "ACM e-Energy", "2014", "数据模型/评估协议（真值对齐、能量误差口径）"),
    ("paper", "Page, E. S.", "Continuous Inspection Schemes", "Biometrika, 41(1/2): 100-115", "1954", "CUSUM 变点检测（§2 CUSUM 触发器）"),
    ("book", "Basseville, M.; Nikiforov, I. V.", "Detection of Abrupt Changes: Theory and Application", "Prentice-Hall", "1993", "滑动窗均值差/累积和类变点检测的判决理论"),
    ("paper", "Beck, A.; Teboulle, M.", "A Fast Iterative Shrinkage-Thresholding Algorithm for Linear Inverse Problems", "SIAM Journal on Imaging Sciences, 2(1): 183-202", "2009", "FISTA 加速近端梯度（§5 谐波稀疏编码求解器）"),
    ("paper", "Lee, D. D.; Seung, H. S.", "Learning the Parts of Objects by Non-negative Matrix Factorization", "Nature, 401: 788-791", "1999", "NMF 分解（§5 方法 C）"),
    ("paper", "Lee, D. D.; Seung, H. S.", "Algorithms for Non-negative Matrix Factorization", "NIPS", "2001", "NMF 乘性更新（KL 散度版本）"),
    ("book", "Lawson, C. L.; Hanson, R. J.", "Solving Least Squares Problems", "Prentice-Hall", "1974", "非负最小二乘 NNLS（§5 方法 D 波形合成）"),
    ("paper", "Fisher, R. A.", "The Use of Multiple Measurements in Taxonomic Problems", "Annals of Eugenics, 7(2): 179-188", "1936", "Fisher 判别比 / LDA 降维（§3 特征选择/降维）"),
    ("paper", "Peng, H.; Long, F.; Ding, C.", "Feature Selection Based on Mutual Information: Criteria of Max-Dependency, Max-Relevance, and Min-Redundancy", "IEEE TPAMI, 27(8): 1226-1238", "2005", "互信息（MI）排序特征选择（§3）"),
    ("paper", "Guyon, I.; Elisseeff, A.", "An Introduction to Variable and Feature Selection", "Journal of Machine Learning Research, 3: 1157-1182", "2003", "RFE 递归特征消除与特征选择评估（§3）"),
    ("paper", "Cover, T. M.; Hart, P. E.", "Nearest Neighbor Pattern Classification", "IEEE Transactions on Information Theory, 13(1): 21-27", "1967", "kNN 分类（§3 主模型之一）"),
    ("paper", "Ward, J. H.", "Hierarchical Grouping to Optimize an Objective Function", "Journal of the American Statistical Association, 58(301): 236-244", "1963", "Ward 层次聚类（§6 聚类算法族）"),
    ("paper", "Lance, G. N.; Williams, W. T.", "A General Theory of Classificatory Sorting Strategies: 1. Hierarchical Systems", "The Computer Journal, 9(4): 373-380", "1967", "Lance-Williams 增量更新（§6 层次聚类扫描 k 的加速实现）"),
    ("paper", "Rousseeuw, P. J.", "Silhouettes: A Graphical Aid to the Interpretation and Validation of Cluster Analysis", "Journal of Computational and Applied Mathematics, 20: 53-65", "1987", "轮廓系数选簇数（§6.2，并给出其低估簇数的结论）"),
    ("paper", "Hubert, L.; Arabie, P.", "Comparing Partitions", "Journal of Classification, 2: 193-218", "1985", "ARI 调整兰德指数（§6.2 聚类评价）"),
    ("paper", "Dempster, A. P.; Laird, N. M.; Rubin, D. B.", "Maximum Likelihood from Incomplete Data via the EM Algorithm", "Journal of the Royal Statistical Society B, 39(1): 1-38", "1977", "EM 估计 GMM（§6.2）"),
    ("paper", "MacQueen, J.", "Some Methods for Classification and Analysis of Multivariate Observations", "Berkeley Symposium on Mathematical Statistics and Probability", "1967", "k-means 聚类（§6.2）"),
    ("book", "Hastie, T.; Tibshirani, R.; Friedman, J.", "The Elements of Statistical Learning (2nd ed.)", "Springer", "2009", "PCA/LDA/分类器与交叉验证的理论依据（§3、§6.1）"),
    ("paper", "Rumelhart, D. E.; Hinton, G. E.; Williams, R. J.", "Learning Representations by Back-propagating Errors", "Nature, 323: 533-536", "1986", "MLP/CNN 反向传播训练（§3、§4）"),
    ("paper", "Kingma, D. P.; Ba, J.", "Adam: A Method for Stochastic Optimization", "ICLR", "2015", "Adam 优化器（本项目因 torch.optim 不可用而手写同构实现）"),
    ("paper", "LeCun, Y.; Bottou, L.; Bengio, Y.; Haffner, P.", "Gradient-based Learning Applied to Document Recognition", "Proceedings of the IEEE, 86(11): 2278-2324", "1998", "1D-CNN/2D-CNN 卷积结构（§3 模型族、§4 V-I 图像 CNN）"),
    ("paper", "Krizhevsky, A.; Sutskever, I.; Hinton, G. E.", "ImageNet Classification with Deep Convolutional Neural Networks", "NIPS", "2012", "V-I 轨迹灰度图 2D-CNN 分类（§4.5）"),
    ("paper", "Daubechies, I.", "Orthonormal Bases of Compactly Supported Wavelets", "Communications on Pure and Applied Mathematics, 41(7): 909-996", "1988", "db4 小波能量特征与暂态高频能量（§3/§4）"),
    ("paper", "Hendrycks, D.; Gimpel, K.", "A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks", "ICLR", "2017", "最大 softmax 概率（MSP）开放集判据（§6.4）"),
    ("paper", "Liu, W.; Wang, X.; Owens, J.; Li, Y.", "Energy-based Out-of-distribution Detection", "NeurIPS", "2020", "能量分数开放集判据（§6.4，实测方向反转）"),
    ("book", "Zhu, X.; Goldberg, A. B.", "Introduction to Semi-Supervised Learning", "Morgan & Claypool", "2009", "self-training / 伪标签框架（§6.3）"),
    ("paper", "Zhu, X.; Ghahramani, Z.; Lafferty, J.", "Semi-Supervised Learning Using Gaussian Fields and Harmonic Functions", "ICML", "2003", "标签传播（§6.3 对比方法）"),
    ("paper", "Chapelle, O.; Schoelkopf, B.; Zien, A.", "Semi-Supervised Learning", "MIT Press", "2006", "半监督评测协议与泄漏风险（§6.1）"),
    ("book", "Bishop, C. M.", "Pattern Recognition and Machine Learning", "Springer", "2006", "朴素贝叶斯/GMM/softmax 回归（§3、§6）"),
    ("std", "IEC", "PD IEC TS 63297:2021 Sensing Devices for Non-Intrusive Load Monitoring (NILM) Systems", "IEC 技术规范", "2021", "NILM 传感装置的功能/性能要求（采样、事件、算法输出定义）"),
    ("std", "国家能源局", "DL/T 2365-2021 非介入式用电负荷监测装置技术规范", "电力行业标准", "2021", "装置级技术要求：采样率、谐波次数、事件判定与识别指标口径"),
    ("std", "国家电网有限公司", "Q/GDW 12181.2-2021 智能物联电能表扩展模组技术规范 第2部分：非介入式负荷辨识模组", "国家电网企业标准", "2021", "模组级算力/存储/接口约束（§6.5 端侧预算的对照依据）"),
    ("std", "中国仪器仪表行业协会", "非介入式用电负荷辨识设备检测装置技术规范（团体标准）", "团体标准", "2023", "辨识设备的检测项目与判定方法"),
    ("std", "IEC", "IEC 61000-4-7:2002 谐波与间谐波测量方法", "IEC 标准", "2002", "谐波相量测量与谐波次数分组（§3 谐波特征、§5 谐波稀疏编码）"),
    ("std", "IEEE", "IEEE Std 1459-2010 单相/三相电路功率定义", "IEEE 标准", "2010", "有功/无功/视在功率与谐波功率定义（§0.3 功率口径、§5 分解）"),
]


def build_classic(start_rid):
    out = []
    for i, (kind, author, title, source, year, used) in enumerate(CLASSIC):
        out.append({
            "rid": "R%03d" % (start_rid + i), "kind": kind, "author": author,
            "title": title, "source": source, "year": year, "used": used,
        })
    return out


def main():
    corpus = build_corpus()
    classic = build_classic(len(corpus) + 1)
    data = {
        "n_corpus": len(corpus), "n_classic": len(classic),
        "corpus": corpus, "classic": classic,
        "note": "corpus 取自 Refs/_work/cards（691 张卡片的聚类索引），classic 为方法原始文献与行业标准。",
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    kinds = {}
    for r in corpus:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print("[refs] corpus=%d %s, classic=%d, total=%d" % (
        len(corpus), kinds, len(classic), len(corpus) + len(classic)))
    print("[refs] ->", OUT)
    for r in corpus[:3]:
        print("   ", r["rid"], r["code"], r["title"][:44], "|", r["applicant"], r["date"])
    for r in classic[:2]:
        print("   ", r["rid"], r["author"], "|", r["title"][:44], "|", r["year"])


if __name__ == "__main__":
    main()
