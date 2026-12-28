# -*- coding: utf-8 -*-
"""S15 · 汇总生成总报告（Markdown + Word）。

输入：reports/sec_*.md（各方向章节）；outputs/metrics/*.json（附录）
输出：reports/报告_NILM嘉兴数据分析.md / .docx
用法： python scripts/s15_report.py [--no-docx]
"""
from __future__ import annotations

import os
import sys
import json
import glob
import datetime as dt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C  # noqa: E402
from nilm_jx.utils.md2docx import convert as md2docx  # noqa: E402

ORDER = ["sec_data.md", "sec_intro.md", "sec_literature.md", "sec_event.md",
         "sec_steady.md", "sec_transient.md", "sec_disagg.md", "sec_unsup.md",
         "sec_batch.md", "sec_pipeline.md", "sec_onlinetest.md", "sec_algobasis.md",
         "sec_modelanalysis.md", "sec_validationmatrix.md", "sec_experiments.md",
         "sec_validationextra.md", "sec_scheme_eval.md", "sec_fusion.md", "sec_summary.md"]
TITLES = {
    "sec_data.md": "数据集、预处理与总体方法",
    "sec_intro.md": "任务理解与总体技术路线",
    "sec_literature.md": "文献与专利方法对照",
    "sec_summary.md": "综合结论与交付建议",
    "sec_event.md": "事件检测与稳态/暂态分段",
    "sec_steady.md": "稳态特征工程与识别模型",
    "sec_transient.md": "暂态特征、V-I 轨迹与预识别级联",
    "sec_disagg.md": "电量分解",
    "sec_unsup.md": "无监督/半监督/开放集与算力评估",
    "sec_batch.md": "逐批次数据处理与分析（按处理顺序）",
    "sec_pipeline.md": "全流程阶段复盘：EDA → 特征工程 → 训练 → 验证 → 测试",
    "sec_onlinetest.md": "离线测试与模拟在线测试",
    "sec_algobasis.md": "算法依据与文献/专利对照",
    "sec_modelanalysis.md": "特征选择、训练曲线与模型性能对比（补充分析）",
    "sec_validationmatrix.md": "测试验证矩阵：单负载 / 多负载 × 三类任务 × 算法流程",
    "sec_experiments.md": "实验设置、完整特征清单与全部指标对照",
    "sec_validationextra.md": "补充验证：真值完备性、单负载可验证性与增量入库",
    "sec_scheme_eval.md": "算法方案与离线性能全面评估",
    "sec_fusion.md": "需求对齐的多路径融合方案（识别/事件检测/电量分解）",
}
DECO = chr(96)   # 反引号


def fix_image_paths(text, base_dir):
    """把 Markdown 图片相对路径统一修正为绝对路径（容忍 outputs/... 与 ../outputs/... 两种写法）。"""
    import re

    def repl(m):
        alt, path = m.group(1), m.group(2).strip()
        if os.path.isabs(path) and os.path.exists(path):
            return "![%s](%s)" % (alt, path)
        cands = [
            os.path.join(base_dir, path),
            os.path.join(C.CODE_ROOT, path),
            os.path.join(C.CODE_ROOT, path.replace("../", "")),
        ]
        for c in cands:
            if os.path.exists(c):
                return "![%s](%s)" % (alt, os.path.abspath(c))
        name = os.path.basename(path)
        hits = glob.glob(os.path.join(C.FIG_ROOT, "**", name), recursive=True)
        if hits:
            return "![%s](%s)" % (alt, os.path.abspath(hits[0]))
        return m.group(0)

    return re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", repl, text)


def normalize_headings(text):
    """统一各章节标题层级与编号前缀（去除 §、把起始 H1 降一级）。"""
    import re

    lines = text.split("\n")
    # 找第一个标题行
    first = None
    for ln in lines:
        if re.match(r"^#{1,4}\s+", ln):
            first = ln
            break
    demote = bool(first and first.startswith("# ") and not first.startswith("## "))
    out = []
    for ln in lines:
        m = re.match(r"^(#{1,4})(\s+)(.*)$", ln)
        if m:
            hashes, sp, title = m.group(1), m.group(2), m.group(3)
            title = re.sub(r"^§\s*", "", title.strip())
            title = re.sub(r"（\s*§?\s*\d+\s*）\s*$", "", title).strip()
            title = re.sub(r"\s*（T\d）\s*$", "", title).strip()
            if demote:
                hashes = "#" + hashes
            out.append(hashes + sp + title)
        else:
            out.append(ln)
    return "\n".join(out)


def collect_metrics():
    rows = []
    for p in sorted(glob.glob(os.path.join(C.METRIC_ROOT, "*.json"))):
        try:
            d = json.load(open(p, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        n = len(d) if isinstance(d, (list, dict)) else 1
        rows.append((os.path.basename(p), n, os.path.getsize(p)))
    return rows


def build_toc(sections):
    """目录：用各章第一个标题里的编号（0/1/2/...）而非顺序号。"""
    import re

    lines = ["## 目录", ""]
    for fn, text in sections:
        num, name = "", TITLES.get(fn, fn)
        for ln in text.split("\n"):
            ln = ln.replace("§", "")
            m = re.match(r"^#{1,4}\s+(\d+(?:\.\d+)?)\s*[.、]?\s*(.*)$", ln)
            if m:
                num = m.group(1)
                title_in_doc = re.sub(r"（\s*\d+\s*）\s*$", "", m.group(2).strip()).strip()
                title_in_doc = re.sub(r"\s*（T\d）\s*$", "", title_in_doc).strip()
                if title_in_doc:
                    name = title_in_doc
                break
        if num and "." not in num:
            lines.append("**%s. %s**" % (num, name))
        else:
            lines.append("　　%s" % name)
    lines += ["", "**附录 A · 指标文件清单**", "**附录 B · 图表清单**",
              "**附录 C · 问题与踩坑记录（ISSUES）**", "**附录 D · 参考文献与专利清单**"]
    lines.append("")
    return "\n".join(lines)


def main():
    no_docx = "--no-docx" in sys.argv
    sections = []
    for fn in ORDER:
        p = os.path.join(C.REPORT_ROOT, fn)
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                sections.append((fn, fh.read()))
    if not sections:
        print("没有找到 reports/sec_*.md")
        return

    head = [
        "# 非侵入式负荷监测（NILM）算法开发与数据分析报告",
        "",
        "**数据**：正泰 NB2LE-80ZT 采集装置 · 嘉兴现场（数据目录 Data/NILM-JiaXing）  ",
        "**代码**：Code/Python/algo_JiaXingData  ",
        "**生成时间**：" + dt.datetime.now().strftime("%Y-%m-%d %H:%M") + "  ",
        "**报告范围**：数据预处理 → 特征工程（稳态/暂态/V-I/时频）→ 事件检测（启停与状态切换）"
        " → 负荷识别（单负载/多负载）→ 电量分解 → 无监督/半监督/开放集 → 算力评估",
        "",
        "> 本报告所有指标均由 nilm_jx 代码库在本机 Python 环境实跑生成，"
        "可依 docs/README.md 流水线复现；图表见 outputs/figures/。",
        "",
        "---",
        "",
    ]
    body = [build_toc(sections), ""]
    for fn, text in sections:
        body.append("<!-- pagebreak -->")
        body.append("")
        body.append(fix_image_paths(normalize_headings(text.strip()), C.REPORT_ROOT))
        body.append("")
        body.append("---")
        body.append("")

    app = ["## 附录 A · 指标文件清单", "", "| 文件 | 条目数 | 大小(字节) |", "|---|---|---|"]
    for name, n, size in collect_metrics():
        app.append("| outputs/metrics/%s | %d | %d |" % (name, n, size))
    app += ["", "## 附录 B · 图表清单", "", "| 图 | 大小 |", "|---|---|"]
    for p in sorted(glob.glob(os.path.join(C.FIG_ROOT, "**", "*.png"), recursive=True)):
        rel = os.path.relpath(p, C.CODE_ROOT)
        app.append("| %s | %d KB |" % (rel, os.path.getsize(p) // 1024))

    # 附录 C：并入 ISSUES.md（交付文档的一部分）
    issues_path = os.path.join(C.REPORT_ROOT, "ISSUES.md")
    if os.path.exists(issues_path):
        with open(issues_path, encoding="utf-8") as f:
            raw_txt = f.read()
        issues_txt = raw_txt.strip()
        n_issue_lines = raw_txt.count("\n") + 1
        ilines = []
        for ln in normalize_headings(issues_txt).split("\n"):
            bare = ln.lstrip("# ").strip()
            if bare.startswith("问题与踩坑记录"):
                continue               # 丢弃其自身标题（与"附录 C"重复）
            if ln.startswith(">"):
                continue               # 丢弃其自身引言（与附录 C 引言重复）
            if ln.startswith("## ") and not ln.startswith("### "):
                ln = "#" + ln          # 顶层小节降为三级
            elif ln.startswith("# "):
                continue
            ilines.append(ln)
        app += ["", "<!-- pagebreak -->", "", "## 附录 C · 问题与踩坑记录（ISSUES）", "",
                "> 交付文档的组成部分：记录本项目**已遇到并处理**的环境/数据/算法问题、绕行方案与遗留风险，"
                "以及 Lead 在最终合并时执行的交付校验记录。原始文件：reports/ISSUES.md（共 %d 行）。" % (
                    n_issue_lines),
                "", "\n".join(ilines).strip()]

    # 附录 D：参考文献与专利清单（由 s20/s26 生成）
    apd = os.path.join(C.REPORT_ROOT, "appendix_d_refs.md")
    if os.path.exists(apd):
        with open(apd, encoding="utf-8") as f:
            adtxt = f.read().strip()
        adtxt = normalize_headings(adtxt)
        adlines = []
        hit = False
        for ln in adtxt.split("\n"):
            if not hit and ln.startswith("#") and "附录 D" in ln:
                adlines.append("## 附录 D · 参考文献与专利清单")
                hit = True
                continue
            adlines.append(ln)
        app += ["", "<!-- pagebreak -->", "", "\n".join(adlines).strip()]

    md = "\n".join(head + body + app)

    # ---- 一致性检查：图片 / 指标 / 代码引用是否都存在 ----
    import re

    bad = []
    for path in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md):
        if not os.path.exists(path):
            bad.append("IMG 缺失: " + path)
    for mrel in set(re.findall(r"(outputs/metrics/[\w\-]+\.json)", md)):
        if not os.path.exists(os.path.join(C.CODE_ROOT, mrel)):
            bad.append("指标缺失: " + mrel)
    for crel in set(re.findall(r"(nilm_jx/[\w/]+\.py)", md)):
        if not os.path.exists(os.path.join(C.CODE_ROOT, crel)):
            bad.append("代码缺失: " + crel)
    for ph in set(re.findall(r"\{\{[^}]{1,40}\}\}", md)):
        bad.append("占位符未替换: " + ph)
    for kw in ("TODO", "XXX", "（待补）"):
        if kw in md:
            bad.append("残留标记: " + kw)
    if bad:
        print("[WARN] 合并校验发现 %d 处问题：" % len(bad))
        for b in bad[:20]:
            print("   ", b)
    else:
        print("[OK] 合并校验通过：图片/指标/代码引用全部存在")
    md_path = os.path.join(C.REPORT_ROOT, "报告_NILM嘉兴数据分析.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(md)
    print("→ %s (%d 字符)" % (md_path, len(md)))

    if not no_docx:
        docx_path = os.path.join(C.REPORT_ROOT, "报告_NILM嘉兴数据分析.docx")
        try:
            md2docx(md_path, docx_path, title="非侵入式负荷监测（NILM）算法开发与数据分析报告")
            print("→ %s (%d KB)" % (docx_path, os.path.getsize(docx_path) // 1024))
        except Exception as e:  # noqa: BLE001
            print("docx 生成失败：%s" % e)


if __name__ == "__main__":
    main()