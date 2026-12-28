# -*- coding: utf-8 -*-
"""thesis_docx · Markdown → 学位论文式 Word 文档（python-docx 实现）。

用途
----
把 reports/ 下合并好的总报告 Markdown 渲染成符合中文学位论文排版惯例的 .docx，
供学位论文/结题报告直接使用。与 nilm_jx/utils/md2docx.py 完全独立（互不引用、
互不覆盖），md2docx.py 保持原样供 s15_report.py 使用。

排版规格
--------
1. 封面页：报告标题（二号黑体）+ 副标题（数据/代码说明，小三）+ 日期（小四）；
2. 摘要：中文摘要（模块常量 THE_ABSTRACT，约 520 字，数字与 §12 结论一致）+ 英文 Abstract
   （THE_ABSTRACT_EN），各自末行「关键词：/Keywords:」，两页独立；
3. 目录：章级 + 二级，静态生成（不依赖 Word 域更新），不含页码；
4. 章标题统一改写为「第 N 章　标题」（附录为「附录 A　标题」），居中、每章另起新页；
   二级标题保留原编号（2.1 形式），三级保留（2.1.1 形式）；样式基于内置 Heading 1~4，
   因此 Word 导航窗格可正常使用；
5. 图题「图 N-K　图注」居中置于图下，N=章号、K=章内序号，图注取自 Markdown 图片 alt 文本；
   若 alt 本身以「图 X-Y」开头（如 §11 新增的 14 张图），则直接沿用 alt 作图题、不再加前缀；
   表题「表 N-K　表题」居中置于表上，优先取表格前一行的加粗短句（自动剥掉原有的「表 X-Y」
   编号，避免与自动编号冲突），否则退化为「表 N-K」；正文中对「表 X-Y」的交叉引用会随
   重新编号同步改写（_rewrite_all_refs），保证引用与实际表号一致；
6. 正文：宋体 + Times New Roman，小四（12 pt），1.5 倍行距，首行缩进 2 字符，两端对齐；
7. 页眉：当前章标题（小五宋体，居中 + 下框线）；页脚：「第 X 页」居中（PAGE 域）；
   封面/摘要/目录不显示页码，正文从第 1 页开始计（w:pgNumType w:start=1）；
8. 表格：三线表（首末行粗线 1.5 pt + 表头下细线 0.75 pt + 无竖线），表头灰底加粗、
   跨页自动重复表头，列宽按内容自适应并限制在 15 cm 版心内；
9. 图片：居中、宽度不超过 15 cm、不放大、不超出页高上限；
10. 代码块：等宽 Consolas 8.5 pt、左缩进；引用块（数据来源说明）转 9 pt 注释段；
    Markdown 内联 LaTeX（$...$ 与 $$...$$）无渲染器（环境无 LaTeX/matplotlib），
    统一做「纯文本化」转换（希腊字母/求和号/分式/上下标降级为可用文字）。

契约
----
- 只读输入 Markdown，绝不修改 reports/ 下任何文件，也不运行 s15_report.py；
- 图片缺失、表格解析异常均记入 failures 而继续渲染，保证整体可出文档；
- 渲染完成后可调用 inspect_docx() 复核段落/表格/图片数与图表编号连续性。

对外接口
--------
parse_markdown(md_path)          -> dict(title, meta, blocks, n_lines, n_images, n_tables)
build_thesis_docx(md, docx, ...) -> dict（渲染统计 + 自检结果）
inspect_docx(docx_path)          -> dict（重新打开 docx 复核）
"""
from __future__ import annotations

import datetime as dt
import html
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

__all__ = ["parse_markdown", "build_thesis_docx", "inspect_docx", "THE_ABSTRACT", "THE_KEYWORDS",
           "THE_ABSTRACT_EN", "THE_KEYWORDS_EN"]

# 页眉统一题名（学位论文惯例：正文各页页眉为论文题名）
THE_HEADER = "非侵入式负荷监测算法研究与工程实现"

# ---------------------------------------------------------------- 版式常量
FONT_SONG = "宋体"
FONT_HEI = "黑体"
FONT_KAI = "楷体"
FONT_LATIN = "Times New Roman"
FONT_MONO = "Consolas"

SIZE_COVER_TITLE = 22.0     # 二号
SIZE_COVER_SUB = 14.0       # 四号
SIZE_CH = 16.0              # 三号：章标题
SIZE_L2 = 14.0              # 四号：二级标题
SIZE_L3 = 12.0              # 小四：三级标题
SIZE_L4 = 12.0              # 小四：四级标题
SIZE_BODY = 12.0            # 小四：正文
SIZE_CAPTION = 10.5         # 五号：图题/表题
SIZE_TABLE = 9.0            # 小五：表内文字
SIZE_TABLE_NARROW = 8.0     # 窄表（列数多）用 8 pt
SIZE_NOTE = 9.0             # 小五：注释/页眉页脚/来源说明
SIZE_CODE = 8.5
SIZE_TOC = 12.0

TEXT_WIDTH_CM = 15.0        # 版心宽度（A4 - 左 3.0 - 右 2.5 = 15.5，留 0.5 余量）
MAX_FIG_H_CM = 20.0         # 单图高度上限，避免溢出页面
MARGIN_TOP = 2.5
MARGIN_BOTTOM = 2.5
MARGIN_LEFT = 3.0
MARGIN_RIGHT = 2.5
PAGE_W_CM = 21.0
PAGE_H_CM = 29.7

HEADER_FILL = "D9D9D9"      # 表头灰底
TABLE_BORDER_SZ = 12        # 1.5 pt（单位 1/8 pt）
TABLE_INNER_SZ = 6          # 0.75 pt

# ---------------------------------------------------------------- 摘要（硬编码，取自报告 §11）
THE_ABSTRACT = (
    "非侵入式负荷监测（NILM）通过在总进线处采集电压电流，反推各用电负荷的启停与电量，是低压台区需求侧感知的关键技术。"
    "本文以嘉兴现场 6 场实测会话为对象（88 个采集文件、7718 万行、201 分钟，记录 181 条人工开关事件，"
    "其中 170 条状态有效、113 条可在信号中严格对齐），建立了从数据预处理、事件检测、特征工程、模型训练验证、"
    "离线与模拟在线测试到端侧算力评估的完整可复现流水线。"
    "\n"
    "事件检测采用 5 Hz 功率序列的双边中值差、8 W 地板与 8 s 非极大值抑制，并引入平台确认抑制干扰；"
    "在严格时间基准下精确率 0.245、召回率 0.642、F1 0.355，决策时延中位 0.30 s，经审计修正后事件精度可达 0.93。"
    "稳态识别提取时域、频域、时频域与 V-I 轨迹共 104 维特征，以 Fisher 判别比选前 30 维、kNN 为基分类器，"
    "按切分片段分组交叉验证精度 0.642，而同源随机划分可达 0.996，量化了数据泄漏；留一批次验证 0.632 证实分组口径可信。"
    "暂态侧提取 48 维暂态特征与 64×64 V-I 轨迹图，稳态+暂态级联识别 0.6096，CNN 融合后 0.6506。"
    "电量分解以 B_sparse 最优，逐秒 MAE 97.0/250.6 W、R² 0.832/0.374，端侧耗时 1236 ms/min（单核 2.06%）。"
    "无监督聚类（k=21）纯度 0.767、ARI 0.582、NMI 0.814，可支撑无标注冷启动；开放集拒识 AUROC 0.937（自编码重构误差）。"
    "模拟在线测试采用因果流式 CUSUM 检测器，F1 0.379、决策时延 1.8~5.0 s、每样本开销 31~52 μs，"
    "并给出端侧 kNN + 云端 CNN 复核的两级部署建议。"
    "\n"
    "关键词：非侵入式负荷监测；事件检测；特征选择；电量分解；在线测试；端侧部署"
)
THE_KEYWORDS = "非侵入式负荷监测；事件检测；特征选择；电量分解；在线测试；端侧部署"

THE_ABSTRACT_EN = (
    "Non-intrusive load monitoring (NILM) infers the on/off switching and energy consumption of individual "
    "appliances from voltage and current measured at the service entrance, and is a key enabler for demand-side "
    "awareness in low-voltage distribution networks. This thesis builds a reproducible pipeline over six field "
    "sessions collected in Jiaxing (88 files, 77.18 million rows, 201 minutes, 181 manually recorded switching "
    "events of which 170 pass validity checks and 113 are strictly aligned with the signal), covering "
    "preprocessing, event detection, feature engineering, model training and validation, offline and simulated "
    "online testing, and edge-side cost estimation."
    "\n"
    "Event detection uses a bilateral median difference on 5 Hz power with an 8 W floor and 8 s non-maximum "
    "suppression plus plateau confirmation, achieving precision 0.245, recall 0.642 and F1 0.355 at a median "
    "decision latency of 0.30 s; audited precision reaches 0.93. Steady-state recognition extracts 104 features "
    "from time, frequency, time-frequency and V-I trajectory domains, selects the top 30 by Fisher discriminant "
    "ratio and classifies with kNN, reaching 0.642 under segment-grouped cross-validation versus 0.996 under "
    "same-segment random splits, which quantifies the leakage; leave-one-batch validation gives 0.632 and "
    "confirms the grouped protocol. Transient modelling uses 48 features and 64x64 V-I images, producing 0.6096 "
    "for the cascade and 0.6506 after CNN fusion. Energy disaggregation is best with B_sparse (per-second MAE "
    "97.0/250.6 W, R2 0.832/0.374, 1236 ms per minute of data, 2.06% of one core). Unsupervised clustering with "
    "k=21 reaches purity 0.767, ARI 0.582 and NMI 0.814, supporting cold start without labels, while open-set "
    "rejection reaches AUROC 0.937. Simulated online testing with a causal streaming CUSUM detector gives F1 "
    "0.379, decision latency 1.8-5.0 s and 31-52 us per sample, leading to a two-tier edge-kNN plus cloud-CNN "
    "deployment recommendation."
    "\n"
    "Keywords: non-intrusive load monitoring; event detection; feature selection; energy disaggregation; "
    "online testing; edge deployment"
)
THE_KEYWORDS_EN = ("non-intrusive load monitoring; event detection; feature selection; energy disaggregation; "
                   "online testing; edge deployment")
THE_KEYWORDS = "非侵入式负荷监测；事件检测；稳态与暂态特征；电量分解；开放集识别；端侧部署"

# ---------------------------------------------------------------- 低层 XML 工具

def _el(tag: str, **attrs) -> OxmlElement:
    """构造 OxmlElement 并按需设置属性（属性名用 w: 前缀形式）。"""
    e = OxmlElement(tag)
    for k, v in attrs.items():
        e.set(qn(k), str(v))
    return e


def _insert_before(parent, child, successors: Sequence[str]):
    """把 child 插到 parent 中第一个出现的 successors 元素之前（保持 OOXML 顺序合法）。"""
    try:
        parent.insert_element_before(child, *successors)
    except Exception:  # noqa: BLE001 - 老版本 python-docx 兜底
        parent.append(child)


_PPR_AFTER_SHD = (
    "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap", "w:overflowPunct",
    "w:topLinePunct", "w:autoSpaceDE", "w:autoSpaceDN", "w:bidi", "w:adjustRightInd",
    "w:snapToGrid", "w:spacing", "w:ind", "w:contextualSpacing", "w:mirrorIndents",
    "w:suppressOverlap", "w:jc", "w:textDirection", "w:textAlignment", "w:textboxTightWrap",
    "w:outlineLvl", "w:divId", "w:cnfStyle", "w:rPr", "w:sectPr", "w:pPrChange",
)

_TCPR_AFTER_SHD = (
    "w:noWrap", "w:tcMar", "w:textDirection", "w:tcFitText", "w:vAlign", "w:hideMark",
    "w:headers", "w:cellIns", "w:cellDel", "w:cellMerge", "w:tcPrChange",
)


def _set_run_font(run, size: float = SIZE_BODY, bold: bool = False, italic: bool = False,
                  color: Optional[Tuple[int, int, int]] = None,
                  latin: str = FONT_LATIN, ea: str = FONT_SONG):
    """统一设置 run 的中西文字体、字号、粗斜体与颜色。"""
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.name = latin
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.insert(0, rf)
    rf.set(qn("w:ascii"), latin)
    rf.set(qn("w:hAnsi"), latin)
    rf.set(qn("w:eastAsia"), ea)
    rf.set(qn("w:cs"), latin)
    if color:
        run.font.color.rgb = RGBColor(*color)


def _set_first_line_indent(p, chars: float = 2.0, size_pt: float = SIZE_BODY):
    """首行缩进 N 字符（同时写 firstLineChars 与 firstLine，保证 Word/WPS 一致）。"""
    pf = p.paragraph_format
    pf.first_line_indent = Pt(size_pt * chars)
    pPr = p._p.get_or_add_pPr()
    ind = pPr.get_or_add_ind()
    ind.set(qn("w:firstLineChars"), str(int(round(chars * 100))))


def _set_no_indent(p):
    pf = p.paragraph_format
    pf.first_line_indent = Pt(0)
    pf.left_indent = Pt(0)


def _set_para_box(p, *, align=None, line_spacing=None, before=None, after=None,
                  first_chars: Optional[float] = None, left_cm: Optional[float] = None,
                  keep_next: Optional[bool] = None):
    """段落盒模型统一设置。"""
    pf = p.paragraph_format
    if align is not None:
        pf.alignment = align
    if line_spacing is not None:
        pf.line_spacing = line_spacing
    if before is not None:
        pf.space_before = Pt(before)
    if after is not None:
        pf.space_after = Pt(after)
    if left_cm is not None:
        pf.left_indent = Cm(left_cm)
    if first_chars is not None:
        _set_first_line_indent(p, first_chars, SIZE_BODY)
    if keep_next is not None:
        pf.keep_with_next = keep_next


def _set_pbdr(p, sz: int = 6, color: str = "000000", space: int = 1):
    """给段落加下框线（页眉横线用）。"""
    pPr = p._p.get_or_add_pPr()
    pBdr = _el("w:pBdr")
    pBdr.append(_el("w:bottom", **{"w:val": "single", "w:sz": str(sz),
                                   "w:space": str(space), "w:color": color}))
    _insert_before(pPr, pBdr, _PPR_AFTER_SHD)


def _shade_cell(cell, fill: str = HEADER_FILL):
    """单元格底纹（灰底表头）。"""
    tcPr = cell._tc.get_or_add_tcPr()
    old = tcPr.find(qn("w:shd"))
    if old is not None:
        tcPr.remove(old)
    shd = _el("w:shd", **{"w:val": "clear", "w:color": "auto", "w:fill": fill})
    _insert_before(tcPr, shd, _TCPR_AFTER_SHD)


def _cell_borders(cell, bottom_sz: Optional[int] = None, top_sz: Optional[int] = None):
    """给单元格加显式横线（三线表的表头下细线 / 末行粗线）。"""
    tcPr = cell._tc.get_or_add_tcPr()
    borders = _el("w:tcBorders")
    for tag, sz in (("top", top_sz), ("bottom", bottom_sz)):
        if sz is None:
            borders.append(_el("w:" + tag, **{"w:val": "nil"}))
        else:
            borders.append(_el("w:" + tag, **{"w:val": "single", "w:sz": str(sz),
                                              "w:space": "0", "w:color": "000000"}))
    _insert_before(tcPr, borders, _TCPR_AFTER_SHD)


def _table_borders(table, top_sz: int = TABLE_BORDER_SZ, bottom_sz: int = TABLE_BORDER_SZ):
    """三线表外观：首末横线粗、内部无线、无竖线。"""
    tblPr = table._tbl.tblPr
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    b = _el("w:tblBorders")
    b.append(_el("w:top", **{"w:val": "single", "w:sz": str(top_sz), "w:space": "0", "w:color": "000000"}))
    b.append(_el("w:bottom", **{"w:val": "single", "w:sz": str(bottom_sz), "w:space": "0", "w:color": "000000"}))
    b.append(_el("w:left", **{"w:val": "nil"}))
    b.append(_el("w:right", **{"w:val": "nil"}))
    b.append(_el("w:insideH", **{"w:val": "nil"}))
    b.append(_el("w:insideV", **{"w:val": "nil"}))
    _insert_before(tblPr, b, ("w:shd", "w:tblLayout", "w:tblCellMar", "w:tblLook",
                              "w:tblCaption", "w:tblDescription", "w:tblPrChange"))


def _row_repeat_header(row):
    """表头行跨页重复 + 行内不拆页。"""
    trPr = row._tr.get_or_add_trPr()
    if trPr.find(qn("w:cantSplit")) is None:
        trPr.append(_el("w:cantSplit"))
    if trPr.find(qn("w:tblHeader")) is None:
        trPr.append(_el("w:tblHeader"))


def _add_field(paragraph, instr: str, placeholder: str = "1", size: float = SIZE_NOTE):
    """插入一个简单域（PAGE），placeholder 为无域引擎时的兜底文本。"""
    def _run():
        return paragraph.add_run()

    r = _run()
    r._r.append(_el("w:fldChar", **{"w:fldCharType": "begin"}))
    r2 = _run()
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = " %s " % instr
    r2._r.append(it)
    r3 = _run()
    r3._r.append(_el("w:fldChar", **{"w:fldCharType": "separate"}))
    r4 = paragraph.add_run(placeholder)
    _set_run_font(r4, size)
    r5 = _run()
    r5._r.append(_el("w:fldChar", **{"w:fldCharType": "end"}))
    for rr in (r, r2, r3, r5):
        _set_run_font(rr, size)


_SECTPR_AFTER_PGNUM = (
    "w:cols", "w:formProt", "w:vAlign", "w:noEndnote", "w:titlePg", "w:textDirection",
    "w:bidi", "w:rtlGutter", "w:docGrid", "w:printerSettings", "w:sectPrChange",
)


def _set_page_numbering(section, start: Optional[int] = None, fmt: Optional[str] = None):
    """设置节的页码起点/格式（w:pgNumType）。"""
    sectPr = section._sectPr
    el = sectPr.find(qn("w:pgNumType"))
    if el is None:
        el = OxmlElement("w:pgNumType")
        _insert_before(sectPr, el, _SECTPR_AFTER_PGNUM)
    if start is not None:
        el.set(qn("w:start"), str(int(start)))
    if fmt:
        el.set(qn("w:fmt"), fmt)


def _clear_page_numbering(section):
    """删掉本节继承来的页码起点（否则 add_section 克隆会让每章都从第 1 页重新计）。"""
    sectPr = section._sectPr
    el = sectPr.find(qn("w:pgNumType"))
    if el is not None:
        sectPr.remove(el)


def _clear_par(par):
    for r in list(par.runs):
        r._r.getparent().remove(r._r)
    for node in list(par._p):
        if node.tag != qn("w:pPr"):
            par._p.remove(node)


def _setup_margins(section):
    section.page_width = Cm(PAGE_W_CM)
    section.page_height = Cm(PAGE_H_CM)
    section.top_margin = Cm(MARGIN_TOP)
    section.bottom_margin = Cm(MARGIN_BOTTOM)
    section.left_margin = Cm(MARGIN_LEFT)
    section.right_margin = Cm(MARGIN_RIGHT)
    section.header_distance = Cm(1.5)
    section.footer_distance = Cm(1.75)


def _setup_section(section, header_text: Optional[str] = None, page_number: bool = False,
                   start_page: Optional[int] = None, footer_total: bool = True):
    """配置一个节：页边距、页眉（章标题 + 下框线）、页脚（第 X 页）。"""
    _setup_margins(section)
    section.different_first_page_header_footer = False

    header = section.header
    header.is_linked_to_previous = False
    hp = header.paragraphs[0]
    _clear_par(hp)
    _set_para_box(hp, align=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=1.0, before=0, after=0)
    _set_no_indent(hp)
    if header_text:
        run = hp.add_run(header_text)
        _set_run_font(run, SIZE_NOTE, ea=FONT_SONG)
        _set_pbdr(hp, sz=6)

    footer = section.footer
    footer.is_linked_to_previous = False
    fp = footer.paragraphs[0]
    _clear_par(fp)
    _set_para_box(fp, align=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=1.0, before=0, after=0)
    _set_no_indent(fp)
    if page_number:
        r0 = fp.add_run("第 ")
        _set_run_font(r0, SIZE_NOTE)
        _add_field(fp, "PAGE", "1", size=SIZE_NOTE)
        r1 = fp.add_run(" 页")
        _set_run_font(r1, SIZE_NOTE)
        if footer_total:                     # 共 Y 页（NUMPAGES 域，Word 打开时自动更新）
            r2 = fp.add_run(" 共 ")
            _set_run_font(r2, SIZE_NOTE)
            _add_field(fp, "NUMPAGES", "1", size=SIZE_NOTE)
            r3 = fp.add_run(" 页")
            _set_run_font(r3, SIZE_NOTE)
        if start_page is not None:
            _set_page_numbering(section, start=start_page, fmt="decimal")
        else:
            _clear_page_numbering(section)      # 继承上一节，保持连续页码
    else:
        _set_page_numbering(section, start=1, fmt="decimal")


# ---------------------------------------------------------------- 内联文本 / 纯文本数学

_BT = "\x60"   # 反引号（行内代码定界符）

_GREEK = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "Delta": "Δ", "theta": "θ",
    "lambda": "λ", "mu": "μ", "sigma": "σ", "Sigma": "Σ", "tau": "τ", "phi": "φ",
    "varphi": "φ", "omega": "ω", "Omega": "Ω", "pi": "π", "epsilon": "ε",
    "varepsilon": "ε", "eta": "η", "kappa": "κ", "rho": "ρ", "zeta": "ζ", "xi": "ξ",
    "nu": "ν", "psi": "ψ", "chi": "χ", "ell": "ℓ",
}
_SYM = {
    "sum": "∑", "prod": "∏", "int": "∫", "pm": "±", "mp": "∓", "le": "≤", "leq": "≤",
    "ge": "≥", "geq": "≥", "ne": "≠", "neq": "≠", "approx": "≈", "equiv": "≡",
    "sim": "~", "simeq": "≃", "times": "×", "cdot": "·", "ldots": "…", "cdots": "…",
    "dots": "…", "infty": "∞", "partial": "∂", "nabla": "∇", "angle": "∠",
    "wedge": "∧", "vee": "∨", "Rightarrow": "⇒", "rightarrow": "→", "to": "→",
    "leftarrow": "←", "in": "∈", "subset": "⊂", "subseteq": "⊆", "cup": "∪",
    "cap": "∩", "vert": "|", "lvert": "|", "rvert": "|", "lVert": "‖", "rVert": "‖",
    "lfloor": "⌊", "rfloor": "⌋", "lceil": "⌈", "rceil": "⌉", "cong": "≅",
    "propto": "∝", "mid": "|", "bmod": " mod ", "arg": "arg", "max": "max",
    "min": "min", "log": "log", "exp": "exp", "std": "std", "mean": "mean",
    "median": "median", "sgn": "sgn", "quad": "  ", "qquad": "    ", " ": " ",
    ",": " ", ";": " ", ":": " ", "!": "", "%": "%", "{": "{", "}": "}",
    "_": "_", "&": "", "\\": " ", "#": "#",
}

_COMBINE = {
    "bar": "\u0304", "hat": "\u0302", "tilde": "\u0303", "overline": "\u0305",
    "underline": "\u0332", "vec": "\u20d7", "dot": "\u0307",
}
_NOOP_CMD = ("big", "Big", "bigg", "Bigg", "bigl", "bigr", "Bigl", "Bigr", "left",
             "right", "displaystyle", "textstyle", "limits", "nolimits", "rm", "bf")
_MATH_FONT_CMD = ("mathrm", "mathbf", "mathit", "text", "operatorname", "mathcal",
                  "mathbb", "mathsf", "mathtt", "textbf", "textit")


def _read_group(s: str, i: int) -> Tuple[str, int]:
    """从 s[i]==左大括号起读取一个配对大括号组，返回 (内容, 下一个下标)。"""
    if i >= len(s) or s[i] != "{":
        return "", i
    depth = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    return s[i + 1:], len(s)


def _math_next(s: str, i: int) -> Tuple[str, int]:
    """读取数学表达式中的一个操作数（大括号组 / 反斜杠命令 / 单字符）。"""
    n = len(s)
    while i < n and s[i] in " \t":
        i += 1
    if i >= n:
        return "", i
    if s[i] == "{":
        return _read_group(s, i)
    if s[i] == "\\":
        m = re.match(r"\\[A-Za-z]+|\\.", s[i:])
        if m:
            return m.group(0), i + len(m.group(0))
    return s[i], i + 1


def _plain_math(src: str) -> str:
    """把内联 LaTeX 数学式降级为可读纯文本（环境无 LaTeX 渲染器）。"""
    s = src.strip()
    if s.startswith("$$") and s.endswith("$$") and len(s) >= 4:
        s = s[2:-2]
    elif s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1]
    return _math_convert(s).strip()


def _math_convert(s: str) -> str:
    out: List[str] = []
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+|.)", s[i:])
            if not m:
                i += 1
                continue
            cmd = m.group(1)
            i += len(m.group(0))
            if cmd in ("frac", "dfrac", "tfrac"):
                num, i = _math_next(s, i)
                den, i = _math_next(s, i)
                a, b = _math_convert(num), _math_convert(den)
                if re.fullmatch(r"[\w.·]+", a) and re.fullmatch(r"[\w.·]+", b):
                    out.append(a + "/" + b)
                else:
                    out.append("(" + a + ")/(" + b + ")")
            elif cmd in _MATH_FONT_CMD:
                a, i = _math_next(s, i)
                out.append(_math_convert(a))
            elif cmd in _COMBINE:
                a, i = _math_next(s, i)
                out.append(_math_convert(a) + _COMBINE[cmd])
            elif cmd == "sqrt":
                a, i = _math_next(s, i)
                out.append("√(" + _math_convert(a) + ")")
            elif cmd in _NOOP_CMD:
                pass
            elif cmd in _GREEK:
                out.append(_GREEK[cmd])
            elif cmd in _SYM:
                out.append(_SYM[cmd])
            else:
                out.append(cmd)
        elif c in "{}":
            i += 1
        elif c in "$&":
            i += 1
        elif c in "_^":
            i += 1
            while i < n and s[i] == " ":
                i += 1
            if i < n and s[i] == "{":
                a, i = _read_group(s, i)
            else:
                a, i = (s[i] if i < n else ""), i + 1
            out.append(c + _math_convert(a))
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _unescape_md(text: str) -> str:
    """还原最少量必要的 Markdown 转义（竖线）与 HTML 实体（&gt; &lt; &amp; 等）。"""
    return html.unescape(text.replace("\\|", "|"))


_ALT_CAPTION_RE = re.compile(r"^(?:图|表)\s*([0-9A-Za-z]+)\s*[-–—]\s*(\d+)")

_INLINE_RE = re.compile(r"(\*\*.+?\*\*|\x60[^\x60]+\x60|\$[^$\n]+\$|\*[^*\n]+?\*)")


def _add_run(par, text: str, size: float = SIZE_BODY, bold: bool = False,
             italic: bool = False, mono: bool = False, color=None, ea: str = FONT_SONG):
    run = par.add_run(text)
    _set_run_font(run, size, bold=bold, italic=italic, color=color,
                  latin=(FONT_MONO if mono else FONT_LATIN), ea=(FONT_MONO if mono else ea))
    return run


def _add_rich_text(par, text: str, size: float = SIZE_BODY, ea: str = FONT_SONG,
                   bold_all: bool = False, color=None, italic_all: bool = False):
    """渲染 加粗 / 斜体 / 行内代码 / 行内公式 的简易富文本（支持斜体或加粗内嵌代码）。"""
    text = _unescape_md(text)
    for tok in _INLINE_RE.split(text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            _add_rich_text(par, tok[2:-2], size, ea=ea, bold_all=True, color=color,
                           italic_all=italic_all)
        elif tok.startswith(_BT) and tok.endswith(_BT) and len(tok) > 2:
            _add_run(par, tok[1:-1], max(size - 0.5, 7.0), mono=True, color=color)
        elif tok.startswith("$") and tok.endswith("$") and len(tok) > 2:
            _add_run(par, _plain_math(tok), size, bold=bold_all, italic=italic_all,
                     color=color, ea=ea)
        elif tok.startswith("*") and tok.endswith("*") and len(tok) > 2:
            _add_rich_text(par, tok[1:-1], size, ea=ea, bold_all=bold_all, color=color,
                           italic_all=True)
        else:
            _add_run(par, tok.replace("**", ""), size, bold=bold_all, italic=italic_all,
                     color=color, ea=ea)


def _is_wide(ch: str) -> bool:
    """粗判全角/宽字符（列宽估算与中英混排空格处理用）。"""
    o = ord(ch)
    return (0x2E80 <= o <= 0x9FFF) or (0xF900 <= o <= 0xFAFF) or (0xFF00 <= o <= 0xFF60) \
        or (0x3000 <= o <= 0x303F) or o in (0x2018, 0x2019, 0x201C, 0x201D, 0x2026)


def _text_units(text: str) -> float:
    """按「全角=2、半角=1」估算文本宽度（单位：半角字符）。"""
    return sum(2.0 if _is_wide(ch) else 1.0 for ch in text)


def _join_text(a: str, b: str) -> str:
    """Markdown 软换行拼接：中文之间不加空格，英文/数字之间补一个空格。"""
    if not a:
        return b
    if not b:
        return a
    if a.endswith(" ") or b.startswith(" "):
        return a + b
    if _is_wide(a[-1]) and _is_wide(b[0]):
        return a + b
    return a + " " + b

# ---------------------------------------------------------------- Markdown 解析

@dataclass
class Block:
    """Markdown 解析后的一段中间结构。"""
    kind: str                      # h1..h6 / para / bullet / ordered / table / figure / code / quote / math / hr
    text: str = ""
    level: int = 0
    rows: List[List[str]] = field(default_factory=list)
    caption: str = ""
    caption_src: str = ""          # md：来自 Markdown 自带表题；auto：自动生成
    caption_note: str = ""         # 从表题里剥离出来的数据来源说明
    path: str = ""
    alt: str = ""
    lang: str = ""
    number: str = ""               # 预分配的「章-序号」，如 3-2 / A-1
    md_label: str = ""             # Markdown 自带的原编号，如 3-1（用于交叉引用重映射）

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_TABLE_SEP_RE = re.compile(r"^\|?[\s:\-|]+\|?$")
_FIGURE_RE = re.compile(r"^!\[([^\]]*)\]\(\s*([^)]+?)\s*\)\s*$")
_CAPTION_RE = re.compile(r"^(表|图)\s*([0-9A-Za-z]+)\s*[-–—]\s*(\d+)\s*[　 ]*[:：]?\s*(.*)$")
_BULLET_RE = re.compile(r"^(\s*)[-*+]\s+(.*)$")
_ORDERED_RE = re.compile(r"^(\s*)\d+[.)]\s+(.*)$")


def _split_row(line: str) -> List[str]:
    """按未转义竖线切分 Markdown 表格行。"""
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    cells = re.split(r"(?<!\\)\|", s)
    return [_unescape_md(c.strip()) for c in cells]


def _split_caption_note(rest: str) -> Tuple[str, str]:
    """把「表题 + 数据来源说明」拆开：说明通常是末尾的一对全角括号。"""
    rest = rest.replace("**", "").strip().rstrip("：:。.；;")
    idx = rest.rfind("（")
    if idx > 0 and rest.endswith("）") and len(rest) - idx >= 8:
        cap = rest[:idx].strip(" 　，,：:。")
        note = rest[idx:].strip()
        if cap:
            return cap, note
    return rest.strip(" 　，,：:。"), ""


def _match_caption(text: str) -> Optional[Tuple[str, str, str, str]]:
    """识别「表 X-Y 标题」/「图 X-Y 标题」形式的题注行。"""
    t = text.strip().strip("*").strip()
    m = _CAPTION_RE.match(t)
    if not m:
        return None
    return m.group(1), m.group(2), m.group(3), m.group(4)


def _chapter_info(text: str) -> Optional[Tuple[str, str, str]]:
    """判断一行标题是否是「章」级标题，返回 (类型, 标签, 标题正文)。"""
    t = text.strip()
    if not t:
        return None
    if re.match(r"^\d+[.．]\d", t):          # 1.3 这类是二级标题，不是新章
        return None
    m = re.match(r"^(\d+)\s*[.．、]?\s*(.*)$", t)
    if m and m.group(2):
        return "num", m.group(1), m.group(2).strip()
    m = re.match(r"^附录\s*([A-Za-z])\s*[·•・:：.、\-–—]?\s*(.*)$", t)
    if m:
        return "appendix", m.group(1).upper(), m.group(2).strip()
    return None


def _is_chapter_block(b: Block) -> Optional[Tuple[str, str, str]]:
    """Block 是否是章级标题（Markdown 里为 level=2 的 ## 标题）。"""
    if b.kind != "h2":
        return None
    return _chapter_info(b.text)


_REF_RE = re.compile(r"([表图])\s*([0-9A-Za-z]+)\s*[-–—]\s*(\d+)")


def _assign_numbers(blocks: Sequence[Block]) -> Dict[str, str]:
    """预分配图/表编号（图 N-K / 表 N-K），并返回「Markdown 原编号 → 新编号」映射。"""
    mapping: Dict[str, str] = {}
    chap = "0"
    fig_i = tab_i = 0
    for b in blocks:
        ch = _is_chapter_block(b)
        if ch:
            chap = _chapter_display(ch)[1]
            fig_i = tab_i = 0
            continue
        if b.kind == "table":
            tab_i += 1
            b.number = "%s-%d" % (chap, tab_i)
            if b.md_label:
                mapping.setdefault("表" + b.md_label, b.number)
        elif b.kind == "figure":
            fig_i += 1
            b.number = "%s-%d" % (chap, fig_i)
            own = _ALT_CAPTION_RE.match(b.alt.strip())
            if own:                      # md 图片 alt 自带图号：直接沿用，避免重复前缀
                b.number = "%s-%s" % (own.group(1), int(own.group(2)))
                b.caption_src = "md"
    return mapping


def _rewrite_refs(text: str, mapping: Dict[str, str]) -> str:
    """把正文里对「表 X-Y」的引用改写成重排后的新编号。"""
    if not mapping or not text:
        return text

    def _repl(m):
        key = "%s%s-%d" % (m.group(1), m.group(2), int(m.group(3)))
        new = mapping.get(key)
        return "%s %s" % (m.group(1), new) if new else m.group(0)

    return _REF_RE.sub(_repl, text)


def _rewrite_all_refs(blocks: Sequence[Block], mapping: Dict[str, str]) -> int:
    """改写所有块文本、题注说明与表格单元格里的表号引用，返回改写处数。"""
    if not mapping:
        return 0
    changed = 0
    for b in blocks:
        for attr in ("text", "caption_note"):
            old = getattr(b, attr)
            if old:
                new = _rewrite_refs(old, mapping)
                if new != old:
                    changed += 1
                    setattr(b, attr, new)
        for row in b.rows:
            for j, cell in enumerate(row):
                new = _rewrite_refs(cell, mapping)
                if new != cell:
                    changed += 1
                    row[j] = new
    return changed


def parse_markdown(md_path: str) -> dict:
    """把 Markdown 解析为 Block 列表（只做结构识别，不做排版）。"""
    with open(md_path, encoding="utf-8") as fh:
        raw = fh.read()
    lines = raw.splitlines()
    n = len(lines)
    blocks: List[Block] = []
    failures: List[str] = []
    cur: Optional[Block] = None
    n_img = 0
    n_tab = 0

    def close():
        nonlocal cur
        cur = None

    def append_text(block: Block, text: str):
        block.text = _join_text(block.text, text) if block.text else text

    i = 0
    while i < n:
        line = lines[i]
        s = line.rstrip()
        stripped = s.strip()

        # ---- 围栏代码块
        if stripped.startswith(_BT * 3):
            close()
            lang = stripped[3:].strip()
            buf = []
            i += 1
            while i < n and not lines[i].strip().startswith(_BT * 3):
                buf.append(lines[i].rstrip())
                i += 1
            i += 1
            blocks.append(Block("code", text="\n".join(buf), lang=lang))
            continue

        # ---- 空行
        if not stripped:
            close()
            i += 1
            continue

        # ---- 分页注释 / 分隔线
        if stripped.startswith("<!--"):
            close()
            i += 1
            continue
        if re.fullmatch(r"[-*_]{3,}", stripped):
            close()
            blocks.append(Block("hr"))
            i += 1
            continue

        # ---- 标题
        m = _HEADING_RE.match(stripped)
        if m:
            close()
            level = len(m.group(1))
            blocks.append(Block("h%d" % level, text=m.group(2).strip(), level=level))
            i += 1
            continue

        # ---- 表格（GFM 管道表）
        if stripped.startswith("|") and i + 1 < n:
            nxt = lines[i + 1].strip()
            if _TABLE_SEP_RE.match(nxt) and "-" in nxt:
                close()
                header = _split_row(stripped)
                i += 2
                rows = [header]
                while i < n and lines[i].strip().startswith("|"):
                    rows.append(_split_row(lines[i]))
                    i += 1
                ncol = max(len(r) for r in rows)
                rows = [r + [""] * (ncol - len(r)) for r in rows]
                blk = Block("table", rows=rows)
                # 若前一段是「**表 X-Y 标题**（数据来源）」，回填为表题
                if blocks:
                    prev = blocks[-1]
                    cap = _match_caption(prev.text) if prev.kind == "para" else None
                    if cap and cap[0] == "表" and _text_units(prev.text) <= 220:
                        blocks.pop()
                        blk.caption, blk.caption_note = _split_caption_note(cap[3])
                        blk.caption_src = "md" if blk.caption else "auto"
                        blk.md_label = "%s-%s" % (cap[1], int(cap[2]))
                        cur = None
                if blk.caption_src != "md":
                    blk.caption_src = "auto"
                blocks.append(blk)
                n_tab += 1
                continue

        # ---- 图片
        m = _FIGURE_RE.match(stripped)
        if m:
            close()
            alt, path = m.group(1).strip(), m.group(2).strip().strip("<>")
            if not (os.path.isabs(path) or re.match(r"^[A-Za-z]:[\\/]", path)):
                path = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(md_path)), path))
            blocks.append(Block("figure", alt=alt, path=path))
            n_img += 1
            i += 1
            continue

        # ---- 行间公式 $$ ... $$
        if stripped.startswith("$$"):
            close()
            buf = [stripped]
            while not (buf[-1].rstrip().endswith("$$") and len(buf[-1].rstrip()) > 2):
                i += 1
                if i >= n:
                    failures.append("行间公式未闭合：自第 %d 行起" % (i,))
                    break
                buf.append(lines[i].strip())
            blocks.append(Block("math", text=" ".join(buf)))
            i += 1
            continue

        # ---- 引用块（数据来源说明）
        if stripped.startswith(">"):
            if cur is not None and cur.kind == "quote":
                append_text(cur, stripped.lstrip(">").strip())
            else:
                close()
                cur = Block("quote", text=stripped.lstrip(">").strip())
                blocks.append(cur)
            i += 1
            continue

        # ---- 列表项
        m = _BULLET_RE.match(s)
        if m:
            close()
            cur = Block("bullet", text=m.group(2).strip())
            blocks.append(cur)
            i += 1
            continue
        m = _ORDERED_RE.match(s)
        if m:
            close()
            cur = Block("ordered", text=m.group(2).strip())
            blocks.append(cur)
            i += 1
            continue

        # ---- 缩进续行（软换行 / 列表项续行 / 公式续行）
        if line[:1] in (" ", "\t") and cur is not None:
            append_text(cur, stripped)
            if cur.kind == "para" and len(line) - len(line.rstrip()) >= 2:
                close()                      # Markdown 硬换行（行尾两个空格）
            i += 1
            continue

        # ---- 普通段落（「**表 X-Y 标题**」自成一段，避免与上一行粘连）
        if _match_caption(stripped) and cur is not None and cur.kind == "para":
            close()
        if cur is not None and cur.kind in ("para", "ordered", "bullet"):
            append_text(cur, stripped)
        else:
            close()
            cur = Block("para", text=stripped)
            blocks.append(cur)
        if len(line) - len(line.rstrip()) >= 2:
            close()
        i += 1

    # ---- 拆出前置信息（标题 / 数据 / 代码 / 生成时间 / 报告范围）与正文
    title = None
    meta: List[str] = []
    body: List[Block] = []
    mode = "front"
    for b in blocks:
        if b.kind == "h1" and title is None:
            title = b.text.strip()
            continue
        if mode == "front":
            if b.kind == "h2" and b.text.strip().replace(" ", "").replace("　", "") == "目录":
                mode = "toc"
                continue
            if _is_chapter_block(b):
                mode = "body"
                body.append(b)
                continue
            if b.kind == "para":
                meta.append(b.text.strip())
            continue
        if mode == "toc":
            if _is_chapter_block(b):
                mode = "body"
                body.append(b)
            continue
        body.append(b)

    return {
        "md_path": os.path.abspath(md_path),
        "title": title or os.path.splitext(os.path.basename(md_path))[0],
        "meta": meta,
        "blocks": body,
        "all_blocks": blocks,
        "n_lines": n,
        "n_images": n_img,
        "n_tables": n_tab,
        "failures": failures,
    }


# ---------------------------------------------------------------- 渲染器

# 各标题级别：字号（与 Heading 样式一致，用于直接设置 run）
_HEAD_SIZE = {1: SIZE_CH, 2: SIZE_L2, 3: SIZE_L3, 4: SIZE_L4}


def _init_styles(doc):
    """配置 Normal 与 Heading 1~4：宋体/Times、小四、1.5 倍行距、两级标题黑体。"""
    st = doc.styles

    def _fonts(style, latin, ea):
        style.font.name = latin
        rpr = style.element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts")
            rpr.insert(0, rf)
        rf.set(qn("w:ascii"), latin)
        rf.set(qn("w:hAnsi"), latin)
        rf.set(qn("w:eastAsia"), ea)
        rf.set(qn("w:cs"), latin)

    normal = st["Normal"]
    normal.font.size = Pt(SIZE_BODY)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    _fonts(normal, FONT_LATIN, FONT_SONG)
    pf = normal.paragraph_format
    pf.line_spacing = 1.5
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf.widow_control = True

    spec = {
        1: (SIZE_CH, FONT_HEI, WD_ALIGN_PARAGRAPH.CENTER, 0.0, 24, 18, False),
        2: (SIZE_L2, FONT_HEI, WD_ALIGN_PARAGRAPH.LEFT, 0.0, 16, 10, False),
        3: (SIZE_L3, FONT_HEI, WD_ALIGN_PARAGRAPH.LEFT, 0.0, 12, 8, False),
        4: (SIZE_L4, FONT_SONG, WD_ALIGN_PARAGRAPH.LEFT, 0.0, 10, 6, True),
    }
    for lvl, (size, font, align, _ind, before, after, bold) in spec.items():
        style = st["Heading %d" % lvl]
        style.font.size = Pt(size)
        style.font.bold = bold
        style.font.italic = False
        style.font.color.rgb = RGBColor(0, 0, 0)
        _fonts(style, FONT_LATIN, font)
        pf = style.paragraph_format
        pf.alignment = align
        pf.line_spacing = 1.5
        pf.space_before = Pt(before)
        pf.space_after = Pt(after)
        pf.first_line_indent = Pt(0)
        pf.keep_with_next = True
        pf.keep_together = True

    # 默认模板的 Macro Text 等内置样式引用了本机没有的 Courier，统一改成本项目等宽字体
    for style in st:
        try:
            rf = style.element.find(".//" + qn("w:rFonts"))
        except Exception:  # noqa: BLE001
            continue
        if rf is None:
            continue
        for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
            if rf.get(qn(attr)) in ("Courier", "Courier New"):
                rf.set(qn(attr), FONT_MONO)


def _own_header_footer(section):
    """强制本节拥有独立的页眉/页脚定义（避免与上一节共享同一 part）。"""
    for part in (section.header, section.footer):
        if part.is_linked_to_previous is False:
            part.is_linked_to_previous = True
        part.is_linked_to_previous = False


def _setup_section_own(section, header_text: Optional[str] = None, page_number: bool = False,
                       start_page: Optional[int] = None, footer_total: bool = True):
    """配置节：先独占页眉页脚定义，再写内容。"""
    _own_header_footer(section)
    _setup_section(section, header_text=header_text, page_number=page_number,
                   start_page=start_page, footer_total=footer_total)


def _chapter_display(info: Tuple[str, str, str]) -> Tuple[str, str]:
    """章信息 → (用于标题的完整显示文本, 图表编号用的章标签)。"""
    kind, label, title = info
    if kind == "appendix":
        disp = "附录 %s" % label
        if title:
            disp = disp + "　" + title
    else:
        disp = "第 %s 章" % label
        if title:
            disp = disp + "　" + title
    return disp, label


def _parse_meta(meta_lines: Sequence[str]) -> Dict[str, str]:
    """从封面元信息行里抽取 数据 / 代码 / 生成时间 / 报告范围。"""
    info: Dict[str, str] = {}
    for ln in meta_lines:
        t = ln.strip().strip("*").strip()
        m = re.match(r"^([^：:]{1,10})[：:]\s*(.*)$", t)
        if not m:
            continue
        key = m.group(1).strip().strip("*").strip()
        val = m.group(2).strip()
        val = re.sub(r"\s+", " ", val).strip()
        if key and val:
            info.setdefault(key, val)
    return info


def _fmt_date(gen_time: Optional[str]) -> str:
    """把 2026-12-10 08:49 之类的生成时间格式化为学位论文封面日期。"""
    if gen_time:
        m = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", gen_time)
        if m:
            return "%s 年 %s 月 %s 日" % (m.group(1), int(m.group(2)), int(m.group(3)))
    today = dt.date.today()
    return "%d 年 %d 月 %d 日" % (today.year, today.month, today.day)


def _empty_par(doc, size: float = SIZE_BODY):
    p = doc.add_paragraph()
    _set_para_box(p, align=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=1.5, before=0, after=0)
    _set_no_indent(p)
    _add_run(p, "", size)
    return p


def _centered_par(doc, text: str, size: float, bold: bool = False, ea: str = FONT_SONG,
                  before: float = 0, after: float = 0, style: Optional[str] = None,
                  line_spacing: float = 1.5):
    p = doc.add_paragraph(style=style) if style else doc.add_paragraph()
    _set_para_box(p, align=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=line_spacing,
                  before=before, after=after)
    _set_no_indent(p)
    _add_run(p, text, size, bold=bold, ea=ea)
    return p


def _build_cover(doc, title: str, subtitle_lines: Sequence[str], date_text: str, scope: str = ""):
    """封面页：标题 + 副标题（数据/代码说明）+ 日期。"""
    for _ in range(6):
        _empty_par(doc)
    _centered_par(doc, title, SIZE_COVER_TITLE, bold=True, ea=FONT_HEI, after=18, line_spacing=1.5)
    _empty_par(doc)
    for line in subtitle_lines:
        _centered_par(doc, line, SIZE_COVER_SUB, ea=FONT_SONG, after=6, line_spacing=1.5)
    if scope:
        p = doc.add_paragraph()
        _set_para_box(p, align=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=1.5, before=12, after=6)
        _set_no_indent(p)
        _add_rich_text(p, scope, 10.5)
    for _ in range(4):
        _empty_par(doc)
    _centered_par(doc, date_text, SIZE_COVER_SUB, ea=FONT_SONG, line_spacing=1.5)


_KW_RE = re.compile(r"^(关键词|Keywords)\s*[:：]\s*(.*)$")


def _build_abstract(doc, abstract: str, keywords: str, heading: str = "摘　要",
                    kw_label: str = "关键词："):
    """摘要 + 关键词（中英文摘要共用）。

    摘要正文里若已含「关键词：/Keywords:」行，则直接以该行收尾（标签加粗），
    不再另外追加，避免关键词重复两行。
    """
    _centered_par(doc, heading, SIZE_CH, bold=False, ea=FONT_HEI, before=6, after=18,
                  style="Heading 1")
    label_txt = kw_label.strip().rstrip(":：")
    kw_done = False
    for para in [x.strip() for x in abstract.split("\n") if x.strip()]:
        p = doc.add_paragraph()
        _set_para_box(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, line_spacing=1.5, before=0, after=0,
                      first_chars=2)
        m = _KW_RE.match(para)
        if m and not kw_done:                    # 摘要把「关键词」行当作最后一段
            kw_done = True
            _set_no_indent(p)
            p.paragraph_format.space_before = Pt(18)
            _add_run(p, label_txt + ("：" if label_txt == "关键词" else ": "),
                     SIZE_BODY, bold=True)
            _add_rich_text(p, m.group(2), SIZE_BODY)
            continue
        _add_rich_text(p, para, SIZE_BODY)
    if kw_done:
        return
    p = doc.add_paragraph()
    _set_para_box(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, line_spacing=1.5, before=18, after=0)
    _set_no_indent(p)
    _add_run(p, kw_label, SIZE_BODY, bold=True)
    _add_run(p, keywords, SIZE_BODY)


def _build_toc(doc, entries: Sequence[Tuple[int, str]]):
    """静态目录（章级 + 二级，不含页码）。"""
    _centered_par(doc, "目　录", SIZE_CH, bold=False, ea=FONT_HEI, before=6, after=18,
                  style="Heading 1")
    for level, text in entries:
        p = doc.add_paragraph()
        _set_para_box(p, align=WD_ALIGN_PARAGRAPH.LEFT, line_spacing=1.5, before=0, after=0,
                      left_cm=(0.0 if level == 1 else 0.85))
        _set_no_indent(p)
        if level > 1:
            p.paragraph_format.left_indent = Cm(0.85)
        _add_run(p, text, SIZE_TOC, bold=(level == 1), ea=FONT_SONG)


def _render_code(doc, text: str):
    """代码块：等宽 8.5 pt，左缩进，单倍行距。"""
    p = doc.add_paragraph()
    _set_para_box(p, align=WD_ALIGN_PARAGRAPH.LEFT, line_spacing=1.0, before=4, after=4,
                  left_cm=0.6)
    _set_no_indent(p)
    p.paragraph_format.left_indent = Cm(0.6)
    lines = text.split("\n") if text else [""]
    for k, ln in enumerate(lines):
        if k:
            br = p.add_run()
            _set_run_font(br, SIZE_CODE, latin=FONT_MONO, ea=FONT_MONO)
            br.add_break()
        _add_run(p, ln if ln.strip() else " ", SIZE_CODE, mono=True)


def _render_note(doc, text: str):
    """注释段（数据来源说明）：小五、左缩进、灰色。"""
    text = text.strip().strip("*").strip()
    if not text:
        return
    if not text.startswith(("注：", "注:", "数据来源", "来源", "说明", "口径")):
        text = "注：" + text
    p = doc.add_paragraph()
    _set_para_box(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, line_spacing=1.0, before=2, after=6,
                  left_cm=0.74)
    _add_rich_text(p, text, SIZE_NOTE, color=(0x40, 0x40, 0x40))


def _render_body_par(doc, text: str):
    """正文段：小四、1.5 倍行距、首行缩进 2 字符、两端对齐。"""
    p = doc.add_paragraph()
    _set_para_box(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, line_spacing=1.5, before=0, after=0,
                  first_chars=2)
    _add_rich_text(p, text, SIZE_BODY)


def _render_list_item(doc, text: str, marker: str, level: int = 0):
    """列表项：手工序号 + 悬挂缩进（避免 Word 自动编号跨列表连续错乱）。"""
    p = doc.add_paragraph()
    _set_para_box(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, line_spacing=1.5, before=0, after=0)
    p.paragraph_format.left_indent = Cm(0.74 + 0.6 * level)
    p.paragraph_format.first_line_indent = Cm(-0.74)
    _add_run(p, marker, SIZE_BODY)
    _add_rich_text(p, text, SIZE_BODY)


def _render_math(doc, text: str):
    """行间公式（降级纯文本）：居中、无缩进。"""
    expr = _plain_math(text)
    if not expr:
        return
    p = doc.add_paragraph()
    _set_para_box(p, align=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=1.5, before=3, after=3)
    _set_no_indent(p)
    _add_run(p, expr, SIZE_BODY)


def _numeric_cols(rows: List[List[str]]) -> List[bool]:
    """判断每列是否以数字为主（数字列右对齐）。"""
    ncol = len(rows[0]) if rows else 0
    flags: List[bool] = []
    for j in range(ncol):
        vals = [r[j].strip() for r in rows[1:] if j < len(r) and r[j].strip()]
        vals = [v for v in vals if v not in ("-", "—", "–", "/", "nan", "NaN", "N/A")]
        if not vals:
            flags.append(False)
            continue
        num = 0
        for v in vals:
            s = v.replace(" ", "").replace(",", "")
            if re.fullmatch(r"[-+−]?\d[\d.]*%?|[-\u2212]?\d[\d.]*[eE][-+]?\d+", s):
                num += 1
        flags.append(num / len(vals) >= 0.7)
    return flags


def _col_widths(rows: List[List[str]], total_cm: float) -> List[float]:
    """按内容宽度估算各列宽度（合计等于版心宽度，单列不小于 1.3 cm）。"""
    ncol = len(rows[0]) if rows else 0
    raw: List[float] = []
    for j in range(ncol):
        longest = 1.0
        for r in rows:
            if j < len(r):
                longest = max(longest, _text_units(r[j]))
        raw.append(max(longest, 2.0) ** 0.8)
    if not raw:
        return []
    total = sum(raw)
    widths = [max(1.3, total_cm * x / total) for x in raw]
    for _ in range(3):
        s = sum(widths)
        if abs(s - total_cm) < 0.01:
            break
        overflow = [w for w in widths if w > 1.3]
        fixed = sum(1.3 for w in widths if w <= 1.3)
        rest = total_cm - fixed
        pool = sum(w for w in widths if w > 1.3)
        widths = [w if w <= 1.3 else max(1.3, rest * w / pool) for w in widths]
    s = sum(widths)
    return [w * total_cm / s for w in widths]


def _figure_width_cm(path: str) -> float:
    """按图片像素/DPI 计算显示宽度：不超过版心、不放大、不超页高。"""
    w_cm = h_cm = 0.0
    try:
        from PIL import Image  # noqa: PLC0415 - 可选依赖，缺失时退化为默认宽度
        with Image.open(path) as im:
            px_w, px_h = im.size
            dpi = im.info.get("dpi", (96.0, 96.0))
        dpi_x = float(dpi[0] or 96.0)
        if dpi_x < 50:
            dpi_x = 96.0
        w_cm = px_w / dpi_x * 2.54
        h_cm = px_h / dpi_x * 2.54
    except Exception:  # noqa: BLE001
        return TEXT_WIDTH_CM
    if w_cm <= 0:
        return TEXT_WIDTH_CM
    scale = min(1.0, TEXT_WIDTH_CM / w_cm, MAX_FIG_H_CM / max(h_cm, 0.01))
    return round(w_cm * scale, 2)


def _caption_text(text: str) -> str:
    """题注一律纯文本化：去掉行内代码反引号与加粗记号。"""
    return text.replace(_BT, "").replace("**", "").strip()


def _render_table(doc, rows: List[List[str]], caption: str, state):
    """渲染三线表 + 表题（表题居中于表上）。"""
    ncol = len(rows[0])
    nrow = len(rows)
    size = SIZE_TABLE if ncol <= 7 else SIZE_TABLE_NARROW

    cap_par = doc.add_paragraph()
    _set_para_box(cap_par, align=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=1.0, before=8, after=3,
                  keep_next=True)
    _set_no_indent(cap_par)
    _add_run(cap_par, _caption_text(caption), SIZE_CAPTION, bold=True, ea=FONT_SONG)

    widths = _col_widths(rows, TEXT_WIDTH_CM)
    numeric = _numeric_cols(rows)
    table = doc.add_table(rows=nrow, cols=ncol)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _table_borders(table)

    for j, w in enumerate(widths):
        for i in range(nrow):
            table.cell(i, j).width = Cm(w)

    for j in range(ncol):
        cell = table.cell(0, j)
        cell.text = ""
        par = cell.paragraphs[0]
        _set_para_box(par, align=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=1.0, before=2, after=2)
        _set_no_indent(par)
        _add_rich_text(par, rows[0][j], size, bold_all=True)
        _shade_cell(cell)
        _cell_borders(cell, bottom_sz=TABLE_INNER_SZ)
        try:
            from docx.enum.table import WD_ALIGN_VERTICAL
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        except Exception:  # noqa: BLE001
            pass

    for i in range(1, nrow):
        for j in range(ncol):
            cell = table.cell(i, j)
            cell.text = ""
            par = cell.paragraphs[0]
            align = WD_ALIGN_PARAGRAPH.RIGHT if numeric[j] else WD_ALIGN_PARAGRAPH.LEFT
            _set_para_box(par, align=align, line_spacing=1.0, before=1, after=1)
            _set_no_indent(par)
            _add_rich_text(par, rows[i][j], size)

    _row_repeat_header(table.rows[0])
    state.tables += 1

    sp = doc.add_paragraph()
    _set_para_box(sp, align=WD_ALIGN_PARAGRAPH.LEFT, line_spacing=1.0, before=0, after=6)
    _set_no_indent(sp)


def _render_figure(doc, path: str, alt: str, caption: str, state):
    """渲染图片（居中、宽 ≤ 15 cm）+ 图题（居中于图下）。"""
    p = doc.add_paragraph()
    _set_para_box(p, align=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=1.0, before=8, after=2,
                  keep_next=True)
    _set_no_indent(p)
    if os.path.exists(path):
        try:
            p.add_run().add_picture(path, width=Cm(_figure_width_cm(path)))
            state.figures += 1
        except Exception as exc:  # noqa: BLE001
            state.failures.append("图片插入失败：%s（%s）" % (path, exc))
            _add_run(p, "[图片插入失败] " + os.path.basename(path), SIZE_NOTE)
    else:
        state.failures.append("图片文件缺失：%s" % path)
        _add_run(p, "[图片缺失] " + os.path.basename(path), SIZE_NOTE)
    cap_par = doc.add_paragraph()
    _set_para_box(cap_par, align=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=1.0, before=2, after=10,
                  keep_next=False)
    _set_no_indent(cap_par)
    _add_run(cap_par, _caption_text(caption), SIZE_CAPTION, bold=True, ea=FONT_SONG)


class _RenderState:
    """渲染过程中的计数与失败记录。"""

    def __init__(self):
        self.chapter_label = "0"
        self.fig_no = 0
        self.tab_no = 0
        self.figures = 0
        self.tables = 0
        self.fig_numbers: List[str] = []
        self.tab_numbers: List[str] = []
        self.captions_from_md = 0
        self.captions_auto = 0
        self.failures: List[str] = []
        self.headings = {1: 0, 2: 0, 3: 0, 4: 0}
        self.notes = 0


def _heading_level(block: Block) -> int:
    """Markdown 标题层级 → 论文层级（1 章 / 2 二级 / 3 三级 / 4 四级）。"""
    lvl = block.level
    if lvl <= 3:
        return 2
    if lvl == 4:
        return 3
    return 4


def _render_body(doc, blocks: Sequence[Block], state: _RenderState,
                 header_text: Optional[str] = None, footer_total: bool = True):
    """渲染正文：章、二级/三级/四级标题、段落、列表、表格、图片、代码、公式。"""
    first_chapter = True
    ord_counter = 0
    prev_kind = ""
    for b in blocks:
        ch = _is_chapter_block(b)
        if ch:
            disp, label = _chapter_display(ch)
            section = doc.add_section(WD_SECTION.NEW_PAGE)
            _setup_section_own(section, header_text=(header_text or disp), page_number=True,
                               start_page=(1 if first_chapter else None), footer_total=footer_total)
            first_chapter = False
            state.chapter_label = label
            state.fig_no = 0
            state.tab_no = 0
            p = doc.add_paragraph(style="Heading 1")
            _set_para_box(p, align=WD_ALIGN_PARAGRAPH.CENTER, line_spacing=1.5, before=6, after=18)
            _set_no_indent(p)
            _add_run(p, disp, SIZE_CH, bold=False, ea=FONT_HEI)
            state.headings[1] += 1
            prev_kind = b.kind
            continue

        if b.kind in ("h2", "h3", "h4", "h5", "h6"):
            lvl = _heading_level(b)
            style = "Heading %d" % lvl
            p = doc.add_paragraph(style=style)
            _set_para_box(p, align=(WD_ALIGN_PARAGRAPH.CENTER if lvl == 2 and b.kind == "h2"
                                    else WD_ALIGN_PARAGRAPH.LEFT),
                          line_spacing=1.5, before=(16 if lvl == 2 else (12 if lvl == 3 else 10)),
                          after=(10 if lvl == 2 else (8 if lvl == 3 else 6)))
            _set_no_indent(p)
            text = b.text.strip()
            _add_rich_text(p, text, _HEAD_SIZE[lvl], ea=(FONT_HEI if lvl <= 3 else FONT_SONG),
                           bold_all=(lvl == 4))
            state.headings[lvl] += 1
            prev_kind = b.kind
            continue

        if b.kind == "table":
            state.tab_no += 1
            num = "表 " + (b.number or "%s-%d" % (state.chapter_label, state.tab_no))
            state.tab_numbers.append(num[2:])
            text = b.caption.strip()
            caption = num + ("　" + text if text else "")
            if b.caption_src == "md":
                state.captions_from_md += 1
            else:
                state.captions_auto += 1
            _render_table(doc, b.rows, caption, state)
            if b.caption_note:
                _render_note(doc, b.caption_note)
            prev_kind = b.kind
            continue

        if b.kind == "figure":
            state.fig_no += 1
            num = "图 " + (b.number or "%s-%d" % (state.chapter_label, state.fig_no))
            state.fig_numbers.append(num[2:])
            alt = b.alt.strip() or os.path.splitext(os.path.basename(b.path))[0]
            if b.caption_src == "md" and alt:
                caption = alt            # alt 本身已是「图 11-1 xxx」，不再加前缀
                state.captions_from_md += 1
            else:
                caption = num + ("　" + alt if alt else "")
                state.captions_auto += 1
            _render_figure(doc, b.path, alt, caption, state)
            prev_kind = b.kind
            continue

        if b.kind == "code":
            _render_code(doc, b.text)
            prev_kind = b.kind
            continue

        if b.kind == "math":
            _render_math(doc, b.text)
            prev_kind = b.kind
            continue

        if b.kind == "quote":
            _render_note(doc, b.text)
            state.notes += 1
            prev_kind = b.kind
            continue

        if b.kind in ("bullet", "ordered"):
            if b.kind == "ordered":
                ord_counter = ord_counter + 1 if prev_kind == "ordered" else 1
                marker = "%d. " % ord_counter
            else:
                marker = "• "
                ord_counter = 0
            _render_list_item(doc, b.text, marker, level=max(0, min(2, b.level)))
            prev_kind = b.kind
            continue

        if b.kind == "hr":
            prev_kind = b.kind
            continue

        # ---- 普通段落：甄别 Markdown 自带的图注/斜体说明行，避免与自动题注重复
        text = b.text.strip()
        if not text:
            prev_kind = b.kind
            continue
        if text.startswith("*") and text.endswith("*") and not text.startswith("**") and len(text) > 2:
            _render_note(doc, text)
            state.notes += 1
            prev_kind = b.kind
            continue
        cap = _match_caption(text)
        if cap:
            note = re.sub(r"(图|表)\s*[0-9A-Za-z]+\s*[-–—]\s*\d+\s*[　 ]*[:：]?", "", text)
            note = note.strip().strip("*").strip()
            if note:
                _render_note(doc, note)
                state.notes += 1
            prev_kind = b.kind
            continue
        _render_body_par(doc, text)
        prev_kind = b.kind


def _number_gaps(numbers: Sequence[str]) -> List[dict]:
    """检查「章-序号」编号是否每章从 1 连续递增，返回异常分组。"""
    groups: Dict[str, List[int]] = {}
    for n in numbers:
        if "-" not in n:
            continue
        ch, k = n.rsplit("-", 1)
        groups.setdefault(ch, []).append(int(k))
    bad = []
    for ch, ks in groups.items():
        if ks != list(range(1, len(ks) + 1)):
            bad.append({"chapter": ch, "seq": ks})
    return bad


def inspect_docx(docx_path: str) -> dict:
    """重新打开 docx 复核：段落/表格/图片/节数、图表题注数与编号连续性。"""
    doc = Document(docx_path)
    texts = [p.text for p in doc.paragraphs]
    fig_caps = [t.strip() for t in texts if re.match(r"^图\s*[0-9A-Za-z]+-\d+", t.strip())]
    tab_caps = [t.strip() for t in texts if re.match(r"^表\s*[0-9A-Za-z]+-\d+", t.strip())]
    fig_nums = [re.match(r"^图\s*([0-9A-Za-z]+-\d+)", t).group(1) for t in fig_caps]
    tab_nums = [re.match(r"^表\s*([0-9A-Za-z]+-\d+)", t).group(1) for t in tab_caps]
    headers = []
    for sec in doc.sections:
        try:
            headers.append(" ".join(p.text for p in sec.header.paragraphs).strip())
        except Exception:  # noqa: BLE001
            headers.append("")
    return {
        "docx": os.path.abspath(docx_path),
        "paragraphs": len(doc.paragraphs),
        "tables": len(doc.tables),
        "images": len(doc.inline_shapes),
        "sections": len(doc.sections),
        "figure_captions": len(fig_caps),
        "table_captions": len(tab_caps),
        "figure_numbers": fig_nums,
        "table_numbers": tab_nums,
        "figure_numbering_gaps": _number_gaps(fig_nums),
        "table_numbering_gaps": _number_gaps(tab_nums),
        "headers": headers,
    }


def build_thesis_docx(md_path: str, docx_path: str, title: Optional[str] = None,
                      subtitle: Optional[str] = None, date: Optional[str] = None,
                      abstract: Optional[str] = None, keywords: Optional[str] = None,
                      page_number: bool = True, subtitle_lines: Optional[Sequence[str]] = None,
                      header_text: Optional[str] = None, footer_total: bool = True,
                      show_scope: bool = False) -> dict:
    """把 Markdown 总报告渲染为学位论文式 docx，返回渲染统计与自检结果。"""
    parsed = parse_markdown(md_path)
    meta = _parse_meta(parsed["meta"])
    cover_title = title or parsed["title"]
    cover_sub_lines: List[str] = []
    if subtitle_lines:
        cover_sub_lines = [s for s in subtitle_lines if s and s.strip()]
    elif subtitle:
        cover_sub_lines = [subtitle]
    else:
        for key in ("数据", "代码"):
            if meta.get(key):
                cover_sub_lines.append("%s：%s" % (key, meta[key]))
        if not cover_sub_lines:
            cover_sub_lines = ["NILM 算法开发与数据分析"]
    date_text = date or _fmt_date(meta.get("生成时间"))
    abstract_text = abstract or THE_ABSTRACT
    keywords_text = keywords or THE_KEYWORDS
    abstract_en = THE_ABSTRACT_EN
    keywords_en = THE_KEYWORDS_EN
    scope = meta.get("报告范围", "") if show_scope else ""
    cover_header = header_text if header_text is not None else THE_HEADER

    label_map = _assign_numbers(parsed["blocks"])
    ref_rewrites = _rewrite_all_refs(parsed["blocks"], label_map)

    doc = Document()
    _init_styles(doc)
    state = _RenderState()

    # ---- 封面（无页眉页脚）
    sec0 = doc.sections[0]
    _setup_section_own(sec0)
    _build_cover(doc, cover_title, cover_sub_lines, date_text, scope)

    # ---- 摘要 + 目录（无页码）
    sec1 = doc.add_section(WD_SECTION.NEW_PAGE)
    _setup_section_own(sec1)
    _build_abstract(doc, abstract_text, keywords_text)
    doc.add_page_break()
    _build_abstract(doc, abstract_en, keywords_en, heading="Abstract", kw_label="Keywords: ")

    toc_entries: List[Tuple[int, str]] = []
    for b in parsed["blocks"]:
        ch = _is_chapter_block(b)
        if ch:
            toc_entries.append((1, _chapter_display(ch)[0]))
        elif b.kind in ("h2", "h3") and b.text.strip():
            toc_entries.append((2, b.text.strip()))
    doc.add_page_break()
    _build_toc(doc, toc_entries)

    # ---- 正文
    _render_body(doc, parsed["blocks"], state, header_text=cover_header,
                 footer_total=footer_total)

    os.makedirs(os.path.dirname(os.path.abspath(docx_path)), exist_ok=True)
    doc.save(docx_path)

    stats = {
        "md": parsed["md_path"],
        "docx": os.path.abspath(docx_path),
        "title": cover_title,
        "subtitle": cover_sub_lines,
        "date": date_text,
        "md_lines": parsed["n_lines"],
        "md_images": parsed["n_images"],
        "md_tables": parsed["n_tables"],
        "abstract_chars": len(abstract_text.replace("\n", "")),
        "abstract_en_chars": len(abstract_en.replace("\n", "")),
        "keywords": keywords_text,
        "sections": len(doc.sections),
        "paragraphs": len(doc.paragraphs),
        "tables": len(doc.tables),
        "images": len(doc.inline_shapes),
        "figures_rendered": state.figures,
        "tables_rendered": state.tables,
        "figure_numbers": state.fig_numbers,
        "table_numbers": state.tab_numbers,
        "figure_numbering_gaps": _number_gaps(state.fig_numbers),
        "table_numbering_gaps": _number_gaps(state.tab_numbers),
        "captions_from_md": state.captions_from_md,
        "captions_auto": state.captions_auto,
        "table_label_map": label_map,
        "ref_rewrites": ref_rewrites,
        "toc_entries": len(toc_entries),
        "headings": state.headings,
        "notes": state.notes,
        "failures": parsed["failures"] + state.failures,
    }
    stats["inspect"] = inspect_docx(docx_path)
    stats["ok"] = bool(
        stats["figures_rendered"] == parsed["n_images"]
        and stats["tables_rendered"] == parsed["n_tables"]
        and not stats["figure_numbering_gaps"]
        and not stats["table_numbering_gaps"]
        and not stats["failures"]
    )
    return stats
