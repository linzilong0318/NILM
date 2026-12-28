# -*- coding: utf-8 -*-
"""Markdown → Word（python-docx 实现，够用即可）。

支持：标题(#~####)、段落、无序/有序列表、表格（GFM 管道表）、代码块、图片 ![](path)、
粗体 **x**、行内代码 `x`、分页符 <!-- pagebreak -->。
不追求 100% CommonMark 兼容，只保证技术报告排版整洁。
"""
from __future__ import annotations

import os
import re
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn


CJK_FONT = "微软雅黑"
LATIN_FONT = "Times New Roman"


def _set_run_font(run, size=10.5, bold=False, color=None, mono=False):
    run.font.size = Pt(size)
    run.font.bold = bold
    font_name = "Consolas" if mono else LATIN_FONT
    run.font.name = font_name
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), font_name)
    rfonts.set(qn("w:hAnsi"), font_name)
    rfonts.set(qn("w:eastAsia"), CJK_FONT)
    if color:
        run.font.color.rgb = RGBColor(*color)


def _add_rich_text(par, text, size=10.5, mono_all=False):
    """处理 **粗体** 与 `代码` 的简易富文本。"""
    tokens = re.split(r"(\*\*.+?\*\*|`[^`]+`)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**") and len(tok) > 4:
            r = par.add_run(tok[2:-2])
            _set_run_font(r, size=size, bold=True, mono=mono_all)
        elif tok.startswith("`") and tok.endswith("`") and len(tok) > 2:
            r = par.add_run(tok[1:-1])
            _set_run_font(r, size=size - 0.5, mono=True)
        else:
            r = par.add_run(tok)
            _set_run_font(r, size=size, mono=mono_all)


def _shade(cell, hex_color="F2F2F2"):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = tcPr.makeelement(qn("w:shd"), {qn("w:val"): "clear", qn("w:color"): "auto", qn("w:fill"): hex_color})
    tcPr.append(shd)


def convert(md_path: str, docx_path: str, title: str | None = None):
    with open(md_path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    doc = Document()
    # 页面与默认样式
    sec = doc.sections[0]
    sec.left_margin = Cm(2.2)
    sec.right_margin = Cm(2.2)
    sec.top_margin = Cm(2.0)
    sec.bottom_margin = Cm(2.0)
    style = doc.styles["Normal"]
    style.font.name = LATIN_FONT
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), CJK_FONT)

    if title:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(title)
        _set_run_font(r, size=18, bold=True)

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        s = line.rstrip()

        # 分页
        if s.strip() == "<!-- pagebreak -->":
            doc.add_page_break()
            i += 1
            continue

        # 代码块
        if s.startswith("```"):
            i += 1
            buf = []
            while i < n and not lines[i].startswith("```"):
                buf.append(lines[i])
                i += 1
            i += 1
            if buf:
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Cm(0.4)
                p.paragraph_format.space_after = Pt(4)
                r = p.add_run("\n".join(buf))
                _set_run_font(r, size=8.5, mono=True)
            continue

        # 标题
        m = re.match(r"^(#{1,4})\s+(.*)$", s)
        if m:
            level = len(m.group(1))
            text = m.group(2).strip()
            size = {1: 16, 2: 13.5, 3: 12, 4: 11}[level]
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(10 if level <= 2 else 6)
            p.paragraph_format.space_after = Pt(4)
            r = p.add_run(text)
            _set_run_font(r, size=size, bold=True)
            i += 1
            continue

        # 表格（GFM）
        if s.strip().startswith("|") and i + 1 < n and re.match(r"^\|\s*[-:]+", lines[i + 1].strip()):
            header = [c.strip() for c in s.strip().strip("|").split("|")]
            i += 2
            rows = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            ncol = max([len(header)] + [len(r) for r in rows]) if rows else len(header)
            t = doc.add_table(rows=1, cols=ncol)
            t.style = "Table Grid"
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for j in range(ncol):
                cell = t.rows[0].cells[j]
                cell.text = ""
                par = cell.paragraphs[0]
                _add_rich_text(par, header[j] if j < len(header) else "", size=9)
                for run in par.runs:
                    run.font.bold = True
                _shade(cell)
            for row in rows:
                cells = t.add_row().cells
                for j in range(ncol):
                    cells[j].text = ""
                    _add_rich_text(cells[j].paragraphs[0], row[j] if j < len(row) else "", size=9)
            doc.add_paragraph()
            continue

        # 图片
        m = re.match(r"^!\[[^\]]*\]\(([^)]+)\)\s*$", s.strip())
        if m:
            path = m.group(1).strip()
            if not os.path.isabs(path):
                path = os.path.join(os.path.dirname(os.path.abspath(md_path)), path)
            if os.path.exists(path):
                try:
                    doc.add_picture(path, width=Cm(15.5))
                    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                except Exception:  # noqa: BLE001
                    pass
            i += 1
            continue

        # 列表
        m = re.match(r"^(\s*)[-*+]\s+(.*)$", s)
        if m:
            depth = len(m.group(1)) // 2
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.left_indent = Cm(0.6 + 0.5 * depth)
            p.paragraph_format.space_after = Pt(1)
            _add_rich_text(p, m.group(2))
            i += 1
            continue
        m = re.match(r"^(\s*)\d+[.)]\s+(.*)$", s)
        if m:
            p = doc.add_paragraph(style="List Number")
            p.paragraph_format.left_indent = Cm(0.6)
            p.paragraph_format.space_after = Pt(1)
            _add_rich_text(p, m.group(2))
            i += 1
            continue

        # 引用
        if s.strip().startswith(">"):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.5)
            _add_rich_text(p, s.strip().lstrip(">").strip(), size=10)
            for r in p.runs:
                r.font.color.rgb = RGBColor(0x55, 0x55, 0x55)
            i += 1
            continue

        # 空行
        if not s.strip():
            i += 1
            continue

        # 普通段落
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.first_line_indent = Cm(0)
        _add_rich_text(p, s)
        i += 1

    os.makedirs(os.path.dirname(docx_path), exist_ok=True)
    doc.save(docx_path)
    return docx_path
