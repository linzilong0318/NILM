# -*- coding: utf-8 -*-
"""S29 · 把合并总报告 Markdown 排版为「学位论文式」Word 文档。

输入：reports/报告_NILM嘉兴数据分析.md（只读）
输出：默认 reports/报告_NILM嘉兴数据分析_学位论文格式.docx（新文件，不覆盖原 docx）
用法：
    python scripts/s29_thesis_docx.py
    python scripts/s29_thesis_docx.py --docx _scratch/thesis_preview.docx      # 预览版
    python scripts/s29_thesis_docx.py --md reports/报告_NILM嘉兴数据分析.md \
        --docx _scratch/thesis_preview.docx --title "非侵入式负荷监测算法研究报告"
    python scripts/s29_thesis_docx.py --json _scratch/thesis_stats.json --strict

安全约束：拒绝把输出写到 .md 上，也拒绝覆盖 reports/报告_NILM嘉兴数据分析.docx（原交付物）；
reports/ 下只允许写「报告_NILM嘉兴数据分析_学位论文格式.docx」这一个新文件。

自检输出：段落数 / 表格数 / 图片数 / 节数、图题与表题编号是否连续、图表是否全部落入文档。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C  # noqa: E402
from nilm_jx.utils.thesis_docx import (  # noqa: E402
    THE_HEADER,
    build_thesis_docx,
    inspect_docx,
)

DEFAULT_MD = os.path.join(C.REPORT_ROOT, "报告_NILM嘉兴数据分析.md")
DEFAULT_DOCX = os.path.join(C.REPORT_ROOT, "报告_NILM嘉兴数据分析_学位论文格式.docx")
PROTECTED_DOCX = os.path.join(C.REPORT_ROOT, "报告_NILM嘉兴数据分析.docx")

# 封面素材（Lead 指定，写死在此，避免依赖 Markdown 元信息变动）
DEFAULT_TITLE = "非侵入式负荷监测（NILM）算法研究与工程实现"
DEFAULT_SUBTITLE_LINES = [
    "基于嘉兴现场实测数据的单/多负载识别、启停事件检测与电量分解",
    "数据集：嘉兴 NILM 现场采集（2026-11-26 ~ 2026-11-27，6 场会话 / 88 个文件 / 201 分钟）",
    "代码与环境：Python 3 + NumPy/PyTorch(CPU)，全部脚本在 Code/Python/algo_JiaXingData/scripts（s00~s30）",
]
DEFAULT_DATE = "2026 年 12 月"


def _flush(msg):
    print(msg)
    sys.stdout.flush()


def main(argv=None):
    ap = argparse.ArgumentParser(description="学位论文式 docx 排版（Markdown → Word）")
    ap.add_argument("--md", default=DEFAULT_MD, help="输入 Markdown（默认 reports/报告_NILM嘉兴数据分析.md）")
    ap.add_argument("--docx", default=DEFAULT_DOCX, help="输出 docx（默认 _scratch/thesis_preview.docx）")
    ap.add_argument("--title", default=DEFAULT_TITLE, help="封面标题（默认 Lead 指定题名）")
    ap.add_argument("--subtitle", default=None, help="封面单行副标题（覆盖默认三行副标题）")
    ap.add_argument("--date", default=DEFAULT_DATE, help="封面日期（默认 2026 年 12 月）")
    ap.add_argument("--header", default=THE_HEADER, help="正文页眉题名（默认 Lead 指定题名）")
    ap.add_argument("--show-scope", action="store_true", help="封面额外显示 Markdown 里的「报告范围」一行")
    ap.add_argument("--no-page-number", action="store_true", help="页脚不显示「第 X 页 共 Y 页」")
    ap.add_argument("--no-footer-total", action="store_true", help="页脚只写「第 X 页」，不写「共 Y 页」")
    ap.add_argument("--json", default=None, help="把统计结果另存为 JSON")
    ap.add_argument("--strict", action="store_true", help="任一项自检不通过则退出码为 1")
    args = ap.parse_args(argv)

    md = os.path.abspath(args.md)
    docx = os.path.abspath(args.docx)
    if not os.path.exists(md):
        raise SystemExit("输入 Markdown 不存在：%s" % md)
    if docx.lower().endswith((".md", ".markdown")):
        raise SystemExit("拒绝把 docx 写到 Markdown 文件上：%s" % docx)
    if docx == os.path.abspath(PROTECTED_DOCX):
        raise SystemExit("拒绝覆盖原交付物（请换文件名）：%s" % docx)

    _flush("[s29] 输入 Markdown：%s" % md)
    _flush("[s29] 输出 docx    ：%s" % docx)
    stats = build_thesis_docx(md, docx, title=args.title, subtitle=args.subtitle,
                              date=args.date, page_number=not args.no_page_number,
                              subtitle_lines=(None if args.subtitle else DEFAULT_SUBTITLE_LINES),
                              header_text=args.header, footer_total=not args.no_footer_total,
                              show_scope=args.show_scope)
    insp = stats["inspect"]

    _flush("")
    _flush("================ 自检报告 ================")
    _flush("md 行数        : %d" % stats["md_lines"])
    _flush("封面标题        : %s" % stats["title"])
    _flush("封面副标题      : %s" % " / ".join(stats["subtitle"]))
    _flush("封面日期        : %s" % stats["date"])
    _flush("摘要字数        : 中文 %d 字 / 英文 %d 字符"
           % (stats["abstract_chars"], stats["abstract_en_chars"]))
    _flush("节数            : %d" % stats["sections"])
    _flush("段落数          : %d" % stats["paragraphs"])
    _flush("表格数          : %d（md 中 %d 张，已渲染 %d 张）"
           % (stats["tables"], stats["md_tables"], stats["tables_rendered"]))
    _flush("图片数          : %d（md 中 %d 张，已渲染 %d 张）"
           % (stats["images"], stats["md_images"], stats["figures_rendered"]))
    _flush("图题/表题       : %d / %d（题注取自 md %d 条，自动编号 %d 条）"
           % (insp["figure_captions"], insp["table_captions"],
              stats["captions_from_md"], stats["captions_auto"]))
    _flush("表号重映射      : %d 条（md 原编号 → 新编号），正文引用改写 %d 处"
           % (len(stats["table_label_map"]), stats["ref_rewrites"]))
    _flush("标题层级        : 章 %d / 二级 %d / 三级 %d / 四级 %d"
           % (stats["headings"][1], stats["headings"][2], stats["headings"][3], stats["headings"][4]))
    _flush("目录条目        : %d" % stats["toc_entries"])
    _flush("注释段          : %d" % stats["notes"])

    fg = stats["figure_numbering_gaps"]
    tg = stats["table_numbering_gaps"]
    _flush("图编号连续性    : %s" % ("连续（每章 1..K）" if not fg else "异常 → %s" % fg))
    _flush("表编号连续性    : %s" % ("连续（每章 1..K）" if not tg else "异常 → %s" % tg))
    _flush("图编号样例      : %s ... %s" % (", ".join(stats["figure_numbers"][:4]),
                                            ", ".join(stats["figure_numbers"][-3:])))
    _flush("表编号样例      : %s ... %s" % (", ".join(stats["table_numbers"][:4]),
                                            ", ".join(stats["table_numbers"][-3:])))
    _flush("页眉（按节）    : %s" % " | ".join(dict.fromkeys(h for h in insp["headers"] if h))[:160])
    if stats["failures"]:
        _flush("失败项          : %d 条" % len(stats["failures"]))
        for f in stats["failures"][:20]:
            _flush("  - %s" % f)
    else:
        _flush("失败项          : 0")
    _flush("整体自检        : %s" % ("通过" if stats["ok"] else "未通过"))
    _flush("==========================================")

    if args.json:
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(stats, fh, ensure_ascii=False, indent=2)
        _flush("[s29] 统计已写入：%s" % args.json)

    if args.strict and not stats["ok"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
