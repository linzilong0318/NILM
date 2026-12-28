from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C
from nilm_jx.utils import plot as P

FIG = os.path.join(C.FIG_ROOT, "t7")
GREEN = (46, 125, 50)
LGREEN = (129, 199, 132)
YELLOW = (255, 213, 79)
RED = (229, 115, 115)
GREY = (158, 158, 158)


def font(sz):
    return P.get_font(sz)


def text_c(d, xy, s, sz=12, fill=(20, 20, 20), anchor="mm"):
    d.text(xy, s, font=font(sz), fill=fill, anchor=anchor)


def wrap_words(s, max_chars):
    out, cur = [], ""
    for ch in s:
        cur += ch
        if len(cur) >= max_chars:
            out.append(cur)
            cur = ""
    if cur:
        out.append(cur)
    return out


def matrix_fig(path, row_labels, col_labels, cells, title, cell_w=300, cell_h=104, left=232, top=96, bottom=52):
    W = left + cell_w * len(col_labels) + 24
    H = top + cell_h * len(row_labels) + bottom
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    text_c(d, (W // 2, 34), title, 20, (10, 10, 10))
    for j, cl in enumerate(col_labels):
        text_c(d, (left + cell_w * j + cell_w // 2, top - 26), cl, 15, (10, 10, 10))
    for i, rl in enumerate(row_labels):
        text_c(d, (left - 14, top + cell_h * i + cell_h // 2), rl, 14, (10, 10, 10), anchor="rm")
    for i in range(len(row_labels)):
        for j in range(len(col_labels)):
            x0 = left + cell_w * j
            y0 = top + cell_h * i
            mark, metric, color = cells[i][j]
            d.rectangle([x0 + 2, y0 + 2, x0 + cell_w - 2, y0 + cell_h - 2], fill=color, outline=(255, 255, 255))
            text_c(d, (x0 + cell_w // 2, y0 + 26), mark, 20, (255, 255, 255) if color in (GREEN, RED) else (30, 30, 30))
            for k, line in enumerate(wrap_words(metric, 17)[:3]):
                text_c(d, (x0 + cell_w // 2, y0 + 56 + k * 20), line, 12, (255, 255, 255) if color in (GREEN, RED) else (30, 30, 30))
    d.text((16, H - 30), "● 可做主验证   ◐ 只能弱监督/部分验证   ○ 不可验证", font=font(13), fill=(60, 60, 60))
    P.save(img, path)
    print("   ->", os.path.basename(path))


def hbars(path, items, title, xlabel, xmax=None, w=1000, row_h=46, left=300):
    n = len(items)
    H = 96 + row_h * n + 40
    img = Image.new("RGB", (w, H), "white")
    d = ImageDraw.Draw(img)
    text_c(d, (w // 2, 30), title, 18, (10, 10, 10))
    ax_x0, ax_x1 = left, w - 150
    vals = [v for _, v, _ in items]
    vmax = xmax or max(vals) * 1.02
    for i, (lab, v, color) in enumerate(items):
        y = 78 + row_h * i
        text_c(d, (left - 12, y + row_h // 2 - 8), lab, 13, (20, 20, 20), anchor="rm")
        x1 = ax_x0 + (ax_x1 - ax_x0) * v / vmax
        d.rectangle([ax_x0, y + 6, max(x1, ax_x0 + 1), y + row_h - 16], fill=color)
        d.text((min(x1 + 8, ax_x1 + 4), y + 8), "%.4f" % v, font=font(13), fill=(20, 20, 20))
    base_y = 78 + row_h * n
    d.line([ax_x0, base_y, ax_x1, base_y], fill=(90, 90, 90), width=2)
    for t in np.linspace(0, vmax, 6):
        x = ax_x0 + (ax_x1 - ax_x0) * t / vmax
        d.line([x, base_y, x, base_y + 5], fill=(90, 90, 90), width=1)
        text_c(d, (x, base_y + 18), "%.2f" % t, 11, (60, 60, 60))
    text_c(d, ((ax_x0 + ax_x1) // 2, base_y + 38), xlabel, 13, (40, 40, 40))
    P.save(img, path)
    print("   ->", os.path.basename(path))


def grouped_bars(path, groups, series, title, ylabel, w=1060, h=560, colors=((66, 133, 244), (234, 67, 53)), ylim=None):
    n = len(groups)
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    text_c(d, (w // 2, 28), title, 18, (10, 10, 10))
    top, bot = 76, h - 96
    left, right = 120, w - 40
    vmax = ylim or max(max(s["values"]) for s in series) * 1.15
    for i in range(n):
        gw = (right - left) / n
        gx = left + gw * i
        for k, s in enumerate(series):
            bw = gw * 0.34
            x0 = gx + gw * 0.5 - bw - 3 + k * (bw + 6)
            v = s["values"][i]
            y0 = bot - (bot - top) * v / vmax
            d.rectangle([x0, y0, x0 + bw, bot], fill=colors[k % len(colors)])
            d.text((x0 + bw / 2, y0 - 18), ("%.3f" if vmax < 3 else "%.0f") % v, font=font(12), fill=(20, 20, 20), anchor="mm")
        for k, line in enumerate(wrap_words(groups[i], 7)[:2]):
            text_c(d, (gx + gw / 2, bot + 18 + k * 16), line, 11, (40, 40, 40))
    d.line([left, bot, right, bot], fill=(90, 90, 90), width=2)
    for t in np.linspace(0, vmax, 6):
        y = bot - (bot - top) * t / vmax
        d.line([left, y, left - 5, y], fill=(90, 90, 90))
        text_c(d, (left - 12, y), ("%.0f" if vmax >= 3 else "%.2f") % t, 11, (60, 60, 60), anchor="rm")
    text_c(d, (34, (top + bot) // 2), ylabel, 13, (40, 40, 40), anchor="lm")
    lx = left + 10
    for k, s in enumerate(series):
        d.rectangle([lx, h - 34, lx + 14, h - 22], fill=colors[k % len(colors)])
        d.text((lx + 20, h - 36), s["name"], font=font(12), fill=(30, 30, 30))
        lx += 34 + 8 * len(s["name"])
    P.save(img, path)
    print("   ->", os.path.basename(path))




def split_diagram(path):
    W, H = 1180, 660
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    text_c(d, (W // 2, 30), "四类任务的训练 / 验证 / 测试划分（示意）", 20, (10, 10, 10))
    panels = [
        ("① 稳态识别·P2 主口径：2133 窗 / 121 片段 → 5 折轮转", [
            ("折1", 0.8), ("折2", 0.8), ("折3", 0.8), ("折4", 0.8), ("折5", 0.8)],
            "每折：约 1706 训练（4 折）+ 427 测试（1 折）；同片段不跨折"),
        ("② §11.5 训练曲线：每类留一组片段 → 1507 / 626", [
            ("训练 1507", 0.706), ("验证 626", 0.294)],
            "21 类在验证集都出现；10 个单片段类按时间 8:2 切"),
        ("③ 事件窗识别：22 类 213 窗 → 分层随机 5 折（约 170/43）", [
            ("训练 170", 0.8), ("测试 43", 0.2)],
            "事件窗来自 113 多负载 + 461 单负载；可分类子集 213"),
        ("④ 分解 / 在线：时间序列顺序评估（不随机）", [
            ("单负载 25 段 → 负荷库/先验", 0.34), ("PM_1127_A 逐秒", 0.33), ("PM_1127_B 逐秒", 0.33)],
            "在线：6 场会话逐秒流式，前 10% 预热，因果不用未来数据"),
    ]
    y = 74
    colors = [(66, 133, 244), (234, 67, 53), (251, 140, 0), (15, 157, 88), (142, 36, 170)]
    for title, blocks, note in panels:
        d.text((40, y), title, font=font(15), fill=(20, 20, 20))
        x0, x1 = 40, W - 40
        yb = y + 30
        total = sum(b[1] for b in blocks)
        cx = x0
        for k, (lab, ratio) in enumerate(blocks):
            wseg = (x1 - x0) * ratio / total
            d.rectangle([cx, yb, cx + wseg - 3, yb + 58], fill=colors[k % len(colors)], outline=(255, 255, 255))
            lines = wrap_words(lab, 12)[:2]
            for li, ln in enumerate(lines):
                text_c(d, (cx + wseg / 2, yb + 22 + li * 18), ln, 12, (255, 255, 255))
            cx += wseg
        d.text((40, yb + 66), note, font=font(12), fill=(70, 70, 70))
        y = yb + 106
    P.save(img, path)
    print("   ->", os.path.basename(path))

def main():
    sm = json.load(open(os.path.join(C.METRIC_ROOT, "sm_split.json"), encoding="utf-8"))
    rec, extra = sm["recognition"], sm["extra"]
    os.makedirs(FIG, exist_ok=True)

    split_diagram(os.path.join(FIG, "fig_split_diagram.png"))

    # 图 12-1 三轴矩阵（流程阶段 × 任务）
    rows = ["① 预处理·时基", "② 特征工程", "③ 特征选择", "④ 模型·识别", "⑤ 事件检测", "⑥ 电量分解", "⑦ 在线部署"]
    cols = ["单负载", "多负载"]
    cells = [
        [("◐", "片段自带起点，无跨文件时钟问题", YELLOW), ("●", "偏移 4.6~41.5 s，须校正", GREEN)],
        [("●", "单负载 990 窗 / 20 类，可分性 J=1.0", GREEN), ("●", "1143 窗 / 11 类，单→多迁移 0.729", GREEN)],
        [("●", "Fisher/MI 稳定 J=1.0；RFE 0.51", GREEN), ("●", "单/多 Top-30 重合 J=1.0", GREEN)],
        [("◐", "同片段 0.986（上限），跨片段仅 LED", YELLOW), ("●", "闭集 0.961 / 含未见类 0.628 / 闭集内 0.998", GREEN)],
        [("○", "无人工真值，仅 461 条弱监督过渡窗", RED), ("●", "P/R/F1=0.245/0.642/0.355，审计后 0.59", GREEN)],
        [("○", "单负载分解恒等，不可验证", RED), ("●", "MAE 97.0/250.6 W，R² 0.832/0.374", GREEN)],
        [("○", "片段 13~1875 s，无流式意义", RED), ("●", "F1 0.379，决策时延 5.0 s", GREEN)],
    ]
    matrix_fig(os.path.join(FIG, "fig_vm_matrix.png"), rows, cols, cells,
               "验证矩阵总览：流程阶段 × 场景（格内为可验证性与关键结果）")

    # 图 12-2 识别五口径横向条形
    items = [
        ("单负载内·同片段（上限）", rec["single_indomain"]["knn"]["acc_mean"], LGREEN),
        ("单负载内·留片段（LED 6 折）", extra["single_leave_segment"]["rows"]["LED照明"]["acc_mean"], LGREEN),
        ("多负载内·窗口组 5 折", rec["multi_window_cv"]["knn"]["acc_mean"], GREEN),
        ("多负载·留会话（闭集样本）", rec["multi_leave_session"]["knn"]["closed_set_acc"], GREEN),
        ("多负载·留会话（全样本）", rec["multi_leave_session"]["knn"]["acc_mean"], YELLOW),
        ("跨场景 单→多（kNN）", rec["cross"]["single_to_multi|knn"]["acc"], YELLOW),
        ("跨场景 单→多（RF）", rec["cross"]["single_to_multi|rf"]["acc"], YELLOW),
        ("跨场景 多→单（kNN）", rec["cross"]["multi_to_single|knn"]["acc"], RED),
    ]
    hbars(os.path.join(FIG, "fig_vm_recognition.png"), items,
          "kNN 在八种验证口径下的精度（同一批特征与模型，只换划分）", "accuracy（1.0 = 全对）", xmax=1.05)

    # 图 12-3 检测：单/多负载能算什么
    cal = sm["detection"]["multi_truth"]["caliber_A"]
    aud = sm["detection"]["multi_truth"]["audit"]
    items = [
        ("多负载·精确率 P（口径 A）", cal["precision"], LGREEN),
        ("多负载·召回率 R（口径 A）", cal["recall"], GREEN),
        ("多负载·F1（口径 A）", cal["f1"], GREEN),
        ("多负载·审计后精度（估计）", aud["precision_est_after_audit"], GREEN),
        ("多负载·分支级召回（可观测支路）", sm["detection"]["multi_truth"]["branch_level"]["recall"], GREEN),
        ("单负载·P/R/F1（无真值）", 0.0, RED),
    ]
    hbars(os.path.join(FIG, "fig_vm_detection.png"), items,
          "事件检测：多负载有真值可算 P/R/F1，单负载只能弱监督", "数值（0~1）", xmax=1.05)

    # 图 12-4 分解：A/B 两场逐秒 MAE 与 R²
    meths = ["A1_accum", "A2_share", "B_sparse", "C_nmf_prior", "C_nmf_rnd", "D_synth"]
    groups = meths
    mae = {"name": "PM_1127_A（较简单）", "values": [sm["disagg"]["per_session"]["PM_1127_A"][m]["mae"] for m in meths]}
    mae2 = {"name": "PM_1127_B（更复杂）", "values": [sm["disagg"]["per_session"]["PM_1127_B"][m]["mae"] for m in meths]}
    grouped_bars(os.path.join(FIG, "fig_vm_disagg.png"), groups, [mae, mae2],
                 "电量分解：逐秒 MAE（W），同一方法两场差可达 2.6 倍", "MAE (W)")

    # 图 12-5 三类任务 × 场景的“可验证性”一页图（含数据规模/真值/结果）
    rows2 = ["电器种类识别", "事件检测", "电量分解"]
    cells2 = [
        [("◐", "990 窗 / 20 类；同片段 0.986 上限", YELLOW), ("●", "1143 窗 / 11 类；闭集 0.961，含未见类 0.628", GREEN)],
        [("○", "0 条人工真值；461 条弱监督过渡窗", RED), ("●", "113 条严格对齐；P/R/F1 0.245/0.642/0.355", GREEN)],
        [("○", "单负载无并行支路，不可验证", RED), ("●", "2 场逐支路真值；MAE 97/251 W", GREEN)],
    ]
    matrix_fig(os.path.join(FIG, "fig_vm_tasks.png"), rows2, cols, cells2,
               "三类任务 × 场景：能不能验证、验证到什么程度", cell_h=132)

    with open(os.path.join(C.METRIC_ROOT, "vm_visuals.json"), "w", encoding="utf-8") as f:
        json.dump({"figures": ["fig_vm_matrix.png", "fig_vm_recognition.png", "fig_vm_detection.png",
                               "fig_vm_disagg.png", "fig_vm_tasks.png"]}, f, ensure_ascii=False, indent=1)
    print("[vm] done")


if __name__ == "__main__":
    sys.exit(main())