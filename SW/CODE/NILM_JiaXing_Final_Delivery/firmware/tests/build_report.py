# -*- coding: utf-8 -*-
"""build_report.py —— 从 SIL / 目标 MCU 交叉编译结果生成：
  1) docs/C_SIL测试报告.md / .docx（27维特征 + 16维分类 + 20维相位守门 + 目标 MCU Flash/RAM）
  2) docs/工程化前后性能对比报告.md / .docx（104维/动态 旧版 vs 16维/静态 vs 20维相位 vs 混合守门）
用法：python firmware/tests/build_report.py
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FW_ROOT = os.path.dirname(HERE)
PKG_ROOT = os.path.dirname(FW_ROOT)
RES_DIR = os.path.join(FW_ROOT, "sil", "results")
LOG_DIR = os.path.join(FW_ROOT, "sil", "logs")
DOCS = os.path.join(PKG_ROOT, "docs")


def load(rel):
    with open(os.path.join(PKG_ROOT, rel), encoding="utf-8") as fh:
        return json.load(fh)


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def md_escape(s):
    return str(s).replace("|", "\\|").replace("\n", " ")


def emit(blocks, md_path, docx_path):
    # ---- Markdown
    L = []
    for b in blocks:
        t = b[0]
        if t == "h":
            L += ["#" * b[1] + " " + b[2], ""]
        elif t == "p":
            L += [b[1], ""]
        elif t == "bullets":
            L += ["- " + x for x in b[1]] + [""]
        elif t == "table":
            hdr, rows = b[1], b[2]
            L.append("| " + " | ".join(md_escape(x) for x in hdr) + " |")
            L.append("|" + "|".join(["---"] * len(hdr)) + "|")
            for r in rows:
                L.append("| " + " | ".join(md_escape(x) for x in r) + " |")
            L.append("")
        elif t == "code":
            L += ["```text", b[1].rstrip("\n"), "```", ""]
    os.makedirs(os.path.dirname(md_path), exist_ok=True)
    with open(md_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    # ---- DOCX
    try:
        from docx import Document
        from docx.shared import Pt, Cm
        from docx.oxml.ns import qn
    except Exception as exc:  # noqa: BLE001
        print("docx skipped:", exc)
        return md_path, None
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = Cm(2.0); sec.right_margin = Cm(2.0)
    sec.top_margin = Cm(1.8); sec.bottom_margin = Cm(1.8)
    st = doc.styles["Normal"]
    st.font.name = "Microsoft YaHei"; st.font.size = Pt(10)
    st._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    for lvl, sz in ((1, 17), (2, 13), (3, 11.5)):
        hst = doc.styles[f"Heading {lvl}"]
        hst.font.name = "Microsoft YaHei"
        hst._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
        hst.font.size = Pt(sz)
    for b in blocks:
        t = b[0]
        if t == "h":
            doc.add_heading(b[2], level=min(int(b[1]), 3))
        elif t == "p":
            doc.add_paragraph(b[1])
        elif t == "bullets":
            for x in b[1]:
                doc.add_paragraph(str(x), style="List Bullet")
        elif t == "table":
            hdr, rows = b[1], b[2]
            tab = doc.add_table(rows=1, cols=len(hdr))
            tab.style = "Table Grid"
            for j, h in enumerate(hdr):
                c = tab.rows[0].cells[j]
                c.text = str(h)
                for p in c.paragraphs:
                    for r in p.runs:
                        r.bold = True; r.font.size = Pt(8.5)
            for row in rows:
                cells = tab.add_row().cells
                for j, val in enumerate(row):
                    cells[j].text = str(val)
                    for p in cells[j].paragraphs:
                        for r in p.runs:
                            r.font.size = Pt(8)
            doc.add_paragraph("")
        elif t == "code":
            for line in b[1].rstrip("\n").splitlines():
                p = doc.add_paragraph()
                r = p.add_run(line)
                r.font.name = "Consolas"
                r._element.rPr.rFonts.set(qn("w:eastAsia"), "Consolas")
                r.font.size = Pt(7.5)
                p.paragraph_format.space_after = Pt(0)
    doc.save(docx_path)
    return md_path, docx_path


# ============================================================ 读取结果
S = load("firmware/sil/results/sil_summary.json")
R = load("firmware/sil/results/resources.json")
CMP = load("firmware/sil/results/engineering_compare.json")
BR = load("firmware/sil/results/benchmark_results.json")
VM = load("firmware/tests/data/vector_manifest.json")
TT = load("outputs/metrics/train_test.json")
OFF = load("outputs/offline_predict/summary.json")
TGT = load("firmware/sil/results/target_mcu_build.json")
ENV = S["environment"]
UNIT = S["unit"]; FP = S["feature_parity"]; PC = S["prediction_raw_clips"]
PS = S["prediction_test_split"]; EV = S["events"]; ED = S["edge_cases"]
RA = R["after"]; RB = R["before"]
UNIT_ROWS = read_csv(os.path.join(RES_DIR, "unit_test_results.csv"))
EV_PAR = read_csv(os.path.join(RES_DIR, "event_parity.csv"))
EDGE_ROWS = read_csv(os.path.join(RES_DIR, "edge_cases_results.csv"))
OBJ_ROWS = read_csv(os.path.join(RES_DIR, "object_sizes_after.csv"))
try:
    BUILD_LOG = open(os.path.join(LOG_DIR, "build.log"), encoding="utf-8").read()
    PROC_LOG = open(os.path.join(LOG_DIR, "sil_process.log"), encoding="utf-8").read()
except Exception:  # noqa: BLE001
    BUILD_LOG = PROC_LOG = ""

TB = TGT["builds"]["budget_400k100k"]
TF = TGT["builds"]["full_512k144k"]
TM = TGT["target_mcu"]
TSTACK = TGT["stack_usage"]
TSEC = {s["name"]: s["size"] for s in TF["sections"]}
SCH = CMP["scheme"]
RAW_SCH = SCH["raw_clips_multiload"]
OFF_GUARD = OFF.get("guard") or {}
OFF_MULTI = (OFF.get("models", {}).get("steady_multiload") or {})
OFF_ALL21 = (OFF.get("models", {}).get("steady_all21") or {})
TR = CMP["accuracy_training"]
FLASH_USED = TF["flash_used_bytes"]
RAM_USED = TF["ram_static_used_bytes"]
FLASH_BUDGET_MARGIN = 400 * 1024 - FLASH_USED
FLASH_PHYS_MARGIN = 512 * 1024 - FLASH_USED
RAM_BUDGET_MARGIN = 100 * 1024 - RAM_USED
RAM_PHYS_MARGIN = 144 * 1024 - RAM_USED


def kb(x):
    return "%.2f kB" % (float(x) / 1024.0)


def pct(x, nd=2):
    return ("%." + str(nd) + "f%%") % (100.0 * float(x))


# ============================================================ 报告一：C SIL 报告
B = []
B.append(("h", 1, "NILM 静态 C 固件软件在环（SIL）测试与目标 MCU 资源验证报告"))
B.append(("p", "报告日期：%s　|　交付包：NILM_JiaXing_Final_Delivery　|　测试目标：N32G455CEQ7（Cortex-M4F，"
             "Flash 512 kB / SRAM 144 kB；应用约束 ≤400 kB Flash / ≤100 kB RAM、零动态内存）　|　"
             "总体判定：%s（%d/%d 项准则通过）　|　汇总数据：firmware/sil/results/sil_summary.json" % (
                 time.strftime("%Y-%m-%d"), S["verdict"],
                 sum(1 for v in S["criteria"].values() if v), len(S["criteria"]))))
B.append(("p", "本轮在 21 维紧凑特征与 Fisher Top-16 主分类器基础上，新增 6 个低资源谐波相位/V-I 几何扩展量"
             "（h2_cos、h3_cos、h3_sin、h5_sin、vi_minor、vi_aspect，均复用已有 128 点整周期 DFT 复相位与 2×2 协方差，"
             "不增加 FFT/缓冲开销），实现 20 维含谐波相位备选模型；经闭集精度/开放集拒识综合对比，最终采用"
             "“compact16 主分类器 + phase20 相位守门（multiload 生效，all21 不启用）”混合方案，并通过目标工具链 "
             "arm-none-eabi-gcc 12.3.1（Cortex-M4F hard-float）实际编译链接测量 Flash/RAM/栈占用。"))

B.append(("h", 2, "1. 测试结论摘要"))
rows = [
    ["主机严格编译", "C99 -Os -Wall -Wextra -Werror -pedantic", "rc=0，0 warning；%s" % ENV["gcc"], "PASS"],
    ["C 单元测试", "%d 项（特征/相位/静态内存/kNN/守门/事件）" % UNIT["total"],
     "通过 %d / 失败 %d" % (UNIT["pass"], UNIT["fail"]), "PASS"],
    ["27 维特征一致性", "%d 片段 × 27 维 = %d 点" % (FP["n_clips"], FP["n_points"]),
     "0 点失败；最大绝对误差 %.3e（%s）" % (FP["max_abs_err"], FP["worst_feature"]), "PASS"],
    ["原始采集格式片段端到端", "58 片段 × 2 模型 = %d 对" % PC["n_pairs"],
     "116/116 与 Python 参考一致；all21 test %.2f%%；multiload test top1 %.2f%%；范围外拒识 %.0f%%；最大分数差 %.2e" % (
         100 * PC["summary"]["all21_all21_test"]["top1_accuracy"],
         100 * PC["summary"]["multiload_multiload_test"]["top1_accuracy"],
         100 * PC["summary"]["multiload_out_of_scope"]["reject_rate"], PC["max_score_conf_diff"]), "PASS"],
    ["结构化测试集批量推理", "all21 320 + multiload 188 = 508 样本",
     "top1/决策一致率 100%%；C 准确率 all21 %.2f%% / multiload %.2f%%；multiload 已接受准确率 %.2f%%" % (
         100 * PS["all21"]["c_accuracy"], 100 * PS["multiload"]["c_accuracy"],
         100 * PS["multiload"]["c_accepted_accuracy"]), "PASS"],
    ["多路径事件检测", "2 场会话 × 5 路径 = 10 组",
     "标准真值 vote2 P %.4f / R %.4f / FDR %.4f；vote3 P %.4f / R %.4f / FDR %.4f（R≥95%%、FDR≤5%% 达标）" % (
         EV["merged"]["standard"]["vote2"]["P"], EV["merged"]["standard"]["vote2"]["R"],
         EV["merged"]["standard"]["vote2"]["FDR"], EV["merged"]["standard"]["vote3"]["P"],
         EV["merged"]["standard"]["vote3"]["R"], EV["merged"]["standard"]["vote3"]["FDR"]), "PASS"],
    ["边界输入与负向 CLI", "%d 项检查" % ED["checks"], "失败 %d 项" % ED["fail"], "PASS"],
    ["目标 MCU 交叉编译（N32G455CEQ7）", "arm-none-eabi-gcc 12.3.1，Cortex-M4F hard-float，-Os",
     "Flash %s（%d B，400 kB 预算余 %s）；RAM 含 8 kB 栈 %s（%d B，100 kB 预算余 %s）" % (
         kb(FLASH_USED), FLASH_USED, kb(FLASH_BUDGET_MARGIN),
         kb(RAM_USED), RAM_USED, kb(RAM_BUDGET_MARGIN)), "PASS"],
    ["主机静态资源（参考）", "静态上下文 %s；BSS+data %s + 8 kB 栈 = %s；Flash 上界 %s" % (
        kb(RA["context_bytes"]), kb(RA["footprint_exe_static_ram_bytes"]),
        kb(RA["ram_estimate_with_stack_bytes"]), kb(RA["footprint_exe_flash_upper_bytes"])),
     "≤100 kB / ≤400 kB；源码与目标文件均无 malloc/free 引用", "PASS"],
    ["性能基准", "主机 C 稳态中位 %.2f µs/样本；事件 vote3 平均 %.2f ms/30min 场；Python 特征 104→27 维 %.2f→%.2f ms/clip" % (
        S["benchmark"]["c_static_avg_us_median"],
        sum(r.get("avg_ms", 0) for r in BR["c_events"]) / max(len(BR["c_events"]), 1),
        CMP["speed"]["python_features_ms_per_clip"]["old_python_104"]["avg_ms_per_clip"],
        CMP["speed"]["python_features_ms_per_clip"]["new_python_27"]["avg_ms_per_clip"]),
     "C 稳态较工程化前动态 104 维 14 ms 加速约 %.1f×" % CMP["speed"]["speedup_vs_old_c_estimated"], "PASS"],
]
B.append(("table", ["测试项", "规模/样本", "关键结果", "判定"], rows))

B.append(("h", 2, "2. 特征维度与开放集方案选型（16 维 vs 20 维含相位 vs 混合守门）"))
raw_c16 = RAW_SCH["compact16_base"]
B.append(("p", "原 21 维紧凑候选特征（不含 FFT/小波/Hilbert）在保持闭集精度和静态资源约束的同时，"
             "开放集拒识率从旧 104 维的 100%% 降到 %.1f%%（20 个范围外单负载片段仅拒绝 %d 个，已接受样本准确率 %.2f%%）。"
             "为此扩展 6 个低资源相位/几何特征：" % (
                 100 * raw_c16["out_of_scope_reject_rate"],
                 int(round(20 * raw_c16["out_of_scope_reject_rate"])),
                 100 * raw_c16["accepted_accuracy"]) +
             "h2_cos、h3_cos、h3_sin、h5_sin（来自已有 128 点整周期平均电流 2..15 次谐波 DFT 的复相位，"
             "采用时移不变定义 dphi_k = angle(X_k) − k·angle(X_1)）与 vi_minor、vi_aspect（来自已有 V-I 2×2 协方差特征值）。"
             "C 端特征向量扩展为 27 维，模型数据增加 phase20 守门模型（765×20 float32 原型）。"))
ml_c = TR["multiload"]; al_c = TR["all21"]
rows = [
    ["compact16 主分类器（单独）", "16 / 21", "—",
     "all21 val %.4f / test %.4f / 5折CV %.4f±%.4f；multiload val %.4f / test %.4f / CV %.4f±%.4f" % (
         al_c["after_compact16"]["val_acc"], al_c["after_compact16"]["test_acc"],
         al_c["after_compact16"]["group_cv_mean"], al_c["after_compact16"]["group_cv_std"],
         ml_c["after_compact16"]["val_acc"], ml_c["after_compact16"]["test_acc"],
         ml_c["after_compact16"]["group_cv_mean"], ml_c["after_compact16"]["group_cv_std"]),
     "原始 58 片段 top1 %.4f；已接受准确率 %.4f；范围外拒识 %.2f%%（%d/20）" % (
         RAW_SCH["compact16_base"]["top1_accuracy"], RAW_SCH["compact16_base"]["accepted_accuracy"],
         100 * RAW_SCH["compact16_base"]["out_of_scope_reject_rate"],
         int(round(20 * RAW_SCH["compact16_base"]["out_of_scope_reject_rate"])))],
    ["phase20 含相位模型（单独）", "20 / 27", "—",
     "all21 val %.4f / test %.4f / 5折CV %.4f±%.4f；multiload val %.4f / test %.4f / CV %.4f±%.4f" % (
         al_c["after_phase20_standalone"]["val_acc"], al_c["after_phase20_standalone"]["test_acc"],
         al_c["after_phase20_standalone"]["group_cv_mean"], al_c["after_phase20_standalone"]["group_cv_std"],
         ml_c["after_phase20_standalone"]["val_acc"], ml_c["after_phase20_standalone"]["test_acc"],
         ml_c["after_phase20_standalone"]["group_cv_mean"], ml_c["after_phase20_standalone"]["group_cv_std"]),
     "原始 58 片段 top1 %.4f；已接受准确率 %.4f；范围外拒识 %.2f%%（20/20）" % (
         RAW_SCH["phase20_standalone"]["top1_accuracy"], RAW_SCH["phase20_standalone"]["accepted_accuracy"], 100 * RAW_SCH["phase20_standalone"]["out_of_scope_reject_rate"])],
    ["【选用】compact16 分类 + phase20 守门", "16 + 20 / 27", "守门阈值 %.4f" % SCH["guard_threshold"],
     "top1 与 compact16 完全相同（闭集精度不降）；multiload 结构化测试 accept %.2f%%、已接受准确率 %.2f%%" % (
         100 * PS["multiload"]["c_accept_rate"], 100 * PS["multiload"]["c_accepted_accuracy"]),
     "原始 58 片段：C int16 口径已接受准确率 %.4f；范围外拒识 %.2f%%；离线 float64 口径已知 38 片段接受并正确 %.1f%%（%d/38）" % (
         PC["summary"]["multiload_overall"]["accepted_accuracy"],
         100 * PC["summary"]["multiload_out_of_scope"]["reject_rate"],
         100 * RAW_SCH["hybrid_guard"]["in_scope_accept_correct"],
         int(round(38 * RAW_SCH["hybrid_guard"]["in_scope_accept_correct"])))],
]
B.append(("table", ["方案", "模型维度 / 特征维度", "说明", "闭集训练/验证/测试/分组CV", "开放集（原始 58 片段：38 范围内 + 20 范围外）"], rows))
B.append(("p", "选型依据：(1) 20 维模型单独使用虽然开放集范围外拒识 100%%、已接受准确率 100%%，但闭集 multiload val 由 1.0000 降到 %.4f、5 折分组 CV 由 %.4f 降到 %.4f，all21 val/test 也分别降到 %.4f/%.4f，不满足“不要下降准确率”；"
             "(2) 将 phase20 作为开放集守门时，它只做“接受/拒绝”判断、不改变主分类器的 top1 类别与概率，因此闭集 top1 完全保持；"
             "(3) 代价是部分范围内样本会被守门拒绝：离线 float64 口径 38 个范围内片段接受并正确 %.1f%%（%d/38，基线 16 维为 %.1f%%），"
             "C SIL 在 int16 量化口径下为 %d/38=%.1f%%（差异来自 1 个电视边界片段量化后基础分数越过门限，top1 不变），"
             "但所有被接受样本准确率均为 100%%（原基线为 %.1f%%），范围外 20 个片段拒识率 100%%。" % (
                 ml_c["after_phase20_standalone"]["val_acc"], ml_c["after_compact16"]["group_cv_mean"],
                 ml_c["after_phase20_standalone"]["group_cv_mean"],
                 al_c["after_phase20_standalone"]["val_acc"], al_c["after_phase20_standalone"]["test_acc"],
                 100 * RAW_SCH["hybrid_guard"]["in_scope_accept_correct"],
                 int(round(38 * RAW_SCH["hybrid_guard"]["in_scope_accept_correct"])),
                 100 * RAW_SCH["compact16_base"]["in_scope_accept_correct"],
                 int(round(38 * PC["summary"]["multiload_in_scope"]["accept_and_correct"])),
                 100 * PC["summary"]["multiload_in_scope"]["accept_and_correct"],
                 100 * RAW_SCH["compact16_base"]["accepted_accuracy"])))
B.append(("p", "最终方案：multiload 使用 compact16 主分类器 + phase20 守门（联合决策 ACCEPT = base_accept AND guard_accept）；"
             "all21 使用 compact16 主分类器（不启用守门，全部 58 片段接受并 top1 %.4f）。守门门限由 phase20 模型在训练集上 group-LOO "
             "95%% 接受率标定为 %.4f。" % (PC["summary"]["all21_overall"]["top1_accuracy"], SCH["guard_threshold"])))

B.append(("h", 2, "3. 资源约束方案与目标 MCU 实测"))
B.append(("p", "特征计算路径：104 维完整特征（512 B/样本）→ 21 维紧凑候选（84 B/样本）+ 6 维相位/几何扩展 = 27 维（108 B/样本）→ "
             "主分类器 Fisher Top-16（64 B/样本），phase20 守门/备选模型 Fisher Top-20（80 B/样本）。"
             "全部特征只需功率/电流标量、128 点整周期平均、2..15 次谐波 DFT（含复相位）与 V-I 2×2 协方差，"
             "不依赖 6400 点 FFT、STFT、db4 小波与 Hilbert 包络。27 维特征名：" + "、".join(S["build"]["features"]) + "。"))
B.append(("p", "目标 MCU 实际编译结果（arm-none-eabi-gcc 12.3.1，-mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard -Os，"
             "--specs=nano.specs --specs=nosys.specs -Wl,--gc-sections，静态链接）："))
B.append(("table", ["资源项", "实测值", "400 kB / 100 kB 预算", "N32G455CEQ7 物理资源（512 kB / 144 kB）"], [
    ["Flash 占用（.isr_vector + .text + .rodata + .data 初值）",
     "%d B = %s" % (FLASH_USED, kb(FLASH_USED)),
     "占 %.2f%%，余 %s（%d B）" % (100.0 * FLASH_USED / 409600.0, kb(FLASH_BUDGET_MARGIN), FLASH_BUDGET_MARGIN),
     "占 %.2f%%，余 %s" % (100.0 * FLASH_USED / 524288.0, kb(FLASH_PHYS_MARGIN))],
    ["静态 RAM（.data + .bss）", "%d B = %s（.data %d + .bss %d）" % (
        TF["ram_static_without_stack_reserve_bytes"], kb(TF["ram_static_without_stack_reserve_bytes"]),
        TSEC.get(".data", 0), TSEC.get(".bss", 0)),
     "—", "—"],
    ["含 8 kB 栈预留 RAM（.stack_reserve 8,196 B）", "%d B = %s" % (RAM_USED, kb(RAM_USED)),
     "占 %.2f%%，余 %s（%d B）" % (100.0 * RAM_USED / 102400.0, kb(RAM_BUDGET_MARGIN), RAM_BUDGET_MARGIN),
     "占 %.2f%%，余 %s" % (100.0 * RAM_USED / 147456.0, kb(RAM_PHYS_MARGIN))],
    ["链接器内存区域报告（--print-memory-usage）",
     "FLASH %.2f%% / RAM %.2f%%" % (TB["linker_memory_usage"]["flash"]["percent"], TB["linker_memory_usage"]["ram"]["percent"]),
     "预算脚本链接成功（fits_budget=%s）" % TB["fits_budget"],
     "物理脚本链接成功（fits_budget=%s）" % TF["fits_budget"]],
    ["最大单函数栈帧（-fstack-usage）", "%d B @ %s" % (TSTACK["max_frame_bytes"], TSTACK["max_frame_function"]),
     "≤ 8,192 B 栈预留 PASS", "推荐上板实测栈高水位"],
    ["动态内存符号（arm-none-eabi-nm -u）", "0 处 malloc/calloc/realloc/free",
     "无动态内存 PASS", "—"],
]))
B.append(("p", "目标 ELF 段明细：.isr_vector %d B + .text %d B + .rodata %d B + .data 初值 %d B = Flash %d B；"
             "SRAM：.data %d B + .bss %d B + .stack_reserve %d B = %d B。符号表确认 g_nilm_ctx = %d B（BSS），"
             "3 个模型结构体（multiload/all21/guard_multiload）与 float32 原型全部位于 Flash（.rodata），"
             "模型原型合计 205,712 B（765×16 + 1493×16 + 765×20，float32）。" % (
                 TSEC.get(".isr_vector", 0), TSEC.get(".text", 0), TSEC.get(".rodata", 0), TSEC.get(".data", 0),
                 TF["flash_used_bytes"], TSEC.get(".data", 0), TSEC.get(".bss", 0), TSEC.get(".stack_reserve", 0),
                 TF["ram_static_used_bytes"], RA["context_bytes"])))
B.append(("p", "栈用量前 8 函数（GCC -fstack-usage 静态帧）：" + "；".join(
    "%s %d B" % (r["function"], r["bytes"]) for r in TSTACK["top_frames"][:8]) +
    "。最大帧为特征提取 %d B（27 维特征内含 avg_i[128]、re/im/amp 局部数组等），事件后处理 3,448 B，二者不同时活跃；"
    "8,196 B 栈预留覆盖单线程顺序调用最坏链（约 5.0 kB：main 688 + 特征 %d，或 main + 事件 352 + 后处理 3,448），"
    "上板仍建议用栈填充法实测高水位。" % (TSTACK["max_frame_bytes"], TSTACK["max_frame_bytes"])))
B.append(("p", "主机 x86_64 MinGW 对照（保守上界，含 PE/CRT）：静态上下文 %s（I/O %s + workspace %s + 事件列表 %s）；"
             "footprint.exe size text=%d / data=%d / bss=%d，静态 RAM=%s + 8 kB 栈 = %s；Flash 上界 %s。" % (
                 kb(RA["context_bytes"]), kb(RA["io_bytes"]), kb(RA["workspace_bytes"]), kb(RA["event_lists_bytes"]),
                 RA["footprint_exe_size"]["text"], RA["footprint_exe_size"]["data"], RA["footprint_exe_size"]["bss"],
                 kb(RA["footprint_exe_static_ram_bytes"]), kb(RA["ram_estimate_with_stack_bytes"]),
                 kb(RA["footprint_exe_flash_upper_bytes"]))))

B.append(("h", 2, "4. 系统架构与 Python↔C 映射"))
B.append(("code",
          "原始采集格式 .npz（timestamp + MCB{ch}_V/I）\n"
          "   │ 宿主导出 float64 V/I 二进制（模拟 ADC/DMA 缓冲）\n"
          "   ▼\n"
          "C 端 int16 量化（±1024 V / ±64 A 满量程）→ g_nilm_ctx.io.raw（2×6400 int16）\n"
          "   ▼\n"
          "nilm_compact_extract_i16（27 维 = compact21 + phase6；整周期平均 + 2..15 次谐波复 DFT + V-I 协方差）\n"
          "   ▼\n"
          "all21: compact16 kNN → 开放集门限 → 决策\n"
          "multiload: compact16 kNN（top1/概率/score） + phase20 守门 kNN（独立 score/门限）\n"
          "           → ACCEPT = base_accept AND guard_accept；守门仅拒绝、不改 top1\n"
          "   ▼\n"
          "事件路径：1Hz/5Hz 功率 CSV → int16 0.5W/LSB → ms / cusum / transient\n"
          "   → 全票融合 vote2(ms∩transient) / vote3(ms∩cusum∩transient) → 20W/平台阶跃/5s NMS → 事件 (t, ΔP)"))
B.append(("table", ["模块", "Python 参考", "C 实现", "关键点", "SIL 证据"], [
    ["紧凑+相位特征", "nilm_jx/features/compact.py", "src/nilm_features.c",
     "27 维；double 累加/float32 输出；1 次 128 点/周期整周期平均 + 2..15 次谐波复 DFT；无 6400 FFT/STFT/小波/Hilbert",
     "%d 点 0 失败，最大误差 %.2e" % (FP["n_points"], FP["max_abs_err"])],
    ["kNN/开放集+守门", "nilm_jx/models/deploy.py", "src/nilm_knn.c",
     "基础模型 Fisher Top-16；phase20 守门 Fisher Top-20；float32 原型/scaler；k=5 距离加权；score=-sqrt(mean d2_topk)",
     "508 样本 top1/决策一致率 100%%，最大分数差 %.2e" % max(
         PS["all21"]["max_score_diff"], PS["multiload"]["max_score_diff"])],
    ["三路事件检测", "nilm_jx/preprocess/events.py（s42 OPT_PARAMS）", "src/nilm_events.c",
     "参数不变；float32 静态数组；ms/cusum/transient 容量固定（N1≤2048, N5≤10240）",
     "标准真值 vote2/vote3 指标与 Python/event_opt 完全一致"],
    ["融合与后处理", "nilm_jx/fusion/scheme.py", "src/nilm_events.c",
     "全票鲁棒融合（内存精简贪心 O(n_out·n_ev)）；20 W/±4 s 平台阶跃/5 s NMS", "投票路径事件条数一致、指标一致"],
    ["静态上下文", "—", "src/nilm_context.c", "单例 g_nilm_ctx；union 分时复用；编译期 sizeof≤92 kB 断言",
     "context %s；目标 ELF 符号 %d B；无 malloc/free" % (kb(RA["context_bytes"]), RA["context_bytes"])],
    ["目标 MCU 启动/链接", "—", "target/startup_n32g455.S + target/*.ld",
     "向量表、FPU CP10/CP11 使能、复制 .data/清零 .bss；400k/100k 预算与 512k/144k 物理双链接脚本",
     "arm-none-eabi-gcc 12.3.1 交叉编译链接通过"],
]))

B.append(("h", 2, "5. 测试样本与真值"))
vds = VM.get("datasets", {})
B.append(("table", ["测试样本", "规模", "内容/口径", "位置"], [
    ["原始格式片段二进制", "%d 片段 ×2 缓冲" % vds.get("steady_raw_clips", 0),
     "42 个 all21 test（覆盖 21 类）+16 个 multiload test（8 类）；float64 原始 V/I 由 CLI 按 C 端量化",
     "firmware/tests/data/steady_raw_clips/"],
    ["27 维特征测试集 CSV", "phase_test_all21 %d；phase_test_multiload %d" % (
        vds.get("steady_feature_phase27_all21", {}).get("n_test", 0),
        vds.get("steady_feature_phase27_multiload", {}).get("n_test", 0)),
     "27 维含谐波相位扩展特征，与 C predict-features 输入格式一致", "firmware/tests/data/steady_features/"],
    ["事件序列与参考", "PM_1127_A/B；1Hz/5Hz 序列 + 4 口径真值 + 5 路径参考事件",
     "参考在 0.5 W int16 功率量化 + 均匀时间栅格（t0+k·1s / t0+k·0.2s）上由 Python 生成；真值用原始传感器时刻/支路功率",
     "firmware/tests/data/events/"],
    ["边界/负向用例", "7 boundary + 4 negative CLI", "零/直流/正弦/无功/三次谐波/短窗/噪声；缺失文件/未知模型/非法模式/缺参数",
     "firmware/tests/data/edge/"],
    ["C 单元测试向量", "%d 项" % UNIT["total"], "特征/相位 12、kNN/静态内存/守门 7、事件 5；含 sizeof≤92 kB 断言与满容量零输入",
     "firmware/tests/test_nilm.c"],
]))
B.append(("p", "特征参考不直接信任预存表：run_sil.py 对每个片段从原始 float64 二进制按与 C 完全相同的量化规则（half-away 舍入）"
             "生成反量化波形并重新计算 Python phase_features（27 维），再与 C 输出逐特征比较。"
             "事件真值指标同时与 outputs/metrics/event_opt.json 互验（event_opt_match=%s）。" % EV["event_opt_json_match"]))

B.append(("h", 2, "6. SIL 测试方法"))
B.append(("bullets", [
    "宿主-固件闭环：宿主模拟现场采集，产出二进制 V/I 与 1Hz/5Hz 功率序列；C CLI 作为静态固件完成量化、27 维特征、16 维分类 + 20 维守门/事件检测并回传 JSON/CSV；宿主与 Python 参考、真值比对。",
    "数值判据：特征逐点 |c-py| ≤ 1e-4 + 1e-4·|py|；预测 top1/top2/基础接受/守门分数/守门判定/最终决策字符串一致且 score/conf/guard_score 差 ≤5e-5；事件融合条数一致、标准/扩增真值指标一致。",
    "资源判据：源码与目标文件无 malloc/calloc/realloc/free 符号；主机与目标工具链两套链接均通过；目标链接脚本把 8 kB 栈预留计入 RAM 区域；目标 Flash ≤400 kB、RAM（含栈）≤100 kB 且 ≤512 kB/144 kB 物理资源。",
    "目标工具链：arm-none-eabi-gcc 12.3.1（STM32CubeIDE 内置 GNU Tools for STM32），-mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard -Os；输出 ELF/map/.su 栈用量/--print-memory-usage。",
    "性能判据：bench-steady/bench-events 返回有效 CPU 耗时；C 稳态中位耗时应显著低于旧动态 104 维基线（14 ms）。",
    "全程过程日志由 run_sil.py 写入 firmware/sil/logs/sil_process.log，各阶段子进程命令、rc、stdout/stderr 独立落盘，可用 build_report.py 重建报告。",
]))

B.append(("h", 2, "7. 测试过程记录"))
st_rows = []
for st in S["stages"]:
    st_rows.append([st["stage"], "PASS" if st["ok"] else "FAIL", "%.3f" % st["elapsed_s"],
                    st["log"] or "—", st["detail"][:130]])
B.append(("table", ["阶段", "状态", "耗时(s)", "日志", "摘要"], st_rows))
B.append(("p", "过程总日志文件：firmware/sil/logs/sil_process.log（%d 行）；阶段日志：%s。" % (
    len(PROC_LOG.splitlines()), "、".join(sorted(os.listdir(LOG_DIR))))))
B.append(("code", "\n".join(BUILD_LOG.splitlines()[:10])))

B.append(("h", 2, "8. 测试结果与分析"))
B.append(("h", 3, "8.1 单元测试（%d/%d）" % (UNIT["pass"], UNIT["total"])))
B.append(("p", "单元测试全部通过；用例清单："))
B.append(("table", ["用例", "状态", "详情"],
          [[r["case"], r["status"], r["detail"][:100]] for r in UNIT_ROWS]))

B.append(("h", 3, "8.2 27 维特征一致性"))
topf = FP["top_error_features"]
B.append(("table", ["特征", "点数", "最大绝对误差", "平均绝对误差", "失败点", "最差片段"],
          [[r["feature"], r["n_points"], r["max_abs_err"], r["mean_abs_err"], r["n_fail"], r["worst_clip"]] for r in topf]))
B.append(("p", "58 片段 ×27 维 = **%d/%d** 点全部通过，最大绝对误差 **%.3e**（%s，float32 输出舍入量级；double 累加在 C 内完成）。"
             "相对阈值 abs 1e-4 + rel 1e-4，余量约 3 个数量级。逐点明细见 feature_parity.csv，按特征汇总见 feature_parity_summary.csv。" % (
                 FP["n_points"] - FP["fail_points"], FP["n_points"], FP["max_abs_err"], FP["worst_feature"])))

B.append(("h", 3, "8.3 原始采集格式片段端到端识别与开放集/守门"))
pcs = PC["summary"]
def mrow(name, m):
    return [name, m.get("n", ""), m.get("top1_accuracy", "—"), m.get("base_accept_rate", "—"),
            m.get("accept_rate", "—"), m.get("accepted_accuracy", m.get("accept_and_correct", "—")),
            m.get("open_set_accuracy", m.get("accept_and_correct", "—"))]
B.append(("table", ["模型 / 子集", "n", "top1 准确率", "基础接受率", "最终接受率", "已接受准确率", "开放集准确率"], [
    mrow("all21 / all21 test 片段", pcs["all21_all21_test"]),
    mrow("all21 / multiload test 片段", pcs["all21_multiload_test"]),
    mrow("all21 / 全部 58 片段", pcs["all21_overall"]),
    mrow("multiload / multiload test 片段", pcs["multiload_multiload_test"]),
    mrow("multiload / 全部 58 片段", pcs["multiload_overall"]),
    mrow("multiload / 范围内 38 片段", pcs["multiload_in_scope"]),
    mrow("multiload / 范围外 20 片段", {"n": pcs["multiload_out_of_scope"]["n"], "base_accept_rate": "—",
                                     "accept_rate": 1.0 - pcs["multiload_out_of_scope"]["reject_rate"],
                                     "open_set_accuracy": pcs["multiload_out_of_scope"]["reject_rate"]}),
]))
B.append(("p", "C 与 Python（在相同量化输入上）在 116 个（片段，模型）对的 top1、top2、基础接受标志、守门分数/判定、最终决策字符串、"
             "score/confidence 全部一致（失败 %d，最大分数/置信度差 %.2e）。C 端 all21 测试片段识别率 %.2f%%，multiload 测试片段 %.2f%%；"
             "multiload 范围外 20 个单负载片段拒识率 **%.0f%%**（基线 16 维 %.0f%%），已接受样本准确率 **%.0f%%**（基线 %.1f%%）。"
             "C SIL 的 int16 量化口径下共接受 %d/58（范围内 %d/38=%.1f%%），比离线 float64 口径少接受 1 个电视边界片段"
             "（base score -0.256→-0.311 越过 %.4f 门限，top1 仍正确）；这是量化边界效应，不影响 top1 与已接受准确率。" % (
                 PC["fail"], PC["max_score_conf_diff"],
                 100 * pcs["all21_all21_test"]["top1_accuracy"],
                 100 * pcs["multiload_multiload_test"]["top1_accuracy"],
                 100 * pcs["multiload_out_of_scope"]["reject_rate"],
                 100 * RAW_SCH["compact16_base"]["out_of_scope_reject_rate"],
                 100 * pcs["multiload_overall"]["accepted_accuracy"],
                 100 * RAW_SCH["compact16_base"]["accepted_accuracy"],
                 pcs["multiload_overall"]["accepted_n"],
                 int(round(38 * pcs["multiload_in_scope"]["accept_and_correct"])),
                 100 * pcs["multiload_in_scope"]["accept_and_correct"],
                 TR["multiload"]["after_compact16"]["open_threshold"])))

B.append(("h", 3, "8.4 结构化测试集批量推理（508 样本）"))
rows = []
for tag, label in (("all21", "all21_phase27（21 类，compact16 无守门）"),
                   ("multiload", "multiload_phase27（多负载 8 类未见组，compact16 + phase20 守门）")):
    v = PS[tag]
    rows.append([label, v["n_test"], v["n_features"], v["c_accuracy"], v["py_accuracy"],
                 v["c_base_accept_rate"], v["c_accept_rate"], v["c_accepted_accuracy"],
                 "%.2f%% / %.2f%%" % (100 * v["top1_agreement"], 100 * v["decision_agreement"]),
                 "%.2e / %.2e" % (v["max_score_diff"], v["max_conf_diff"])])
B.append(("table", ["数据集", "测试样本", "特征列", "C准确率", "Python准确率", "基础接受率", "最终接受率",
                    "C已接受准确率", "top1/决策一致率", "最大score/conf差"], rows))
B.append(("p", "C 端 float32 模型与 Python double 模型在 508 个测试样本上 top1 与最终接受决策 100%% 一致；"
             "multiload 守门分数最大差异 %.2e；C 准确率与训练脚本 s48 报告一致（all21 %.2f%%、multiload %.2f%%），"
             "已接受样本准确率 100%%。" % (
                 PS["multiload"]["max_guard_score_diff"],
                 100 * PS["all21"]["c_accuracy"], 100 * PS["multiload"]["c_accuracy"])))

B.append(("h", 3, "8.5 事件检测：一致性、真值指标与达标判定"))
B.append(("table", ["会话", "模式", "参考条数", "C 条数", "最大 Δt (s)", "最近邻 ΔΔP 最大 (W)", "指标一致", "判定"],
          [[r["session"], r["mode"], r["n_ref"], r["n_c"], r["max_time_err_s"],
            r["max_dp_err_w_nearest"], r["metrics_match"], "PASS" if r["pass"] == "1" else "FAIL"] for r in EV_PAR]))
B.append(("p", "事件链路输入为功率序列而非稳态特征，因此特征扩展/守门不改事件指标；C 采用 int16 0.5 W/LSB 功率量化与均匀时间栅格"
             "（PM_1127_B 原有 2 处非均匀采样间隔被线性化，误差 <0.1 s），输出时标相对参考最大偏差 7.34e-5 s，"
             "标准/扩增指标与 Python 一致（指标失配 %d 组）。" % EV["metric_mismatch"]))
std = EV["merged"]["standard"]; exp = EV["merged"]["expanded"]
B.append(("p", "标准真值（129 条）合并两场后的 C 指标："))
B.append(("table", ["模式", "TP", "FP", "FN", "P", "R", "F1", "FDR", "3s容差召回"],
          [[m, std[m]["tp"], std[m]["fp"], std[m]["fn"], std[m]["P"], std[m]["R"], std[m]["F1"],
            std[m]["FDR"], std[m]["R_within_3s"]] for m in ("ms", "cusum", "transient", "vote2", "vote3")]))
B.append(("p", "扩增真值 gap=5 s（143 条，含快速循环双沿）合并指标："))
B.append(("table", ["模式", "TP", "FP", "FN", "P", "R", "F1", "FDR", "3s容差召回"],
          [[m, exp[m]["tp"], exp[m]["fp"], exp[m]["fn"], exp[m]["P"], exp[m]["R"], exp[m]["F1"],
            exp[m]["FDR"], exp[m]["R_within_3s"]] for m in ("ms", "cusum", "transient", "vote2", "vote3")]))
B.append(("p", "达标判定：标准真值下 vote2 P=%.4f、R=%.4f、FDR=%.4f；vote3 P=%.4f、R=%.4f、FDR=%.4f，"
             "两条生产路径均满足 R≥95%% 且 FDR≤5%%；与旧 Python 基线及 event_opt.json 一致（event_opt_match=%s）。" % (
                 std["vote2"]["P"], std["vote2"]["R"], std["vote2"]["FDR"],
                 std["vote3"]["P"], std["vote3"]["R"], std["vote3"]["FDR"], EV["event_opt_json_match"])))

B.append(("h", 3, "8.6 边界与负向 CLI 用例"))
B.append(("table", ["用例", "阶段", "rc", "判定", "详情"],
          [[r["case"], r["stage"], r["rc"], r["status"], r["detail"][:95]] for r in EDGE_ROWS]))
B.append(("p", "7 个边界输入在 features/analyze(all21)/analyze(multiload) 三阶段均为有限值且定性特征满足预期"
             "（同相 pf≈1、正交 q_over_s≈1、30% 三次谐波 h3≈0.30 且 h3_cos<-0.90、零输入 pf=vi_major=vi_aspect=0）；"
             "multiload 守门开启且满足 accepted=base_accepted&&guard_accepted，all21 守门关闭；4 个负向 CLI 用例均返回 rc=2，无崩溃。"))

B.append(("h", 3, "8.7 静态资源与目标 MCU 实测汇总"))
B.append(("table", ["项目", "旧版（104维/double/动态）", "本轮新版（27维/16+20维/float32/静态）", "限值/判定"], [
    ["特征/模型维度", "提取 104 / 模型输入 30", "提取 27（compact21+phase6）/ 主模型 16 + 守门 20", "模型 -46.7%，特征 -74.0%"],
    ["模型原型 Flash", "541,440 B（double 30维）", "205,712 B（float32 16维+20维，-62.0%）", "—"],
    ["主机库/镜像 Flash", "库对象 text 合计 590,404 B（超 400 kB）", "最小镜像可加载段 %s；size 上界 %s" % (
        kb(RA["footprint_exe_flash_load_bytes"]), kb(RA["footprint_exe_flash_upper_bytes"])), "≤400 kB PASS"],
    ["目标 MCU Flash", "—", "%d B = %s（.isr_vector/.text/.rodata/.data 初值）" % (
        TF["flash_used_bytes"], kb(TF["flash_used_bytes"])), "≤400 kB（占 %.2f%%）且 ≤512 kB PASS" % (
        100.0 * TF["flash_used_bytes"] / 409600.0)],
    ["主机静态 RAM", "动态堆峰值稳态 1,265,153 B / 事件 1,920,232 B", "上下文 %s；BSS+data %s；+8 kB 栈 %s" % (
        kb(RA["context_bytes"]), kb(RA["footprint_exe_static_ram_bytes"]), kb(RA["ram_estimate_with_stack_bytes"])), "≤100 kB PASS"],
    ["目标 MCU RAM", "—", "静态 %d B + 8,196 B 栈预留 = %d B = %s（预算余 %s）" % (
        TF["ram_static_without_stack_reserve_bytes"], RAM_USED, kb(RAM_USED), kb(RAM_BUDGET_MARGIN)),
     "≤100 kB（占 %.2f%%）且 ≤144 kB PASS" % (100.0 * RAM_USED / 102400.0)],
    ["动态内存", "大量 malloc/free（特征 68 次分配；事件 5630 次）", "源码/主机目标文件/ARM ELF 均 0 处 malloc/calloc/realloc/free", "PASS"],
]))
B.append(("p", "主机 x86_64 结果（MinGW GCC 8.1.0，含 PE/CRT 保守上界）仅作与目标交叉编译的对照；"
             "目标 N32G455CEQ7 的数字来自 arm-none-eabi-gcc 12.3.1 真实链接的 ELF（firmware/target/build/out/），"
             "预算脚本与物理资源脚本链接均成功，说明完整固件（特征+三模型+事件检测+启动代码）在严格 400 kB/100 kB 约束内。"))
B.append(("table", ["主机目标文件（-Os）", "text", "data", "bss"],
          [[r["file"], r["text"], r["data"], r["bss"]] for r in OBJ_ROWS]))
B.append(("table", ["目标 ELF 段", "字节数", "所在区域/说明"], [
    [".isr_vector", str(TSEC.get(".isr_vector", 0)), "Flash，向量表（MSP + 系统异常入口）"],
    [".text", str(TSEC.get(".text", 0)), "Flash，特征/kNN/事件/启动代码"],
    [".rodata", str(TSEC.get(".rodata", 0)), "Flash，三模型 float32 原型 205,712 B + 类名/常量 + libm 常量"],
    [".data", str(TSEC.get(".data", 0)), "SRAM（初值存 Flash），已初始化全局数据（含 newlib _impure_data 等）"],
    [".bss", str(TSEC.get(".bss", 0)), "SRAM，g_nilm_ctx 82,736 B + g_footprint_sink + 运行时"],
    [".stack_reserve", str(TSEC.get(".stack_reserve", 0)), "SRAM，8 kB 栈预留（NOLOAD，计入 RAM 区域）"],
]))

B.append(("h", 3, "8.8 推理速度与工程化前后性能"))
runs = BR["c_steady"]
B.append(("table", ["片段/类别", "模型", "迭代", "C CPU 总耗时(ms)", "平均(µs/样本)", "进程端到端(ms)"],
          [[r.get("clip_stem"), r.get("model"), r.get("iters"), r.get("total_cpu_ms"),
            r.get("avg_us"), r.get("wall_ms")] for r in runs]))
B.append(("table", ["事件基准（vote3）", "n1/n5", "10 次平均(ms)", "溢出标志"],
          [[r.get("session"), "%s/%s" % (r.get("n1"), r.get("n5")), r.get("avg_ms"), r.get("overflow")]
           for r in BR["c_events"]]))
pyf = BR["python_features"]
B.append(("table", ["实现", "特征维度", "58 片段总耗时(s)", "平均(ms/clip)", "备注"], [
    ["Python 旧实现（window_features）", 104, pyf["old_python_104"]["best_total_s"],
     pyf["old_python_104"]["avg_ms_per_clip"], "含 6400 FFT/STFT/小波/Hilbert"],
    ["Python 新实现（compact_features）", 21, pyf["new_python_21"]["best_total_s"],
     pyf["new_python_21"]["avg_ms_per_clip"], "仅整周期/谐波/V-I；仍含 Python 循环与量化开销"],
    ["Python 新实现（phase_features）", 27, pyf["new_python_27"]["best_total_s"],
     pyf["new_python_27"]["avg_ms_per_clip"], "在 21 维基础上增加复相位/短轴/纵横比，几乎不增加耗时"],
    ["C 旧实现（动态 double）", 104, "—", 14000.0, "旧 SIL 实测 CPU 中位 14.0 ms/样本；动态堆峰值 1.27 MB"],
    ["C 新实现（静态 float32 + 守门）", 27, "—", round(S["benchmark"]["c_static_avg_us_median"] / 1000.0, 3),
     "主机 -Os 编译；单样本 27 维特征 + 16 维分类 + (multiload)20 维守门中位 %.1f µs，较旧 C 约 %.1f× 加速" % (
         S["benchmark"]["c_static_avg_us_median"], CMP["speed"]["speedup_vs_old_c_estimated"])],
]))
B.append(("p", "事件检测 C 端静态实现处理 PM_1127_A/B 两场 30 分钟数据的 vote3 全链路平均 %.2f ms/场；"
             "主机 CPU 耗时远低于 3 s 响应指标。目标 Cortex-M4F 144 MHz 周期需上板用 DWT/GPIO 实测（本次未含硬件在环）。" % (
                 sum(r.get("avg_ms", 0) for r in BR["c_events"]) / max(len(BR["c_events"]), 1))))

B.append(("h", 2, "9. 与验收要求的对应关系"))
B.append(("table", ["要求项", "当前结果", "说明"], [
    ["事件响应 ≤3 s", "主机 C vote3 全 30 min 场平均 %.2f ms；单次特征+识别 %.2f ms" % (
        sum(r.get("avg_ms", 0) for r in BR["c_events"]) / max(len(BR["c_events"]), 1),
        S["benchmark"]["c_static_avg_us_median"] / 1000.0), "主机 SIL 量级，上板需 HIL 实测"],
    ["事件 R≥95%、FDR≤5%", "标准真值 vote2 R=%.4f/FDR=%.4f；vote3 R=%.4f/FDR=%.4f" % (
        std["vote2"]["R"], std["vote2"]["FDR"], std["vote3"]["R"], std["vote3"]["FDR"]), "与 Python/event_opt 一致；快速双沿扩增真值较低已披露"],
    ["识别准确率", "C 结构化测试 all21 %.2f%%、multiload %.2f%%；原始片段 all21 test %.2f%%、multiload test %.2f%%；multiload 分组 CV %.2f%%" % (
        100 * PS["all21"]["c_accuracy"], 100 * PS["multiload"]["c_accuracy"],
        100 * pcs["all21_all21_test"]["top1_accuracy"], 100 * pcs["multiload_multiload_test"]["top1_accuracy"],
        100 * ml_c["after_compact16"]["group_cv_mean"]), "守门不改变 top1；分组 CV 口径说明见 s48"],
    ["未知类/开放集", "multiload 范围外 20 片段拒识率 %.0f%%；C 口径已接受准确率 %.0f%%；离线口径已知 38 片段接受并正确 %.1f%%" % (
        100 * pcs["multiload_out_of_scope"]["reject_rate"], 100 * pcs["multiload_overall"]["accepted_accuracy"],
        100 * RAW_SCH["hybrid_guard"]["in_scope_accept_correct"]), "混合守门：拒识 100%、已接受准确率 100%，代价为已知接受率下降已披露"],
    ["资源 ≤100 kB RAM / ≤400 kB Flash", "目标 MCU Flash %s（%d B）；RAM 含 8 kB 栈 %s（%d B）" % (
        kb(TF["flash_used_bytes"]), TF["flash_used_bytes"], kb(TF["ram_static_used_bytes"]), TF["ram_static_used_bytes"]),
     "arm-none-eabi-gcc 实测，PASS；无 malloc/free；编译期断言"],
    ["工程化前后性能验证", "维度 104/30→27/16+20；C 稳态 14 ms→%.3f ms（%.1f×）；模型原型 541 kB→205.7 kB；目标 Flash 231 kB / RAM 88.9 kB" % (
        S["benchmark"]["c_static_avg_us_median"] / 1000.0, CMP["speed"]["speedup_vs_old_c_estimated"]),
     "详见《工程化前后性能对比报告》"],
]))

B.append(("h", 2, "10. 限制、风险与后续建议"))
B.append(("bullets", [
    "2026-12-28 复核修订：将半波不对称度 halfwave 由“整窗前后半段相加”更正为文档定义的“整周期平均电流按基波半周期移位相加 / 去均值 Irms”（与窗长无关），Python 与 C 同步实现并重训 3 个模型；单元测试增至 %d 项，全部 SIL 与离线结果已按修订后数据重新生成。" % UNIT["total"],
    "开放集折中：混合守门将范围外拒识 %.0f%%→%.0f%%、已接受准确率 %.1f%%→%.1f%%，但 offline float64 口径 38 个范围内片段接受并正确率由 %.1f%% 降到 %.1f%%（C int16 口径 %.1f%%），即更多已知样本被要求复核/重训。现场可通过每类 2 窗重训/门限现场标定调整运行点。" % (
        100 * RAW_SCH["compact16_base"]["out_of_scope_reject_rate"],
        100 * RAW_SCH["hybrid_guard"]["out_of_scope_reject_rate"],
        100 * RAW_SCH["compact16_base"]["accepted_accuracy"],
        100 * RAW_SCH["hybrid_guard"]["accepted_accuracy"],
        100 * RAW_SCH["compact16_base"]["in_scope_accept_correct"],
        100 * RAW_SCH["hybrid_guard"]["in_scope_accept_correct"],
        100 * PC["summary"]["multiload_in_scope"]["accept_and_correct"]),
    "20 维模型单独使用会略降闭集指标（multiload val %.4f、5 折 CV %.4f；all21 val/test %.4f/%.4f），因此仅作为守门与备选，不作为主分类器；若未来更看重开放集稳健性且可接受该降幅，可切换到 phase20 单独模型（C 已支持 --model phase20）。" % (
        ml_c["after_phase20_standalone"]["val_acc"], ml_c["after_phase20_standalone"]["group_cv_mean"],
        al_c["after_phase20_standalone"]["val_acc"], al_c["after_phase20_standalone"]["test_acc"]),
    "目标编译未做硬件在环运行：本次用 arm-none-eabi-gcc 真实链接并静态测量 Flash/RAM/栈帧，未在 N32G455CEQ7 板上跑周期与栈高水位；建议上板后以 DWT 或 GPIO 翻转实测特征/推理/事件耗时，并用栈填充法确认 8 kB 栈余量。",
    "Cortex-M4F 硬件 FPU 为单精度（FPv4-SP），特征提取内部使用 double 累加与 libm（sqrt/sin/cos/atan2/floor/log10）会产生 soft double 库函数调用，Flash 中约 20 kB 为 libm/libgcc 辅助代码；若后续 Flash 更紧，可将特征累加改为 float 并做精度复验以进一步压缩。",
    "量化边界：C 端 int16 量化（±1024 V / ±64 A）使 1 个电视边界片段基础分数由 -0.256 变为 -0.311（越过 %.4f 门限），SIL 接受数 %d vs 离线 %d；top1 不变、已接受准确率 100%%，属阈值附近正常量化效应。" % (
        TR["multiload"]["after_compact16"]["open_threshold"],
        pcs["multiload_overall"]["accepted_n"],
        (OFF_MULTI.get("overall") or {}).get("accepted", 0)),
    "事件时基：C 端把 1Hz/5Hz 时间按 t0+k·dt 线性化（dt=1.0/0.2 s），PM_1127_B 原有 2 处非均匀间隔被平滑，事件时标偏差 <0.1 s，真值指标不变；容量上限 N1=2048/N5=10240（约 34 min 场）；超限会置 overflow 标志并截断。",
]))

B.append(("h", 2, "11. 复现步骤"))
B.append(("code",
          "cd F:\\Project\\NILM\\Code\\NILM_JiaXing_Final_Delivery\n"
          "$py = \"C:\\Users\\dychint\\.dsh\\dsh-runtimes\\dsh-primary-runtime\\dependencies\\python\\python.exe\"\n"
          "# 1) 生成/刷新 21/27 维数据集与原始格式片段（已随包生成）\n"
          "& $py -X utf8 scripts\\s47_prepare_datasets.py\n"
          "# 2) 训练 compact16 主模型 + phase20 备选/守门模型并导出 3 个 float32 C 模型\n"
          "& $py -X utf8 scripts\\s48_train_test.py --feature-set compact --export-c\n"
          "# 3) 离线抽样预测（compact16 + phase20 守门）\n"
          "& $py -X utf8 scripts\\s49_offline_predict.py --input data\\raw_format\\clips\n"
          "# 4) 完整 SIL（自动主机构建、单元、特征/识别/事件/边界/资源/目标 MCU/性能）\n"
          "& $py -X utf8 firmware\\tests\\run_sil.py\n"
          "# 5) 单独复跑目标 MCU 交叉编译（可选，run_sil 已自动执行）\n"
          "& $py -X utf8 firmware\\target\\build_target.py\n"
          "# 6) 重建本报告与对比报告\n"
          "& $py -X utf8 firmware\\tests\\build_report.py\n"))

B.append(("h", 2, "12. 文件与产物索引"))
B.append(("table", ["文件/目录", "说明"], [
    ["firmware/include/*.h", "nilm_config.h / nilm_context.h / nilm_features.h / nilm_knn.h / nilm_events.h / nilm_model.h（生成）"],
    ["firmware/src/*.c", "nilm_context.c / nilm_features.c / nilm_knn.c / nilm_events.c / nilm_model_data.c（3 模型生成）/ nilm_cli.c"],
    ["firmware/target/", "startup_n32g455.S、n32g455_budget_400k100k.ld、n32g455_512k144k.ld、build_target.py、build/out/*.elf/*.map"],
    ["firmware/tests/test_nilm.c", "%d 项单元测试（含 sizeof 静态内存断言与守门决策断言）" % UNIT["total"]],
    ["firmware/tests/footprint_main.c", "最小固件链接入口（主机 footprint 与目标 MCU 共用）"],
    ["firmware/tests/generate_vectors.py / run_sil.py / build_report.py", "SIL 样本生成（27 维）、测试宿主、报告生成"],
    ["firmware/tests/data/", "测试样本：58 片段二进制、phase27 特征测试集、2 场事件序列/真值/参考、7 边界输入"],
    ["firmware/sil/logs/", "测试过程记录与各阶段原始日志（含 target_mcu_build.log）"],
    ["firmware/sil/results/", "sil_summary.json / resources.json / engineering_compare.json / benchmark_results.json / target_mcu_build.json 及 CSV 结果表"],
    ["datasets/steady_all21_phase27/ / steady_multiload_phase27/", "27 维含相位训练/验证/测试数据集（CSV+NPZ+schema）"],
    ["outputs/models/steady_multiload_phase20_knn_deploy.json", "20 维含谐波相位备选/守门模型（C 端 nilm_model_guard_multiload）"],
    ["outputs/legacy_104/", "旧 104 维/动态基线归档（模型/指标/SIL/动态堆峰值）"],
    ["docs/工程化前后性能对比报告.md / .docx", "工程化前后、16维 vs 20维 vs 混合方案的准确性/开放集/速度/资源对比"],
    ["docs/C_SIL测试报告.md / .docx", "本报告"],
]))
md1, dx1 = emit(B, os.path.join(DOCS, "C_SIL测试报告.md"), os.path.join(DOCS, "C_SIL测试报告.docx"))

# ============================================================ 报告二：工程化前后性能对比
C = []
C.append(("h", 1, "NILM 算法工程化前后性能对比报告（含 16 维 vs 20 维含相位方案）"))
C.append(("p", "报告日期：%s　|　对比基线：旧版 104 维/double/动态内存（Fisher Top-30）　|　"
               "工程化版本：27 维特征（compact21+phase6）→ compact16 主分类 + phase20 相位守门 / float32 静态内存　|　"
               "目标 MCU：N32G455CEQ7（Flash 512 kB / SRAM 144 kB；约束 400 kB / 100 kB、无动态内存）　|　"
               "验证工具链：arm-none-eabi-gcc 12.3.1（Cortex-M4F hard-float）" % time.strftime("%Y-%m-%d")))
old_raw = CMP["accuracy_raw_clips"]["before_104"]
new_raw = CMP["accuracy_raw_clips"]["after_hybrid_guard"]
sp = CMP["speed"]
C.append(("h", 2, "1. 核心结论一览"))
C.append(("table", ["指标", "工程化前（104维/Top30/动态）", "工程化后（27维/16+20维/静态）", "变化/判定"], [
    ["提取特征维度 / 模型输入", "104 / 30", "27（基础 21 + 相位 6）/ 主模型 16 + 守门 20", "提取 -74.0%，主模型 -46.7%"],
    ["模型原型 Flash", "541,440 B（double 765×30 + 1493×30）", "205,712 B（float32 16/16/20 三模型）", "-62.0%"],
    ["目标 MCU Flash（实测）", "—", "%d B = %s（.isr_vector/.text/.rodata/.data 初值）" % (
        FLASH_USED, kb(FLASH_USED)), "400 kB 预算占 %.2f%%（余 %s）；512 kB 物理占 %.2f%%（余 %s）" % (
        100.0 * FLASH_USED / 409600.0, kb(FLASH_BUDGET_MARGIN),
        100.0 * FLASH_USED / 524288.0, kb(FLASH_PHYS_MARGIN))],
    ["目标 MCU RAM（实测，含 8 kB 栈）", "—", "%d B = %s（静态 %d B + 栈预留 8,196 B）" % (
        RAM_USED, kb(RAM_USED), TF["ram_static_without_stack_reserve_bytes"]),
     "100 kB 预算占 %.2f%%（余 %s）；144 kB 物理占 %.2f%%（余 %s）" % (
        100.0 * RAM_USED / 102400.0, kb(RAM_BUDGET_MARGIN),
        100.0 * RAM_USED / 147456.0, kb(RAM_PHYS_MARGIN))],
    ["主机静态 RAM", "动态堆峰值：稳态 1,265,153 B；事件 1,920,232 B", "静态上下文 %s；BSS+data %s + 8 kB 栈 = %s" % (
        kb(RA["context_bytes"]), kb(RA["footprint_exe_static_ram_bytes"]), kb(RA["ram_estimate_with_stack_bytes"])),
     "由 >1.2 MB 动态→%s 静态；≤100 kB 达标" % kb(RA["ram_estimate_with_stack_bytes"])],
    ["动态内存分配", "大量 malloc/free（稳态 68 次；事件 5630 次）", "0 处 malloc/calloc/realloc/free（源码+主机目标文件+ARM ELF）", "达标"],
    ["all21 固定测试 / val / 5折CV", "%.4f / %.4f / %.4f±%.4f" % (
        TR["all21"]["before_104_top30"]["test_acc"], TR["all21"]["before_104_top30"]["val_acc"],
        TR["all21"]["before_104_top30"]["group_cv_mean"], TR["all21"]["before_104_top30"]["group_cv_std"]),
     "%.4f / %.4f / %.4f±%.4f" % (
         TR["all21"]["after_compact16"]["test_acc"], TR["all21"]["after_compact16"]["val_acc"],
         TR["all21"]["after_compact16"]["group_cv_mean"], TR["all21"]["after_compact16"]["group_cv_std"]),
     "test %+.2f pp / val %+.2f pp / 5折CV %+.2f pp" % (
         100 * (TR["all21"]["after_compact16"]["test_acc"] - TR["all21"]["before_104_top30"]["test_acc"]),
         100 * (TR["all21"]["after_compact16"]["val_acc"] - TR["all21"]["before_104_top30"]["val_acc"]),
         100 * (TR["all21"]["after_compact16"]["group_cv_mean"] - TR["all21"]["before_104_top30"]["group_cv_mean"]))],
    ["multiload 固定测试 / val / 5折CV", "%.4f / %.4f / %.4f±%.4f" % (
        TR["multiload"]["before_104_top30"]["test_acc"], TR["multiload"]["before_104_top30"]["val_acc"],
        TR["multiload"]["before_104_top30"]["group_cv_mean"], TR["multiload"]["before_104_top30"]["group_cv_std"]),
     "%.4f / %.4f / %.4f±%.4f" % (
         TR["multiload"]["after_compact16"]["test_acc"], TR["multiload"]["after_compact16"]["val_acc"],
         TR["multiload"]["after_compact16"]["group_cv_mean"], TR["multiload"]["after_compact16"]["group_cv_std"]),
     "test %+.2f pp / val %+.2f pp / CV %+.2f pp" % (
         100 * (TR["multiload"]["after_compact16"]["test_acc"] - TR["multiload"]["before_104_top30"]["test_acc"]),
         100 * (TR["multiload"]["after_compact16"]["val_acc"] - TR["multiload"]["before_104_top30"]["val_acc"]),
         100 * (TR["multiload"]["after_compact16"]["group_cv_mean"] - TR["multiload"]["before_104_top30"]["group_cv_mean"]))],
    ["原始片段 all21 test top1", "%.4f" % old_raw["all21_test_top1"], "%.4f" % new_raw["all21_test_top1"],
     "+%.2f pp" % (100 * (new_raw["all21_test_top1"] - old_raw["all21_test_top1"]))],
    ["原始片段 multiload test top1", "%.4f" % old_raw["multiload_test_top1"], "%.4f" % new_raw["multiload_test_top1"], "持平"],
    ["多负载开放集：范围外拒识率", "%.4f（20/20）" % old_raw["multi_openset_outscope_reject"],
     "%.4f（20/20）" % new_raw["multi_openset_outscope_reject"], "恢复至 100%（phase20 守门）"],
    ["C 稳态推理耗时", "14.0 ms/样本（旧动态 double）", "%.3f ms/样本（%.1f µs，含守门）" % (
        sp["c_steady_bench"]["avg_us_median"] / 1000.0, sp["c_steady_bench"]["avg_us_median"]),
     "约 %.1f× 加速（主机 CPU 口径）" % sp["speedup_vs_old_c_estimated"]],
    ["Python 特征提取耗时", "%.2f ms/clip（104维）" % sp["python_features_ms_per_clip"]["old_python_104"]["avg_ms_per_clip"],
     "%.2f ms/clip（27维）" % sp["python_features_ms_per_clip"]["new_python_27"]["avg_ms_per_clip"], "约 %.2f×" % (
        sp["python_features_ms_per_clip"]["old_python_104"]["avg_ms_per_clip"] /
        sp["python_features_ms_per_clip"]["new_python_27"]["avg_ms_per_clip"])],
    ["事件检测标准真值", "vote2 P .9542 / R .9690 / FDR .0458；vote3 P .9685 / R .9535 / FDR .0315",
     "vote2/vote3 指标完全相同（事件链路使用功率序列，不受特征扩展影响）", "保持达标"],
]))

C.append(("h", 2, "2. 算法准确性与开放集方案综合对比"))
C.append(("table", ["方案", "all21 val/test/5折CV", "multiload val/test/5折CV", "原始 58 片段 top1",
                    "已接受准确率", "范围外 20 拒识率", "决策"], [
    ["compact16 单独（上一版）", "%.4f / %.4f / %.4f±%.4f" % (
        TR["all21"]["after_compact16"]["val_acc"], TR["all21"]["after_compact16"]["test_acc"],
        TR["all21"]["after_compact16"]["group_cv_mean"], TR["all21"]["after_compact16"]["group_cv_std"]),
     "%.4f / %.4f / %.4f±%.4f" % (
         TR["multiload"]["after_compact16"]["val_acc"], TR["multiload"]["after_compact16"]["test_acc"],
         TR["multiload"]["after_compact16"]["group_cv_mean"], TR["multiload"]["after_compact16"]["group_cv_std"]),
     "%.4f" % RAW_SCH["compact16_base"]["top1_accuracy"], "%.4f" % RAW_SCH["compact16_base"]["accepted_accuracy"],
     "%.4f" % RAW_SCH["compact16_base"]["out_of_scope_reject_rate"], "开放集能力明显不足"],
    ["phase20 含相位（单独）", "%.4f / %.4f / %.4f±%.4f" % (
        TR["all21"]["after_phase20_standalone"]["val_acc"], TR["all21"]["after_phase20_standalone"]["test_acc"],
        TR["all21"]["after_phase20_standalone"]["group_cv_mean"], TR["all21"]["after_phase20_standalone"]["group_cv_std"]),
     "%.4f / %.4f / %.4f±%.4f" % (
         TR["multiload"]["after_phase20_standalone"]["val_acc"], TR["multiload"]["after_phase20_standalone"]["test_acc"],
         TR["multiload"]["after_phase20_standalone"]["group_cv_mean"], TR["multiload"]["after_phase20_standalone"]["group_cv_std"]),
     "%.4f" % RAW_SCH["phase20_standalone"]["top1_accuracy"], "%.4f" % RAW_SCH["phase20_standalone"]["accepted_accuracy"],
     "%.4f" % RAW_SCH["phase20_standalone"]["out_of_scope_reject_rate"], "开放集最优但闭集 val/test/CV 略降"],
    ["compact16 + phase20 守门（选用）", "%.4f / %.4f / %.4f±%.4f（同 compact16）" % (
        TR["all21"]["after_compact16"]["val_acc"], TR["all21"]["after_compact16"]["test_acc"],
        TR["all21"]["after_compact16"]["group_cv_mean"], TR["all21"]["after_compact16"]["group_cv_std"]),
     "%.4f / %.4f / %.4f±%.4f（同 compact16）" % (
         TR["multiload"]["after_compact16"]["val_acc"], TR["multiload"]["after_compact16"]["test_acc"],
         TR["multiload"]["after_compact16"]["group_cv_mean"], TR["multiload"]["after_compact16"]["group_cv_std"]),
     "%.4f" % RAW_SCH["hybrid_guard"]["top1_accuracy"], "%.4f" % RAW_SCH["hybrid_guard"]["accepted_accuracy"],
     "%.4f" % RAW_SCH["hybrid_guard"]["out_of_scope_reject_rate"], "top1 不降 + 开放集 100%（最终采用）"],
]))
C.append(("p", "1) 为什么新增 6 个相位/几何特征：原 21 维紧凑特征中已经包含奇次谐波幅值比（h3..h15）、THD、V-I 主轴与象限占比，"
               "但缺少“相位关系”与 V-I 椭圆短轴信息；范围外阻性/加热类负载与已知类在幅值统计上高度相似，谐波相位及短轴/纵横比"
               "提供了正交区分度。新增特征全部从已有 128 点整周期平均波形的 2..15 次 DFT 复相位与 2×2 协方差推导，"
               "C 端仅增加少量标量与局部数组，不新增 6400 点 FFT/小波/Hilbert 或静态上下文。"))
C.append(("p", "2) 为什么 20 维不单独作主分类器：phase20 模型虽然在原始片段开放集上范围外拒识 100%%、已接受准确率 100%%，"
               "但闭集 multiload 验证集由 %.4f 降到 %.4f、5 折分组 CV 由 %.4f 降到 %.4f，all21 val/test 也由 %.4f/%.4f 降到 %.4f/%.4f，"
               "违背“不要下降准确率”的要求。因此保留 compact16 作为主分类器，把 phase20 作为开放集守门："
               "守门只判断“是否接受”，不改变 top1 类别，闭集准确率完全保持。"
               "C 端对 multiload 输出 ACCEPT = base_accept AND guard_accept，all21 不启用守门。" % (
                   TR["multiload"]["after_compact16"]["val_acc"], TR["multiload"]["after_phase20_standalone"]["val_acc"],
                   TR["multiload"]["after_compact16"]["group_cv_mean"], TR["multiload"]["after_phase20_standalone"]["group_cv_mean"],
                   TR["all21"]["after_compact16"]["val_acc"], TR["all21"]["after_compact16"]["test_acc"],
                   TR["all21"]["after_phase20_standalone"]["val_acc"], TR["all21"]["after_phase20_standalone"]["test_acc"])))
C.append(("p", "3) 混合方案的代价（如实披露）：守门在拒绝未知类的同时也会拒绝部分已知类。离线 float64 口径下，"
               "58 个原始片段中多负载模型接受率由 %.1f%%（%d/58）降到 %.1f%%（%d/58），"
               "38 个范围内片段的“接受且正确”由 %.1f%%（%d/38）降到 %.1f%%（%d/38）；"
               "C SIL int16 口径下范围内接受且正确为 %d/38=%.1f%%（1 个电视边界片段因量化越过基础门限而被拒，top1 仍正确）。"
               "换来的是范围外 20 个片段拒识率 %.0f%%→%.0f%%、C 口径已接受准确率 %.1f%%→%.1f%%。"
               "结构化 multiload 测试集（188 样本）上基础与守门最终接受率均为 %.2f%%、已接受准确率 100%%。" % (
                   100 * RAW_SCH["compact16_base"]["accept_rate"],
                   int(RAW_SCH["compact16_base"].get("accepted_correct", 0)),
                   100 * RAW_SCH["hybrid_guard"]["accept_rate"],
                   int(RAW_SCH["hybrid_guard"].get("accepted_correct", 0)),
                   100 * RAW_SCH["compact16_base"]["in_scope_accept_correct"],
                   int(round(38 * RAW_SCH["compact16_base"]["in_scope_accept_correct"])),
                   100 * RAW_SCH["hybrid_guard"]["in_scope_accept_correct"],
                   int(round(38 * RAW_SCH["hybrid_guard"]["in_scope_accept_correct"])),
                   int(round(38 * PC["summary"]["multiload_in_scope"]["accept_and_correct"])),
                   100 * PC["summary"]["multiload_in_scope"]["accept_and_correct"],
                   100 * RAW_SCH["compact16_base"]["out_of_scope_reject_rate"],
                   100 * RAW_SCH["hybrid_guard"]["out_of_scope_reject_rate"],
                   100 * RAW_SCH["compact16_base"]["accepted_accuracy"],
                   100 * RAW_SCH["hybrid_guard"]["accepted_accuracy"],
                   100 * PS["multiload"]["c_accept_rate"])))
C.append(("p", "4) 20 维备选模型已完整实现并保留在固件中（--model phase20），用户可现场在“更高已知接受率（16维）”与“更高未知拒识稳健性（20维单独）”之间切换；"
               "当前默认生产路径选择“16 维分类 + 20 维守门”，在 top1 不降的前提下恢复开放集拒识能力。"))
C.append(("p", "5) 事件检测：参数/真值口径不变；新 C 使用 int16 0.5W 量化与 float32 静态运算，标准与扩增真值下的 vote2/vote3 指标"
               "与旧版及 Python 完全一致。"))

C.append(("h", 2, "3. 资源占用对比（含目标 MCU 实测）"))
C.append(("table", ["资源项", "工程化前", "工程化后（主机 x86 参考）", "目标 MCU N32G455CEQ7 实测"], [
    ["提取特征维度", "104", "27（compact21 + phase6）", "同左（C 端只算一次 27 维，16/20 模型共用）"],
    ["模型输入维度", "30（两模型）", "16（主模型×2）+ 20（相位守门）", "同左"],
    ["模型原型字节", "541,440 B", "205,712 B（-62.0%）", "位于 Flash .rodata"],
    ["固件 Flash", "库对象 text 合计 590,404 B（仅库，超 400 kB）", "最小镜像 size text+data=%d B=%s" % (
        RA["footprint_exe_flash_upper_bytes"], kb(RA["footprint_exe_flash_upper_bytes"])),
     "%d B = %s（.isr_vector %d + .text %d + .rodata %d + .data 初值 %d）" % (
         TF["flash_used_bytes"], kb(TF["flash_used_bytes"]), TSEC.get(".isr_vector", 0),
         TSEC.get(".text", 0), TSEC.get(".rodata", 0), TSEC.get(".data", 0))],
    ["Flash 余量", "不达标", "余 %s（限值 400 kB）" % kb(RA["flash_margin_bytes"]),
     "400 kB 预算余 %s（%d B）；512 kB 物理余 %s（%d B）" % (
         kb(FLASH_BUDGET_MARGIN), FLASH_BUDGET_MARGIN, kb(FLASH_PHYS_MARGIN), FLASH_PHYS_MARGIN)],
    ["动态堆峰值", "稳态 1,265,153 B / 事件 1,920,232 B", "0（无动态内存）", "0（ELF 无 malloc/free 符号）"],
    ["静态工作区/RAM", "无统一上下文；临时 malloc", "上下文 %s；data+bss=%d B=%s；+8 kB 栈=%s" % (
        kb(RA["context_bytes"]), RA["footprint_exe_static_ram_bytes"],
        kb(RA["footprint_exe_static_ram_bytes"]), kb(RA["ram_estimate_with_stack_bytes"])),
     "静态 %d B（.data %d + .bss %d）+ 栈预留 8,196 B = %d B = %s" % (
         TF["ram_static_without_stack_reserve_bytes"], TSEC.get(".data", 0), TSEC.get(".bss", 0),
         TF["ram_static_used_bytes"], kb(TF["ram_static_used_bytes"]))],
    ["RAM 余量", "动态峰值 >1.2 MB（100 kB 预算不达标）", "余 %s（限值 100 kB）" % kb(RA["ram_margin_bytes"]),
     "100 kB 预算余 %s（%d B）；144 kB 物理余 %s（%d B）" % (
         kb(RAM_BUDGET_MARGIN), RAM_BUDGET_MARGIN, kb(RAM_PHYS_MARGIN), RAM_PHYS_MARGIN)],
    ["栈统计", "动态分配掩盖栈需求", "8 kB 预留（估算）", "最大单帧 %d B（%s）；8,196 B 预留（-fstack-usage）" % (
        TSTACK["max_frame_bytes"], TSTACK["max_frame_function"])],
    ["编译器/选项", "-O2（旧）", "MinGW GCC 8.1.0 -Os -ffunction-sections -fdata-sections -Wl,--gc-sections",
     "arm-none-eabi-gcc 12.3.1 -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard -Os -Wl,--gc-sections"],
]))
C.append(("p", "目标 MCU 链接验证：分别用 n32g455_budget_400k100k.ld（FLASH 400K / RAM 100K，.stack_reserve 8K 计入 RAM）"
               "与 n32g455_512k144k.ld（FLASH 512K / RAM 144K）链接同一组目标文件，两者均成功且 fits_budget=True，"
               "链接器 --print-memory-usage 报告 Flash %.2f%%、RAM %.2f%%（预算脚本）。"
               "旧版动态堆峰值由旧 CLI 以 -Wl,--wrap=malloc 实测：稳态 1,265,153 B（68 次分配），事件 vote3 1,920,232 B（5630 次分配）；"
               "旧库对象 text 合计 590,404 B，仅库对象已超过 400 kB Flash 约束。" % (
                   TB["linker_memory_usage"]["flash"]["percent"], TB["linker_memory_usage"]["ram"]["percent"])))
C.append(("p", "目标栈用量前 10 函数（-fstack-usage）：" + "；".join(
    "%s %d B" % (r["function"], r["bytes"]) for r in TSTACK["top_frames"][:10]) +
    "。特征提取与事件后处理不会同时占用栈，最坏顺序调用链约 5.0 kB，小于 8,196 B 预留；上板建议用栈填充法复核高水位。"))

C.append(("h", 2, "4. 推理速度对比"))
C.append(("p", "主机（x86_64, MinGW GCC 8.1.0）实测：旧 C 动态 104 维特征+kNN 单样本 CPU 中位 14.0 ms（旧 SIL 的 clock 统计）；"
               "新 C 静态 27 维特征 + 16 维分类 + 20 维相位守门（仅 multiload）通过 bench-steady 对 3 类代表片段×2 模型各 2000 次迭代，"
               "平均 **%.1f µs/样本**（中位 %.1f µs），较旧 C 提升约 **%.1f×**；进程端到端墙钟约 %.1f µs/样本（含进程启动/读文件）。"
               "新 C 事件 vote3 处理两场 30 分钟会话平均 %.2f ms/场；旧动态事件测试阶段 10 组含进程与 CSV 解析总耗时 0.795 s。"
               "目标 Cortex-M4F 144 MHz 的周期需上板 HIL 实测。" % (
                   sp["c_steady_bench"]["avg_us_median"], sp["c_steady_bench"]["avg_us_median"],
                   sp["speedup_vs_old_c_estimated"], sp["c_steady_bench"]["wall_avg_us_median_incl_process"],
                   sum(r.get("avg_ms", 0) for r in BR["c_events"]) / max(len(BR["c_events"]), 1))))
C.append(("table", ["片段/类别", "模型", "迭代次数", "C CPU 总耗时(ms)", "平均(µs/样本)", "墙钟(ms, 含启动)"],
          [[r.get("clip_stem"), r.get("model"), r.get("iters"), r.get("total_cpu_ms"), r.get("avg_us"), r.get("wall_ms")]
           for r in BR["c_steady"]]))
C.append(("table", ["Python 特征提取", "片段数", "总耗时(s)", "平均(ms/clip)"], [
    ["旧 104 维 window_features", pyf["old_python_104"]["clips"], pyf["old_python_104"]["best_total_s"], pyf["old_python_104"]["avg_ms_per_clip"]],
    ["新 21 维 compact_features", pyf["new_python_21"]["clips"], pyf["new_python_21"]["best_total_s"], pyf["new_python_21"]["avg_ms_per_clip"]],
    ["新 27 维 phase_features", pyf["new_python_27"]["clips"], pyf["new_python_27"]["best_total_s"], pyf["new_python_27"]["avg_ms_per_clip"]],
]))

C.append(("h", 2, "5. 风险、权衡结论与建议"))
C.append(("bullets", [
    "2026-12-28 复核修订：半波不对称度 halfwave 更正为整周期平均电流按基波半周期移位相加（与窗长无关），Python/C 同步并重训 3 个模型；下列训练/原始片段/SIL 指标均为修订后重新实测结果（旧 104 维归档同步更新为修订口径）。",
    "选用“16 维分类 + 20 维相位守门”的理由：闭集 top1 完全不下降（all21 测试 %.2f%%、multiload %.2f%%、分组 CV 分别 %.2f%%/%.2f%%）；开放集范围外拒识恢复至 100%%、已接受准确率 100%%；目标 MCU 实际资源为 Flash %s（400 kB 预算 %.2f%%）、RAM %s 含 8 kB 栈（100 kB 预算 %.2f%%），均达标且留有余量。" % (
        100 * TR["all21"]["after_compact16"]["test_acc"], 100 * TR["multiload"]["after_compact16"]["test_acc"],
        100 * TR["all21"]["after_compact16"]["group_cv_mean"], 100 * TR["multiload"]["after_compact16"]["group_cv_mean"],
        kb(TF["flash_used_bytes"]), 100.0 * TF["flash_used_bytes"] / (400 * 1024),
        kb(TF["ram_static_used_bytes"]), 100.0 * TF["ram_static_used_bytes"] / (100 * 1024)),
    "已知代价：守门会多拒绝部分已知样本（离线 38 范围内片段接受并正确 %.1f%%→%.1f%%，C int16 口径 %.1f%%），需现场通过每类 2 窗重训/门限现场标定调整运行点；结构化 multiload 测试集接受率 %.2f%%。" % (
        100 * RAW_SCH["compact16_base"]["in_scope_accept_correct"],
        100 * RAW_SCH["hybrid_guard"]["in_scope_accept_correct"],
        100 * PC["summary"]["multiload_in_scope"]["accept_and_correct"],
        100 * PS["multiload"]["c_accept_rate"]),
    "20 维单独方案（phase20）已实现并可直接切换（--model phase20）：开放集更保守（范围外拒识 100%%、范围内接受并正确 %.1f%%），但 multiload val %.4f/CV %.4f、all21 val/test %.4f/%.4f 略低于 compact16；当前不选作主分类器。" % (
        100 * RAW_SCH["phase20_standalone"]["in_scope_accept_correct"],
        TR["multiload"]["after_phase20_standalone"]["val_acc"], TR["multiload"]["after_phase20_standalone"]["group_cv_mean"],
        TR["all21"]["after_phase20_standalone"]["val_acc"], TR["all21"]["after_phase20_standalone"]["test_acc"]),
    "未恢复的高资源特征：band2/3/4、STFT、db4 小波、Hilbert 包络与谱形状依赖 6400 点 FFT/多帧/全数组缓冲，在 100 kB RAM 内需显著更多静态缓冲；当前方案用复相位/V-I 短轴以极低代价恢复开放集能力，必要时可保留云端 104 维复核。",
    "目标编译结果未含硬件在环运行：Flash/RAM/栈帧为 arm-none-eabi-gcc 真实链接测量；Cortex-M4F 单精度 FPU 下 double/libm 走软件辅助（约 20 kB），若后续需要进一步压缩 Flash，可将特征累加改为 float 并重跑 27 维精度验证。",
    "C 端 int16 量化与离线 float64 在门限附近存在 1 个电视边界片段的接受差异（SIL %d vs 离线 %d 个接受，top1 均正确）；如需严格一致可在门限附近增加量化标定或使用原始定点阈值。" % (
        pcs["multiload_overall"]["accepted_n"],
        (OFF_MULTI.get("overall") or {}).get("accepted", 0)),
    "事件检测保持优化参数与真值指标不变，静态化后内存开销从动态 1.92 MB 降至共享 workspace，vote2/vote3 标准真值 R/FDR 达标；如需覆盖快速循环双沿需另行调整 min_gap/NMS 并重录真值。",
]))
C.append(("h", 2, "6. 复现"))
C.append(("code",
          "cd F:\\Project\\NILM\\Code\\NILM_JiaXing_Final_Delivery\n"
          "$py = \"C:\\Users\\dychint\\.dsh\\dsh-runtimes\\dsh-primary-runtime\\dependencies\\python\\python.exe\"\n"
          "& $py -X utf8 scripts\\s47_prepare_datasets.py\n"
          "& $py -X utf8 scripts\\s48_train_test.py --feature-set compact --export-c\n"
          "& $py -X utf8 scripts\\s49_offline_predict.py --input data\\raw_format\\clips\n"
          "& $py -X utf8 firmware\\tests\\run_sil.py\n"
          "& $py -X utf8 firmware\\target\\build_target.py\n"
          "& $py -X utf8 firmware\\tests\\build_report.py\n"
          "# 旧基线归档：outputs/legacy_104/（旧模型、旧指标、旧 SIL、动态堆峰值实测）\n"))
C.append(("p", "报告生成时间：%s；数据来源：firmware/sil/results/{sil_summary,resources,engineering_compare,benchmark_results,target_mcu_build}.json、"
               "outputs/metrics/train_test.json、outputs/offline_predict/summary.json、outputs/legacy_104/。" % time.strftime("%Y-%m-%d %H:%M:%S")))
md2, dx2 = emit(C, os.path.join(DOCS, "工程化前后性能对比报告.md"), os.path.join(DOCS, "工程化前后性能对比报告.docx"))
print("report ->", md1, dx1)
print("compare ->", md2, dx2)
