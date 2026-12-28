# -*- coding: utf-8 -*-
"""run_sil.py —— 资源受限静态 C 固件的软件在环（SIL）测试宿主与工程化前后性能验证。

测试闭环
--------
  宿主（Python）读取原始采集格式片段 → 按 C 端相同的 int16 量化规则生成参考特征 →
  调用静态 C CLI（无 malloc）执行 27 维特征（compact21+phase6）+ 16 维 kNN 分类 +
  multiload 20 维含谐波相位守门决策 → 回读结果与 Python 参考、真值、资源占用、性能基准逐项比对。

阶段：
  [0] build      mingw32-make clean all footprint（C99 -Os -Wall -Wextra -Werror -pedantic）
  [1] vectors    生成 SIL 测试样本与边端口径参考（generate_vectors.py）
  [2] unit       C 单元测试（24 项，含静态内存上限与守门决策断言）
  [3] feature    58 原始片段 × 27 维 = 1566 点 C vs Python 特征一致性
  [4] pred_clips 原始采集格式片段 × 2 模型端到端决策一致性（116 对）+ 开放集/守门行为
  [5] pred_split 结构化测试集（all21 320 + multiload 188 = 508）批量推理一致性与准确率
  [6] events     2 场会话 × 5 路径事件检测：真值指标、与参考一致性、R/FDR 达标
  [7] edge       7 边界输入 ×3 阶段 + 4 负向 CLI = 25 项检查
  [8] resources  静态 RAM/BSS、Flash(text+rdata+data)、无动态内存检查、与旧版动态 104 维对比
  [9] benchmark  C 静态推理/事件耗时、Python 旧104 vs 新21/27特征耗时、工程化前后综合对比
  [10] summary   汇总判定 → firmware/sil/results/sil_summary.json

用法（交付包根目录或任意目录）：
  python firmware/tests/run_sil.py
  python firmware/tests/run_sil.py --skip-build --skip-generate
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FW_ROOT = os.path.dirname(HERE)
PKG_ROOT = os.path.dirname(FW_ROOT)
for p in (PKG_ROOT, os.path.join(PKG_ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from nilm_jx import config as C  # noqa: E402
from nilm_jx.features import compact as CP  # noqa: E402
from nilm_jx.features import steady as ST  # noqa: E402
from nilm_jx.models import deploy as DEP  # noqa: E402

DATA_DIR = os.path.join(HERE, "data")
SIL_DIR = os.path.join(FW_ROOT, "sil")
LOG_DIR = os.path.join(SIL_DIR, "logs")
RES_DIR = os.path.join(SIL_DIR, "results")
TMP_DIR = os.path.join(SIL_DIR, "tmp")
BUILD_DIR = os.path.join(FW_ROOT, "build")
MODEL_ROOT = os.path.join(PKG_ROOT, "outputs", "models")
LEGACY_DIR = os.path.join(PKG_ROOT, "outputs", "legacy_104")

EXE = ".exe" if os.name == "nt" else ""
CLI = os.path.join(BUILD_DIR, "nilm_cli" + EXE)
TEST_BIN = os.path.join(BUILD_DIR, "test_nilm" + EXE)
FP_BIN = os.path.join(BUILD_DIR, "footprint" + EXE)

V_SCALE = 1024.0 / 32767.0
I_SCALE = 64.0 / 32767.0
P_SCALE = 0.5
FEAT_TOL_ABS = 1e-4
FEAT_TOL_REL = 1e-4
PRED_TOL = 5e-5
EVENT_T_TOL = 1e-3
RAM_LIMIT = 100 * 1024
FLASH_LIMIT = 400 * 1024
STACK_RESERVE = 8 * 1024

PROCESS_LINES = []
STAGES = []


def now_str():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    line = f"[{now_str()}] {msg}"
    print(line, flush=True)
    PROCESS_LINES.append(line)
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(os.path.join(LOG_DIR, "sil_process.log"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(PROCESS_LINES) + "\n")


def run_cmd(cmd, cwd=None, log_path=None, timeout=900):
    t0 = time.time()
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
        rc, out, err = p.returncode, p.stdout, p.stderr
    except Exception as exc:  # noqa: BLE001
        rc, out, err = -999, "", f"{type(exc).__name__}: {exc}"
    el = time.time() - t0
    if log_path:
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(f"$ {' '.join(str(x) for x in cmd)}\n[cwd] {cwd or os.getcwd()}\n")
            fh.write(f"[rc] {rc}  [elapsed_s] {el:.3f}\n")
            if out:
                fh.write("[stdout]\n" + out + "\n")
            if err:
                fh.write("[stderr]\n" + err + "\n")
            fh.write("=" * 78 + "\n")
    return {"cmd": cmd, "rc": rc, "stdout": out, "stderr": err, "elapsed_s": el}


def stage(name, ok, detail, elapsed=0.0, log_file=""):
    STAGES.append({"stage": name, "ok": bool(ok), "detail": detail,
                   "elapsed_s": round(float(elapsed), 3), "log": log_file})
    log(f"STAGE {name}: {'PASS' if ok else 'FAIL'} | {detail} | elapsed={elapsed:.3f}s")
    return ok


def write_csv(path, rows, fieldnames=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        with open(path, "w", encoding="utf-8-sig", newline="") as fh:
            if fieldnames:
                csv.DictWriter(fh, fieldnames=fieldnames).writeheader()
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def read_csv_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def q_half_away(x, scale):
    x = np.asarray(x, dtype=np.float64)
    q = np.where(x >= 0, np.floor(x / scale + 0.5), np.ceil(x / scale - 0.5))
    q = np.clip(q, -32768, 32767)
    return q, q * scale


def find_exe(names):
    for n in names:
        for d in (os.path.join(BUILD_DIR, n), os.path.join(BUILD_DIR, n + ".exe")):
            if os.path.exists(d):
                return d
    return None


# ============================================================ 0 build

def stage_build():
    os.makedirs(LOG_DIR, exist_ok=True)
    bp = os.path.join(LOG_DIR, "build.log")
    with open(bp, "w", encoding="utf-8") as fh:
        fh.write(f"SIL build @ {now_str()}\n")
    t0 = time.time()
    gcc_ver = run_cmd(["gcc", "--version"])
    with open(bp, "a", encoding="utf-8") as fh:
        fh.write("[gcc --version]\n" + gcc_ver["stdout"] + "\n")
    make = shutil.which("mingw32-make") or shutil.which("make")
    if make:
        r = run_cmd([make, "clean", "all", "footprint"], cwd=FW_ROOT, log_path=bp)
        rc = r["rc"]
        build_cmd = f"{os.path.basename(make)} clean all footprint"
    else:
        flags = ["-std=c99", "-Os", "-Wall", "-Wextra", "-Werror", "-pedantic",
                 "-ffunction-sections", "-fdata-sections", "-Iinclude", "-Wl,--gc-sections"]
        srcs = ["src/nilm_context.c", "src/nilm_features.c", "src/nilm_knn.c",
                "src/nilm_events.c", "src/nilm_model_data.c"]
        r1 = run_cmd(["gcc"] + flags + srcs + ["src/nilm_cli.c", "-o", "build/nilm_cli.exe", "-lm"],
                     cwd=FW_ROOT, log_path=bp)
        r2 = run_cmd(["gcc"] + flags + srcs + ["tests/test_nilm.c", "-o", "build/test_nilm.exe", "-lm"],
                     cwd=FW_ROOT, log_path=bp)
        r3 = run_cmd(["gcc"] + flags + srcs + ["tests/footprint_main.c", "-o", "build/footprint.exe", "-lm"],
                     cwd=FW_ROOT, log_path=bp)
        rc = 0 if (r1["rc"] == 0 and r2["rc"] == 0 and r3["rc"] == 0) else 1
        build_cmd = "gcc direct"
    cli = find_exe(["nilm_cli"])
    tst = find_exe(["test_nilm"])
    fp = find_exe(["footprint"])
    ok = (rc == 0 and cli and tst and fp)
    detail = f"cmd={build_cmd} rc={rc} gcc={gcc_ver['stdout'].splitlines()[0] if gcc_ver['stdout'] else '?'}"
    return stage("build", ok, detail, time.time() - t0, "logs/build.log"), gcc_ver, build_cmd


# ============================================================ 1 vectors

def stage_vectors(skip=False):
    lp = os.path.join(LOG_DIR, "generate_vectors.log")
    t0 = time.time()
    mp = os.path.join(DATA_DIR, "vector_manifest.json")
    if skip:
        ok = os.path.exists(mp)
        return stage("vectors", ok, "skipped (use existing test vectors)", 0.0, ""), \
            (json.load(open(mp, encoding="utf-8")) if ok else {})
    if os.path.exists(lp):
        os.remove(lp)
    with open(lp, "w", encoding="utf-8") as fh:
        fh.write(f"SIL vector generation @ {now_str()}\n")
    r = run_cmd([sys.executable, "-X", "utf8", os.path.join(HERE, "generate_vectors.py")],
                cwd=PKG_ROOT, log_path=lp)
    manifest = json.load(open(mp, encoding="utf-8")) if os.path.exists(mp) else {}
    ok = (r["rc"] == 0 and bool(manifest))
    return stage("vectors", ok, f"rc={r['rc']} manifest={'ok' if manifest else 'missing'}",
                 time.time() - t0, "logs/generate_vectors.log"), manifest


# ============================================================ 2 unit

def stage_unit():
    lp = os.path.join(LOG_DIR, "c_unit_tests.log")
    if os.path.exists(lp):
        os.remove(lp)
    r = run_cmd([TEST_BIN], cwd=FW_ROOT, log_path=lp)
    rows, summary_line = [], ""
    for line in r["stdout"].splitlines():
        if line.startswith("CASE|"):
            parts = line.split("|", 3)
            if len(parts) >= 3:
                rows.append({"case": parts[1], "status": parts[2],
                             "detail": parts[3] if len(parts) > 3 else ""})
        if line.startswith("SUMMARY|"):
            summary_line = line
    write_csv(os.path.join(RES_DIR, "unit_test_results.csv"), rows,
              ["case", "status", "detail"])
    npass = sum(1 for x in rows if x["status"] == "PASS")
    nfail = sum(1 for x in rows if x["status"] != "PASS")
    ok = (r["rc"] == 0 and nfail == 0 and len(rows) >= 20)
    detail = f"cases={len(rows)} pass={npass} fail={nfail} {summary_line}"
    return stage("unit", ok, detail, r["elapsed_s"], "logs/c_unit_tests.log"), \
        {"total": len(rows), "pass": npass, "fail": nfail, "summary": summary_line}


# ============================================================ 3 features

def load_clip_manifest():
    rows = read_csv_rows(os.path.join(DATA_DIR, "steady_raw_clips", "manifest.csv"))
    for r in rows:
        r["v_path"] = os.path.join(DATA_DIR, "steady_raw_clips", r["v_bin"])
        r["i_path"] = os.path.join(DATA_DIR, "steady_raw_clips", r["i_bin"])
    return rows


def stage_feature(manifest_rows):
    lp = os.path.join(LOG_DIR, "feature_parity.log")
    with open(lp, "w", encoding="utf-8") as fh:
        fh.write(f"phase feature parity (27 dims = compact21+phase6) @ {now_str()}\n")
    rows_out = []
    err_by_feat = defaultdict(list)
    clip_max = []
    py_feats = {}
    t0 = time.time()
    names = list(CP.PHASE_FEATURE_NAMES)
    for ci, m in enumerate(manifest_rows):
        v = np.fromfile(m["v_path"], dtype="<f8")
        cur = np.fromfile(m["i_path"], dtype="<f8")
        n = int(min(v.size, cur.size))
        v, cur = v[:n], cur[:n]
        _, vq = q_half_away(v, V_SCALE)
        _, iq = q_half_away(cur, I_SCALE)
        py = CP.phase_features(vq, iq, fs=C.FS)
        py_feats[m["clip_stem"]] = py
        out_json = os.path.join(TMP_DIR, f"feat_{m['clip_stem']}.json")
        r = run_cmd([CLI, "features", "--vbin", m["v_path"], "--ibin", m["i_path"],
                     "--n", str(n), "--out", out_json], cwd=PKG_ROOT)
        cvals = np.full(len(names), np.nan)
        if r["rc"] == 0 and os.path.exists(out_json):
            d = json.load(open(out_json, encoding="utf-8"))
            cvals = np.array([float(d["features"][nm]) for nm in names])
        err = np.abs(cvals - py)
        rel = err / (np.abs(py) + 1e-12)
        passed = np.isfinite(cvals) & (err <= FEAT_TOL_ABS + FEAT_TOL_REL * np.abs(py))
        for k, nm in enumerate(names):
            err_by_feat[nm].append(float(err[k]))
            rows_out.append({
                "clip_stem": m["clip_stem"], "true_class": m["true_class"],
                "feature": nm, "py": "%.17g" % float(py[k]), "c": "%.17g" % float(cvals[k]),
                "abs_err": "%.6e" % float(err[k]), "rel_err": "%.6e" % float(rel[k]),
                "pass": int(bool(passed[k])),
            })
        clip_max.append({"clip_stem": m["clip_stem"], "true_class": m["true_class"],
                         "rc": r["rc"],
                         "max_abs_err": float(np.max(err)) if np.all(np.isfinite(err)) else float("inf"),
                         "n_feature_fail": int((~passed).sum()), "elapsed_s": r["elapsed_s"]})
        with open(lp, "a", encoding="utf-8") as fh:
            fh.write(f"[{ci+1:02d}/{len(manifest_rows)}] {m['clip_stem']} cls={m['true_class']} "
                     f"max_abs_err={clip_max[-1]['max_abs_err']:.3e} fails={clip_max[-1]['n_feature_fail']} "
                     f"wall={r['elapsed_s']:.3f}s rc={r['rc']}\n")
    write_csv(os.path.join(RES_DIR, "feature_parity.csv"), rows_out)
    summary_rows = []
    for nm in names:
        vals = np.array(err_by_feat[nm], dtype=float)
        worst_i = int(np.argmax(vals))
        nfail = sum(1 for r in rows_out if r["feature"] == nm and r["pass"] == 0)
        summary_rows.append({
            "feature": nm, "n_points": int(vals.size), "max_abs_err": "%.6e" % float(vals.max()),
            "mean_abs_err": "%.6e" % float(vals.mean()), "n_fail": int(nfail),
            "worst_clip": manifest_rows[worst_i]["clip_stem"],
        })
    write_csv(os.path.join(RES_DIR, "feature_parity_summary.csv"), summary_rows,
              ["feature", "n_points", "max_abs_err", "mean_abs_err", "n_fail", "worst_clip"])
    total_fail = sum(int(r["pass"] == 0) for r in rows_out)
    max_abs = max(float(x["max_abs_err"]) for x in clip_max) if clip_max else float("inf")
    worst_feat = max(summary_rows, key=lambda x: float(x["max_abs_err"])) if summary_rows else {}
    ok = (total_fail == 0)
    detail = (f"clips={len(manifest_rows)} dims={len(names)} points={len(rows_out)} fail_points={total_fail} "
              f"max_abs_err={max_abs:.3e} worst_feature={worst_feat.get('feature')} "
              f"tol=abs {FEAT_TOL_ABS}+rel {FEAT_TOL_REL}")
    with open(lp, "a", encoding="utf-8") as fh:
        fh.write("SUMMARY " + detail + "\n")
    st = stage("feature", ok, detail, time.time() - t0, "logs/feature_parity.log")
    info = {"n_clips": len(manifest_rows), "n_points": len(rows_out), "fail_points": total_fail,
            "max_abs_err": max_abs, "worst_feature": worst_feat.get("feature"),
            "worst_feature_max_abs_err": float(worst_feat.get("max_abs_err", 0)),
            "tolerance": f"|c-py| <= {FEAT_TOL_ABS} + {FEAT_TOL_REL}*|py|",
            "clip_max": clip_max, "summary_rows": summary_rows}
    return st, info, py_feats


# ============================================================ 4 raw clip end-to-end

def load_models():
    models = {}
    for name in ("steady_all21", "steady_multiload", "steady_multiload_phase20"):
        p = os.path.join(MODEL_ROOT, f"{name}_knn_deploy.json")
        models[name] = DEP.load_deploy_model(p)
    return models


def metrics_from_rows(rows, model_key, subset=None):
    rr = [r for r in rows if r["model_key"] == model_key and (subset is None or subset(r))]
    if not rr:
        return None
    n = len(rr)
    top1_ok = sum(1 for r in rr if r["c_pred"] == r["true_class"])
    acc = sum(1 for r in rr if r["c_accepted"])
    corr_acc = sum(1 for r in rr if r["c_accepted"] and r["c_pred"] == r["true_class"])
    rej = sum(1 for r in rr if not r["c_accepted"])
    base_acc = sum(1 for r in rr if r["c_base_accepted"])
    guard_rr = [r for r in rr if r["c_guard_enabled"]]
    guard_acc = sum(1 for r in guard_rr if r["c_guard_accepted"])
    return {
        "n": n, "top1_accuracy": round(top1_ok / n, 4),
        "base_accept_rate": round(base_acc / n, 4),
        "guard_accept_rate": round(guard_acc / len(guard_rr), 4) if guard_rr else None,
        "accept_rate": round(acc / n, 4), "accepted_n": acc, "rejected_n": rej,
        "accepted_accuracy": round(corr_acc / max(acc, 1), 4),
        "accepted_correct": corr_acc,
        "open_set_accuracy": round((corr_acc + rej) / n, 4),
    }


def stage_pred_clips(manifest_rows, py_feats, models):
    lp = os.path.join(LOG_DIR, "prediction_parity.log")
    with open(lp, "w", encoding="utf-8") as fh:
        fh.write(f"raw clip prediction parity (compact16 + phase20 guard) @ {now_str()}\n")
    rows = []
    cpu_ms, wall_ms, diffs = defaultdict(list), defaultdict(list), defaultdict(list)
    t0 = time.time()
    model_map = [("all21", "steady_all21"), ("multiload", "steady_multiload")]
    for ci, m in enumerate(manifest_rows):
        py = py_feats[m["clip_stem"]].reshape(1, -1)
        for mk, mname in model_map:
            mdl = models[mname]
            pr = DEP.predict_deploy(mdl, py)
            py_top1, py_top2 = pr["top1_label"][0], pr["top2_label"][0]
            py_base_acc = bool(pr["accepted"][0])
            py_conf, py_score = float(pr["confidence"][0]), float(pr["score"][0])
            py_thr = float(pr["threshold"])
            py_guard_enabled = (mk == "multiload")
            py_guard_acc = False
            py_guard_score = py_guard_thr = 0.0
            py_guard_pred = ""
            if py_guard_enabled:
                gr = DEP.predict_deploy(models["steady_multiload_phase20"], py)
                py_guard_acc = bool(gr["accepted"][0])
                py_guard_score = float(gr["score"][0])
                py_guard_thr = float(gr["threshold"])
                py_guard_pred = gr["top1_label"][0]
            py_acc = py_base_acc and py_guard_acc if py_guard_enabled else py_base_acc
            py_dec = ("ACCEPT:" + py_top1) if py_acc else "REJECT"
            out_json = os.path.join(TMP_DIR, f"pred_{m['clip_stem']}_{mk}.json")
            r = run_cmd([CLI, "analyze", "--vbin", m["v_path"], "--ibin", m["i_path"],
                         "--n", str(int(m["n_samples"])), "--model", mk, "--out", out_json],
                        cwd=PKG_ROOT)
            c = json.load(open(out_json, encoding="utf-8")) if (r["rc"] == 0 and os.path.exists(out_json)) else {}
            c_top1, c_top2 = c.get("top1", ""), c.get("top2", "")
            c_acc = bool(c.get("accepted", False))
            c_base_acc = bool(c.get("base_accepted", False))
            c_guard_enabled = bool(c.get("guard_enabled", False))
            c_guard_acc = bool(c.get("guard_accepted", False))
            c_guard_score = float(c.get("guard_score", float("nan")))
            c_guard_thr = float(c.get("guard_threshold", float("nan")))
            c_guard_pred = c.get("guard_pred", "")
            c_conf = float(c.get("confidence", float("nan")))
            c_score = float(c.get("score", float("nan")))
            c_thr = float(c.get("threshold", float("nan")))
            c_dec = c.get("decision", "")
            c_cpu = float(c.get("cpu_ms", float("nan")))
            dscore, dconf = abs(py_score - c_score), abs(py_conf - c_conf)
            guard_ok = (c_guard_enabled == py_guard_enabled)
            if py_guard_enabled:
                guard_ok = (guard_ok and c_guard_acc == py_guard_acc and
                            c_guard_pred == py_guard_pred and
                            abs(c_guard_score - py_guard_score) <= PRED_TOL and
                            abs(c_guard_thr - py_guard_thr) <= PRED_TOL)
            agree = (py_top1 == c_top1 and py_top2 == c_top2 and
                     py_base_acc == c_base_acc and py_acc == c_acc and
                     py_dec == c_dec and dscore <= PRED_TOL and dconf <= PRED_TOL and
                     abs(py_thr - c_thr) <= PRED_TOL and guard_ok)
            passed = bool(r["rc"] == 0 and agree and np.isfinite(c_score))
            rows.append({
                "clip_stem": m["clip_stem"], "dataset": m["dataset"], "split": m["split"],
                "sample_id": m["sample_id"], "true_class": m["true_class"], "model": mname,
                "model_key": mk, "py_pred": py_top1, "c_pred": c_top1,
                "py_top2": py_top2, "c_top2": c_top2,
                "py_base_accepted": int(py_base_acc), "c_base_accepted": int(c_base_acc),
                "py_guard_enabled": int(py_guard_enabled), "c_guard_enabled": int(c_guard_enabled),
                "py_guard_accepted": int(py_guard_acc), "c_guard_accepted": int(c_guard_acc),
                "py_guard_pred": py_guard_pred, "c_guard_pred": c_guard_pred,
                "py_guard_score": "%.12g" % py_guard_score, "c_guard_score": "%.12g" % c_guard_score,
                "c_guard_threshold": "%.12g" % c_guard_thr,
                "py_accepted": int(py_acc), "c_accepted": int(c_acc),
                "py_decision": py_dec, "c_decision": c_dec,
                "py_conf": "%.12g" % py_conf, "c_conf": "%.12g" % c_conf,
                "py_score": "%.12g" % py_score, "c_score": "%.12g" % c_score,
                "c_threshold": "%.12g" % c_thr,
                "c_cpu_ms": "%.4f" % c_cpu, "wall_ms": "%.2f" % (r["elapsed_s"] * 1000.0),
                "agree": int(agree), "pass": int(passed),
            })
            if np.isfinite(c_cpu):
                cpu_ms[mk].append(c_cpu)
            wall_ms[mk].append(r["elapsed_s"] * 1000.0)
            diffs[mk].append(max(dscore, dconf))
        if (ci + 1) % 10 == 0 or ci + 1 == len(manifest_rows):
            with open(lp, "a", encoding="utf-8") as fh:
                fh.write(f"processed {ci+1}/{len(manifest_rows)} clips\n")
    write_csv(os.path.join(RES_DIR, "prediction_parity_clips.csv"), rows)
    summary = {}
    for mk in ("all21", "multiload"):
        summary[f"{mk}_overall"] = metrics_from_rows(rows, mk)
        summary[f"{mk}_all21_test"] = metrics_from_rows(
            rows, mk, lambda r: r["dataset"] == "all21" and r["split"] == "test")
        summary[f"{mk}_multiload_test"] = metrics_from_rows(
            rows, mk, lambda r: r["dataset"] == "multiload" and r["split"] == "test")
    multi_classes = set(models["steady_multiload"]["classes"])
    sub_in = [r for r in rows if r["model_key"] == "multiload" and r["true_class"] in multi_classes]
    sub_out = [r for r in rows if r["model_key"] == "multiload" and r["true_class"] not in multi_classes]
    summary["multiload_in_scope"] = {
        "n": len(sub_in),
        "accept_and_correct": round(sum(1 for r in sub_in if r["c_accepted"] and r["c_pred"] == r["true_class"]) / max(len(sub_in), 1), 4),
        "accept_rate": round(sum(1 for r in sub_in if r["c_accepted"]) / max(len(sub_in), 1), 4),
        "accepted_accuracy": round(sum(1 for r in sub_in if r["c_accepted"] and r["c_pred"] == r["true_class"]) /
                                   max(sum(1 for r in sub_in if r["c_accepted"]), 1), 4),
    }
    summary["multiload_out_of_scope"] = {
        "n": len(sub_out),
        "reject_rate": round(sum(1 for r in sub_out if not r["c_accepted"]) / max(len(sub_out), 1), 4),
    }
    nfail = sum(1 for r in rows if r["pass"] == 0)
    ok = (nfail == 0 and len(rows) == 2 * len(manifest_rows))
    all21_acc = summary["all21_all21_test"]["top1_accuracy"]
    multi_acc = summary["multiload_multiload_test"]["top1_accuracy"]
    ok = ok and all21_acc >= 0.90 and multi_acc >= 0.90
    out_rej = summary["multiload_out_of_scope"]["reject_rate"]
    ok = ok and out_rej >= 0.95
    detail = (f"pairs={len(rows)} fail={nfail} all21_test top1={all21_acc} "
              f"multiload_test top1={multi_acc} out_scope_reject={out_rej} "
              f"max_score_diff={max(max(v) for v in diffs.values()):.2e} "
              f"cpu_ms median={cpu_ms['all21'][len(cpu_ms['all21'])//2]:.2f}")
    with open(lp, "a", encoding="utf-8") as fh:
        fh.write("SUMMARY " + detail + "\n")
        for k, v in summary.items():
            fh.write(f"  {k}: {v}\n")
    st = stage("pred_clips", ok, detail, time.time() - t0, "logs/prediction_parity.log")
    info = {"rows": rows, "summary": summary, "nfail": nfail, "max_diff": max(max(v) for v in diffs.values()),
            "cpu_ms_median": {k: float(np.median(v)) for k, v in cpu_ms.items() if v},
            "cpu_ms_mean": {k: float(np.mean(v)) for k, v in cpu_ms.items() if v},
            "cpu_ms_max": {k: float(np.max(v)) for k, v in cpu_ms.items() if v},
            "wall_ms_median": {k: float(np.median(v)) for k, v in wall_ms.items() if v}}
    return st, info


# ============================================================ 5 structured test split

def stage_pred_split(models):
    lp = os.path.join(LOG_DIR, "prediction_parity_testsplit.log")
    with open(lp, "w", encoding="utf-8") as fh:
        fh.write(f"phase27 test split inference (compact16 + phase20 guard) @ {now_str()}\n")
    t0 = time.time()
    summary = {}
    for tag, ds_name, mk in (
            ("all21", "steady_all21_phase27", "all21"),
            ("multiload", "steady_multiload_phase27", "multiload")):
        csv_path = os.path.join(DATA_DIR, "steady_features", f"phase_test_{tag}.csv")
        c_out = os.path.join(TMP_DIR, f"cpred_{tag}.csv")
        r = run_cmd([CLI, "predict-features", "--features", csv_path, "--model", mk,
                     "--out", c_out], cwd=PKG_ROOT)
        c_rows = read_csv_rows(c_out) if (r["rc"] == 0 and os.path.exists(c_out)) else []
        z = np.load(os.path.join(PKG_ROOT, "datasets", ds_name, "dataset.npz"), allow_pickle=True)
        X = np.asarray(z["X"], float); y = np.asarray(z["y"]).astype(str)
        ids = np.asarray(z["ids"]).astype(str); split = np.asarray(z["split"]).astype(str)
        te = np.where(split == "test")[0]
        pr = DEP.predict_deploy(models[f"steady_{mk}"], X[te])
        gr = DEP.predict_deploy(models["steady_multiload_phase20"], X[te]) if mk == "multiload" else None
        py_by_id = {}
        for j, i in enumerate(te):
            base_acc = bool(pr["accepted"][j])
            guard_enabled = (gr is not None)
            guard_acc = bool(gr["accepted"][j]) if guard_enabled else False
            guard_score = float(gr["score"][j]) if guard_enabled else 0.0
            guard_thr = float(gr["threshold"]) if guard_enabled else 0.0
            guard_pred = gr["top1_label"][j] if guard_enabled else ""
            final_acc = base_acc and guard_acc if guard_enabled else base_acc
            py_by_id[ids[i]] = (y[i], pr["top1_label"][j], pr["top2_label"][j],
                                float(pr["confidence"][j]), float(pr["score"][j]),
                                base_acc, guard_enabled, guard_acc, guard_score, guard_thr,
                                guard_pred, final_acc)
        rows = []
        max_score_diff = max_conf_diff = max_guard_diff = 0.0
        nfail = 0
        for cr in c_rows:
            sid = cr["sample_id"]
            if sid not in py_by_id:
                continue
            (yt, py_top1, py_top2, py_conf, py_score, py_base_acc, py_guard_enabled,
             py_guard_acc, py_guard_score, py_guard_thr, py_guard_pred, py_acc) = py_by_id[sid]
            c_top1, c_top2 = cr["pred"], cr["top2"]
            c_conf, c_score = float(cr["confidence"]), float(cr["score"])
            c_acc = bool(int(cr["accepted"]))
            c_base_acc = bool(int(cr["base_accepted"]))
            c_guard_acc = bool(int(cr["guard_accepted"]))
            c_guard_score = float(cr["guard_score"])
            c_guard_thr = float(cr["guard_threshold"])
            agree_top1 = (py_top1 == c_top1)
            agree_dec = (py_acc == c_acc and py_base_acc == c_base_acc)
            guard_ok = (c_guard_acc == py_guard_acc)
            if py_guard_enabled:
                guard_ok = guard_ok and (c_guard_acc == (c_guard_score >= c_guard_thr))
                dguard = max(abs(py_guard_score - c_guard_score), abs(py_guard_thr - c_guard_thr))
                max_guard_diff = max(max_guard_diff, dguard)
                guard_ok = guard_ok and dguard <= PRED_TOL
            dscore, dconf = abs(py_score - c_score), abs(py_conf - c_conf)
            max_score_diff = max(max_score_diff, dscore)
            max_conf_diff = max(max_conf_diff, dconf)
            passed = (agree_top1 and py_top2 == c_top2 and agree_dec and guard_ok and
                      dscore <= PRED_TOL and dconf <= PRED_TOL and yt == cr["true_class"])
            if not passed:
                nfail += 1
            rows.append({
                "sample_id": sid, "true_class": yt, "py_pred": py_top1, "c_pred": c_top1,
                "py_top2": py_top2, "c_top2": c_top2,
                "py_conf": "%.12g" % py_conf, "c_conf": "%.12g" % c_conf,
                "py_score": "%.12g" % py_score, "c_score": "%.12g" % c_score,
                "py_base_accepted": int(py_base_acc), "c_base_accepted": int(c_base_acc),
                "py_guard_accepted": int(py_guard_acc), "c_guard_accepted": int(c_guard_acc),
                "py_guard_score": "%.12g" % py_guard_score, "c_guard_score": "%.12g" % c_guard_score,
                "py_guard_pred": py_guard_pred,
                "py_accepted": int(py_acc), "c_accepted": int(c_acc),
                "agree_top1": int(agree_top1), "agree_decision": int(agree_dec),
                "pass": int(passed),
            })
        write_csv(os.path.join(RES_DIR, f"prediction_parity_testsplit_{tag}.csv"), rows)
        n = len(rows)
        c_acc_all = sum(1 for x in rows if x["c_pred"] == x["true_class"])
        c_accepted = [x for x in rows if x["c_accepted"] == 1]
        c_base_accepted = [x for x in rows if x["c_base_accepted"] == 1]
        c_corr_acc = sum(1 for x in c_accepted if x["c_pred"] == x["true_class"])
        py_acc_all = sum(1 for x in rows if x["py_pred"] == x["true_class"])
        info = {
            "dataset": ds_name, "model": mk, "n_test": n,
            "n_features": int(X.shape[1]),
            "c_rows": len(c_rows), "py_rows": len(te), "fail": nfail,
            "c_accuracy": round(c_acc_all / max(n, 1), 4),
            "py_accuracy": round(py_acc_all / max(n, 1), 4),
            "c_base_accept_rate": round(len(c_base_accepted) / max(n, 1), 4),
            "c_accept_rate": round(len(c_accepted) / max(n, 1), 4),
            "c_accepted_accuracy": round(c_corr_acc / max(len(c_accepted), 1), 4),
            "top1_agreement": round(sum(x["agree_top1"] for x in rows) / max(n, 1), 6),
            "decision_agreement": round(sum(x["agree_decision"] for x in rows) / max(n, 1), 6),
            "max_score_diff": max_score_diff, "max_conf_diff": max_conf_diff,
            "max_guard_score_diff": max_guard_diff,
            "exec_elapsed_s": r["elapsed_s"],
        }
        summary[tag] = info
        with open(lp, "a", encoding="utf-8") as fh:
            fh.write(f"[{tag}] {info}\n")
        print(f"[pred_split] {tag}: n={n} dim={X.shape[1]} c_acc={info['c_accuracy']} "
              f"py_acc={info['py_accuracy']} base_accept={info['c_base_accept_rate']} "
              f"accept={info['c_accept_rate']} acc_acc={info['c_accepted_accuracy']} "
              f"top1_agree={info['top1_agreement']} dec_agree={info['decision_agreement']} fail={nfail}")
    ok = all(v["fail"] == 0 and v["c_rows"] == v["py_rows"] == v["n_test"] for v in summary.values())
    ok = ok and summary["multiload"]["c_accepted_accuracy"] >= 0.99
    detail = (f"all21 n={summary['all21']['n_test']} top1={summary['all21']['c_accuracy']} "
              f"accept={summary['all21']['c_accept_rate']} agree={summary['all21']['top1_agreement']}; "
              f"multiload n={summary['multiload']['n_test']} top1={summary['multiload']['c_accuracy']} "
              f"accept={summary['multiload']['c_accept_rate']} "
              f"acc_acc={summary['multiload']['c_accepted_accuracy']} "
              f"agree={summary['multiload']['top1_agreement']}")
    st = stage("pred_split", ok, detail, time.time() - t0, "logs/prediction_parity_testsplit.log")
    return st, {"summary": summary}


# ============================================================ 6 events

def match_global(det, truth, tol=6.0):
    pairs = []
    for i, (tt, td) in enumerate(truth):
        for j, (dt_v, dd) in enumerate(det):
            d = abs(dt_v - tt)
            if d <= tol:
                pairs.append((d, i, j))
    pairs.sort()
    ut, ud = set(), set()
    out = []
    for d, i, j in pairs:
        if i in ut or j in ud:
            continue
        ut.add(i); ud.add(j)
        out.append((i, j, d, det[j][1] - truth[i][1]))
    return out, len(ut), len(det) - len(ud), len(truth) - len(ut)


def evals(det, truth):
    pairs, tp, fp, fn = match_global(det, truth, 6.0)
    _, tp3, _, fn3 = match_global(det, truth, 3.0)
    P = tp / max(tp + fp, 1e-9)
    R = tp / max(tp + fn, 1e-9)
    return {
        "n_truth": len(truth), "n_det": len(det), "tp": tp, "fp": fp, "fn": fn,
        "P": round(P, 4), "R": round(R, 4),
        "F1": round(2 * P * R / max(P + R, 1e-9), 4),
        "FDR": round(fp / max(tp + fp, 1e-9), 4),
        "R_within_3s": round(tp3 / max(tp3 + fn3, 1e-9), 4),
    }


def read_event_xy(path):
    rows = read_csv_rows(path)
    return np.array([[float(r["t"]), float(r["dp"])] for r in rows], dtype=float) if rows else np.zeros((0, 2))


def stage_events():
    lp = os.path.join(LOG_DIR, "event_parity.log")
    with open(lp, "w", encoding="utf-8") as fh:
        fh.write(f"static embedded event detection SIL @ {now_str()}\n")
    t0 = time.time()
    sessions = ["PM_1127_A", "PM_1127_B"]
    modes = ["ms", "cusum", "transient", "vote2", "vote3"]
    parity_rows, metric_rows = [], []
    det_by = {}
    for sid in sessions:
        s1 = os.path.join(DATA_DIR, "events", f"{sid}_1hz.csv")
        s5 = os.path.join(DATA_DIR, "events", f"{sid}_5hz.csv")
        for mode in modes:
            c_out = os.path.join(TMP_DIR, f"cevents_{sid}_{mode}.csv")
            r = run_cmd([CLI, "events", "--series1hz", s1, "--series5hz", s5,
                         "--mode", mode, "--out", c_out], cwd=PKG_ROOT)
            expected = read_event_xy(os.path.join(DATA_DIR, "events", f"expected_{sid}_{mode}.csv"))
            c_arr = read_event_xy(c_out) if (r["rc"] == 0 and os.path.exists(c_out)) else np.zeros((0, 2))
            n_py, n_c = len(expected), len(c_arr)
            if n_py == n_c and n_py > 0:
                max_dt = float(np.max(np.abs(expected[:, 0] - c_arr[:, 0])))
                # dp 按最近时间匹配（允许少数事件幅值因 float32 有差异；真值指标作为主判据）
                dd = []
                for row in c_arr:
                    j = int(np.argmin(np.abs(expected[:, 0] - row[0])))
                    if abs(expected[j, 0] - row[0]) <= 0.5:
                        dd.append(abs(expected[j, 1] - row[1]))
                max_ddp = float(max(dd)) if dd else 0.0
                mean_ddp = float(np.mean(dd)) if dd else 0.0
            elif n_py == n_c == 0:
                max_dt = max_ddp = mean_ddp = 0.0
            else:
                max_dt = max_ddp = mean_ddp = float("inf")
            det_by[(sid, mode)] = c_arr
            with open(lp, "a", encoding="utf-8") as fh:
                fh.write(f"[{sid}][{mode}] n_ref={n_py} n_c={n_c} max_dt={max_dt:.3e} "
                         f"max_ddp_nearest={max_ddp:.3f} mean_ddp={mean_ddp:.3f} rc={r['rc']} "
                         f"wall={r['elapsed_s']:.3f}s\n")
        for tag in ("standard", "expanded"):
            truth = read_event_xy(os.path.join(DATA_DIR, "events", f"truth_{sid}_{tag}.csv")).tolist()
            for mode in modes:
                det_c = det_by[(sid, mode)].tolist()
                det_py = read_event_xy(os.path.join(DATA_DIR, "events",
                                                    f"expected_{sid}_{mode}.csv")).tolist()
                mc, mp = evals(det_c, truth), evals(det_py, truth)
                metric_diff = max(abs(mc[k] - mp[k]) for k in ("P", "R", "FDR", "R_within_3s"))
                metric_ok = metric_diff <= (1e-6 if mode in ("vote2", "vote3") else 0.01)
                metric_rows.append({
                    "session": sid, "truth": tag, "mode": mode,
                    "n_truth": mc["n_truth"], "n_det": mc["n_det"],
                    "tp": mc["tp"], "fp": mc["fp"], "fn": mc["fn"],
                    "P": mc["P"], "R": mc["R"], "F1": mc["F1"], "FDR": mc["FDR"],
                    "R_within_3s": mc["R_within_3s"],
                    "py_P": mp["P"], "py_R": mp["R"], "py_FDR": mp["FDR"],
                    "metric_max_diff": round(float(metric_diff), 6),
                    "match_py": int(metric_ok),
                })
    # parity summary rows aggregated per session/mode
    for sid in sessions:
        for mode in modes:
            c_arr = det_by[(sid, mode)]
            expected = read_event_xy(os.path.join(DATA_DIR, "events", f"expected_{sid}_{mode}.csv"))
            counts_ok = (len(c_arr) == len(expected))
            if counts_ok and len(c_arr) > 0:
                max_dt = float(np.max(np.abs(expected[:, 0] - c_arr[:, 0])))
                dd = [abs(expected[int(np.argmin(np.abs(expected[:, 0] - row[0]))), 1] - row[1])
                      for row in c_arr if np.min(np.abs(expected[:, 0] - row[0])) <= 0.5]
                max_ddp = float(max(dd)) if dd else 0.0
            else:
                max_dt = 0.0 if counts_ok else float("inf")
                max_ddp = 0.0 if counts_ok else float("inf")
            mvals = [m for m in metric_rows if m["session"] == sid and m["truth"] == "standard"
                     and m["mode"] == mode]
            metric_ok = all(m["match_py"] == 1 for m in mvals)
            if mode in ("vote2", "vote3"):
                passed = counts_ok and max_dt <= EVENT_T_TOL and metric_ok
            else:
                passed = metric_ok
            parity_rows.append({
                "session": sid, "mode": mode, "n_ref": len(expected), "n_c": len(c_arr),
                "counts_equal": int(counts_ok),
                "max_time_err_s": "%.6e" % max_dt, "max_dp_err_w_nearest": "%.4f" % max_ddp,
                "metrics_match": int(metric_ok), "pass": int(passed),
            })
    write_csv(os.path.join(RES_DIR, "event_parity.csv"), parity_rows)
    write_csv(os.path.join(RES_DIR, "event_metrics_c.csv"), metric_rows)
    merged = {}
    for tag in ("standard", "expanded"):
        merged[tag] = {}
        for mode in modes:
            rr = [m for m in metric_rows if m["truth"] == tag and m["mode"] == mode]
            tp = sum(m["tp"] for m in rr); fp = sum(m["fp"] for m in rr); fn = sum(m["fn"] for m in rr)
            P = tp / max(tp + fp, 1e-9); R = tp / max(tp + fn, 1e-9)
            r3 = sum(m["R_within_3s"] * m["n_truth"] for m in rr)
            ntr = sum(m["n_truth"] for m in rr)
            merged[tag][mode] = {
                "n_truth": ntr, "tp": tp, "fp": fp, "fn": fn,
                "P": round(P, 4), "R": round(R, 4),
                "F1": round(2 * P * R / max(P + R, 1e-9), 4),
                "FDR": round(fp / max(tp + fp, 1e-9), 4),
                "R_within_3s": round(r3 / max(ntr, 1), 4),
            }
    parity_fail = sum(1 for x in parity_rows if x["pass"] == 0)
    match_fail = sum(1 for x in metric_rows if x["match_py"] == 0)
    tgt_ok = (merged["standard"]["vote2"]["R"] >= 0.95 and merged["standard"]["vote2"]["FDR"] <= 0.05 and
              merged["standard"]["vote3"]["R"] >= 0.95 and merged["standard"]["vote3"]["FDR"] <= 0.05)
    event_opt_match = None
    eo_path = os.path.join(PKG_ROOT, "outputs", "metrics", "event_opt.json")
    if os.path.exists(eo_path):
        eo = json.load(open(eo_path, encoding="utf-8"))
        ms_ = eo.get("merged", {}).get("standard", {})
        event_opt_match = True
        for mode, key in (("vote2", "ms_transient_opt"), ("vote3", "vote3_opt")):
            ref = ms_.get(key)
            if ref:
                for k in ("P", "R", "FDR", "R_within_3s"):
                    if abs(merged["standard"][mode][k] - ref[k]) > 0.002:
                        event_opt_match = False
    ok = (parity_fail == 0 and match_fail == 0 and tgt_ok and
          (event_opt_match is not False or event_opt_match is None))
    detail = (f"cases={len(parity_rows)} parity_fail={parity_fail} metric_mismatch={match_fail} "
              f"std vote2 P={merged['standard']['vote2']['P']} R={merged['standard']['vote2']['R']} "
              f"FDR={merged['standard']['vote2']['FDR']} | vote3 P={merged['standard']['vote3']['P']} "
              f"R={merged['standard']['vote3']['R']} FDR={merged['standard']['vote3']['FDR']} "
              f"targets_met={tgt_ok} event_opt_match={event_opt_match}")
    with open(lp, "a", encoding="utf-8") as fh:
        fh.write("SUMMARY " + detail + "\n")
        fh.write("MERGED " + json.dumps(merged, ensure_ascii=False) + "\n")
    st = stage("events", ok, detail, time.time() - t0, "logs/event_parity.log")
    return st, {"parity_rows": parity_rows, "metric_rows": metric_rows, "merged": merged,
                "parity_fail": parity_fail, "metric_mismatch": match_fail, "targets_met": tgt_ok,
                "event_opt_match": event_opt_match}


# ============================================================ 7 edge

def stage_edge():
    lp = os.path.join(LOG_DIR, "edge_cases.log")
    with open(lp, "w", encoding="utf-8") as fh:
        fh.write(f"edge cases @ {now_str()}\n")
    cases = read_csv_rows(os.path.join(DATA_DIR, "edge", "cases.csv"))
    rows = []
    t0 = time.time()
    qual = {
        "edge_sine_inphase": lambda f: abs(f["pf"] - 1.0) < 0.03 and abs(f["abs_pf"]) > 0.98,
        "edge_sine_quad": lambda f: abs(f["abs_pf"]) < 0.05 and f["q_over_s"] > 0.9,
        "edge_harm3": lambda f: 0.25 < f["h3_ratio"] < 0.35 and 0.25 < f["thd_i"] < 0.40 and
        f["h3_cos"] < -0.90 and -0.35 < f["h3_sin"] < -0.25,
        "edge_zero": lambda f: abs(f["pf"]) < 1e-9 and abs(f["vi_major"]) < 1e-9 and
        abs(f["vi_aspect"]) < 1e-9,
    }
    names = list(CP.PHASE_FEATURE_NAMES)
    for c in cases:
        vp = os.path.join(DATA_DIR, "edge", c["v_bin"])
        ip = os.path.join(DATA_DIR, "edge", c["i_bin"])
        out_json = os.path.join(TMP_DIR, f"edge_{c['name']}.json")
        r = run_cmd([CLI, "features", "--vbin", vp, "--ibin", ip, "--n", c["n"], "--out", out_json],
                    cwd=PKG_ROOT)
        ok = False; detail = f"rc={r['rc']}"
        if r["rc"] == 0 and os.path.exists(out_json):
            d = json.load(open(out_json, encoding="utf-8"))
            vals = d.get("features", {})
            finite = all(np.isfinite(float(x)) and abs(float(x)) <= 1e6 for x in vals.values())
            q_ok = qual[c["name"]](vals) if c["name"] in qual else True
            ok = finite and q_ok and len(vals) == len(names)
            detail = f"finite={finite} n_feat={len(vals)} qual={q_ok}"
        rows.append({"case": c["name"], "stage": "features", "rc": r["rc"],
                     "status": "PASS" if ok else "FAIL", "detail": detail,
                     "elapsed_ms": "%.2f" % (r["elapsed_s"] * 1000)})
        with open(lp, "a", encoding="utf-8") as fh:
            fh.write(f"[features] {c['name']}: {detail}\n")
        for mk in ("all21", "multiload"):
            pj = os.path.join(TMP_DIR, f"edge_{c['name']}_{mk}.json")
            ra = run_cmd([CLI, "analyze", "--vbin", vp, "--ibin", ip, "--n", c["n"],
                          "--model", mk, "--out", pj], cwd=PKG_ROOT)
            ok2 = False; det2 = f"rc={ra['rc']}"
            if ra["rc"] == 0 and os.path.exists(pj):
                dd = json.load(open(pj, encoding="utf-8"))
                probs = dd.get("probs", {})
                ps = sum(float(v) for v in probs.values())
                base_acc = bool(dd.get("base_accepted", False))
                guard_en = bool(dd.get("guard_enabled", False))
                guard_acc = bool(dd.get("guard_accepted", False))
                if mk == "multiload":
                    guard_good = (guard_en and
                                  guard_acc == (float(dd.get("guard_score")) >=
                                                float(dd.get("guard_threshold"))) and
                                  bool(dd.get("accepted")) == (base_acc and guard_acc))
                else:
                    guard_good = (not guard_en) and bool(dd.get("accepted")) == base_acc
                good = (dd.get("decision") in (["REJECT"] + ["ACCEPT:" + k for k in probs.keys()]) and
                        abs(ps - 1.0) < 1e-5 and np.isfinite(float(dd.get("score", float("nan")))) and
                        bool(dd.get("accepted")) == (dd.get("decision") != "REJECT") and guard_good)
                ok2 = good
                det2 = (f"decision={dd.get('decision')} base_acc={base_acc} guard_en={guard_en} "
                        f"guard_acc={guard_acc} score={dd.get('score')} "
                        f"guard_score={dd.get('guard_score')} probsum={ps:.6f}")
            rows.append({"case": c["name"], "stage": f"analyze_{mk}", "rc": ra["rc"],
                         "status": "PASS" if ok2 else "FAIL", "detail": det2,
                         "elapsed_ms": "%.2f" % (ra["elapsed_s"] * 1000)})
            with open(lp, "a", encoding="utf-8") as fh:
                fh.write(f"[analyze_{mk}] {c['name']}: {det2}\n")
    e0v = os.path.join(DATA_DIR, "edge", cases[0]["v_bin"])
    e0i = os.path.join(DATA_DIR, "edge", cases[0]["i_bin"])
    s1 = os.path.join(DATA_DIR, "events", "PM_1127_A_1hz.csv")
    s5 = os.path.join(DATA_DIR, "events", "PM_1127_A_5hz.csv")
    negatives = [
        ("neg_missing_bin", [CLI, "features", "--vbin", os.path.join(TMP_DIR, "no_such_v.bin"),
                             "--ibin", e0i], 2),
        ("neg_bad_model", [CLI, "analyze", "--vbin", e0v, "--ibin", e0i, "--model", "bad_model"], 2),
        ("neg_bad_mode", [CLI, "events", "--series1hz", s1, "--series5hz", s5, "--mode", "bad_mode",
                          "--out", os.path.join(TMP_DIR, "bad_mode.csv")], 2),
        ("neg_missing_args", [CLI, "features"], 2),
    ]
    for nm, cmd, expect_rc in negatives:
        r = run_cmd(cmd, cwd=PKG_ROOT)
        ok = (r["rc"] == expect_rc)
        rows.append({"case": nm, "stage": "cli_negative", "rc": r["rc"],
                     "status": "PASS" if ok else "FAIL",
                     "detail": f"expected_rc={expect_rc} stderr={r['stderr'].strip()[:80]}",
                     "elapsed_ms": "%.2f" % (r["elapsed_s"] * 1000)})
        with open(lp, "a", encoding="utf-8") as fh:
            fh.write(f"[cli_negative] {nm}: rc={r['rc']} expected={expect_rc}\n")
    write_csv(os.path.join(RES_DIR, "edge_cases_results.csv"), rows)
    nfail = sum(1 for x in rows if x["status"] != "PASS")
    ok = nfail == 0
    detail = f"checks={len(rows)} fail={nfail}"
    with open(lp, "a", encoding="utf-8") as fh:
        fh.write("SUMMARY " + detail + "\n")
    st = stage("edge", ok, detail, time.time() - t0, "logs/edge_cases.log")
    return st, {"rows": rows, "nfail": nfail}


# ============================================================ 8 resources

def parse_size_output(text):
    """解析 GNU size 输出：每行 filename 前的 text/data/bss。"""
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 6 and parts[0].isdigit():
            out[parts[5]] = {"text": int(parts[0]), "data": int(parts[1]), "bss": int(parts[2])}
    return out


def parse_objdump_sections(text):
    sec = {}
    for line in text.splitlines():
        m = re.match(r"^\s*\d+\s+(\.\S+)\s+([0-9a-fA-F]+)\s+", line)
        if m:
            sec[m.group(1)] = int(m.group(2), 16)
    return sec


def stage_resources():
    lp = os.path.join(LOG_DIR, "resources.log")
    with open(lp, "w", encoding="utf-8") as fh:
        fh.write(f"static resource footprint verification @ {now_str()}\n")
    t0 = time.time()
    make = shutil.which("mingw32-make") or shutil.which("make")
    if make:
        run_cmd([make, "footprint"], cwd=FW_ROOT, log_path=lp)
    # CLI 自报告静态上下文组成
    r_fp = run_cmd([CLI, "footprint"], cwd=PKG_ROOT, log_path=lp)
    cli_fp = json.loads(r_fp["stdout"].strip())
    # size 输出（保守：包含 PE/CRT 运行时）
    obj_files = ["build/obj/nilm_context.o", "build/obj/nilm_features.o", "build/obj/nilm_knn.o",
                 "build/obj/nilm_events.o", "build/obj/nilm_model_data.o"]
    r_size = run_cmd(["size", "build/footprint.exe"] + obj_files, cwd=FW_ROOT, log_path=lp)
    sizes = parse_size_output(r_size["stdout"])
    fp_size = None
    for k, v in sizes.items():
        if k.endswith("footprint.exe"):
            fp_size = v
    r_od = run_cmd(["objdump", "-h", "build/footprint.exe"], cwd=FW_ROOT, log_path=lp)
    secs = parse_objdump_sections(r_od["stdout"])
    flash_objdump = sum(secs.get(s, 0) for s in (".text", ".rdata", ".data"))
    flash_size_upper = (fp_size["text"] + fp_size["data"]) if fp_size else flash_objdump
    static_ram_size = (fp_size["data"] + fp_size["bss"]) if fp_size else (secs.get(".data", 0) + secs.get(".bss", 0))
    total_ram_est = static_ram_size + STACK_RESERVE
    # 无动态内存：源码令牌检查 + 目标文件未定义符号检查
    dyn_tokens = []
    pat = re.compile(r"\b(malloc|calloc|realloc|free)\s*\(")
    for root in ("src", "include"):
        d = os.path.join(FW_ROOT, root)
        for fn in sorted(os.listdir(d)):
            if fn.endswith((".c", ".h")):
                txt = open(os.path.join(d, fn), encoding="utf-8", errors="ignore").read()
                for mm in pat.finditer(txt):
                    dyn_tokens.append(f"{root}/{fn}:{mm.group(1)}")
    nm_out = ""
    nm = shutil.which("nm")
    if nm:
        r_nm = run_cmd([nm, "-u"] + [os.path.join(FW_ROOT, f) for f in obj_files],
                       cwd=FW_ROOT, log_path=lp)
        nm_out = r_nm["stdout"]
    dyn_syms = [ln.strip() for ln in nm_out.splitlines()
                if re.search(r"\b(malloc|calloc|realloc|free)$", ln.strip())]
    model_bytes_after = (765 * 16 + 1493 * 16 + 765 * 20) * 4
    baseline = {}
    bp = os.path.join(LEGACY_DIR, "footprint_baseline.json")
    if os.path.exists(bp):
        baseline = json.load(open(bp, encoding="utf-8"))
    info = {
        "limits": {"ram_bytes": RAM_LIMIT, "flash_bytes": FLASH_LIMIT, "stack_reserve_bytes": STACK_RESERVE},
        "after": {
            "context_bytes": cli_fp["ctx_bytes"],
            "io_bytes": cli_fp["io_bytes"], "workspace_bytes": cli_fp["workspace_bytes"],
            "ws_ms_bytes": cli_fp["ws_ms_bytes"], "ws_cu_bytes": cli_fp["ws_cu_bytes"],
            "ws_tr_bytes": cli_fp["ws_tr_bytes"], "ws_fusion_bytes": cli_fp["ws_fusion_bytes"],
            "event_lists_bytes": cli_fp["event_lists_bytes"],
            "footprint_exe_sections": secs,
            "footprint_exe_flash_load_bytes": flash_objdump,
            "footprint_exe_flash_upper_bytes": flash_size_upper,
            "footprint_exe_static_ram_bytes": static_ram_size,
            "ram_estimate_with_stack_bytes": total_ram_est,
            "ram_margin_bytes": RAM_LIMIT - total_ram_est,
            "flash_margin_bytes": FLASH_LIMIT - flash_size_upper,
            "objects": {k: v for k, v in sizes.items() if not k.endswith("footprint.exe")},
            "footprint_exe_size": fp_size,
            "model_prototype_bytes": model_bytes_after,
            "uses_malloc_sources": len(dyn_tokens) > 0,
            "dynamic_source_hits": dyn_tokens,
            "dynamic_symbol_hits": dyn_syms,
        },
        "before": baseline,
        "criteria": {
            "no_dynamic_memory": (len(dyn_tokens) == 0 and len(dyn_syms) == 0),
            "ram_under_100kB_with_8kB_stack": total_ram_est <= RAM_LIMIT,
            "flash_under_400kB": flash_size_upper <= FLASH_LIMIT,
            "context_under_92kB": cli_fp["ctx_bytes"] <= 92 * 1024,
        },
    }
    write_csv(os.path.join(RES_DIR, "object_sizes_after.csv"),
              [{"file": k, "text": v["text"], "data": v["data"], "bss": v["bss"]} for k, v in sizes.items()])
    with open(os.path.join(RES_DIR, "resources.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, ensure_ascii=False, indent=1)
    ok = all(info["criteria"].values())
    detail = (f"ctx={cli_fp['ctx_bytes']}B({cli_fp['ctx_bytes']/1024:.2f}kB) staticRAM={static_ram_size/1024:.2f}kB "
              f"+stack8kB={total_ram_est/1024:.2f}kB/{RAM_LIMIT/1024:.0f}kB | flash_upper={flash_size_upper/1024:.2f}kB/"
              f"{FLASH_LIMIT/1024:.0f}kB (objdump_load={flash_objdump/1024:.2f}kB) | no_malloc={info['criteria']['no_dynamic_memory']}")
    with open(lp, "a", encoding="utf-8") as fh:
        fh.write("SUMMARY " + detail + "\n" + json.dumps(info["criteria"], ensure_ascii=False) + "\n")
    st = stage("resources", ok, detail, time.time() - t0, "logs/resources.log")
    return st, info


# ============================================================ 8b target MCU cross build

def stage_target():
    lp = os.path.join(LOG_DIR, "target_mcu_build.log")
    t0 = time.time()
    with open(lp, "w", encoding="utf-8") as fh:
        fh.write(f"target MCU cross build (N32G455CEQ7, arm-none-eabi-gcc) @ {now_str()}\n")
    script = os.path.join(FW_ROOT, "target", "build_target.py")
    out_json = os.path.join(RES_DIR, "target_mcu_build.json")
    r = run_cmd([sys.executable, "-X", "utf8", script, "--out-json", out_json],
                cwd=PKG_ROOT, log_path=lp, timeout=600)
    info = {}
    if os.path.exists(out_json):
        info = json.load(open(out_json, encoding="utf-8"))
    summ = info.get("summary", {})
    ok = (r["rc"] == 0 and bool(summ.get("budget_fits")) and bool(summ.get("full_fits")) and
          bool(summ.get("no_dynamic_memory")))
    detail = (f"gcc={info.get('toolchain', {}).get('gcc', 'n/a')} | "
              f"Flash={summ.get('full_flash_used_bytes')}B ({summ.get('full_flash_used_bytes', 0)/1024:.2f}kB) | "
              f"RAM(incl. 8KB stack)={summ.get('full_ram_used_bytes')}B "
              f"({summ.get('full_ram_used_bytes', 0)/1024:.2f}kB) | "
              f"budget_400k100k_fits={summ.get('budget_fits')} full_512k144k_fits={summ.get('full_fits')}")
    with open(lp, "a", encoding="utf-8") as fh:
        fh.write("SUMMARY " + detail + "\n")
    st = stage("target_mcu", ok, detail, time.time() - t0, "logs/target_mcu_build.log")
    return st, info


# ============================================================ 9 benchmark + before/after

def stage_benchmark(manifest_rows, models):
    lp = os.path.join(LOG_DIR, "benchmark.log")
    with open(lp, "w", encoding="utf-8") as fh:
        fh.write(f"performance benchmark @ {now_str()}\n")
    t0 = time.time()
    benches = []
    # 3 代表片段 × 2 模型，bench-steady iters=2000
    per_cls = {}
    for m in manifest_rows:
        per_cls.setdefault(m["true_class"], m)
    pick_classes = ["LED照明", "空调", "洗衣机"]
    clips = [per_cls[c] for c in pick_classes if c in per_cls]
    if len(clips) < 3:
        clips = manifest_rows[:3]
    for cl in clips:
        for mk in ("multiload", "all21"):
            r = run_cmd([CLI, "bench-steady", "--vbin", cl["v_path"], "--ibin", cl["i_path"],
                         "--model", mk, "--iters", "2000"], cwd=PKG_ROOT, log_path=lp)
            try:
                j = json.loads(r["stdout"].strip())
            except Exception:  # noqa: BLE001
                j = {"error": r["stdout"] + r["stderr"]}
            j.update({"clip_stem": cl["clip_stem"], "true_class": cl["true_class"],
                      "wall_ms": round(r["elapsed_s"] * 1000.0, 2),
                      "wall_avg_us": round(r["elapsed_s"] * 1e6 / 2000.0, 2)})
            benches.append(j)
    # C events bench vote3 on both sessions
    ev_bench = []
    for sid in ("PM_1127_A", "PM_1127_B"):
        r = run_cmd([CLI, "bench-events", "--series1hz",
                     os.path.join(DATA_DIR, "events", f"{sid}_1hz.csv"), "--series5hz",
                     os.path.join(DATA_DIR, "events", f"{sid}_5hz.csv"), "--mode", "vote3",
                     "--iters", "10"], cwd=PKG_ROOT, log_path=lp)
        try:
            j = json.loads(r["stdout"].strip())
        except Exception:  # noqa: BLE001
            j = {"error": r["stdout"] + r["stderr"]}
        j["session"] = sid
        j["wall_ms"] = round(r["elapsed_s"] * 1000.0, 2)
        ev_bench.append(j)
    # Python 特征耗时（旧 104 维 vs 新 21/27 维），对同一批 58 原始片段
    py_times = {}
    for label, fn in (("old_python_104", "window"), ("new_python_21", "compact"),
                      ("new_python_27", "phase")):
        times = []
        for rep in range(2):
            tstart = time.perf_counter()
            for m in manifest_rows:
                v = np.fromfile(m["v_path"], dtype="<f8")
                cur = np.fromfile(m["i_path"], dtype="<f8")
                if fn == "window":
                    ST.window_features(v, cur, fs=C.FS)
                else:
                    _, vq = q_half_away(v, V_SCALE)
                    _, iq = q_half_away(cur, I_SCALE)
                    if fn == "compact":
                        CP.compact_features(vq, iq, fs=C.FS)
                    else:
                        CP.phase_features(vq, iq, fs=C.FS)
            times.append(time.perf_counter() - tstart)
        py_times[label] = {"clips": len(manifest_rows), "best_total_s": round(min(times), 4),
                           "avg_ms_per_clip": round(1000.0 * min(times) / len(manifest_rows), 3)}
    # 与旧版归档对比
    old_sil = {}
    old_sil_path = os.path.join(LEGACY_DIR, "firmware_sil", "results", "sil_summary.json")
    if os.path.exists(old_sil_path):
        old_sil = json.load(open(old_sil_path, encoding="utf-8"))
    old_tt = {}
    p = os.path.join(LEGACY_DIR, "metrics", "train_test.json")
    if os.path.exists(p):
        old_tt = json.load(open(p, encoding="utf-8"))
    new_tt = {}
    p = os.path.join(PKG_ROOT, "outputs", "metrics", "train_test.json")
    if os.path.exists(p):
        new_tt = json.load(open(p, encoding="utf-8"))
    old_off = {}
    p = os.path.join(LEGACY_DIR, "offline_predict", "summary.json")
    if os.path.exists(p):
        old_off = json.load(open(p, encoding="utf-8"))
    new_off = {}
    p = os.path.join(PKG_ROOT, "outputs", "offline_predict", "summary.json")
    if os.path.exists(p):
        new_off = json.load(open(p, encoding="utf-8"))
    # 训练/测试指标对比（映射 before/after；after 含 16 维主模型、20 维相位备选与混合守门）
    def pick_tt(tt, k):
        if not tt or "datasets" not in tt:
            return {}
        d = tt["datasets"].get(k)
        if not d:
            return {}
        mod = d.get("models", {}).get("knn_deploy", {})
        gcv = d.get("group_cv_5fold_knn", {})
        return {
            "test_acc": mod.get("test", {}).get("accuracy"),
            "val_acc": mod.get("val", {}).get("accuracy"),
            "group_cv_mean": gcv.get("accuracy_mean"),
            "group_cv_std": gcv.get("accuracy_std"),
            "open_threshold": (mod.get("open_set") or {}).get("threshold"),
            "selected_topk": d.get("selected_topk"),
            "input_dim": d.get("input_dim") or len(d.get("selected_features") or []),
            "selected_features": d.get("selected_features"),
        }
    train_cmp = {}
    for key_old, key_c, key_p, label in (("steady_all21", "steady_all21_compact",
                                          "steady_all21_phase27", "all21"),
                                         ("steady_multiload", "steady_multiload_compact",
                                          "steady_multiload_phase27", "multiload")):
        train_cmp[label] = {
            "before_104_top30": pick_tt(old_tt, key_old),
            "after_compact16": pick_tt(new_tt, key_c),
            "after_phase20_standalone": pick_tt(new_tt, key_p),
        }
    # 离线抽样（58 原始片段）：base 16 维 vs 混合守门（从 predictions.csv 重算）
    raw_scheme = {}
    pred_csv = os.path.join(PKG_ROOT, "outputs", "offline_predict", "predictions.csv")
    if os.path.exists(pred_csv):
        pr_rows = read_csv_rows(pred_csv)
        multi_cls = set(models["steady_multiload"]["classes"]) if models else set()
        is_multi = [r for r in pr_rows if r["true_class"] in multi_cls]
        out_scope = [r for r in pr_rows if r["true_class"] not in multi_cls]
        in_n = len(is_multi)
        n_all = len(pr_rows)
        def _raw_stats(rr, col, in_col=None):
            acc = [r for r in rr if str(r.get(col)) == "1"]
            corr_all = sum(1 for r in rr if r["multiload_pred"] == r["true_class"])
            corr_acc = sum(1 for r in acc if r["multiload_pred"] == r["true_class"])
            out_rej = sum(1 for r in out_scope if str(r.get(col)) == "0")
            in_acc = [r for r in is_multi if str(r.get(col)) == "1"]
            return {
                "n": len(rr),
                "top1_accuracy": round(corr_all / max(len(rr), 1), 4),
                "accept_rate": round(len(acc) / max(len(rr), 1), 4),
                "accepted_correct": corr_acc,
                "accepted_accuracy": round(corr_acc / max(len(acc), 1), 4),
                "out_of_scope_n": len(out_scope),
                "out_of_scope_reject_rate": round(out_rej / max(len(out_scope), 1), 4),
                "in_scope_n": in_n,
                "in_scope_accept_correct": round(
                    sum(1 for r in in_acc if r["multiload_pred"] == r["true_class"]) / max(in_n, 1), 4),
            }
        raw_scheme = {
            "compact16_base": _raw_stats(pr_rows, "multiload_base_accepted"),
            "hybrid_guard": _raw_stats(pr_rows, "multiload_accepted"),
        }
    # 20 维含谐波相位备选模型单独用于原始片段的开放集评估
    phase20_raw = {}
    ref_csv = os.path.join(DATA_DIR, "steady_raw_clips", "reference_features.csv")
    man_csv = os.path.join(DATA_DIR, "steady_raw_clips", "manifest.csv")
    if os.path.exists(ref_csv) and os.path.exists(man_csv):
        rr = read_csv_rows(ref_csv)
        mm = read_csv_rows(man_csv)
        names27 = list(CP.PHASE_FEATURE_NAMES)
        Xref = np.array([[float(r[n]) for n in names27] for r in rr])
        truth = [m["true_class"] for m in mm]
        gm = models["steady_multiload_phase20"]
        gp = DEP.predict_deploy(gm, Xref)
        multi_cls = set(gm["classes"])
        out_idx = [i for i, t in enumerate(truth) if t not in multi_cls]
        in_idx = [i for i, t in enumerate(truth) if t in multi_cls]
        acc_idx = [i for i in range(len(truth)) if bool(gp["accepted"][i])]
        top1_ok = sum(1 for i, t in enumerate(truth) if gp["top1_label"][i] == t)
        acc_corr = sum(1 for i in acc_idx if gp["top1_label"][i] == truth[i])
        phase20_raw = {
            "n": len(truth),
            "top1_accuracy": round(top1_ok / len(truth), 4),
            "accept_rate": round(len(acc_idx) / len(truth), 4),
            "accepted_accuracy": round(acc_corr / max(len(acc_idx), 1), 4),
            "out_of_scope_n": len(out_idx),
            "out_of_scope_reject_rate": round(
                sum(1 for i in out_idx if not bool(gp["accepted"][i])) / max(len(out_idx), 1), 4),
            "in_scope_n": len(in_idx),
            "in_scope_accept_correct": round(
                sum(1 for i in in_idx if bool(gp["accepted"][i]) and gp["top1_label"][i] == truth[i]) /
                max(len(in_idx), 1), 4),
        }
    bench_steady_vals = [b.get("avg_us") for b in benches if isinstance(b.get("avg_us"), (int, float))]
    c_static_avg_us = float(np.median(bench_steady_vals)) if bench_steady_vals else None
    c_static_wall_us = float(np.median([b.get("wall_avg_us") for b in benches
                                        if isinstance(b.get("wall_avg_us"), (int, float))])) if benches else None
    old_steady_cpu_ms = (old_sil.get("prediction_raw_clips", {}) or {}).get("cpu_ms_median", {}).get("all21", 14.0)
    compare = {
        "generated_by": "firmware/tests/run_sil.py",
        "feature_engineering": {
            "before": {"computed_dim": 104, "model_input_dim": 30, "selected": "Fisher Top-30 104维中",
                       "requires": ["6400-pt FFT", "STFT(256)", "db4 5层小波", "Hilbert 包络", "V-I 协方差几何 9维"]},
            "after": {"computed_dim": 27, "model_input_dim": 16, "guard_model_input_dim": 20,
                      "selected": "主分类器 Fisher Top-16(compact21)；20维相位备选/守门 Fisher Top-20(compact21+phase6)",
                      "requires": ["功率/电流标量", "128点整周期平均+2..15次谐波DFT(含复相位)",
                                   "V-I 协方差几何(长轴/短轴/纵横比)"]},
            "model_input_dim_reduction": "30 -> 16 (-46.7%); 提取特征 104 -> 21 (基础) / 27 (含相位扩展, -74.0%)",
            "flash_model_prototypes": {
                "before_bytes": (765 * 30 + 1493 * 30) * 8,
                "after_bytes": (765 * 16 + 1493 * 16 + 765 * 20) * 4,
                "reduction": "double 30维 -> float32 16维主模型 + float32 20维相位守门；541440 -> 205712 B (-62.0%)",
            },
        },
        "scheme": {
            "selected": "compact16 主分类器 + phase20 含谐波相位守门（multiload）；all21 仅 compact16",
            "alternatives": ["compact16 单独（开放集下降）", "phase20 单独（开放集 100% 但闭集 val/test/gcv 略降）",
                             "compact16 分类 + phase20 守门（最终选用：top1 不变、范围外拒识 100%、已接受准确率 100%）"],
            "raw_clips_multiload": {**raw_scheme, "phase20_standalone": phase20_raw},
            "guard_threshold": float(models["steady_multiload_phase20"]["open_set"]["threshold"]),
        },
        "accuracy_training": train_cmp,
        "accuracy_raw_clips": {
            "before_104": {
                "overall_top1": (old_off.get("models", {}).get("steady_all21", {}) or {}).get("overall", {}).get("top1_accuracy_all_truth"),
                "all21_test_top1": (old_off.get("models", {}).get("steady_all21", {}) or {}).get("all21_test", {}).get("top1_accuracy_all_truth"),
                "multiload_test_top1": (old_off.get("models", {}).get("steady_multiload", {}) or {}).get("multiload_test", {}).get("top1_accuracy_all_truth"),
                "multi_openset_outscope_reject": (old_off.get("models", {}).get("steady_multiload", {}) or {}).get("multiload_scope", {}).get("out_of_scope_reject_rate"),
            },
            "after_hybrid_guard": {
                "overall_top1": (new_off.get("models", {}).get("steady_all21", {}) or {}).get("overall", {}).get("top1_accuracy_all_truth"),
                "all21_test_top1": (new_off.get("models", {}).get("steady_all21", {}) or {}).get("all21_test", {}).get("top1_accuracy_all_truth"),
                "multiload_test_top1": (new_off.get("models", {}).get("steady_multiload", {}) or {}).get("multiload_test", {}).get("top1_accuracy_all_truth"),
                "multiload_test_accept_rate": (new_off.get("models", {}).get("steady_multiload", {}) or {}).get("multiload_test", {}).get("accept_rate"),
                "multiload_test_accepted_acc": (new_off.get("models", {}).get("steady_multiload", {}) or {}).get("multiload_test", {}).get("accepted_accuracy"),
                "multi_openset_outscope_reject": (new_off.get("models", {}).get("steady_multiload", {}) or {}).get("multiload_scope", {}).get("out_of_scope_reject_rate"),
            },
        },
        "accuracy_events": {
            "before_104_standard": ((old_sil.get("events", {}) or {}).get("merged", {}) or {}).get("standard", {}),
            "note": "紧凑特征不影响事件检测（事件链路输入为功率序列，无特征维度变化）；新 C 以 int16 0.5W 量化与 float32 静态运算复现同一指标",
        },
        "speed": {
            "python_features_ms_per_clip": py_times,
            "c_steady_bench": {
                "clips": [b.get("clip_stem") for b in benches],
                "avg_us_median": c_static_avg_us,
                "wall_avg_us_median_incl_process": c_static_wall_us,
                "runs": benches,
            },
            "c_steady_before_dynamic_ms_per_sample": old_steady_cpu_ms,
            "speedup_vs_old_c_estimated": round(float(old_steady_cpu_ms) * 1000.0 / c_static_avg_us, 1) if c_static_avg_us else None,
            "c_events_bench": ev_bench,
            "c_events_before_stage_wall_s_10_cases": 0.795,
        },
        "resources": {
            "before_dynamic_104": {
                "library_text_bytes_sum": 590404,
                "model_prototype_bytes_double": 541440,
                "dynamic_heap_peak_steady_bytes": 1265153,
                "dynamic_heap_peak_events_bytes": 1920232,
                "uses_malloc": True,
            },
            "after_static_hybrid": {
                "context_bytes": None,  # 稍后由 resources.json 补充
            },
        },
    }
    with open(os.path.join(RES_DIR, "benchmark_results.json"), "w", encoding="utf-8") as fh:
        json.dump({"c_steady": benches, "c_events": ev_bench, "python_features": py_times}, fh,
                  ensure_ascii=False, indent=1)
    with open(os.path.join(RES_DIR, "engineering_compare.json"), "w", encoding="utf-8") as fh:
        json.dump(compare, fh, ensure_ascii=False, indent=1)
    ok = (c_static_avg_us is not None and c_static_avg_us > 0 and
          all(isinstance(x.get("avg_ms"), (int, float)) for x in ev_bench))
    detail = (f"C steady median={c_static_avg_us:.2f} us/sample (old dynamic {old_steady_cpu_ms} ms) "
              f"speedup~{compare['speed']['speedup_vs_old_c_estimated']}x | "
              f"Python feature {py_times['old_python_104']['avg_ms_per_clip']:.2f} -> "
              f"{py_times['new_python_27']['avg_ms_per_clip']:.2f} ms/clip(27d) | "
              f"C events vote3 avg={np.mean([x.get('avg_ms', 0) for x in ev_bench]):.2f} ms")
    with open(lp, "a", encoding="utf-8") as fh:
        fh.write("SUMMARY " + detail + "\n")
        fh.write(json.dumps(benches + ev_bench + [py_times], ensure_ascii=False)[:2000] + "\n")
    st = stage("benchmark", ok, detail, time.time() - t0, "logs/benchmark.log")
    info = {"compare": compare, "c_steady_runs": benches, "c_events": ev_bench,
            "python_feature_times": py_times, "c_static_avg_us": c_static_avg_us}
    return st, info


# ============================================================ main

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--skip-generate", action="store_true")
    args = ap.parse_args(argv)
    global CLI, TEST_BIN, FP_BIN
    if os.path.exists(SIL_DIR):
        shutil.rmtree(SIL_DIR)
    for d in (LOG_DIR, RES_DIR, TMP_DIR):
        os.makedirs(d, exist_ok=True)
    start_all = time.time()
    PROCESS_LINES.clear()
    log("=" * 80)
    log("NILM 静态边端 C 算法 SIL 测试（27维特征 + 16维分类 + 20维相位守门）与工程化前后性能验证")
    log(f"package={PKG_ROOT}")
    log(f"python={sys.version.split()[0]} platform={platform.platform()}")
    log("limits: RAM=100kB, FLASH=400kB, no dynamic memory (static BSS only)")
    log("=" * 80)

    if args.skip_build:
        CLI = find_exe(["nilm_cli"]) or os.path.join(BUILD_DIR, "nilm_cli.exe")
        TEST_BIN = find_exe(["test_nilm"]) or os.path.join(BUILD_DIR, "test_nilm.exe")
        FP_BIN = find_exe(["footprint"]) or os.path.join(BUILD_DIR, "footprint.exe")
        gcc_ver = run_cmd(["gcc", "--version"])
        build_cmd = "skipped"
        build_ok = stage("build", os.path.exists(CLI) and os.path.exists(TEST_BIN) and os.path.exists(FP_BIN),
                         "skipped (existing binaries)", 0.0, "")
    else:
        build_ok, gcc_ver, build_cmd = stage_build()

    st_vec, vec_manifest = stage_vectors(skip=args.skip_generate)
    st_unit, unit_info = stage_unit()
    manifest_rows = load_clip_manifest()
    st_feat, feat_info, py_feats = stage_feature(manifest_rows)
    models = load_models()
    st_pc, pc_info = stage_pred_clips(manifest_rows, py_feats, models)
    st_ps, ps_info = stage_pred_split(models)
    st_ev, ev_info = stage_events()
    st_ed, ed_info = stage_edge()
    st_res, res_info = stage_resources()
    st_tgt, tgt_info = stage_target()
    st_bench, bench_info = stage_benchmark(manifest_rows, models)
    # 补充 resources 到对比文件
    compare_path = os.path.join(RES_DIR, "engineering_compare.json")
    if os.path.exists(compare_path):
        cmp = json.load(open(compare_path, encoding="utf-8"))
        cmp["resources"]["after_static_hybrid"] = {
            "context_bytes": res_info["after"]["context_bytes"],
            "workspace_bytes": res_info["after"]["workspace_bytes"],
            "io_bytes": res_info["after"]["io_bytes"],
            "footprint_exe_sections": res_info["after"]["footprint_exe_sections"],
            "flash_upper_bytes": res_info["after"]["footprint_exe_flash_upper_bytes"],
            "flash_load_bytes": res_info["after"]["footprint_exe_flash_load_bytes"],
            "static_ram_bytes": res_info["after"]["footprint_exe_static_ram_bytes"],
            "ram_estimate_with_8k_stack_bytes": res_info["after"]["ram_estimate_with_stack_bytes"],
            "ram_margin_bytes": res_info["after"]["ram_margin_bytes"],
            "flash_margin_bytes": res_info["after"]["flash_margin_bytes"],
            "model_prototype_bytes": res_info["after"]["model_prototype_bytes"],
            "uses_malloc": False,
            "criteria": res_info["criteria"],
        }
        cmp["accuracy_events"]["after_static_hybrid_standard"] = ev_info["merged"]["standard"]
        with open(compare_path, "w", encoding="utf-8") as fh:
            json.dump(cmp, fh, ensure_ascii=False, indent=1)

    criteria = {
        "build_strict_ok": bool(build_ok),
        "unit_tests_ok": bool(st_unit),
        "phase27_feature_parity_ok": bool(st_feat),
        "raw_clip_prediction_ok": bool(st_pc),
        "test_split_prediction_ok": bool(st_ps),
        "event_detection_ok": bool(st_ev),
        "edge_cases_ok": bool(st_ed),
        "resource_limits_ok": bool(st_res),
        "target_mcu_build_ok": bool(st_tgt),
        "benchmark_ok": bool(st_bench),
    }
    overall = all(criteria.values())
    env = {
        "generated_at": now_str(),
        "platform": platform.platform(), "machine": platform.machine(),
        "python": sys.version.split()[0],
        "gcc": gcc_ver["stdout"].splitlines()[0] if gcc_ver.get("stdout") else "",
        "build_cmd": build_cmd,
        "c_standard": "C99", "c_flags": "-std=c99 -Os -Wall -Wextra -Werror -pedantic",
        "exe": os.path.relpath(CLI, PKG_ROOT).replace("\\", "/"),
        "test_exe": os.path.relpath(TEST_BIN, PKG_ROOT).replace("\\", "/"),
        "footprint_exe": os.path.relpath(FP_BIN, PKG_ROOT).replace("\\", "/"),
    }
    summary = {
        "generated_by": "firmware/tests/run_sil.py",
        "verdict": "PASS" if overall else "FAIL",
        "criteria": criteria,
        "elapsed_s": round(time.time() - start_all, 2),
        "environment": env,
        "stages": STAGES,
        "build": {
            "feature_dim_computed": len(CP.PHASE_FEATURE_NAMES),
            "feature_dim_model": 16,
            "feature_dim_guard": 20,
            "compact21_features": list(CP.COMPACT_FEATURE_NAMES),
            "phase6_features": list(CP.PHASE_EXTRA_FEATURES),
            "features": list(CP.PHASE_FEATURE_NAMES),
        },
        "vectors": vec_manifest.get("datasets", {}),
        "unit": unit_info,
        "feature_parity": {
            "n_clips": feat_info["n_clips"], "n_points": feat_info["n_points"],
            "fail_points": feat_info["fail_points"], "max_abs_err": feat_info["max_abs_err"],
            "worst_feature": feat_info["worst_feature"],
            "worst_feature_max_abs_err": feat_info["worst_feature_max_abs_err"],
            "tolerance": feat_info["tolerance"], "clip_max": feat_info["clip_max"],
            "top_error_features": sorted(feat_info["summary_rows"],
                                         key=lambda x: -float(x["max_abs_err"]))[:10],
        },
        "prediction_raw_clips": {
            "n_pairs": len(pc_info["rows"]), "fail": pc_info["nfail"],
            "max_score_conf_diff": pc_info["max_diff"],
            "summary": pc_info["summary"],
            "cpu_ms_median": pc_info["cpu_ms_median"], "cpu_ms_mean": pc_info["cpu_ms_mean"],
            "cpu_ms_max": pc_info["cpu_ms_max"], "wall_ms_median": pc_info["wall_ms_median"],
        },
        "prediction_test_split": ps_info["summary"],
        "events": {
            "parity_fail": ev_info["parity_fail"],
            "metric_mismatch": ev_info["metric_mismatch"],
            "targets_met_standard_vote2_vote3": ev_info["targets_met"],
            "event_opt_json_match": ev_info["event_opt_match"],
            "merged": ev_info["merged"], "n_parity_cases": len(ev_info["parity_rows"]),
        },
        "edge_cases": {"checks": len(ed_info["rows"]), "fail": ed_info["nfail"]},
        "resources": res_info,
        "target_mcu": tgt_info,
        "benchmark": {
            "c_static_avg_us_median": bench_info["c_static_avg_us"],
            "c_steady_runs": bench_info["c_steady_runs"],
            "c_events": bench_info["c_events"],
            "python_feature_times": bench_info["python_feature_times"],
        },
        "artifacts": {
            "process_log": "firmware/sil/logs/sil_process.log",
            "logs_dir": "firmware/sil/logs", "results_dir": "firmware/sil/results",
            "test_vectors_dir": "firmware/tests/data",
            "summary_json": "firmware/sil/results/sil_summary.json",
            "resources_json": "firmware/sil/results/resources.json",
            "engineering_compare_json": "firmware/sil/results/engineering_compare.json",
            "benchmark_results_json": "firmware/sil/results/benchmark_results.json",
            "summary_csv": [
                "unit_test_results.csv", "feature_parity.csv", "feature_parity_summary.csv",
                "prediction_parity_clips.csv", "prediction_parity_testsplit_all21.csv",
                "prediction_parity_testsplit_multiload.csv", "event_parity.csv",
                "event_metrics_c.csv", "edge_cases_results.csv", "object_sizes_after.csv",
            ],
        },
    }
    sp = os.path.join(RES_DIR, "sil_summary.json")
    with open(sp, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)
    log("=" * 80)
    log(f"SIL VERDICT: {summary['verdict']}  elapsed={summary['elapsed_s']}s")
    log("criteria: " + json.dumps(criteria, ensure_ascii=False))
    log(f"summary -> {sp}")
    print(f"\nSIL {summary['verdict']}: {sum(criteria.values())}/{len(criteria)} criteria passed")
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
