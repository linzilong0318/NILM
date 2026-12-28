# -*- coding: utf-8 -*-
"""s49_offline_predict.py —— 离线抽样预测脚本（输入原始采集格式 .npz，输出逐样本决策）。

输入（原始采集格式）
--------------------
  - 单个 .npz 或目录（递归扫描 *.npz），键名与现场采集文件一致：
      timestamp + MCB{ch}_V + MCB{ch}_I   （单支路/多支路均可；多支路用 --channel 选择）
    或通用 V / I 键。
  - 若有 manifest（data/raw_format/manifest.csv 或 --manifest 指定）则读取真值与样本元数据，
    否则照常预测（truth 为空，不做准确率统计）。
  - 对长度恰好 1 s（6400 点）的片段直接提窗；更长原始流默认取中心 1 s 窗（--window-mode center），
    也可 --window-mode scan --stride-s 0.5 扫描全部窗口；不足 1 s 仍会计算（部分时频特征为 0）。

流程
----
  1) 读取原始格式 V/I → steady.window_features 提取 104 维稳态特征；
  2) 加载 outputs/models/*_knn_deploy.json 部署模型（与 C 端同一推理公式）；
  3) 每个模型输出 top1/top2/置信度/开放集距离分数/接受或拒识决策；
  4) 汇总准确率（已知且接受）、开放集决策统计，写 predictions.csv / decisions.csv / summary.json。

用法：
  python scripts/s49_offline_predict.py --input data/raw_format/clips
  python scripts/s49_offline_predict.py --input data/raw_format/clips/all21 --out outputs/offline_predict
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from nilm_jx import config as C  # noqa: E402
from nilm_jx.features import compact as CP  # noqa: E402
from nilm_jx.models import deploy as DEP  # noqa: E402

PKG_ROOT = C.CODE_ROOT
RAW_ROOT = os.path.join(PKG_ROOT, "data", "raw_format")
MODEL_ROOT = os.path.join(PKG_ROOT, "outputs", "models")
DEFAULT_OUT = os.path.join(C.OUTPUT_ROOT, "offline_predict")
DEFAULT_MANIFEST = os.path.join(RAW_ROOT, "manifest.csv")


def load_manifest(path):
    by_name, by_rel = {}, {}
    if not path or not os.path.exists(path):
        return by_name, by_rel
    with open(path, encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            by_name[os.path.basename(row["clip_file"])] = row
            by_rel[row["clip_file"].replace("\\", "/")] = row
    return by_name, by_rel


def find_manifest_row(npz_path, by_name, by_rel):
    ap = os.path.abspath(npz_path).replace("\\", "/")
    bn = os.path.basename(ap)
    if bn in by_name:
        return by_name[bn]
    # 相对 data/raw_format 的路径
    for root in (RAW_ROOT,):
        try:
            rel = os.path.relpath(ap, root).replace("\\", "/")
            if rel in by_rel:
                return by_rel[rel]
        except ValueError:
            pass
    return None


def read_vi(npz_path, channel=None):
    """从原始采集格式读取 (v, i, channel, timestamp)。"""
    with np.load(npz_path, allow_pickle=False) as z:
        keys = list(z.keys())
        vks = sorted([k for k in keys if k.startswith("MCB") and k.endswith("_V")])
        if vks:
            if channel is not None:
                want = f"MCB{int(channel)}_V"
                if want not in z:
                    raise ValueError(f"{npz_path} 无通道 {want}; 可用 {vks}")
                vk = want
            else:
                vk = vks[0]
            ch = vk[3:-2]   # MCB3_V -> 3
            if len(vks) > 1 and channel is None:
                # 多支路文件未指定通道：取第一个并在返回中标记（CLI 可显式 --channel）
                pass
            ik = f"MCB{ch}_I"
            if ik not in z:
                raise ValueError(f"{npz_path} 缺少对应电流键 {ik}")
            v = np.asarray(z[vk], dtype=np.float64)
            i = np.asarray(z[ik], dtype=np.float64)
        elif "V" in z and "I" in z:
            v = np.asarray(z["V"], dtype=np.float64)
            i = np.asarray(z["I"], dtype=np.float64)
            ch = "0"
        else:
            raise ValueError(f"{npz_path} 未找到原始采集 V/I 键，keys={keys}")
        ts = np.asarray(z["timestamp"], dtype=np.float64) if "timestamp" in z else None
    n = min(v.size, i.size)
    return v[:n], i[:n], ch, ts


def slice_windows(v, i, fs=C.FS, window_s=1.0, mode="auto", stride_s=0.5):
    """返回 [(start, v_win, i_win)]。"""
    win = int(round(window_s * fs))
    n = v.size
    if n <= win:
        return [(0, v, i)]
    if mode == "center":
        s = (n - win) // 2
        return [(s, v[s:s + win], i[s:s + win])]
    if mode == "first":
        return [(0, v[:win], i[:win])]
    # scan
    step = max(1, int(round(stride_s * fs)))
    out = []
    for s in range(0, n - win + 1, step):
        out.append((s, v[s:s + win], i[s:s + win]))
    return out


def extract_compact(v, i):
    """提取 27 维含谐波相位扩展紧凑特征（前 21 维为 compact 主模型特征；全部 27 维供相位守门/备选模型）。"""
    return CP.phase_features(v, i, fs=C.FS).reshape(1, -1)


def load_models(names=None):
    models = {}
    if not os.path.isdir(MODEL_ROOT):
        raise FileNotFoundError(MODEL_ROOT)
    for fn in sorted(os.listdir(MODEL_ROOT)):
        if not fn.endswith("_knn_deploy.json") or "_phase20_" in fn:
            continue
        name = fn.replace("_knn_deploy.json", "")
        if names and name not in names:
            continue
        models[name] = DEP.load_deploy_model(os.path.join(MODEL_ROOT, fn))
    if not models:
        raise RuntimeError("未找到部署模型 JSON，请先运行 scripts/s48_train_test.py")
    return models


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(RAW_ROOT, "clips"), help="原始采集格式 .npz 文件或目录")
    ap.add_argument("--manifest", default=DEFAULT_MANIFEST, help="片段真值清单 CSV（可不存在）")
    ap.add_argument("--models", default="steady_all21,steady_multiload", help="逗号分隔模型名；all 表示全部")
    ap.add_argument("--channel", type=int, default=None, help="多支路文件指定 MCB 通道号")
    ap.add_argument("--window-s", type=float, default=1.0)
    ap.add_argument("--window-mode", choices=["auto", "center", "first", "scan"], default="auto")
    ap.add_argument("--stride-s", type=float, default=0.5)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args(argv)
    t0 = time.time()
    os.makedirs(args.out, exist_ok=True)
    by_name, by_rel = load_manifest(args.manifest)
    want_models = None if args.models.strip() == "all" else [s.strip() for s in args.models.split(",") if s.strip()]
    models = load_models(want_models)
    model_names = sorted(models.keys())
    guard = None
    guard_path = os.path.join(MODEL_ROOT, "steady_multiload_phase20_knn_deploy.json")
    if "steady_multiload" in models and os.path.exists(guard_path):
        guard = DEP.load_deploy_model(guard_path)
    print(f"[offline] models: {model_names}" + (f" (+ phase20 guard for steady_multiload, thr={guard['open_set']['threshold']:.4f})" if guard else ""))
    inp = os.path.abspath(args.input)
    if os.path.isfile(inp):
        files = [inp]
        base = os.path.dirname(inp)
    else:
        files = []
        for root, _, fns in os.walk(inp):
            for fn in sorted(fns):
                if fn.lower().endswith(".npz"):
                    files.append(os.path.join(root, fn))
        files.sort()
        base = inp
    if not files:
        raise SystemExit(f"未找到 .npz 输入: {args.input}")
    print(f"[offline] input: {inp}  文件数={len(files)}")

    rows = []
    details = []
    n_windows = 0
    for fp in files:
        mrow = find_manifest_row(fp, by_name, by_rel)
        try:
            v, i, ch, ts = read_vi(fp, channel=args.channel)
        except Exception as exc:  # noqa: BLE001
            print(f"  [skip] {os.path.basename(fp)}: {exc}")
            continue
        wins = slice_windows(v, i, C.FS, args.window_s, args.window_mode, args.stride_s)
        for wi, (start, vw, iw) in enumerate(wins):
            X = extract_compact(vw, iw)
            row = {
                "clip_file": os.path.relpath(fp, base).replace("\\", "/") if os.path.isdir(args.input) else os.path.basename(fp),
                "window_index": wi,
                "window_start_sample": int(start),
                "n_samples": int(vw.size),
                "channel": ch,
                "true_class": mrow.get("true_class", "") if mrow else "",
                "dataset": mrow.get("dataset", "") if mrow else "",
                "split": mrow.get("split", "") if mrow else "",
                "sample_id": mrow.get("sample_id", "") if mrow else "",
            }
            det = {"clip_file": row["clip_file"], "window_index": wi, "true_class": row["true_class"],
                   "models": {}}
            for mn in model_names:
                # compact 主模型使用前 21 维特征（迁移到 27 维扩展向量后列索引不变）
                base_r = DEP.predict_deploy(models[mn], X[:, :21])
                top1 = base_r["top1_label"][0]
                top2 = base_r["top2_label"][0]
                conf = float(base_r["confidence"][0])
                score = float(base_r["score"][0])
                thr = float(base_r["threshold"])
                base_acc = bool(base_r["accepted"][0])
                guard_info = None
                acc = base_acc
                if mn == "steady_multiload" and guard is not None:
                    gr = DEP.predict_deploy(guard, X)
                    g_acc = bool(gr["accepted"][0])
                    guard_info = {
                        "score": round(float(gr["score"][0]), 6),
                        "threshold": round(float(gr["threshold"]), 6),
                        "accepted": g_acc,
                        "model_pred": gr["top1_label"][0],
                    }
                    acc = base_acc and g_acc
                decision = ("ACCEPT:" + top1) if acc else "REJECT"
                key = mn.replace("steady_", "")
                row.update({
                    f"{key}_pred": top1,
                    f"{key}_top2": top2,
                    f"{key}_conf": round(conf, 6),
                    f"{key}_score": round(score, 6),
                    f"{key}_threshold": round(thr, 6),
                    f"{key}_base_accepted": int(base_acc),
                    f"{key}_accepted": int(acc),
                    f"{key}_decision": decision,
                    f"{key}_correct": int(top1 == row["true_class"]) if row["true_class"] else "",
                })
                if guard_info is not None:
                    row.update({
                        f"{key}_guard_score": guard_info["score"],
                        f"{key}_guard_threshold": guard_info["threshold"],
                        f"{key}_guard_accepted": int(guard_info["accepted"]),
                        f"{key}_guard_model_pred": guard_info["model_pred"],
                    })
                top_order = np.argsort(base_r["probs"][0])[::-1][:3]
                det["models"][mn] = {
                    "top3": [{"class": models[mn]["classes"][int(j)],
                              "prob": round(float(base_r["probs"][0][int(j)]), 6)} for j in top_order],
                    "confidence": round(conf, 6), "score": round(score, 6),
                    "threshold": round(thr, 6), "base_accepted": base_acc,
                    "guard": guard_info,
                    "accepted": acc, "decision": decision,
                    "correct": bool(top1 == row["true_class"]) if row["true_class"] else None,
                }
            rows.append(row)
            details.append(det)
            n_windows += 1

    # ---------------- 输出 CSV / JSON
    cols = list(rows[0].keys()) if rows else []
    pred_csv = os.path.join(args.out, "predictions.csv")
    with open(pred_csv, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(args.out, "decisions.json"), "w", encoding="utf-8") as fh:
        json.dump(details, fh, ensure_ascii=False, indent=1)

    # ---------------- 指标汇总
    def summarize(model_name, subset_marker=None):
        rows_s = [r for r in rows if not subset_marker or subset_marker(r)]
        if not rows_s:
            return None
        key = model_name.replace("steady_", "")
        truth = [r for r in rows_s if r["true_class"]]
        accepted = [r for r in rows_s if r[f"{key}_accepted"] == 1]
        correct = [r for r in rows_s if r[f"{key}_pred"] == r["true_class"]] if truth else []
        corr_acc = [r for r in accepted if r["true_class"] and r[f"{key}_pred"] == r["true_class"]]
        out = {
            "n_windows": len(rows_s),
            "n_with_truth": len(truth),
            "accepted": len(accepted),
            "rejected": len(rows_s) - len(accepted),
            "accept_rate": round(len(accepted) / len(rows_s), 4),
            "top1_accuracy_all_truth": round(len(correct) / len(truth), 4) if truth else None,
            "accepted_correct": len(corr_acc),
            "accepted_accuracy": round(len(corr_acc) / max(len(accepted), 1), 4) if accepted else None,
            "open_set_accuracy": round(
                (len(corr_acc) + sum(1 for r in rows_s if r["true_class"] and r[f"{key}_accepted"] == 0)) /
                max(len(truth), 1), 4) if truth else None,
        }
        return out

    summary = {
        "generated_by": "scripts/s49_offline_predict.py",
        "input": os.path.relpath(inp, PKG_ROOT).replace("\\", "/") if inp.startswith(PKG_ROOT) else inp,
        "n_files": len(files), "n_windows": n_windows,
        "guard": ({"model": "steady_multiload_phase20_knn_deploy.json",
                   "features": "phase27", "threshold": float(guard["open_set"]["threshold"]),
                   "rule": "ACCEPT iff compact16 accepted AND phase20 guard accepted"}
                  if guard is not None else None),
        "models": {},
        "elapsed_s": None,
    }
    all21_classes = set(models.get("steady_all21", {}).get("classes", []))
    multi_classes = set(models.get("steady_multiload", {}).get("classes", []))
    for mn in model_names:
        key = mn.replace("steady_", "")
        entry = {"overall": summarize(mn)}
        # 按来源数据集/划分拆分
        for tag in ("all21", "multiload"):
            for sp in ("train", "val", "test"):
                s = summarize(mn, lambda r, t=tag, s_=sp: r["dataset"] == t and r["split"] == s_)
                if s:
                    entry[f"{tag}_{sp}"] = s
        # 多负载模型额外统计：真值属于多负载 11 类的片段 vs 范围外类
        truth_rows = [r for r in rows if r["true_class"]]
        if mn == "steady_multiload" and truth_rows:
            in_scope = [r for r in truth_rows if r["true_class"] in multi_classes]
            out_scope = [r for r in truth_rows if r["true_class"] not in multi_classes]
            entry["multiload_scope"] = {
                "in_scope_n": len(in_scope),
                "in_scope_accept_acc": round(
                    sum(1 for r in in_scope if r["multiload_accepted"] == 1 and r["multiload_pred"] == r["true_class"]) /
                    max(len(in_scope), 1), 4),
                "out_of_scope_n": len(out_scope),
                "out_of_scope_reject_rate": round(
                    sum(1 for r in out_scope if r["multiload_accepted"] == 0) / max(len(out_scope), 1), 4)
                if out_scope else None,
            }
        if mn == "steady_all21" and truth_rows:
            entry["all21_scope"] = {
                "in_scope_n": len(truth_rows),
                "accept_and_correct": round(
                    sum(1 for r in truth_rows if r["all21_accepted"] == 1 and r["all21_pred"] == r["true_class"]) /
                    max(len(truth_rows), 1), 4),
            }
        summary["models"][mn] = entry
    summary["elapsed_s"] = round(time.time() - t0, 2)
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=1)

    # 控制台摘要
    print(f"[offline] windows={n_windows} -> {pred_csv}")
    for mn in model_names:
        e = summary["models"][mn]
        o = e["overall"]
        print(f"  {mn}: overall top1={o['top1_accuracy_all_truth']} accept_rate={o['accept_rate']} "
              f"accepted_acc={o['accepted_accuracy']}")
        for tag in ("all21_test", "multiload_test"):
            if tag in e:
                v = e[tag]
                print(f"    {tag:14s} n={v['n_windows']:3d} top1={v['top1_accuracy_all_truth']} "
                      f"accept_rate={v['accept_rate']} accepted_acc={v['accepted_accuracy']}")
        if "multiload_scope" in e:
            print(f"    multiload_scope: {e['multiload_scope']}")
    print(f"[offline] summary -> {os.path.join(args.out, 'summary.json')}  elapsed={summary['elapsed_s']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
