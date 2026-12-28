# -*- coding: utf-8 -*-
"""S00 · 数据集盘点（NILM-JiaXing）

目标：在不加载大数据的前提下，快速盘点：
  1) 各采集批次的目录、npz 文件数、体积
  2) 单负载切分片段的类别、时长、采样率
  3) 多负载批次的通道组织（manifest）与事件真值（analysis_*.json）
输出：outputs/inventory.json + 控制台表格
"""
import os
import sys
import glob
import json
import numpy as np

ROOT = os.environ.get("NILM_DATA_ROOT", r"F:\Project\NILM\Data\NILM-JiaXing")
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
os.makedirs(OUT, exist_ok=True)
if not os.path.isdir(ROOT):
    raise SystemExit(f"[s00] 未找到原始数据目录 {ROOT}；请设置环境变量 NILM_DATA_ROOT 后重试")


def human(nbytes):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if nbytes < 1024:
            return f"{nbytes:.1f}{unit}"
        nbytes /= 1024.0
    return f"{nbytes:.1f}PB"


def dir_summary(path):
    npz = glob.glob(os.path.join(path, "**", "*.npz"), recursive=True)
    size = sum(os.path.getsize(f) for f in npz)
    return {"npz_count": len(npz), "npz_bytes": size}


def scan_single_load():
    sl = os.path.join(ROOT, "单负载切分")  # fallback
    sl = os.path.join(ROOT, "NILM_嘉兴(切分)", "单负载切分")
    rows = []
    for f in sorted(glob.glob(os.path.join(sl, "*.npz"))):
        with np.load(f, allow_pickle=True) as z:
            keys = list(z.keys())
            ts = z["timestamp"]
            dur = float(ts[-1] - ts[0]) if ts.size > 1 else 0.0
            fs = (ts.size - 1) / dur if dur > 0 else float("nan")
            rows.append({
                "file": os.path.basename(f),
                "path": f,
                "n": int(ts.size),
                "duration_s": round(dur, 3),
                "fs_est": round(fs, 2),
                "keys": keys,
                "bytes": os.path.getsize(f),
            })
    return rows


def scan_multiload_split():
    ml = os.path.join(ROOT, "NILM_嘉兴(切分)", "多负载切分")
    out = {}
    if not os.path.isdir(ml):
        return out
    for d in sorted(os.listdir(ml)):
        dd = os.path.join(ml, d)
        if not os.path.isdir(dd):
            continue
        files = sorted(glob.glob(os.path.join(dd, "*.npz")))
        out[d] = {
            "npz_count": len(files),
            "bytes": sum(os.path.getsize(f) for f in files),
            "files": [os.path.basename(f) for f in files],
        }
    return out


def scan_analysis_truth():
    """解析各批次的 analysis_*.json：事件真值 + 稳态功率标注"""
    res = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "**", "analysis_*.json"), recursive=True)):
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            res[f] = {"error": str(e)}
            continue
        res[f] = {
            "scenario": d.get("scenario"),
            "fs": d.get("fs"),
            "n_events": len(d.get("events", [])),
            "n_steady": len(d.get("steady", [])),
            "summary": d.get("summary"),
            "events": d.get("events", []),
            "steady": d.get("steady", []),
            "raw_windows": [w for w in d.get("npz", [])],
        }
    return res


def scan_manifests():
    res = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "**", "manifest_*.json"), recursive=True)):
        try:
            d = json.load(open(f, encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            res[f] = {"error": str(e)}
            continue
        res[f] = {
            "session_start": d.get("session_start"),
            "fs": d.get("fs"),
            "channels": d.get("channels"),
            "synthesis": d.get("synthesis"),
            "n_splits": len(d.get("splits", [])),
            "v_scale": d.get("v_scale"),
            "i_scale": d.get("i_scale"),
        }
    return res


def main():
    print("=" * 90)
    print("NILM-JiaXing 数据集盘点")
    print("=" * 90)

    print("\n[1] 顶层目录")
    dirs = {}
    for d in sorted(os.listdir(ROOT)):
        p = os.path.join(ROOT, d)
        if os.path.isdir(p):
            s = dir_summary(p)
            dirs[d] = s
            print(f"  {d:42s} npz={s['npz_count']:4d}  {human(s['npz_bytes']):>8s}")

    print("\n[2] 单负载切分片段")
    single = scan_single_load()
    print(f"  {'file':34s} {'n':>9s} {'dur(s)':>8s} {'fs':>7s}  keys")
    for r in single:
        print(f"  {r['file']:34s} {r['n']:9d} {r['duration_s']:8.1f} {r['fs_est']:7.0f}  {','.join(r['keys'])}")
    print(f"  合计 {len(single)} 个片段, {human(sum(r['bytes'] for r in single))}")

    print("\n[3] 多负载切分目录")
    multi = scan_multiload_split()
    for k, v in multi.items():
        print(f"  {k:34s} npz={v['npz_count']:3d}  {human(v['bytes']):>8s}")

    print("\n[4] analysis_*.json（事件真值）")
    truth = scan_analysis_truth()
    for k, v in truth.items():
        rel = os.path.relpath(k, ROOT)
        if "error" in v:
            print(f"  {rel}: ERROR {v['error']}")
            continue
        print(f"  {rel}\n      scenario={v['scenario']} fs={v['fs']} events={v['n_events']} steady={v['n_steady']}")

    print("\n[5] manifest")
    mf = scan_manifests()
    for k, v in mf.items():
        rel = os.path.relpath(k, ROOT)
        if "error" in v:
            print(f"  {rel}: ERROR {v['error']}")
            continue
        chs = ",".join(
            f"{c.get('id')}:{c.get('name')}({c.get('role', '?')})" for c in (v["channels"] or [])
            if isinstance(c, dict)
        )
        print(f"  {rel}\n      fs={v['fs']} splits={v['n_splits']}\n      {chs}")

    payload = {
        "root": ROOT,
        "dirs": dirs,
        "single_load": single,
        "multiload_split": multi,
        "analysis_truth": truth,
        "manifests": mf,
    }
    out = os.path.join(OUT, "inventory.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2)
    print(f"\n→ 已保存 {out} ({human(os.path.getsize(out))})")

    # 事件真值汇总 CSV
    rows = []
    for k, v in truth.items():
        if "error" in v:
            continue
        sess = os.path.relpath(os.path.dirname(os.path.dirname(k)), ROOT)
        for e in v["events"]:
            rows.append({
                "session": sess,
                "scenario": v["scenario"],
                "device": e.get("device"),
                "cid": e.get("cid"),
                "rec": e.get("rec"),
                "det": e.get("det"),
                "err_s": e.get("err_s"),
                "step_w": e.get("step_w"),
                "verdict": e.get("verdict"),
            })
    if rows:
        import csv
        csv_path = os.path.join(OUT, "events_groundtruth.csv")
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"→ 事件真值 {len(rows)} 条 -> {csv_path}")


if __name__ == "__main__":
    main()
