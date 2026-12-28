# -*- coding: utf-8 -*-
"""s53_run_notebook.py —— 无 Jupyter 环境下顺序执行 Notebook 全部 code cell 的可复现入口。

用法：python -X utf8 scripts/s53_run_notebook.py [--notebook notebook/NILM_JiaXing_完整建模与验证.ipynb]
                                                [--log logs/audit/notebook_exec.log]
退出码：0 全部 cell 执行成功；1 任一 cell 异常。
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import sys
import time
import traceback

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--notebook", default=os.path.join(PKG_ROOT, "notebook", "NILM_JiaXing_完整建模与验证.ipynb"))
    ap.add_argument("--log", default=os.path.join(PKG_ROOT, "logs", "audit", "notebook_exec.log"))
    args = ap.parse_args(argv)
    os.chdir(PKG_ROOT)
    if PKG_ROOT not in sys.path:
        sys.path.insert(0, PKG_ROOT)
    if not os.path.isfile(args.notebook):
        print("[s53] 未找到 Notebook:", args.notebook, file=sys.stderr)
        return 2
    j = json.load(open(args.notebook, encoding="utf-8"))
    ns = {"__name__": "__main__"}
    logs = []
    n_ok = 0
    for i, cell in enumerate(j.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        t0 = time.time()
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                exec(compile(src, "notebook_cell_%d" % i, "exec"), ns)
        except Exception:  # noqa: BLE001
            out = buf.getvalue()
            tb = traceback.format_exc()
            logs.append("===== CELL %d FAIL %.2fs =====\n%s\n%s" % (i, time.time() - t0, out[-2000:], tb))
            os.makedirs(os.path.dirname(args.log), exist_ok=True)
            open(args.log, "w", encoding="utf-8").write("\n".join(logs))
            print("[s53] 执行失败 cell=%d，详见 %s" % (i, args.log), file=sys.stderr)
            print(tb, file=sys.stderr)
            return 1
        n_ok += 1
        logs.append("===== CELL %d OK %.2fs =====\n%s" % (i, time.time() - t0, buf.getvalue()[-2000:]))
        print("[s53] cell %d OK (%.2fs)" % (i, time.time() - t0))
    os.makedirs(os.path.dirname(args.log), exist_ok=True)
    open(args.log, "w", encoding="utf-8").write("\n".join(logs))
    print("[s53] Notebook all %d code cells PASSED; log -> %s" % (n_ok, args.log))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
