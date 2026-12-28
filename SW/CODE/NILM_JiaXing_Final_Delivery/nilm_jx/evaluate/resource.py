# -*- coding: utf-8 -*-
"""资源占用测量与端侧（ARM Cortex-A 级）占用推算。

甲方关心的问题：把这套 NILM 算法搬到端侧（智能电表 / 网关 SoC，ARM Cortex-A7/A53 级，
主频 1.0~1.5 GHz，单核可用、无 CUDA、内存 64~512 MB）后，
「特征提取 / 事件检测 / 识别模型 / 电量分解」四个模块分别要多少 CPU、内存、时延。

本模块提供可复现的测量方法
--------------------------
1) 时延/CPU 时间：time.perf_counter_ns 逐次计时（warmup 后取中位数/p90/均值），
   同时用 time.process_time_ns 记录纯 CPU 时间（排除系统调度等待）。
2) 峰值内存：两套互补口径
   a) tracemalloc 峰值 —— Python 侧新增分配（numpy 大数组也会计入），可反映算法的工作集；
   b) 进程 WorkingSet 增量/峰值 —— 通过 Win32 GetProcessMemoryInfo 读取，
      真实物理内存占用（含 numpy/BLAS 内部缓冲）。
3) 模型规模：参数量（元素个数）、float32/float64 字节数、落盘 npz 字节数。
4) 端侧推算：把实测结果拆成"操作量（MACs/元素操作数）"与"固定开销"两部分，
   用经验系数表把操作量折算到 ARM 核上：
        t_arm = macs / (GFLOPS_arm × efficiency)  +  interpreter_overhead × ratio
   系数来源与假设写在 ARM_PROFILES / CALIBRATION_NOTES 中（可覆盖，便于甲方按自家芯片改）。

注意：本机实现是 Python + numpy，实测时间里有相当比例是解释器与 BLAS 调用开销，
因此"实测（本机）"与"端侧推算"必须分开报告，不能直接拿本机 ms 乘个系数当端侧结果。
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import sys
import time

import numpy as np

MB = 1024.0 * 1024.0


# ============================================================ 硬件/环境信息

def _win_cpu_info():
    try:
        import winreg
        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                           r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        name = winreg.QueryValueEx(k, "ProcessorNameString")[0]
        try:
            mhz = winreg.QueryValueEx(k, "~MHz")[0]
        except OSError:
            mhz = None
        return name, mhz
    except Exception:  # noqa: BLE001
        return None, None


def _win_memory_mb():
    try:
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong),
                        ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return st.ullTotalPhys / MB, st.ullAvailPhys / MB, st.dwMemoryLoad
    except Exception:  # noqa: BLE001
        return None, None, None


def _psapi():
    try:
        psapi = ctypes.WinDLL("psapi")
        kernel32 = ctypes.WinDLL("kernel32")
        return psapi, kernel32
    except Exception:  # noqa: BLE001
        return None, None


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t)]


def working_set_mb():
    """当前进程物理内存工作集（MB）。Windows 可用，其它平台返回 None。"""
    psapi, kernel32 = _psapi()
    if psapi is None:
        return None
    try:
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        ok = psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(),
                                        ctypes.byref(pmc), pmc.cb)
        if not ok:
            return None
        return pmc.WorkingSetSize / MB
    except Exception:  # noqa: BLE001
        return None


def peak_working_set_mb():
    psapi, kernel32 = _psapi()
    if psapi is None:
        return None
    try:
        pmc = _PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
        ok = psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(),
                                        ctypes.byref(pmc), pmc.cb)
        return pmc.PeakWorkingSetSize / MB if ok else None
    except Exception:  # noqa: BLE001
        return None


def hw_info(extra=None):
    """测量环境与硬件信息（报告必须写清）。"""
    cpu, mhz = _win_cpu_info()
    tot, avail, load = _win_memory_mb()
    info = {
        "cpu_model": cpu or platform.processor(),
        "cpu_mhz": mhz,
        "cpu_count_logical": os.cpu_count(),
        "ram_total_mb": round(tot, 1) if tot else None,
        "ram_avail_mb": round(avail, 1) if avail else None,
        "ram_load_pct": load,
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "machine": platform.machine(),
        "threads_env": {k: os.environ.get(k) for k in
                        ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                         "NUMEXPR_NUM_THREADS")},
        "measure_time": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["torch_num_threads"] = int(torch.get_num_threads())
    except Exception:  # noqa: BLE001
        info["torch"] = None
    try:
        import pandas
        info["pandas"] = pandas.__version__
    except Exception:  # noqa: BLE001
        info["pandas"] = None
    if extra:
        info.update(extra)
    return info


# ============================================================ 计时

def measure(fn, repeat=30, warmup=5, label="", args=(), kwargs=None, mem=False):
    """测量一次/单样本调用的耗时与（可选）内存。

    参数
    ----
    fn     : 待测函数（无参或由 args/kwargs 提供参数）
    repeat : 有效重复次数
    warmup : 预热次数（不计入统计）
    mem    : 是否同时测峰值内存（tracemalloc 会拖慢执行，故单独一轮）

    返回 dict：
        label, repeat,
        wall_ms_mean / wall_ms_median / wall_ms_p90 / wall_ms_min / wall_ms_max,
        cpu_ms_median, cpu_ms_mean,
        throughput_per_s (1/中位时延),
        mem_tracemalloc_peak_mb, mem_rss_delta_mb, mem_rss_peak_mb
    """
    kwargs = kwargs or {}
    for _ in range(int(warmup)):
        fn(*args, **kwargs)
    ws, cs = [], []
    for _ in range(int(repeat)):
        t0 = time.perf_counter_ns()
        c0 = time.process_time_ns()
        fn(*args, **kwargs)
        c1 = time.process_time_ns()
        t1 = time.perf_counter_ns()
        ws.append((t1 - t0) / 1e6)
        cs.append((c1 - c0) / 1e6)
    ws = np.asarray(ws, float)
    cs = np.asarray(cs, float)
    out = {
        "label": label,
        "repeat": int(repeat),
        "wall_ms_mean": float(ws.mean()),
        "wall_ms_median": float(np.median(ws)),
        "wall_ms_p90": float(np.percentile(ws, 90)),
        "wall_ms_min": float(ws.min()),
        "wall_ms_max": float(ws.max()),
        "cpu_ms_median": float(np.median(cs)),
        "cpu_ms_mean": float(cs.mean()),
        "cpu_over_wall": float(np.median(cs) / max(np.median(ws), 1e-9)),
    }
    out["throughput_per_s"] = float(1000.0 / max(out["wall_ms_median"], 1e-9))
    if mem:
        out.update(peak_memory(fn, args=args, kwargs=kwargs))
    return out


def peak_memory(fn, args=(), kwargs=None):
    """峰值内存测量：tracemalloc 峰值 + 进程工作集增量/峰值。"""
    import tracemalloc
    kwargs = kwargs or {}
    rss0 = working_set_mb()
    tracemalloc.start()
    try:
        fn(*args, **kwargs)
        cur, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    rss1 = working_set_mb()
    out = {
        "mem_tracemalloc_peak_mb": peak / MB,
        "mem_tracemalloc_cur_mb": cur / MB,
        "mem_rss_before_mb": rss0,
        "mem_rss_after_mb": rss1,
        "mem_rss_delta_mb": (rss1 - rss0) if (rss0 is not None and rss1 is not None) else None,
        "mem_rss_peak_mb": peak_working_set_mb(),
    }
    return out


def measure_per_item(fn, n_items, repeat=3, warmup=1, label=""):
    """批量调用 n_items 次，给出 ms/样本 与 ms/s(数据) 等。"""
    args = (n_items,)
    r = measure(lambda n: fn(n), repeat=repeat, warmup=warmup, label=label, args=args)
    r["n_items"] = int(n_items)
    r["ms_per_item"] = r["wall_ms_median"] / max(n_items, 1)
    return r


# ============================================================ 模型规模

def iter_arrays(obj):
    """递归取出对象内所有 ndarray / torch tensor（用于统计参数量与字节数）。"""
    out = []

    def _walk(o, depth=0):
        if depth > 6 or o is None:
            return
        if isinstance(o, np.ndarray):
            out.append(o)
            return
        if hasattr(o, "detach") and hasattr(o, "numel"):
            try:
                out.append(o.detach().cpu().numpy())
                return
            except Exception:  # noqa: BLE001
                return
        if isinstance(o, dict):
            for v in o.values():
                _walk(v, depth + 1)
            return
        if isinstance(o, (list, tuple)):
            for v in o:
                _walk(v, depth + 1)
            return
        for attr in ("W", "b", "centers", "X", "y", "net", "means", "covs",
                     "weights", "mu", "sd", "state_dict"):
            if hasattr(o, attr):
                _walk(getattr(o, attr), depth + 1)

    _walk(obj)
    return out


def model_size(obj, save_path=None):
    """模型规模：参数量、float32/float64 字节、可选落盘 npz 字节。"""
    arrays = iter_arrays(obj)
    n_params = int(sum(a.size for a in arrays))
    bytes64 = int(sum(a.nbytes for a in arrays))
    bytes32 = int(sum(a.size * 4 for a in arrays))
    out = {"n_arrays": len(arrays), "n_params": n_params,
           "bytes_float64": bytes64, "bytes_float32": bytes32,
           "kb_float32": bytes32 / 1024.0, "kb_float64": bytes64 / 1024.0}
    if save_path:
        try:
            arrs = {f"a{i}": a for i, a in enumerate(arrays)}
            np.savez_compressed(save_path, **arrs)
            out["disk_bytes"] = int(os.path.getsize(save_path))
            out["disk_kb"] = out["disk_bytes"] / 1024.0
        except Exception as e:  # noqa: BLE001
            out["disk_error"] = str(e)
    return out


def count_macs(obj, kind, meta=None):
    """按模型类型统计前向 MACs（一次推理）。说明写在 notes 里。"""
    meta = meta or {}
    notes = ""
    if kind == "softmax":
        d, c = obj.W.shape
        macs = 2 * d * c  # y = Wx + b ：d*c 乘 + d*c 加
        notes = f"2*d*C, d={d}, C={c}"
    elif kind == "knn":
        n, d = obj.X.shape
        k = int(meta.get("k", obj.k))
        macs = n * d * 2  # 距离计算
        notes = f"n*d*2 距离, n={n}, d={d}（k 仅影响排序，不计入 MAC）"
    elif kind == "centroid":
        c, d = obj.centers.shape
        macs = 2 * c * d
        notes = f"2*C*d, C={c}, d={d}"
    elif kind == "mlp":
        dims = meta.get("dims")
        if dims is None:
            dims = []
            for p in iter_arrays(obj):
                if p.ndim == 2:
                    dims.append(p.shape[0])
            dims.append(iter_arrays(obj)[-1].shape[1] if iter_arrays(obj) else 0)
        macs = int(sum(2 * a * b for a, b in zip(dims[:-1], dims[1:])))
        notes = f"2*Σ(in*out), dims={dims}"
    elif kind == "ae":
        dims = meta.get("dims")
        if dims is None:
            dims = []
            for p in iter_arrays(obj):
                if p.ndim == 2:
                    dims.append(p.shape[0])
        macs = int(sum(2 * a * b for a, b in zip(dims[:-1], dims[1:])))
        notes = "编解码前向 2*Σ(in*out)，不含反传"
    elif kind == "kmeans":
        k, d = meta["k"], meta["d"]
        macs = 2 * k * d
        notes = f"2*k*d, k={k}, d={d}（每样本）"
    else:
        macs = int(meta.get("macs", 0))
        notes = "手工给定"
    return {"macs": int(macs), "notes": notes, "kind": kind}


# ============================================================ 端侧推算

# 经验系数（可覆盖）：单核 float32 有效算力按 0.35 效率折算（无 cache 优化、无手工 NEON 汇编）
ARM_PROFILES = {
    "cortex-a7": {
        "desc": "ARM Cortex-A7 @ 1.0~1.2 GHz, 1 核可用, NEON(64-bit), 32-bit",
        "clock_ghz": 1.2,
        "gflops_fp32_peak": 0.6,       # 128-bit NEON 理论峰值量级
        "gflops_eff": 0.2,             # 经验有效算力（含访存、无 SIMD 友好的退化）
        "ram_mb": 64,
        "flash_mb": 8,
        "python_overhead_ratio": 45.0,  # 纯 Python 解释执行相对本机 Xeon 的降速倍数
        "numpy_blas_ratio": 18.0,       # BLAS 内核（FFT/矩阵乘）降速倍数
    },
    "cortex-a53": {
        "desc": "ARM Cortex-A53 @ 1.2~1.5 GHz, 1 核可用, NEON(128-bit), 64-bit",
        "clock_ghz": 1.5,
        "gflops_fp32_peak": 2.4,
        "gflops_eff": 0.8,
        "ram_mb": 256,
        "flash_mb": 32,
        "python_overhead_ratio": 22.0,
        "numpy_blas_ratio": 9.0,
    },
    "cortex-a55": {
        "desc": "ARM Cortex-A55 @ 1.8 GHz, 1 核可用, NEON(128-bit), 64-bit（参考）",
        "clock_ghz": 1.8,
        "gflops_fp32_peak": 4.6,
        "gflops_eff": 1.6,
        "ram_mb": 512,
        "flash_mb": 64,
        "python_overhead_ratio": 14.0,
        "numpy_blas_ratio": 6.0,
    },
    "cortex-a72": {
        "desc": "ARM Cortex-A72 @ 1.8 GHz, 1 核可用, NEON(128-bit), 64-bit（参考）",
        "clock_ghz": 1.8,
        "gflops_fp32_peak": 14.0,
        "gflops_eff": 4.0,
        "ram_mb": 1024,
        "flash_mb": 128,
        "python_overhead_ratio": 10.0,
        "numpy_blas_ratio": 4.0,
    },
}

CALIBRATION_NOTES = [
    "基线机：Intel Xeon w3-2423（12 逻辑核），Python 3.12，numpy 2.3.5，float64 实现；",
    "对比基准：Cortex-A7（智能电表级）与 Cortex-A53（网关/集中器级）单核可用；",
    "折算方法：t_ARM = t_measured × ratio(模块类型)；ratio 由'有效算力比 + 解释器开销'两项经验系数给出，",
    "  纯 numpy/BLAS 内核（FFT、矩阵乘、卷积）用 numpy_blas_ratio；",
    "  逐样本 Python 循环/小数组操作（判据、切片、特征拼装）用 python_overhead_ratio，",
    "  因为这类耗时与 CPU 主频关系弱、与解释器执行速度关系强；",
    "内存折算：模型常驻内存按 float32 参数量 + 工作集峰值（numpy 中间数组）估算，",
    "  ARM 侧无 float64 硬件快路径，统一按 float32 计且预留 1.5× 中间缓冲；",
    "这些系数是工程经验值（±2 倍不确定度），甲方可用自家芯片实测替换 ARM_PROFILES 后重算。",
]


def endpoint_estimate(measured, profile="cortex-a53", kernel="numpy", extra_ms=0.0):
    """把本机实测时延折算到端侧。

    measured : dict，需含 wall_ms_median（本机单次调用时延）
    kernel   : 'numpy'（BLAS 型内核）| 'python'（解释器主导型）| 'mixed'
    extra_ms : 额外固定开销（外设/DMA/中断等，默认 0）
    """
    p = ARM_PROFILES[profile]
    if kernel == "numpy":
        ratio = p["numpy_blas_ratio"]
    elif kernel == "python":
        ratio = p["python_overhead_ratio"]
    elif kernel == "mixed":
        ratio = 0.5 * (p["numpy_blas_ratio"] + p["python_overhead_ratio"])
    else:
        raise ValueError(kernel)
    t = measured["wall_ms_median"] * ratio + extra_ms
    return {"profile": profile, "kernel": kernel, "ratio": ratio,
            "est_ms": t, "est_ms_conservative": t * 2.0,
            "est_ms_optimistic": t * 0.5}


def endpoint_from_macs(macs, profile="cortex-a53", n_ops_per_mac=1.0):
    """用 MACs 直接估算端侧纯计算时间（不含访存与框架开销）。"""
    p = ARM_PROFILES[profile]
    flops = macs * 2.0 * n_ops_per_mac
    t_ms = flops / (p["gflops_eff"] * 1e9) * 1000.0
    return {"profile": profile, "macs": int(macs), "gflops_eff": p["gflops_eff"],
            "est_ms_compute_only": t_ms}


def endpoint_memory(model_bytes, work_mb, profile="cortex-a53"):
    """端侧内存占用估算：模型常驻（float32）+ 工作集峰值 × 1.5 中间缓冲。"""
    p = ARM_PROFILES[profile]
    model_mb = model_bytes / MB
    work32 = (work_mb or 0.0) * 1.5
    total = model_mb + work32
    return {"profile": profile, "model_mb": model_mb, "work_mb_est": work32,
            "total_mb": total, "ram_available_mb": p["ram_mb"],
            "fits": bool(total <= p["ram_mb"])}


def calibrate_pc(n=6, sizes=(64, 128, 256)):
    """本机有效算力标定（numpy 矩阵乘），用于核对 BLAS 降速比是否合理。"""
    out = {}
    for s in sizes:
        a = np.random.randn(s, s)
        b = np.random.randn(s, s)
        a @ b
        t0 = time.perf_counter()
        for _ in range(n):
            a @ b
        dt = (time.perf_counter() - t0) / n
        out[f"matmul_{s}"] = 2.0 * s ** 3 / dt / 1e9   # GFLOPS
    return out


# ============================================================ 结果落盘

def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2, default=_json_default)
    return path


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
