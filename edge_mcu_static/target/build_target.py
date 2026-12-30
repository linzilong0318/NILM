# -*- coding: utf-8 -*-
"""build_target.py —— 用目标 MCU 工具链 arm-none-eabi-gcc 交叉编译 N32G455CEQ7 固件并统计真实 Flash/RAM/栈占用。

目标 MCU：Nationstech N32G455CEQ7（ARM Cortex-M4F @144MHz，Flash 512 KB @0x08000000，
SRAM 144 KB @0x20000000；应用预算约束 Flash<=400 KB、RAM<=100 KB、无动态内存）。

流程：
  1) 定位 arm-none-eabi-gcc（环境变量 ARM_NONE_EABI_BIN / PATH / STM32CubeIDE 内置工具链）；
  2) 以 -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard -Os 编译静态库源码 +
     footprint_main.c + startup_n32g455.S，并生成 -fstack-usage (.su)；
  3) 分别按 400KB/100KB 预算脚本与 512KB/144KB 实际物理资源脚本链接；
  4) 读取链接器 --print-memory-usage、arm-none-eabi-size、readelf 段表、.su 栈用量、nm 符号；
  5) 输出 firmware/sil/results/target_mcu_build.json 与日志。

用法：python firmware/target/build_target.py [--out-json ...] [--log ...]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
FW_ROOT = os.path.dirname(HERE)
PKG_ROOT = os.path.dirname(FW_ROOT)
BUILD_DIR = os.path.join(HERE, "build")
OBJ_DIR = os.path.join(BUILD_DIR, "obj")
OUT_DIR = os.path.join(BUILD_DIR, "out")
DEFAULT_JSON = os.path.join(FW_ROOT, "sil", "results", "target_mcu_build.json")
DEFAULT_LOG = os.path.join(FW_ROOT, "sil", "logs", "target_mcu_build.log")

LIB_SRCS = ["src/nilm_context.c", "src/nilm_features.c", "src/nilm_knn.c",
            "src/nilm_events.c", "src/nilm_model_data.c"]
APP_SRCS = ["tests/footprint_main.c"]
ASM_SRCS = ["target/startup_n32g455.S"]
CFLAGS = ["-std=c99", "-Os", "-Wall", "-Wextra", "-Werror", "-pedantic",
          "-ffunction-sections", "-fdata-sections", "-fno-common", "-fstack-usage",
          "-Iinclude", "-Itarget"]
LDFLAGS = ["--specs=nano.specs", "--specs=nosys.specs", "-nostartfiles",
           "-Wl,--gc-sections", "-Wl,-e,Reset_Handler", "-Wl,--print-memory-usage"]

TOOLCHAIN_CANDIDATES = [
    r"C:\ST\STM32CubeIDE_1.16.0\STM32CubeIDE\plugins\com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.12.3.rel1.win32_1.0.200.202406191623\tools\bin",
    r"C:\ST\STM32CubeIDE_1.16.0\STM32CubeIDE\plugins\com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.14.3.rel1.win32_1.0.0.202509021729\tools\bin",
]

LOG_LINES = []


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG_LINES.append(line)


def find_toolchain():
    exe = ".exe" if os.name == "nt" else ""
    cands = []
    env_bin = os.environ.get("ARM_NONE_EABI_BIN")
    if env_bin:
        cands.append(env_bin)
    which = shutil.which("arm-none-eabi-gcc")
    if which:
        cands.append(os.path.dirname(which))
    cands.extend(TOOLCHAIN_CANDIDATES)
    for pat in (r"C:\ST\STM32CubeIDE*\STM32CubeIDE\plugins\com.st.stm32cube.ide.mcu.externaltools.gnu-tools-for-stm32.*\tools\bin",
                r"C:\Program Files*\Arm GNU Toolchain*\bin", r"C:\Program Files*\GNU Arm Embedded Toolchain*\bin"):
        cands.extend(sorted(glob.glob(pat), reverse=True))
    for d in cands:
        gcc = os.path.join(d, "arm-none-eabi-gcc" + exe)
        if os.path.exists(gcc):
            return d
    return None


def run(cmd, cwd=None):
    t0 = time.time()
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    log("$ " + " ".join(cmd))
    if p.stdout.strip():
        log(p.stdout.strip())
    if p.stderr.strip():
        log(p.stderr.strip())
    log(f"[rc] {p.returncode}  elapsed={time.time()-t0:.2f}s")
    return p


def parse_size(text):
    """解析 arm-none-eabi-size 默认输出。"""
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 6 and parts[0].isdigit():
            return {"text": int(parts[0]), "data": int(parts[1]), "bss": int(parts[2]),
                    "dec": int(parts[3]), "hex": parts[4], "file": parts[5]}
    return {}


def parse_sections(readelf_text):
    """解析 readelf -S -W 输出为 [{name,type,addr,size,flags}]。"""
    out = []
    for line in readelf_text.splitlines():
        m = re.match(r"^\s*\[\s*\d+\]\s+(\S+)\s+(\S+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+([0-9a-fA-F]+)\s+(\S*)", line)
        if not m:
            continue
        name, typ, addr, off, size, es, flags = m.groups()
        out.append({"name": name, "type": typ, "addr": int(addr, 16),
                    "size": int(size, 16), "flags": flags})
    return out


def parse_memory_usage(text):
    """解析链接器 --print-memory-usage 输出。"""
    res = {}
    for line in text.splitlines():
        m = re.match(r"^\s*(FLASH|RAM)\s*:\s*(\d+)\s*B\s+([0-9.]+\s*[KMG]?B)\s+([0-9.]+)%", line)
        if m:
            res[m.group(1).lower()] = {
                "used_bytes": int(m.group(2)),
                "limit_text": m.group(3).replace(" ", ""),
                "percent": float(m.group(4)),
            }
    return res


def parse_su_files():
    """解析 GCC -fstack-usage 生成的 .su 文件。"""
    recs = []
    for path in sorted(glob.glob(os.path.join(OBJ_DIR, "*.su"))):
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.rstrip("\n")
                if not line:
                    continue
                parts = line.split("\t")
                if len(parts) < 2:
                    continue
                loc = parts[0]
                try:
                    nbytes = int(parts[1])
                except ValueError:
                    continue
                qual = parts[2] if len(parts) > 2 else "static"
                func = loc.split(":")[-1]
                recs.append({"function": func, "bytes": nbytes, "type": qual,
                             "object": os.path.basename(path).replace(".su", ".o")})
    recs.sort(key=lambda x: -x["bytes"])
    return recs


def parse_nm(text):
    syms = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            try:
                size = int(parts[1], 16)
            except ValueError:
                continue
            syms[parts[3]] = {"size": size, "type": parts[2]}
    return syms


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", default=DEFAULT_JSON)
    ap.add_argument("--log", default=DEFAULT_LOG)
    args = ap.parse_args(argv)
    os.makedirs(os.path.dirname(args.log), exist_ok=True)
    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    if os.path.isdir(OBJ_DIR):
        shutil.rmtree(OBJ_DIR)
    os.makedirs(OBJ_DIR, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    tc = find_toolchain()
    if not tc:
        log("ERROR: 未找到 arm-none-eabi-gcc；请安装工具链或设置 ARM_NONE_EABI_BIN")
        with open(args.log, "w", encoding="utf-8") as fh:
            fh.write("\n".join(LOG_LINES) + "\n")
        return 2
    exe = ".exe" if os.name == "nt" else ""
    gcc = os.path.join(tc, "arm-none-eabi-gcc" + exe)
    size_bin = os.path.join(tc, "arm-none-eabi-size" + exe)
    readelf = os.path.join(tc, "arm-none-eabi-readelf" + exe)
    nm_bin = os.path.join(tc, "arm-none-eabi-nm" + exe)
    log(f"toolchain_dir={tc}")
    rver = run([gcc, "--version"])
    gcc_ver = rver.stdout.splitlines()[0] if rver.stdout else ""

    objs = []
    compile_cmds = []
    for src in LIB_SRCS + APP_SRCS:
        obj = os.path.join(OBJ_DIR, os.path.basename(src).replace(".c", ".o"))
        cmd = [gcc, "-mcpu=cortex-m4", "-mthumb", "-mfpu=fpv4-sp-d16", "-mfloat-abi=hard"] + \
              CFLAGS + ["-c", src, "-o", obj]
        compile_cmds.append(" ".join(cmd))
        r = run(cmd, cwd=FW_ROOT)
        if r.returncode != 0:
            with open(args.log, "w", encoding="utf-8") as fh:
                fh.write("\n".join(LOG_LINES) + "\n")
            return 3
        objs.append(obj)
    for src in ASM_SRCS:
        obj = os.path.join(OBJ_DIR, os.path.basename(src).replace(".S", ".o"))
        cmd = [gcc, "-mcpu=cortex-m4", "-mthumb", "-mfpu=fpv4-sp-d16", "-mfloat-abi=hard",
               "-c", src, "-o", obj]
        compile_cmds.append(" ".join(cmd))
        r = run(cmd, cwd=FW_ROOT)
        if r.returncode != 0:
            with open(args.log, "w", encoding="utf-8") as fh:
                fh.write("\n".join(LOG_LINES) + "\n")
            return 3
        objs.append(obj)

    stack_recs = parse_su_files()
    builds = {}
    variants = [
        ("budget_400k100k", "n32g455_budget_400k100k.ld", 400 * 1024, 100 * 1024),
        ("full_512k144k", "n32g455_512k144k.ld", 512 * 1024, 144 * 1024),
    ]
    for name, ld, flash_limit, ram_limit in variants:
        elf = os.path.join(OUT_DIR, f"nilm_n32g455_{name}.elf")
        mp = os.path.join(OUT_DIR, f"nilm_n32g455_{name}.map")
        cmd = [gcc, "-mcpu=cortex-m4", "-mthumb", "-mfpu=fpv4-sp-d16", "-mfloat-abi=hard"] + \
              LDFLAGS + [f"-Wl,-Map={mp}", f"-T{os.path.join(HERE, ld)}"] + objs + \
              ["-o", elf, "-lm"]
        r = run(cmd, cwd=FW_ROOT)
        entry = {"elf": os.path.relpath(elf, PKG_ROOT).replace("\\", "/"),
                 "map": os.path.relpath(mp, PKG_ROOT).replace("\\", "/"),
                 "link_rc": r.returncode}
        if r.returncode != 0:
            builds[name] = entry
            continue
        mem_usage = parse_memory_usage(r.stdout + "\n" + r.stderr)
        rs = run([size_bin, elf])
        sz = parse_size(rs.stdout)
        rr = run([readelf, "-S", "-W", elf])
        secs = parse_sections(rr.stdout)
        alloc = [s for s in secs if "A" in s["flags"]]
        flash_secs = [s for s in alloc if s["type"] != "NOBITS"]
        ram_secs = [s for s in alloc if s["addr"] >= 0x20000000]
        flash_sum = sum(s["size"] for s in flash_secs)
        ram_sum = sum(s["size"] for s in ram_secs)
        stack_sec = next((s["size"] for s in secs if s["name"] == ".stack_reserve"), 0)
        entry.update({
            "flash_limit_bytes": flash_limit, "ram_limit_bytes": ram_limit,
            "size": sz,
            "flash_used_bytes": flash_sum,
            "flash_used_by_size_text_plus_data": (sz.get("text", 0) + sz.get("data", 0)),
            "ram_static_used_bytes": ram_sum,
            "ram_static_without_stack_reserve_bytes": ram_sum - stack_sec,
            "stack_reserve_bytes": stack_sec,
            "flash_margin_bytes": flash_limit - flash_sum,
            "ram_margin_bytes": ram_limit - ram_sum,
            "fits_budget": flash_sum <= flash_limit and ram_sum <= ram_limit,
            "linker_memory_usage": mem_usage,
            "sections": [s for s in secs if s["size"] > 0 and ("A" in s["flags"])],
        })
        rnm = run([nm_bin, "-S", "--size-sort", elf])
        syms = parse_nm(rnm.stdout)
        entry["key_symbols"] = {k: v for k, v in syms.items() if k in (
            "g_nilm_ctx", "g_nilm_ctx", "nilm_model_multiload", "nilm_model_all21",
            "nilm_model_guard_multiload", "g_footprint_sink") or k.startswith("g_nilm_ctx")}
        entry["total_alloc_symbols"] = len(syms)
        ru = run([nm_bin, "-u", elf])
        undef = [ln.strip() for ln in ru.stdout.splitlines() if ln.strip()]
        entry["undefined_symbols"] = undef
        entry["undefined_dynamic_alloc"] = [u for u in undef if re.search(r"\b(malloc|calloc|realloc|free)$", u)]
        builds[name] = entry
        # 目标文件 text/data/bss 汇总（可选）
    # 源文件/目标文件静态 BSS 检查：g_nilm_ctx 尺寸从 map 或符号表取
    full = builds.get("full_512k144k", {})
    budget = builds.get("budget_400k100k", {})
    res = {
        "generated_by": "firmware/target/build_target.py",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "toolchain": {"dir": tc, "gcc": gcc_ver},
        "target_mcu": {
            "part": "N32G455CEQ7", "vendor": "Nationstech", "core": "ARM Cortex-M4F",
            "max_freq_mhz": 144, "package": "QFN48",
            "flash_bytes": 512 * 1024, "flash_origin": "0x08000000",
            "ram_bytes": 144 * 1024, "ram_origin": "0x20000000",
            "budget_flash_bytes": 400 * 1024, "budget_ram_bytes": 100 * 1024,
        },
        "compile_flags": {
            "cpu": "cortex-m4", "thumb": True, "fpu": "fpv4-sp-d16", "float_abi": "hard",
            "cflags": CFLAGS, "ldflags": LDFLAGS,
            "compile_commands": compile_cmds,
        },
        "builds": builds,
        "stack_usage": {
            "max_frame_bytes": stack_recs[0]["bytes"] if stack_recs else None,
            "max_frame_function": stack_recs[0]["function"] if stack_recs else None,
            "stack_reserve_bytes": 8 * 1024,
            "top_frames": stack_recs[:20],
            "note": "GCC -fstack-usage 静态帧大小；链接脚本预留 8 KB .stack_reserve 计入 RAM 区域，"
                    "若 RAM 超出预算链接直接失败。",
        },
        "summary": {
            "full_flash_used_bytes": full.get("flash_used_bytes"),
            "full_ram_used_bytes": full.get("ram_static_used_bytes"),
            "budget_flash_used_bytes": budget.get("flash_used_bytes"),
            "budget_ram_used_bytes": budget.get("ram_static_used_bytes"),
            "budget_fits": bool(budget.get("fits_budget")),
            "full_fits": bool(full.get("fits_budget")),
            "no_dynamic_memory": not bool(full.get("undefined_dynamic_alloc")),
        },
    }
    with open(args.out_json, "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    with open(args.log, "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG_LINES) + "\n")
    log(f"target build summary -> {args.out_json}")
    return 0 if (budget.get("fits_budget") and full.get("fits_budget") and
                 not full.get("undefined_dynamic_alloc")) else 1


if __name__ == "__main__":
    sys.exit(main())
