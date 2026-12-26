r"""
仪表 NILM ADC 数据可视化

功能:
  1. 输入文件夹路径, 自动枚举所有 .csv 文件
  2. 循环打开每个文件, 每个文件生成一个交互式窗口
  3. 3个子图: 电压波形 / 电流波形 / LoadStatus标签
  4. 通过相位字母配置电压/电流通道 (A/B/C/N 任意组合)
  5. 以样本索引为横轴, 3个子图共享x轴 -> 缩放/平移同步

配置方式:
  修改 main() 函数中的"用户配置区"变量即可, 无需命令行参数.
  phases = "A"    -> 绘制 Ua + Ia
  phases = "B"    -> 绘制 Ub + Ib
  phases = "AB"   -> 绘制 Ua+Ia+Ub+Ib
  phases = "ABC"  -> 绘制三相全部
  phases = "ABN"  -> 绘制 A+B 相 + 中性线电流

说明:
  本脚本直接绘制 ADC 原始码值.
"""
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 中文字体配置 (Windows)
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS"]
matplotlib.rcParams["axes.unicode_minus"] = False


def find_csv_files(folder: Path):
    """枚举文件夹下所有csv文件 (按文件名排序)"""
    files = sorted(folder.glob("*.csv"))
    if not files:
        print(f"[警告] 文件夹下未找到csv文件: {folder}")
    return files


def load_one(path: Path, max_samples: int | None = None):
    """读取单个csv, 返回DataFrame. 自动处理BOM."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    if max_samples is not None and len(df) > max_samples:
        df = df.iloc[:max_samples].copy()
    return df


def plot_one_file(path: Path, df: pd.DataFrame,
                  u_channels: list[str], i_channels: list[str]):
    """为单个文件绘制3子图 (电压/电流/标签), 共享x轴. 直接绘制ADC原始码值."""
    # 过滤实际存在的通道
    u_chs = [c for c in u_channels if c in df.columns]
    i_chs = [c for c in i_channels if c in df.columns]
    if not u_chs and not i_chs:
        print(f"  [跳过] 文件中无指定通道: {path.name}")
        return

    x = np.arange(len(df))  # 样本索引
    fig, axes = plt.subplots(3, 1, sharex=True, figsize=(12, 6),
                             gridspec_kw={"height_ratios": [3, 3, 1]})
    ax_u, ax_i, ax_l = axes

    # 关键: 电压/电流幅值差异巨大 (如电压~1e6 ADC码, 电流~1e5), 共享x但y轴必须独立
    # 使用 sharex=True 共享x轴 (横轴同步缩放), 但不共享y轴 -> 各子图y自适应
    # matplotlib默认 sharex=True 不会共享y轴, 此处显式确保y轴自适应
    ax_i.set_autoscaley_on(True)
    ax_u.set_autoscaley_on(True)

    colors = plt.cm.tab10(np.linspace(0, 0.9, max(len(u_chs), len(i_chs))))

    # --- 子图1: 电压 ---
    for idx, c in enumerate(u_chs):
        ax_u.plot(x, df[c].values, label=c, color=colors[idx],
                  linewidth=0.6, alpha=0.85)
    ax_u.set_ylabel("电压 (U)")
    ax_u.set_title(f"{path.name}")
    ax_u.legend(loc="upper right", ncol=len(u_chs))
    ax_u.grid(True, alpha=0.3)
    ax_u.relim()
    ax_u.autoscale_view()

    # --- 子图2: 电流 ---
    for idx, c in enumerate(i_chs):
        ax_i.plot(x, df[c].values, label=c, color=colors[idx],
                  linewidth=0.6, alpha=0.85)
    ax_i.set_ylabel("电流 (I)")
    ax_i.legend(loc="upper right", ncol=len(i_chs))
    ax_i.grid(True, alpha=0.3)
    ax_i.relim()
    ax_i.autoscale_view()

    # --- 子图3: 标签 ---
    if "LoadStatus" in df.columns:
        ax_l.step(x, df["LoadStatus"].values, where="post",
                  color="red", linewidth=1.0)
        ax_l.set_yticks(sorted(df["LoadStatus"].unique()))
    ax_l.set_ylabel("LoadStatus")
    # ax_l.set_xlabel("样本索引 (index)")
    ax_l.grid(True, alpha=0.3)

    # 设置x轴显示范围为 0 ~ 数据总长度
    ax_l.set_xlim(0, len(df))

    fig.tight_layout()
    fig.canvas.manager.set_window_title(f"NILM - {path.stem[:40]}")
    plt.show()


def resolve_channels(phases: str) -> tuple[list[str], list[str]]:
    """根据相位字母 (如 'A', 'B', 'AB', 'ABC') 解析电压/电流通道列表.

    规则:
      'A'   -> Ua, Ia
      'B'   -> Ub, Ib
      'AB'  -> Ua, Ia, Ub, Ib
      'ABC' -> Ua, Ia, Ub, Ib, Uc, Ic
    """
    phases = phases.upper().strip()
    u_chs, i_chs = [], []
    for p in phases:
        if p not in "ABCN":
            print(f"[警告] 忽略未知相位 '{p}', 仅支持 A/B/C/N")
            continue
        if p == "N":
            # N相只有电流 (In), 没有电压通道
            i_chs.append("In")
        else:
            u_chs.append(f"U{p.lower()}")
            i_chs.append(f"I{p.lower()}")
    return u_chs, i_chs


def main(folder: str, phases: str = "ABCN", max_samples: int | None = None):

    u_channels, i_channels = resolve_channels(phases)
    print(f"配置: folder={folder}")
    print(f"      phases={phases!r} -> U={u_channels}, I={i_channels}")
    print(f"      max_samples={max_samples}")

    folder_path = Path(folder)
    if not folder_path.is_dir():
        print(f"[错误] 文件夹不存在: {folder_path}")
        sys.exit(1)

    files = find_csv_files(folder_path)
    if not files:
        sys.exit(0)

    print(f"找到 {len(files)} 个csv文件:")
    for i, f in enumerate(files):
        print(f"  [{i+1}] {f.name}")

    plt.ion()
    for idx, f in enumerate(files):
        print(f"\n[{idx+1}/{len(files)}] 正在绘制: {f.name}")
        try:
            df = load_one(f, max_samples)
            print(f"  shape={df.shape}, cols={list(df.columns)}")
        except Exception as e:
            print(f"  [读取失败] {e}")
            continue

        plot_one_file(f, df, u_channels, i_channels)
        # plt.pause(0.1)

    print("\n全部绘制完成. 关闭窗口或按 Ctrl+C 退出.")
    plt.ioff()
    plt.show()


if __name__ == "__main__":
    # ===== 用户配置区 (在此处修改变量) =====
    # 数据文件夹路径
    folder = r"c:\Users\dyshes\Downloads\仪表ADC数据\data\data_4"

    # 要绘制的相位: 'A' | 'B' | 'C' | 'AB' | 'ABC' | 'ABN' 等
    # 'A'   -> Ua, Ia
    # 'B'   -> Ub, Ib
    # 'AB'  -> Ua, Ia, Ub, Ib
    # 'ABC' -> Ua, Ia, Ub, Ib, Uc, Ic
    # 'ABN' -> Ua, Ia, Ub, Ib, In
    phases = "B"
    # phases = "AB"

    # 每个文件最大读取样本数 (None=全部, 数字=前N点, 用于快速预览)
    max_samples = 20000
    max_samples = None
    # ===========================================================

    main(folder, phases, max_samples)
