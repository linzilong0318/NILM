"""合成多负载聚合数据 (单支线单通道).

思路:
  1. 从 95 个单负载录制中，为每个设备级标签选一个稳定的运行段；
  2. 用单周期 FFT 提取各次谐波复电流/电压，得到负载的谐波导纳签名；
  3. 在统一参考电压下重构各负载电流，按场景脚本顺序投切并叠加；
  4. 输出与真实采集一致的 npz (timestamp_ms/Ub/Ib/LoadStatus)，
     同时输出事件真值、区间真值和场景描述。

说明:
  - 合成数据用于算法开发与回归，不能替代现场多负载实测验收；
  - 电压用统一 50 Hz 参考正弦，电流按各负载谐波导纳缩放；
  - 场景时间按整数工频周期对齐，避免人为相位跳变。

用法:
  python stream_pipeline/synth_multiload.py
  python stream_pipeline/synth_multiload.py --duration 60 --noise 1.0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import csv

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (HERE, ROOT, os.path.join(ROOT, 'nilm_algorithm')):
    if p not in sys.path:
        sys.path.insert(0, p)

import new_data_adapter as A          # noqa: E402
import delta_scheme as DS             # noqa: E402

FS = A.FS
PERIOD = A.PERIOD
BIN = A.BIN
N_HARM = 10
BLOCK_CYCLES = 10                      # 合成块长度 10 周期 = 0.2 s
V_DC = 2048.0                          # 模拟 ADC 电压偏置
OUT_DIR = os.path.join(HERE, 'outputs', 'synth_multiload')
MODEL_LABELS_PATH = os.path.join(HERE, 'outputs', 'win02_selected',
                                 'model_root', 'model', 'labels.txt')
MODEL_LABELS = [ln.rstrip('\n').split('\t', 1)[1]
                for ln in open(MODEL_LABELS_PATH, encoding='utf-8') if ln.strip()]


# ── 代表文件选择 ────────────────────────────────────────

def build_file_map() -> dict:
    """{模型标签: [候选文件, ...]}，优先稳态录制。"""
    out = {}
    for f in A.iter_new_files():
        meta = A.parse_filename(f)
        if not A.is_load_file(meta):
            continue
        action = meta.get('action') or ''
        if ('进入' in action and '模式' in action) or \
                ('到达' in action and '保温' in action):
            continue
        lab = DS.device_label(A.label_of(meta))
        if lab not in MODEL_LABELS:
            continue
        out.setdefault(lab, []).append(f)

    def score(path):
        meta = A.parse_filename(path)
        act = meta.get('action') or ''
        s = 0
        if '稳态' in act or '稳定运行' in act:
            s -= 10
        if meta.get('action_type') == 'steady':
            s -= 5
        if meta.get('action_type') in ('on_off', 'toggle'):
            s -= 1
        return s

    for lab in out:
        out[lab].sort(key=score)
    return out


# ── 稳定运行段提取 ──────────────────────────────────────

def _stable_bin_run(p: np.ndarray) -> tuple:
    """返回最长稳定运行 bin 区间 [s, e)，无则返回最大功率附近区间。"""
    n = len(p)
    if n < 10:
        return 0, n
    # 5 bin 中值平滑
    pad = np.pad(p, 2, mode='edge')
    ps = np.median(np.lib.stride_tricks.sliding_window_view(pad, 5), axis=1)
    med = float(np.median(np.abs(ps)))
    thr = max(4.0, 0.08 * med)
    stable = np.abs(ps - np.median(ps)) <= max(0.12 * med, 4.0)
    ok = (ps >= thr) & stable
    best_s, best_e = 0, 0
    s = None
    for i, v in enumerate(ok):
        if v and s is None:
            s = i
        if not v and s is not None:
            if i - s > best_e - best_s:
                best_s, best_e = s, i
            s = None
    if s is not None and len(ok) - s > best_e - best_s:
        best_s, best_e = s, len(ok)
    if best_e - best_s >= 6:
        return best_s, best_e
    # 回退：最大功率附近
    k = int(np.argmax(ps))
    return max(0, k - 5), min(n, k + 6)


def extract_stable_on_segment(rec: dict, min_bins: int = 8):
    """提取稳定运行段原始 v/i (去直流)，返回 (v, i, p_median)。"""
    bins = A.bin_features_new(rec['v'], rec['i'])
    if bins is None:
        return None
    p = np.asarray(bins['p'], dtype=np.float64)
    s, e = _stable_bin_run(p)
    # 去掉两端过渡 bin
    s2 = min(s + 2, max(s, e - min_bins))
    e2 = max(e - 2, s2 + min_bins)
    if e2 - s2 < min_bins:
        s2, e2 = s, e
    if e2 - s2 < 4:
        return None
    vs = s2 * BIN
    ve = min(len(rec['v']), e2 * BIN)
    if ve - vs < PERIOD * 3:
        return None
    v = np.asarray(rec['v'][vs:ve], dtype=np.float64)
    i = np.asarray(rec['i'][vs:ve], dtype=np.float64)
    v = v - v.mean()
    i = i - i.mean()
    n = min(len(v), len(i))
    n -= n % PERIOD
    if n < PERIOD * 3:
        return None
    v, i = v[:n], i[:n]
    p_med = float(np.median(p[s2:e2]))
    return v, i, p_med


def _phasors(v: np.ndarray, i: np.ndarray):
    """逐周期 FFT 平均，返回 1..N_HARM 次复电压/复电流幅值。

    每个周期按电压上升过零对齐后再做 FFT，避免工频微小漂移导致
    多周期复平均的幅值相互抵消。
    """
    n = min(len(v), len(i))
    n -= n % PERIOD
    v = v[:n].reshape(-1, PERIOD)
    i = i[:n].reshape(-1, PERIOD)
    V_list, I_list = [], []
    for k in range(len(v)):
        vv = v[k] - v[k].mean()
        ii = i[k] - i[k].mean()
        rise = np.where((vv[:-1] <= 0) & (vv[1:] > 0))[0]
        z = int(rise[0]) + 1 if len(rise) else 0
        vv = np.roll(vv, -z)
        ii = np.roll(ii, -z)
        fv = np.fft.rfft(vv)
        fi = np.fft.rfft(ii)
        V_list.append(2.0 * fv[1:N_HARM + 1] / PERIOD)
        I_list.append(2.0 * fi[1:N_HARM + 1] / PERIOD)
    return np.mean(V_list, axis=0), np.mean(I_list, axis=0)


def load_signature(path: str, label: str):
    rec = A.load_new_npz(path)
    seg = extract_stable_on_segment(rec)
    if seg is None:
        return None
    v, i, p = seg
    V, I = _phasors(v, i)
    if abs(V[0]) < 1e-9:
        return None
    # 谐波导纳 Y_h = I_h / V_h; V_h 过小时回退到 I_h / V_1
    Y = np.zeros(N_HARM, dtype=np.complex128)
    for h in range(N_HARM):
        if abs(V[h]) > 0.002 * abs(V[0]):
            Y[h] = I[h] / V[h]
        else:
            Y[h] = I[h] / V[0]
    return dict(label=label, path=path, V=V, I=I, Y=Y,
                V1=complex(V[0]), power=float(p),
                n_cycles=len(v) // PERIOD)


# ── 合成 ────────────────────────────────────────────────

def _block(sigs: list, V_ref: np.ndarray, cycles: int = BLOCK_CYCLES):
    n = cycles * PERIOD
    t = np.arange(n)
    v = np.zeros(n, dtype=np.float64)
    i = np.zeros(n, dtype=np.float64)
    for h, Vh in enumerate(V_ref, start=1):
        v += (Vh * np.exp(2j * np.pi * h * t / PERIOD)).real
    for sig in sigs:
        for h in range(N_HARM):
            A_h = sig['Y'][h] * V_ref[h]
            i += (A_h * np.exp(2j * np.pi * (h + 1) * t / PERIOD)).real
    return v, i


def _quantize_seconds(sec: float) -> int:
    """按整数工频周期取整，返回样本数。"""
    return int(round(sec * FS / PERIOD)) * PERIOD


def synth_scenario(name: str, states: list, sigs: dict, V_ref: np.ndarray,
                   noise_std: float, out_dir: str, start_ms: int,
                   tail_s: float = 5.0):
    """states: [(t_start_s, [labels...]), ...] 按时间升序，末状态通常为 []。

    最后一个状态后额外生成 tail_s 秒，保证末尾切除事件可被检测。
    """
    states = sorted(states, key=lambda x: x[0])
    if not states or states[0][0] != 0:
        raise ValueError('states 必须从 t=0 开始')
    total_end = float(states[-1][0]) + float(tail_s)

    v_all, i_all, ts_all = [], [], []
    events = []
    prev_labels = list(states[0][1])
    t_samples = 0

    # 事件真值: 初始状态
    for lab in states[0][1]:
        events.append(dict(t_s=0.0, type='on', device=lab,
                           power_eqw=sigs[lab]['power'], initial=1))

    for si, (t0, labels) in enumerate(states):
        t1 = states[si + 1][0] if si + 1 < len(states) else total_end
        n = _quantize_seconds(max(0.0, t1 - t0))
        if n <= 0:
            continue
        block_v, block_i = _block([sigs[lab] for lab in labels],
                                  V_ref, BLOCK_CYCLES)
        reps = int(np.ceil(n / len(block_v)))
        v = np.tile(block_v, reps)[:n]
        i = np.tile(block_i, reps)[:n]
        ts = np.round(start_ms + (t_samples + np.arange(n)) * 1000.0 / FS)
        v_all.append(v)
        i_all.append(i)
        ts_all.append(ts.astype(np.int64))
        t_samples += n

        if si > 0:
            added = [x for x in labels if x not in prev_labels]
            removed = [x for x in prev_labels if x not in labels]
            for lab in added:
                events.append(dict(t_s=float(t0), type='on', device=lab,
                                   power_eqw=sigs[lab]['power'], initial=0))
            for lab in removed:
                events.append(dict(t_s=float(t0), type='off', device=lab,
                                   power_eqw=-sigs[lab]['power'], initial=0))
        prev_labels = list(labels)

    if not v_all:
        return None
    v = np.concatenate(v_all)
    i = np.concatenate(i_all)
    ts = np.concatenate(ts_all)

    rng = np.random.default_rng(abs(hash(name)) % (2 ** 31))
    i = i + rng.normal(0.0, noise_std, size=len(i))
    v = v + V_DC + rng.normal(0.0, noise_std, size=len(v))
    ub = np.clip(np.rint(v), -2 ** 31, 2 ** 31 - 1).astype(np.int32)
    ib = np.clip(np.rint(i), -2 ** 31, 2 ** 31 - 1).astype(np.int32)
    ls = np.full(len(ts), 255, dtype=np.uint8)

    os.makedirs(out_dir, exist_ok=True)
    npz_path = os.path.join(out_dir, f'{name}.npz')
    np.savez_compressed(npz_path, timestamp_ms=ts, Ub=ub, Ib=ib, LoadStatus=ls)

    total_s = float(ts[-1] - ts[0]) / 1000.0 if len(ts) > 1 else 0.0
    intervals = _build_intervals(states, sigs, total_s)

    with open(os.path.join(out_dir, f'{name}_events.csv'), 'w',
              newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=['t_s', 'type', 'device',
                                           'power_eqw', 'initial'])
        w.writeheader()
        w.writerows(events)
    with open(os.path.join(out_dir, f'{name}_intervals.csv'), 'w',
              newline='', encoding='utf-8-sig') as fh:
        w = csv.DictWriter(fh, fieldnames=['device', 'power_eqw', 't_on_s',
                                           't_off_s', 'duration_s',
                                           'energy_eqwh'])
        w.writeheader()
        w.writerows(intervals)
    meta = dict(name=name, states=states, total_s=total_s,
                noise_std=noise_std,
                ref_v1_counts=float(abs(V_ref[0])),
                npz=os.path.basename(npz_path))
    with open(os.path.join(out_dir, f'{name}_meta.json'), 'w',
              encoding='utf-8') as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    print(f'  {name}: {len(ts)} 点 / {total_s:.1f}s / {len(events)} 事件 -> {npz_path}')
    return npz_path


def _build_intervals(states: list, sigs: dict, total_s: float) -> list:
    """由状态序列生成每个设备的连续运行区间和真值电量."""
    labels = sorted(set(x for _, ls_ in states for x in ls_))
    out = []
    for lab in labels:
        s = None
        for t0, ls_ in states:
            on = lab in ls_
            if on and s is None:
                s = t0
            elif not on and s is not None:
                out.append(_interval_row(lab, sigs, s, t0))
                s = None
        if s is not None:
            out.append(_interval_row(lab, sigs, s, total_s))
    return out


def _interval_row(lab, sigs, t0, t1):
    d = max(0.0, t1 - t0)
    return dict(device=lab, power_eqw=sigs[lab]['power'], t_on_s=t0,
                t_off_s=t1, duration_s=d,
                energy_eqwh=sigs[lab]['power'] * d / 3600.0)


# ── 场景定义 ────────────────────────────────────────────

def default_scenarios(available: set) -> list:
    """返回可用场景; 缺标签的场景自动跳过。"""
    S = [
        ('s1_kettle_led_coffee', [
            (0,  ['苏泊尔电热水壶']),
            (10, ['苏泊尔电热水壶', 'LED吸顶灯']),
            (20, ['苏泊尔电热水壶', 'LED吸顶灯', '美的咖啡机']),
            (35, ['LED吸顶灯', '美的咖啡机']),
            (45, ['美的咖啡机']),
            (55, []),
        ]),
        ('s2_fan_led_charger', [
            (0,  ['TCL电风扇']),
            (10, ['TCL电风扇', 'LED灯']),
            (20, ['TCL电风扇', 'LED灯', '笔记本充电器']),
            (35, ['LED灯', '笔记本充电器']),
            (45, ['笔记本充电器']),
            (55, []),
        ]),
        ('s3_small_bg', [
            (0,  ['LED筒灯']),
            (10, ['LED筒灯', '笔记本充电器']),
            (20, ['LED筒灯', '笔记本充电器', '苏泊尔电热水壶']),
            (35, ['笔记本充电器', '苏泊尔电热水壶']),
            (45, ['苏泊尔电热水壶']),
            (55, []),
        ]),
        ('s4_rice_kettle', [
            (0,  ['电饭煲']),
            (15, ['电饭煲', '苏泊尔电热水壶']),
            (30, ['苏泊尔电热水壶']),
            (45, []),
            (55, []),
        ]),
        ('s5_fan_hairdryer_coffee', [
            (0,  ['TCL电风扇']),
            (10, ['TCL电风扇', '飞科吹风机']),
            (20, ['TCL电风扇', '飞科吹风机', '美的咖啡机']),
            (35, ['飞科吹风机', '美的咖啡机']),
            (45, ['美的咖啡机']),
            (55, []),
        ]),
        ('s6_led_group', [
            (0,  ['LED灯']),
            (8,  ['LED灯', 'LED灯泡']),
            (16, ['LED灯', 'LED灯泡', 'LED筒灯']),
            (24, ['LED灯', 'LED灯泡', 'LED筒灯', 'LED吸顶灯']),
            (36, ['LED灯泡', 'LED筒灯', 'LED吸顶灯']),
            (44, ['LED筒灯', 'LED吸顶灯']),
            (52, ['LED吸顶灯']),
            (60, []),
        ]),
    ]
    out = []
    for name, states in S:
        need = set(x for _, ls_ in states for x in ls_)
        if need.issubset(available):
            out.append((name, states))
        else:
            print(f'  [跳过场景] {name}: 缺少 {sorted(need - available)}')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=OUT_DIR)
    ap.add_argument('--noise', type=float, default=1.0,
                    help='合成电流/电压高斯噪声标准差 (ADC counts)')
    ap.add_argument('--duration', type=float, default=60.0,
                    help='仅用于检查场景长度, 实际由 states 决定')
    args = ap.parse_args()

    files = build_file_map()
    print(f'可用设备级标签 {len(files)} / 模型 {len(MODEL_LABELS)}')
    sigs = {}
    for lab in MODEL_LABELS:
        if lab not in files:
            print(f'  [缺少代表文件] {lab}')
            continue
        for path in files[lab]:
            sig = load_signature(path, lab)
            if sig is not None:
                sigs[lab] = sig
                print(f'  {lab:16s} <- {os.path.basename(path)}  '
                      f'P={sig["power"]:.1f} eqW  cycles={sig["n_cycles"]}')
                break
        if lab not in sigs:
            print(f'  [无法提取稳定段] {lab}')

    if not sigs:
        raise SystemExit('没有可用的负载签名')
    # 参考电压: 优先用电阻类电热水壶的稳态电压波形（含真实电压谐波）
    ref_lab = '苏泊尔电热水壶' if '苏泊尔电热水壶' in sigs else sorted(sigs)[0]
    V_ref = sigs[ref_lab]['V']
    print(f'参考电压 {ref_lab} 基波幅值 {abs(V_ref[0]):.1f} counts')

    scenarios = default_scenarios(set(sigs))
    start_ms = 1797000000000
    for i, (name, states) in enumerate(scenarios):
        synth_scenario(name, states, sigs, V_ref, args.noise,
                       args.out_dir, start_ms + i * 10_000_000)
    print(f'\n合成完成: {len(scenarios)} 个场景 -> {args.out_dir}')


if __name__ == '__main__':
    main()
