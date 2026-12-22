"""从切分后的单负载 npz 计算真实功率统计。

输出：power_stats.csv + 控制台表格
指标（基于 1s 窗）：
  P_mean / P_median / P_p95 / P_max   —— 运行期有功功率 (W)
  I_rms_mean / I_rms_max              —— 运行期电流 RMS (A)
  I_peak_100ms                        —— 0.1s 窗最大 RMS（近似启动冲击）
  duty                                —— 运行期功率 > 50%*P_max 的时间占比（循环负载特征）
"""
import glob
import os

import numpy as np
import pandas as pd

SPLIT_DIR = r'd:\Workspace\PythonSpace\NILM_嘉兴\单负载切分'
OUT_CSV = r'd:\Workspace\PythonSpace\NILM_嘉兴\power_stats.csv'
FS = 6400

# (文件名前缀, MCB) —— 便于归类；水泵/洗衣机含水泵特判
PREFIX_MCB = {
    'LED1': 3, 'LED2': 3, 'LED3': 3, 'LED4': 3, 'LED5': 3, 'LED6': 3,
    '吸尘器': 1, '吹风机': 4, '微波炉': 6, '抽油烟机': 2, '洗衣机含水泵': 4,
    '水泵': 4, '洗碗机': 6, '烘干机': 4, '烤箱': 6, '烧水壶': 6, '电压力锅': 6,
    '电取暖器': 1, '电磁炉': 2, '电视': 1, '电风扇': 1, '电饭煲': 6,
    '空气炸锅': 2, '空调': 5, '跑步机': 1,
}


def file_prefix(path):
    base = os.path.basename(path)
    return base.split('_')[0]


def analyze(path):
    z = np.load(path)
    vk = [k for k in z.files if k.endswith('_V')][0]
    ch = vk.split('_')[0]
    v = z[vk].astype(np.float64)
    i = z[f'{ch}_I'].astype(np.float64)
    ts = z['timestamp']
    del z

    b = FS  # 1s 窗
    m = len(i) // b
    v, i, ts = v[:m * b], i[:m * b], ts[:m * b]
    v2 = v.reshape(m, b)
    i2 = i.reshape(m, b)
    p = (v2 * i2).mean(axis=1)          # 1s 平均有功 W
    ir = np.sqrt((i2 ** 2).mean(axis=1))  # 1s RMS 电流 A
    vr = np.sqrt((v2 ** 2).mean(axis=1))

    # 0.1s 窗功率/RMS，中值滤波剔尖峰后做 1s 平滑，用于运行期检测
    b01 = int(FS * 0.1)
    m01 = len(i) // b01
    if m01 > 0:
        i01 = i[:m01 * b01].reshape(m01, b01)
        v01 = v[:m01 * b01].reshape(m01, b01)
        p01 = (v01 * i01).mean(axis=1)
        s01 = np.sqrt((i01 ** 2).mean(axis=1))
        k = 10
        pad = np.pad(s01, k, mode='edge')
        med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1), axis=1)
        s01 = np.where(s01 > med * 4.0 + 0.05, med, s01)
        m01s = m01 // 10
        ir_s = s01[:m01s * 10].reshape(m01s, 10).mean(axis=1)
        p_s = p01[:m01s * 10].reshape(m01s, 10).mean(axis=1)
    else:
        ir_s, p_s = ir, p

    # 基线（文件首尾各 5s 余量，无负载）
    base_p = np.median(np.concatenate([p_s[:5], p_s[-5:]]))
    on = p_s > max(base_p + 5.0, 8.0)    # 有功 > 8W 视为运行
    idx = np.where(on)[0]
    if len(idx) > 0:
        lo, hi = idx[0], idx[-1]
        on_slice = slice(lo, hi + 1)
        po = p[on_slice]
        iro = ir[on_slice]
    else:
        on_slice = slice(0, m)
        po, iro = p, ir
    dur_on = (hi - lo + 1) if len(idx) > 0 else m

    # 0.1s 窗最大 RMS（启动冲击近似）
    b2 = int(FS * 0.1)
    m2 = len(i) // b2
    if m2 > 0:
        ip100 = np.sqrt((i[:m2 * b2].reshape(m2, b2) ** 2).mean(axis=1)).max()
    else:
        ip100 = float(iro.max())

    return {
        'ch': int(ch[3]),
        'P_mean': float(po.mean()),
        'P_median': float(np.median(po)),
        'P_p95': float(np.percentile(po, 95)),
        'P_max': float(po.max()),
        'I_rms_mean': float(iro.mean()),
        'I_rms_max': float(iro.max()),
        'I_peak_100ms': float(ip100),
        'V_rms': float(np.median(vr)),
        'duty>50%': float((po > 0.5 * np.percentile(po, 95)).mean()),
        'on_s': int(dur_on),
    }


def main():
    rows = []
    for path in sorted(glob.glob(os.path.join(SPLIT_DIR, '*.npz'))):
        pref = file_prefix(path)
        r = {'负载': pref, 'MCB': PREFIX_MCB.get(pref, '?')}
        r.update(analyze(path))
        rows.append(r)
        print(f'{pref:<10} MCB{r["MCB"]}  P_mean={r["P_mean"]:7.1f}  '
              f'P_med={r["P_median"]:7.1f}  P_p95={r["P_p95"]:7.1f}  '
              f'P_max={r["P_max"]:7.1f}  duty={r["duty>50%"]:.2f}  '
              f'Irms={r["I_rms_mean"]:5.2f}/{r["I_rms_max"]:5.2f}A  '
              f'I100ms={r["I_peak_100ms"]:5.2f}A')
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False, encoding='utf-8-sig')
    print(f'\n已保存: {OUT_CSV}')


if __name__ == '__main__':
    main()
