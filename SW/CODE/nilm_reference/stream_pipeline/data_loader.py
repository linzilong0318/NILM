"""数据加载与分箱特征提取.

事件检测输入: 多负载数据/ 原始连续波形 -> 0.1s 分箱特征 (P/Q/RMS/谐波).
识别/电量输入: 多负载切分/ 稳态片段 + 单负载切分/ 模板库.
"""
from __future__ import annotations
import os
import glob
import numpy as np
import config as C


def check_alignment(ts, v, i, fs=C.FS):
    """验证 timestamp 与 V/I 逐点对齐 (容忍 1 ms 量化造成的 dt=0)."""
    if not (len(ts) == len(v) == len(i)):
        return False, 'length mismatch'
    if len(ts) < 2:
        return False, 'too short'
    dt = np.diff(ts[:min(len(ts), 1000)])
    if (dt < -1e-9).any():
        return False, 'non-monotonic timestamp'
    # 采样率用整段跨度估计: 7200 Hz 下多数相邻 dt=0, 不能用逐点 dt 的均值
    span = float(ts[-1] - ts[0])
    if span <= 0:
        return False, 'zero duration'
    fs_est = (len(ts) - 1) / span
    if abs(fs_est - fs) > fs * 0.02:
        return False, f'fs mismatch ({fs_est:.1f} Hz)'
    return True, 'ok'


def bin_features(v, i, fs=C.FS, bin_size=C.BIN, power_scale=C.POWER_SCALE):
    """单通道波形 -> 0.1s 分箱特征 (逐 bin 去直流, 功率换算为等效瓦).

    与 new_data_adapter.bin_features_new 共用同一实现, 保证事件检测
    与模板库的 p/q/rms/harm 同量纲 (Q 异构曾导致识别全拒识).

    Returns dict: p, q, rms, harm (均为 1D ndarray, 长度 n_bins).
        p/q 为等效瓦(未标定), rms/harm 为原始 counts.
    """
    import new_data_adapter as A
    f = A.bin_features_new(v, i, fs=fs, bin_size=bin_size,
                           power_scale=power_scale)
    if f is None:
        return None
    return dict(p=f['p'], q=f['q'], rms=f['rms'], harm=f['harm'])


def iter_raw_bins(scene, fs=C.FS):
    """按场景遍历原始 npz, 逐文件产出 (file, ch, t0, feats).

    使用 mmap + 逐通道读取, 避免一次性载入 16 通道大文件.
    scene['files'] 给定时只读这些文件 (新数据: 每个录制一个场景).
    """
    files = list(scene.get('files') or [])
    if not files:
        for d in scene['raw_dirs']:
            # 各场景 npz 层级不一致: AM 在根目录, 其余在 batch*/dataset/session* 子目录
            files.extend(sorted(glob.glob(os.path.join(d, '**', '*.npz'), recursive=True)))
    files = sorted(files, key=lambda f: os.path.basename(f))
    if scene.get('time_range'):
        lo, hi = scene['time_range']
        lo_s, hi_s = lo.replace(':', ''), hi.replace(':', '')
        keep = []
        for f in files:
            bn = os.path.basename(f)
            m = __import__('re').search(r'_(\d{8})_(\d{6})_', bn)
            if not m:
                continue
            start_hms = m.group(2)
            if lo_s <= start_hms <= hi_s:
                keep.append(f)
        files = keep
    for f in files:
        z = np.load(f, mmap_mode='r')
        # 新采集格式: 单支线 timestamp_ms/Ub/Ib, 时间戳为毫秒
        if 'timestamp_ms' in z.files and 'Ub' in z.files and 'Ib' in z.files:
            ts = np.asarray(z['timestamp_ms'], dtype=np.float64) / 1000.0
            v = np.asarray(z['Ub'][:])
            i = np.asarray(z['Ib'][:])
            if len(ts) >= fs:
                ok, msg = check_alignment(ts, v, i, fs)
                feats = bin_features(v, i, fs) if ok else None
                if feats is not None:
                    n = len(feats['p'])
                    feats['t'] = ts[:n * C.BIN:C.BIN]
                    feats['ch'] = 1
                    feats['file'] = os.path.basename(f)
                yield f, 1, feats, msg
            del v, i
            z.close()
            continue
        ts = np.asarray(z['timestamp'])
        if len(ts) < fs:
            z.close()
            continue
        # 逐通道提取, 控制峰值内存
        for ch in range(1, 7):
            vk = f'MCB{ch}_V'
            ik = f'MCB{ch}_I'
            if vk not in z.files or ik not in z.files:
                continue
            v = np.asarray(z[vk][:])
            i = np.asarray(z[ik][:])
            ok, msg = check_alignment(ts, v, i, fs)
            feats = bin_features(v, i, fs) if ok else None
            if feats is not None:
                n = len(feats['p'])
                feats['t'] = ts[:n * C.BIN:C.BIN].astype(np.float64)
                feats['ch'] = ch
                feats['file'] = os.path.basename(f)
            else:
                feats = None
            yield f, ch, feats, msg
            del v, i
        z.close()


def _steady_template(feats, label, fname):
    """从单个录制的分箱特征取运行态模板 (p 上四分位附近 bins 的中位数)."""
    p = feats['p']
    if len(p) < 3:
        return None
    target = float(np.percentile(p, 75))
    if target < C.MIN_POWER_W:
        # 全段低功耗设备 (如 4W LED): 退到 95 分位
        target = float(np.percentile(p, 95))
    if target < C.MIN_POWER_W:
        return None
    mask = np.abs(p - target) <= max(2.0, 0.25 * abs(target))
    idx = np.where(mask)[0]
    if len(idx) < 3:
        idx = np.argsort(p)[-max(3, min(len(p), 10)):]
    return dict(p=float(np.median(p[idx])), q=float(np.median(feats['q'][idx])),
                rms=float(np.median(feats['rms'][idx])),
                harm=float(np.median(feats['harm'][idx])),
                ch=1, n=int(len(idx)), label=label, file=fname)


def load_single_templates():
    """从新采集数据构建单设备模板库: {label: [tpl, ...]}.

    每个录制文件贡献一个运行态模板; 纯待机录制与运行态功率低于
    MIN_POWER_W (4 等效瓦) 的录制不作为模板.
    """
    import new_data_adapter as A
    templates = {}
    for label, files in A.LABEL_FILES.items():
        for rel in files:
            path = os.path.join(A.DATA_DIR, rel)
            if not os.path.exists(path):
                continue
            rec = A.load_new_npz(path)
            feats = A.bin_features_new(rec['v'], rec['i'])
            if feats is None:
                continue
            tpl = _steady_template(feats, label, rel)
            if tpl is not None:
                templates.setdefault(label, []).append(tpl)
    return templates
