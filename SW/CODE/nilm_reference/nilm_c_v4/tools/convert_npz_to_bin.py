"""将新数据 npz 转为 C 主程序可读的裸二进制.

格式 (小端):
    char     magic[8]   = "NILMBIN1"
    uint32   version    = 1
    uint32   fs         = 7200
    uint64   n_samples
    int64    ts_ms[n_samples]
    int32    ub[n_samples]
    int32    ib[n_samples]

用法:
    python tools/convert_npz_to_bin.py <npz 或目录> --out-dir build/testbin
"""
import argparse
import glob
import os
import struct

import numpy as np


def convert(npz_path, out_path):
    with np.load(npz_path) as z:
        ts = np.asarray(z['timestamp_ms'], dtype='<i8')
        ub = np.asarray(z['Ub'], dtype='<i4')
        ib = np.asarray(z['Ib'], dtype='<i4')
    n = len(ts)
    if not (len(ub) == len(ib) == n):
        raise ValueError(f'长度不一致: {npz_path}')

    with open(out_path, 'wb') as fh:
        fh.write(b'NILMBIN1')
        fh.write(struct.pack('<IIQ', 1, 7200, n))
        fh.write(ts.tobytes())
        fh.write(ub.tobytes())
        fh.write(ib.tobytes())
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src', help='npz 文件或包含 npz 的目录')
    ap.add_argument('--out-dir', default='build/testbin')
    args = ap.parse_args()

    if os.path.isdir(args.src):
        files = sorted(glob.glob(os.path.join(args.src, '**', '*.npz'),
                                 recursive=True))
    else:
        files = [args.src]
    if not files:
        raise SystemExit('未找到 npz 文件')

    os.makedirs(args.out_dir, exist_ok=True)
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0] + '.bin'
        out = os.path.join(args.out_dir, name)
        n = convert(f, out)
        print(f'{os.path.basename(f)} -> {out} ({n} 点, {n / 7200.0:.1f} s)')


if __name__ == '__main__':
    main()
