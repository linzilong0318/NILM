"""V-I 轨迹特征提取。

从稳态段提取 V-I Lissajous 轨迹图和统计特征。

V-I 图：将电压 V 作为 x 轴，电流 I 作为 y 轴，
用 2D 直方图统计点密度，归一化到 [0,1] 灰度图。

统计特征（~15维）：面积/周长/重心/宽高比/对称度/填充率/主轴角度等，
通过手动计算轨迹的几何特征实现（不依赖 skimage）。
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from feature_extraction.steady_state import find_steady_segment

FS = config.FS
PERIOD = config.PERIOD
VI_CYCLES = config.VI_CYCLES          # 取 5 个工频周期
VI_IMG_SIZE = config.VI_IMG_SIZE      # 图像尺寸
F0_DEFAULT = config.F0

STAT_NAMES = [
    'vi_area', 'vi_perimeter', 'vi_cx', 'vi_cy',
    'vi_width', 'vi_height', 'vi_aspect_ratio',
    'vi_symmetry_x', 'vi_symmetry_y', 'vi_fill_rate',
    'vi_major_axis_angle', 'vi_eccentricity',
    'vi_density_mean', 'vi_density_std', 'vi_density_max',
]


def _extract_steady_segment(v, i, fs=FS):
    """从完整切分信号中提取稳态段（5 个工频周期）。

    使用新的稳态段检测，不依赖投切点。
    从运行段中间取 VI_CYCLES 个周期。
    """
    start, end = find_steady_segment(i, fs)
    n_points = VI_CYCLES * PERIOD

    # 从稳态段中间取 n_points
    mid = (start + end) // 2
    half = n_points // 2
    seg_start = max(start, mid - half)
    seg_end = min(end, seg_start + n_points)
    if seg_end - seg_start < n_points:
        seg_start = max(start, end - n_points)
        seg_end = min(end, seg_start + n_points)

    if seg_end - seg_start < PERIOD:
        seg_start = 0
        seg_end = min(len(i), n_points)

    return v[seg_start:seg_end], i[seg_start:seg_end]


def vi_trajectory_image(v_steady, i_steady, img_size=128):
    """生成 V-I 轨迹灰度图 (img_size x img_size)。

    将 V 作为 x 轴, I 作为 y 轴，用 2D 直方图统计点密度，
    归一化到 [0, 1]。
    """
    if len(v_steady) < 2 or len(i_steady) < 2:
        return np.zeros((img_size, img_size), dtype=np.float64)

    # 归一化到 [-1, 1] 范围
    v_abs_max = np.max(np.abs(v_steady))
    i_abs_max = np.max(np.abs(i_steady))
    if v_abs_max < 1e-12:
        v_abs_max = 1.0
    if i_abs_max < 1e-12:
        i_abs_max = 1.0

    v_norm = v_steady / v_abs_max
    i_norm = i_steady / i_abs_max

    # 2D 直方图统计点密度
    bins = np.linspace(-1, 1, img_size + 1)
    hist, _, _ = np.histogram2d(v_norm, i_norm, bins=[bins, bins])

    # 归一化到 [0, 1]
    if hist.max() > 0:
        hist = hist / hist.max()

    return hist


def vi_trajectory_stats(v_steady, i_steady):
    """计算 V-I 轨迹的统计特征（~15维）。

    面积/周长/重心/宽高比/对称度/填充率/主轴角度等。
    通过 2D 直方图和点集几何特征手动计算。
    """
    if len(v_steady) < 2 or len(i_steady) < 2:
        return {name: 0.0 for name in STAT_NAMES}

    # 归一化
    v_abs_max = np.max(np.abs(v_steady))
    i_abs_max = np.max(np.abs(i_steady))
    if v_abs_max < 1e-12:
        v_abs_max = 1.0
    if i_abs_max < 1e-12:
        i_abs_max = 1.0

    v_norm = v_steady / v_abs_max
    i_norm = i_steady / i_abs_max

    # 生成轨迹图像
    img = vi_trajectory_image(v_norm, i_norm, VI_IMG_SIZE)

    # 二值化（有轨迹的点）
    binary = (img > 0).astype(np.float64)

    # 面积：非零像素数
    area = float(binary.sum())

    # 周长：边界像素数（简化估算——与零像素相邻的非零像素）
    padded = np.pad(binary, 1, mode='constant')
    # 上下左右是否有零
    boundary = ((binary > 0) & (
        (padded[:-2, 1:-1] == 0) | (padded[2:, 1:-1] == 0) |
        (padded[1:-1, :-2] == 0) | (padded[1:-1, 2:] == 0)
    ))
    perimeter = float(boundary.sum())

    # 重心
    if area > 0:
        ys, xs = np.where(binary > 0)
        cx = float(np.mean(xs)) / VI_IMG_SIZE
        cy = float(np.mean(ys)) / VI_IMG_SIZE
    else:
        cx, cy = 0.5, 0.5

    # 宽高比
    if area > 0:
        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()
        width = float(x_max - x_min + 1) / VI_IMG_SIZE
        height = float(y_max - y_min + 1) / VI_IMG_SIZE
    else:
        width, height = 0.0, 0.0
    aspect_ratio = width / max(height, 1e-12)

    # 对称度：左右对称和上下对称
    if area > 0:
        sym_x = float(np.sum(binary * np.fliplr(binary)) / max(area, 1))
        sym_y = float(np.sum(binary * np.flipud(binary)) / max(area, 1))
    else:
        sym_x, sym_y = 0.0, 0.0

    # 填充率：面积 / 包围盒面积
    bbox_area = width * height * VI_IMG_SIZE * VI_IMG_SIZE
    fill_rate = area / max(bbox_area, 1e-12)

    # 主轴角度和离心率（PCA）
    if area > 2:
        points = np.column_stack([v_norm, i_norm])
        cov = np.cov(points.T)
        eigenvalues, eigenvectors = np.linalg.eigh(cov)
        # 最大特征值对应的特征向量
        major_idx = np.argmax(eigenvalues)
        major_vec = eigenvectors[:, major_idx]
        major_angle = float(np.arctan2(major_vec[1], major_vec[0]))
        # 离心率
        lambda1, lambda2 = max(eigenvalues), min(eigenvalues)
        if lambda1 > 1e-12:
            eccentricity = float(np.sqrt(1 - (lambda2 / lambda1) ** 2))
        else:
            eccentricity = 0.0
    else:
        major_angle = 0.0
        eccentricity = 0.0

    # 密度统计
    nonzero = img[binary > 0]
    if len(nonzero) > 0:
        density_mean = float(np.mean(nonzero))
        density_std = float(np.std(nonzero))
        density_max = float(np.max(nonzero))
    else:
        density_mean, density_std, density_max = 0.0, 0.0, 0.0

    result = {
        'vi_area': area,
        'vi_perimeter': perimeter,
        'vi_cx': cx,
        'vi_cy': cy,
        'vi_width': width,
        'vi_height': height,
        'vi_aspect_ratio': aspect_ratio,
        'vi_symmetry_x': sym_x,
        'vi_symmetry_y': sym_y,
        'vi_fill_rate': fill_rate,
        'vi_major_axis_angle': major_angle,
        'vi_eccentricity': eccentricity,
        'vi_density_mean': density_mean,
        'vi_density_std': density_std,
        'vi_density_max': density_max,
    }
    return result


def extract_all_vi():
    """遍历所有切分文件提取 V-I 轨迹特征。

    返回 (stats_df, images_dict)。
    stats_df: DataFrame，含列: load_name, label, channel, 15个统计特征列。
    images_dict: {load_name: np.ndarray of shape (1, img_size, img_size)}
                 每个负载一张 V-I 轨迹图。
    """
    rows = []
    images = {}

    for load_name, (label, filename, channel) in config.LOAD_FILES.items():
        filepath = os.path.join(config.SPLIT_DIR, filename)
        if not os.path.exists(filepath):
            print(f'  [跳过] 文件不存在: {filename}')
            continue
        try:
            z = np.load(filepath)
            v = z[f'MCB{channel}_V'].astype(np.float64)
            i = z[f'MCB{channel}_I'].astype(np.float64)
            z.close()

            # 提取稳态段
            v_seg, i_seg = _extract_steady_segment(v, i, FS)

            # 统计特征
            stats = vi_trajectory_stats(v_seg, i_seg)

            # 图像
            img = vi_trajectory_image(v_seg, i_seg, VI_IMG_SIZE)
            images[load_name] = img[np.newaxis, :, :]  # (1, H, W)

            row = {'load_name': load_name, 'label': label, 'channel': channel}
            row.update(stats)
            rows.append(row)
            print(f'  [完成] {load_name} ({filename})')
        except Exception as e:
            print(f'  [错误] {load_name}: {e}')
            row = {'load_name': load_name, 'label': label, 'channel': channel}
            row.update({name: np.nan for name in STAT_NAMES})
            rows.append(row)
            images[load_name] = np.zeros((1, VI_IMG_SIZE, VI_IMG_SIZE))

    cols = ['load_name', 'label', 'channel'] + STAT_NAMES
    stats_df = pd.DataFrame(rows)[cols]
    return stats_df, images


if __name__ == '__main__':
    stats_df, images = extract_all_vi()
    out_csv = os.path.join(config.CACHE_DIR, 'vi_trajectory_stats.csv')
    out_npz = os.path.join(config.CACHE_DIR, 'vi_images.npz')
    stats_df.to_csv(out_csv, index=False, encoding='utf-8-sig')
    np.savez(out_npz, **images)
    print(f'\nV-I 轨迹统计特征已保存到: {out_csv}')
    print(f'V-I 轨迹图像已保存到: {out_npz}')
    print(stats_df.to_string())
