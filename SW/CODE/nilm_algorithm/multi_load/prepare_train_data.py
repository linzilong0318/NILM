"""差分特征训练数据准备。

从单负载数据和多负载切分片段中提取差分特征，构建训练集。

数据源：
  1. 单负载切分数据（25个负载 npz）：每个文件包含一次投切，
     用 step_detector 检测投切点，提取差分特征
  2. 多负载切分片段（多个 npz）：从文件名解析负载组合标签，
     在每个负载的投切点提取差分特征

输出：
  - features.csv: 传统差分特征（20维）
  - waveforms.npz: 差分电流波形（128点）
  - vi_images.npz: 差分 V-I 轨迹图（128×128）
  - labels.csv: 标签（load_name, label, channel, source）
"""
import os
import sys
import glob
import re
import datetime

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from nilm_algorithm.multi_load.config import (
    FS, F0, BIN, PERIOD, LABELS, LABEL2ID, ID2LABEL, NUM_CLASSES,
    SINGLE_LOAD_SPLIT_DIR, MULTI_LOAD_SPLIT_DIR,
    OUTPUT_DIR, MODEL_DIR, PROJECT_DIR,
)
from nilm_algorithm.multi_load.step_detector import StepDetector
from nilm_algorithm.multi_load.differential_features import (
    DifferentialFeatureExtractor, DELTA_FEAT_NAMES,
)


def load_npz(filepath, channel):
    """加载 npz 文件指定通道的 V/I。"""
    z = np.load(filepath)
    v = z['MCB{}_V'.format(channel)].astype(np.float64)
    i = z['MCB{}_I'.format(channel)].astype(np.float64)
    ts = z['timestamp']
    z.close()
    return v, i, ts


def extract_from_single_load(detector, extractor):
    """从单负载切分数据提取差分特征。

    每个文件包含一次投切，用 step_detector 检测事件点。
    """
    # 单负载定义（从 nilm_algorithm.config 复制，避免跨包依赖）
    SINGLE_LOAD_FILES = {
        'LED1':       ('LED灯', 'LED1_133s.npz',       3),
        'LED2':       ('LED灯', 'LED2_14s.npz',        3),
        'LED3':       ('LED灯', 'LED3_13s.npz',        3),
        'LED4':       ('LED灯', 'LED4_13s.npz',        3),
        'LED5':       ('LED灯', 'LED5_14s.npz',        3),
        'LED6':       ('LED灯', 'LED6_134s.npz',       3),
        '电视':        ('电视', '电视_150s.npz',         1),
        '吸尘器':      ('吸尘器', '吸尘器_169s.npz',     1),
        '电取暖器':    ('电取暖器', '电取暖器_186s.npz', 1),
        '电风扇':      ('电风扇', '电风扇_108s.npz',     1),
        '跑步机':      ('跑步机', '跑步机_330s.npz',     1),
        '微波炉':      ('微波炉', '微波炉_319s.npz',     6),
        '电压力锅':    ('电压力锅', '电压力锅_204s.npz', 6),
        '烤箱':        ('烤箱', '烤箱_137s.npz',         6),
        '烧水壶':      ('烧水壶', '烧水壶_291s.npz',     6),
        '洗碗机':      ('洗碗机', '洗碗机_1526s.npz',    6),
        '电饭煲':      ('电饭煲', '电饭煲_711s.npz',     6),
        '洗衣机含泵':  ('洗衣机含泵', '洗衣机含水泵_2159s.npz', 4),
        '吹风机':      ('吹风机', '吹风机_157s.npz',     4),
        '烘干机':      ('烘干机', '烘干机_233s.npz',     4),
        '水泵':        ('水泵', '水泵_1875s.npz',        4),
        '空调':        ('空调', '空调_411s.npz',         5),
        '抽油烟机':    ('抽油烟机', '抽油烟机_258s.npz', 2),
        '空气炸锅':    ('空气炸锅', '空气炸锅_145s.npz', 2),
        '电磁炉':      ('电磁炉', '电磁炉_245s.npz',     2),
    }

    samples = []
    waveforms = []
    vi_images = []

    for load_name, (label, filename, channel) in SINGLE_LOAD_FILES.items():
        filepath = os.path.join(SINGLE_LOAD_SPLIT_DIR, filename)
        if not os.path.exists(filepath):
            continue

        print('  单负载: {} ({}) ...'.format(load_name, label), end=' ')

        v, i, ts = load_npz(filepath, channel)

        # 检测事件
        events = detector.detect_channel(v, i, ts, channel)
        if not events:
            print('无事件')
            continue

        # 取第一个 on 事件
        on_events = [e for e in events if e.event_type == 'on']
        if not on_events:
            on_events = events  # 退化为取第一个事件

        # 对每个事件提取差分特征
        # 先提取分箱特征
        t_bins, p_bins, rms_bins = detector._extract_p_rms(v, i, ts)
        if t_bins is None:
            print('特征提取失败')
            continue

        # 构建 BinFeatures 兼容对象
        from nilm_algorithm.multi_load.differential_features import BinFeatures
        feat = _build_bin_features(v, i, ts, detector)
        if feat is None:
            print('分箱失败')
            continue

        # 清理功率
        p_clean = detector._despike(feat.p)

        for event in on_events[:3]:  # 最多取3个事件
            # 构建 DetectedEvent 兼容对象
            from nilm_algorithm.multi_load.differential_features import DetectedEvent as DiffEvent
            settle = 10  # 1s
            steady = 30  # 3s
            pre_s = max(0, event.bin_index - settle - steady)
            pre_e = max(1, event.bin_index - settle)
            post_s = min(len(p_clean) - 1, event.bin_index + settle)
            post_e = min(len(p_clean), event.bin_index + settle + steady)

            diff_event = DiffEvent(
                channel=channel,
                event_type=event.event_type,
                timestamp=event.timestamp,
                bin_index=event.bin_index,
                delta_p=event.delta_p,
                delta_q=0,  # 由 extractor 填充
                delta_rms=event.delta_rms,
                pre_p=event.pre_p,
                post_p=event.post_p,
                pre_q=0,
                post_q=0,
                pre_rms=event.pre_rms,
                post_rms=event.post_rms,
                pre_bin_range=(pre_s, pre_e),
                post_bin_range=(post_s, post_e),
            )

            delta_feats, waveform, vi_img = extractor.extract(diff_event, feat, v, i)

            row = {
                'load_name': load_name,
                'label': label,
                'label_id': LABEL2ID[label],
                'channel': channel,
                'source': 'single',
                'delta_p_actual': event.delta_p,
            }
            row.update(delta_feats)
            samples.append(row)
            waveforms.append(waveform)
            vi_images.append(vi_img)

        print('提取 {} 个样本'.format(min(len(on_events), 3)))

    return samples, waveforms, vi_images


def extract_from_multi_load(detector, extractor):
    """从多负载切分片段提取差分特征。

    文件名格式：负载组合_CHx_时长s.npz
    如 "抽油烟机+电磁炉+空气炸锅_CH2_134s.npz"
    从文件名解析每个负载，在功率阶跃点提取差分特征。
    """
    samples = []
    waveforms = []
    vi_images = []

    # 遍历多负载切分目录
    multi_dirs = []
    if os.path.isdir(MULTI_LOAD_SPLIT_DIR):
        for d in sorted(glob.glob(os.path.join(MULTI_LOAD_SPLIT_DIR, '*'))):
            if os.path.isdir(d):
                multi_dirs.append(d)

    for mdir in multi_dirs:
        npz_files = sorted(glob.glob(os.path.join(mdir, '*.npz')))
        for fp in npz_files:
            basename = os.path.basename(fp)
            # 解析文件名：负载组合_CHx_时长s.npz
            m = re.match(r'(.+)_CH(\d+)_(\d+)s', basename)
            if not m:
                continue
            loads_str = m.group(1)
            ch = int(m.group(2))

            # 解析负载组合（按 + 分割）
            load_names = loads_str.split('+')

            # 为每个负载名匹配标签
            labels_for_file = []
            for ln in load_names:
                # 尝试匹配已知标签
                matched = False
                for label in LABELS:
                    if label in ln or ln in label:
                        labels_for_file.append((ln, label))
                        matched = True
                        break
                if not matched:
                    # 洗衣机含泵 -> 洗衣机含泵
                    if '洗衣' in ln:
                        labels_for_file.append((ln, '洗衣机含泵'))
                    elif 'LED' in ln:
                        labels_for_file.append((ln, 'LED灯'))
                    else:
                        labels_for_file.append((ln, ln))

            if not labels_for_file:
                continue

            # 加载数据
            v, i, ts = load_npz(fp, ch)
            events = detector.detect_channel(v, i, ts, ch)
            if not events:
                continue

            # 构建 BinFeatures
            feat = _build_bin_features(v, i, ts, detector)
            if feat is None:
                continue

            p_clean = detector._despike(feat.p)

            # 按事件顺序分配标签（on 事件依次对应文件名中的负载）
            on_events = [e for e in events if e.event_type == 'on']
            for idx, event in enumerate(on_events[:len(labels_for_file)]):
                load_name, label = labels_for_file[idx]

                settle = 10
                steady = 30
                pre_s = max(0, event.bin_index - settle - steady)
                pre_e = max(1, event.bin_index - settle)
                post_s = min(len(p_clean) - 1, event.bin_index + settle)
                post_e = min(len(p_clean), event.bin_index + settle + steady)

                from nilm_algorithm.multi_load.differential_features import DetectedEvent as DiffEvent
                diff_event = DiffEvent(
                    channel=ch,
                    event_type='on',
                    timestamp=event.timestamp,
                    bin_index=event.bin_index,
                    delta_p=event.delta_p,
                    delta_q=0,
                    delta_rms=event.delta_rms,
                    pre_p=event.pre_p,
                    post_p=event.post_p,
                    pre_q=0,
                    post_q=0,
                    pre_rms=event.pre_rms,
                    post_rms=event.post_rms,
                    pre_bin_range=(pre_s, pre_e),
                    post_bin_range=(post_s, post_e),
                )

                delta_feats, waveform, vi_img = extractor.extract(diff_event, feat, v, i)

                if label not in LABEL2ID:
                    continue

                row = {
                    'load_name': load_name,
                    'label': label,
                    'label_id': LABEL2ID[label],
                    'channel': ch,
                    'source': 'multi',
                    'delta_p_actual': event.delta_p,
                }
                row.update(delta_feats)
                samples.append(row)
                waveforms.append(waveform)
                vi_images.append(vi_img)

        print('  多负载目录 {}: {} 个文件'.format(
            os.path.basename(mdir), len(npz_files)))

    return samples, waveforms, vi_images


def _build_bin_features(v, i, ts, detector):
    """构建 BinFeatures 对象。"""
    import numpy as np
    n = len(ts)
    m = n // detector.bin_size
    if m < 10:
        return None

    b = detector.bin_size
    v_r = v[:m * b].reshape(m, b)
    i_r = i[:m * b].reshape(m, b)
    ts_bins = ts[:m * b].reshape(m, b).mean(axis=1)

    f0_est = detector._est_f0(v_r[0])
    nb = np.arange(b)
    ref1 = np.exp(-2j * np.pi * f0_est * nb / detector.fs)
    ref3 = np.exp(-2j * np.pi * 3 * f0_est * nb / detector.fs)
    ref5 = np.exp(-2j * np.pi * 5 * f0_est * nb / detector.fs)
    ref7 = np.exp(-2j * np.pi * 7 * f0_est * nb / detector.fs)

    v1 = (v_r * ref1).sum(axis=1) * (2.0 / b)
    i1 = (i_r * ref1).sum(axis=1) * (2.0 / b)
    s = 0.5 * v1 * np.conj(i1)
    p = s.real.copy()
    q = s.imag.copy()
    rms = np.sqrt((i_r ** 2).mean(axis=1))

    v1_mag = np.abs(v1)
    ok = v1_mag > np.median(v1_mag) * 0.3
    y = np.full(m, np.nan + 1j * np.nan)
    y[ok] = i1[ok] / v1[ok]
    if (~ok).any() and ok.any():
        iok, ibad = np.where(ok)[0], np.where(~ok)[0]
        if len(iok) > 1:
            y[ibad] = (np.interp(ibad, iok, y[iok].real) +
                       1j * np.interp(ibad, iok, y[iok].imag))

    i3 = np.abs((i_r * ref3).sum(axis=1)) * (2.0 / b)
    i5 = np.abs((i_r * ref5).sum(axis=1)) * (2.0 / b)
    i7 = np.abs((i_r * ref7).sum(axis=1)) * (2.0 / b)

    from nilm_algorithm.multi_load.differential_features import BinFeatures
    return BinFeatures(
        t=ts_bins, p=p, q=q, rms=rms,
        y_real=y.real, y_imag=y.imag, i3=i3, i5=i5, i7=i7,
    )


def main():
    """主流程：提取差分特征并保存训练数据。"""
    print('=' * 60)
    print('差分特征训练数据准备')
    print('=' * 60)

    detector = StepDetector()
    extractor = DifferentialFeatureExtractor()

    # 1. 单负载数据
    print('\n── 从单负载数据提取 ──')
    single_samples, single_waves, single_imgs = extract_from_single_load(detector, extractor)
    print('  单负载样本数: {}'.format(len(single_samples)))

    # 2. 多负载数据
    print('\n── 从多负载数据提取 ──')
    multi_samples, multi_waves, multi_imgs = extract_from_multi_load(detector, extractor)
    print('  多负载样本数: {}'.format(len(multi_samples)))

    # 合并
    all_samples = single_samples + multi_samples
    all_waves = single_waves + multi_waves
    all_imgs = single_imgs + multi_imgs

    print('\n── 汇总 ──')
    print('  总样本数: {}'.format(len(all_samples)))

    # 统计各类别
    df = pd.DataFrame(all_samples)
    print('\n  各类别样本数:')
    for label in LABELS:
        cnt = len(df[df['label'] == label])
        if cnt > 0:
            print('    {:<12s}: {}'.format(label, cnt))

    # 保存
    out_dir = os.path.join(OUTPUT_DIR, 'diff_train_data')
    os.makedirs(out_dir, exist_ok=True)

    # CSV
    csv_path = os.path.join(out_dir, 'diff_features.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print('\n  特征 CSV: {}'.format(csv_path))

    # 波形
    wave_path = os.path.join(out_dir, 'diff_waveforms.npz')
    np.savez(wave_path, waveforms=np.array(all_waves, dtype=np.float32))
    print('  波形: {} shape={}'.format(wave_path, np.array(all_waves).shape))

    # V-I 图
    vi_path = os.path.join(out_dir, 'diff_vi_images.npz')
    np.savez(vi_path, images=np.array(all_imgs, dtype=np.float32))
    print('  V-I 图: {} shape={}'.format(vi_path, np.array(all_imgs).shape))

    # 标签
    labels_path = os.path.join(out_dir, 'labels.csv')
    df[['load_name', 'label', 'label_id', 'channel', 'source', 'delta_p_actual']].to_csv(
        labels_path, index=False, encoding='utf-8-sig')
    print('  标签: {}'.format(labels_path))

    print('\n训练数据准备完成！')


if __name__ == '__main__':
    main()
