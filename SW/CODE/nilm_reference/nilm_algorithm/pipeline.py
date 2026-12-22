"""NILM 单负载辨识 — 端到端推理 pipeline。

输入: 原始采集的 npz 文件路径列表（或目录）
流程: 事件检测 → 特征提取 → 模型辨识 → 输出结果
输出: 每个检测到的事件的 (时间, 负载类别, 置信度)
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import *
import numpy as np
import pandas as pd


class NILMPipeline:
    def __init__(self, model_dir=None, selected_features=None):
        """加载训练好的模型和特征筛选结果。

        model_dir: 模型目录，默认 MODEL_DIR/final/
        selected_features: 筛选后的特征名列表
        """
        # 模型目录
        if model_dir is None:
            model_dir = os.path.join(MODEL_DIR, 'final')
        self.model_dir = model_dir

        # 加载 selected_features
        if selected_features is not None:
            self.selected_features = list(selected_features)
        else:
            sf_path = os.path.join(OUTPUT_DIR, 'selected_features.csv')
            if os.path.exists(sf_path):
                df_sf = pd.read_csv(sf_path)
                self.selected_features = df_sf['selected_feature'].tolist()
            else:
                self.selected_features = None

        # 加载三个模型
        self.lgbm_model = None
        self.cnn1d_model = None
        self.cnn2d_model = None

        # LightGBM
        lgbm_path = os.path.join(model_dir, 'lgbm.txt')
        if os.path.exists(lgbm_path):
            try:
                import lightgbm as lgb
                self.lgbm_model = lgb.Booster(model_file=lgbm_path)
                print(f'[模型] LightGBM 已加载: {lgbm_path}')
            except Exception as e:
                print(f'[警告] LightGBM 加载失败: {e}')
        else:
            print(f'[警告] LightGBM 模型未找到: {lgbm_path}')

        # CNN1D
        cnn1d_path = os.path.join(model_dir, 'cnn1d.keras')
        if os.path.exists(cnn1d_path):
            try:
                from tensorflow import keras
                self.cnn1d_model = keras.models.load_model(cnn1d_path)
                print(f'[模型] CNN1D 已加载: {cnn1d_path}')
            except Exception as e:
                print(f'[警告] CNN1D 加载失败: {e}')
        else:
            print(f'[警告] CNN1D 模型未找到: {cnn1d_path}')

        # CNN2D
        cnn2d_path = os.path.join(model_dir, 'cnn2d.keras')
        if os.path.exists(cnn2d_path):
            try:
                from tensorflow import keras
                self.cnn2d_model = keras.models.load_model(cnn2d_path)
                print(f'[模型] CNN2D 已加载: {cnn2d_path}')
            except Exception as e:
                print(f'[警告] CNN2D 加载失败: {e}')
        else:
            print(f'[警告] CNN2D 模型未找到: {cnn2d_path}')

        # 检查是否至少有一个模型可用
        if self.lgbm_model is None and self.cnn1d_model is None and self.cnn2d_model is None:
            raise FileNotFoundError(
                f'未找到任何可用模型，请先训练模型并保存到 {model_dir}。\n'
                f'期望文件: lgbm.txt, cnn1d.keras, cnn2d.keras')

    # ------------------------------------------------------------------
    # 事件检测
    # ------------------------------------------------------------------
    def detect_events(self, npz_files):
        """事件检测：复用已有的事件检测算法A。

        返回 {ch: [(t_on, t_off, on_idx, off_idx), ...]}
        on_idx/off_idx 是在拼接数组中的索引，用于截取波形。
        """
        # 将事件检测算法目录加入 sys.path
        event_algo = EVENT_ALGO_DIR
        if event_algo not in sys.path:
            sys.path.insert(0, event_algo)

        from common import extract_features, Features
        from detectors import detect_A

        # 读取原始 npz 文件，拼接时间轴和波形数据
        # 同时记录每个文件在拼接数组中的起始/结束索引
        file_ranges = []  # [(filepath, t_start_idx, t_end_idx, ts0, ts1), ...]
        all_ts = []
        all_v = {ch: [] for ch in range(1, 7)}
        all_i = {ch: [] for ch in range(1, 7)}

        for fp in npz_files:
            z = np.load(fp)
            ts = z['timestamp']
            n = len(ts)
            start_idx = len(all_ts)
            all_ts.append(ts)
            for ch in range(1, 7):
                all_v[ch].append(z[f'MCB{ch}_V'])
                all_i[ch].append(z[f'MCB{ch}_I'])
            file_ranges.append((fp, start_idx, start_idx + n, float(ts[0]), float(ts[-1])))
            del z, ts

        ts_cat = np.concatenate(all_ts)
        v_cat = {ch: np.concatenate(all_v[ch]) for ch in range(1, 7)}
        i_cat = {ch: np.concatenate(all_i[ch]) for ch in range(1, 7)}

        # 用事件检测算法提取特征
        # extract_features() 读取的是固定目录（单负载数据），这里我们自行提取
        # 直接复用 common 中的分箱逻辑
        from common import est_f0, _clean_bins, BIN, FS as EVT_FS

        m_total = len(ts_cat) // BIN
        t_bins = ts_cat[:m_total * BIN].reshape(m_total, BIN).mean(axis=1)

        # 估计工频（取第一段数据）
        f0_est = est_f0(v_cat[1][:min(len(v_cat[1]), 30 * EVT_FS)])

        nb = np.arange(BIN)
        ref1 = np.exp(-2j * np.pi * f0_est * nb / EVT_FS)
        refs_harm = {h: np.exp(-2j * np.pi * h * f0_est * nb / EVT_FS)
                     for h in (3, 5, 7)}

        rms_bins = {}
        for ch in range(1, 7):
            v = v_cat[ch][:m_total * BIN].reshape(m_total, BIN)
            i = i_cat[ch][:m_total * BIN].reshape(m_total, BIN)
            rms = np.sqrt((i ** 2).mean(axis=1))

            # 清理孤立毛刺
            bad = _clean_bins(rms)
            if bad.any():
                idx = np.where(~bad)[0]
                if len(idx) > 1:
                    rms = np.interp(np.arange(m_total), idx, rms[idx])
            rms_bins[ch] = rms

        # 调用 detect_A
        events_raw = detect_A(t_bins, rms_bins)

        # 将事件时间映射回原始拼接数组的索引
        events = {}
        for ch, ev_list in events_raw.items():
            events[ch] = []
            for (t_on, t_off) in ev_list:
                # 在 t_bins 中找到最接近的索引
                on_idx_bin = int(np.argmin(np.abs(t_bins - t_on)))
                off_idx_bin = int(np.argmin(np.abs(t_bins - t_off)))
                # 转换为采样点索引（每个 bin = BIN 个采样点）
                on_idx = on_idx_bin * BIN
                off_idx = off_idx_bin * BIN
                events[ch].append((t_on, t_off, on_idx, off_idx))

        # 保存拼接数据供后续特征提取使用
        self._ts_cat = ts_cat
        self._v_cat = v_cat
        self._i_cat = i_cat
        self._file_ranges = file_ranges

        return events

    # ------------------------------------------------------------------
    # 特征提取
    # ------------------------------------------------------------------
    def extract_event_features(self, npz_files, events):
        """对每个事件提取4类特征。

        返回:
        - traditional_features: list of dict
        - transient_waveforms: list of np.array(1024,)
        - vi_images: list of np.array(128,128)
        - event_info: list of (ch, t_on, t_off)
        """
        # 将特征提取模块加入路径
        fe_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'feature_extraction')
        if fe_dir not in sys.path:
            sys.path.insert(0, fe_dir)

        from feature_extraction.steady_delta import extract_steady_delta, est_f0 as _est_f0
        from feature_extraction.fft_features import extract_fft_features
        from feature_extraction.transient_stats import extract_transient_stats, extract_transient_waveform
        from feature_extraction.vi_trajectory import vi_trajectory_image, _extract_steady_segment as _vi_extract_seg

        traditional_features = []
        transient_waveforms = []
        vi_images = []
        event_info = []

        ts_cat = self._ts_cat
        v_cat = self._v_cat
        i_cat = self._i_cat
        fs = FS

        for ch, ev_list in events.items():
            for (t_on, t_off, on_idx, off_idx) in ev_list:
                # ── 1. 稳态差分特征：截取 t_on 前后各 5s 的波形 ──
                # 需要足够的前背景段和后稳态段
                pre_s = int(5.0 * fs)
                post_s = int(8.0 * fs)
                seg_start = max(0, on_idx - pre_s)
                seg_end = min(len(i_cat[ch]), off_idx + post_s)
                v_seg = v_cat[ch][seg_start:seg_end]
                i_seg = i_cat[ch][seg_start:seg_end]

                if len(i_seg) < BIN * 5:
                    # 信号太短，跳过
                    continue

                # 稳态差分特征
                steady_feats = extract_steady_delta(v_seg, i_seg, fs=fs, f0=F0)

                # ── 2. 频域特征：截取 t_on 后 2~5s 的稳态电流 ──
                fft_start = on_idx + int(2.0 * fs)
                fft_end = on_idx + int(5.0 * fs)
                fft_start = max(0, min(fft_start, len(i_cat[ch])))
                fft_end = max(0, min(fft_end, len(i_cat[ch])))
                if fft_end <= fft_start:
                    fft_end = min(fft_start + int(1.0 * fs), len(i_cat[ch]))
                i_steady = i_cat[ch][fft_start:fft_end]
                v_steady = v_cat[ch][fft_start:fft_end]

                if len(v_steady) > 0:
                    f0_est = _est_f0(v_steady[:min(len(v_steady), 30 * fs)], fs)
                else:
                    f0_est = F0

                fft_feats = extract_fft_features(i_steady, fs=fs, f0=f0_est,
                                                 n_harmonics=N_HARMONICS)

                # ── 3. 暂态统计特征 + 波形 ──
                # 截取 t_on 前后 0.5s + 1.0s
                tr_pre = int(TRANSIENT_PRE * fs)
                tr_post = int(TRANSIENT_POST * fs)
                tr_start = max(0, on_idx - tr_pre)
                tr_end = min(len(i_cat[ch]), on_idx + tr_post)
                v_tr = v_cat[ch][tr_start:tr_end]
                i_tr = i_cat[ch][tr_start:tr_end]

                # 暂态统计（需要完整波形来检测投切点，这里用截取段）
                transient_stats = extract_transient_stats(v_tr, i_tr, fs=fs)

                # 暂态波形：用拼接数组中 t_on 附近的数据
                tr_wave_start = max(0, on_idx - tr_pre)
                tr_wave_end = min(len(i_cat[ch]), on_idx + tr_post)
                i_tr_full = i_cat[ch][tr_wave_start:tr_wave_end]
                v_tr_full = v_cat[ch][tr_wave_start:tr_wave_end]
                waveform = extract_transient_waveform(v_tr_full, i_tr_full, fs=fs,
                                                      target_len=TRANSIENT_DOWNSAMPLE)

                # ── 4. V-I 轨迹图：截取 t_on 后 2~5s 的 V/I 稳态段 ──
                vi_start = on_idx + int(2.0 * fs)
                vi_end = on_idx + int(5.0 * fs)
                vi_start = max(0, min(vi_start, len(v_cat[ch])))
                vi_end = max(0, min(vi_end, len(v_cat[ch])))
                if vi_end <= vi_start:
                    vi_end = min(vi_start + VI_CYCLES * PERIOD, len(v_cat[ch]))
                v_vi = v_cat[ch][vi_start:vi_end]
                i_vi = i_cat[ch][vi_start:vi_end]

                if len(v_vi) < PERIOD:
                    # 不足一个周期，取末尾段
                    n_pts = VI_CYCLES * PERIOD
                    v_vi = v_cat[ch][max(0, len(v_cat[ch]) - n_pts):]
                    i_vi = i_cat[ch][max(0, len(i_cat[ch]) - n_pts):]

                vi_img = vi_trajectory_image(v_vi, i_vi, img_size=VI_IMG_SIZE)

                # 合并传统特征（稳态差分 + 频域 + 暂态统计）
                feat_dict = {}
                feat_dict.update(steady_feats)
                feat_dict.update(fft_feats)
                feat_dict.update(transient_stats)

                traditional_features.append(feat_dict)
                transient_waveforms.append(waveform)
                vi_images.append(vi_img)
                event_info.append((ch, t_on, t_off))

        return traditional_features, transient_waveforms, vi_images, event_info

    # ------------------------------------------------------------------
    # 模型辨识
    # ------------------------------------------------------------------
    def classify(self, traditional_features, transient_waveforms, vi_images):
        """三模型融合辨识。

        返回 list of (label, confidence)
        """
        n = len(traditional_features)
        if n == 0:
            return []

        # 收集所有可用模型的概率预测
        probas = []
        weights = []

        # ── LightGBM ──
        if self.lgbm_model is not None:
            # 构建特征矩阵
            df_feats = pd.DataFrame(traditional_features)
            # 如果有 selected_features，按顺序选取
            if self.selected_features is not None:
                X = np.zeros((n, len(self.selected_features)))
                for j, fname in enumerate(self.selected_features):
                    if fname in df_feats.columns:
                        X[:, j] = df_feats[fname].values
                    else:
                        X[:, j] = 0.0
            else:
                # 使用全部特征（按列名排序）
                feat_cols = sorted(df_feats.columns)
                X = df_feats[feat_cols].values

            X = np.nan_to_num(X, nan=0.0)
            proba_lgbm = self.lgbm_model.predict(X)
            proba_lgbm = np.asarray(proba_lgbm)
            if proba_lgbm.ndim == 1:
                proba_lgbm = np.column_stack([1 - proba_lgbm, proba_lgbm])
            probas.append(proba_lgbm)
            weights.append(FUSION_WEIGHTS['lgbm'])

        # ── CNN1D ──
        if self.cnn1d_model is not None:
            X1d = np.array(transient_waveforms, dtype=np.float32)
            if X1d.ndim == 1:
                X1d = X1d.reshape(1, -1)
            X1d = X1d[..., np.newaxis]  # (n, 1024, 1)
            proba_cnn1d = self.cnn1d_model.predict(X1d, verbose=0)
            proba_cnn1d = np.asarray(proba_cnn1d)
            probas.append(proba_cnn1d)
            weights.append(FUSION_WEIGHTS['cnn1d'])

        # ── CNN2D ──
        if self.cnn2d_model is not None:
            X2d = np.array(vi_images, dtype=np.float32)
            if X2d.ndim == 2:
                X2d = X2d[np.newaxis, ...]
            X2d = X2d[..., np.newaxis]  # (n, 128, 128, 1)
            proba_cnn2d = self.cnn2d_model.predict(X2d, verbose=0)
            proba_cnn2d = np.asarray(proba_cnn2d)
            probas.append(proba_cnn2d)
            weights.append(FUSION_WEIGHTS['cnn2d'])

        if not probas:
            raise RuntimeError('无可用模型进行预测')

        # 加权融合
        weights = np.array(weights, dtype=np.float64)
        weights = weights / weights.sum()  # 归一化

        fused_proba = np.zeros_like(probas[0])
        for p, w in zip(probas, weights):
            fused_proba += w * p

        # 取最大概率的类别
        labels = np.argmax(fused_proba, axis=1)
        confidences = np.max(fused_proba, axis=1)

        results = [(ID2LABEL[int(lab)], float(conf))
                   for lab, conf in zip(labels, confidences)]
        return results

    # ------------------------------------------------------------------
    # 端到端推理
    # ------------------------------------------------------------------
    def run(self, input_path):
        """端到端推理。

        input_path: npz 文件路径列表 或 目录
        返回 DataFrame: [通道, 开启时刻, 关断时刻, 辨识负载, 置信度]
        """
        # 解析输入路径
        if isinstance(input_path, str):
            if os.path.isdir(input_path):
                import glob
                npz_files = sorted(glob.glob(os.path.join(input_path, '*.npz')))
            elif os.path.isfile(input_path):
                npz_files = [input_path]
            else:
                raise FileNotFoundError(f'输入路径不存在: {input_path}')
        elif isinstance(input_path, (list, tuple)):
            npz_files = list(input_path)
        else:
            raise TypeError('input_path 应为文件路径字符串、路径列表或目录')

        if not npz_files:
            raise ValueError('未找到任何 npz 文件')

        print(f'[Pipeline] 输入 {len(npz_files)} 个 npz 文件')

        # 1. 事件检测
        print('[Pipeline] 步骤 1/3: 事件检测 ...')
        events = self.detect_events(npz_files)
        total_events = sum(len(v) for v in events.values())
        print(f'[Pipeline] 检测到 {total_events} 个事件')

        if total_events == 0:
            print('[Pipeline] 未检测到任何事件，返回空结果')
            return pd.DataFrame(columns=['通道', '开启时刻', '关断时刻', '辨识负载', '置信度'])

        # 2. 特征提取
        print('[Pipeline] 步骤 2/3: 特征提取 ...')
        traditional_features, transient_waveforms, vi_images, event_info = \
            self.extract_event_features(npz_files, events)
        print(f'[Pipeline] 提取了 {len(traditional_features)} 个事件的特征')

        if len(traditional_features) == 0:
            print('[Pipeline] 无有效特征，返回空结果')
            return pd.DataFrame(columns=['通道', '开启时刻', '关断时刻', '辨识负载', '置信度'])

        # 3. 模型辨识
        print('[Pipeline] 步骤 3/3: 模型辨识 ...')
        results = self.classify(traditional_features, transient_waveforms, vi_images)

        # 组装结果 DataFrame
        import datetime
        rows = []
        for (ch, t_on, t_off), (label, confidence) in zip(event_info, results):
            t_on_str = datetime.datetime.fromtimestamp(t_on).strftime('%H:%M:%S.%f')[:-3]
            t_off_str = datetime.datetime.fromtimestamp(t_off).strftime('%H:%M:%S.%f')[:-3]
            rows.append({
                '通道': f'CH{ch}',
                '开启时刻': t_on_str,
                '关断时刻': t_off_str,
                '辨识负载': label,
                '置信度': round(confidence, 4),
            })

        df = pd.DataFrame(rows)
        return df


def main():
    """命令行入口。

    用法: python pipeline.py <npz文件或目录>
    """
    import argparse
    import datetime

    ap = argparse.ArgumentParser(description='NILM 端到端推理 Pipeline')
    ap.add_argument('input', help='npz 文件路径或包含 npz 文件的目录')
    ap.add_argument('--model-dir', default=None, help='模型目录（默认 MODEL_DIR/final/）')
    args = ap.parse_args()

    print('=' * 60)
    print('NILM 单负载辨识 — 端到端推理')
    print('=' * 60)

    # 初始化 pipeline
    pipeline = NILMPipeline(model_dir=args.model_dir)

    # 运行推理
    df = pipeline.run(args.input)

    # 打印结果
    print('\n' + '=' * 60)
    print('辨识结果')
    print('=' * 60)
    if len(df) > 0:
        pd.set_option('display.width', 200)
        pd.set_option('display.max_columns', None)
        print(df.to_string(index=False))

        # 保存 CSV
        out_path = os.path.join(OUTPUT_DIR, 'pipeline_results.csv')
        df.to_csv(out_path, index=False, encoding='utf-8-sig')
        print(f'\n结果已保存到: {out_path}')
    else:
        print('未检测到任何事件或无辨识结果。')


if __name__ == '__main__':
    main()
