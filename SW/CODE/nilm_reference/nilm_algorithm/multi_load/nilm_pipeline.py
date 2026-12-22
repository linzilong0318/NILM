"""完整 NILM 流式 Pipeline。

流程：事件检测 → 差分特征提取 → 负荷识别 → 活跃负载管理 → 电量统计

输入：npz 数据文件
输出：
  - 事件检测结果 + 识别结果（CSV）
  - 活跃负载历史
  - 电量统计（分钟级 / 小时级 / 按设备汇总）
  - HTML 可视化报告
"""
import os
import sys
import glob
import json
import datetime
import time
from typing import List, Optional, Dict

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from nilm_algorithm.multi_load.config import (
    SCENARIOS, CH_NAMES, FS, F0, BIN, PERIOD, LABELS, LABEL2ID, ID2LABEL,
    NUM_CLASSES, OUTPUT_DIR, MODEL_DIR, FIG_DIR,
)
from nilm_algorithm.multi_load.step_detector import StepDetector, StepEvent
from nilm_algorithm.multi_load.differential_features import (
    DifferentialFeatureExtractor, BinFeatures, DetectedEvent,
)
from nilm_algorithm.multi_load.load_state_manager import (
    LoadStateManager, ActiveLoad,
)


class NILMPipeline:
    """完整 NILM 流式 Pipeline。"""

    def __init__(self, model_dir: str = None):
        """加载模型和初始化各模块。"""
        if model_dir is None:
            model_dir = os.path.join(MODEL_DIR, 'diff_final')

        # 事件检测器
        self.detector = StepDetector()

        # 差分特征提取器
        self.extractor = DifferentialFeatureExtractor()

        # 活跃负载管理器
        self.state_manager = LoadStateManager(power_threshold=20.0)

        # 加载模型
        self.lgbm_model = None
        self.cnn1d_model = None
        self.cnn2d_model = None
        self.selected_features = None
        self.fusion_weights = dict(lgbm=0.4, cnn1d=0.3, cnn2d=0.3)

        self._load_models(model_dir)

    def _load_models(self, model_dir: str):
        """加载训练好的模型。"""
        # LGBM
        lgbm_path = os.path.join(model_dir, 'lgbm.txt')
        if os.path.exists(lgbm_path):
            try:
                import lightgbm as lgb
                with open(lgbm_path, 'r', encoding='utf-8') as f:
                    model_str = f.read()
                self.lgbm_model = lgb.Booster(model_str=model_str)
                print('[Pipeline] LGBM 已加载')
            except Exception as e:
                print('[Pipeline] LGBM 加载失败: {}'.format(e))

        # CNN1D
        cnn1d_path = os.path.join(model_dir, 'cnn1d.keras')
        if os.path.exists(cnn1d_path):
            try:
                from tensorflow import keras
                self.cnn1d_model = keras.models.load_model(cnn1d_path)
                print('[Pipeline] CNN1D 已加载')
            except Exception as e:
                print('[Pipeline] CNN1D 加载失败: {}'.format(e))

        # CNN2D
        cnn2d_path = os.path.join(model_dir, 'cnn2d.keras')
        if os.path.exists(cnn2d_path):
            try:
                from tensorflow import keras
                self.cnn2d_model = keras.models.load_model(cnn2d_path)
                print('[Pipeline] CNN2D 已加载')
            except Exception as e:
                print('[Pipeline] CNN2D 加载失败: {}'.format(e))

        # 特征列表
        sf_path = os.path.join(model_dir, 'selected_features.txt')
        if os.path.exists(sf_path):
            with open(sf_path, 'r', encoding='utf-8') as f:
                self.selected_features = [line.strip() for line in f]

        # 配置
        cfg_path = os.path.join(model_dir, 'config.json')
        if os.path.exists(cfg_path):
            with open(cfg_path, 'r', encoding='utf-8') as f:
                cfg = json.load(f)
                self.fusion_weights = cfg.get('fusion_weights', self.fusion_weights)

    def _build_bin_features(self, v, i, ts):
        """构建分箱特征（复用 step_detector 的逻辑）。"""
        n = len(ts)
        m = n // self.detector.bin_size
        if m < 10:
            return None

        b = self.detector.bin_size
        v_r = v[:m * b].reshape(m, b)
        i_r = i[:m * b].reshape(m, b)
        ts_bins = ts[:m * b].reshape(m, b).mean(axis=1)

        f0_est = self.detector._est_f0(v_r[0])
        nb = np.arange(b)
        ref1 = np.exp(-2j * np.pi * f0_est * nb / self.detector.fs)
        ref3 = np.exp(-2j * np.pi * 3 * f0_est * nb / self.detector.fs)
        ref5 = np.exp(-2j * np.pi * 5 * f0_est * nb / self.detector.fs)
        ref7 = np.exp(-2j * np.pi * 7 * f0_est * nb / self.detector.fs)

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

        return BinFeatures(
            t=ts_bins, p=p, q=q, rms=rms,
            y_real=y.real, y_imag=y.imag, i3=i3, i5=i5, i7=i7,
        )

    def _classify_event(self, delta_feats, waveform, vi_img):
        """用三模型融合识别负载类型。

        Returns
        -------
        (label, confidence)
        """
        probas = []
        weights = []

        # LGBM
        if self.lgbm_model is not None and self.selected_features is not None:
            X = np.zeros((1, len(self.selected_features)))
            for j, fname in enumerate(self.selected_features):
                if fname in delta_feats:
                    X[0, j] = delta_feats[fname]
            X = np.nan_to_num(X, nan=0.0)
            proba = self.lgbm_model.predict(X)
            proba = np.asarray(proba)
            if proba.ndim == 1:
                proba = proba.reshape(1, -1)
            probas.append(proba[0])
            weights.append(self.fusion_weights['lgbm'])

        # CNN1D
        if self.cnn1d_model is not None:
            X1d = waveform.reshape(1, -1, 1).astype(np.float32)
            proba = self.cnn1d_model.predict(X1d, verbose=0)
            probas.append(np.asarray(proba)[0])
            weights.append(self.fusion_weights['cnn1d'])

        # CNN2D
        if self.cnn2d_model is not None:
            X2d = vi_img[np.newaxis, ..., np.newaxis].astype(np.float32)
            proba = self.cnn2d_model.predict(X2d, verbose=0)
            probas.append(np.asarray(proba)[0])
            weights.append(self.fusion_weights['cnn2d'])

        if not probas:
            return '未知', 0.0

        weights = np.array(weights, dtype=np.float64)
        weights = weights / weights.sum()
        fused = np.zeros_like(probas[0])
        for p, w in zip(probas, weights):
            fused += w * p

        label_id = int(np.argmax(fused))
        confidence = float(np.max(fused))
        return ID2LABEL.get(label_id, '未知'), confidence

    def process_npz(self, npz_path: str, channels: List[int] = None) -> List[dict]:
        """处理一个 npz 文件。

        Returns
        -------
        事件结果列表 [{channel, type, timestamp, device, confidence, delta_p, ...}]
        """
        z = np.load(npz_path)
        ts = z['timestamp']
        v_dict, i_dict = {}, {}
        for ch in range(1, 7):
            kv, ki = 'MCB{}_V'.format(ch), 'MCB{}_I'.format(ch)
            if kv in z and ki in z:
                v_dict[ch] = z[kv]
                i_dict[ch] = z[ki]
        z.close()

        if channels is None:
            channels = sorted(v_dict.keys())

        results = []

        for ch in channels:
            if ch not in v_dict:
                continue

            v = v_dict[ch]
            i = i_dict[ch]

            # 1. 事件检测
            events = self.detector.detect_channel(v, i, ts, ch)
            if not events:
                continue

            # 2. 构建 BinFeatures
            feat = self._build_bin_features(v, i, ts)
            if feat is None:
                continue

            # 3. 对每个事件提取差分特征 + 识别
            for event in events:
                # 构建 DetectedEvent 兼容对象
                settle = 10  # 1s
                steady = 30  # 3s
                pre_s = max(0, event.bin_index - settle - steady)
                pre_e = max(1, event.bin_index - settle)
                post_s = min(len(feat.p) - 1, event.bin_index + settle)
                post_e = min(len(feat.p), event.bin_index + settle + steady)

                diff_event = DetectedEvent(
                    channel=ch,
                    event_type=event.event_type,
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

                # 提取差分特征
                delta_feats, waveform, vi_img = self.extractor.extract(
                    diff_event, feat, v, i)

                # 识别
                device, confidence = self._classify_event(
                    delta_feats, waveform, vi_img)

                # 4. 更新活跃负载列表
                self.state_manager.process_event(
                    channel=ch,
                    event_type=event.event_type,
                    timestamp=event.timestamp,
                    delta_p=event.delta_p,
                    device=device,
                    confidence=confidence,
                    pre_p=event.pre_p,
                    post_p=event.post_p,
                )

                results.append({
                    'channel': ch,
                    'channel_name': CH_NAMES.get(ch, 'CH{}'.format(ch)),
                    'type': event.event_type,
                    'timestamp': event.timestamp,
                    'time_str': datetime.datetime.fromtimestamp(
                        event.timestamp).strftime('%H:%M:%S'),
                    'device': device,
                    'confidence': round(confidence, 4),
                    'delta_p': round(event.delta_p, 1),
                    'pre_p': round(event.pre_p, 1),
                    'post_p': round(event.post_p, 1),
                    'delta_rms': round(event.delta_rms, 4),
                })

        return results

    def process_files(self, npz_paths: List[str], verbose: bool = True) -> pd.DataFrame:
        """处理多个文件。"""
        all_results = []
        for fi, fp in enumerate(npz_paths, 1):
            if verbose:
                t0 = float(np.load(fp, mmap_mode='r')['timestamp'][0])
                print('  [{}/{}] {} ({})'.format(
                    fi, len(npz_paths), os.path.basename(fp),
                    datetime.datetime.fromtimestamp(t0).strftime('%H:%M:%S')))
            results = self.process_npz(fp)
            all_results.extend(results)

        df = pd.DataFrame(all_results)
        return df

    def get_energy_report(self):
        """获取电量统计报告。"""
        energy_minute = self.state_manager.compute_energy('minute')
        energy_hour = self.state_manager.compute_energy('hour')
        energy_device = self.state_manager.compute_energy_by_device()
        event_history = self.state_manager.get_event_history_df()
        return {
            'minute': energy_minute,
            'hour': energy_hour,
            'device': energy_device,
            'events': event_history,
        }


def main():
    """主流程：在所有场景上运行 Pipeline。"""
    print('=' * 60)
    print('NILM 流式 Pipeline')
    print('=' * 60)

    pipeline = NILMPipeline()
    print('Pipeline 初始化完成\n')

    for scenario in SCENARIOS:
        name = scenario['name']
        label = scenario['label']
        print('\n' + '=' * 60)
        print('  {}: {}'.format(name, label))
        print('=' * 60)

        npz_files = []
        for d in scenario['dirs']:
            if os.path.isdir(d):
                npz_files.extend(sorted(glob.glob(os.path.join(d, '*.npz'))))
        if not npz_files:
            continue
        print('  数据文件: {} 个'.format(len(npz_files)))

        t0 = time.time()
        df = pipeline.process_files(npz_files, verbose=True)
        elapsed = time.time() - t0
        print('  处理耗时: {:.1f}s'.format(elapsed))

        if len(df) > 0:
            print('\n  事件检测结果 (前 20 个):')
            print(df[['time_str', 'channel_name', 'type', 'device',
                       'confidence', 'delta_p']].head(20).to_string(index=False))

            # 电量统计
            report = pipeline.get_energy_report()
            if len(report['device']) > 0:
                print('\n  按设备电量统计:')
                print(report['device'].to_string(index=False))

            # 保存结果
            out_dir = os.path.join(OUTPUT_DIR, 'pipeline_results', name)
            os.makedirs(out_dir, exist_ok=True)
            df.to_csv(os.path.join(out_dir, 'events.csv'),
                      index=False, encoding='utf-8-sig')
            if len(report['device']) > 0:
                report['device'].to_csv(
                    os.path.join(out_dir, 'energy_by_device.csv'),
                    index=False, encoding='utf-8-sig')
            if len(report['minute']) > 0:
                report['minute'].to_csv(
                    os.path.join(out_dir, 'energy_minute.csv'),
                    index=False, encoding='utf-8-sig')
            print('\n  结果保存到: {}'.format(out_dir))

    print('\n' + '=' * 60)
    print('Pipeline 运行完成！')
    print('=' * 60)


if __name__ == '__main__':
    main()
