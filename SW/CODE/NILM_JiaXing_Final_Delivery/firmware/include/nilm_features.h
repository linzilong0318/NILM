/* nilm_features.h —— 轻量 27 维含谐波相位扩展特征（前 21 维=compact 主特征；无动态内存） */
#ifndef NILM_FEATURES_H
#define NILM_FEATURES_H

#include "nilm_config.h"

#ifdef __cplusplus
extern "C" {
#endif

extern const char *const nilm_compact_feature_names[NILM_FEATURES];

/*
 * 由 1 s 原始窗 int16 V/I（6400 点 @ 6400 Hz）提取 27 维特征：
 *   [0..20] compact 基础 21 维（与 Python COMPACT_FEATURE_NAMES 同序）：
 *     logQ,pf,abs_pf,q_over_s,form_i,h3,h5,h7,h9,h11,h13,h15_ratio,thd_i,
 *     zero_frac,halfwave,conduction_angle,vi_major,vi_q1..q4
 *   [21..26] 含谐波相位/几何扩展：h2_cos,h3_cos,h3_sin,h5_sin,vi_minor,vi_aspect
 * 仅用功率/电流标量、128 点整周期平均 + 2..15 次谐波 DFT、V-I 2×2 协方差；无 6400 FFT/STFT/小波/Hilbert。
 * 返回 0 成功；参数非法返回 -1 并清零输出。
 */
int nilm_compact_extract_i16(const int16_t *v, const int16_t *i, int n,
                             double v_scale, double i_scale,
                             float out[NILM_FEATURES]);

int nilm_compact_feature_index(const char *name);

#ifdef __cplusplus
}
#endif

#endif /* NILM_FEATURES_H */
