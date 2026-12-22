#ifndef NILM_INTERNAL_H
#define NILM_INTERNAL_H

#include "nilm.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ── 工具函数 (nilm_util.c) ────────────────────────────── */
float nilm_median_range(const float *x, int n, float *scratch);
float nilm_estimate_noise(const float *x, int n, float *buf1, float *buf2);
void  nilm_despike(const float *x, float *out, int n);

/* ── 信号处理 (nilm_signal.c) ──────────────────────────── */
void nilm_signal_reset(nilm_ctx_t *ctx);
/* 喂入采样, 最多消费到本 bin 攒满; *use 返回消费点数, 返回 1 表示完成一个 bin */
int  nilm_signal_feed(nilm_ctx_t *ctx, const float *v, const float *i,
                      uint32_t n_samples, uint64_t ts_first,
                      uint32_t *used);
/* 在当前 bin 缓冲上运行 v5 检测, 结果写入 ctx->det, 返回事件数 */
int  nilm_signal_detect(nilm_ctx_t *ctx);
/* 取某全局 bin 的原始采样（量化块 + 还原系数）与时间戳; 仍在环内返回 1 */
int  nilm_signal_raw_bin(const nilm_ctx_t *ctx, int64_t gbin,
                         nilm_chan_t *v, nilm_chan_t *i, int64_t *ts_ms);

/* ── 特征提取 (nilm_features.c) ────────────────────────── */
/* 从 n_bins 个连续原始 bin 提取 59 维特征与 144 点单周期 CNN 波形 */
void nilm_features_extract(nilm_ctx_t *ctx, const nilm_chan_t *v_bins,
                           const nilm_chan_t *i_bins, int n_bins,
                           float *feats, float *wave144);

/* ── LGBM 模型 (nilm_lgbm.c) ──────────────────────────── */
void nilm_lgbm_predict(const float *feats59, float *probs);

/* ── CNN 模型 (nilm_cnn.c) ────────────────────────────── */
void nilm_cnn_predict(const float *wave144, float *probs);

/* 标签名（由 lgbm_data.c 生成） */
const char *nilm_label_name(int id);

#ifdef __cplusplus
}
#endif

#endif /* NILM_INTERNAL_H */
