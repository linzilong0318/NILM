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
int  nilm_signal_feed(nilm_ctx_t *ctx, const float *v, const float *i,
                      uint32_t n_samples, uint64_t ts_first,
                      uint32_t *used);
int  nilm_signal_detect(nilm_ctx_t *ctx);
int  nilm_signal_raw_bin(const nilm_ctx_t *ctx, int64_t gbin,
                         nilm_chan_t *v, nilm_chan_t *i, int64_t *ts_ms);

/* ── 稳态差分/初始态信号视图 (nilm_features.c) ─────────── */
typedef struct {
    const nilm_chan_t *v_pre;
    const nilm_chan_t *i_pre;
    int  n_pre;
    const nilm_chan_t *v_post;
    const nilm_chan_t *i_post;
    int  n_post;
    int  dir;                   /* +1=接入/初始, -1=切除 */
    int  n_pre_samp, n_post_samp;
    float mean_v_pre, mean_i_pre;
    float mean_v_post, mean_i_post;
    int   z_pre, z_post;
    int   len;                  /* 对齐后可用样本数（PERIOD 整数倍） */
    float mean_v_ref, mean_i_diff;
} nilm_seg_view_t;

/* 由 pre/post 原始 bin 视图初始化；pre 可为 NULL（初始稳态单段） */
int  nilm_view_init(nilm_seg_view_t *view,
                    const nilm_chan_t *v_pre, const nilm_chan_t *i_pre, int n_pre,
                    const nilm_chan_t *v_post, const nilm_chan_t *i_post, int n_post,
                    int dir);
/* 在视图上提取 60 维特征（59 维 + ev_dir）与 144 点差分/稳态单周期波形 */
void nilm_features_extract(nilm_ctx_t *ctx, const nilm_seg_view_t *view,
                           float *feats, float *wave144);

/* ── 模型 (nilm_lgbm.c / nilm_cnn.c) ───────────────────── */
void nilm_lgbm_predict(const float *feats60, float *probs);
void nilm_cnn_predict(const float *wave144, float *probs);

/* 标签名（由 lgbm_data.c 生成） */
const char *nilm_label_name(int id);

#ifdef __cplusplus
}
#endif

#endif /* NILM_INTERNAL_H */
