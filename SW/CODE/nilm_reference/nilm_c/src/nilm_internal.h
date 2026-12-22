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

/* ── 预处理 (nilm_preprocess.c) ───────────────────────── */
/* 喂入原始采样，攒满 720 点后追加一个 bin 到 ctx 缓冲 */
void nilm_pre_push(nilm_ctx_t *ctx, const float *v, const float *i,
                   uint32_t n_samples, uint64_t ts_ms);

/* ── 事件检测 (nilm_detect.c) ─────────────────────────── */
/* 在当前 bin 缓冲上运行 v5 检测，事件写入 ctx->det，返回事件数 */
int nilm_detect_run(nilm_ctx_t *ctx);

/* ── 识别 (nilm_recognize.c) ──────────────────────────── */
/* 对单个检测事件做差分特征 + 模板匹配，填充对外事件结构 */
void nilm_recognize_event(const nilm_ctx_t *ctx, const nilm_det_t *ev,
                          nilm_event_t *out);

/* ── 模板库 (nilm_templates.c, 由脚本生成) ────────────── */
extern const int   nilm_num_labels;
extern const char *const nilm_label_names[];
extern const int   nilm_tpl_count[];
extern const float *const nilm_tpl_data[];   /* [count][4] */
extern const float *const nilm_scale_data[]; /* [4] */

#ifdef __cplusplus
}
#endif

#endif /* NILM_INTERNAL_H */
