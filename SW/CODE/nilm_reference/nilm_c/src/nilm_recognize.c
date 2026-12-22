#include "nilm_internal.h"

#include <math.h>
#include <string.h>

/* 小窗口中位数（识别窗最长 30 点） */
static float med_small(const float *x, int n, float *buf)
{
    return nilm_median_range(x, n, buf);
}

void nilm_recognize_event(const nilm_ctx_t *ctx, const nilm_det_t *ev,
                          nilm_event_t *out)
{
    int n = ctx->n_bins;
    int j = ev->bin;
    int pre_s, pre_e, post_s, post_e;
    float buf[32];
    float pre_p, post_p, pre_q, post_q, pre_rms, post_rms, pre_harm, post_harm;
    float feat[4];
    float best = 1e30f;
    int best_lab = -1;
    int lab, t, d;

    out->ts_ms = (uint64_t)ev->ts_ms;
    out->event_type = ev->type;
    out->label_id = -1;
    out->delta_p = ev->delta_p;
    out->pre_p = ev->pre_p;
    out->post_p = ev->post_p;
    out->distance = 1.0f;
    strncpy(out->label, "未知", NILM_LABEL_MAX_LEN - 1);
    out->label[NILM_LABEL_MAX_LEN - 1] = '\0';

    pre_s = j - NILM_REC_SETTLE_BINS - NILM_REC_STEADY_BINS;
    if (pre_s < 0) pre_s = 0;
    pre_e = j - NILM_REC_SETTLE_BINS;
    if (pre_e < 0) pre_e = 0;
    post_s = j + NILM_REC_SETTLE_BINS;
    if (post_s > n) post_s = n;
    post_e = j + NILM_REC_SETTLE_BINS + NILM_REC_STEADY_BINS;
    if (post_e > n) post_e = n;
    if (pre_e <= pre_s || post_e <= post_s) {
        return;
    }

    pre_p = med_small(ctx->bp + pre_s, pre_e - pre_s, buf);
    post_p = med_small(ctx->bp + post_s, post_e - post_s, buf);
    pre_q = med_small(ctx->bq + pre_s, pre_e - pre_s, buf);
    post_q = med_small(ctx->bq + post_s, post_e - post_s, buf);
    pre_rms = med_small(ctx->brms + pre_s, pre_e - pre_s, buf);
    post_rms = med_small(ctx->brms + post_s, post_e - post_s, buf);
    pre_harm = med_small(ctx->bharm + pre_s, pre_e - pre_s, buf);
    post_harm = med_small(ctx->bharm + post_s, post_e - post_s, buf);

    /* 与 Python feature_vector 一致：P/Q 差分绝对值；RMS/HARM 取前后较大值 */
    feat[0] = fabsf(post_p - pre_p);
    feat[1] = fabsf(post_q - pre_q);
    feat[2] = pre_rms > post_rms ? pre_rms : post_rms;
    feat[3] = pre_harm > post_harm ? pre_harm : post_harm;

    for (lab = 0; lab < nilm_num_labels; ++lab) {
        int nt = nilm_tpl_count[lab];
        const float *tpl = nilm_tpl_data[lab];
        const float *scale = nilm_scale_data[lab];
        for (t = 0; t < nt; ++t) {
            const float *row = tpl + t * 4;
            float d2 = 0.0f;
            for (d = 0; d < 4; ++d) {
                float diff = (row[d] - feat[d]) / scale[d];
                d2 += diff * diff;
            }
            {
                float dist = sqrtf(d2 * 0.25f);
                if (dist < best) {
                    best = dist;
                    best_lab = lab;
                }
            }
        }
    }

    out->distance = best;
    if (best_lab >= 0 && best <= NILM_REJECT_DIST) {
        out->label_id = (int16_t)best_lab;
        strncpy(out->label, nilm_label_names[best_lab], NILM_LABEL_MAX_LEN - 1);
        out->label[NILM_LABEL_MAX_LEN - 1] = '\0';
    }
}
