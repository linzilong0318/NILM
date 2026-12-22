#include "nilm_internal.h"

#include <math.h>
#include <string.h>

#define NILM_PI_F 3.14159265358979323846f

/* Goertzel 单频 DFT：X[k] = sum x[n] * exp(-j*2*pi*k*n/N) */
typedef struct {
    float coeff;
    float cosw;
    float sinw;
} nilm_goertzel_t;

static void goertzel_init(nilm_goertzel_t *g, int k, int n)
{
    float w = 2.0f * NILM_PI_F * (float)k / (float)n;
    g->cosw = cosf(w);
    g->sinw = sinf(w);
    g->coeff = 2.0f * g->cosw;
}

static void goertzel_run(const float *x, int n, const nilm_goertzel_t *g,
                         float *re, float *im)
{
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
    int i;
    for (i = 0; i < n; ++i) {
        s0 = x[i] + g->coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    *re = s1 - s2 * g->cosw;
    *im = s2 * g->sinw;
}

/* 缓冲满时丢弃最老的 NILM_TRIM_BINS 个 bin */
static void bin_buffer_trim(nilm_ctx_t *ctx)
{
    int drop = NILM_TRIM_BINS;
    int keep;
    if (drop > ctx->n_bins / 2) {
        drop = ctx->n_bins / 2;
    }
    if (drop <= 0) {
        return;
    }
    keep = ctx->n_bins - drop;
    memmove(ctx->ts_ms, ctx->ts_ms + drop, (size_t)keep * sizeof(int64_t));
    memmove(ctx->bp,   ctx->bp + drop,   (size_t)keep * sizeof(float));
    memmove(ctx->bq,   ctx->bq + drop,   (size_t)keep * sizeof(float));
    memmove(ctx->brms, ctx->brms + drop, (size_t)keep * sizeof(float));
    memmove(ctx->bharm, ctx->bharm + drop, (size_t)keep * sizeof(float));
    memmove(ctx->bi3,  ctx->bi3 + drop,  (size_t)keep * sizeof(float));
    memmove(ctx->bi5,  ctx->bi5 + drop,  (size_t)keep * sizeof(float));
    memmove(ctx->bi7,  ctx->bi7 + drop,  (size_t)keep * sizeof(float));
    ctx->n_bins = keep;
    ctx->bin_start += drop;
}

/* 处理一个完整 bin（720 点）并追加到缓冲 */
static void bin_process(nilm_ctx_t *ctx, int64_t ts_ms)
{
    const int n = NILM_BIN;
    const int ks[4] = { 5, 15, 25, 35 };   /* 50/150/250/350 Hz @7200/720 */
    float sum_v = 0.0f, sum_i = 0.0f;
    float mean_v, mean_i, sum_i2 = 0.0f;
    float vr[4], vi[4], ir[4], ii[4];
    float two_n = 2.0f / (float)n;
    float v1r, v1i, i1r, i1i;
    float p, q, i3, i5, i7;
    int f, k;
    nilm_goertzel_t g;

    for (k = 0; k < n; ++k) {
        sum_v += ctx->acc_v[k];
        sum_i += ctx->acc_i[k];
    }
    mean_v = sum_v / (float)n;
    mean_i = sum_i / (float)n;
    for (k = 0; k < n; ++k) {
        ctx->acc_v[k] -= mean_v;
        ctx->acc_i[k] -= mean_i;
        sum_i2 += ctx->acc_i[k] * ctx->acc_i[k];
    }

    for (f = 0; f < 4; ++f) {
        goertzel_init(&g, ks[f], n);
        goertzel_run(ctx->acc_v, n, &g, &vr[f], &vi[f]);
        goertzel_run(ctx->acc_i, n, &g, &ir[f], &ii[f]);
    }

    /* 复功率 S = 0.5 * V1 * conj(I1) * power_scale */
    v1r = vr[0] * two_n;
    v1i = vi[0] * two_n;
    i1r = ir[0] * two_n;
    i1i = ii[0] * two_n;
    p = 0.5f * (v1r * i1r + v1i * i1i) * NILM_POWER_SCALE;
    q = 0.5f * (v1i * i1r - v1r * i1i) * NILM_POWER_SCALE;

    i3 = sqrtf(ir[1] * ir[1] + ii[1] * ii[1]) * two_n;
    i5 = sqrtf(ir[2] * ir[2] + ii[2] * ii[2]) * two_n;
    i7 = sqrtf(ir[3] * ir[3] + ii[3] * ii[3]) * two_n;

    if (ctx->n_bins >= NILM_MAX_BINS) {
        bin_buffer_trim(ctx);
    }
    k = ctx->n_bins++;
    ctx->total_bins++;
    ctx->ts_ms[k] = ts_ms;
    ctx->bp[k] = p;
    ctx->bq[k] = q;
    ctx->brms[k] = sqrtf(sum_i2 / (float)n);
    ctx->bharm[k] = i3 + i5 + i7;
    ctx->bi3[k] = i3;
    ctx->bi5[k] = i5;
    ctx->bi7[k] = i7;
}

void nilm_pre_push(nilm_ctx_t *ctx, const float *v, const float *i,
                   uint32_t n_samples, uint64_t ts_ms)
{
    uint32_t s;
    for (s = 0; s < n_samples; ++s) {
        if (ctx->acc_n == 0) {
            /* 记录本 bin 首样本时间戳（1 ms 量化在 counts 时间轴上取整） */
            ctx->acc_ts0 = (int64_t)ts_ms +
                           (int64_t)((double)s * 1000.0 / (double)NILM_FS + 0.5);
        }
        ctx->acc_v[ctx->acc_n] = v[s];
        ctx->acc_i[ctx->acc_n] = i[s];
        ctx->acc_n++;
        if (ctx->acc_n == NILM_BIN) {
            bin_process(ctx, ctx->acc_ts0);
            ctx->acc_n = 0;
        }
    }
}
