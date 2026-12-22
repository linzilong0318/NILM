#include "nilm_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define NILM_PI 3.14159265358979323846f
#define NILM_DS_MAX (NILM_MAX_BINS / NILM_CUSUM_STRIDE + 2)

void nilm_signal_reset(nilm_ctx_t *ctx)
{
    ctx->n_bins = 0;
    ctx->bin_start = 0;
    ctx->total_bins = 0;
    ctx->acc_n = 0;
    ctx->acc_ts0 = 0;
    ctx->since_detect = 0;
    ctx->bin_f0_est = NILM_F0;
    memset(ctx->raw.ts_ms, 0, sizeof(ctx->raw.ts_ms));
}

/* 由单个 bin 电压谱峰估计工频（与 Python v5 _est_f0 一致） */
static float est_f0_bin(const float *v)
{
    const int n = NILM_BIN;
    const int N = 8192;             /* next_pow2(720*8) */
    const float fs = (float)NILM_FS;
    const float df = fs / (float)N;
    float mean = 0.0f, w_hann, ch, sh;
    float X[16];
    int k_lo = (int)floorf(48.0f * (float)N / fs);
    int k_hi = (int)ceilf(52.0f * (float)N / fs);
    int nf, j, t;
    float best_x = -1.0f;
    int best = 1;

    for (t = 0; t < n; ++t) mean += v[t];
    mean /= (float)n;
    w_hann = 2.0f * NILM_PI / (float)(n - 1);
    ch = cosf(w_hann);
    sh = sinf(w_hann);
    while ((float)k_lo * fs / (float)N <= 48.0f) k_lo++;
    while ((float)k_hi * fs / (float)N >= 52.0f) k_hi--;
    nf = k_hi - k_lo + 3;
    if (nf > 16) nf = 16;
    for (j = 0; j < nf; ++j) {
        int kf = k_lo - 1 + j;
        float w = 2.0f * NILM_PI * (float)kf / (float)N;
        float c = cosf(w), s = sinf(w);
        float sr = 0.0f, si = 0.0f;
        int t0;
        for (t0 = 0; t0 < n; t0 += NILM_PERIOD) {
            int tend = t0 + NILM_PERIOD;
            float cr, ci, hc, hs;
            if (tend > n) tend = n;
            cr = cosf(w * (float)t0);
            ci = sinf(w * (float)t0);
            hc = cosf(w_hann * (float)t0);
            hs = sinf(w_hann * (float)t0);
            for (t = t0; t < tend; ++t) {
                float hann = 0.5f - 0.5f * hc;
                float xv = (v[t] - mean) * hann;
                float ncr, nci, nhc, nhs;
                sr += xv * cr;
                si -= xv * ci;
                ncr = cr * c - ci * s;
                nci = ci * c + cr * s;
                cr = ncr; ci = nci;
                nhc = hc * ch - hs * sh;
                nhs = hs * ch + hc * sh;
                hc = nhc; hs = nhs;
            }
        }
        X[j] = sqrtf(sr * sr + si * si);
    }
    for (j = 1; j < nf - 1; ++j) {
        if (X[j] > best_x) {
            best_x = X[j];
            best = j;
        }
    }
    {
        int kbest = k_lo - 1 + best;
        float y0 = logf(X[best - 1] > 0 ? X[best - 1] : 1e-30f);
        float y1 = logf(X[best] > 0 ? X[best] : 1e-30f);
        float y2 = logf(X[best + 1] > 0 ? X[best + 1] : 1e-30f);
        float denom = y0 - 2.0f * y1 + y2;
        float d = (denom != 0.0f) ? 0.5f * (y0 - y2) / denom : 0.0f;
        return (float)kbest * df + d * df;
    }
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
    memmove(ctx->bi3,  ctx->bi3 + drop,  (size_t)keep * sizeof(float));
    memmove(ctx->bi5,  ctx->bi5 + drop,  (size_t)keep * sizeof(float));
    memmove(ctx->bi7,  ctx->bi7 + drop,  (size_t)keep * sizeof(float));
    ctx->n_bins = keep;
    ctx->bin_start += drop;
}

/* 把一段原始 counts 量化为 int16（步长 = 该段峰值 / 32760），返回还原系数 */
static float quant_bin(const float *src, int16_t *dst)
{
    float amax = 0.0f, s, inv;
    int k;
    for (k = 0; k < NILM_BIN; ++k) {
        float a = fabsf(src[k]);
        if (a > amax) amax = a;
    }
    if (!(amax > 0.0f)) {
        memset(dst, 0, sizeof(int16_t) * NILM_BIN);
        return 1.0f;
    }
    s = amax / 32760.0f;
    inv = 1.0f / s;
    for (k = 0; k < NILM_BIN; ++k) {
        float q = src[k] * inv;
        dst[k] = (int16_t)(q >= 0.0f ? q + 0.5f : q - 0.5f);
    }
    return s;
}

/* 处理一个完整 bin（720 点）: 原始采样入环 + 分箱特征入缓冲（float 精度） */
static void bin_process(nilm_ctx_t *ctx, int64_t ts_ms)
{
    const int n = NILM_BIN;
    float mean_v = 0.0f, mean_i = 0.0f, sum_i2 = 0.0f;
    float w1, w3, w5, w7;
    float c1, s1, c3, s3, c5, s5, c7, s7;
    float v1r = 0.0f, v1i = 0.0f, i1r = 0.0f, i1i = 0.0f;
    float i3r = 0.0f, i3i = 0.0f, i5r = 0.0f, i5i = 0.0f;
    float i7r = 0.0f, i7i = 0.0f;
    float two_n = 2.0f / (float)n;
    float p, q, i3, i5, i7;
    int k;
    int64_t gbin = ctx->total_bins;
    int slot = (int)(gbin % NILM_RAW_RING_BINS);

    /* 原始采样写入环（int16 分块量化, 供识别窗口特征提取） */
    ctx->raw.sv[slot] = quant_bin(ctx->acc_v, ctx->raw.v[slot]);
    ctx->raw.si[slot] = quant_bin(ctx->acc_i, ctx->raw.i[slot]);
    ctx->raw.ts_ms[slot] = ts_ms;

    for (k = 0; k < n; ++k) {
        mean_v += ctx->acc_v[k];
        mean_i += ctx->acc_i[k];
    }
    mean_v /= (float)n;
    mean_i /= (float)n;
    /* 首 bin 估计工频（与 Python v5 一致，整段复用） */
    if (gbin == 0) {
        ctx->bin_f0_est = est_f0_bin(ctx->acc_v);
    }
    for (k = 0; k < n; ++k) {
        ctx->acc_v[k] -= mean_v;
        ctx->acc_i[k] -= mean_i;
    }
    w1 = 2.0f * NILM_PI * ctx->bin_f0_est / (float)NILM_FS;
    w3 = 3.0f * w1; w5 = 5.0f * w1; w7 = 7.0f * w1;
    c1 = cosf(w1); s1 = sinf(w1);
    c3 = cosf(w3); s3 = sinf(w3);
    c5 = cosf(w5); s5 = sinf(w5);
    c7 = cosf(w7); s7 = sinf(w7);

    {
        int t0;
        for (t0 = 0; t0 < n; t0 += NILM_PERIOD) {
            int tend = t0 + NILM_PERIOD;
            float cr1, ci1, cr3, ci3, cr5, ci5, cr7, ci7;
            if (tend > n) tend = n;
            cr1 = cosf(w1 * (float)t0); ci1 = sinf(w1 * (float)t0);
            cr3 = cosf(w3 * (float)t0); ci3 = sinf(w3 * (float)t0);
            cr5 = cosf(w5 * (float)t0); ci5 = sinf(w5 * (float)t0);
            cr7 = cosf(w7 * (float)t0); ci7 = sinf(w7 * (float)t0);
            for (k = t0; k < tend; ++k) {
                float vv = ctx->acc_v[k];
                float iv = ctx->acc_i[k];
                float ncr, nci;
                sum_i2 += iv * iv;
                v1r += vv * cr1; v1i -= vv * ci1;
                i1r += iv * cr1; i1i -= iv * ci1;
                i3r += iv * cr3; i3i -= iv * ci3;
                i5r += iv * cr5; i5i -= iv * ci5;
                i7r += iv * cr7; i7i -= iv * ci7;
                ncr = cr1 * c1 - ci1 * s1; nci = ci1 * c1 + cr1 * s1;
                cr1 = ncr; ci1 = nci;
                ncr = cr3 * c3 - ci3 * s3; nci = ci3 * c3 + cr3 * s3;
                cr3 = ncr; ci3 = nci;
                ncr = cr5 * c5 - ci5 * s5; nci = ci5 * c5 + cr5 * s5;
                cr5 = ncr; ci5 = nci;
                ncr = cr7 * c7 - ci7 * s7; nci = ci7 * c7 + cr7 * s7;
                cr7 = ncr; ci7 = nci;
            }
        }
    }
    v1r *= two_n; v1i *= two_n;
    i1r *= two_n; i1i *= two_n;
    p = 0.5f * (v1r * i1r + v1i * i1i) * NILM_POWER_SCALE;
    q = 0.5f * (v1i * i1r - v1r * i1i) * NILM_POWER_SCALE;
    i3 = sqrtf(i3r * i3r + i3i * i3i) * two_n;
    i5 = sqrtf(i5r * i5r + i5i * i5i) * two_n;
    i7 = sqrtf(i7r * i7r + i7i * i7i) * two_n;

    if (ctx->n_bins >= NILM_MAX_BINS) {
        bin_buffer_trim(ctx);
    }
    k = ctx->n_bins++;
    ctx->total_bins++;
    ctx->ts_ms[k] = ts_ms;
    ctx->bp[k] = p;
    ctx->bq[k] = q;
    ctx->brms[k] = sqrtf(sum_i2 / (float)n);
    ctx->bi3[k] = i3;
    ctx->bi5[k] = i5;
    ctx->bi7[k] = i7;
}

int nilm_signal_feed(nilm_ctx_t *ctx, const float *v, const float *i,
                     uint32_t n_samples, uint64_t ts_first, uint32_t *used)
{
    uint32_t take = (uint32_t)(NILM_BIN - ctx->acc_n);
    if (take > n_samples) {
        take = n_samples;
    }
    if (ctx->acc_n == 0) {
        ctx->acc_ts0 = (int64_t)ts_first;
    }
    memcpy(ctx->acc_v + ctx->acc_n, v, sizeof(float) * take);
    memcpy(ctx->acc_i + ctx->acc_n, i, sizeof(float) * take);
    ctx->acc_n += (int32_t)take;
    *used = take;
    if (ctx->acc_n == NILM_BIN) {
        bin_process(ctx, ctx->acc_ts0);
        ctx->acc_n = 0;
        return 1;
    }
    return 0;
}

int nilm_signal_raw_bin(const nilm_ctx_t *ctx, int64_t gbin,
                        nilm_chan_t *v, nilm_chan_t *i, int64_t *ts_ms)
{
    int slot;
    if (gbin < 0 || gbin >= ctx->total_bins) {
        return 0;
    }
    if (gbin < ctx->total_bins - NILM_RAW_RING_BINS) {
        return 0;
    }
    slot = (int)(gbin % NILM_RAW_RING_BINS);
    if (v) { v->p = ctx->raw.v[slot]; v->s = ctx->raw.sv[slot]; }
    if (i) { i->p = ctx->raw.i[slot]; i->s = ctx->raw.si[slot]; }
    if (ts_ms) *ts_ms = ctx->raw.ts_ms[slot];
    return 1;
}

/* ══════════════════════════════════════════════════════════
 *  v5 两阶段事件检测（与旧版 C / Python 一致）
 * ══════════════════════════════════════════════════════════ */

static float med_win(nilm_ctx_t *ctx, const float *a, int s, int e)
{
    return nilm_median_range(a + s, e - s, ctx->scratch.det_ws.med);
}

static void cand_add(nilm_ctx_t *ctx, int32_t bin, float score, uint8_t method)
{
    int i;
    for (i = 0; i < ctx->n_cand; ++i) {
        if (ctx->scratch.det_ws.cand[i].bin == bin) {
            if (fabsf(score) > fabsf(ctx->scratch.det_ws.cand[i].score)) {
                ctx->scratch.det_ws.cand[i].score = score;
                ctx->scratch.det_ws.cand[i].method = method;
            }
            return;
        }
    }
    if (ctx->n_cand < NILM_MAX_CANDIDATES) {
        ctx->scratch.det_ws.cand[ctx->n_cand].bin = bin;
        ctx->scratch.det_ws.cand[ctx->n_cand].score = score;
        ctx->scratch.det_ws.cand[ctx->n_cand].method = method;
        ctx->n_cand++;
    }
}

static void cand_sort_by_bin(nilm_ctx_t *ctx)
{
    int i, j;
    for (i = 1; i < ctx->n_cand; ++i) {
        nilm_cand_t key = ctx->scratch.det_ws.cand[i];
        j = i - 1;
        while (j >= 0 && ctx->scratch.det_ws.cand[j].bin > key.bin) {
            ctx->scratch.det_ws.cand[j + 1] = ctx->scratch.det_ws.cand[j];
            --j;
        }
        ctx->scratch.det_ws.cand[j + 1] = key;
    }
}

static float local_range(const float *x, int n, int i, int half)
{
    int lo = i - half;
    int hi = i + half;
    float mn, mx;
    int k;
    if (lo < 0) lo = 0;
    if (hi >= n) hi = n - 1;
    if (hi - lo < 1) {
        return 0.0f;
    }
    mn = mx = x[lo];
    for (k = lo + 1; k <= hi; ++k) {
        if (x[k] < mn) mn = x[k];
        if (x[k] > mx) mx = x[k];
    }
    return mx - mn;
}

static void cusum_detect(nilm_ctx_t *ctx, const float *p, int n, float sigma)
{
    float pds[NILM_DS_MAX];
    float base[NILM_DS_MAX];
    int stride = NILM_CUSUM_STRIDE;
    int m, i, w, half;
    float gp = 0.0f, gn = 0.0f;

    if (n < stride * 10) {
        return;
    }
    m = n / stride;
    if (m > NILM_DS_MAX) {
        m = NILM_DS_MAX;
    }
    for (i = 0; i < m; ++i) {
        int s = i * stride;
        int k;
        float sum = 0.0f;
        for (k = 0; k < stride; ++k) {
            sum += p[s + k];
        }
        pds[i] = sum / (float)stride;
    }

    w = NILM_BASELINE_BINS / stride;
    if (w < 5) w = 5;
    half = w / 2;
    for (i = 0; i < m; ++i) {
        int lo = i - half;
        int hi = i + w - half - 1;
        if (lo < 0) lo = 0;
        if (hi >= m) hi = m - 1;
        if (hi < lo) hi = lo;
        base[i] = nilm_median_range(pds + lo, hi - lo + 1, ctx->scratch.det_ws.med);
    }

    for (i = 0; i < m; ++i) {
        float z = (pds[i] - base[i]) /
                  (sigma > NILM_SIGMA_MIN ? sigma : NILM_SIGMA_MIN);
        gp = gp + z - (float)NILM_CUSUM_K;
        gn = gn - z - (float)NILM_CUSUM_K;
        if (gp < 0.0f) gp = 0.0f;
        if (gn < 0.0f) gn = 0.0f;
        if (gp > (float)NILM_CUSUM_H) {
            if (local_range(pds, m, i, 10) >= (float)NILM_MIN_POWER_W) {
                cand_add(ctx, i * stride, gp, 2);
            }
            gp = 0.0f;
        } else if (gn > (float)NILM_CUSUM_H) {
            if (local_range(pds, m, i, 10) >= (float)NILM_MIN_POWER_W) {
                cand_add(ctx, i * stride, -gn, 2);
            }
            gn = 0.0f;
        }
    }
}

/* RMS 辅助通道: 短窗阶跃候选 (5*sigma 或 2% 相对变化, 1.5s 不应期) */
static void rms_stage1(nilm_ctx_t *ctx, const float *rms, int n, float sigma)
{
    int w = NILM_SHORT_WINDOW;
    int refractory = 0;
    int k;

    for (k = 2 * w; k < n - w + 1; ++k) {
        float pre, post, dr, amax, thr1, thr2, thr;
        if (refractory > 0) {
            --refractory;
            continue;
        }
        pre = nilm_median_range(rms + k - 2 * w, w, ctx->scratch.det_ws.med);
        post = nilm_median_range(rms + k - w, w, ctx->scratch.det_ws.med);
        dr = post - pre;
        amax = fabsf(pre) > fabsf(post) ? fabsf(pre) : fabsf(post);
        if (amax < 100.0f) amax = 100.0f;
        thr1 = 5.0f * sigma;
        thr2 = 0.02f * amax;
        thr = thr1 > thr2 ? thr1 : thr2;
        if (fabsf(dr) >= thr) {
            cand_add(ctx, k, dr, 3);
            refractory = 15;
        }
    }
}

static void stage1_detect(nilm_ctx_t *ctx, const float *p, int n, float sigma)
{
    float diff_thr = 3.0f * sigma;
    int w = NILM_SHORT_WINDOW;
    int refractory = 0;
    int k;

    if (diff_thr < (float)NILM_MIN_POWER_W) {
        diff_thr = (float)NILM_MIN_POWER_W;
    }

    for (k = 2 * w; k < n; ++k) {
        float pre, post, dp;
        if (refractory > 0) {
            --refractory;
            continue;
        }
        pre = nilm_median_range(p + k - 2 * w, w, ctx->scratch.det_ws.med);
        post = nilm_median_range(p + k - w, w, ctx->scratch.det_ws.med);
        dp = post - pre;
        if (fabsf(dp) >= diff_thr) {
            cand_add(ctx, k, dp, 0);
            refractory = NILM_DIFF_REFRACTORY;
        }
    }

    {
        int lw = n / 3;
        int step;
        if (lw > NILM_MAX_GRADUAL_BINS) {
            lw = NILM_MAX_GRADUAL_BINS;
        }
        if (lw > 10) {
            step = lw / 6;
            if (step < 5) step = 5;
            for (k = 2 * lw; k < n; k += step) {
                float pre = nilm_median_range(p + k - 2 * lw, lw, ctx->scratch.det_ws.med);
                float post = nilm_median_range(p + k - lw, lw, ctx->scratch.det_ws.med);
                float dp = post - pre;
                if (fabsf(dp) >= (float)NILM_MIN_POWER_W) {
                    int seg = k - lw;
                    int t, peak = 1;
                    float best = -1.0f;
                    for (t = 1; t < lw; ++t) {
                        float d = fabsf(p[seg + t] - p[seg + t - 1]);
                        if (d > best) {
                            best = d;
                            peak = t;
                        }
                    }
                    cand_add(ctx, seg + peak, dp, 1);
                }
            }
        }
    }

    cusum_detect(ctx, p, n, sigma);
}

static int refine_step_bin(nilm_ctx_t *ctx, const float *p, int n, int cand)
{
    int w = NILM_SHORT_WINDOW;
    int lo = cand - NILM_REFINE_BINS;
    int hi = cand + NILM_REFINE_BINS + 1;
    int best_k = cand;
    float best = -1.0f;
    int k;

    if (lo < w) lo = w;
    if (hi > n - w) hi = n - w;
    if (hi <= lo) {
        return cand;
    }
    for (k = lo; k < hi; ++k) {
        float pre = nilm_median_range(p + k - w, w, ctx->scratch.det_ws.med);
        float post = nilm_median_range(p + k, w, ctx->scratch.det_ws.med);
        float sc = fabsf(post - pre);
        if (sc > best) {
            best = sc;
            best_k = k;
        }
    }
    return best_k;
}

static int validate_candidate(nilm_ctx_t *ctx, int cand, float cscore,
                              const float *p, const float *q,
                              const float *rms, int n, nilm_det_t *ev)
{
    int settle = NILM_SETTLE_BINS;
    int steady = NILM_STEADY_BINS;
    int pre_s, pre_e, post_s, post_e;
    float pre_p, post_p, dp;
    int near = NILM_SHORT_WINDOW;
    int pre_ns, pre_ne, post_ns, post_ne;
    float tol, step_tol;
    int hold_s, hold_e;

    cand = refine_step_bin(ctx, p, n, cand);
    pre_s = cand - settle - steady;
    pre_e = cand - settle;
    post_s = cand + settle;
    post_e = cand + settle + steady;

    if (pre_s < 0 || post_e >= n) {
        int half = steady / 2;
        if (half < 2) half = 2;
        pre_s = cand - settle - half;
        if (pre_s < 0) pre_s = 0;
        pre_e = cand - settle;
        if (pre_e < 1) pre_e = 1;
        post_s = cand + settle;
        if (post_s < 0) post_s = 0;
        post_e = cand + settle + half;
        if (post_e > n) post_e = n;
        if (pre_e <= pre_s || post_e <= post_s) {
            return 0;
        }
    }

    pre_p = med_win(ctx, p, pre_s, pre_e);
    post_p = med_win(ctx, p, post_s, post_e);
    dp = post_p - pre_p;

    if (near < 3) near = 3;
    pre_ns = cand - settle - near;
    if (pre_ns < 0) pre_ns = 0;
    pre_ne = cand - settle;
    if (pre_ne < 1) pre_ne = 1;
    post_ns = cand + settle;
    if (post_ns > n - 1) post_ns = n - 1;
    post_ne = cand + settle + near;
    if (post_ne > n) post_ne = n;
    tol = fabsf(dp) * 0.6f;
    if (tol < (float)NILM_MIN_POWER_W) tol = (float)NILM_MIN_POWER_W;
    if (pre_ne > pre_ns) {
        if (fabsf(med_win(ctx, p, pre_ns, pre_ne) - pre_p) > tol) {
            return 0;
        }
    }
    if (post_ne > post_ns) {
        if (fabsf(med_win(ctx, p, post_ns, post_ne) - post_p) > tol) {
            return 0;
        }
    }

    step_tol = 0.5f * fabsf(dp);
    {
        int wi;
        for (wi = 0; wi < 2; ++wi) {
            int ws = wi ? post_s : pre_s;
            int we = wi ? post_e : pre_e;
            if (we - ws >= 6) {
                int mid = (ws + we) / 2;
                float a = med_win(ctx, p, ws, mid);
                float b = med_win(ctx, p, mid, we);
                if (fabsf(a - b) > step_tol) {
                    return 0;
                }
            }
        }
    }

    if (fabsf(dp) < (float)NILM_MIN_POWER_W) {
        return 0;
    }
    if (fabsf(pre_p) < (float)NILM_ZERO_POWER_W &&
        fabsf(post_p) < (float)NILM_ZERO_POWER_W) {
        return 0;
    }

    hold_s = post_s;
    if (hold_s > n) hold_s = n;
    hold_e = post_s + NILM_HOLD_BINS;
    if (hold_e > n) hold_e = n;
    if (hold_e > hold_s) {
        float hm = med_win(ctx, p, hold_s, hold_e);
        if (fabsf(hm - post_p) > fabsf(dp) * 0.8f &&
            fabsf(hm - pre_p) < fabsf(dp) * 0.3f) {
            return 0;
        }
    }

    if (fabsf(dp) < (float)NILM_HARM_GATE_W) {
        const float *harr[3];
        int j;
        int ok = 0;
        harr[0] = ctx->bi3;
        harr[1] = ctx->bi5;
        harr[2] = ctx->bi7;
        for (j = 0; j < 3; ++j) {
            float hp = med_win(ctx, harr[j], pre_s, pre_e);
            float hq = med_win(ctx, harr[j], post_s, post_e);
            float hn = nilm_estimate_noise(harr[j], n,
                                           ctx->scratch.det_ws.scratch2, ctx->scratch.det_ws.med);
            if (fabsf(hq - hp) > hn * 2.0f) {
                ok = 1;
                break;
            }
        }
        if (!ok) {
            return 0;
        }
    }

    ev->ts_ms = ctx->ts_ms[cand];
    ev->bin = cand;
    ev->type = (dp > 0.0f) ? 0 : 1;
    ev->delta_p = dp;
    ev->pre_p = pre_p;
    ev->post_p = post_p;
    ev->pre_q = med_win(ctx, q, pre_s, pre_e);
    ev->post_q = med_win(ctx, q, post_s, post_e);
    ev->delta_q = ev->post_q - ev->pre_q;
    ev->pre_rms = med_win(ctx, rms, pre_s, pre_e);
    ev->post_rms = med_win(ctx, rms, post_s, post_e);
    ev->delta_rms = ev->post_rms - ev->pre_rms;
    ev->score = cscore;
    return 1;
}

static nilm_det_t wbf_fuse(const nilm_det_t *g, int k)
{
    float wsum = 0.0f;
    double ts_rel = 0.0, bin = 0.0;
    double dp = 0.0, dq = 0.0, drms = 0.0, sc = 0.0;
    int64_t base_ts = g[0].ts_ms;
    int i, best = 0;
    float best_w = -1.0f;
    nilm_det_t r;

    for (i = 0; i < k; ++i) {
        wsum += fabsf(g[i].delta_p);
    }
    if (wsum < 1e-9f) {
        return g[0];
    }
    for (i = 0; i < k; ++i) {
        double w = (double)fabsf(g[i].delta_p);
        ts_rel += w * (double)(g[i].ts_ms - base_ts);
        bin += w * (double)g[i].bin;
        dp += w * (double)g[i].delta_p;
        dq += w * (double)g[i].delta_q;
        drms += w * (double)g[i].delta_rms;
        sc += w * (double)g[i].score;
        if (w > (double)best_w) {
            best_w = (float)w;
            best = i;
        }
    }
    r = g[best];
    r.ts_ms = base_ts + (int64_t)llround(ts_rel / (double)wsum);
    r.bin = (int32_t)lround(bin / (double)wsum);
    r.delta_p = (float)(dp / (double)wsum);
    r.delta_q = (float)(dq / (double)wsum);
    r.delta_rms = (float)(drms / (double)wsum);
    r.score = (float)(sc / (double)wsum);
    return r;
}

static int cmp_det_bin(const void *a, const void *b)
{
    const nilm_det_t *x = (const nilm_det_t *)a;
    const nilm_det_t *y = (const nilm_det_t *)b;
    return (x->bin > y->bin) - (x->bin < y->bin);
}

static int cmp_det_ts(const void *a, const void *b)
{
    const nilm_det_t *x = (const nilm_det_t *)a;
    const nilm_det_t *y = (const nilm_det_t *)b;
    return (x->ts_ms > y->ts_ms) - (x->ts_ms < y->ts_ms);
}

static void merge_close(nilm_ctx_t *ctx)
{
    int n = ctx->n_det;
    int w = 0, i = 0;
    if (n <= 1) {
        return;
    }
    qsort(ctx->det, (size_t)n, sizeof(nilm_det_t), cmp_det_bin);
    while (i < n) {
        int j = i + 1;
        while (j < n && ctx->det[j].type == ctx->det[i].type &&
               ctx->det[j].bin - ctx->det[j - 1].bin < NILM_MERGE_BINS) {
            ++j;
        }
        if (j - i == 1) {
            ctx->det[w++] = ctx->det[i];
        } else {
            ctx->det[w++] = wbf_fuse(ctx->det + i, j - i);
        }
        i = j;
    }
    ctx->n_det = w;
    qsort(ctx->det, (size_t)w, sizeof(nilm_det_t), cmp_det_ts);
}

static void state_gate(nilm_ctx_t *ctx)
{
    int w = 0, i;
    for (i = 0; i < ctx->n_det; ++i) {
        float pre = fabsf(ctx->det[i].pre_p);
        float post = fabsf(ctx->det[i].post_p);
        /* 背景 = 投切后仍在线部分的功率: on 取 pre, off 取 post */
        float bg = (ctx->det[i].type == 0) ? pre : post;
        int zero_cross;
        if (bg < 1.0f) bg = 1.0f;
        zero_cross = (pre < (float)NILM_ZERO_POWER_W ||
                      post < (float)NILM_ZERO_POWER_W);
        if (zero_cross || bg <= (float)NILM_SMALL_BG_W ||
            fabsf(ctx->det[i].delta_p) / bg >= (float)NILM_MIN_REL_CHANGE) {
            ctx->det[w++] = ctx->det[i];
        }
    }
    ctx->n_det = w;
}

int nilm_signal_detect(nilm_ctx_t *ctx)
{
    int n = ctx->n_bins;
    int i;
    float sigma_p;

    if (n < NILM_SETTLE_BINS + NILM_STEADY_BINS + 20) {
        ctx->n_det = 0;
        return 0;
    }

    nilm_despike(ctx->bp, ctx->scratch.det_ws.sp, n);
    nilm_despike(ctx->bq, ctx->scratch.det_ws.sq, n);
    nilm_despike(ctx->brms, ctx->scratch.det_ws.srms, n);
    sigma_p = nilm_estimate_noise(ctx->scratch.det_ws.sp, n, ctx->scratch.det_ws.scratch2, ctx->scratch.det_ws.med);

    ctx->n_cand = 0;
    stage1_detect(ctx, ctx->scratch.det_ws.sp, n, sigma_p);
    {
        float sigma_r = nilm_estimate_noise(ctx->scratch.det_ws.srms, n,
                                            ctx->scratch.det_ws.scratch2,
                                            ctx->scratch.det_ws.med);
        rms_stage1(ctx, ctx->scratch.det_ws.srms, n, sigma_r);
    }
    cand_sort_by_bin(ctx);

    ctx->n_det = 0;
    for (i = 0; i < ctx->n_cand; ++i) {
        nilm_det_t ev;
        if (ctx->n_det >= NILM_MAX_DET) {
            break;
        }
        if (validate_candidate(ctx, ctx->scratch.det_ws.cand[i].bin, ctx->scratch.det_ws.cand[i].score,
                               ctx->scratch.det_ws.sp, ctx->scratch.det_ws.sq, ctx->scratch.det_ws.srms, n, &ev)) {
            ctx->det[ctx->n_det++] = ev;
        }
    }

    merge_close(ctx);
    state_gate(ctx);
    return ctx->n_det;
}
