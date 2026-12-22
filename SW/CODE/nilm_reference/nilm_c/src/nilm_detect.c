#include "nilm_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define NILM_DS_MAX (NILM_MAX_BINS / NILM_CUSUM_STRIDE + 2)

/* 窗口中位数（含边界已保证） */
static float med_win(nilm_ctx_t *ctx, const float *a, int s, int e)
{
    return nilm_median_range(a + s, e - s, ctx->med);
}

/* ── 候选事件收集 ─────────────────────────────────────── */
static void cand_add(nilm_ctx_t *ctx, int32_t bin, float score, uint8_t method)
{
    int i;
    for (i = 0; i < ctx->n_cand; ++i) {
        if (ctx->cand[i].bin == bin) {
            if (fabsf(score) > fabsf(ctx->cand[i].score)) {
                ctx->cand[i].score = score;
                ctx->cand[i].method = method;
            }
            return;
        }
    }
    if (ctx->n_cand < NILM_MAX_CANDIDATES) {
        ctx->cand[ctx->n_cand].bin = bin;
        ctx->cand[ctx->n_cand].score = score;
        ctx->cand[ctx->n_cand].method = method;
        ctx->n_cand++;
    }
}

static void cand_sort_by_bin(nilm_ctx_t *ctx)
{
    int i, j;
    for (i = 1; i < ctx->n_cand; ++i) {
        nilm_cand_t key = ctx->cand[i];
        j = i - 1;
        while (j >= 0 && ctx->cand[j].bin > key.bin) {
            ctx->cand[j + 1] = ctx->cand[j];
            --j;
        }
        ctx->cand[j + 1] = key;
    }
}

/* ── CUSUM 变化点检测 ─────────────────────────────────── */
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

    /* 居中滚动中位数基线，窗宽 max(5, baseline/stride) */
    w = NILM_BASELINE_BINS / stride;
    if (w < 5) w = 5;
    half = w / 2;
    for (i = 0; i < m; ++i) {
        int lo = i - half;
        int hi = i + w - half - 1;
        if (lo < 0) lo = 0;
        if (hi >= m) hi = m - 1;
        if (hi < lo) hi = lo;
        base[i] = nilm_median_range(pds + lo, hi - lo + 1, ctx->med);
    }

    for (i = 0; i < m; ++i) {
        float z = (pds[i] - base[i]) / (sigma > NILM_SIGMA_MIN ? sigma : NILM_SIGMA_MIN);
        gp = gp + z - NILM_CUSUM_K;
        gn = gn - z - NILM_CUSUM_K;
        if (gp < 0.0f) gp = 0.0f;
        if (gn < 0.0f) gn = 0.0f;
        if (gp > NILM_CUSUM_H) {
            if (local_range(pds, m, i, 10) >= NILM_MIN_POWER_W) {
                cand_add(ctx, i * stride, gp, 2);
            }
            gp = 0.0f;
        } else if (gn > NILM_CUSUM_H) {
            if (local_range(pds, m, i, 10) >= NILM_MIN_POWER_W) {
                cand_add(ctx, i * stride, -gn, 2);
            }
            gn = 0.0f;
        }
    }
}

/* ── 阶段1：宽检测（短窗差分 + 长窗中位数差 + CUSUM）───── */
static void stage1_detect(nilm_ctx_t *ctx, const float *p, int n, float sigma)
{
    float diff_thr = 3.0f * sigma;
    int w = NILM_SHORT_WINDOW;
    int refractory = 0;
    int k;

    if (diff_thr < NILM_MIN_POWER_W) {
        diff_thr = NILM_MIN_POWER_W;
    }

    for (k = 2 * w; k < n; ++k) {
        float pre, post, dp;
        if (refractory > 0) {
            --refractory;
            continue;
        }
        pre = nilm_median_range(p + k - 2 * w, w, ctx->med);
        post = nilm_median_range(p + k - w, w, ctx->med);
        dp = post - pre;
        if (fabsf(dp) >= diff_thr) {
            cand_add(ctx, k, dp, 0);
            refractory = NILM_DIFF_REFRACTORY;
        }
    }

    /* 长窗（渐变）检测 */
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
                float pre = nilm_median_range(p + k - 2 * lw, lw, ctx->med);
                float post = nilm_median_range(p + k - lw, lw, ctx->med);
                float dp = post - pre;
                if (fabsf(dp) >= NILM_MIN_POWER_W) {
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

/* ── 事件时间回退：±2 s 内最大稳态跳变点 ───────────────── */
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
        float pre = nilm_median_range(p + k - w, w, ctx->med);
        float post = nilm_median_range(p + k, w, ctx->med);
        float sc = fabsf(post - pre);
        if (sc > best) {
            best = sc;
            best_k = k;
        }
    }
    return best_k;
}

/* ── 阶段2：验证 + 精化 ───────────────────────────────── */
static int validate_candidate(nilm_ctx_t *ctx, int cand, float cscore,
                              int method, const float *p, const float *q,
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

    (void)method;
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

    /* 跳变沿两侧近端一致性 */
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
    if (tol < NILM_MIN_POWER_W) tol = NILM_MIN_POWER_W;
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

    /* 稳态窗内部若还包含大幅跳变，中位数不可信 */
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

    if (fabsf(dp) < NILM_MIN_POWER_W) {
        return 0;
    }
    if (fabsf(pre_p) < NILM_ZERO_POWER_W && fabsf(post_p) < NILM_ZERO_POWER_W) {
        return 0;
    }

    /* 事件后紧邻保持段不应大幅回弹 */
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

    /* 小功率事件需有谐波变化（过滤纯噪声毛刺） */
    if (fabsf(dp) < NILM_HARM_GATE_W) {
        const float *harr[3];
        int j;
        int ok = 0;
        harr[0] = ctx->bi3;
        harr[1] = ctx->bi5;
        harr[2] = ctx->bi7;
        for (j = 0; j < 3; ++j) {
            float hp = med_win(ctx, harr[j], pre_s, pre_e);
            float hq = med_win(ctx, harr[j], post_s, post_e);
            float hn = nilm_estimate_noise(harr[j], n, ctx->scratch2, ctx->med);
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
    ev->type = (dp > 0.0f) ? NILM_EVENT_ON : NILM_EVENT_OFF;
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

/* ── 同类型近邻事件 WBF 融合 ─────────────────────────── */
static nilm_det_t wbf_fuse(const nilm_det_t *g, int k)
{
    /* 权重与求和都用 double: 时间戳是 ~1.8e12 ms, float 权重求和的
     * 1e-8 相对误差会被放大到十几秒, 必须用双精度累加。 */
    double wsum = 0.0;
    double ts = 0.0, bin = 0.0, dp = 0.0, dq = 0.0, drms = 0.0, sc = 0.0;
    int i, best = 0;
    double best_w = -1.0;
    nilm_det_t r;

    for (i = 0; i < k; ++i) {
        wsum += fabs((double)g[i].delta_p);
    }
    if (wsum < 1e-9) {
        return g[0];
    }
    for (i = 0; i < k; ++i) {
        double w = fabs((double)g[i].delta_p);
        ts += w * (double)g[i].ts_ms;
        bin += w * (double)g[i].bin;
        dp += w * (double)g[i].delta_p;
        dq += w * (double)g[i].delta_q;
        drms += w * (double)g[i].delta_rms;
        sc += w * (double)g[i].score;
        if (w > best_w) {
            best_w = w;
            best = i;
        }
    }
    r = g[best];
    r.ts_ms = (int64_t)llround(ts / wsum);
    r.bin = (int32_t)lround(bin / wsum);
    r.delta_p = (float)(dp / wsum);
    r.delta_q = (float)(dq / wsum);
    r.delta_rms = (float)(drms / wsum);
    r.score = (float)(sc / wsum);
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

/* 状态门限：抑制高功率负载稳态内的电压波动/温控抖动 */
static void state_gate(nilm_ctx_t *ctx)
{
    int w = 0, i;
    for (i = 0; i < ctx->n_det; ++i) {
        float ref = fabsf(ctx->det[i].pre_p);
        float post = fabsf(ctx->det[i].post_p);
        int zero_cross;
        if (post > ref) ref = post;
        if (ref < 1.0f) ref = 1.0f;
        zero_cross = (fabsf(ctx->det[i].pre_p) < NILM_ZERO_POWER_W ||
                      fabsf(ctx->det[i].post_p) < NILM_ZERO_POWER_W);
        if (zero_cross || fabsf(ctx->det[i].delta_p) / ref >= NILM_MIN_REL_CHANGE) {
            ctx->det[w++] = ctx->det[i];
        }
    }
    ctx->n_det = w;
}

int nilm_detect_run(nilm_ctx_t *ctx)
{
    int n = ctx->n_bins;
    int i;
    float sigma_p;

    if (n < NILM_SETTLE_BINS + NILM_STEADY_BINS + 20) {
        ctx->n_det = 0;
        return 0;
    }

    nilm_despike(ctx->bp, ctx->sp, n);
    nilm_despike(ctx->bq, ctx->sq, n);
    nilm_despike(ctx->brms, ctx->srms, n);
    sigma_p = nilm_estimate_noise(ctx->sp, n, ctx->scratch2, ctx->med);

    ctx->n_cand = 0;
    stage1_detect(ctx, ctx->sp, n, sigma_p);
    cand_sort_by_bin(ctx);

    ctx->n_det = 0;
    for (i = 0; i < ctx->n_cand; ++i) {
        nilm_det_t ev;
        if (ctx->n_det >= NILM_MAX_DET) {
            break;
        }
        if (validate_candidate(ctx, ctx->cand[i].bin, ctx->cand[i].score,
                               ctx->cand[i].method, ctx->sp, ctx->sq,
                               ctx->srms, n, &ev)) {
            ctx->det[ctx->n_det++] = ev;
        }
    }

    merge_close(ctx);
    state_gate(ctx);
    return ctx->n_det;
}
