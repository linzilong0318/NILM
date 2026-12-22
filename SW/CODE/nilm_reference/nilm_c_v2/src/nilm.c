#include "nilm_internal.h"

#include <math.h>
#include <string.h>

void nilm_init(nilm_ctx_t *ctx)
{
    memset(ctx, 0, sizeof(*ctx));
    nilm_signal_reset(ctx);
    ctx->last_event_gbin = -1;
    ctx->interval_on = 0;
    ctx->int_start = -1;
}

void nilm_reset(nilm_ctx_t *ctx)
{
    nilm_init(ctx);
}

/* 同类事件跨刷新窗口重检去重 */
static int emitted_is_dup(const nilm_ctx_t *ctx, int64_t gbin, uint8_t type)
{
    int i;
    for (i = 0; i < ctx->n_emitted; ++i) {
        if (ctx->em_type[i] == type) {
            int64_t d = ctx->em_bin[i] - gbin;
            if (d < 0) d = -d;
            if (d <= NILM_DEDUPE_GAP) {
                return 1;
            }
        }
    }
    return 0;
}

static void emitted_add(nilm_ctx_t *ctx, int64_t gbin, uint8_t type)
{
    if (ctx->n_emitted >= NILM_MAX_EMITTED) {
        int half = NILM_MAX_EMITTED / 2;
        memmove(ctx->em_bin, ctx->em_bin + half,
                (size_t)(NILM_MAX_EMITTED - half) * sizeof(int64_t));
        memmove(ctx->em_type, ctx->em_type + half,
                (size_t)(NILM_MAX_EMITTED - half) * sizeof(uint8_t));
        ctx->n_emitted -= half;
    }
    ctx->em_bin[ctx->n_emitted] = gbin;
    ctx->em_type[ctx->n_emitted] = type;
    ctx->n_emitted++;
}

/* ── 结果聚合与输出 ───────────────────────────────────── */
static void fill_result(nilm_result_t *out, const float *prob_sum,
                        int n_win, float power_sum, uint64_t ts_ms)
{
    int c, best = 0;
    float best_p = -1.0f;
    const char *nm;

    for (c = 0; c < NILM_NUM_CLASSES; ++c) {
        float p = prob_sum[c] / (float)n_win;
        if (p > best_p) {
            best_p = p;
            best = c;
        }
    }
    memset(out, 0, sizeof(*out));
    out->ts_ms = ts_ms;
    out->label_id = (int16_t)best;
    out->confidence = best_p;
    out->power = power_sum / (float)n_win;
    out->n_windows = (uint32_t)n_win;
    nm = nilm_label_name(best);
    strncpy(out->label, nm, sizeof(out->label) - 1);
    out->label[sizeof(out->label) - 1] = '\0';
}

static int raw_window_available(const nilm_ctx_t *ctx, int64_t st, int n_bins)
{
    if (st < 0 || st + n_bins > ctx->total_bins) {
        return 0;
    }
    if (st < ctx->total_bins - NILM_RAW_RING_BINS) {
        return 0;
    }
    return 1;
}

/* 起一个运行区间 */
static void start_interval(nilm_ctx_t *ctx, int64_t start_gbin)
{
    int c;
    ctx->interval_on = 1;
    ctx->int_start = start_gbin;
    ctx->next_win_start = start_gbin + NILM_TRIM_WIN_BINS;
    ctx->n_int_win = 0;
    ctx->int_n_win = 0;
    for (c = 0; c < NILM_NUM_CLASSES; ++c) {
        ctx->int_prob_sum[c] = 0.0f;
    }
    ctx->int_power_sum = 0.0f;
}

/* 处理一个完整稳态窗: 特征 -> LGBM + CNN -> 融合 -> 累计并输出 */
static int process_window(nilm_ctx_t *ctx, int64_t st,
                          nilm_result_t *results, uint32_t max_results,
                          int out_n)
{
    nilm_chan_t vb[NILM_WIN_BINS];
    nilm_chan_t ib[NILM_WIN_BINS];
    float feats[NILM_NUM_FEATURES];
    float wave[NILM_PERIOD];
    float p_l[NILM_NUM_CLASSES], p_c[NILM_NUM_CLASSES];
    float fused[NILM_NUM_CLASSES];
    float p_eq;
    int64_t ts = 0;
    int k, c;

    for (k = 0; k < NILM_WIN_BINS; ++k) {
        if (!nilm_signal_raw_bin(ctx, st + k, &vb[k], &ib[k], NULL)) {
            return out_n;
        }
    }
    nilm_features_extract(ctx, vb, ib, NILM_WIN_BINS, feats, wave);
    nilm_lgbm_predict(feats, p_l);
    nilm_cnn_predict(wave, p_c);
    for (c = 0; c < NILM_NUM_CLASSES; ++c) {
        fused[c] = NILM_FUSION_W * p_l[c] + (1.0f - NILM_FUSION_W) * p_c[c];
    }
    /* 功率（等效瓦，未标定估算）: p_active = feats[2] (raw counts^2) */
    p_eq = feats[2] * NILM_POWER_SCALE;

    if (ctx->n_int_win < NILM_MAX_INT_WIN) {
        nilm_winres_t *wr = &ctx->int_win[ctx->n_int_win++];
        for (c = 0; c < NILM_NUM_CLASSES; ++c) {
            wr->probs[c] = fused[c];
        }
        wr->power_eqw = p_eq;
    }
    for (c = 0; c < NILM_NUM_CLASSES; ++c) {
        ctx->int_prob_sum[c] += fused[c];
    }
    ctx->int_power_sum += p_eq;
    ctx->int_n_win++;

    nilm_signal_raw_bin(ctx, st + NILM_WIN_BINS - 1, NULL, NULL, &ts);
    if (out_n < (int)max_results && results != NULL) {
        fill_result(&results[out_n], ctx->int_prob_sum, ctx->int_n_win,
                    ctx->int_power_sum, (uint64_t)ts);
    }
    if (out_n < (int)max_results) {
        out_n++;
    }
    return out_n;
}

/* 关闭运行区间: 按与训练一致的窗口有效性与最多 16 窗均匀抽样输出最终结果 */
static int close_interval(nilm_ctx_t *ctx, int64_t e_gbin,
                          nilm_result_t *results, uint32_t max_results,
                          int out_n)
{
    int64_t s = ctx->int_start;
    int valid = 0;
    int64_t ts = 0;
    float sum_p[NILM_NUM_CLASSES];
    float sum_pow = 0.0f;
    int nsel = 0;
    int i, c;

    if (!ctx->interval_on) {
        return out_n;
    }
    /* 有效窗口: start >= s+TRIM 且 start+WIN <= e-TRIM (与 Python 一致) */
    for (i = 0; i < ctx->n_int_win; ++i) {
        /* 窗口起点按 int_start 递增恢复（窗口严格按 STEP 连续入队） */
        int64_t st = ctx->int_start + NILM_TRIM_WIN_BINS +
                     (int64_t)i * NILM_STEP_BINS;
        if (st >= s + NILM_TRIM_WIN_BINS &&
            st + NILM_WIN_BINS <= e_gbin - NILM_TRIM_WIN_BINS) {
            valid++;
        } else {
            break;
        }
    }
    if (valid > 0 && e_gbin - s >= NILM_MIN_INTERVAL_BINS &&
        out_n < (int)max_results && results != NULL) {
        int nsel_cnt = (valid > NILM_MAX_WIN_PER_INTERVAL)
                       ? NILM_MAX_WIN_PER_INTERVAL : valid;
        int j;
        memset(sum_p, 0, sizeof(sum_p));
        for (j = 0; j < nsel_cnt; ++j) {
            int idx;
            if (valid > NILM_MAX_WIN_PER_INTERVAL) {
                /* Python: np.linspace(0, M-1, 16).astype(int) 截断取整 */
                idx = (int)((float)j * (float)(valid - 1) /
                            (float)(NILM_MAX_WIN_PER_INTERVAL - 1));
            } else {
                idx = j;
            }
            for (c = 0; c < NILM_NUM_CLASSES; ++c) {
                sum_p[c] += ctx->int_win[idx].probs[c];
            }
            sum_pow += ctx->int_win[idx].power_eqw;
            nsel++;
        }
        nilm_signal_raw_bin(ctx, e_gbin - 1, NULL, NULL, &ts);
        fill_result(&results[out_n], sum_p, nsel, sum_pow, (uint64_t)ts);
        out_n++;
    }
    ctx->interval_on = 0;
    ctx->int_start = -1;
    ctx->n_int_win = 0;
    ctx->int_n_win = 0;
    return out_n;
}

static int apply_event(nilm_ctx_t *ctx, int64_t gbin, uint8_t type,
                       nilm_result_t *results, uint32_t max_results,
                       int out_n)
{
    if (type == 0) {                 /* ON */
        if (!ctx->interval_on) {
            start_interval(ctx, gbin);
        }
    } else {                         /* OFF */
        if (ctx->interval_on) {
            out_n = close_interval(ctx, gbin, results, max_results, out_n);
        }
    }
    return out_n;
}

/* 初始阶段无事件稳态负载判定: 前 20 bin 平均功率超过检测门槛 */
static int initial_power_high(nilm_ctx_t *ctx)
{
    int k;
    int n = NILM_INIT_PROBE_BINS;
    float sum = 0.0f;
    if (ctx->bin_start != 0) {
        return 0;
    }
    if (n > ctx->n_bins) {
        n = ctx->n_bins;
    }
    if (n < 5) {
        return 0;
    }
    for (k = 0; k < n; ++k) {
        sum += fabsf(ctx->bp[k]);
    }
    return (sum / (float)n) > NILM_MIN_POWER_W;
}

/* 检测 tick: 运行 v5 检测 -> 收集已确认事件 -> 更新区间状态 -> 处理窗口 */
static int process_tick(nilm_ctx_t *ctx, nilm_result_t *results,
                        uint32_t max_results, int out_n)
{
    int64_t confirmed_end;
    int i;

    nilm_signal_detect(ctx);
    confirmed_end = ctx->total_bins - NILM_LOOKAHEAD_BINS;

    for (i = 0; i < ctx->n_det; ++i) {
        int64_t gbin = ctx->bin_start + ctx->det[i].bin;
        uint8_t type = ctx->det[i].type;
        if (gbin <= ctx->last_event_gbin) {
            continue;
        }
        if (gbin > confirmed_end) {
            continue;
        }
        if (emitted_is_dup(ctx, gbin, type)) {
            continue;
        }
        if (ctx->n_events < NILM_MAX_EVENTS) {
            nilm_ev_t *ev = &ctx->events[ctx->n_events++];
            ev->gbin = gbin;
            ev->type = type;
            ev->ts_ms = (uint64_t)ctx->det[i].ts_ms;
            ev->delta_p = ctx->det[i].delta_p;
        }
        ctx->last_event_gbin = gbin;
        emitted_add(ctx, gbin, type);
        out_n = apply_event(ctx, gbin, type, results, max_results, out_n);
    }

    if (!ctx->init_checked && confirmed_end >= NILM_INIT_PROBE_BINS) {
        if (ctx->n_events == 0 && initial_power_high(ctx)) {
            start_interval(ctx, 0);
        }
        ctx->init_checked = 1;
    }

    if (ctx->interval_on) {
        while (ctx->next_win_start + NILM_WIN_BINS - 1 <= confirmed_end) {
            if (!raw_window_available(ctx, ctx->next_win_start,
                                      NILM_WIN_BINS)) {
                break;
            }
            out_n = process_window(ctx, ctx->next_win_start,
                                   results, max_results, out_n);
            ctx->next_win_start += NILM_STEP_BINS;
        }
    }
    return out_n;
}

int nilm_push(nilm_ctx_t *ctx, const float *v, const float *i,
              uint32_t n_samples, uint64_t ts_ms,
              nilm_result_t *results, uint32_t max_results)
{
    uint32_t pos = 0;
    int out_n = 0;

    if (ctx == NULL || v == NULL || i == NULL || n_samples == 0) {
        return 0;
    }

    while (pos < n_samples) {
        uint64_t ts_here = ts_ms +
            (uint64_t)((double)pos * 1000.0 / (double)NILM_FS + 0.5);
        uint32_t used = 0;
        int done = nilm_signal_feed(ctx, v + pos, i + pos,
                                    n_samples - pos, ts_here, &used);
        pos += used;
        if (done) {
            ctx->since_detect++;
            if (ctx->since_detect >= NILM_UPDATE_INTERVAL) {
                out_n = process_tick(ctx, results, max_results, out_n);
                ctx->since_detect = 0;
            }
        }
        if (used == 0) {
            break;
        }
    }
    return out_n;
}

/* 处理当前运行区间中所有满足 start+WIN <= limit_end 的待处理窗口 */
static int process_pending_windows(nilm_ctx_t *ctx, int64_t limit_end,
                                   nilm_result_t *results,
                                   uint32_t max_results, int out_n)
{
    while (ctx->next_win_start + NILM_WIN_BINS <= limit_end) {
        if (!raw_window_available(ctx, ctx->next_win_start, NILM_WIN_BINS)) {
            break;
        }
        out_n = process_window(ctx, ctx->next_win_start,
                               results, max_results, out_n);
        ctx->next_win_start += NILM_STEP_BINS;
    }
    return out_n;
}

int nilm_flush(nilm_ctx_t *ctx, nilm_result_t *results, uint32_t max_results)
{
    int out_n = 0;
    int64_t confirmed_end;
    int i;

    if (ctx == NULL) {
        return 0;
    }
    nilm_signal_detect(ctx);
    confirmed_end = ctx->total_bins - 1;
    for (i = 0; i < ctx->n_det; ++i) {
        int64_t gbin = ctx->bin_start + ctx->det[i].bin;
        uint8_t type = ctx->det[i].type;
        if (gbin <= ctx->last_event_gbin) {
            continue;
        }
        if (gbin > confirmed_end) {
            continue;
        }
        if (emitted_is_dup(ctx, gbin, type)) {
            continue;
        }
        if (ctx->n_events < NILM_MAX_EVENTS) {
            nilm_ev_t *ev = &ctx->events[ctx->n_events++];
            ev->gbin = gbin;
            ev->type = type;
            ev->ts_ms = (uint64_t)ctx->det[i].ts_ms;
            ev->delta_p = ctx->det[i].delta_p;
        }
        ctx->last_event_gbin = gbin;
        emitted_add(ctx, gbin, type);
        if (type == 0) {                 /* ON */
            if (!ctx->interval_on) {
                start_interval(ctx, gbin);
            }
        } else {                         /* OFF: 先补完该区间有效窗口再关闭 */
            if (ctx->interval_on) {
                out_n = process_pending_windows(
                    ctx, gbin - NILM_TRIM_WIN_BINS,
                    results, max_results, out_n);
                out_n = close_interval(ctx, gbin, results,
                                       max_results, out_n);
            }
        }
    }

    if (!ctx->init_checked) {
        if (ctx->n_events == 0 && initial_power_high(ctx)) {
            start_interval(ctx, 0);
        }
        ctx->init_checked = 1;
    }

    if (ctx->interval_on) {
        int64_t e = ctx->total_bins;
        out_n = process_pending_windows(ctx, e - NILM_TRIM_WIN_BINS,
                                        results, max_results, out_n);
        out_n = close_interval(ctx, e, results, max_results, out_n);
    }
    return out_n;
}
