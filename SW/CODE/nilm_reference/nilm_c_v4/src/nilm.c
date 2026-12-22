#include "nilm_internal.h"

#include <math.h>
#include <string.h>

/* ══════════════════════════════════════════════════════════
 *  活跃负载列表
 *  on 加入 / off 按功率容差+标签匹配 / 同标签功率明显变化判模式切换
 * ══════════════════════════════════════════════════════════ */

static float active_tol(float power, float target)
{
    float m = fabsf(power) > fabsf(target) ? fabsf(power) : fabsf(target);
    float tol = 0.35f * m;
    return tol > 4.0f ? tol : 4.0f;
}

static void active_copy_label(char *dst, int label_id)
{
    const char *nm = nilm_label_name(label_id);
    strncpy(dst, nm ? nm : "", NILM_LABEL_MAX_LEN - 1);
    dst[NILM_LABEL_MAX_LEN - 1] = '\0';
}

static int active_add(nilm_ctx_t *ctx, int label_id, uint64_t on_time_ms,
                      float power, float confidence)
{
    nilm_active_load_t *ld;
    if (ctx->n_active >= NILM_MAX_ACTIVE_LOADS) {
        return -1;
    }
    ld = &ctx->active[ctx->n_active++];
    ld->label_id = (int16_t)label_id;
    active_copy_label(ld->label, label_id);
    ld->on_time_ms = on_time_ms;
    ld->power = fabsf(power);
    ld->confidence = confidence;
    ld->uncertain = (uint8_t)(confidence < 0.5f);
    return ctx->n_active - 1;
}

static void active_remove_idx(nilm_ctx_t *ctx, int idx)
{
    int i;
    if (idx < 0 || idx >= ctx->n_active) {
        return;
    }
    for (i = idx; i + 1 < ctx->n_active; ++i) {
        ctx->active[i] = ctx->active[i + 1];
    }
    ctx->n_active--;
}

static void active_update(nilm_ctx_t *ctx, int event_type, float delta_p,
                          int label_id, float confidence, uint64_t ts_ms)
{
    float target = fabsf(delta_p);
    int i, n_same = 0, first_same = -1;
    int best = -1;
    float best_cost = 1e30f;

    if (target < (float)NILM_MIN_POWER_W) {
        return;
    }
    ctx->event_seq++;

    if (event_type == 0) {                     /* on */
        int mode = 0;
        for (i = 0; i < ctx->n_active; ++i) {
            if (ctx->active[i].label_id == label_id) {
                n_same++;
                if (first_same < 0) first_same = i;
            }
        }
        if (first_same >= 0) {
            nilm_active_load_t *e = &ctx->active[first_same];
            if (fabsf(e->power - target) > active_tol(e->power, target) &&
                e->power + delta_p >= (float)NILM_MIN_POWER_W) {
                e->power += delta_p;
                e->confidence = confidence;
                e->uncertain = (uint8_t)(e->uncertain || confidence < 0.5f);
                mode = 1;
            }
        }
        if (!mode) {
            active_add(ctx, label_id, ts_ms, target, confidence);
        }
        return;
    }

    /* off */
    if (ctx->n_active <= 0) {
        return;
    }
    for (i = 0; i < ctx->n_active; ++i) {
        float diff = fabsf(ctx->active[i].power - target);
        float tol = active_tol(ctx->active[i].power, target);
        float pen = (ctx->active[i].label_id == label_id) ? 0.0f : 0.5f;
        float cost = diff / (tol > 1e-6f ? tol : 1e-6f) + pen;
        if (cost < best_cost) {
            best_cost = cost;
            best = i;
        }
        if (ctx->active[i].label_id == label_id) {
            n_same++;
            if (first_same < 0) first_same = i;
        }
    }

    if (first_same >= 0) {
        nilm_active_load_t *e = &ctx->active[first_same];
        if (n_same == 1 &&
            fabsf(e->power - target) > active_tol(e->power, target) &&
            e->power - target >= (float)NILM_MIN_POWER_W) {
            e->power -= target;
            e->confidence = confidence;
            return;
        }
        if (best >= 0 &&
            fabsf(ctx->active[best].power - target) <=
                active_tol(ctx->active[best].power, target)) {
            active_remove_idx(ctx, best);
            return;
        }
        if (n_same > 1) {
            float total = 0.0f;
            int k, w = 0;
            for (i = 0; i < ctx->n_active; ++i) {
                if (ctx->active[i].label_id == label_id) {
                    total += ctx->active[i].power;
                }
            }
            if (fabsf(total - target) <= active_tol(total, target)) {
                /* 删除全部同标签条目 */
                for (i = 0; i < ctx->n_active; ++i) {
                    if (ctx->active[i].label_id == label_id) {
                        continue;
                    }
                    if (w != i) ctx->active[w] = ctx->active[i];
                    w++;
                }
                ctx->n_active = w;
                return;
            }
            (void)k;
        }
        return;
    }
    if (best >= 0 &&
        fabsf(ctx->active[best].power - target) <=
            active_tol(ctx->active[best].power, target)) {
        active_remove_idx(ctx, best);
    }
}

/* ══════════════════════════════════════════════════════════
 *  事件识别（差分特征 -> LGBM + CNN 融合 -> 活跃列表）
 * ══════════════════════════════════════════════════════════ */

static void classify_view(nilm_ctx_t *ctx, const nilm_seg_view_t *view,
                          int *out_label, float *out_conf)
{
    float feats[NILM_NUM_FEATURES];
    float wave[NILM_PERIOD];
    float p_l[NILM_NUM_CLASSES];
    float best = -1.0f;
    int best_id = 0, c;

    nilm_features_extract(ctx, view, feats, wave);
    nilm_lgbm_predict(feats, p_l);
    for (c = 0; c < NILM_NUM_CLASSES; ++c) {
        if (p_l[c] > best) {
            best = p_l[c];
            best_id = c;
        }
    }
    *out_label = best_id;
    *out_conf = best;
}

static int fetch_bin_range(nilm_ctx_t *ctx, int64_t s_gbin, int64_t e_gbin,
                           nilm_chan_t *v_arr, nilm_chan_t *i_arr)
{
    int k, n = (int)(e_gbin - s_gbin);
    if (n <= 0 || n > NILM_MAX_WIN_BINS) {
        return 0;
    }
    for (k = 0; k < n; ++k) {
        if (!nilm_signal_raw_bin(ctx, s_gbin + k, &v_arr[k], &i_arr[k], NULL)) {
            return 0;
        }
    }
    return n;
}

static int event_windows(const nilm_ctx_t *ctx, int64_t gbin,
                         int64_t *pre_s, int64_t *pre_e,
                         int64_t *post_s, int64_t *post_e)
{
    int settle = NILM_REC_SETTLE_BINS;
    int steady = NILM_REC_STEADY_BINS;
    int64_t ps = gbin - settle - steady;
    int64_t pe = gbin - settle;
    int64_t qs = gbin + settle;
    int64_t qe = gbin + settle + steady;

    if (ps < 0 || qe >= ctx->total_bins) {
        int half = steady / 2;
        if (half < 1) half = 1;
        ps = gbin - settle - half;
        if (ps < 0) ps = 0;
        pe = gbin - settle;
        if (pe < 1) pe = 1;
        qs = gbin + settle;
        if (qs < 0) qs = 0;
        qe = gbin + settle + half;
        if (qe > ctx->total_bins) qe = ctx->total_bins;
        if (pe <= ps || qe <= qs) {
            return 0;
        }
    }
    *pre_s = ps; *pre_e = pe;
    *post_s = qs; *post_e = qe;
    return 1;
}

static void process_event(nilm_ctx_t *ctx, const nilm_det_t *ev,
                          int64_t pre_s, int64_t pre_e,
                          int64_t post_s, int64_t post_e)
{
    int n_pre, n_post;
    nilm_seg_view_t view;
    int label;
    float conf;

    n_pre = fetch_bin_range(ctx, pre_s, pre_e,
                            ctx->scratch.feat_ws.vpre,
                            ctx->scratch.feat_ws.ipre);
    n_post = fetch_bin_range(ctx, post_s, post_e,
                             ctx->scratch.feat_ws.vpost,
                             ctx->scratch.feat_ws.ipost);
    if (n_pre <= 0 || n_post <= 0) {
        return;
    }
    if (!nilm_view_init(&view,
                        ctx->scratch.feat_ws.vpre, ctx->scratch.feat_ws.ipre, n_pre,
                        ctx->scratch.feat_ws.vpost, ctx->scratch.feat_ws.ipost, n_post,
                        ev->type == 0 ? 1 : -1)) {
        return;
    }
    classify_view(ctx, &view, &label, &conf);
    active_update(ctx, ev->type, ev->delta_p, label, conf, (uint64_t)ev->ts_ms);
}

/* ══════════════════════════════════════════════════════════
 *  初始上电稳态探测：录制开始时已有负载在线
 * ══════════════════════════════════════════════════════════ */

static void process_initial_probe(nilm_ctx_t *ctx)
{
    int probe_end = NILM_INIT_PROBE_BINS;
    int i, n_bins = ctx->n_bins;
    float p_abs[NILM_INIT_PROBE_BINS];
    float med, med0;
    int frac_cnt = 0;
    int n_post;
    nilm_seg_view_t view;
    int label;
    float conf;

    if (ctx->init_checked || n_bins <= 0 || ctx->bin_start != 0) {
        return;
    }
    /* 已有活跃负载: 初始探测完成 */
    if (ctx->n_active > 0) {
        ctx->init_checked = 1;
        return;
    }
    if (probe_end > n_bins) probe_end = n_bins;

    /* 先用探测窗前段估计初始功率, 用于区分真实 on 事件与稳态波动 */
    {
        int n0 = NILM_INIT_PROBE_BINS;
        if (n0 > n_bins) n0 = n_bins;
        for (i = 0; i < n0; ++i) p_abs[i] = fabsf(ctx->bp[i]);
        med0 = nilm_median_range(p_abs, n0, ctx->scratch.det_ws.med);
    }

    /* 真实 on 事件: 跳变超过初始功率 30% 才跳过本轮初始探测;
       启动时的稳态波动/温控抖动产生的 on 候选不应阻止初始负载建立.
       注意这里不置 init_checked, 后续 tick 会再次尝试; 若 on 事件
       被正常处理并建立活跃列表, 下一轮会因 n_active>0 结束探测. */
    if (med0 >= (float)NILM_MIN_POWER_W) {
        for (i = 0; i < ctx->n_det; ++i) {
            int64_t gb = ctx->bin_start + ctx->det[i].bin;
            /* 只让尚未确认的 on 事件推迟探测; 已过确认点仍未建立
               活跃列表的 on 候选不再阻塞, 交给初始探测兜底 */
            if (ctx->det[i].type == 0 && gb < NILM_INIT_PROBE_BINS &&
                gb >= ctx->total_bins - NILM_LOOKAHEAD_BINS &&
                fabsf(ctx->det[i].delta_p) > 0.3f * med0) {
                return;
            }
        }
    }

    /* 首个 off 事件之前截止 */
    for (i = 0; i < ctx->n_det; ++i) {
        if (ctx->det[i].type == 1) {
            int64_t gb = ctx->bin_start + ctx->det[i].bin;
            if (gb > 0 && gb < probe_end) {
                probe_end = (int)gb;
            }
        }
    }
    if (probe_end < 10) {
        ctx->init_checked = 1;
        return;
    }

    for (i = 0; i < probe_end; ++i) {
        float a = fabsf(ctx->bp[i]);
        p_abs[i] = a;
        if (a >= (float)NILM_MIN_POWER_W) frac_cnt++;
    }
    med = nilm_median_range(p_abs, probe_end, ctx->scratch.det_ws.med);
    if (med < (float)NILM_MIN_POWER_W ||
        (float)frac_cnt / (float)probe_end < (float)NILM_INIT_MIN_FRAC) {
        ctx->init_checked = 1;
        return;
    }

    /* 提取初始稳态签名 (单段, 方向视为 +1 on) */
    n_post = fetch_bin_range(ctx, 0, probe_end,
                             ctx->scratch.feat_ws.vpost,
                             ctx->scratch.feat_ws.ipost);
    ctx->init_checked = 1;
    if (n_post <= 0) {
        return;
    }
    if (!nilm_view_init(&view, NULL, NULL, 0,
                        ctx->scratch.feat_ws.vpost, ctx->scratch.feat_ws.ipost,
                        n_post, 1)) {
        return;
    }
    classify_view(ctx, &view, &label, &conf);
    active_add(ctx, label, (uint64_t)ctx->start_ts_ms, med, conf);
}

/* ══════════════════════════════════════════════════════════
 *  连续状态汇总输出 (每 1 s)
 * ══════════════════════════════════════════════════════════ */

static int emit_summary(nilm_ctx_t *ctx, nilm_result_t *results,
                        uint32_t max_results, int out_n)
{
    nilm_result_t *r;
    int i, dom = -1;
    float dom_p = -1.0f;
    float active_sum = 0.0f;
    float pbuf[10];
    int pn, start;
    float power;

    if (out_n >= (int)max_results || results == NULL || ctx->n_bins <= 0) {
        return out_n;
    }
    r = &results[out_n];
    memset(r, 0, sizeof(*r));
    r->ts_ms = (uint64_t)ctx->ts_ms[ctx->n_bins - 1];
    r->label_id = -1;
    r->confidence = 0.0f;
    r->active_count = (uint32_t)ctx->n_active;
    r->load_count = 0;

    for (i = 0; i < ctx->n_active; ++i) {
        active_sum += ctx->active[i].power;
        if (ctx->active[i].power > dom_p) {
            dom_p = ctx->active[i].power;
            dom = i;
        }
        if (r->load_count < (uint32_t)NILM_MAX_ACTIVE_LOADS) {
            nilm_load_result_t *ld = &r->loads[r->load_count++];
            ld->label_id = ctx->active[i].label_id;
            ld->power = ctx->active[i].power;
            ld->on_time_ms = ctx->active[i].on_time_ms;
            ld->confidence = ctx->active[i].confidence;
            ld->uncertain = ctx->active[i].uncertain;
        }
    }
    if (dom >= 0) {
        r->label_id = ctx->active[dom].label_id;
        strncpy(r->label, ctx->active[dom].label, sizeof(r->label) - 1);
        r->label[sizeof(r->label) - 1] = '\0';
        r->confidence = ctx->active[dom].confidence;
    }
    r->active_power = active_sum;

    /* 当前实测总功率: 最近 1 s 的 bp 中位数（等效瓦，未标定估算） */
    pn = ctx->n_bins < NILM_BINS_PER_S ? ctx->n_bins : NILM_BINS_PER_S;
    start = ctx->n_bins - pn;
    for (i = 0; i < pn; ++i) {
        pbuf[i] = ctx->bp[start + i];
    }
    power = nilm_median_range(pbuf, pn, ctx->scratch.det_ws.med);
    r->power = power;
    r->residual_power = power - active_sum;

    ctx->last_out_gbin = ctx->total_bins - 1;
    ctx->have_last_out = 1;
    return out_n + 1;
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

static int process_confirmed_events(nilm_ctx_t *ctx, int64_t confirmed_end)
{
    int i;
    for (i = 0; i < ctx->n_det; ++i) {
        int64_t gbin = ctx->bin_start + ctx->det[i].bin;
        uint8_t type = ctx->det[i].type;
        if (gbin <= ctx->last_event_gbin) continue;
        if (gbin > confirmed_end) continue;
        if (emitted_is_dup(ctx, gbin, type)) continue;
        emitted_add(ctx, gbin, type);
        ctx->last_event_gbin = gbin;
        {
            int64_t ps, pe, qs, qe;
            if (event_windows(ctx, gbin, &ps, &pe, &qs, &qe)) {
                process_event(ctx, &ctx->det[i], ps, pe, qs, qe);
            }
        }
    }
    return 0;
}

static void process_tick(nilm_ctx_t *ctx)
{
    int64_t confirmed_end;

    nilm_signal_detect(ctx);
    confirmed_end = ctx->total_bins - NILM_LOOKAHEAD_BINS;

    if (!ctx->init_checked && ctx->total_bins >=
            (NILM_SETTLE_BINS + NILM_STEADY_BINS + 20)) {
        process_initial_probe(ctx);
    }

    process_confirmed_events(ctx, confirmed_end);
}

/* ══════════════════════════════════════════════════════════
 *  对外接口
 * ══════════════════════════════════════════════════════════ */

void nilm_init(nilm_ctx_t *ctx)
{
    memset(ctx, 0, sizeof(*ctx));
    nilm_signal_reset(ctx);
    ctx->last_event_gbin = -1;
    ctx->init_checked = 0;
    ctx->n_active = 0;
    ctx->have_last_out = 0;
    ctx->last_out_gbin = -1;
}

void nilm_reset(nilm_ctx_t *ctx)
{
    nilm_init(ctx);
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
                process_tick(ctx);
                ctx->since_detect = 0;
            }
            /* 每 NILM_OUTPUT_PERIOD_BINS 个 bin（默认 0.2 s）输出一次当前状态 */
            if (ctx->total_bins > 0 &&
                (ctx->total_bins % NILM_OUTPUT_PERIOD_BINS) == 0 &&
                (!ctx->have_last_out ||
                 ctx->last_out_gbin != ctx->total_bins - 1)) {
                out_n = emit_summary(ctx, results, max_results, out_n);
            }
        }
        if (used == 0) {
            break;
        }
    }
    return out_n;
}

int nilm_flush(nilm_ctx_t *ctx, nilm_result_t *results, uint32_t max_results)
{
    int out_n = 0;

    if (ctx == NULL) {
        return 0;
    }
    nilm_signal_detect(ctx);
    if (!ctx->init_checked) {
        process_initial_probe(ctx);
    }
    process_confirmed_events(ctx, ctx->total_bins - 1);
    if (ctx->n_bins > 0 &&
        (!ctx->have_last_out || ctx->last_out_gbin != ctx->total_bins - 1)) {
        out_n = emit_summary(ctx, results, max_results, out_n);
    }
    return out_n;
}
