/* test_nilm.c —— 资源受限静态 C 实现单元测试（无动态内存；输出 CASE|name|status|detail）
 *
 * 覆盖：紧凑 21 维特征、16 维 kNN/开放集、静态上下文/内存上限、静态事件检测全链路。
 */
#include "nilm_config.h"
#include "nilm_context.h"
#include "nilm_features.h"
#include "nilm_knn.h"
#include "nilm_events.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int g_total = 0, g_fail = 0;

static void report(const char *name, int ok, const char *detail) {
    g_total++;
    if (!ok) g_fail++;
    printf("CASE|%s|%s|%s\n", name, ok ? "PASS" : "FAIL", detail ? detail : "");
}

static int all_finite(const float *x, int n) {
    for (int k = 0; k < n; k++) if (!isfinite(x[k])) return 0;
    return 1;
}

static int16_t quantize_clip(double x, double scale) {
    if (!isfinite(x)) return 0;
    long q = llround(x / scale);
    if (q > 32767L) q = 32767L;
    if (q < -32768L) q = -32768L;
    return (int16_t)q;
}

static void gen_wave_i16(int16_t *vq, int16_t *iq, int n, double amp_v, double amp_i,
                         double phase_deg, double h3_frac, double dc_i) {
    for (int k = 0; k < n; k++) {
        double t = (double)k / (double)NILM_FS;
        double w = 2.0 * M_PI * 50.0 * t;
        double ph = phase_deg * M_PI / 180.0;
        double v = amp_v * sin(w);
        double cur = amp_i * (sin(w + ph) + h3_frac * sin(3.0 * w + 0.3)) + dc_i;
        vq[k] = quantize_clip(v, NILM_V_SCALE);
        iq[k] = quantize_clip(cur, NILM_I_SCALE);
    }
}

/* ============================================================ 特征 */

static int16_t g_v[NILM_RAW_N];
static int16_t g_i[NILM_RAW_N];

static void test_features(void) {
    float f[NILM_FEATURES];
    char det[256];
    int n = NILM_FS;
    gen_wave_i16(g_v, g_i, n, 325.0, 2.0, 0.0, 0.0, 0.0);
    int rc = nilm_compact_extract_i16(g_v, g_i, n, NILM_V_SCALE, NILM_I_SCALE, f);
    snprintf(det, sizeof(det), "rc=%d pf=%.4f q=%.4f thd=%.4f h3=%.4f cond=%.3f",
             rc, f[1], f[3], f[12], f[5], f[15]);
    report("feature_inphase_sine", rc == 0 && all_finite(f, NILM_FEATURES) &&
           fabsf(f[1] - 1.0f) < 0.03f && f[3] < 0.05f && f[12] < 0.05f &&
           f[5] < 0.05f && f[15] > 0.2f, det);

    gen_wave_i16(g_v, g_i, n, 325.0, 2.0, -90.0, 0.0, 0.0);
    nilm_compact_extract_i16(g_v, g_i, n, NILM_V_SCALE, NILM_I_SCALE, f);
    snprintf(det, sizeof(det), "pf=%.4f q_over_s=%.4f", f[1], f[3]);
    report("feature_quadrature", fabsf(f[1]) < 0.05f && f[3] > 0.9f &&
           all_finite(f, NILM_FEATURES), det);

    gen_wave_i16(g_v, g_i, n, 325.0, 2.0, 0.0, 0.30, 0.0);
    nilm_compact_extract_i16(g_v, g_i, n, NILM_V_SCALE, NILM_I_SCALE, f);
    snprintf(det, sizeof(det), "h3=%.4f thd=%.4f h5=%.4f", f[5], f[12], f[6]);
    report("feature_harmonic3", f[5] > 0.25f && f[5] < 0.35f &&
           f[12] > 0.25f && f[12] < 0.40f && f[6] < 0.05f, det);

    gen_wave_i16(g_v, g_i, n, 325.0, 2.0, 0.0, 0.0, 2.0);
    nilm_compact_extract_i16(g_v, g_i, n, NILM_V_SCALE, NILM_I_SCALE, f);
    snprintf(det, sizeof(det), "halfwave=%.4f form=%.4f zero=%.4f", f[14], f[4], f[13]);
    report("feature_dc_offset", f[14] < 0.05f && f[4] > 0.5f &&
           all_finite(f, NILM_FEATURES), det);

    /* 半波不对称度：含 2 次偶次谐波时 mean|i(t)+i(t+T/2)|/Irms 应显著 > 0 */
    for (int k = 0; k < n; k++) {
        double t = (double)k / (double)NILM_FS;
        double w = 2.0 * M_PI * 50.0 * t;
        double v = 325.0 * sin(w);
        double cur = 2.0 * (sin(w) + 0.4 * sin(2.0 * w));
        g_v[k] = quantize_clip(v, NILM_V_SCALE);
        g_i[k] = quantize_clip(cur, NILM_I_SCALE);
    }
    nilm_compact_extract_i16(g_v, g_i, n, NILM_V_SCALE, NILM_I_SCALE, f);
    snprintf(det, sizeof(det), "halfwave=%.4f form=%.4f", f[14], f[4]);
    report("feature_halfwave_even", f[14] > 0.3f && f[14] < 0.9f &&
           all_finite(f, NILM_FEATURES), det);

    memset(g_v, 0, sizeof(g_v));
    memset(g_i, 0, sizeof(g_i));
    rc = nilm_compact_extract_i16(g_v, g_i, n, NILM_V_SCALE, NILM_I_SCALE, f);
    snprintf(det, sizeof(det), "rc=%d pf=%.4f vi_major=%.4f", rc, f[1], f[16]);
    report("feature_zero_input", rc == 0 && all_finite(f, NILM_FEATURES) &&
           fabsf(f[1]) < 1e-9f && fabsf(f[16]) < 1e-9f && fabsf(f[26]) < 1e-9f, det);

    for (int k = 0; k < n; k++) { g_v[k] = 0; g_i[k] = quantize_clip(5.0, NILM_I_SCALE); }
    rc = nilm_compact_extract_i16(g_v, g_i, n, NILM_V_SCALE, NILM_I_SCALE, f);
    snprintf(det, sizeof(det), "rc=%d vi_major=%.4f zero=%.4f", rc, f[16], f[13]);
    report("feature_constant_dc", rc == 0 && all_finite(f, NILM_FEATURES) &&
           fabsf(f[1]) < 1e-9f, det);

    gen_wave_i16(g_v, g_i, n, 325.0, 2.0, 0.0, 0.0, 0.0);
    float fs[32];
    rc = nilm_compact_extract_i16(g_v, g_i, 8, NILM_V_SCALE, NILM_I_SCALE, fs);
    report("feature_short_window", rc == 0 && all_finite(fs, NILM_FEATURES), "n=8 finite");
    memset(fs, 0x7f, sizeof(fs));
    rc = nilm_compact_extract_i16(NULL, g_i, 8, NILM_V_SCALE, NILM_I_SCALE, fs);
    int zeros = 1;
    for (int k = 0; k < NILM_FEATURES; k++) if (fs[k] != 0.0f) zeros = 0;
    report("feature_null_guard", rc == -1 && zeros, "null returns -1 & zeros");
    rc = nilm_compact_extract_i16(g_v, g_i, 0, NILM_V_SCALE, NILM_I_SCALE, fs);
    report("feature_n_zero", rc == -1, "n=0 returns -1");
    report("feature_bad_scale",
           nilm_compact_extract_i16(g_v, g_i, 8, NAN, NILM_I_SCALE, fs) < 0 &&
           nilm_compact_extract_i16(g_v, g_i, 8, NILM_V_SCALE, 0.0, fs) < 0,
           "invalid calibration must not enter inference");

    unsigned int seed = 123456789u;
    for (int k = 0; k < n; k++) {
        seed = seed * 1103515245u + 12345u;
        double v = 230.0 * ((double)((seed >> 8) & 0xFFFF) / 32768.0 - 1.0);
        seed = seed * 1103515245u + 12345u;
        double i = 3.0 * ((double)((seed >> 8) & 0xFFFF) / 32768.0 - 1.0);
        g_v[k] = quantize_clip(v, NILM_V_SCALE);
        g_i[k] = quantize_clip(i, NILM_I_SCALE);
    }
    rc = nilm_compact_extract_i16(g_v, g_i, n, NILM_V_SCALE, NILM_I_SCALE, f);
    int inrange = 1;
    for (int k = 0; k < NILM_FEATURES; k++) if (!isfinite(f[k]) || fabsf(f[k]) > 1e6f) inrange = 0;
    report("feature_noise_finite", rc == 0 && inrange, "noise 6400 samples finite");

    report("feature_index_lookup", nilm_compact_feature_index("pf") == 1 &&
           nilm_compact_feature_index("vi_q4") == 20 &&
           nilm_compact_feature_index("thd_i") == 12 &&
           nilm_compact_feature_index("h2_cos") == 21 &&
           nilm_compact_feature_index("h3_sin") == 23 &&
           nilm_compact_feature_index("vi_minor") == 25 &&
           nilm_compact_feature_index("vi_aspect") == 26 &&
           nilm_compact_feature_index("no_such") == -1, "compact21+phase6=27 index map");

    /* 谐波相位特征：sin(3w+0.3) 在 rfft(-j) 约定下 dphi=0.3+π → h3_cos≈-0.955, h3_sin≈-0.295 */
    gen_wave_i16(g_v, g_i, n, 325.0, 2.0, 0.0, 0.30, 0.0);
    nilm_compact_extract_i16(g_v, g_i, n, NILM_V_SCALE, NILM_I_SCALE, f);
    snprintf(det, sizeof(det), "h3_cos=%.4f h3_sin=%.4f h2_cos=%.4f vi_aspect=%.4f",
             f[22], f[23], f[21], f[26]);
    report("feature_phase_harmonic3", f[22] < -0.90f && f[22] > -0.99f &&
           f[23] < -0.25f && f[23] > -0.34f &&
           fabsf(f[21]) < 1.3f && f[26] > 0.0f && f[26] <= 1.0f + 1e-4f, det);
}

/* ============================================================ kNN + 静态内存 */

static void test_knn_boundaries(void) {
    /* 1-NN at the midpoint: stable ordering chooses the first prototype. */
    const float mean[] = {0.0f}, scale[] = {1.0f}, proto[] = {-1.0f, 1.0f};
    const uint8_t idx[] = {0}, labels[] = {0, 1};
    const char *names[] = {"first", "second"};
    nilm_model_t m = {"two", 2, 1, 1, 2, idx, mean, scale, names, proto, labels, -1.0f};
    float x[NILM_FEATURES] = {0};
    nilm_knn_result_t r;
    int rc = nilm_knn_predict(&m, x, &r);
    report("knn_stable_cutoff_tie", rc == 0 && r.top1_index == 0 && r.accepted,
           "equal distance retains the earliest row and accepts score == threshold");
    m.n_proto = m.n_classes = 1;
    rc = nilm_knn_predict(&m, x, &r);
    report("knn_single_class", rc == 0 && r.top1_index == 0 && r.top2_index == 0,
           "one class has no second index");
    x[0] = NAN;
    rc = nilm_knn_predict(&m, x, &r);
    report("knn_invalid_feature", rc < 0 && !r.accepted, "NaN cannot be imputed as a zero");
    x[0] = 0.0f;
    x[24] = INFINITY; /* h5_sin, guard only */
    rc = nilm_knn_predict_guarded(&nilm_model_multiload, x, &r);
    report("knn_invalid_guard", rc < 0 && !r.accepted, "invalid guard feature rejects the sample");
}

static void test_knn_and_memory(void) {
    const nilm_model_t *m = nilm_model_by_name("multiload");
    const nilm_model_t *m2 = nilm_model_by_name("all21");
    const nilm_model_t *mg = nilm_model_by_name("phase20");
    char det[256];
    snprintf(det, sizeof(det), "multi n_proto=%d dim=%d k=%d classes=%d thr=%.4f guard_dim=%d guard_thr=%.4f",
             m ? m->n_proto : -1, m ? m->dim : -1, m ? m->k : -1,
             m ? m->n_classes : -1, m ? (double)m->open_threshold : 0.0,
             mg ? mg->dim : -1, mg ? (double)mg->open_threshold : 0.0);
    report("knn_model_meta", m && m2 && mg && m->n_proto == 765 && m->dim == NILM_MODEL_DIM &&
           m->k == 5 && m->n_classes == 11 && m2->n_proto == 1493 && m2->n_classes == 21 &&
           mg->n_proto == 765 && mg->dim == NILM_GUARD_DIM && mg->n_classes == 11, det);

    nilm_footprint_t fp;
    nilm_context_footprint(&fp);
    snprintf(det, sizeof(det), "ctx=%lu B (%.2f kB), ws=%lu, io=%lu",
             fp.ctx_bytes, fp.ctx_bytes / 1024.0, fp.workspace_bytes, fp.io_bytes);
    report("static_memory_under_budget", fp.ctx_bytes <= 92ul * 1024ul &&
           fp.workspace_bytes <= 50ul * 1024ul && fp.ctx_bytes == sizeof(nilm_ctx_t), det);

    float feat[NILM_FEATURES];
    for (int k = 0; k < NILM_FEATURES; k++) feat[k] = 0.0f;
    feat[1] = 0.95f; feat[2] = 0.95f; feat[5] = 0.1f; feat[12] = 0.15f;
    feat[21] = 0.95f; feat[22] = 0.95f; feat[26] = 0.2f;
    nilm_knn_result_t r1, r2;
    int rc1 = nilm_knn_predict(m, feat, &r1);
    int rc2 = nilm_knn_predict(m, feat, &r2);
    float ps = 0.0f;
    for (int c = 0; c < r1.n_classes; c++) ps += r1.probs[c];
    snprintf(det, sizeof(det), "rc=%d top1=%s top2=%s conf=%.4f score=%.4f acc=%d sum=%.6f",
             rc1, r1.top1, r1.top2, (double)r1.confidence, (double)r1.score, r1.accepted, ps);
    report("knn_predict_invariants", rc1 == 0 && rc2 == 0 && fabsf(ps - 1.0f) < 1e-6f &&
           r1.top1_index != r1.top2_index && strcmp(r1.top1, r1.top2) != 0 &&
           r1.accepted == (r1.score >= r1.threshold) && isfinite(r1.score) &&
           fabsf(r1.score - r2.score) < 1e-6f && strcmp(r1.top1, r2.top1) == 0, det);

    nilm_knn_result_t ra;
    int rca = nilm_knn_predict(m2, feat, &ra);
    snprintf(det, sizeof(det), "rc=%d top1=%s conf=%.4f", rca, ra.top1, (double)ra.confidence);
    report("knn_predict_all21", rca == 0 && ra.n_classes == 21 &&
           ra.accepted == (ra.score >= ra.threshold), det);

    /* 混合方案：multiload 16 维分类 + 20 维相位守门；守门只拒绝不改 top1；all21 不启用守门 */
    nilm_knn_result_t rg, ra2;
    int rcg = nilm_knn_predict_guarded(m, feat, &rg);
    int rcga = nilm_knn_predict_guarded(m2, feat, &ra2);
    snprintf(det, sizeof(det), "top1=%s guard_score=%.4f guard_thr=%.4f g_acc=%d accept=%d/%d/%d",
             rg.top1, (double)rg.guard_score, (double)rg.guard_threshold,
             rg.guard_accepted, rg.base_accepted, rg.guard_accepted, rg.accepted);
    report("knn_guard_decision", rcg == 0 && rg.guard_enabled == 1 &&
           strcmp(rg.top1, r1.top1) == 0 && fabsf(rg.score - r1.score) < 1e-6f &&
           rg.base_accepted == r1.accepted &&
           rg.accepted == (rg.base_accepted && rg.guard_accepted) &&
           rg.guard_accepted == (rg.guard_score >= rg.guard_threshold) &&
           isfinite(rg.guard_score), det);
    report("knn_guard_all21_off", rcga == 0 && ra2.guard_enabled == 0 &&
           ra2.accepted == ra.accepted && strcmp(ra2.top1, ra.top1) == 0, "all21 no guard");

    report("knn_null_guard", nilm_knn_predict(NULL, feat, &r1) == -1 &&
           nilm_knn_predict(m, NULL, &r1) == -1 &&
           nilm_knn_predict(m, feat, NULL) == -1 &&
           nilm_knn_predict_guarded(NULL, feat, &r1) == -1 &&
           nilm_knn_predict_guarded(m, feat, NULL) == -1 &&
           nilm_model_by_name("unknown") == NULL, "null/unknown returns -1");

    /* 端到端上下文分析：纯阻性合成窗应被判为已知类或至少给出合法决策 */
    gen_wave_i16(g_v, g_i, NILM_RAW_N, 325.0, 2.0, 0.0, 0.0, 0.0);
    nilm_ctx_load_raw_i16(g_v, g_i, NILM_RAW_N);
    nilm_knn_result_t rc;
    int r = nilm_analyze_steady_ctx(m, NILM_RAW_N, NILM_V_SCALE, NILM_I_SCALE, &rc);
    float ps2 = 0.0f;
    for (int c = 0; c < rc.n_classes; c++) ps2 += rc.probs[c];
    snprintf(det, sizeof(det), "rc=%d top1=%s decision=%s base_acc=%d guard_acc=%d score=%.3f gscore=%.3f sum=%.4f",
             r, rc.top1, rc.accepted ? "ACCEPT" : "REJECT", rc.base_accepted, rc.guard_accepted,
             (double)rc.score, (double)rc.guard_score, (double)ps2);
    report("analyze_ctx_end_to_end", r == 0 && fabsf(ps2 - 1.0f) < 1e-5f &&
           isfinite(rc.score) && rc.guard_enabled == 1 &&
           rc.accepted == (rc.base_accepted && rc.guard_accepted), det);
}

/* ============================================================ 事件 */

static void test_events(void) {
    char det[256];
    int n1 = 1800, n5 = 9000;
    static int16_t p1[NILM_MAX_N1HZ], p5[NILM_MAX_N5HZ];
    double t0 = 1000.0;
    for (int k = 0; k < n1; k++) {
        double t = (double)k;
        double p = 100.0 + ((t >= 200.0 && t < 600.0) ? 60.0 : 0.0) + 0.2 * sin(0.7 * k);
        p1[k] = quantize_clip(p, NILM_P_SCALE);
    }
    for (int k = 0; k < n5; k++) {
        double t = 0.2 * (double)k;
        double p = 100.0 + ((t >= 200.0 && t < 600.0) ? 60.0 : 0.0) + 0.2 * sin(3.5 * k);
        p5[k] = quantize_clip(p, NILM_P_SCALE);
    }
    nilm_event_out_t ev[NILM_FUSED_MAX_EVENTS];
    int nms = nilm_events_detect(NILM_EVT_MS, t0, t0, n1, n5, p1, NILM_P_SCALE, NILM_DT1,
                                 p5, NILM_P_SCALE, NILM_DT5, ev, 256);
    int ncu = nilm_events_detect(NILM_EVT_CUSUM, t0, t0, n1, n5, p1, NILM_P_SCALE, NILM_DT1,
                                 p5, NILM_P_SCALE, NILM_DT5, ev, 256);
    int ntr = nilm_events_detect(NILM_EVT_TRANSIENT, t0, t0, n1, n5, p1, NILM_P_SCALE, NILM_DT1,
                                 p5, NILM_P_SCALE, NILM_DT5, ev, 256);
    int nv2 = nilm_events_detect(NILM_EVT_VOTE2, t0, t0, n1, n5, p1, NILM_P_SCALE, NILM_DT1,
                                 p5, NILM_P_SCALE, NILM_DT5, ev, 256);
    int nv3 = nilm_events_detect(NILM_EVT_VOTE3, t0, t0, n1, n5, p1, NILM_P_SCALE, NILM_DT1,
                                 p5, NILM_P_SCALE, NILM_DT5, ev, 256);
    int hit_on = 0, hit_off = 0;
    for (int k = 0; k < nv3; k++) {
        if (fabs(ev[k].t - 1200.0) <= 2.0 && fabs((double)ev[k].dp - 60.0) < 10.0) hit_on = 1;
        if (fabs(ev[k].t - 1600.0) <= 2.0 && fabs((double)ev[k].dp + 60.0) < 10.0) hit_off = 1;
    }
    snprintf(det, sizeof(det), "ms=%d cu=%d tr=%d vote2=%d vote3=%d hit_on=%d hit_off=%d ovf=0x%x",
             nms, ncu, ntr, nv2, nv3, hit_on, hit_off, nilm_ctx_overflow());
    report("event_synthetic_pipeline", nms >= 2 && ncu >= 2 && ntr >= 2 &&
           nv2 >= 2 && nv3 >= 2 && hit_on && hit_off && nilm_ctx_overflow() == 0, det);

    int cap_ok = 1;
    for (int mode = NILM_EVT_MS; mode <= NILM_EVT_VOTE3; mode++) {
        int got = nilm_events_detect(mode, t0, t0, n1, n5, p1, NILM_P_SCALE, NILM_DT1,
                                     p5, NILM_P_SCALE, NILM_DT5, ev, 1);
        if (got != 1 || !nilm_ctx_overflow() || fabs(ev[0].t - 1200.0) > 2.0) cap_ok = 0;
    }
    report("event_cap_overflow", cap_ok, "all five modes flag truncated output");
    report("event_invalid_time",
           nilm_events_detect(NILM_EVT_MS, NAN, t0, n1, n5, p1, NILM_P_SCALE, NILM_DT1,
                              p5, NILM_P_SCALE, NILM_DT5, ev, 1) < 0 &&
           nilm_events_detect(NILM_EVT_TRANSIENT, t0, t0, n1, n5, p1, NILM_P_SCALE, NILM_DT1,
                              p5, NILM_P_SCALE, INFINITY, ev, 1) < 0,
           "nonfinite epoch or sampling interval rejected");

    /* 满容量（N1=2048, N5=10240）零输入：验证边界与无溢出 */
    memset(p1, 0, sizeof(p1));
    memset(p5, 0, sizeof(p5));
    int nzero = nilm_events_detect(NILM_EVT_VOTE3, 0.0, 0.0, NILM_MAX_N1HZ, NILM_MAX_N5HZ,
                                   p1, NILM_P_SCALE, NILM_DT1, p5, NILM_P_SCALE, NILM_DT5, ev, 256);
    report("event_max_capacity_zero", nzero == 0 && nilm_ctx_overflow() == 0, "full-cap zero input safe");

    /* 短序列/非法参数 */
    int nshort = nilm_events_detect(NILM_EVT_MS, 0.0, 0.0, 5, 10, p1, NILM_P_SCALE, NILM_DT1,
                                    p5, NILM_P_SCALE, NILM_DT5, ev, 256);
    int nshort2 = nilm_events_detect(NILM_EVT_VOTE3, 0.0, 0.0, 5, 10, p1, NILM_P_SCALE, NILM_DT1,
                                     p5, NILM_P_SCALE, NILM_DT5, ev, 256);
    report("event_short_series_safe", nshort == 0 && nshort2 == 0, "short series returns 0");
    report("event_param_guard", nilm_events_detect(NILM_EVT_VOTE3, 0.0, 0.0, -1, 10, p1,
                                                   NILM_P_SCALE, NILM_DT1, p5, NILM_P_SCALE,
                                                   NILM_DT5, ev, 256) < 0 &&
           nilm_events_detect(NILM_EVT_VOTE3, 0.0, 0.0, 10, 10, NULL, NILM_P_SCALE, NILM_DT1,
                              p5, NILM_P_SCALE, NILM_DT5, ev, 256) < 0 &&
           nilm_events_detect(99, 0.0, 0.0, 10, 10, p1, NILM_P_SCALE, NILM_DT1,
                              p5, NILM_P_SCALE, NILM_DT5, ev, 256) < 0, "invalid params return <0");
}

int main(void) {
    printf("# nilm static embedded unit tests (features=%d, model_dim=%d, guard_dim=%d)\n",
           NILM_FEATURES, NILM_MODEL_DIM, NILM_GUARD_DIM);
    test_features();
    test_knn_and_memory();
    test_knn_boundaries();
    test_events();
    printf("SUMMARY|total=%d|pass=%d|fail=%d\n", g_total, g_total - g_fail, g_fail);
    return g_fail == 0 ? 0 : 1;
}
