/* nilm_cli.c —— 边端静态算法宿主机 CLI（无 malloc；用于 SIL 测试、离线抽样与性能基准）
 *
 * 命令：
 *   version
 *   footprint
 *   features --vbin V.bin --ibin I.bin [--n N] [--out feature.json]
 *   analyze  --vbin V.bin --ibin I.bin [--n N] --model multiload|all21 [--out pred.json]
 *   predict-features --features feat.csv --model multiload|all21 --out pred.csv
 *   events --series1hz a.csv --series5hz b.csv --mode ms|cusum|transient|vote2|vote3 --out out.csv
 *   bench-steady --vbin V.bin --ibin I.bin --model multiload|all21 [--iters N]
 *   bench-events --series1hz a.csv --series5hz b.csv --mode vote3 [--iters N]
 *
 * 输入 V/I 二进制为 little-endian float64；CLI 按固定满量程量化为 int16 写入全局静态上下文
 * （模拟采集 DMA/DMA 缓冲），算法全程静态内存、无动态分配。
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
#include <time.h>

#define CLI_EVT_MAX 512

static nilm_event_out_t g_cli_evt[CLI_EVT_MAX];

static double now_cpu_ms(void) {
    return 1000.0 * (double)clock() / (double)CLOCKS_PER_SEC;
}

static int16_t quantize_clip(double x, double scale) {
    if (!isfinite(x) || scale <= 0.0) return 0;
    long q = llround(x / scale);
    if (q > 32767L) q = 32767L;
    if (q < -32768L) q = -32768L;
    return (int16_t)q;
}

/* 从 float64 二进制流式读入并按 scale 量化到 int16 缓冲（无动态内存） */
static int load_bin_i16(const char *path, int16_t *dst, int maxn, double scale, int *n_out) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    double buf[256];
    int n = 0;
    while (n < maxn) {
        int want = maxn - n;
        if (want > 256) want = 256;
        size_t rd = fread(buf, sizeof(double), (size_t)want, f);
        if (rd == 0) break;
        for (size_t i = 0; i < rd; i++) dst[n++] = quantize_clip(buf[i], scale);
        if (rd < (size_t)want) break;
    }
    fclose(f);
    *n_out = n;
    return 0;
}

static int load_raw_bin(const char *vpath, const char *ipath, int nreq, int *n_out) {
    int nv = 0, ni = 0;
    if (load_bin_i16(vpath, g_nilm_ctx.io.raw.v, NILM_RAW_N, NILM_V_SCALE, &nv) != 0) return -1;
    if (load_bin_i16(ipath, g_nilm_ctx.io.raw.i, NILM_RAW_N, NILM_I_SCALE, &ni) != 0) return -1;
    int n = nv < ni ? nv : ni;
    if (nreq > 0 && nreq < n) n = nreq;
    if (n <= 0) return -1;
    *n_out = n;
    return 0;
}

static void print_num(FILE *f, double x) {
    if (!isfinite(x)) x = 0.0;
    if (fabs(x) > 1e15) x = (x > 0.0 ? 1e15 : -1e15);
    fprintf(f, "%.15g", x);
}

/* ============================================================ version / footprint */

static int cmd_version(void) {
    printf("nilm_c_embedded 2.1 static (features=%d [compact21+phase6], model_dim=%d, guard_dim=%d, no malloc, RAM=100kB, FLASH=400kB)\n",
           NILM_FEATURES, NILM_MODEL_DIM, NILM_GUARD_DIM);
    return 0;
}

static int cmd_footprint(void) {
    nilm_footprint_t fp;
    nilm_context_footprint(&fp);
    printf("{\"ctx_bytes\":%lu,\"io_bytes\":%lu,\"workspace_bytes\":%lu,\"ws_ms_bytes\":%lu,"
           "\"ws_cu_bytes\":%lu,\"ws_tr_bytes\":%lu,\"ws_fusion_bytes\":%lu,"
           "\"event_lists_bytes\":%lu,\"ram_limit_bytes\":%d,\"flash_limit_bytes\":%d}\n",
           fp.ctx_bytes, fp.io_bytes, fp.workspace_bytes, fp.ws_ms_bytes,
           fp.ws_cu_bytes, fp.ws_tr_bytes, fp.ws_fusion_bytes,
           fp.event_lists_bytes, 100 * 1024, 400 * 1024);
    return 0;
}

/* ============================================================ features / analyze */

static int cmd_features(int argc, char **argv, int start) {
    const char *vpath = NULL, *ipath = NULL, *outpath = NULL;
    int nreq = -1;
    for (int i = start; i < argc; i++) {
        if (strcmp(argv[i], "--vbin") == 0 && i + 1 < argc) vpath = argv[++i];
        else if (strcmp(argv[i], "--ibin") == 0 && i + 1 < argc) ipath = argv[++i];
        else if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) nreq = atoi(argv[++i]);
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) outpath = argv[++i];
    }
    if (!vpath || !ipath) { fprintf(stderr, "features 需要 --vbin --ibin\n"); return 2; }
    int n = 0;
    if (load_raw_bin(vpath, ipath, nreq, &n) != 0) { fprintf(stderr, "读取二进制失败\n"); return 2; }
    float feat[NILM_FEATURES];
    int rc = nilm_compact_extract_i16(g_nilm_ctx.io.raw.v, g_nilm_ctx.io.raw.i, n,
                                      NILM_V_SCALE, NILM_I_SCALE, feat);
    if (rc != 0) { fprintf(stderr, "特征提取失败 rc=%d\n", rc); return 3; }
    FILE *out = outpath ? fopen(outpath, "w") : stdout;
    if (!out) { fprintf(stderr, "打开输出失败\n"); return 2; }
    fprintf(out, "{\"n\":%d,\"features\":{", n);
    for (int k = 0; k < NILM_FEATURES; k++) {
        fprintf(out, "%s\"%s\":", k ? "," : "", nilm_compact_feature_names[k]);
        print_num(out, (double)feat[k]);
    }
    fprintf(out, "}}\n");
    if (outpath) fclose(out);
    return 0;
}

static int cmd_analyze(int argc, char **argv, int start) {
    const char *vpath = NULL, *ipath = NULL, *outpath = NULL, *model_name = "multiload";
    int nreq = -1;
    for (int i = start; i < argc; i++) {
        if (strcmp(argv[i], "--vbin") == 0 && i + 1 < argc) vpath = argv[++i];
        else if (strcmp(argv[i], "--ibin") == 0 && i + 1 < argc) ipath = argv[++i];
        else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_name = argv[++i];
        else if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) nreq = atoi(argv[++i]);
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) outpath = argv[++i];
    }
    if (!vpath || !ipath) { fprintf(stderr, "analyze 需要 --vbin --ibin\n"); return 2; }
    const nilm_model_t *model = nilm_model_by_name(model_name);
    if (!model) { fprintf(stderr, "未知模型: %s\n", model_name); return 2; }
    int n = 0;
    if (load_raw_bin(vpath, ipath, nreq, &n) != 0) { fprintf(stderr, "读取二进制失败\n"); return 2; }
    float feat[NILM_FEATURES];
    nilm_knn_result_t res;
    double t0 = now_cpu_ms();
    int rc = nilm_compact_extract_i16(g_nilm_ctx.io.raw.v, g_nilm_ctx.io.raw.i, n,
                                      NILM_V_SCALE, NILM_I_SCALE, feat);
    if (rc == 0) rc = nilm_knn_predict_guarded(model, feat, &res);
    double cpu_ms = now_cpu_ms() - t0;
    if (rc != 0) { fprintf(stderr, "分析失败 rc=%d\n", rc); return 3; }
    FILE *out = outpath ? fopen(outpath, "w") : stdout;
    if (!out) { fprintf(stderr, "打开输出失败\n"); return 2; }
    fprintf(out, "{\"model\":\"%s\",\"n\":%d", model->dataset, n);
    fprintf(out, ",\"top1\":\"%s\",\"top2\":\"%s\",\"top1_index\":%d,\"top2_index\":%d",
            res.top1, res.top2, res.top1_index, res.top2_index);
    fprintf(out, ",\"confidence\":"); print_num(out, (double)res.confidence);
    fprintf(out, ",\"score\":"); print_num(out, (double)res.score);
    fprintf(out, ",\"threshold\":"); print_num(out, (double)res.threshold);
    fprintf(out, ",\"base_accepted\":%s", res.base_accepted ? "true" : "false");
    fprintf(out, ",\"accepted\":%s", res.accepted ? "true" : "false");
    if (res.accepted) fprintf(out, ",\"decision\":\"ACCEPT:%s\"", res.top1);
    else fprintf(out, ",\"decision\":\"REJECT\"");
    fprintf(out, ",\"guard_enabled\":%s", res.guard_enabled ? "true" : "false");
    fprintf(out, ",\"guard_score\":"); print_num(out, (double)res.guard_score);
    fprintf(out, ",\"guard_threshold\":"); print_num(out, (double)res.guard_threshold);
    fprintf(out, ",\"guard_accepted\":%s", res.guard_accepted ? "true" : "false");
    fprintf(out, ",\"guard_pred\":\"%s\"", res.guard_top1);
    fprintf(out, ",\"d2_min\":"); print_num(out, (double)res.d2_min);
    fprintf(out, ",\"d2_topk_mean\":"); print_num(out, (double)res.d2_topk_mean);
    fprintf(out, ",\"cpu_ms\":"); print_num(out, cpu_ms);
    fprintf(out, ",\"features\":{");
    for (int k = 0; k < NILM_FEATURES; k++) {
        fprintf(out, "%s\"%s\":", k ? "," : "", nilm_compact_feature_names[k]);
        print_num(out, (double)feat[k]);
    }
    fprintf(out, "},\"selected_features\":{");
    for (int d = 0; d < model->dim; d++) {
        int idx = (int)model->selected_indices[d];
        fprintf(out, "%s\"%s\":", d ? "," : "", nilm_compact_feature_names[idx]);
        print_num(out, (double)feat[idx]);
    }
    fprintf(out, "},\"probs\":{");
    for (int c = 0; c < res.n_classes; c++) {
        fprintf(out, "%s\"%s\":", c ? "," : "", model->classes[c]);
        print_num(out, (double)res.probs[c]);
    }
    fprintf(out, "}}\n");
    if (outpath) fclose(out);
    return 0;
}

/* ============================================================ predict-features (21 维紧凑 CSV) */

static int cmd_predict_features(int argc, char **argv, int start) {
    const char *csvpath = NULL, *outpath = NULL, *model_name = "multiload";
    for (int i = start; i < argc; i++) {
        if (strcmp(argv[i], "--features") == 0 && i + 1 < argc) csvpath = argv[++i];
        else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_name = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) outpath = argv[++i];
    }
    if (!csvpath || !outpath) { fprintf(stderr, "predict-features 需要 --features --out\n"); return 2; }
    const nilm_model_t *model = nilm_model_by_name(model_name);
    if (!model) { fprintf(stderr, "未知模型: %s\n", model_name); return 2; }
    FILE *f = fopen(csvpath, "r");
    FILE *out = fopen(outpath, "w");
    if (!f || !out) { fprintf(stderr, "打开 CSV 失败\n"); if (f) fclose(f); if (out) fclose(out); return 2; }
    static char line[8192];
    fprintf(out, "sample_id,true_class,pred,top2,confidence,score,threshold,accepted,decision,correct,base_accepted,guard_score,guard_threshold,guard_accepted\n");
    int n_rows = 0;
    while (fgets(line, sizeof(line), f)) {
        size_t len = strlen(line);
        while (len > 0 && (line[len - 1] == '\n' || line[len - 1] == '\r')) line[--len] = '\0';
        if (len == 0) continue;
        if (strstr(line, "sample_id") != NULL) continue;
        char *fields[40];
        int nf = 0;
        char *p = line;
        fields[nf++] = p;
        for (; *p && nf < 40; p++) {
            if (*p == ',') { *p = '\0'; fields[nf++] = p + 1; }
        }
        if (nf < 2 + NILM_FEATURES) continue;
        float feat[NILM_FEATURES];
        int ok = 1;
        for (int k = 0; k < NILM_FEATURES; k++) {
            char *endp = NULL;
            feat[k] = strtof(fields[2 + k], &endp);
            if (endp == fields[2 + k]) { ok = 0; break; }
        }
        if (!ok) continue;
        nilm_knn_result_t r;
        if (nilm_knn_predict_guarded(model, feat, &r) != 0) continue;
        int correct = (strcmp(r.top1, fields[1]) == 0) ? 1 : 0;
        fprintf(out, "%s,%s,%s,%s,%.9g,%.9g,%.9g,%d,%s,%d,%d,%.9g,%.9g,%d\n",
                fields[0], fields[1], r.top1, r.top2, (double)r.confidence, (double)r.score,
                (double)r.threshold, r.accepted, r.accepted ? "ACCEPT" : "REJECT", correct,
                r.base_accepted, (double)r.guard_score, (double)r.guard_threshold, r.guard_accepted);
        n_rows++;
    }
    fclose(f); fclose(out);
    printf("predict-features model=%s n=%d out=%s\n", model->dataset, n_rows, outpath);
    return 0;
}

/* ============================================================ events */

static int load_power_csv(const char *path, int16_t *dst, int maxn, double *t0_out, int *n_out) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    char line[512];
    int n = 0, got_t0 = 0;
    double t0 = 0.0;
    while (fgets(line, sizeof(line), f)) {
        char *s = line;
        while (*s == ' ' || *s == '\t') s++;
        if (*s == '\0' || *s == '\n' || *s == '\r' || *s == '#') continue;
        char *e1 = NULL;
        double tv = strtod(s, &e1);
        if (e1 == s) continue; /* 表头 */
        while (*e1 == ' ' || *e1 == '\t' || *e1 == ',' || *e1 == ';') e1++;
        char *e2 = NULL;
        double pv = strtod(e1, &e2);
        if (e2 == e1) continue;
        if (!got_t0) { t0 = tv; got_t0 = 1; }
        if (n >= maxn) break;
        dst[n++] = quantize_clip(pv, (double)NILM_P_SCALE);
    }
    fclose(f);
    *t0_out = t0;
    *n_out = n;
    return 0;
}

static int load_event_csvs(const char *s1, const char *s5, double *t0_1, double *t0_5, int *n1, int *n5) {
    if (load_power_csv(s1, g_nilm_ctx.io.pwr.p1, NILM_MAX_N1HZ, t0_1, n1) != 0) return -1;
    if (load_power_csv(s5, g_nilm_ctx.io.pwr.p5, NILM_MAX_N5HZ, t0_5, n5) != 0) return -1;
    if (*n1 <= 0 || *n5 <= 0) return -1;
    g_nilm_ctx.n1 = *n1;
    g_nilm_ctx.n5 = *n5;
    g_nilm_ctx.t0 = *t0_1;
    g_nilm_ctx.t5_0 = *t0_5;
    return 0;
}

static int mode_from_name(const char *name) {
    if (!name) return -1;
    if (strcmp(name, "ms") == 0) return NILM_EVT_MS;
    if (strcmp(name, "cusum") == 0) return NILM_EVT_CUSUM;
    if (strcmp(name, "transient") == 0) return NILM_EVT_TRANSIENT;
    if (strcmp(name, "vote2") == 0) return NILM_EVT_VOTE2;
    if (strcmp(name, "vote3") == 0) return NILM_EVT_VOTE3;
    return -1;
}

static int cmd_events(int argc, char **argv, int start) {
    const char *s1 = NULL, *s5 = NULL, *mode_name = "vote3", *outpath = NULL;
    for (int i = start; i < argc; i++) {
        if (strcmp(argv[i], "--series1hz") == 0 && i + 1 < argc) s1 = argv[++i];
        else if (strcmp(argv[i], "--series5hz") == 0 && i + 1 < argc) s5 = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode_name = argv[++i];
        else if (strcmp(argv[i], "--out") == 0 && i + 1 < argc) outpath = argv[++i];
    }
    if (!s1 || !s5 || !outpath) { fprintf(stderr, "events 需要 --series1hz --series5hz --out\n"); return 2; }
    int mode = mode_from_name(mode_name);
    if (mode < 0) { fprintf(stderr, "未知 mode: %s\n", mode_name); return 2; }
    double t0 = 0.0, t5_0 = 0.0;
    int n1 = 0, n5 = 0;
    if (load_event_csvs(s1, s5, &t0, &t5_0, &n1, &n5) != 0) {
        fprintf(stderr, "读取序列 CSV 失败\n"); return 2;
    }
    int ne = nilm_events_detect(mode, t0, t5_0, n1, n5,
                                g_nilm_ctx.io.pwr.p1, NILM_P_SCALE, NILM_DT1,
                                g_nilm_ctx.io.pwr.p5, NILM_P_SCALE, NILM_DT5,
                                g_cli_evt, CLI_EVT_MAX);
    if (ne < 0) { fprintf(stderr, "事件检测失败 rc=%d\n", ne); return 3; }
    FILE *out = fopen(outpath, "w");
    if (!out) { fprintf(stderr, "打开输出失败\n"); return 2; }
    fprintf(out, "idx,detector,t,dp\n");
    for (int k = 0; k < ne; k++) {
        fprintf(out, "%d,%s,%.17g,%.9g\n", k, mode_name, g_cli_evt[k].t, (double)g_cli_evt[k].dp);
    }
    fclose(out);
    printf("events mode=%s n=%d overflow=0x%x out=%s\n", mode_name, ne,
           nilm_ctx_overflow(), outpath);
    return 0;
}

/* ============================================================ benchmarks */

static int cmd_bench_steady(int argc, char **argv, int start) {
    const char *vpath = NULL, *ipath = NULL, *model_name = "multiload";
    int iters = 2000, nreq = -1;
    for (int i = start; i < argc; i++) {
        if (strcmp(argv[i], "--vbin") == 0 && i + 1 < argc) vpath = argv[++i];
        else if (strcmp(argv[i], "--ibin") == 0 && i + 1 < argc) ipath = argv[++i];
        else if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_name = argv[++i];
        else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = atoi(argv[++i]);
        else if (strcmp(argv[i], "--n") == 0 && i + 1 < argc) nreq = atoi(argv[++i]);
    }
    if (!vpath || !ipath || iters <= 0) { fprintf(stderr, "bench-steady 参数错误\n"); return 2; }
    const nilm_model_t *model = nilm_model_by_name(model_name);
    if (!model) { fprintf(stderr, "未知模型: %s\n", model_name); return 2; }
    int n = 0;
    if (load_raw_bin(vpath, ipath, nreq, &n) != 0) { fprintf(stderr, "读取二进制失败\n"); return 2; }
    nilm_knn_result_t res;
    double acc = 0.0;
    double t0 = now_cpu_ms();
    for (int it = 0; it < iters; it++) {
        if (nilm_analyze_steady_ctx(model, n, NILM_V_SCALE, NILM_I_SCALE, &res) != 0) return 3;
        acc += (double)res.score;
    }
    double total = now_cpu_ms() - t0;
    double avg_us = total * 1000.0 / (double)iters;
    printf("{\"model\":\"%s\",\"n\":%d,\"iters\":%d,\"total_cpu_ms\":%.6f,\"avg_us\":%.6f,"
           "\"top1\":\"%s\",\"score\":%.9g,\"acc\":%.9g}\n",
           model->dataset, n, iters, total, avg_us, res.top1, (double)res.score, acc);
    return 0;
}

static int cmd_bench_events(int argc, char **argv, int start) {
    const char *s1 = NULL, *s5 = NULL, *mode_name = "vote3";
    int iters = 20;
    for (int i = start; i < argc; i++) {
        if (strcmp(argv[i], "--series1hz") == 0 && i + 1 < argc) s1 = argv[++i];
        else if (strcmp(argv[i], "--series5hz") == 0 && i + 1 < argc) s5 = argv[++i];
        else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode_name = argv[++i];
        else if (strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = atoi(argv[++i]);
    }
    int mode = mode_from_name(mode_name);
    if (!s1 || !s5 || iters <= 0 || mode < 0) { fprintf(stderr, "bench-events 参数错误\n"); return 2; }
    double t0 = 0.0, t5_0 = 0.0;
    int n1 = 0, n5 = 0;
    if (load_event_csvs(s1, s5, &t0, &t5_0, &n1, &n5) != 0) return 2;
    int ne = 0;
    double c0 = now_cpu_ms();
    for (int it = 0; it < iters; it++) {
        ne = nilm_events_detect(mode, t0, t5_0, n1, n5,
                                g_nilm_ctx.io.pwr.p1, NILM_P_SCALE, NILM_DT1,
                                g_nilm_ctx.io.pwr.p5, NILM_P_SCALE, NILM_DT5,
                                g_cli_evt, CLI_EVT_MAX);
        if (ne < 0) return 3;
    }
    double total = now_cpu_ms() - c0;
    printf("{\"mode\":\"%s\",\"n1\":%d,\"n5\":%d,\"iters\":%d,\"n_events\":%d,"
           "\"total_cpu_ms\":%.6f,\"avg_ms\":%.6f,\"overflow\":%u}\n",
           mode_name, n1, n5, iters, ne, total, total / (double)iters, nilm_ctx_overflow());
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "用法: %s <version|footprint|features|analyze|predict-features|events|bench-steady|bench-events> ...\n", argv[0]);
        return 1;
    }
    if (strcmp(argv[1], "version") == 0) return cmd_version();
    if (strcmp(argv[1], "footprint") == 0) return cmd_footprint();
    if (strcmp(argv[1], "features") == 0) return cmd_features(argc, argv, 2);
    if (strcmp(argv[1], "analyze") == 0) return cmd_analyze(argc, argv, 2);
    if (strcmp(argv[1], "predict-features") == 0) return cmd_predict_features(argc, argv, 2);
    if (strcmp(argv[1], "events") == 0) return cmd_events(argc, argv, 2);
    if (strcmp(argv[1], "bench-steady") == 0) return cmd_bench_steady(argc, argv, 2);
    if (strcmp(argv[1], "bench-events") == 0) return cmd_bench_events(argc, argv, 2);
    fprintf(stderr, "未知命令: %s\n", argv[1]);
    return 1;
}
