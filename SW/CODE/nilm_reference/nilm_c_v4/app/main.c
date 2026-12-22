#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "nilm.h"
#include "lgbm_data.h"

#ifdef _WIN32
#include <windows.h>
#endif

/* 与 tools/convert_npz_to_bin.py 约定的文件头 */
typedef struct {
    char     magic[8];
    uint32_t version;
    uint32_t fs;
    uint64_t n_samples;
} bin_header_t;

static nilm_ctx_t g_ctx;   /* 静态分配，模拟嵌入式环境 */
static FILE *g_csv = NULL;

static const char *load_label_name(int id)
{
    return (id >= 0 && id < NILM_NUM_LABELS) ? nilm_label_names[id] : "未知";
}

static void print_result(const nilm_result_t *r, int idx)
{
    uint32_t i;
    printf("  #%04d t=%9.3f s  %-18s conf=%.4f  P=%9.2f eqW(实测总功率)  "
           "active=%u  Pact=%9.2f eqW  Pres=%9.2f eqW\n",
           idx, (double)r->ts_ms / 1000.0,
           r->label_id >= 0 ? r->label : "未知",
           r->confidence, r->power, r->active_count, r->active_power,
           r->residual_power);
    for (i = 0; i < r->load_count; ++i) {
        const nilm_load_result_t *ld = &r->loads[i];
        printf("      - [%2d] %-18s P=%9.2f eqW  on=%llu ms  conf=%.3f%s\n",
               ld->label_id, load_label_name(ld->label_id),
               ld->power, (unsigned long long)ld->on_time_ms,
               ld->confidence, ld->uncertain ? " (uncertain)" : "");
    }
    if (g_csv) {
        if (r->load_count == 0) {
            fprintf(g_csv, "%llu,%d,%s,%.6f,%.6f,%.6f,%.6f,%u,%u,-1,,,,,,\n",
                    (unsigned long long)r->ts_ms,
                    r->label_id, r->label_id >= 0 ? r->label : "",
                    r->confidence, r->power, r->active_power,
                    r->residual_power, r->active_count, r->load_count);
        } else {
            for (i = 0; i < r->load_count; ++i) {
                const nilm_load_result_t *ld = &r->loads[i];
                fprintf(g_csv,
                        "%llu,%d,%s,%.6f,%.6f,%.6f,%.6f,%u,%u,%u,%d,%s,%.6f,%llu,%.6f,%d\n",
                        (unsigned long long)r->ts_ms,
                        r->label_id, r->label_id >= 0 ? r->label : "",
                        r->confidence, r->power, r->active_power,
                        r->residual_power, r->active_count, r->load_count,
                        i, ld->label_id, load_label_name(ld->label_id),
                        ld->power, (unsigned long long)ld->on_time_ms,
                        ld->confidence, (int)ld->uncertain);
            }
        }
    }
}

int main(int argc, char **argv)
{
    const char *path = NULL;
    const char *csv_path = NULL;
    uint32_t frame = 720;          /* 默认一帧 = 720 点 (0.1 s) */
    FILE *fp;
    bin_header_t hdr;
    int64_t *ts = NULL;
    int32_t *ub = NULL;
    int32_t *ib = NULL;
    float *v = NULL, *i = NULL;
    uint64_t pos;
    int total = 0;
    int label_cnt[NILM_NUM_LABELS];
    int k;

#ifdef _WIN32
    SetConsoleOutputCP(65001);
#endif

    for (k = 1; k < argc; ++k) {
        if (strcmp(argv[k], "--frame") == 0 && k + 1 < argc) {
            frame = (uint32_t)atoi(argv[++k]);
            if (frame < 1) frame = 1;
            if (frame > 7200) frame = 7200;
        } else if (strcmp(argv[k], "--csv") == 0 && k + 1 < argc) {
            csv_path = argv[++k];
        } else if (!path) {
            path = argv[k];
        }
    }
    if (!path) {
        fprintf(stderr, "用法: %s <数据.bin> [--frame N] [--csv out.csv]\n", argv[0]);
        return 1;
    }

    fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "无法打开 %s\n", path);
        return 1;
    }
    if (fread(hdr.magic, 1, 8, fp) != 8 ||
        fread(&hdr.version, 4, 1, fp) != 1 ||
        fread(&hdr.fs, 4, 1, fp) != 1 ||
        fread(&hdr.n_samples, 8, 1, fp) != 1) {
        fprintf(stderr, "文件头读取失败\n");
        fclose(fp);
        return 1;
    }
    if (memcmp(hdr.magic, "NILMBIN1", 8) != 0 || hdr.version != 1) {
        fprintf(stderr, "不是 NILMBIN1 格式\n");
        fclose(fp);
        return 1;
    }
    if (hdr.fs != NILM_FS) {
        fprintf(stderr, "采样率不匹配: 文件 %u, 库 %d\n", hdr.fs, NILM_FS);
        fclose(fp);
        return 1;
    }

    ts = (int64_t *)malloc((size_t)hdr.n_samples * sizeof(int64_t));
    ub = (int32_t *)malloc((size_t)hdr.n_samples * sizeof(int32_t));
    ib = (int32_t *)malloc((size_t)hdr.n_samples * sizeof(int32_t));
    v = (float *)malloc((size_t)frame * sizeof(float));
    i = (float *)malloc((size_t)frame * sizeof(float));
    if (!ts || !ub || !ib || !v || !i) {
        fprintf(stderr, "内存不足\n");
        fclose(fp);
        return 1;
    }
    if (fread(ts, sizeof(int64_t), (size_t)hdr.n_samples, fp) != hdr.n_samples ||
        fread(ub, sizeof(int32_t), (size_t)hdr.n_samples, fp) != hdr.n_samples ||
        fread(ib, sizeof(int32_t), (size_t)hdr.n_samples, fp) != hdr.n_samples) {
        fprintf(stderr, "数据读取失败\n");
        fclose(fp);
        return 1;
    }
    fclose(fp);

    printf("文件: %s\n", path);
    printf("样本: %llu (%.1f s), 采样率 %u Hz, 类别 %d 类\n",
           (unsigned long long)hdr.n_samples,
           (double)hdr.n_samples / NILM_FS, hdr.fs, NILM_NUM_LABELS);
    printf("帧长: %u 点 (%.2f s)\n", frame, (double)frame / NILM_FS);

    if (csv_path) {
        g_csv = fopen(csv_path, "w");
        if (!g_csv) {
            fprintf(stderr, "无法写入 CSV: %s\n", csv_path);
            return 1;
        }
        fprintf(g_csv,
                "ts_ms,label_id,label,confidence,power,active_power,"
                "residual_power,active_count,load_count,load_idx,"
                "load_label_id,load_label,load_power,load_on_time_ms,"
                "load_confidence,load_uncertain\n");
    }

    nilm_init(&g_ctx);
    memset(label_cnt, 0, sizeof(label_cnt));

    for (pos = 0; pos < hdr.n_samples; ) {
        uint32_t len = (uint32_t)(hdr.n_samples - pos);
        nilm_result_t res[8];
        int nr, j;

        if (len > frame) len = frame;
        for (k = 0; k < (int)len; ++k) {
            v[k] = (float)ub[pos + (uint64_t)k];
            i[k] = (float)ib[pos + (uint64_t)k];
        }
        nr = nilm_push(&g_ctx, v, i, len, (uint64_t)ts[pos], res, 8);
        for (j = 0; j < nr; ++j) {
            print_result(&res[j], total + 1);
            total++;
            if (res[j].label_id >= 0 && res[j].label_id < NILM_NUM_LABELS) {
                label_cnt[res[j].label_id]++;
            }
        }
        pos += len;
    }

    {
        nilm_result_t res[8];
        int nr = nilm_flush(&g_ctx, res, 8);
        int j;
        for (j = 0; j < nr; ++j) {
            print_result(&res[j], total + 1);
            total++;
            if (res[j].label_id >= 0 && res[j].label_id < NILM_NUM_LABELS) {
                label_cnt[res[j].label_id]++;
            }
        }
    }

    printf("\n汇总: 输出 %d 条连续状态结果\n", total);
    for (k = 0; k < NILM_NUM_LABELS; ++k) {
        if (label_cnt[k] > 0) {
            printf("  %-18s %d\n", nilm_label_names[k], label_cnt[k]);
        }
    }

    if (g_csv) {
        fclose(g_csv);
        g_csv = NULL;
        printf("CSV 已写入: %s\n", csv_path);
    }

    free(ts);
    free(ub);
    free(ib);
    free(v);
    free(i);
    return 0;
}
