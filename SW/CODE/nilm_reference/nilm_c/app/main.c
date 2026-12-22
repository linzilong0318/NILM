#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#include "nilm.h"
#include "nilm_templates.h"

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

static void print_event(const nilm_event_t *e)
{
    printf("  t=%.3f s  %-3s  dP=%+9.2f eqW  %-24s  (dist=%.3f)\n",
           (double)e->ts_ms / 1000.0,
           e->event_type == NILM_EVENT_ON ? "ON" : "OFF",
           e->delta_p, e->label, e->distance);
}

int main(int argc, char **argv)
{
    const char *path = NULL;
    uint32_t frame = 720;          /* 默认一帧 = 720 点 (0.1 s) */
    FILE *fp;
    bin_header_t hdr;
    int64_t *ts = NULL;
    int32_t *ub = NULL;
    int32_t *ib = NULL;
    float *v = NULL, *i = NULL;
    uint64_t pos;
    int total = 0, n_on = 0, n_off = 0, n_unknown = 0;
    int label_cnt[NILM_NUM_LABELS];
    int k;

#ifdef _WIN32
    SetConsoleOutputCP(65001);     /* 控制台按 UTF-8 输出中文标签 */
#endif

    for (k = 1; k < argc; ++k) {
        if (strcmp(argv[k], "--frame") == 0 && k + 1 < argc) {
            frame = (uint32_t)atoi(argv[++k]);
            if (frame < 1) frame = 1;
            if (frame > 7200) frame = 7200;
        } else if (!path) {
            path = argv[k];
        }
    }
    if (!path) {
        fprintf(stderr, "用法: %s <数据.bin> [--frame N]\n", argv[0]);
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
    printf("样本: %llu (%.1f s), 采样率 %u Hz, 标签 %d 类\n",
           (unsigned long long)hdr.n_samples,
           (double)hdr.n_samples / NILM_FS, hdr.fs, NILM_NUM_LABELS);
    printf("帧长: %u 点 (%.2f s), 流式事件输出:\n",
           frame, (double)frame / NILM_FS);

    nilm_init(&g_ctx);
    memset(label_cnt, 0, sizeof(label_cnt));

    for (pos = 0; pos < hdr.n_samples; ) {
        uint32_t len = (uint32_t)(hdr.n_samples - pos);
        nilm_event_t evs[16];
        int ne, j;

        if (len > frame) len = frame;
        for (k = 0; k < (int)len; ++k) {
            v[k] = (float)ub[pos + (uint64_t)k];
            i[k] = (float)ib[pos + (uint64_t)k];
        }

        ne = nilm_push(&g_ctx, v, i, len, (uint64_t)ts[pos], evs, 16);
        for (j = 0; j < ne; ++j) {
            print_event(&evs[j]);
            total++;
            if (evs[j].event_type == NILM_EVENT_ON) n_on++; else n_off++;
            if (evs[j].label_id < 0) n_unknown++;
            else label_cnt[evs[j].label_id]++;
        }
        pos += len;
    }

    /* 尾部事件 */
    {
        nilm_event_t evs[16];
        int ne = nilm_flush(&g_ctx, evs, 16);
        for (k = 0; k < ne; ++k) {
            print_event(&evs[k]);
            total++;
            if (evs[k].event_type == NILM_EVENT_ON) n_on++; else n_off++;
            if (evs[k].label_id < 0) n_unknown++;
            else label_cnt[evs[k].label_id]++;
        }
    }

    printf("\n汇总: %d 个事件 (ON %d / OFF %d), 未知 %d\n",
           total, n_on, n_off, n_unknown);
    for (k = 0; k < NILM_NUM_LABELS; ++k) {
        if (label_cnt[k] > 0) {
            printf("  %-24s %d\n", nilm_label_names[k], label_cnt[k]);
        }
    }

    free(ts);
    free(ub);
    free(ib);
    free(v);
    free(i);
    return 0;
}
