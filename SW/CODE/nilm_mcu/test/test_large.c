/**
 * @file    test_large.c
 * @brief   大规模金标批量评估：1000 帧（每类 50 帧），统计 int8 量化后的端到端精度。
 *
 * 用法：在 nilm_mcu/test 目录执行 build_large.bat
 *       依赖 golden_large.bin（由 gen_golden_large_base.py + gen_golden_large_bin.py 生成）
 */
#include <stdio.h>
#include <string.h>
#include <math.h>

#include "nilm.h"
#include "signal_proc.h"
#include "feature_extract.h"
#include "lgbm.h"
#include "cnn1d.h"

#define FRAME_LEN 640
#define N_FEAT    15
#define N_CLS     20

typedef struct {
    int16_t v[FRAME_LEN];
    int16_t i[FRAME_LEN];
    uint8_t true_label;
    uint8_t ref_status;
    uint8_t ref_lgbm_pred;
    uint8_t ref_cnn_pred;
    uint8_t ref_fused_pred;
    uint8_t pad[3];
    float ref_power;
    float ref_feat[N_FEAT];
    float ref_lgbm[N_CLS];
    float ref_cnn[N_CLS];
} golden_rec_t;

static float rel_err(float a, float b)
{
    return fabsf(a - b) / (1.0f + fabsf(b));
}

static int argmax20(const float *p)
{
    int k, best = 0;
    for (k = 1; k < N_CLS; k++) {
        if (p[k] > p[best]) best = k;
    }
    return best;
}

int main(void)
{
    FILE *fp;
    char magic[4];
    uint32_t n = 0, frame_len = 0, n_feat = 0, n_cls = 0;

    int n_ok = 0, n_noload = 0, n_invalid = 0;
    int status_bad = 0;
    int ref_valid = 0;
    int c_ok_on_valid = 0;
    int fused_correct = 0;
    int lgbm_correct = 0, cnn_correct = 0, ref_fused_correct = 0;
    int fused_mismatch_vs_ref = 0;
    int feat_bad = 0;
    float max_feat = 0.0f, max_power = 0.0f, max_lgbm = 0.0f, max_cnn = 0.0f;
    int cls_valid[N_CLS], cls_correct[N_CLS];
    nilm_result_t r;
    golden_rec_t g;
    uint32_t k;

    fp = fopen("golden_large.bin", "rb");
    if (!fp) {
        printf("[FAIL] 找不到 golden_large.bin\n");
        return 1;
    }
    if (fread(magic, 1, 4, fp) != 4 || memcmp(magic, "NLGB", 4) != 0) {
        printf("[FAIL] 文件头非法\n");
        fclose(fp);
        return 1;
    }
    if (fread(&n, 4, 1, fp) != 1 || fread(&frame_len, 4, 1, fp) != 1 ||
        fread(&n_feat, 4, 1, fp) != 1 || fread(&n_cls, 4, 1, fp) != 1) {
        printf("[FAIL] 头部字段读取失败\n");
        fclose(fp);
        return 1;
    }
    if (frame_len != FRAME_LEN || n_feat != N_FEAT || n_cls != N_CLS) {
        printf("[FAIL] 格式不匹配: len=%u feat=%u cls=%u\n", frame_len, n_feat, n_cls);
        fclose(fp);
        return 1;
    }

    if (nilm_init() != 0) {
        printf("[FAIL] nilm_init()\n");
        fclose(fp);
        return 1;
    }
    memset(cls_valid, 0, sizeof(cls_valid));
    memset(cls_correct, 0, sizeof(cls_correct));

    for (k = 0; k < n; k++) {
        nilm_power_t pw;
        float feat[N_FEAT];
        float p_lgbm[N_CLS];
        float p_cnn[N_CLS];
        int8_t q[NILM_CNN_INPUT_LEN];
        int st, ret, pred;

        if (fread(&g, sizeof(g), 1, fp) != 1) {
            printf("[FAIL] 第 %u 帧读取失败\n", k);
            fclose(fp);
            return 1;
        }

        ret = nilm_process_frame(g.v, g.i, FRAME_LEN, &r);
        st = (ret == NILM_RET_OK) ? 0 : ((ret == NILM_RET_NO_LOAD) ? 1 : 2);
        if (st != (int)g.ref_status) {
            status_bad++;
        }
        if (st == 0) n_ok++;
        else if (st == 1) n_noload++;
        else n_invalid++;

        signal_proc_power(g.v, g.i, &pw);
        max_power = fmaxf(max_power, rel_err(pw.p_active, g.ref_power));
        feature_extract(g.v, g.i, &pw, feat);
        for (int c = 0; c < N_FEAT; c++) {
            float e = rel_err(feat[c], g.ref_feat[c]);
            max_feat = fmaxf(max_feat, e);
            if (e > 1e-2f) feat_bad++;
        }

        /* 仅在参考判定为有效帧的样本上统计模型/端到端精度 */
        if (g.ref_status != 0) continue;
        ref_valid++;
        if (g.ref_fused_pred == g.true_label) ref_fused_correct++;

        if (st != 0) continue;   /* C 端拒识：分类失败（同时计入漏检） */
        c_ok_on_valid++;
        cls_valid[g.true_label]++;

        if (r.label_id == (int)g.true_label) {
            fused_correct++;
            cls_correct[g.true_label]++;
        }
        if (r.label_id != (int)g.ref_fused_pred) fused_mismatch_vs_ref++;

        lgbm_predict_proba(feat, p_lgbm);
        for (int c = 0; c < N_CLS; c++) {
            max_lgbm = fmaxf(max_lgbm, fabsf(p_lgbm[c] - g.ref_lgbm[c]));
        }
        if (argmax20(p_lgbm) == (int)g.true_label) lgbm_correct++;

        signal_proc_cnn_input(g.i, q);
        if (cnn1d_predict(q, p_cnn) == 0) {
            for (int c = 0; c < N_CLS; c++) {
                max_cnn = fmaxf(max_cnn, fabsf(p_cnn[c] - g.ref_cnn[c]));
            }
            if (argmax20(p_cnn) == (int)g.true_label) cnn_correct++;
        }
    }
    fclose(fp);

    printf("\n===== 大规模金标评估（%u 帧） =====\n", n);
    printf("C 状态分布             : OK=%d, NO_LOAD=%d, INVALID=%d\n", n_ok, n_noload, n_invalid);
    printf("状态与参考不一致       : %d\n", status_bad);
    printf("参考有效帧             : %d\n", ref_valid);
    printf("有效帧被 C 拒识        : %d\n", ref_valid - c_ok_on_valid);
    printf("--------------------------------------------------\n");
    printf("端到端融合精度(有效帧) : %d/%d = %.2f%%\n",
           fused_correct, c_ok_on_valid,
           c_ok_on_valid ? 100.0f * fused_correct / c_ok_on_valid : 0.0f);
    printf("帧级端到端正确率(含正确拒识) : %d/%u = %.2f%%\n",
           fused_correct + (int)(n - (uint32_t)ref_valid), n,
           100.0f * (fused_correct + (int)(n - (uint32_t)ref_valid)) / (float)n);
    printf("LGBM 单独精度(有效帧)  : %d/%d = %.2f%%\n",
           lgbm_correct, c_ok_on_valid,
           c_ok_on_valid ? 100.0f * lgbm_correct / c_ok_on_valid : 0.0f);
    printf("CNN1D int8 精度(有效帧): %d/%d = %.2f%%\n",
           cnn_correct, c_ok_on_valid,
           c_ok_on_valid ? 100.0f * cnn_correct / c_ok_on_valid : 0.0f);
    printf("融合 float 参考精度    : %d/%d = %.2f%%\n",
           ref_fused_correct, ref_valid,
           ref_valid ? 100.0f * ref_fused_correct / ref_valid : 0.0f);
    printf("量化导致端到端差异     : %d 帧标签变化\n", fused_mismatch_vs_ref);
    printf("--------------------------------------------------\n");
    printf("特征超差(>1%%)          : %d (最大 %.3e)\n", feat_bad, max_feat);
    printf("功率最大相对误差       : %.3e\n", max_power);
    printf("LGBM 概率最大偏差      : %.3e\n", max_lgbm);
    printf("CNN  概率最大偏差      : %.3e\n", max_cnn);

    printf("\n各类精度（有效帧）：\n");
    for (int c = 0; c < N_CLS; c++) {
        printf("  class %2d: %2d/%2d = %6.2f%%\n", c, cls_correct[c], cls_valid[c],
               cls_valid[c] ? 100.0f * cls_correct[c] / cls_valid[c] : 0.0f);
    }

    return 0;
}
