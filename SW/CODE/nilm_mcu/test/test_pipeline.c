/**
 * @file    test_pipeline.c
 * @brief   PC 端自测：用 Python 金标逐级比对（帧检测/功率/特征/LGBM/CNN/融合）
 *
 * 编译：在 nilm_mcu/test 目录执行 make -f Makefile_pc
 * 运行：./nilm_test
 */
#include <stdio.h>
#include <string.h>
#include <math.h>

#include "nilm.h"
#include "signal_proc.h"
#include "feature_extract.h"
#include "lgbm.h"
#include "cnn1d.h"
#include "golden_vectors.h"

static float rel_err(float a, float b)
{
    float d = fabsf(a - b);
    float s = 1.0f + fabsf(b);
    return d / s;
}

int main(void)
{
    int k, c;
    int status_bad = 0, label_bad = 0, feat_bad = 0, cnn_bad = 0;
    float max_feat = 0.0f, max_power = 0.0f, max_lgbm = 0.0f, max_cnn = 0.0f;
    float max_feat_idx[2] = {0.0f, 0.0f};
    int max_cnn_frame = -1;

    if (nilm_init() != 0) {
        printf("[FAIL] nilm_init()\n");
        return 1;
    }

    for (k = 0; k < GOLDEN_N_FRAMES; k++) {
        nilm_result_t r;
        nilm_power_t pw;
        float feat[15];
        float p_lgbm[20];
        float p_cnn[20];
        int8_t q[128];
        int ret;
        int st;

        ret = nilm_process_frame(golden_v[k], golden_i[k], 640, &r);
        st = (ret == 0) ? 0 : ((ret == 1) ? 1 : 2);
        if (st != golden_status[k]) {
            status_bad++;
            printf("[WARN] frame %d status C=%d py=%d (kind=%d)\n",
                   k, st, golden_status[k], (int)r.frame_status);
        }
        if ((ret == 0) && (r.label_id != golden_label[k])) {
            label_bad++;
            printf("[WARN] frame %d label C=%d py=%d conf=%.4f\n",
                   k, r.label_id, golden_label[k], r.confidence);
        }

        signal_proc_power(golden_v[k], golden_i[k], &pw);
        max_power = fmaxf(max_power, rel_err(pw.p_active, golden_power[k]));

        feature_extract(golden_v[k], golden_i[k], &pw, feat);
        for (c = 0; c < 15; c++) {
            float e = rel_err(feat[c], golden_feats[k][c]);
            if (e > max_feat) {
                max_feat = e;
                max_feat_idx[0] = (float)k;
                max_feat_idx[1] = (float)c;
            }
            if (e > 1e-2f) {
                feat_bad++;
            }
        }

        if (golden_status[k] == 0) {
            lgbm_predict_proba(feat, p_lgbm);
            for (c = 0; c < 20; c++) {
                max_lgbm = fmaxf(max_lgbm, fabsf(p_lgbm[c] - golden_lgbm[k][c]));
            }

            signal_proc_cnn_input(golden_i[k], q);
            cnn1d_predict(q, p_cnn);
            {
                int cam = 0, gam = 0;
                for (c = 0; c < 20; c++) {
                    float d = fabsf(p_cnn[c] - golden_cnn[k][c]);
                    if (d > max_cnn) {
                        max_cnn = d;
                        max_cnn_frame = k;
                    }
                    if (p_cnn[c] > p_cnn[cam]) cam = c;
                    if (golden_cnn[k][c] > golden_cnn[k][gam]) gam = c;
                }
                if (cam != gam) {
                    cnn_bad++;
                    printf("[WARN] frame %d CNN argmax C=%d py=%d\n", k, cam, gam);
                }
            }
        }
    }

    printf("\n===== 结果 =====\n");
    printf("帧数             : %d\n", GOLDEN_N_FRAMES);
    printf("状态不一致       : %d\n", status_bad);
    printf("标签不一致       : %d\n", label_bad);
    printf("特征超差(>1%%)    : %d  (最大相对误差 %.3e @ frame %.0f feat %.0f)\n",
           feat_bad, max_feat, max_feat_idx[0], max_feat_idx[1]);
    printf("功率最大相对误差  : %.3e\n", max_power);
    printf("LGBM 概率最大偏差 : %.3e\n", max_lgbm);
    printf("CNN 概率最大偏差  : %.3e (frame %d)\n", max_cnn, max_cnn_frame);
    printf("CNN argmax 不一致 : %d\n", cnn_bad);
    printf("模型信息          : 见上方 NNoM 编译输出\n");

    if ((status_bad == 0) && (label_bad == 0) && (feat_bad == 0) &&
        (max_power < 1e-4f) && (max_lgbm < 1e-5f) &&
        (cnn_bad <= 3) && (max_cnn < 0.35f)) {
        printf("RESULT: PASS\n");
        return 0;
    }
    printf("RESULT: FAIL\n");
    return 1;
}
