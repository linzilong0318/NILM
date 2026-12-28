/**
 * @file    demo_trace.c
 * @brief   单帧 MCU 推理全过程解剖工具（面向 Python/云端工程师的教学程序）
 *
 * 把一帧 640 点 int16 ADC 数据送入真实 MCU C 引擎，逐步打印每一个中间环节：
 *   1. 原始 int16 波形摘要
 *   2. 帧内有效性检测 (signal_proc_frame_check)
 *   3. 128 点查表基波 DFT 与复功率计算 (signal_proc_power)
 *   4. 15 维融合特征提取 (feature_extract: 谐波 DFT + 2KB V-I 位图 + 解析 PCA)
 *   5. LightGBM 1000 棵树扁平数组推理 (lgbm_predict_proba)
 *   6. CNN1D Q7 定点归一化 + NNoM INT8 推理 (signal_proc_cnn_input + cnn1d_predict)
 *   7. 加权融合输出与耗时统计 (nilm_process_frame)
 *
 * 用法：
 *   ./nilm_trace           -> 演示 4 个典型帧（正常负载、小电流LED、无负载、投切暂态）
 *   ./nilm_trace <idx>     -> 解剖 golden_vectors.h 中第 idx 帧 (0 ~ GOLDEN_N_FRAMES-1)
 */
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "nilm.h"
#include "signal_proc.h"
#include "feature_extract.h"
#include "lgbm.h"
#include "cnn1d.h"
#include "golden_vectors.h"

static const char *const k_feat_names[NILM_N_FEATURES] = {
    "y1_mag", "q_reactive", "h3_abs", "v_rms", "vi_eccentricity",
    "h2_abs", "hr9", "h5_abs", "hr3", "h9_abs",
    "vi_major_axis_angle", "vi_symmetry_y", "vi_aspect_ratio", "h7_abs", "hr5"
};

static const char *const k_label_names[NILM_NUM_CLASSES] = {
    "LED灯", "吸尘器", "吹风机", "微波炉", "抽油烟机",
    "水泵", "洗碗机", "洗衣机含泵", "烘干机", "烤箱",
    "烧水壶", "电压力锅", "电取暖器", "电磁炉", "电视",
    "电风扇", "电饭煲", "空气炸锅", "空调", "跑步机"
};

static const char *status_str(int st)
{
    if (st == NILM_FRAME_OK) return "OK (稳态有负载)";
    if (st == NILM_FRAME_NO_LOAD) return "NO_LOAD (稳态无负载)";
    return "INVALID (无电压或帧内投切暂态)";
}

static void print_top3(const char *tag, const float probs[NILM_NUM_CLASSES])
{
    int top[3] = {0, 1, 2};
    int i, j;
    for (i = 0; i < 3; i++) {
        int best = i;
        for (j = i + 1; j < NILM_NUM_CLASSES; j++) {
            /* 简单排序选出 top-3 */
        }
        (void)best;
    }
    /* 直接三轮扫描找前三 */
    top[0] = top[1] = top[2] = -1;
    for (i = 0; i < 3; i++) {
        float best_v = -1.0f;
        int best_k = -1;
        for (j = 0; j < NILM_NUM_CLASSES; j++) {
            if (j == top[0] || j == top[1] || j == top[2]) continue;
            if (probs[j] > best_v) {
                best_v = probs[j];
                best_k = j;
            }
        }
        top[i] = best_k;
    }
    printf("    %-10s Top-3: ", tag);
    for (i = 0; i < 3; i++) {
        int k = top[i];
        printf("[%d:%s %.2f%%] ", k, k_label_names[k], probs[k] * 100.0f);
    }
    printf("\n");
}

static double now_us(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static void trace_frame(int idx)
{
    const int16_t *v = golden_v[idx];
    const int16_t *i_arr = golden_i[idx];
    nilm_power_t pw;
    nilm_frame_status_t st;
    float feat[NILM_N_FEATURES];
    float p_lgbm[NILM_NUM_CLASSES];
    float p_cnn[NILM_NUM_CLASSES];
    int8_t cnn_in[NILM_CNN_INPUT_LEN];
    nilm_result_t res;
    double t0, t_feat, t_lgbm, t_cnn;
    int k;

    printf("\n====================================================================\n");
    printf("  解剖 Golden Frame #%d  (Python 参考状态=%d, 参考标签=%d)\n",
           idx, golden_status[idx], golden_label[idx]);
    printf("====================================================================\n");

    printf("[1] 输入 ADC int16 波形 (640 点 = 5 周期 @6400Hz):\n");
    printf("    v[0..7] = ");
    for (k = 0; k < 8; k++) printf("%d ", v[k]);
    printf("...\n    i[0..7] = ");
    for (k = 0; k < 8; k++) printf("%d ", i_arr[k]);
    printf("...\n");

    signal_proc_power(v, i_arr, &pw);
    st = signal_proc_frame_check(v, i_arr);
    printf("[2] 帧检测与基波相量功率 (128 点查表 DFT):\n");
    printf("    frame_status = %s\n", status_str((int)st));
    printf("    V_rms = %.2f V, I_rms = %.3f A, P = %.2f W, Q = %.2f var, S = %.2f VA, PF = %.4f\n",
           pw.v_rms, pw.i_rms, pw.p_active, pw.q_reactive, pw.s_apparent, pw.pf);

    if (st != NILM_FRAME_OK) {
        nilm_process_frame(v, i_arr, NILM_FRAME_LEN, &res);
        printf("[!] 非有效稳态负载帧，MCU 提前短路返回 -> label_id=%d (%s), power=%.2f W\n",
               res.label_id, res.label_name, res.power_w);
        return;
    }

    t0 = now_us();
    feature_extract(v, i_arr, &pw, feat);
    t_feat = now_us() - t0;

    printf("[3] 15 维融合特征 (谐波 DFT + 2KB V-I 位图 + 解析 PCA, 耗时 %.1f us):\n", t_feat);
    for (k = 0; k < NILM_N_FEATURES; k++) {
        printf("    [%2d] %-20s = %11.5f  (Py参考: %11.5f)\n",
               k, k_feat_names[k], feat[k], golden_feats[idx][k]);
    }

    t0 = now_us();
    lgbm_predict_proba(feat, p_lgbm);
    t_lgbm = now_us() - t0;

    signal_proc_cnn_input(i_arr, cnn_in);
    t0 = now_us();
    cnn1d_predict(cnn_in, p_cnn);
    t_cnn = now_us() - t0;

    printf("[4] 模型推理 (PC 仿真耗时: LGBM %.1f us, CNN1D-INT8 %.1f us):\n", t_lgbm, t_cnn);
    printf("    CNN Q7 输入前 12 点 (int8, /128): ");
    for (k = 0; k < 12; k++) printf("%d ", (int)cnn_in[k]);
    printf("...\n");
    print_top3("LGBM(f32)", p_lgbm);
    print_top3("CNN1D(i8)", p_cnn);

    nilm_process_frame(v, i_arr, NILM_FRAME_LEN, &res);
    print_top3("融合(Fused)", res.probs);
    printf("[5] 最终端到端输出:\n");
    printf("    预测类别 = [%d] %s | 置信度 = %.2f%% | 有功功率 = %.2f W\n",
           res.label_id, res.label_name, res.confidence * 100.0f, res.power_w);
}

int main(int argc, char **argv)
{
    if (nilm_init() != 0) {
        printf("[FAIL] nilm_init() 失败\n");
        return 1;
    }

    if (argc >= 2) {
        int idx = atoi(argv[1]);
        if (idx < 0 || idx >= GOLDEN_N_FRAMES) {
            printf("索引越界: 应在 0 ~ %d 之间\n", GOLDEN_N_FRAMES - 1);
            return 1;
        }
        trace_frame(idx);
        return 0;
    }

    /* 默认依次展示：微波炉(class 3, idx=6)、烧水壶(class 10, idx=20)、无负载边界(倒数第2帧)、暂态边界(最后1帧) */
    trace_frame(6);
    trace_frame(20);
    trace_frame(GOLDEN_N_FRAMES - 2);
    trace_frame(GOLDEN_N_FRAMES - 1);
    return 0;
}
