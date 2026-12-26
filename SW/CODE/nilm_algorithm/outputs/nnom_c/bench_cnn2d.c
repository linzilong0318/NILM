/* CNN2D 推理速度基准测试程序 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "nnom.h"
#include "weights_cnn2d.h"
#include "calib_data.h"

#define N_RUNS 200

int main(int argc, char *argv[])
{
    nnom_model_t *model = NULL;
    const int8_t *inputs[] = {
        calib_cnn2d_input_0, calib_cnn2d_input_1, calib_cnn2d_input_2,
        calib_cnn2d_input_3, calib_cnn2d_input_4
    };

    printf("=== CNN2D NNoM 推理速度基准测试 ===\n");
    printf("运行次数: %d\n\n", N_RUNS);

    model = nnom_model_create();
    if (model == NULL) {
        printf("ERROR: 模型创建失败\n");
        return -1;
    }

    /* dummy run */
    model_run(model);

    /* 计时 */
    clock_t start = clock();
    for (int iter = 0; iter < N_RUNS; iter++) {
        int idx = iter % CALIB_N_SAMPLES;
        memcpy(nnom_input_data, inputs[idx], CNN2D_INPUT_SIZE * CNN2D_INPUT_SIZE);
        model_run(model);
    }
    clock_t end = clock();

    double total_ms = (double)(end - start) * 1000.0 / CLOCKS_PER_SEC;
    double per_run_us = total_ms * 1000.0 / N_RUNS;

    printf("总耗时: %.2f ms (%d 次推理)\n", total_ms, N_RUNS);
    printf("单次推理: %.2f us (%.4f ms)\n", per_run_us, per_run_us / 1000.0);
    printf("吞吐量: %.0f 次/秒\n", 1000000.0 / per_run_us);

    /* 验证正确性 */
    int correct = 0;
    for (int i = 0; i < CALIB_N_SAMPLES; i++) {
        memcpy(nnom_input_data, inputs[i], CNN2D_INPUT_SIZE * CNN2D_INPUT_SIZE);
        model_run(model);
        int8_t max_val = -128;
        int pred = 0;
        for (int j = 0; j < NUM_CLASSES; j++) {
            if (nnom_output_data[j] > max_val) { max_val = nnom_output_data[j]; pred = j; }
        }
        if (pred == calib_y_true[i]) correct++;
    }
    printf("准确率: %d/%d (%.1f%%)\n", correct, CALIB_N_SAMPLES, 100.0f * correct / CALIB_N_SAMPLES);

    model_delete(model);
    return 0;
}
