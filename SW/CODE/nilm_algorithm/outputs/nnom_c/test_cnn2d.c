/* CNN2D 验证程序
 * 编译: gcc -o test_cnn2d test_cnn2d.c -I"NNOM_ROOT/inc" -I"NNOM_ROOT/port" NNOM_ROOT/src/core/*.c NNOM_ROOT/src/layers/*.c NNOM_ROOT/src/backends/*.c
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nnom.h"
#include "weights_cnn2d.h"
#include "calib_data.h"

int main(int argc, char *argv[])
{
    nnom_model_t *model = NULL;
    int correct = 0;
    int total = CALIB_N_SAMPLES;
    const int8_t *inputs[] = {
        calib_cnn2d_input_0, calib_cnn2d_input_1, calib_cnn2d_input_2,
        calib_cnn2d_input_3, calib_cnn2d_input_4
    };

    printf("=== CNN2D NNoM 验证 ===\n");

    model = nnom_model_create();
    if (model == NULL) {
        printf("ERROR: 模型创建失败\n");
        return -1;
    }

    /* dummy run */
    model_run(model);

    for (int i = 0; i < total; i++) {
        memcpy(nnom_input_data, inputs[i], CNN2D_INPUT_SIZE * CNN2D_INPUT_SIZE);
        model_run(model);

        int8_t max_val = -128;
        int pred = 0;
        for (int j = 0; j < NUM_CLASSES; j++) {
            if (nnom_output_data[j] > max_val) {
                max_val = nnom_output_data[j];
                pred = j;
            }
        }

        int true_label = calib_y_true[i];
        int python_pred = calib_pred2d[i];
        int ok = (pred == true_label);
        correct += ok;

        printf("  Sample %d: true=%d, python=%d, nnom=%d, %s\n",
               i, true_label, python_pred, pred,
               ok ? "OK" : "MISMATCH");
    }

    printf("\nCNN2D: %d/%d correct (%.1f%%)\n", correct, total, 100.0f * correct / total);

    model_delete(model);
    return 0;
}
