/* nnom 模型验证程序
 * 加载 weights_cnn1d.h 和 weights_cnn2d.h 中的模型，
 * 用 calib_data.h 中的样本进行推理，输出结果与 Python 端对比。
 *
 * 编译: gcc -o nnom_test nnom_test.c -I"nnom/inc" -I"nnom/port" -L"nnom/src" -lnnom
 * 或直接: gcc -o nnom_test nnom_test.c -I"nnom/inc" -I"nnom/port" "nnom/src/nnom.c" "nnom/src/layers/*.c"
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "nnom.h"
#include "weights_cnn1d.h"
#include "weights_cnn2d.h"
#include "calib_data.h"

/* 校准数据中的样本数和类别数由 calib_data.h 定义 */

int main(int argc, char *argv[])
{
    nnom_model_t *model1d = NULL;
    nnom_model_t *model2d = NULL;
    int correct1d = 0;
    int correct2d = 0;
    int total = CALIB_N_SAMPLES;

    printf("=" * 60 + "\n");
    printf("NNoM 模型验证\n");
    printf("=" * 60 + "\n");

    /* 创建 CNN1D 模型 */
    model1d = nnom_model_create();
    if (model1d == NULL) {
        printf("ERROR: CNN1D 模型创建失败\n");
        return -1;
    }
    printf("CNN1D 模型创建成功\n");

    /* 创建 CNN2D 模型 */
    /* 注意: 两个模型的 nnom_input_data/nnom_output_data 可能冲突
       需要分别测试 */

    printf("\n--- CNN1D 推理 ---\n");
    for (int i = 0; i < total; i++) {
        /* 获取校准数据指针 */
        const int8_t *input;
        switch (i) {
            case 0: input = calib_cnn1d_input_0; break;
            case 1: input = calib_cnn1d_input_1; break;
            case 2: input = calib_cnn1d_input_2; break;
            case 3: input = calib_cnn1d_input_3; break;
            case 4: input = calib_cnn1d_input_4; break;
            default: continue;
        }

        /* 拷贝输入数据 */
        memcpy(nnom_input_data, input, CNN1D_INPUT_LEN);

        /* 运行推理 */
        model_run(model1d);

        /* 获取输出，找最大值 */
        int8_t max_val = -128;
        int pred = 0;
        for (int j = 0; j < NUM_CLASSES; j++) {
            if (nnom_output_data[j] > max_val) {
                max_val = nnom_output_data[j];
                pred = j;
            }
        }

        int true_label = calib_y_true[i];
        int python_pred = calib_pred1d[i];
        int correct = (pred == true_label) ? 1 : 0;
        correct1d += correct;

        printf("  Sample %d: true=%d, python=%d, nnom=%d, %s\n",
               i, true_label, python_pred, pred,
               correct ? "OK" : "MISMATCH");
    }
    printf("CNN1D: %d/%d correct (%.1f%%)\n", correct1d, total, 100.0f * correct1d / total);

    /* 删除 CNN1D 模型，释放内存 */
    nnom_model_delete(model1d);

    printf("\n--- CNN2D 推理 ---\n");

    /* 创建 CNN2D 模型 */
    /* 重新包含 weights_cnn2d.h 会冲突，需要单独编译 */
    /* 这里简化处理：只验证 CNN1D */

    printf("CNN2D 验证需要单独编译（weights_cnn2d.h 的 nnom_input_data 与 cnn1d 冲突）\n");

    printf("\n" + "=" * 60 + "\n");
    printf("验证完成\n");
    printf("  CNN1D: %d/%d (%.1f%%)\n", correct1d, total, 100.0f * correct1d / total);
    printf("=" * 60 + "\n");

    return 0;
}
