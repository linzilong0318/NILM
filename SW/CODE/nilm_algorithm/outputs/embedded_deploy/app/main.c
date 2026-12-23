/*
 * main.c — N32G455 NNoM CNN1D 负荷识别示例
 *
 * 演示如何在 MCU 上加载模型、运行推理、获取分类结果
 */

#include <stdio.h>
#include <string.h>

/* NNoM 头文件 */
#include "nnom.h"

/* 模型权重和结构（自动生成） */
#include "weights_cnn1d.h"

/* 校准数据（用于自检，正式应用中不需要） */
#include "calib_data.h"

/* N32G455 SDK 头文件（按实际工程添加） */
/* #include "n32g45x.h" */

/* ============================================================
 * 1. 静态内存分配（NNOM_USING_STATIC_MEMORY 需要）
 * ============================================================ */

/* CNN1D 模型所需的最大静态内存缓冲区
 * 根据编译时 NNoM 输出的 memory usage 调整大小
 * CNN1D 模型约需要 11KB 运行时内存 */
#define NNOM_STATIC_BUF_SIZE  (15 * 1024)  /* 15KB，留余量 */
static uint8_t nnom_static_buf[NNOM_STATIC_BUF_SIZE] __attribute__((aligned(8)));

/* ============================================================
 * 2. 负载标签表（20 类）
 * ============================================================ */

static const char *load_labels[20] = {
    "LED灯",    "吸尘器",    "吹风机",    "微波炉",    "抽油烟机",
    "水泵",     "洗碗机",    "洗衣机含泵","烘干机",    "烤箱",
    "烧水壶",   "电压力锅",  "电取暖器",  "电磁炉",    "电视",
    "电风扇",   "电饭煲",    "空气炸锅",  "空调",      "跑步机",
};

/* ============================================================
 * 3. 推理接口
 * ============================================================ */

/*
 * 运行一次 CNN1D 推理
 *
 * 参数:
 *   input_waveform  128 点 int8 输入波形 (Q7 格式，即 value * 128)
 *   返回: 负载类别 ID (0-19)，-1 表示错误
 */
int32_t cnn1d_predict(const int8_t input_waveform[128])
{
    int32_t pred = -1;
    int8_t max_val = -128;
    int32_t i;

    /* 拷贝输入数据到模型输入缓冲区 */
    memcpy(nnom_input_data, input_waveform, 128);

    /* 运行推理 */
    model_run(nnom_model);

    /* argmax 找最大概率类别 */
    for (i = 0; i < 20; i++) {
        if (nnom_output_data[i] > max_val) {
            max_val = nnom_output_data[i];
            pred = i;
        }
    }

    return pred;
}

/*
 * 获取各类别概率（softmax 输出，int8 量化值）
 *
 * 参数:
 *   probs  输出数组，长度 20，存放各类型概率量化值
 */
void cnn1d_get_proba(int8_t probs[20])
{
    memcpy(probs, nnom_output_data, 20);
}

/* ============================================================
 * 4. 模型初始化
 * ============================================================ */

/*
 * 初始化 NNoM CNN1D 模型
 * 必须在任何推理调用之前执行
 *
 * 返回: 0 成功, -1 失败
 */
int32_t cnn1d_init(void)
{
    /* 设置静态内存缓冲区（NNOM_USING_STATIC_MEMORY 模式必需） */
    nnom_set_static_buf(nnom_static_buf, NNOM_STATIC_BUF_SIZE);

    /* 创建模型（解析 weights_cnn1d.h 中的模型结构） */
    nnom_model = nnom_model_create();
    if (nnom_model == NULL) {
        printf("ERROR: CNN1D 模型创建失败\r\n");
        return -1;
    }

    /* dummy run（首次推理会初始化各层状态，结果不可用） */
    model_run(nnom_model);

    printf("CNN1D 模型初始化成功\r\n");
    return 0;
}

/* ============================================================
 * 5. 自检：用校准数据验证模型
 * ============================================================ */

int32_t cnn1d_self_test(void)
{
    int32_t correct = 0;
    int32_t total = CALIB_N_SAMPLES;
    int32_t i;

    const int8_t *inputs[] = {
        calib_cnn1d_input_0, calib_cnn1d_input_1,
        calib_cnn1d_input_2, calib_cnn1d_input_3,
        calib_cnn1d_input_4,
    };

    printf("=== CNN1D 自检 ===\r\n");

    for (i = 0; i < total; i++) {
        int32_t pred = cnn1d_predict(inputs[i]);
        int32_t true_label = calib_y_true[i];
        int32_t ok = (pred == true_label);
        correct += ok;

        printf("  Sample %d: true=%d(%s), pred=%d(%s) %s\r\n",
               i, true_label, load_labels[true_label],
               pred, (pred >= 0) ? load_labels[pred] : "ERR",
               ok ? "OK" : "MISMATCH");
    }

    printf("自检结果: %d/%d (%.1f%%)\r\n",
           correct, total, 100.0f * correct / total);

    return (correct == total) ? 0 : -1;
}

/* ============================================================
 * 6. main
 * ============================================================ */

int main(void)
{
    /* N32G455 硬件初始化（时钟、UART、ADC 等） */
    /* N32G45x_Init(); */
    /* UART_Init(115200); */

    printf("\r\n========================================\r\n");
    printf("NILM CNN1D 嵌入式推理引擎\r\n");
    printf("目标: N32G455 Cortex-M4F @ 144MHz\r\n");
    printf("后端: NNoM + CMSIS-NN (int8)\r\n");
    printf("========================================\r\n\r\n");

    /* 初始化模型 */
    if (cnn1d_init() != 0) {
        printf("模型初始化失败，停止\r\n");
        while (1);
    }

    /* 自检（可选） */
    cnn1d_self_test();

    /* 正式推理示例：用校准样本中的第一个 */
    printf("\r\n--- 推理示例 ---\r\n");
    int32_t pred = cnn1d_predict(calib_cnn1d_input_0);
    printf("预测结果: %s (class %d)\r\n",
           (pred >= 0) ? load_labels[pred] : "ERROR", pred);

    /* 实际应用中，此处进入主循环：
     * 1. ADC 采样电流波形
     * 2. 信号预处理（去均值、归一化、Q7 量化）
     * 3. 调用 cnn1d_predict() 推理
     * 4. 根据结果控制负载开关
     */

    printf("\r\n进入主循环...\r\n");
    while (1) {
        /* TODO: 实际信号采集 + 推理 */
    }
}
