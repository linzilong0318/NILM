/**
 * @file    nilm.c
 * @brief   计算流程编排：帧检测 -> 特征 -> CNN 输入 -> LGBM/CNN 融合 -> 输出
 */
#include "nilm.h"
#include "signal_proc.h"
#include "feature_extract.h"
#include "lgbm.h"
#include "cnn1d.h"

#include <string.h>

static const char *const s_label_names[NILM_NUM_CLASSES] = {
    "LED灯", "吸尘器", "吹风机", "微波炉", "抽油烟机",
    "水泵", "洗碗机", "洗衣机含泵", "烘干机", "烤箱",
    "烧水壶", "电压力锅", "电取暖器", "电磁炉", "电视",
    "电风扇", "电饭煲", "空气炸锅", "空调", "跑步机"
};

static int s_ready = 0;

int nilm_init(void)
{
    signal_proc_init();
    feature_extract_init();
    if (cnn1d_init() != 0) {
        s_ready = 0;
        return NILM_RET_MODEL;
    }
    s_ready = 1;
    return NILM_RET_OK;
}

static void set_placeholder(nilm_result_t *result, int id, const char *name,
                            int frame_status, float power)
{
    result->label_id = id;
    result->label_name = name;
    result->confidence = 0.0f;
    result->power_w = power;
    result->frame_status = frame_status;
    memset(result->probs, 0, sizeof(result->probs));
}

int nilm_process_frame(const int16_t *v, const int16_t *i,
                       uint32_t n, nilm_result_t *result)
{
    nilm_power_t pw;
    nilm_frame_status_t status;
    float feat[NILM_N_FEATURES];
    float p_cnn[NILM_NUM_CLASSES];
    int8_t cnn_in[NILM_CNN_INPUT_LEN];
    int best = 0;
    int c;

    if ((v == 0) || (i == 0) || (result == 0) || (n != NILM_FRAME_LEN)) {
        return NILM_RET_PARAM;
    }
    if (!s_ready) {
        return NILM_RET_INIT;
    }

    signal_proc_power(v, i, &pw);
    status = signal_proc_frame_check(v, i);

    if (status == NILM_FRAME_NO_LOAD) {
        set_placeholder(result, -1, "无负载", (int)status, pw.p_active);
        return NILM_RET_NO_LOAD;
    }
    if (status == NILM_FRAME_INVALID) {
        set_placeholder(result, -2, "无效帧", (int)status, pw.p_active);
        return NILM_RET_INVALID;
    }

    feature_extract(v, i, &pw, feat);
    lgbm_predict_proba(feat, result->probs);

    signal_proc_cnn_input(i, cnn_in);
    if (cnn1d_predict(cnn_in, p_cnn) != 0) {
        return NILM_RET_MODEL;
    }

    /* 概率直接在 result->probs 上融合，省去额外中间缓冲 */
    for (c = 0; c < NILM_NUM_CLASSES; c++) {
        result->probs[c] = NILM_W_LGBM * result->probs[c] + NILM_W_CNN * p_cnn[c];
        if (result->probs[c] > result->probs[best]) {
            best = c;
        }
    }

    result->label_id = best;
    result->label_name = s_label_names[best];
    result->confidence = result->probs[best];
    result->power_w = pw.p_active;
    result->frame_status = (int)status;
    return NILM_RET_OK;
}
