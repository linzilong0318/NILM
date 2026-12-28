/**
 * @file    nilm_config.h
 * @brief   全局编译期配置：采样参数、帧检测门限、融合权重、特征顺序
 */
#ifndef __NILM_CONFIG_H__
#define __NILM_CONFIG_H__

/* ---------------- 信号参数 ---------------- */
#define NILM_FS              6400       /* 采样率 Hz */
#define NILM_F0_HZ           50         /* 工频 Hz */
#define NILM_PERIOD          128        /* 每工频周期采样点数 */
#define NILM_CYCLES          5          /* 一帧包含的周期数 */
#define NILM_FRAME_LEN       (NILM_PERIOD * NILM_CYCLES)   /* 640 点 */

/* ---------------- 模型参数 ---------------- */
#define NILM_NUM_CLASSES     20
#define NILM_N_FEATURES      15

/* ---------------- 帧内检测门限（固件内置） ---------------- */
#define NILM_TH_V_RMS        1.0f       /* V，低于此值认为无电压/无效帧 */
#define NILM_TH_I_RMS        0.1f       /* A，低于此值判无负载 */
#define NILM_TH_P_ACTIVE     5.0f       /* W，有负载判据之一 */
#define NILM_TH_WAVEFORM     1.2f       /* std/mean(|i|)，非线性负载判据 */
#define NILM_TH_CYCLE_DEV    0.25f      /* 周期间 RMS 相对偏差上限，超过判投切暂态 */

/* ---------------- 融合权重 ----------------
 * 原三模型权重 LGBM 0.4 / CNN1D 0.3 / CNN2D 0.3，
 * 去掉 CNN2D 后按比例归一化：0.4/0.7、0.3/0.7
 */
#define NILM_W_LGBM          0.5714286f
#define NILM_W_CNN           0.4285714f

/* ---------------- V-I 轨迹 ---------------- */
#define NILM_VI_BINS         128
#define NILM_VI_BITMAP_BYTES (NILM_VI_BINS * NILM_VI_BINS / 8)   /* 2KB */

/* ---------------- CNN ---------------- */
#define NILM_CNN_INPUT_LEN   128
#define NILM_CNN_QSCALE      128.0f     /* NNoM Q7：输入 = 归一化波形 × 128 */
/* NNoM 运行时内存池：本网络实测占用 14,984B，取 15KB 留少量余量 */
#define NILM_NNOM_BUF_SIZE   (15 * 1024)

/* ---------------- 特征顺序（必须与 LGBM 训练顺序一致） ---------------- */
typedef enum {
    NILM_F_Y1_MAG = 0,
    NILM_F_Q_REACTIVE,
    NILM_F_H3_ABS,
    NILM_F_V_RMS,
    NILM_F_VI_ECC,
    NILM_F_H2_ABS,
    NILM_F_HR9,
    NILM_F_H5_ABS,
    NILM_F_HR3,
    NILM_F_H9_ABS,
    NILM_F_VI_ANGLE,
    NILM_F_VI_SYM_Y,
    NILM_F_VI_ASPECT,
    NILM_F_H7_ABS,
    NILM_F_HR5,
    NILM_F_COUNT
} nilm_feature_index_t;

#endif /* __NILM_CONFIG_H__ */
