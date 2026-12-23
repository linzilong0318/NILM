/**
 * @file    feature_extract.c
 * @brief   15 维特征提取，与 Python 参考实现 mcu_feature_ref.py 逐条对应
 */
#include "feature_extract.h"

#include <math.h>
#include <string.h>

/* 复用缓冲：整帧电流浮点副本（2.5KB），谐波与 V-I 特征共用 */
static float s_i_buf[NILM_FRAME_LEN];
/* V-I 占据位图：128 x 128 bit = 2KB，替代 32KB 的计数直方图 */
static uint8_t s_vi_bitmap[NILM_VI_BITMAP_BYTES];

static inline void vi_set(int r, int c)
{
    s_vi_bitmap[r * (NILM_VI_BINS / 8) + (c >> 3)] |= (uint8_t)(1u << (c & 7));
}

static inline int vi_get(int r, int c)
{
    return (s_vi_bitmap[r * (NILM_VI_BINS / 8) + (c >> 3)] >> (c & 7)) & 1;
}

int feature_extract_init(void)
{
    memset(s_vi_bitmap, 0, sizeof(s_vi_bitmap));
    return 0;
}

void feature_extract(const int16_t *v, const int16_t *i,
                     const nilm_power_t *pw,
                     float out[NILM_N_FEATURES])
{
    const float habs_scale = 2.0f / (float)NILM_FRAME_LEN;
    float habs[11];
    float hr[11];
    float i_mean = 0.0f;
    int32_t vmax = 0;
    int32_t imax = 0;
    uint32_t k;
    int h;

    /* ---------- 1. 谐波（去均值后单频点 DFT） ---------- */
    for (k = 0; k < NILM_FRAME_LEN; k++) {
        i_mean += (float)i[k];
    }
    i_mean /= (float)NILM_FRAME_LEN;
    for (k = 0; k < NILM_FRAME_LEN; k++) {
        s_i_buf[k] = (float)i[k] - i_mean;
    }

    habs[0] = 0.0f;
    for (h = 1; h <= 10; h++) {
        float re, im;
        signal_dft_f32(s_i_buf, NILM_FRAME_LEN, (uint32_t)h, &re, &im);
        habs[h] = habs_scale * sqrtf(re * re + im * im);
    }
    if (habs[1] < 1e-12f) {
        habs[1] = 1e-12f;
    }
    for (h = 2; h <= 10; h++) {
        hr[h] = habs[h] / habs[1];
    }

    /* ---------- 2. V-I 轨迹（位图 + PCA） ---------- */
    for (k = 0; k < NILM_FRAME_LEN; k++) {
        int32_t av = (int32_t)v[k];
        int32_t ai = (int32_t)i[k];
        if (av < 0) av = -av;
        if (ai < 0) ai = -ai;
        if (av > vmax) vmax = av;
        if (ai > imax) imax = ai;
    }
    if (vmax == 0) vmax = 1;
    if (imax == 0) imax = 1;

    memset(s_vi_bitmap, 0, sizeof(s_vi_bitmap));

    {
        const double half_bins = (double)NILM_VI_BINS * 0.5;   /* 64 */
        const double dvmax = (double)vmax;
        const double dimax = (double)imax;
        int32_t area = 0;
        int rmin = NILM_VI_BINS - 1, rmax = 0;
        int cmin = NILM_VI_BINS - 1, cmax = 0;

        for (k = 0; k < NILM_FRAME_LEN; k++) {
            /* 与 Python 完全一致：bin = floor((x/xmax + 1) * 64)，双精度计算 */
            int r = (int)floor(((double)v[k] / dvmax + 1.0) * half_bins);
            int c = (int)floor(((double)i[k] / dimax + 1.0) * half_bins);
            if (r < 0) r = 0;
            if (r >= NILM_VI_BINS) r = NILM_VI_BINS - 1;
            if (c < 0) c = 0;
            if (c >= NILM_VI_BINS) c = NILM_VI_BINS - 1;

            if (!vi_get(r, c)) {
                vi_set(r, c);
                area++;
            }
            if (r < rmin) rmin = r;
            if (r > rmax) rmax = r;
            if (c < cmin) cmin = c;
            if (c > cmax) cmax = c;
        }

        {
            int32_t sym = 0;
            int r, c;
            float width, height, aspect, sym_y;
            float v1_abs = sqrtf(pw->v1_r * pw->v1_r + pw->v1_i * pw->v1_i);
            float i1_abs = sqrtf(pw->i1_r * pw->i1_r + pw->i1_i * pw->i1_i);
            float y1_mag = (v1_abs > 1e-10f) ? (i1_abs / v1_abs) : 0.0f;

            for (r = 0; r < NILM_VI_BINS; r++) {
                for (c = 0; c < NILM_VI_BINS; c++) {
                    if (!vi_get(r, c)) {
                        continue;
                    }
                    if (vi_get(NILM_VI_BINS - 1 - r, c)) {
                        sym++;
                    }
                }
            }

            width = (float)(rmax - rmin + 1) / (float)NILM_VI_BINS;
            height = (float)(cmax - cmin + 1) / (float)NILM_VI_BINS;
            aspect = (height > 1e-12f) ? (width / height) : 0.0f;
            sym_y = (area > 0) ? ((float)sym / (float)area) : 0.0f;

            /* PCA：对归一化后的 640 个点求方差/协方差 */
            {
                const float vs = 1.0f / (float)vmax;
                const float is = 1.0f / (float)imax;
                float sumv = 0.0f, sumi = 0.0f;
                float mv, mi, svv = 0.0f, sii = 0.0f, svi = 0.0f;
                float var_v, var_i, cov, r2, lam1, lam2, ecc, angle;

                for (k = 0; k < NILM_FRAME_LEN; k++) {
                    sumv += (float)v[k] * vs;
                    sumi += (float)i[k] * is;
                }
                mv = sumv / (float)NILM_FRAME_LEN;
                mi = sumi / (float)NILM_FRAME_LEN;

                for (k = 0; k < NILM_FRAME_LEN; k++) {
                    float dv = (float)v[k] * vs - mv;
                    float di = (float)i[k] * is - mi;
                    svv += dv * dv;
                    sii += di * di;
                    svi += dv * di;
                }
                var_v = svv / (float)(NILM_FRAME_LEN - 1);
                var_i = sii / (float)(NILM_FRAME_LEN - 1);
                cov = svi / (float)(NILM_FRAME_LEN - 1);

                r2 = sqrtf(0.25f * (var_v - var_i) * (var_v - var_i) + cov * cov);
                lam1 = 0.5f * (var_v + var_i) + r2;
                lam2 = 0.5f * (var_v + var_i) - r2;
                ecc = (lam1 > 1e-12f) ? sqrtf(fmaxf(0.0f, 1.0f - lam2 / lam1)) : 0.0f;
                angle = 0.5f * atan2f(2.0f * cov, var_v - var_i);

                /* ---------- 3. 按训练顺序组装 ---------- */
                out[NILM_F_Y1_MAG] = y1_mag;
                out[NILM_F_Q_REACTIVE] = pw->q_reactive;
                out[NILM_F_H3_ABS] = habs[3];
                out[NILM_F_V_RMS] = pw->v_rms;
                out[NILM_F_VI_ECC] = ecc;
                out[NILM_F_H2_ABS] = habs[2];
                out[NILM_F_HR9] = hr[9];
                out[NILM_F_H5_ABS] = habs[5];
                out[NILM_F_HR3] = hr[3];
                out[NILM_F_H9_ABS] = habs[9];
                out[NILM_F_VI_ANGLE] = angle;
                out[NILM_F_VI_SYM_Y] = sym_y;
                out[NILM_F_VI_ASPECT] = aspect;
                out[NILM_F_H7_ABS] = habs[7];
                out[NILM_F_HR5] = hr[5];
            }
        }
    }
}
