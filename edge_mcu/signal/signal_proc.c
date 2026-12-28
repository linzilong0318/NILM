/**
 * @file    signal_proc.c
 * @brief   信号处理实现（5 周期 / 640 点）
 */
#include "signal_proc.h"

#include <math.h>
#include <string.h>

#define PI_D 3.14159265358979323846

/* 128 点正/余弦表：exp(-j*2*pi*n/128)，仅 1KB RAM，初始化时生成 */
static float s_cos[NILM_PERIOD];
static float s_sin[NILM_PERIOD];

int signal_proc_init(void)
{
    uint32_t k;
    for (k = 0; k < NILM_PERIOD; k++) {
        double a = 2.0 * PI_D * (double)k / (double)NILM_PERIOD;
        s_cos[k] = (float)cos(a);
        s_sin[k] = (float)(-sin(a));
    }
    return 0;
}

void signal_dft_f32(const float *x, uint32_t n, uint32_t h, float *re, float *im)
{
    uint32_t k;
    float sr = 0.0f;
    float si = 0.0f;
    for (k = 0; k < n; k++) {
        uint32_t idx = (h * k) & (NILM_PERIOD - 1u);
        sr += x[k] * s_cos[idx];
        si += x[k] * s_sin[idx];
    }
    *re = sr;
    *im = si;
}

void signal_dft_i16(const int16_t *x, uint32_t n, uint32_t h, float *re, float *im)
{
    uint32_t k;
    float sr = 0.0f;
    float si = 0.0f;
    for (k = 0; k < n; k++) {
        uint32_t idx = (h * k) & (NILM_PERIOD - 1u);
        float xf = (float)x[k];
        sr += xf * s_cos[idx];
        si += xf * s_sin[idx];
    }
    *re = sr;
    *im = si;
}

void signal_proc_power(const int16_t *v, const int16_t *i, nilm_power_t *out)
{
    const float scale = 2.0f / (float)NILM_FRAME_LEN;
    uint32_t k;
    float vr, vi, ir, ii;
    float vv = 0.0f;
    float iv = 0.0f;

    signal_dft_i16(v, NILM_FRAME_LEN, 1u, &vr, &vi);
    signal_dft_i16(i, NILM_FRAME_LEN, 1u, &ir, &ii);

    out->v1_r = vr * scale;
    out->v1_i = vi * scale;
    out->i1_r = ir * scale;
    out->i1_i = ii * scale;

    /* S = 0.5 * V1 * conj(I1) */
    out->p_active = 0.5f * (out->v1_r * out->i1_r + out->v1_i * out->i1_i);
    out->q_reactive = 0.5f * (out->v1_i * out->i1_r - out->v1_r * out->i1_i);
    out->s_apparent = sqrtf(out->p_active * out->p_active +
                            out->q_reactive * out->q_reactive);
    out->pf = (out->s_apparent > 1e-10f)
                  ? (out->p_active / out->s_apparent)
                  : 0.0f;

    for (k = 0; k < NILM_FRAME_LEN; k++) {
        float vf = (float)v[k];
        float iff = (float)i[k];
        vv += vf * vf;
        iv += iff * iff;
    }
    out->v_rms = sqrtf(vv / (float)NILM_FRAME_LEN);
    out->i_rms = sqrtf(iv / (float)NILM_FRAME_LEN);
}

nilm_frame_status_t signal_proc_frame_check(const int16_t *v, const int16_t *i)
{
    uint32_t k;
    uint32_t c;
    float vv = 0.0f, iv = 0.0f, pv = 0.0f;
    float i_abs = 0.0f, i_sum = 0.0f;
    float i_rms, v_rms, p_mean, i_mean_abs, i_mean, i_std, waveform;
    float cmin = 1e30f, cmax = 0.0f, csum = 0.0f, cmean, dev;

    for (k = 0; k < NILM_FRAME_LEN; k++) {
        float vf = (float)v[k];
        float iff = (float)i[k];
        vv += vf * vf;
        iv += iff * iff;
        pv += vf * iff;
        i_abs += fabsf(iff);
        i_sum += iff;
    }
    v_rms = sqrtf(vv / (float)NILM_FRAME_LEN);
    i_rms = sqrtf(iv / (float)NILM_FRAME_LEN);
    p_mean = pv / (float)NILM_FRAME_LEN;
    i_mean_abs = i_abs / (float)NILM_FRAME_LEN;
    i_mean = i_sum / (float)NILM_FRAME_LEN;
    i_std = sqrtf(fmaxf(iv / (float)NILM_FRAME_LEN - i_mean * i_mean, 0.0f));
    waveform = (i_mean_abs > 1e-8f) ? (i_std / i_mean_abs) : 0.0f;

    if (v_rms < NILM_TH_V_RMS) {
        return NILM_FRAME_INVALID;
    }

    /* 5 个周期各自的 RMS，偏差过大说明帧内有投切 */
    for (c = 0; c < NILM_CYCLES; c++) {
        float s = 0.0f;
        float r;
        for (k = c * NILM_PERIOD; k < (c + 1) * NILM_PERIOD; k++) {
            s += (float)i[k] * (float)i[k];
        }
        r = sqrtf(s / (float)NILM_PERIOD);
        csum += r;
        if (r < cmin) cmin = r;
        if (r > cmax) cmax = r;
    }
    cmean = csum / (float)NILM_CYCLES;
    dev = (cmean > 1e-12f) ? ((cmax - cmin) / cmean) : 0.0f;
    if (dev > NILM_TH_CYCLE_DEV) {
        return NILM_FRAME_INVALID;
    }

    if ((i_rms > NILM_TH_I_RMS) &&
        ((p_mean > NILM_TH_P_ACTIVE) || (waveform > NILM_TH_WAVEFORM))) {
        return NILM_FRAME_OK;
    }
    return NILM_FRAME_NO_LOAD;
}

void signal_proc_cnn_input(const int16_t *i, int8_t out[NILM_CNN_INPUT_LEN])
{
    const uint32_t mid = NILM_FRAME_LEN / 2u;          /* 320 */
    const uint32_t idx = mid - (mid % NILM_PERIOD);    /* 256 */
    uint32_t k;
    float mean = 0.0f;
    float max_abs = 0.0f;

    for (k = 0; k < NILM_PERIOD; k++) {
        mean += (float)i[idx + k];
    }
    mean /= (float)NILM_PERIOD;

    for (k = 0; k < NILM_PERIOD; k++) {
        float w = (float)i[idx + k] - mean;
        float a = fabsf(w);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs < 1e-12f) {
        memset(out, 0, NILM_CNN_INPUT_LEN);
        return;
    }

    for (k = 0; k < NILM_PERIOD; k++) {
        float w = ((float)i[idx + k] - mean) / max_abs;
        long q = lrintf(w * NILM_CNN_QSCALE);
        if (q > 127) q = 127;
        if (q < -128) q = -128;
        out[k] = (int8_t)q;
    }
}
