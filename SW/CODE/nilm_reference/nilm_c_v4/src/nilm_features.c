#include "nilm_internal.h"

#include <math.h>
#include <string.h>

#define NILM_PI_F    3.14159265358979323846f
#define NILM_TW_RESET  NILM_PERIOD
#define NILM_TW_DFT    16

/* Kahan 补偿求和 */
#define KADD(sum, c, x) do {            \
        float _y = (x) - (c);           \
        float _t = (sum) + _y;          \
        (c) = (_t - (sum)) - _y;        \
        (sum) = _t;                     \
    } while (0)

/* 0.2 s 折内筛选共识特征，顺序与模型 feature_names.txt 一致 */
enum {
    F_H3_ABS = 0,
    F_PHASE3,
    F_VI_MAJOR_AXIS_ANGLE,
    F_PHASE5,
    F_H5_ABS,
    F_Y1_IMAG_NORM,
    F_P_ACTIVE,
    F_V_RMS,
    F_H8_ABS,
    F_HR3,
    F_HR10
};

static inline float seg_at(const nilm_chan_t *b, int idx)
{
    int bi = idx / NILM_BIN;
    int off = idx - bi * NILM_BIN;
    return (float)b[bi].p[off] * b[bi].s;
}

static inline float view_v(const nilm_seg_view_t *vw, int t)
{
    return seg_at(vw->v_post, vw->z_post + t) - vw->mean_v_post - vw->mean_v_ref;
}

static inline float view_i(const nilm_seg_view_t *vw, int t)
{
    float v = seg_at(vw->i_post, vw->z_post + t) - vw->mean_i_post;
    if (vw->n_pre > 0) {
        v -= (seg_at(vw->i_pre, vw->z_pre + t) - vw->mean_i_pre);
    }
    return (float)vw->dir * v - vw->mean_i_diff;
}

static inline float rolled_v(const nilm_seg_view_t *vw, int t, int n, int z,
                             float mean)
{
    int idx = t + z;
    if (idx >= n) idx -= n;
    return view_v(vw, idx) - mean;
}

static inline float rolled_i(const nilm_seg_view_t *vw, int t, int n, int z,
                             float mean)
{
    int idx = t + z;
    if (idx >= n) idx -= n;
    return view_i(vw, idx) - mean;
}

static int next_pow2(int x)
{
    int p = 1;
    while (p < x) p <<= 1;
    return p;
}

static float median_copy(const float *a, int n)
{
    float tmp[64];
    int i, j;
    for (i = 0; i < n; ++i) {
        float v = a[i];
        j = i - 1;
        while (j >= 0 && tmp[j] > v) {
            tmp[j + 1] = tmp[j];
            --j;
        }
        tmp[j + 1] = v;
    }
    if (n & 1) {
        return tmp[n / 2];
    }
    return 0.5f * (tmp[n / 2 - 1] + tmp[n / 2]);
}

static void ensure_finite(float *v)
{
    if (!isfinite(*v)) {
        *v = 0.0f;
    }
}

int nilm_view_init(nilm_seg_view_t *view,
                   const nilm_chan_t *v_pre, const nilm_chan_t *i_pre, int n_pre,
                   const nilm_chan_t *v_post, const nilm_chan_t *i_post, int n_post,
                   int dir)
{
    int t, len;
    float sv = 0.0f, si = 0.0f, sv0 = 0.0f, si0 = 0.0f;
    float mv = 0.0f, mi = 0.0f;
    int zpre = 0, zpost = 0;

    if (!view || !v_post || !i_post || n_post <= 0) return 0;
    memset(view, 0, sizeof(*view));
    view->v_pre = v_pre;
    view->i_pre = i_pre;
    view->n_pre = (v_pre && i_pre) ? n_pre : 0;
    view->v_post = v_post;
    view->i_post = i_post;
    view->n_post = n_post;
    view->dir = dir >= 0 ? 1 : -1;
    view->n_pre_samp = view->n_pre * NILM_BIN;
    view->n_post_samp = n_post * NILM_BIN;
    if (view->n_post_samp < NILM_BIN) return 0;

    for (t = 0; t < view->n_post_samp; ++t) {
        sv += seg_at(v_post, t);
        si += seg_at(i_post, t);
    }
    view->mean_v_post = sv / (float)view->n_post_samp;
    view->mean_i_post = si / (float)view->n_post_samp;
    if (view->n_pre > 0) {
        for (t = 0; t < view->n_pre_samp; ++t) {
            sv0 += seg_at(v_pre, t);
            si0 += seg_at(i_pre, t);
        }
        view->mean_v_pre = sv0 / (float)view->n_pre_samp;
        view->mean_i_pre = si0 / (float)view->n_pre_samp;
    }

    for (t = 1; t < view->n_post_samp; ++t) {
        float a = seg_at(v_post, t - 1) - view->mean_v_post;
        float b = seg_at(v_post, t) - view->mean_v_post;
        if (a <= 0.0f && b > 0.0f) { zpost = t; break; }
    }
    if (view->n_pre > 0) {
        for (t = 1; t < view->n_pre_samp; ++t) {
            float a = seg_at(v_pre, t - 1) - view->mean_v_pre;
            float b = seg_at(v_pre, t) - view->mean_v_pre;
            if (a <= 0.0f && b > 0.0f) { zpre = t; break; }
        }
    }
    view->z_post = zpost;
    view->z_pre = zpre;

    len = view->n_post_samp - zpost;
    if (view->n_pre > 0) {
        int lp = view->n_pre_samp - zpre;
        if (lp < len) len = lp;
    }
    len -= len % NILM_PERIOD;
    if (len < NILM_BIN) return 0;
    view->len = len;

    for (t = 0; t < len; ++t) {
        float vv = seg_at(v_post, zpost + t) - view->mean_v_post;
        float ii = seg_at(i_post, zpost + t) - view->mean_i_post;
        if (view->n_pre > 0) {
            ii -= (seg_at(i_pre, zpre + t) - view->mean_i_pre);
        }
        mv += vv;
        mi += (float)view->dir * ii;
    }
    view->mean_v_ref = mv / (float)len;
    view->mean_i_diff = mi / (float)len;
    return 1;
}

void nilm_features_extract(nilm_ctx_t *ctx, const nilm_seg_view_t *view,
                           float *feats, float *wave144)
{
    const int n = view->len;
    float sum_v = 0.0f, sum_i = 0.0f, mean_v, mean_i;
    float sum_v2 = 0.0f;
    int t, z = 0;
    float i_rms, v_rms;
    float f0_est = NILM_F0;
    float p_active = 0.0f;
    float y1_im = 0.0f, y1_mag = 0.0f;
    float h_abs[11], phase[11];

    (void)ctx;
    memset(feats, 0, sizeof(float) * NILM_NUM_FEATURES);
    memset(h_abs, 0, sizeof(h_abs));
    memset(phase, 0, sizeof(phase));

    /* ── 1. 均值、对齐 ─────────────────────────────────── */
    {
        float cv = 0.0f, ci = 0.0f;
        for (t = 0; t < n; ++t) {
            KADD(sum_v, cv, view_v(view, t));
            KADD(sum_i, ci, view_i(view, t));
        }
    }
    mean_v = sum_v / (float)n;
    mean_i = sum_i / (float)n;
    for (t = 1; t < n; ++t) {
        float a = view_v(view, t - 1) - mean_v;
        float b = view_v(view, t) - mean_v;
        if (a <= 0.0f && b > 0.0f) {
            z = t;
            break;
        }
    }

    {
        float cv2 = 0.0f;
        for (t = 0; t < n; ++t) {
            float vv = rolled_v(view, t, n, z, mean_v);
            KADD(sum_v2, cv2, vv * vv);
        }
    }
    v_rms = sqrtf(sum_v2 / (float)n);

    /* ── 2. 工频估计 (加窗 FFT 谱峰 + 抛物线插值) ──────── */
    {
        int N = next_pow2(n * 8);
        int k_lo, k_hi, nf, j;
        float X[128];
        float fs = (float)NILM_FS;
        float df = fs / (float)N;
        float w_hann = 2.0f * NILM_PI_F / (float)(n - 1);
        float ch = cosf(w_hann), sh = sinf(w_hann);

        k_lo = (int)floorf(48.0f * (float)N / fs);
        while ((float)k_lo * fs / (float)N <= 48.0f) k_lo++;
        k_hi = (int)ceilf(52.0f * (float)N / fs);
        while ((float)k_hi * fs / (float)N >= 52.0f) k_hi--;
        nf = k_hi - k_lo + 3;
        if (nf > 128) nf = 128;

        for (j = 0; j < nf; ++j) {
            int kf = k_lo - 1 + j;
            float w = 2.0f * NILM_PI_F * (float)kf / (float)N;
            float c = cosf(w), s = sinf(w);
            float sr = 0.0f, si = 0.0f;
            float csr = 0.0f, csi = 0.0f;
            int t0;

            for (t0 = 0; t0 < n; t0 += NILM_TW_RESET) {
                int tend = t0 + NILM_TW_RESET;
                float cr, ci, hc, hs;
                long long ph = ((long long)kf * (long long)t0) % (long long)N;
                long long hh = (long long)t0 % (long long)(n - 1);
                if (tend > n) tend = n;
                cr = cosf(2.0f * NILM_PI_F * (float)ph / (float)N);
                ci = sinf(2.0f * NILM_PI_F * (float)ph / (float)N);
                hc = cosf(2.0f * NILM_PI_F * (float)hh / (float)(n - 1));
                hs = sinf(2.0f * NILM_PI_F * (float)hh / (float)(n - 1));
                for (t = t0; t < tend; ++t) {
                    float vv = rolled_v(view, t, n, z, mean_v);
                    float hann = 0.5f - 0.5f * hc;
                    float xv = vv * hann;
                    float ncr, nci, nhc, nhs;
                    KADD(sr, csr, xv * cr);
                    KADD(si, csi, -xv * ci);
                    ncr = cr * c - ci * s;
                    nci = ci * c + cr * s;
                    cr = ncr; ci = nci;
                    nhc = hc * ch - hs * sh;
                    nhs = hs * ch + hc * sh;
                    hc = nhc; hs = nhs;
                }
            }
            X[j] = sqrtf(sr * sr + si * si);
        }
        {
            int best = 1;
            for (j = 1; j < nf - 1; ++j) {
                if (X[j] > X[best]) best = j;
            }
            {
                int kbest = k_lo - 1 + best;
                float y0 = logf(X[best - 1] > 0 ? X[best - 1] : 1e-30f);
                float y1 = logf(X[best] > 0 ? X[best] : 1e-30f);
                float y2 = logf(X[best + 1] > 0 ? X[best + 1] : 1e-30f);
                float denom = y0 - 2.0f * y1 + y2;
                float d = (denom != 0.0f) ? 0.5f * (y0 - y2) / denom : 0.0f;
                f0_est = (float)kbest * df + d * df;
            }
        }
    }

    /* ── 3. 基波功率 / 导纳 ───────────────────────────── */
    {
        int m = n / NILM_BIN;
        float v1re[64], v1im[64], i1re[64], i1im[64];
        float w = 2.0f * NILM_PI_F * f0_est / (float)NILM_FS;
        float cw = cosf(w), sw = sinf(w);
        float two_n = 2.0f / (float)NILM_BIN;
        int f0i = (int)lroundf(f0_est);
        float f0f = f0_est - (float)f0i;
        int b;
        if (m > 64) m = 64;
        for (b = 0; b < m; ++b) {
            float vr = 0.0f, vi = 0.0f, ir = 0.0f, ii = 0.0f;
            float cvr = 0.0f, cvi = 0.0f, cir = 0.0f, cii = 0.0f;
            int base = b * NILM_BIN;
            int t0;
            for (t0 = 0; t0 < NILM_BIN; t0 += NILM_TW_RESET) {
                int tend = t0 + NILM_TW_RESET;
                float cr, ci;
                long long iph = ((long long)f0i * (long long)t0) % (long long)NILM_FS;
                float ang = 2.0f * NILM_PI_F * (float)iph / (float)NILM_FS
                          + 2.0f * NILM_PI_F * f0f * (float)t0 / (float)NILM_FS;
                if (tend > NILM_BIN) tend = NILM_BIN;
                cr = cosf(ang);
                ci = sinf(ang);
                for (t = t0; t < tend; ++t) {
                    int gt = base + t;
                    float vv = rolled_v(view, gt, n, z, mean_v);
                    float iv = rolled_i(view, gt, n, z, mean_i);
                    float ncr, nci;
                    KADD(vr, cvr, vv * cr);
                    KADD(vi, cvi, -vv * ci);
                    KADD(ir, cir, iv * cr);
                    KADD(ii, cii, -iv * ci);
                    ncr = cr * cw - ci * sw;
                    nci = ci * cw + cr * sw;
                    cr = ncr; ci = nci;
                }
            }
            v1re[b] = vr * two_n;
            v1im[b] = vi * two_n;
            i1re[b] = ir * two_n;
            i1im[b] = ii * two_n;
        }
        if (m > 0) {
            float vre = median_copy(v1re, m);
            float vim = median_copy(v1im, m);
            float ire = median_copy(i1re, m);
            float iim = median_copy(i1im, m);
            p_active = 0.5f * (vre * ire + vim * iim);
            {
                float vmag2 = vre * vre + vim * vim;
                if (vmag2 > 1e-20f) {
                    float y1_re = (ire * vre + iim * vim) / vmag2;
                    y1_im = (iim * vre - ire * vim) / vmag2;
                    y1_mag = sqrtf(y1_re * y1_re + y1_im * y1_im);
                }
            }
        }
    }

    /* ── 4. 所需谐波 (1/3/5/8/10 次) ───────────────────── */
    {
        static const int hlist[5] = {1, 3, 5, 8, 10};
        int n_periods = n / NILM_PERIOD;
        int seg_n = n_periods * NILM_PERIOD;
        int Nfft = next_pow2(seg_n);
        int f0_idx = (int)((float)NILM_F0 /
                           ((float)NILM_FS / (float)Nfft) + 0.5f);
        float seg_mean = 0.0f;
        float cseg = 0.0f;
        int hi;
        for (t = 0; t < seg_n; ++t) {
            KADD(seg_mean, cseg, rolled_i(view, t, n, z, mean_i));
        }
        seg_mean /= (float)seg_n;
        for (hi = 0; hi < 5; ++hi) {
            int h = hlist[hi];
            int kf = f0_idx * h;
            float w = 2.0f * NILM_PI_F * (float)kf / (float)Nfft;
            float c = cosf(w), s = sinf(w);
            float sr = 0.0f, si = 0.0f;
            float csr = 0.0f, csi = 0.0f;
            int t0;
            for (t0 = 0; t0 < seg_n; t0 += NILM_TW_DFT) {
                int tend = t0 + NILM_TW_DFT;
                float cr, ci;
                long long ph = ((long long)kf * (long long)t0) % (long long)Nfft;
                if (tend > seg_n) tend = seg_n;
                cr = cosf(2.0f * NILM_PI_F * (float)ph / (float)Nfft);
                ci = sinf(2.0f * NILM_PI_F * (float)ph / (float)Nfft);
                for (t = t0; t < tend; ++t) {
                    float iv = rolled_i(view, t, n, z, mean_i) - seg_mean;
                    float ncr, nci;
                    KADD(sr, csr, iv * cr);
                    KADD(si, csi, -iv * ci);
                    ncr = cr * c - ci * s;
                    nci = ci * c + cr * s;
                    cr = ncr; ci = nci;
                }
            }
            h_abs[h] = sqrtf(sr * sr + si * si) * 2.0f / (float)seg_n;
            phase[h] = atan2f(si, sr);
        }
    }

    /* ── 5. V-I 主轴角 (仅计算所需统计量) ──────────────── */
    {
        float vmax = 0.0f, imax = 0.0f;
        float sum_vn = 0.0f, sum_in = 0.0f;
        float sum_vn2 = 0.0f, sum_in2 = 0.0f, sum_vnin = 0.0f;
        float cvn = 0.0f, cin = 0.0f, cvn2 = 0.0f, cin2 = 0.0f, cvnin = 0.0f;
        float vi_angle = 0.0f;

        for (t = 0; t < n; ++t) {
            float vv = fabsf(rolled_v(view, t, n, z, mean_v));
            float iv = fabsf(rolled_i(view, t, n, z, mean_i));
            if (vv > vmax) vmax = vv;
            if (iv > imax) imax = iv;
        }
        if (vmax < 1e-12f) vmax = 1.0f;
        if (imax < 1e-12f) imax = 1.0f;
        for (t = 0; t < n; ++t) {
            float vn = rolled_v(view, t, n, z, mean_v) / vmax;
            float in = rolled_i(view, t, n, z, mean_i) / imax;
            KADD(sum_vn, cvn, vn);
            KADD(sum_in, cin, in);
            KADD(sum_vn2, cvn2, vn * vn);
            KADD(sum_in2, cin2, in * in);
            KADD(sum_vnin, cvnin, vn * in);
        }
        if (n > 2) {
            float mv = sum_vn / (float)n;
            float mi = sum_in / (float)n;
            float a = (sum_vn2 - (float)n * mv * mv) / (float)(n - 1);
            float c = (sum_in2 - (float)n * mi * mi) / (float)(n - 1);
            float b = (sum_vnin - (float)n * mv * mi) / (float)(n - 1);
            float disc = sqrtf((a - c) * (a - c) + 4.0f * b * b);
            float lam1 = 0.5f * ((a + c) + disc);
            float vx = b, vy = lam1 - a;
            float nrm = sqrtf(vx * vx + vy * vy);
            if (nrm > 1e-15f) {
                vx /= nrm;
                vy /= nrm;
                if (a > c && b > 0.0f) {
                    vx = -vx;
                    vy = -vy;
                }
                vi_angle = atan2f(vy, vx);
            }
        }

        /* ── 6. 按模型顺序组织 11 维特征 ──────────────── */
        {
            float h1c = fabsf(h_abs[1]);
            float y1m = fabsf(y1_mag);
            if (h1c < 1e-12f) h1c = 1e-12f;
            if (y1m < 1e-12f) y1m = 1e-12f;
            feats[F_H3_ABS] = h_abs[3];
            feats[F_PHASE3] = phase[3];
            feats[F_VI_MAJOR_AXIS_ANGLE] = vi_angle;
            feats[F_PHASE5] = phase[5];
            feats[F_H5_ABS] = h_abs[5];
            feats[F_Y1_IMAG_NORM] = y1_im / y1m;
            feats[F_P_ACTIVE] = p_active;
            feats[F_V_RMS] = v_rms;
            feats[F_H8_ABS] = h_abs[8];
            feats[F_HR3] = h_abs[3] / h1c;
            feats[F_HR10] = h_abs[10] / h1c;
        }
    }

    /* ── 7. 单周期 CNN 波形 (与 Python aligned_wave 对齐) ── */
    {
        float mean2_v = 0.0f, mean2_i = 0.0f;
        float c2v = 0.0f, c2i = 0.0f;
        int z2 = 0;
        float seg_mean = 0.0f, max_abs = 0.0f;
        float seg[NILM_WAVE_LEN];
        int cseg = 0;

        for (t = 0; t < n; ++t) {
            KADD(mean2_v, c2v, rolled_v(view, t, n, z, mean_v));
            KADD(mean2_i, c2i, rolled_i(view, t, n, z, mean_i));
        }
        mean2_v /= (float)n;
        mean2_i /= (float)n;
        for (t = 1; t < n; ++t) {
            float a = rolled_v(view, t - 1, n, z, mean_v) - mean2_v;
            float b = rolled_v(view, t, n, z, mean_v) - mean2_v;
            if (a <= 0.0f && b > 0.0f) {
                z2 = t;
                break;
            }
        }
        if (z2 == 0) z2 = n / 2;
        if (z2 + NILM_WAVE_LEN > n) z2 = n - NILM_WAVE_LEN;
        if (z2 < 0) z2 = 0;
        for (t = 0; t < NILM_WAVE_LEN; ++t) {
            seg[t] = rolled_i(view, z2 + t, n, z, mean_i) - mean2_i;
        }
        {
            float cseg2 = 0.0f;
            for (t = 0; t < NILM_WAVE_LEN; ++t) {
                KADD(seg_mean, cseg2, seg[t]);
            }
        }
        seg_mean /= (float)NILM_WAVE_LEN;
        for (t = 0; t < NILM_WAVE_LEN; ++t) {
            seg[t] -= seg_mean;
            if (fabsf(seg[t]) > max_abs) max_abs = fabsf(seg[t]);
        }
        if (max_abs > 1e-12f) {
            for (t = 0; t < NILM_WAVE_LEN; ++t) {
                wave144[t] = seg[t] / max_abs;
            }
        } else {
            for (t = 0; t < NILM_WAVE_LEN; ++t) {
                wave144[t] = 0.0f;
            }
        }
        (void)i_rms;
        (void)cseg;
    }

    for (t = 0; t < NILM_NUM_FEATURES; ++t) {
        ensure_finite(&feats[t]);
    }
}