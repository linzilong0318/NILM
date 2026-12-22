#include "nilm_internal.h"

#include <math.h>
#include <string.h>

#define NILM_PI_F    3.14159265358979323846f
#define NILM_VI_N    128
#define NILM_TW_RESET  NILM_PERIOD
#define NILM_TW_DFT    16

/* Kahan 补偿求和 */
#define KADD(sum, c, x) do {            \
        float _y = (x) - (c);           \
        float _t = (sum) + _y;          \
        (c) = (_t - (sum)) - _y;        \
        (sum) = _t;                     \
    } while (0)

/* 59 维特征索引（顺序与模型 feature_names.txt 一致） */
enum {
    F_I_RMS = 0, F_V_RMS, F_P, F_Q, F_S, F_PF,
    F_Y1_RE, F_Y1_IM, F_Y1_MAG,
    F_H1 = 9,                         /* h1_abs .. h10_abs: 9..18 */
    F_HR2 = 19,                       /* hr2 .. hr10: 19..27 */
    F_PH2 = 28,                       /* phase2 .. phase10: 28..36 */
    F_VI_AREA = 37,
    F_VI_PERIMETER, F_VI_CX, F_VI_CY,
    F_VI_WIDTH, F_VI_HEIGHT, F_VI_ASPECT,
    F_VI_SYM_X, F_VI_SYM_Y, F_VI_FILL,
    F_VI_ANGLE, F_VI_ECC,
    F_VI_DMEAN, F_VI_DSTD, F_VI_DMAX,
    F_Y1_ANGLE = 52, F_Y1_REN, F_Y1_IMN,
    F_THD, F_HR_ODD, F_LOG_P, F_LOG_I,
    F_EV_DIR = 59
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

/* 读取已对齐(roll)并去直流后的样本 */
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

static float median_copy(float *a, int n)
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

/* Kahan 补偿求和: 长序列 float 累加时把相对误差压到 ~1e-7 */
/* KADD 宏定义已置于文件顶部 */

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
    float sum_v2 = 0.0f, sum_i2 = 0.0f;
    int k, t, z = 0;
    float i_rms, v_rms;
    float f0_est;
    /* 功率/导纳 */
    float p_active = 0.0f, q_reactive = 0.0f, s_app = 0.0f, pf = 0.0f;
    float y1_re = 0.0f, y1_im = 0.0f, y1_mag = 0.0f;
    /* 谐波 */
    float h_abs[11], hr[11], phase[11];
    /* V-I 统计 */
    float vi_area = 0.0f, vi_perim = 0.0f, vi_cx = 0.5f, vi_cy = 0.5f;
    float vi_w = 0.0f, vi_h = 0.0f, vi_aspect = 0.0f;
    float vi_symx = 0.0f, vi_symy = 0.0f, vi_fill = 0.0f;
    float vi_angle = 0.0f, vi_ecc = 0.0f;
    float vi_dmean = 0.0f, vi_dstd = 0.0f, vi_dmax = 0.0f;

    memset(feats, 0, sizeof(float) * NILM_NUM_FEATURES);
    memset(h_abs, 0, sizeof(h_abs));
    memset(hr, 0, sizeof(hr));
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
    for (k = 1; k < n; ++k) {
        float a = view_v(view, k - 1) - mean_v;
        float b = view_v(view, k) - mean_v;
        if (a <= 0.0f && b > 0.0f) {
            z = k;
            break;
        }
    }

    {
        float cv2 = 0.0f, ci2 = 0.0f;
        for (t = 0; t < n; ++t) {
            float vv = rolled_v(view, t, n, z, mean_v);
            float iv = rolled_i(view, t, n, z, mean_i);
            KADD(sum_v2, cv2, vv * vv);
            KADD(sum_i2, ci2, iv * iv);
        }
    }
    v_rms = sqrtf(sum_v2 / (float)n);
    i_rms = sqrtf(sum_i2 / (float)n);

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
        /* 计算 X[k] for k in [k_lo-1, k_hi+1] */
        nf = k_hi - k_lo + 3;
        if (nf > 128) nf = 128;

        for (j = 0; j < nf; ++j) {
            int kf = k_lo - 1 + j;
            float w = 2.0f * NILM_PI_F * (float)kf / (float)N;
            float c = cosf(w), s = sinf(w);
            float sr = 0.0f, si = 0.0f;
            float csr = 0.0f, csi = 0.0f;
            int t0;

            /* 按工频周期分段，段首用三角函数重置相位，避免 float 递推误差累积。
                 * 角频率为 2*pi*kf/N，整数取模后再转 float，避免大角度
                 * (w*t0 可达数千弧度) 在 float 下丢精度。 */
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

    /* ── 3. 功率 / 导纳特征 ───────────────────────────── */
    {
        int m = n / NILM_BIN;
        float v1re[64], v1im[64], i1re[64], i1im[64];
        float w = 2.0f * NILM_PI_F * f0_est / (float)NILM_FS;
        float cw = cosf(w), sw = sinf(w);
        float two_n = 2.0f / (float)NILM_BIN;
        int f0i = (int)lroundf(f0_est);          /* 整数部分: 相位可精确取模 */
        float f0f = f0_est - (float)f0i;         /* 小数部分: 角度很小 */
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
            /* S = 0.5 * V1 * conj(I1) */
            p_active = 0.5f * (vre * ire + vim * iim);
            q_reactive = 0.5f * (vim * ire - vre * iim);
            s_app = sqrtf(p_active * p_active + q_reactive * q_reactive);
            pf = (s_app > 1e-10f) ? p_active / s_app : 0.0f;
            {
                float vmag = sqrtf(vre * vre + vim * vim);
                if (vmag > 1e-10f) {
                    float den = vre * vre + vim * vim;
                    y1_re = (ire * vre + iim * vim) / den;
                    y1_im = (iim * vre - ire * vim) / den;
                    y1_mag = sqrtf(y1_re * y1_re + y1_im * y1_im);
                }
            }
        }
    }

    /* ── 4. 谐波特征 (零填充 DFT，仅计算 1..10 次谐波) ── */
    {
        int n_periods = n / NILM_PERIOD;
        int seg_n = n_periods * NILM_PERIOD;
        int Nfft = next_pow2(seg_n);
        int f0_idx = (int)((float)NILM_F0 /
                           ((float)NILM_FS / (float)Nfft) + 0.5f);
        float seg_mean = 0.0f;
        float cseg = 0.0f;
        int h;
        for (t = 0; t < seg_n; ++t) {
            KADD(seg_mean, cseg, rolled_i(view, t, n, z, mean_i));
        }
        seg_mean /= (float)seg_n;
        for (h = 1; h <= 10; ++h) {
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
            {
                float mag = sqrtf(sr * sr + si * si) * 2.0f / (float)seg_n;
                h_abs[h] = mag;
                phase[h] = atan2f(si, sr);
            }
        }
        {
            float h1c = h_abs[1];
            if (h1c < 1e-12f) h1c = 1e-12f;
            for (h = 2; h <= 10; ++h) {
                hr[h] = h_abs[h] / h1c;
            }
        }
    }

    /* ── 5. V-I 轨迹统计 (128x128 直方图) ──────────────── */
    {
        uint16_t *hist = ctx->scratch.feat_ws.hist;
        float vmax = 0.0f, imax = 0.0f;
        float sum_vn = 0.0f, sum_in = 0.0f;
        float sum_vn2 = 0.0f, sum_in2 = 0.0f, sum_vnin = 0.0f;
        float cvn = 0.0f, cin = 0.0f, cvn2 = 0.0f, cin2 = 0.0f, cvnin = 0.0f;
        int max_count = 0;
        memset(hist, 0, sizeof(uint16_t) * NILM_VI_N * NILM_VI_N);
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
            int row = (int)floorf((vn + 1.0f) * 64.0f);
            int col = (int)floorf((in + 1.0f) * 64.0f);
            if (row < 0) row = 0;
            if (row >= NILM_VI_N) row = NILM_VI_N - 1;
            if (col < 0) col = 0;
            if (col >= NILM_VI_N) col = NILM_VI_N - 1;
            hist[row * NILM_VI_N + col]++;
            KADD(sum_vn, cvn, vn);
            KADD(sum_in, cin, in);
            KADD(sum_vn2, cvn2, vn * vn);
            KADD(sum_in2, cin2, in * in);
            KADD(sum_vnin, cvnin, vn * in);
        }
        for (t = 0; t < NILM_VI_N * NILM_VI_N; ++t) {
            if ((int)hist[t] > max_count) max_count = (int)hist[t];
        }

        if (max_count > 0) {
            int row_min = NILM_VI_N, row_max = -1;
            int col_min = NILM_VI_N, col_max = -1;
            float sum_r = 0.0f, sum_c = 0.0f;
            int area = 0, perim = 0, sym_x = 0, sym_y = 0;
            float dsum = 0.0f, dsum2 = 0.0f, dmax = 0.0f;
            int i, j;
            for (i = 0; i < NILM_VI_N; ++i) {
                for (j = 0; j < NILM_VI_N; ++j) {
                    int c = (int)hist[i * NILM_VI_N + j];
                    float dn;
                    if (c <= 0) continue;
                    area++;
                    sum_r += (float)i;
                    sum_c += (float)j;
                    if (i < row_min) row_min = i;
                    if (i > row_max) row_max = i;
                    if (j < col_min) col_min = j;
                    if (j > col_max) col_max = j;
                    if (i == 0 || i == NILM_VI_N - 1 || j == 0 ||
                        j == NILM_VI_N - 1 ||
                        hist[(i - 1) * NILM_VI_N + j] == 0 ||
                        hist[(i + 1) * NILM_VI_N + j] == 0 ||
                        hist[i * NILM_VI_N + (j - 1)] == 0 ||
                        hist[i * NILM_VI_N + (j + 1)] == 0) {
                        perim++;
                    }
                    if (hist[i * NILM_VI_N + (NILM_VI_N - 1 - j)] > 0) sym_x++;
                    if (hist[(NILM_VI_N - 1 - i) * NILM_VI_N + j] > 0) sym_y++;
                    dn = (float)c / (float)max_count;
                    dsum += dn;
                    dsum2 += dn * dn;
                    if (dn > dmax) dmax = dn;
                }
            }
            if (area > 0) {
                vi_area = (float)area;
                vi_perim = (float)perim;
                vi_cx = (sum_c / (float)area) / (float)NILM_VI_N;
                vi_cy = (sum_r / (float)area) / (float)NILM_VI_N;
                vi_w = (float)(col_max - col_min + 1) / (float)NILM_VI_N;
                vi_h = (float)(row_max - row_min + 1) / (float)NILM_VI_N;
                vi_aspect = vi_w / (vi_h > 1e-12f ? vi_h : 1e-12f);
                vi_symx = (float)sym_x / (float)area;
                vi_symy = (float)sym_y / (float)area;
                {
                    float bbox = vi_w * vi_h *
                                 (float)NILM_VI_N * (float)NILM_VI_N;
                    vi_fill = vi_area / (bbox > 1e-12f ? bbox : 1e-12f);
                }
                vi_dmean = dsum / (float)area;
                {
                    float var = dsum2 / (float)area - vi_dmean * vi_dmean;
                    vi_dstd = var > 0.0f ? sqrtf(var) : 0.0f;
                }
                vi_dmax = dmax;
            }
            if (area > 2) {
                float mv = sum_vn / (float)n;
                float mi = sum_in / (float)n;
                float a = (sum_vn2 - (float)n * mv * mv) / (float)(n - 1);
                float c = (sum_in2 - (float)n * mi * mi) / (float)(n - 1);
                float b = (sum_vnin - (float)n * mv * mi) / (float)(n - 1);
                float disc = sqrtf((a - c) * (a - c) + 4.0f * b * b);
                float lam1 = 0.5f * ((a + c) + disc);
                float lam2 = 0.5f * ((a + c) - disc);
                /* 主轴方向: 与 numpy.linalg.eigh 的符号约定一致 */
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
                } else {
                    vi_angle = 0.0f;
                }
                if (lam1 > 1e-12f) {
                    float r = lam2 / lam1;
                    float v = 1.0f - r * r;
                    vi_ecc = v > 0.0f ? sqrtf(v) : 0.0f;
                    /* 近 1 时 float 分辨率不足 (1-r^2 仅剩 1~2 bit), 且模型存在
                     * 0.99999997 附近的病态分裂; 与 Python float64 判定对齐 */
                    if (vi_ecc > 0.999999f) {
                        vi_ecc = 1.0f;
                    }
                } else {
                    vi_ecc = 0.0f;
                }
            }
        }
    }

    /* ── 6. 组织 59 维特征 ────────────────────────────── */
    feats[F_I_RMS] = i_rms;
    feats[F_V_RMS] = v_rms;
    feats[F_P] = p_active;
    feats[F_Q] = q_reactive;
    feats[F_S] = s_app;
    feats[F_PF] = pf;
    feats[F_Y1_RE] = y1_re;
    feats[F_Y1_IM] = y1_im;
    feats[F_Y1_MAG] = y1_mag;
    {
        int h;
        for (h = 1; h <= 10; ++h) {
            feats[F_H1 + (h - 1)] = h_abs[h];
        }
        for (h = 2; h <= 10; ++h) {
            feats[F_HR2 + (h - 2)] = hr[h];
            feats[F_PH2 + (h - 2)] = phase[h];
        }
    }
    feats[F_VI_AREA] = vi_area;
    feats[F_VI_PERIMETER] = vi_perim;
    feats[F_VI_CX] = vi_cx;
    feats[F_VI_CY] = vi_cy;
    feats[F_VI_WIDTH] = vi_w;
    feats[F_VI_HEIGHT] = vi_h;
    feats[F_VI_ASPECT] = vi_aspect;
    feats[F_VI_SYM_X] = vi_symx;
    feats[F_VI_SYM_Y] = vi_symy;
    feats[F_VI_FILL] = vi_fill;
    feats[F_VI_ANGLE] = vi_angle;
    feats[F_VI_ECC] = vi_ecc;
    feats[F_VI_DMEAN] = vi_dmean;
    feats[F_VI_DSTD] = vi_dstd;
    feats[F_VI_DMAX] = vi_dmax;

    /* 派生特征 */
    {
        float y1m = fabsf(y1_mag);
        float h1c, sum_h, sum_odd;
        int h;
        if (y1m < 1e-12f) y1m = 1e-12f;
        feats[F_Y1_ANGLE] = atan2f(y1_im, y1_re) * 180.0f / NILM_PI_F;
        feats[F_Y1_REN] = y1_re / y1m;
        feats[F_Y1_IMN] = y1_im / y1m;
        h1c = fabsf(h_abs[1]);
        if (h1c < 1e-12f) h1c = 1e-12f;
        sum_h = 0.0f;
        for (h = 2; h <= 10; ++h) sum_h += h_abs[h] * h_abs[h];
        feats[F_THD] = sqrtf(sum_h) / h1c;
        sum_odd = 0.0f;
        for (h = 3; h <= 9; h += 2) sum_odd += h_abs[h] * h_abs[h];
        feats[F_HR_ODD] = sqrtf(sum_odd) / h1c;
        feats[F_LOG_P] = log10f(1.0f + (p_active > 0.0f ? p_active : 0.0f));
        feats[F_LOG_I] = log10f(1.0f + (i_rms > 0.0f ? i_rms : 0.0f));
    }
    feats[F_EV_DIR] = (float)view->dir;
    for (k = 0; k < NILM_NUM_FEATURES; ++k) {
        ensure_finite(&feats[k]);
    }

    /* ── 7. 单周期 CNN 波形 (对齐 3 周期 -> 中间 1 周期) ── */
    {
        float seg[NILM_WAVE_LEN];
        int nw = NILM_WAVE_LEN;
        float mean2_v = 0.0f, mean2_i = 0.0f;
        float c2v = 0.0f, c2i = 0.0f;
        int z2 = 0;
        float seg_mean, max_abs, m1;
        int idx;
        for (t = 0; t < n; ++t) {
            KADD(mean2_v, c2v, rolled_v(view, t, n, z, mean_v));
            KADD(mean2_i, c2i, rolled_i(view, t, n, z, mean_i));
        }
        mean2_v /= (float)n;
        mean2_i /= (float)n;
        for (k = 1; k < n; ++k) {
            float a = rolled_v(view, k - 1, n, z, mean_v) - mean2_v;
            float b = rolled_v(view, k, n, z, mean_v) - mean2_v;
            if (a <= 0.0f && b > 0.0f) {
                z2 = k;
                break;
            }
        }
        if (z2 == 0) z2 = n / 2;
        if (z2 + nw > n) z2 = n - nw;
        if (z2 < 0) z2 = 0;
        for (t = 0; t < nw; ++t) {
            seg[t] = rolled_i(view, z2 + t, n, z, mean_i) - mean2_i;
        }
        seg_mean = 0.0f;
        {
            float cseg2 = 0.0f;
            for (t = 0; t < nw; ++t) KADD(seg_mean, cseg2, seg[t]);
        }
        seg_mean /= (float)nw;
        max_abs = 0.0f;
        for (t = 0; t < nw; ++t) {
            seg[t] -= seg_mean;
            if (fabsf(seg[t]) > max_abs) max_abs = fabsf(seg[t]);
        }
        if (max_abs > 1e-12f) {
            for (t = 0; t < nw; ++t) seg[t] /= max_abs;
        }
        idx = NILM_PERIOD;      /* 中间周期 cycle 1 */
        m1 = 0.0f;
        for (t = 0; t < NILM_PERIOD; ++t) {
            if (fabsf(seg[idx + t]) > m1) m1 = fabsf(seg[idx + t]);
        }
        if (m1 < 1e-12f) m1 = 1.0f;
        for (t = 0; t < NILM_PERIOD; ++t) {
            wave144[t] = seg[idx + t] / m1;
        }
    }
}