/* nilm_features.c —— 轻量 21 维紧凑特征（纯 C99，无 malloc，无大数组，栈缓冲 <4KB） */
#include "nilm_features.h"

#include <float.h>
#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define ZC_MAX 128

const char *const nilm_compact_feature_names[NILM_FEATURES] = {
    "logQ", "pf", "abs_pf", "q_over_s", "form_i",
    "h3_ratio", "h5_ratio", "h7_ratio", "h9_ratio", "h11_ratio", "h13_ratio", "h15_ratio",
    "thd_i", "zero_frac", "halfwave", "conduction_angle",
    "vi_major", "vi_q1", "vi_q2", "vi_q3", "vi_q4",
    "h2_cos", "h3_cos", "h3_sin", "h5_sin", "vi_minor", "vi_aspect"
};

static double clampd(double x, double lo, double hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static double safe_d(double x, double def) {
    return isfinite(x) ? x : def;
}

static double median_small_d(double *a, int n) {
    /* 插入排序（n<=128） */
    for (int i = 1; i < n; i++) {
        double key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) { a[j + 1] = a[j]; j--; }
        a[j + 1] = key;
    }
    if (n <= 0) return 0.0;
    if (n & 1) return a[n / 2];
    return 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

int nilm_compact_feature_index(const char *name) {
    if (!name) return -1;
    for (int k = 0; k < NILM_FEATURES; k++) {
        if (strcmp(name, nilm_compact_feature_names[k]) == 0) return k;
    }
    return -1;
}

int nilm_compact_extract_i16(const int16_t *v, const int16_t *i, int n,
                             double v_scale, double i_scale,
                             float out[NILM_FEATURES]) {
    if (!out) return -1;
    for (int k = 0; k < NILM_FEATURES; k++) out[k] = 0.0f;
    if (!v || !i || n <= 0) return -1;
    if (!isfinite(v_scale) || !isfinite(i_scale) || v_scale <= 0.0 || i_scale <= 0.0) return -1;

    double sv = 0.0, si = 0.0, sv2 = 0.0, si2 = 0.0, svi = 0.0;
    for (int k = 0; k < n; k++) {
        double vk = (double)v[k] * (double)v_scale;
        double ik = (double)i[k] * (double)i_scale;
        sv += vk; si += ik; sv2 += vk * vk; si2 += ik * ik; svi += vk * ik;
    }
    double mean_v = sv / (double)n, mean_i = si / (double)n;
    double vrms = sqrt(sv2 / (double)n);
    double irms = sqrt(si2 / (double)n);
    double P = svi / (double)n;
    double S_ = vrms * irms;
    double Q = sqrt(fmax(S_ * S_ - P * P, 0.0));
    double pf = (S_ > 1e-9) ? (P / S_) : 0.0;

    /* 第二遍：电流/电压去均值统计、V-I 四象限/协方差、半波、过零 */
    double max_abs_ic = 0.0, sum_abs_ic = 0.0;
    for (int k = 0; k < n; k++) {
        double ic = (double)i[k] * (double)i_scale - mean_i;
        double a = fabs(ic);
        sum_abs_ic += a;
        if (a > max_abs_ic) max_abs_ic = a;
    }
    double sum_ic2 = 0.0, sum_vc2 = 0.0, sum_icvc = 0.0;
    long q1 = 0, q2 = 0, q3 = 0, q4 = 0, zero_cnt = 0;
    double zero_thr = 0.02 * (max_abs_ic + 1e-12);
    for (int k = 0; k < n; k++) {
        double ic = (double)i[k] * (double)i_scale - mean_i;
        double vc = (double)v[k] * (double)v_scale - mean_v;
        sum_ic2 += ic * ic;
        sum_vc2 += vc * vc;
        sum_icvc += ic * vc;
        if (fabs(ic) < zero_thr) zero_cnt++;
        if (ic > 0.0 && vc > 0.0) q1++;
        else if (ic < 0.0 && vc > 0.0) q2++;
        else if (ic < 0.0 && vc < 0.0) q3++;
        else if (ic > 0.0 && vc < 0.0) q4++;
    }

    /* ---- 整周期平均（电压上升沿过零，线性插值 128 点/周期，流式累积） ---- */
    double zc[ZC_MAX];
    int nzc = 0;
    for (int k = 0; k < n - 1 && nzc < ZC_MAX; k++) {
        double vc0 = (double)v[k] * (double)v_scale - mean_v;
        double vc1 = (double)v[k + 1] * (double)v_scale - mean_v;
        if (vc0 <= 0.0 && vc1 > 0.0) {
            double denom = vc1 - vc0;
            double frac = (fabs(denom) > 1e-12) ? (-vc0 / denom) : 0.0;
            frac = clampd(frac, 0.0, 1.0);
            zc[nzc++] = (double)k + frac;
        }
    }

    int starts[ZC_MAX + 2];
    int nstarts = 0;
    double spc = 128.0;
    if (nzc < 3) {
        int ns = n / NILM_SPC;
        for (int j = 0; j < ns && nstarts < ZC_MAX; j++) starts[nstarts++] = j * NILM_SPC;
        spc = 128.0;
    } else {
        double diffs[ZC_MAX];
        int nd = 0;
        for (int k = 0; k < nzc - 1; k++) {
            double dd = zc[k + 1] - zc[k];
            if (dd > NILM_SPC * 0.5 && dd < NILM_SPC * 1.5) diffs[nd++] = dd;
        }
        spc = (nd > 0) ? median_small_d(diffs, nd) : 128.0;
        for (int k = 0; k < nzc - 1; k++) {
            int s = (int)floor(zc[k]);
            if (s >= 0 && s < n) starts[nstarts++] = s;
        }
    }

    double avg_i[NILM_SPC];
    for (int q = 0; q < NILM_SPC; q++) avg_i[q] = 0.0;
    int nkept = 0;
    if (nstarts >= 2) {
        for (int r = 0; r < nstarts; r++) {
            int s = starts[r];
            double e = (double)s + spc;
            int last = (int)ceil(e);
            if (last > n - 1) last = n - 1;
            if (last - s + 1 < 2) continue;
            double row[NILM_SPC];
            double sum_abs = 0.0;
            for (int q = 0; q < NILM_SPC; q++) {
                double pos = (double)s + (e - (double)s) * (double)q / (double)NILM_SPC;
                int k0 = (int)floor(pos);
                if (k0 < s) k0 = s;
                if (k0 >= last) k0 = last;
                double val;
                if (pos <= (double)s) {
                    val = (double)i[s] * (double)i_scale - mean_i;
                } else if (pos >= (double)last) {
                    val = (double)i[last] * (double)i_scale - mean_i;
                } else {
                    double frac = pos - (double)k0;
                    int k1 = k0 + 1 <= last ? k0 + 1 : last;
                    double i0 = (double)i[k0] * (double)i_scale - mean_i;
                    double i1 = (double)i[k1] * (double)i_scale - mean_i;
                    val = i0 * (1.0 - frac) + i1 * frac;
                }
                row[q] = val;
                sum_abs += fabs(val);
            }
            if (sum_abs > 0.0) {
                for (int q = 0; q < NILM_SPC; q++) avg_i[q] += row[q];
                nkept++;
            }
        }
    }
    int ca_ok = (nkept >= 1 && nstarts >= 2) ? 1 : 0;
    if (ca_ok) {
        for (int q = 0; q < NILM_SPC; q++) avg_i[q] /= (double)nkept;
    } else {
        for (int q = 0; q < NILM_SPC; q++) avg_i[q] = 0.0;
    }

    /* ---- 谐波：均去均值后 128 点 DFT；amp=2|Xk|/N；保存复相位用于 h2_cos/h3_cos/h3_sin/h5_sin ---- */
    double amp[16], re_k[16], im_k[16];
    double ph_conduction = 0.0;
    for (int k = 0; k < 16; k++) { amp[k] = 0.0; re_k[k] = 0.0; im_k[k] = 0.0; }
    if (ca_ok) {
        double mean_avg = 0.0;
        for (int q = 0; q < NILM_SPC; q++) mean_avg += avg_i[q];
        mean_avg /= (double)NILM_SPC;
        for (int k = 1; k <= 15; k++) {
            double step = 2.0 * M_PI * (double)k / (double)NILM_SPC;
            double cr = cos(step), sr = sin(step);
            double c = 1.0, s = 0.0, re = 0.0, im = 0.0;
            for (int q = 0; q < NILM_SPC; q++) {
                double x = avg_i[q] - mean_avg;
                re += x * c;
                im -= x * s;
                double nc = c * cr - s * sr;
                s = s * cr + c * sr;
                c = nc;
            }
            re_k[k] = re;
            im_k[k] = im;
            amp[k] = 2.0 * sqrt(re * re + im * im) / (double)NILM_SPC;
        }
        double mx = 0.0;
        for (int q = 0; q < NILM_SPC; q++) {
            double av = fabs(avg_i[q]);
            if (av > mx) mx = av;
        }
        double mxx = mx + 1e-12;
        int cnt = 0;
        for (int q = 0; q < NILM_SPC; q++) if (fabs(avg_i[q]) > 0.1 * mxx) cnt++;
        ph_conduction = (double)cnt / (double)NILM_SPC;
    }

    double a1 = (amp[1] > 1e-12) ? amp[1] : 1e-12;
    double h_ratio[8]; /* h3..h15 odd */
    for (int k = 0; k < 8; k++) h_ratio[k] = 0.0;
    double thd = 0.0;
    if (ca_ok) {
        int idxs[7] = {3, 5, 7, 9, 11, 13, 15};
        for (int j = 0; j < 7; j++) h_ratio[j] = amp[idxs[j]] / a1;
        double s2 = 0.0;
        for (int k = 2; k <= 15; k++) s2 += amp[k] * amp[k];
        thd = sqrt(s2) / a1;
    }

    double ir_dem = sqrt(sum_ic2 / (double)n);
    double vr_dem = sqrt(sum_vc2 / (double)n);
    /* 半波不对称度：整周期平均电流按基波半周期（SPC/2=64 点）移位相加 / 去均值 Irms。
     * 0=完全半波对称（仅奇次谐波），>0=含偶次谐波/半波不对称；与窗长无关。 */
    double halfwave = 0.0;
    if (ca_ok) {
        double hw_sum = 0.0;
        int half_q = NILM_SPC / 2;
        for (int q = 0; q < half_q; q++) hw_sum += fabs(avg_i[q] + avg_i[q + half_q]);
        halfwave = (hw_sum / (double)half_q) / (ir_dem + 1e-12);
    }
    double vi_major = 0.0, vi_minor = 0.0, vi_aspect = 0.0;
    if (n >= 16) {
        double ir = ir_dem + 1e-12, vr = vr_dem + 1e-12;
        double denom = (double)(n - 1);
        double cxx = (sum_ic2 / denom) / (ir * ir);
        double cyy = (sum_vc2 / denom) / (vr * vr);
        double cxy = (sum_icvc / denom) / (ir * vr);
        double tr = cxx + cyy;
        double diff = cxx - cyy;
        double disc = sqrt(diff * diff + 4.0 * cxy * cxy);
        double lmax = 0.5 * (tr + disc);
        double lmin = 0.5 * (tr - disc);
        vi_major = sqrt(fmax(lmax, 0.0));
        vi_minor = sqrt(fmax(lmin, 0.0));
        vi_aspect = vi_minor / (vi_major + 1e-12);
    }
    double h2_cos = 0.0, h3_cos = 0.0, h3_sin = 0.0, h5_sin = 0.0;
    if (ca_ok) {
        double ph1 = atan2(im_k[1], re_k[1]);
        double ph2 = atan2(im_k[2], re_k[2]);
        double ph3 = atan2(im_k[3], re_k[3]);
        double ph5 = atan2(im_k[5], re_k[5]);
        h2_cos = cos(ph2 - 2.0 * ph1);
        h3_cos = cos(ph3 - 3.0 * ph1);
        h3_sin = sin(ph3 - 3.0 * ph1);
        h5_sin = sin(ph5 - 5.0 * ph1);
    }

    double vals[NILM_FEATURES];
    vals[0] = log10(fabs(Q) + 0.1);
    vals[1] = pf;
    vals[2] = fabs(pf);
    vals[3] = fabs(Q) / (S_ + 1e-12);
    vals[4] = irms / (sum_abs_ic / (double)n + 1e-12);
    vals[5] = h_ratio[0];
    vals[6] = h_ratio[1];
    vals[7] = h_ratio[2];
    vals[8] = h_ratio[3];
    vals[9] = h_ratio[4];
    vals[10] = h_ratio[5];
    vals[11] = h_ratio[6];
    vals[12] = thd;
    vals[13] = (double)zero_cnt / (double)n;
    vals[14] = halfwave;
    vals[15] = ph_conduction;
    vals[16] = (n >= 16) ? vi_major : 0.0;
    if (n >= 16) {
        vals[17] = (double)q1 / (double)n;
        vals[18] = (double)q2 / (double)n;
        vals[19] = (double)q3 / (double)n;
        vals[20] = (double)q4 / (double)n;
    } else {
        vals[17] = vals[18] = vals[19] = vals[20] = 0.0;
    }
    vals[21] = h2_cos;
    vals[22] = h3_cos;
    vals[23] = h3_sin;
    vals[24] = h5_sin;
    vals[25] = (n >= 16) ? vi_minor : 0.0;
    vals[26] = (n >= 16) ? vi_aspect : 0.0;
    for (int k = 0; k < NILM_FEATURES; k++) {
        double x = clampd(safe_d(vals[k], 0.0), -1e6, 1e6);
        out[k] = (float)x;
    }
    return 0;
}
