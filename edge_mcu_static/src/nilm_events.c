/* nilm_events.c —— 静态内存边端事件检测/融合/后处理（纯 C99，无 malloc）
 *
 * 算法参数与 Python scripts/s42_event_opt.py::OPT_PARAMS 一致：
 *   ms: win=[3,5,8], lag=2, k_sigma=4, abs_floor=8, min_gap=4, noise_win=41
 *   cusum: slack=2, h=2, min_dp=8, min_gap=2, local_backtrack, lookback=15, wloc=2, ref_win_post=3, hold=4
 *   transient: hp=0.8s, env=0.2s, k_sigma=3, min_energy=1, min_abs=2W, min_gap=3s, lag=1s, dp_win=1s
 *   fusion: vote2=ms∩transient(tol 4s), vote3=ms∩cusum∩transient(tol 6s)，同向、幅值比0.05、span≤1.5*tol
 *   post: |ΔP|>=20W → ±4s 5Hz 平台阶跃≥20W → 5s NMS
 * 所有中间数组来自 g_nilm_ctx 静态 BSS/栈，固定容量上限（见 nilm_config.h）。
 */
#include "nilm_events.h"

#include <float.h>
#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define OVF_MS_CAND   0x0001u
#define OVF_MS_EV     0x0002u
#define OVF_CU_RAW    0x0004u
#define OVF_CU_EV     0x0008u
#define OVF_TR_PEAK   0x0010u
#define OVF_TR_EV     0x0020u
#define OVF_FUSED     0x0040u

static float deq_p(const int16_t *p, int k, float scale) {
    return (float)((double)p[k] * (double)scale);
}

/* ============================================================ 排序/中值基础 */

static void sift_f32(float *a, int root, int n) {
    float val = a[root];
    int child;
    while ((child = 2 * root + 1) < n) {
        if (child + 1 < n && a[child + 1] > a[child]) child++;
        if (a[child] <= val) break;
        a[root] = a[child];
        root = child;
    }
    a[root] = val;
}

static void sort_f32_asc(float *a, int n) {
    for (int i = n / 2 - 1; i >= 0; i--) sift_f32(a, i, n);
    for (int end = n - 1; end > 0; end--) {
        float t = a[0]; a[0] = a[end]; a[end] = t;
        sift_f32(a, 0, end);
    }
}

static float median_sorted_f32(const float *a, int n) {
    if (n <= 0) return 0.0f;
    if (n & 1) return a[n / 2];
    return 0.5f * (a[n / 2 - 1] + a[n / 2]);
}

static float median_inplace_f32(float *a, int n) {
    if (n <= 0) return 0.0f;
    sort_f32_asc(a, n);
    return median_sorted_f32(a, n);
}

/* 居中滑动中值窗（边界复制，等价 Python rolling_median；w<=41） */
static float median_window_at(const float *x, int n, int center, int w) {
    float tmp[48];
    int h = w / 2;
    for (int j = 0; j < w; j++) {
        int idx = center + j - h;
        if (idx < 0) idx = 0;
        if (idx >= n) idx = n - 1;
        tmp[j] = x[idx];
    }
    return median_inplace_f32(tmp, w);
}

static float median_p1_range(const int16_t *p, float scale, int start, int len) {
    float tmp[64];
    if (len <= 0) return 0.0f;
    if (len > 64) len = 64;
    for (int j = 0; j < len; j++) tmp[j] = deq_p(p, start + j, scale);
    return median_inplace_f32(tmp, len);
}

static float median_p5_range(const int16_t *p, float scale, int start, int len) {
    float tmp[16];
    if (len <= 0) return 0.0f;
    if (len > 16) len = 16;
    for (int j = 0; j < len; j++) tmp[j] = deq_p(p, start + j, scale);
    return median_inplace_f32(tmp, len);
}

static double sign_d(double x) { return (x > 0.0) - (x < 0.0); }

/* 按与采样同样的 float 运算找闭区间起点，避免除法取整漏掉边界点。 */
static int first_at_or_after(int n, float offset, float dt, float t) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        float tm = offset + (float)mid * dt;
        if (tm < t) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

/* 5 Hz 序列局部 argmax|ΔP| 精修（相对 t0；t5_off = t5_0 - t0） */
static void refine_5hz(const int16_t *p5, int n5, float p5_scale, float dt5, float t5_off,
                       float t_ev, float win_s, float *t_ref, float *dp_ref) {
    *t_ref = t_ev;
    *dp_ref = 0.0f;
    if (!p5 || n5 < 10) return;
    int first = first_at_or_after(n5, t5_off, dt5, t_ev - win_s);
    int end = first;
    while (end < n5 && t5_off + (float)end * dt5 <= t_ev + win_s) end++;
    if (end - first < 5) return;
    int best = first;
    float best_abs = -1.0f;
    for (int j = first; j + 1 < end; j++) {
        float d = deq_p(p5, j + 1, p5_scale) - deq_p(p5, j, p5_scale);
        float ad = fabsf(d);
        if (ad > best_abs) { best_abs = ad; best = j; }
    }
    *t_ref = t5_off + ((float)best + 0.5f) * dt5;
    *dp_ref = deq_p(p5, best + 1, p5_scale) - deq_p(p5, best, p5_scale);
}

/* ============================================================ 1) 滑窗均值差 */

static int detect_ms(const int16_t *p1, int n, float p1_scale, float dt1,
                     const int16_t *p5, int n5, float p5_scale, float dt5, float t5_off,
                     nilm_ev_pair_t *out, int cap) {
    if (n <= 0) return 0;
    nilm_ws_ms_t *w = &g_nilm_ctx.ws.ms;
    const int lag = 2;
    const int wins[3] = {3, 5, 8};
    const double k_sigma = 4.0, abs_floor = 8.0;
    const double min_gap = 4.0;
    const int noise_win = 41;

    /* pm = median_filter3(p1) */
    for (int i = 0; i < n; i++) {
        int i0 = i > 0 ? i - 1 : 0;
        int i2 = i < n - 1 ? i + 1 : n - 1;
        float a = deq_p(p1, i0, p1_scale), b = deq_p(p1, i, p1_scale),
              c = deq_p(p1, i2, p1_scale);
        float lo = a < b ? a : b, hi = a > b ? a : b;
        w->pm[i] = (c < lo) ? lo : ((c > hi) ? hi : c);
    }

    /* 三种尺度共享同一噪声窗。bufB 保留滚动 MAD，bufA 在各尺度存门限。 */
    w->bufA[0] = 0.0f;
    for (int i = 1; i < n; i++) w->bufA[i] = w->pm[i] - w->pm[i - 1];
    for (int i = 0; i < n; i++) w->bufB[i] = median_window_at(w->bufA, n, i, noise_win);
    for (int i = 0; i < n; i++) w->bufA[i] = fabsf(w->bufA[i] - w->bufB[i]);
    for (int i = 0; i < n; i++) w->bufB[i] = median_window_at(w->bufA, n, i, noise_win);

    int ncand = 0;
    for (int si = 0; si < 3; si++) {
        int W = wins[si];
        int i0 = lag + W;
        int imax = n - lag - W;
        for (int i = 0; i < n; i++) w->s[i] = 0.0f;
        if (i0 <= imax) {
            double pre = 0.0, post = 0.0;
            for (int k = i0 - lag - W; k < i0 - lag; k++) pre += w->pm[k];
            for (int k = i0 + lag; k < i0 + lag + W; k++) post += w->pm[k];
            for (int i = i0; i <= imax; i++) {
                w->s[i] = (float)((post - pre) / (double)W);
                if (i < imax) {
                    pre += w->pm[i - lag] - w->pm[i - lag - W];
                    post += w->pm[i + lag + W] - w->pm[i + lag];
                }
            }
        }
        /* thr -> bufA */
        for (int i = 0; i < n; i++) {
            if (i >= i0 && i <= imax) {
                double sigma_p = 1.4826 * (double)w->bufB[i] / sqrt(2.0);
                double sigma_s = sigma_p * sqrt(2.0 / (double)W);
                double thr = k_sigma * sigma_s;
                if (thr < abs_floor) thr = abs_floor;
                w->bufA[i] = (float)thr;
            } else {
                w->bufA[i] = FLT_MAX;
            }
        }
        /* 是否有点/p 峰 */
        int has_local = 0;
        for (int k = 0; k < n; k++) {
            float sk = fabsf(w->s[k]);
            if (sk > w->bufA[k]) {
                int okp = (k == 0) || (sk >= fabsf(w->s[k - 1]));
                int okn = (k == n - 1) || (sk > fabsf(w->s[k + 1]));
                if (okp && okn) { has_local = 1; break; }
            }
        }
        memset(w->seen, 0, (size_t)n);
        int scale_start = ncand;
        for (;;) {
            int best_k = -1;
            float best_key = -1.0f;
            for (int k = 0; k < n; k++) {
                if (w->seen[k]) continue;
                float sk = fabsf(w->s[k]);
                float tk = w->bufA[k];
                if (!(sk > tk)) continue;
                if (has_local) {
                    int okp = (k == 0) || (sk >= fabsf(w->s[k - 1]));
                    int okn = (k == n - 1) || (sk > fabsf(w->s[k + 1]));
                    if (!(okp && okn)) continue;
                }
                float denom = tk > 1e-9f ? tk : 1e-9f;
                float key = sk / denom;
                if (key > best_key) { best_key = key; best_k = k; }
            }
            if (best_k < 0) break;
            w->seen[best_k] = 1;
            float t_c = (float)best_k * dt1;
            int hit = 0;
            for (int j = scale_start; j < ncand; j++) {
                if (fabsf(t_c - w->cand[j].t) < (float)min_gap) { hit = 1; break; }
            }
            if (hit) continue;
            if (ncand >= NILM_MS_MAX_CAND) {
                g_nilm_ctx.overflow_flags |= OVF_MS_CAND;
                break;
            }
            float thr = w->bufA[best_k] > 1e-9f ? w->bufA[best_k] : 1e-9f;
            w->cand[ncand].t = t_c;
            w->cand[ncand].stat = w->s[best_k];
            w->cand[ncand].ratio = w->s[best_k] / thr;
            ncand++;
        }
        /* Python keep.sort() 使同尺度候选按时间升序进入跨尺度列表 */
        for (int i = scale_start + 1; i < ncand; i++) {
            nilm_ms_cand_t key = w->cand[i];
            int j = i - 1;
            while (j >= scale_start && w->cand[j].t > key.t) { w->cand[j + 1] = w->cand[j]; j--; }
            w->cand[j + 1] = key;
        }
    }
    /* 跨尺度按 signed ratio 降序稳定排序 */
    for (int i = 1; i < ncand; i++) {
        nilm_ms_cand_t key = w->cand[i];
        int j = i - 1;
        while (j >= 0 && w->cand[j].ratio < key.ratio) { w->cand[j + 1] = w->cand[j]; j--; }
        w->cand[j + 1] = key;
    }
    int nkeep = 0;
    for (int i = 0; i < ncand; i++) {
        int hit = 0;
        for (int j = 0; j < nkeep; j++) {
            if (fabsf(w->cand[i].t - w->cand[j].t) < (float)min_gap) { hit = 1; break; }
        }
        if (!hit) {
            if (nkeep != i) w->cand[nkeep] = w->cand[i];
            nkeep++;
        }
    }
    /* 精修（5Hz）并输出 */
    int nout = 0;
    for (int i = 0; i < nkeep; i++) {
        float tref = w->cand[i].t, dpref = 0.0f;
        refine_5hz(p5, n5, p5_scale, dt5, t5_off, w->cand[i].t, 4.0f, &tref, &dpref);
        float dp = w->cand[i].stat;
        if (isfinite(dpref) && fabsf(dpref) > 0.0f &&
            ((dpref > 0.0f) - (dpref < 0.0f)) == ((dp > 0.0f) - (dp < 0.0f))) {
            dp = 0.5f * dp + 0.5f * dpref;
        }
        if (nout >= cap) { g_nilm_ctx.overflow_flags |= OVF_MS_EV; break; }
        out[nout].t = tref;
        out[nout].dp = dp;
        nout++;
    }
    /* 按时间稳定排序 */
    for (int i = 1; i < nout; i++) {
        nilm_ev_pair_t key = out[i];
        int j = i - 1;
        while (j >= 0 && out[j].t > key.t) { out[j + 1] = out[j]; j--; }
        out[j + 1] = key;
    }
    return nout;
}

/* ============================================================ 2) 双边 CUSUM（局部回溯） */

static int detect_cusum(const int16_t *p1, int n, float p1_scale, float dt1,
                        const int16_t *p5, int n5, float p5_scale, float dt5, float t5_off,
                        nilm_ev_pair_t *out, int cap) {
    if (n < 10) return 0;
    nilm_ws_cu_t *w = &g_nilm_ctx.ws.cu;
    const double slack = 2.0, h = 2.0, min_dp = 8.0, min_gap = 2.0;
    const int wl = 2, lookback = 15, ref_win = 20, ref_post = 3, hold = 4;
    int m0 = n / 50;
    if (m0 < 5) m0 = 5;
    if (m0 > n) m0 = n;
    double ref = (double)median_p1_range(p1, p1_scale, 0, m0);

    w->step[0] = 0.0f;
    w->step[1] = 0.0f;
    for (int k = wl; k < n; k++) {
        float ma = (k + 1 < n) ? 0.5f * (deq_p(p1, k, p1_scale) + deq_p(p1, k + 1, p1_scale))
                               : deq_p(p1, k, p1_scale);
        float mb = 0.5f * (deq_p(p1, k - 2, p1_scale) + deq_p(p1, k - 1, p1_scale));
        w->step[k] = ma - mb;
    }
    double gp = 0.0, gn = 0.0;
    int nraw = 0, last_i = -1, guard = -1;
    for (int i = 0; i < n; i++) {
        double xi = (double)deq_p(p1, i, p1_scale);
        if (!isfinite(xi)) continue;
        gp = fmax(0.0, gp + (xi - ref - slack));
        gn = fmax(0.0, gn + (ref - xi - slack));
        if (gp > h || gn > h) {
            int pos = gp > h;
            int lo = wl;
            if (last_i + 1 > lo) lo = last_i + 1;
            if (i - lookback > lo) lo = i - lookback;
            int kk = i;
            double dp = xi - ref;
            int found = 0;
            double best_abs = -1.0;
            for (int k = lo; k <= i && k < n; k++) {
                float sv = w->step[k];
                if (!isfinite(sv)) continue;
                int okdir = pos ? (sv > 0.0f) : (sv < 0.0f);
                if (!okdir) continue;
                double av = fabs((double)sv);
                if (av > best_abs) { best_abs = av; kk = k; found = 1; }
            }
            if (found) dp = (double)w->step[kk];
            if (nraw >= NILM_CU_MAX_RAW) {
                g_nilm_ctx.overflow_flags |= OVF_CU_RAW;
            } else {
                w->raw[nraw].t = (float)kk * dt1;
                w->raw[nraw].dp = (float)dp;
                w->raw[nraw].stat = (float)fmax(gp, gn);
                nraw++;
            }
            gp = gn = 0.0;
            last_i = i;
            guard = i + hold;
            int len = ref_post;
            if (i + len > n) len = n - i;
            if (len < 1) len = 1;
            ref = (double)median_p1_range(p1, p1_scale, i, len);
        } else if (gp <= 0.0 && gn <= 0.0 && i >= guard) {
            int lo = i - ref_win;
            if (lo < last_i) lo = last_i;
            if (lo < 0) lo = 0;
            ref = (double)median_p1_range(p1, p1_scale, lo, i - lo + 1);
        }
    }
    /* 按 stat 降序稳定排序 */
    for (int i = 1; i < nraw; i++) {
        nilm_cu_raw_t key = w->raw[i];
        int j = i - 1;
        while (j >= 0 && w->raw[j].stat < key.stat) { w->raw[j + 1] = w->raw[j]; j--; }
        w->raw[j + 1] = key;
    }
    int nk = 0;
    for (int i = 0; i < nraw; i++) {
        if (fabsf(w->raw[i].dp) < (float)min_dp) continue;
        int hit = 0;
        for (int j = 0; j < nk; j++) {
            if (fabsf(w->raw[i].t - w->raw[j].t) < (float)min_gap) { hit = 1; break; }
        }
        if (!hit) w->raw[nk++] = w->raw[i];
    }
    /* 按时间升序稳定排序 */
    for (int i = 1; i < nk; i++) {
        nilm_cu_raw_t key = w->raw[i];
        int j = i - 1;
        while (j >= 0 && w->raw[j].t > key.t) { w->raw[j + 1] = w->raw[j]; j--; }
        w->raw[j + 1] = key;
    }
    int nout = 0;
    for (int i = 0; i < nk; i++) {
        float tref = w->raw[i].t, dpref = 0.0f;
        refine_5hz(p5, n5, p5_scale, dt5, t5_off, w->raw[i].t, 4.0f, &tref, &dpref);
        float dp = w->raw[i].dp;
        if (isfinite(dpref) && fabsf(dpref) > 0.0f &&
            ((dpref > 0.0f) - (dpref < 0.0f)) == ((dp > 0.0f) - (dp < 0.0f))) {
            dp = 0.5f * dp + 0.5f * dpref;
        }
        if (nout >= cap) { g_nilm_ctx.overflow_flags |= OVF_CU_EV; break; }
        out[nout].t = tref;
        out[nout].dp = dp;
        nout++;
    }
    for (int i = 1; i < nout; i++) {
        nilm_ev_pair_t key = out[i];
        int j = i - 1;
        while (j >= 0 && out[j].t > key.t) { out[j + 1] = out[j]; j--; }
        out[j + 1] = key;
    }
    return nout;
}

/* ============================================================ 3) 暂态能量触发 */

/* 5Hz 滚动中值基线的残差包络（w=4，movmean ew=1） */
static float tr_env_at(const int16_t *p5, int n5, float scale, int k) {
    float tmp[4];
    for (int j = 0; j < 4; j++) {
        int idx = k + j - 2;
        if (idx < 0) idx = 0;
        if (idx >= n5) idx = n5 - 1;
        tmp[j] = deq_p(p5, idx, scale);
    }
    sort_f32_asc(tmp, 4);
    float base = 0.5f * (tmp[1] + tmp[2]);
    return fabsf(deq_p(p5, k, scale) - base);
}

/* robust_sigma（与 Python 相同：med, MAD, 3 次 k=3.5 迭代；单 scratch 数组重算 env） */
static double tr_robust_sigma(const int16_t *p5, int n5, float scale, float *scratch) {
    if (n5 < 5) return 0.0;
    for (int k = 0; k < n5; k++) scratch[k] = tr_env_at(p5, n5, scale, k);
    sort_f32_asc(scratch, n5);
    double med = (double)median_sorted_f32(scratch, n5);
    /* 求中位绝对偏差只用值的集合，原地复用刚排序的包络。 */
    for (int k = 0; k < n5; k++) scratch[k] = (float)fabs((double)scratch[k] - med);
    sort_f32_asc(scratch, n5);
    double sig = 1.4826 * (double)median_sorted_f32(scratch, n5);
    for (int it = 0; it < 3; it++) {
        if (sig <= 1e-12) break;
        double old_med = med, old_sig = sig;
        int cnt = 0;
        for (int k = 0; k < n5; k++) {
            double e = (double)tr_env_at(p5, n5, scale, k);
            if (fabs(e - old_med) <= 3.5 * old_sig) scratch[cnt++] = (float)e;
        }
        if (cnt < 5) break;
        sort_f32_asc(scratch, cnt);
        double new_med = (double)median_sorted_f32(scratch, cnt);
        for (int k = 0; k < cnt; k++) scratch[k] = (float)fabs((double)scratch[k] - new_med);
        sort_f32_asc(scratch, cnt);
        double new_sig = 1.4826 * (double)median_sorted_f32(scratch, cnt);
        med = new_med;
        sig = new_sig;
    }
    return sig;
}

static int tr_peak_less(uint16_t a, uint16_t b, const float *env) {
    if (env[a] != env[b]) return env[a] < env[b];
    return a > b; /* 同值：大索引视为更小（升序后反转 => 小索引在前） */
}

static void tr_sift_peaks(uint16_t *a, int root, int n, const float *env) {
    uint16_t val = a[root];
    int child;
    while ((child = 2 * root + 1) < n) {
        if (child + 1 < n && tr_peak_less(a[child], a[child + 1], env)) child++;
        if (!tr_peak_less(val, a[child], env)) break;
        a[root] = a[child];
        root = child;
    }
    a[root] = val;
}

/* 按 env 降序、同值索引升序排序 */
static void sort_peaks_desc(uint16_t *a, int n, const float *env) {
    for (int i = n / 2 - 1; i >= 0; i--) tr_sift_peaks(a, i, n, env);
    for (int end = n - 1; end > 0; end--) {
        uint16_t t = a[0]; a[0] = a[end]; a[end] = t;
        tr_sift_peaks(a, 0, end, env);
    }
    for (int i = 0; i < n / 2; i++) {
        uint16_t t = a[i]; a[i] = a[n - 1 - i]; a[n - 1 - i] = t;
    }
}

static int detect_transient(const int16_t *p5, int n5, float p5_scale, float dt5, float t5_off,
                            nilm_ev_pair_t *out, int cap) {
    if (n5 < 20) return 0;
    nilm_ws_tr_t *w = &g_nilm_ctx.ws.tr;
    /* 样本不足以形成前后平台，避免极小采样间隔转换为越界整数。 */
    if (1.0 / (double)dt5 > n5) return 0;
    int lag = (int)floor(1.0 / (double)dt5 + 0.5);
    if (lag < 1) lag = 1;
    int wwin = (int)floor(1.0 / (double)dt5 + 0.5);
    if (wwin < 2) wwin = 2;

    double sig = tr_robust_sigma(p5, n5, p5_scale, w->scratch);
    double thr = 3.0 * sig;
    if (thr < 1.0) thr = 1.0;

    /* 以有序 env 覆盖 scratch 供峰值选择 */
    for (int k = 0; k < n5; k++) w->scratch[k] = tr_env_at(p5, n5, p5_scale, k);
    int np = 0;
    for (int k = 1; k < n5 - 1; k++) {
        float e = w->scratch[k];
        if (e > (float)thr && e >= w->scratch[k - 1] && e >= w->scratch[k + 1]) {
            if (np >= NILM_TR_MAX_PEAKS) { g_nilm_ctx.overflow_flags |= OVF_TR_PEAK; break; }
            w->peaks[np++] = (uint16_t)k;
        }
    }
    if (np == 0) return 0;
    sort_peaks_desc(w->peaks, np, w->scratch);
    int nkeep = 0;
    const double min_gap = 3.0;
    for (int i = 0; i < np; i++) {
        uint16_t k = w->peaks[i];
        int hit = 0;
        for (int j = 0; j < nkeep; j++) {
            double dtk = fabs((double)k - (double)w->keep[j]) * (double)dt5;
            if (dtk < min_gap) { hit = 1; break; }
        }
        if (!hit) {
            if (nkeep >= NILM_TR_MAX_EVENTS) { g_nilm_ctx.overflow_flags |= OVF_TR_EV; break; }
            w->keep[nkeep++] = (int16_t)k;
        }
    }
    /* keep.sort() 索引升序 */
    for (int i = 1; i < nkeep; i++) {
        int16_t key = w->keep[i];
        int j = i - 1;
        while (j >= 0 && w->keep[j] > key) { w->keep[j + 1] = w->keep[j]; j--; }
        w->keep[j + 1] = key;
    }
    int nout = 0;
    for (int i = 0; i < nkeep; i++) {
        int k = (int)w->keep[i];
        int a0 = k + lag, a1 = a0 + wwin;
        int b0 = k - lag - wwin;
        if (a0 < 0 || a1 > n5 || b0 < 0) continue;
        float ma = median_p5_range(p5, p5_scale, a0, a1 - a0);
        float mb = median_p5_range(p5, p5_scale, b0, wwin + 1);
        float dp = ma - mb;
        if (fabsf(dp) < 2.0f) continue;
        if (nout >= cap) { g_nilm_ctx.overflow_flags |= OVF_TR_EV; break; }
        out[nout].t = t5_off + (float)k * dt5;
        out[nout].dp = dp;
        nout++;
    }
    /* 已按 k 升序 => t 升序 */
    return nout;
}

/* ============================================================ 4) 鲁棒融合 + 后处理 */

typedef struct {
    const nilm_ev_pair_t *ev;
    int n;
} ev_view_t;

static int find_best_match(const ev_view_t *v, double ti, double dpi, double tol,
                           double ratio_min, int *out_idx, double *out_dt, double *out_t,
                           double *out_dp) {
    /* 事件按 t 升序：二分下界 + 线性扫描 ±tol */
    int l = 0, r = v->n;
    double lo = ti - tol;
    while (l < r) {
        int m = (l + r) / 2;
        if ((double)v->ev[m].t < lo) l = m + 1;
        else r = m;
    }
    int best = -1;
    double best_dt = 0.0;
    for (int j = l; j < v->n; j++) {
        double tj = (double)v->ev[j].t;
        if (tj > ti + tol) break;
        double dt = fabs(tj - ti);
        if (dt > tol) continue;
        double dpj = (double)v->ev[j].dp;
        if (sign_d(dpj) != sign_d(dpi)) continue;
        if (ratio_min > 0.0) {
            double mn = fmin(fabs(dpj), fabs(dpi));
            double mx = fmax(fabs(dpj), fabs(dpi));
            if (mn < ratio_min * mx) continue;
        }
        if (best < 0 || dt < best_dt) {
            best = j; best_dt = dt;
        }
    }
    if (best < 0) return 0;
    *out_idx = best;
    *out_dt = best_dt;
    *out_t = (double)v->ev[best].t;
    *out_dp = (double)v->ev[best].dp;
    return 1;
}

/* 全票鲁棒融合：内存精简版（不存候选数组，按 (span,resid,anchor order) 贪心 O(n_out*n_ev)） */
static int fuse_robust(const ev_view_t *views, int npaths, double tol,
                       nilm_ev_pair_t *out_raw, int cap) {
    int total = 0;
    for (int k = 0; k < npaths; k++) total += views[k].n;
    if (total == 0) return 0;
    if (total > NILM_MAX_TOTAL_EVENTS) total = NILM_MAX_TOTAL_EVENTS;
    uint8_t *used = g_nilm_ctx.ws.fusion.used;
    memset(used, 0, (size_t)total);
    int off[4];
    off[0] = 0;
    for (int k = 0; k < npaths; k++) off[k + 1] = off[k] + views[k].n;

    int nraw = 0;
    for (;;) {
        int found = 0;
        double bspan = 0.0, bresid = 0.0;
        int bmem[3] = {-1, -1, -1};
        float bdps[3] = {0, 0, 0};
        double bts[3] = {0, 0, 0};
        for (int p = 0; p < npaths; p++) {
            for (int idx = 0; idx < views[p].n; idx++) {
                int anchor_id = off[p] + idx;
                if (used[anchor_id]) continue;
                double ti = (double)views[p].ev[idx].t;
                double dpi = (double)views[p].ev[idx].dp;
                int mem[3] = {-1, -1, -1};
                double ts[3] = {0, 0, 0};
                float dps[3] = {0, 0, 0};
                mem[p] = anchor_id;
                ts[p] = ti;
                dps[p] = (float)dpi;
                int ok = 1;
                double resid = 0.0;
                for (int k = 0; k < npaths; k++) {
                    if (k == p) continue;
                    int j = -1;
                    double dt = 0.0, tj = 0.0, dpj = 0.0;
                    if (!find_best_match(&views[k], ti, dpi, tol, 0.05, &j, &dt, &tj, &dpj)) {
                        ok = 0; break;
                    }
                    mem[k] = off[k] + j;
                    ts[k] = tj;
                    dps[k] = (float)dpj;
                    resid += dt;
                }
                if (!ok) continue;
                int u = 0;
                for (int k = 0; k < npaths; k++) if (used[mem[k]]) { u = 1; break; }
                if (u) continue;
                double min_t = ts[0], max_t = ts[0];
                for (int k = 1; k < npaths; k++) {
                    if (ts[k] < min_t) min_t = ts[k];
                    if (ts[k] > max_t) max_t = ts[k];
                }
                double span = max_t - min_t;
                if (span > 1.5 * tol + 1e-4) continue;
                if (!found || span < bspan || (span == bspan && resid < bresid)) {
                    found = 1;
                    bspan = span;
                    bresid = resid;
                    for (int k = 0; k < 3; k++) { bmem[k] = mem[k]; bdps[k] = dps[k]; bts[k] = ts[k]; }
                }
            }
        }
        if (!found) break;
        for (int k = 0; k < npaths; k++) if (bmem[k] >= 0) used[bmem[k]] = 1;
        float dp_med;
        if (npaths == 2) dp_med = 0.5f * (bdps[0] + bdps[1]);
        else {
            float a = bdps[0], b = bdps[1], c = bdps[2];
            if (a > b) { float t = a; a = b; b = t; }
            if (b > c) { float t = b; b = c; c = t; }
            if (a > b) { float t = a; a = b; b = t; }
            dp_med = b;
        }
        if (nraw >= cap) { g_nilm_ctx.overflow_flags |= OVF_FUSED; break; }
        out_raw[nraw].t = (float)bts[0]; /* prefer_index=0 即 ms 路径 */
        out_raw[nraw].dp = dp_med;
        nraw++;
    }
    return nraw;
}

static int postprocess(const int16_t *p5, int n5, float p5_scale, float dt5, float t5_off,
                       nilm_ev_pair_t *raw, int nraw, double t0,
                       nilm_event_out_t *out, int cap) {
    if (nraw <= 0) return 0;
    float tmp[64];
    /* 1) |dp|>=20W + 5Hz 平台阶跃一致性（±4s 窗、阶跃≥20W） */
    int nk = 0;
    for (int i = 0; i < nraw; i++) {
        float t = raw[i].t, dp = raw[i].dp;
        if (fabsf(dp) < 20.0f) continue;
        float med[2];
        int cnts[2] = {0, 0};
        for (int win = 0; win < 2; win++) {
            float lo = t + (win == 0 ? -4.0f : 1.0f);
            float hi = t + (win == 0 ? -1.0f : 4.0f);
            int cnt = 0;
            int first = first_at_or_after(n5, t5_off, dt5, lo);
            for (int j = first; j < n5 && cnt < 64; j++) {
                float tj = t5_off + (float)j * dt5;
                if (tj > hi) break;
                tmp[cnt++] = deq_p(p5, j, p5_scale);
            }
            cnts[win] = cnt;
            med[win] = cnt > 0 ? median_inplace_f32(tmp, cnt) : 0.0f;
        }
        if (cnts[0] < 2 || cnts[1] < 2) continue;
        float step = med[1] - med[0];
        if (fabsf(step) < 20.0f) continue;
        if (((step > 0.0f) - (step < 0.0f)) != ((dp > 0.0f) - (dp < 0.0f))) continue;
        if (nk != i) raw[nk] = raw[i];
        nk++;
    }
    if (nk <= 0) return 0;
    /* 2) NMS：按 |dp| 降序稳定选，阈值 5 s */
    uint8_t *done = g_nilm_ctx.ws.fusion.used;
    memset(done, 0, (size_t)nk);
    int sel[NILM_FUSED_MAX_EVENTS];
    int ns = 0;
    for (;;) {
        int bi = -1;
        float babs = -1.0f;
        for (int i = 0; i < nk; i++) {
            if (done[i]) continue;
            float ad = fabsf(raw[i].dp);
            if (ad > babs) { babs = ad; bi = i; }
        }
        if (bi < 0) break;
        done[bi] = 1;
        int hit = 0;
        for (int j = 0; j < ns; j++) {
            if (fabsf(raw[bi].t - raw[sel[j]].t) < 5.0f) { hit = 1; break; }
        }
        if (!hit) sel[ns++] = bi;
    }
    nilm_ev_pair_t kept[NILM_FUSED_MAX_EVENTS];
    for (int i = 0; i < ns; i++) kept[i] = raw[sel[i]];
    /* kept.sort() 按 (t, dp) 升序 */
    for (int i = 1; i < ns; i++) {
        nilm_ev_pair_t key = kept[i];
        int j = i - 1;
        while (j >= 0 && (kept[j].t > key.t || (kept[j].t == key.t && kept[j].dp > key.dp))) {
            kept[j + 1] = kept[j]; j--;
        }
        kept[j + 1] = key;
    }
    int nout = ns < cap ? ns : cap;
    if (ns > cap) g_nilm_ctx.overflow_flags |= OVF_FUSED;
    for (int i = 0; i < nout; i++) {
        out[i].t = t0 + (double)kept[i].t;
        out[i].dp = kept[i].dp;
    }
    return nout;
}

/* ============================================================ 对外接口 */

int nilm_events_detect(int mode,
                       double t0, double t5_0,
                       int n1, int n5,
                       const int16_t *p1, float p1_scale, float dt1,
                       const int16_t *p5, float p5_scale, float dt5,
                       nilm_event_out_t *out, int cap) {
    if (!out || cap <= 0) return -1;
    if (n1 < 0 || n1 > NILM_MAX_N1HZ || n5 < 0 || n5 > NILM_MAX_N5HZ) return -1;
    if ((n1 > 0 && !p1) || (n5 > 0 && !p5)) return -1;
    if (!isfinite(t0) || !isfinite(t5_0) || fabs(t5_0 - t0) > FLT_MAX) return -1;
    if (!isfinite(dt1) || !isfinite(dt5) || dt1 <= 0.0f || dt5 <= 0.0f) return -1;
    if ((n1 && (!isfinite(p1_scale) || p1_scale <= 0.0f)) ||
        (n5 && (!isfinite(p5_scale) || p5_scale <= 0.0f))) return -1;
    g_nilm_ctx.overflow_flags = 0u;
    g_nilm_ctx.ms_n = g_nilm_ctx.cu_n = g_nilm_ctx.tr_n = 0;
    float t5_off = (float)(t5_0 - t0);
    nilm_ctx_t *ctx = &g_nilm_ctx;
    int nev = 0;

    if (mode == NILM_EVT_MS) {
        ctx->ms_n = detect_ms(p1, n1, p1_scale, dt1, p5, n5, p5_scale, dt5, t5_off,
                              ctx->ms_ev, NILM_MS_MAX_EVENTS);
        nev = ctx->ms_n;
        if (nev > cap) ctx->overflow_flags |= OVF_MS_EV;
        int n = nev < cap ? nev : cap;
        for (int i = 0; i < n; i++) { out[i].t = t0 + (double)ctx->ms_ev[i].t; out[i].dp = ctx->ms_ev[i].dp; }
        return n;
    }
    if (mode == NILM_EVT_CUSUM) {
        ctx->cu_n = detect_cusum(p1, n1, p1_scale, dt1, p5, n5, p5_scale, dt5, t5_off,
                                 ctx->cu_ev, NILM_CU_MAX_EVENTS);
        nev = ctx->cu_n;
        if (nev > cap) ctx->overflow_flags |= OVF_CU_EV;
        int n = nev < cap ? nev : cap;
        for (int i = 0; i < n; i++) { out[i].t = t0 + (double)ctx->cu_ev[i].t; out[i].dp = ctx->cu_ev[i].dp; }
        return n;
    }
    if (mode == NILM_EVT_TRANSIENT) {
        ctx->tr_n = detect_transient(p5, n5, p5_scale, dt5, t5_off,
                                     ctx->tr_ev, NILM_TR_MAX_EVENTS);
        nev = ctx->tr_n;
        if (nev > cap) ctx->overflow_flags |= OVF_TR_EV;
        int n = nev < cap ? nev : cap;
        for (int i = 0; i < n; i++) { out[i].t = t0 + (double)ctx->tr_ev[i].t; out[i].dp = ctx->tr_ev[i].dp; }
        return n;
    }
    if (mode == NILM_EVT_VOTE2 || mode == NILM_EVT_VOTE3) {
        ctx->ms_n = detect_ms(p1, n1, p1_scale, dt1, p5, n5, p5_scale, dt5, t5_off,
                              ctx->ms_ev, NILM_MS_MAX_EVENTS);
        if (mode == NILM_EVT_VOTE3) {
            ctx->cu_n = detect_cusum(p1, n1, p1_scale, dt1, p5, n5, p5_scale, dt5, t5_off,
                                     ctx->cu_ev, NILM_CU_MAX_EVENTS);
        }
        ctx->tr_n = detect_transient(p5, n5, p5_scale, dt5, t5_off,
                                     ctx->tr_ev, NILM_TR_MAX_EVENTS);
        ev_view_t views[3];
        int np = 0;
        views[np].ev = ctx->ms_ev; views[np].n = ctx->ms_n; np++;
        if (mode == NILM_EVT_VOTE3) { views[np].ev = ctx->cu_ev; views[np].n = ctx->cu_n; np++; }
        views[np].ev = ctx->tr_ev; views[np].n = ctx->tr_n; np++;
        double tol = (mode == NILM_EVT_VOTE3) ? 6.0 : 4.0;
        nilm_ev_pair_t *raw = ctx->ws.fusion.fused_raw;
        int nraw = fuse_robust(views, np, tol, raw, NILM_FUSED_MAX_EVENTS);
        int nout = postprocess(p5, n5, p5_scale, dt5, t5_off, raw, nraw, t0, out, cap);
        return nout;
    }
    return -1;
}
