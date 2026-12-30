/* nilm_knn.c —— 边端静态 kNN + 20 维含谐波相位守门（无 malloc） */
#include "nilm_knn.h"
#include "nilm_context.h"

#include <math.h>
#include <string.h>

#define KNN_K_MAX 32

const nilm_model_t *nilm_model_by_name(const char *name) {
    if (!name) return NULL;
    if (strcmp(name, "multiload") == 0 || strcmp(name, "steady_multiload") == 0 ||
        strcmp(name, "steady_multiload_compact") == 0 || strcmp(name, "nilm_model_multiload") == 0)
        return &nilm_model_multiload;
    if (strcmp(name, "all21") == 0 || strcmp(name, "steady_all21") == 0 ||
        strcmp(name, "steady_all21_compact") == 0 || strcmp(name, "nilm_model_all21") == 0)
        return &nilm_model_all21;
    if (strcmp(name, "phase20") == 0 || strcmp(name, "guard") == 0 ||
        strcmp(name, "steady_multiload_phase20") == 0 || strcmp(name, "nilm_model_guard_multiload") == 0)
        return &nilm_model_guard_multiload;
    return NULL;
}

static void copy_name(char *dst, const char *src) {
    if (!src) { dst[0] = '\0'; return; }
    strncpy(dst, src, NILM_NAME_LEN - 1);
    dst[NILM_NAME_LEN - 1] = '\0';
}

int nilm_knn_predict(const nilm_model_t *model,
                     const float features[NILM_FEATURES],
                     nilm_knn_result_t *out) {
    if (!model || !features || !out) return -1;
    memset(out, 0, sizeof(*out));
    int n_classes = model->n_classes, dim = model->dim, n_proto = model->n_proto, k = model->k;
    if (n_classes <= 0 || n_classes > NILM_MAX_CLASSES) return -1;
    if (dim <= 0 || dim > NILM_FEATURES || n_proto <= 0) return -1;
    if (k <= 0) k = 1;
    if (k > KNN_K_MAX) k = KNN_K_MAX;
    if (k > n_proto) k = n_proto;
    out->n_classes = n_classes;
    out->threshold = model->open_threshold;

    double z[NILM_FEATURES];
    for (int d = 0; d < dim; d++) {
        int idx = (int)model->selected_indices[d];
        if (idx < 0 || idx >= NILM_FEATURES) return -1;
        double f = (double)features[idx];
        /* 真实输入特征出现 NaN/Inf 时必须拒绝推理，不能静默填零。 */
        if (!isfinite(f)) return -1;
        double sc = (double)model->scaler_scale[d];
        if (!isfinite(sc) || fabs(sc) < 1e-15) return -1;
        double mu = (double)model->scaler_mean[d];
        if (!isfinite(mu)) return -1;
        z[d] = (f - mu) / sc;
    }

    double best_d2[KNN_K_MAX];
    int best_idx[KNN_K_MAX];
    for (int j = 0; j < k; j++) { best_d2[j] = 1e300; best_idx[j] = -1; }
    const float *proto = model->proto_scaled;
    for (int p = 0; p < n_proto; p++) {
        const float *row = proto + (size_t)p * (size_t)dim;
        double d2 = 0.0;
        for (int d = 0; d < dim; d++) {
            double diff = z[d] - (double)row[d];
            d2 += diff * diff;
        }
        if (d2 < 0.0) d2 = 0.0;
        /* 距离相等时保留更早的原型行（稳定排序），不以后到者替换。 */
        if (d2 > best_d2[k - 1]) continue;
        if (d2 == best_d2[k - 1] && best_idx[k - 1] >= 0 && p > best_idx[k - 1]) continue;
        int pos = k - 1;
        while (pos > 0 && (d2 < best_d2[pos - 1] ||
                           (d2 == best_d2[pos - 1] && p < best_idx[pos - 1]))) {
            best_d2[pos] = best_d2[pos - 1];
            best_idx[pos] = best_idx[pos - 1];
            pos--;
        }
        best_d2[pos] = d2;
        best_idx[pos] = p;
    }

    double prob[NILM_MAX_CLASSES];
    for (int c = 0; c < n_classes; c++) prob[c] = 0.0;
    double sum_d2 = 0.0;
    for (int j = 0; j < k; j++) {
        if (best_idx[j] < 0) continue;
        double dist = sqrt(best_d2[j] > 0.0 ? best_d2[j] : 0.0);
        double w = 1.0 / (dist + 1e-9);
        int lab = (int)model->proto_labels[best_idx[j]];
        if (lab >= 0 && lab < n_classes) prob[lab] += w;
        sum_d2 += best_d2[j];
    }
    double ps = 0.0;
    for (int c = 0; c < n_classes; c++) ps += prob[c];
    if (ps > 0.0) for (int c = 0; c < n_classes; c++) prob[c] /= ps;
    else for (int c = 0; c < n_classes; c++) prob[c] = 1.0 / (double)n_classes;
    int top1 = 0;
    for (int c = 1; c < n_classes; c++) if (prob[c] > prob[top1]) top1 = c;
    int top2 = top1;
    if (n_classes > 1 && n_proto > 1) {
        top2 = (top1 == 0) ? 1 : 0;
        for (int c = 0; c < n_classes; c++) {
            if (c == top1) continue;
            if (prob[c] > prob[top2]) top2 = c;
        }
    }
    for (int c = 0; c < n_classes; c++) out->probs[c] = (float)prob[c];
    out->top1_index = top1;
    out->top2_index = top2;
    copy_name(out->top1, model->classes[top1]);
    copy_name(out->top2, model->classes[top2]);
    out->confidence = (float)prob[top1];
    double mean_d2 = sum_d2 / (double)k;
    out->d2_topk_mean = (float)sqrt(mean_d2 > 0.0 ? mean_d2 : 0.0);
    out->d2_min = (float)sqrt(best_d2[0] > 0.0 ? best_d2[0] : 0.0);
    out->score = -out->d2_topk_mean;
    out->accepted = (out->score >= out->threshold) ? 1 : 0;
    out->base_accepted = out->accepted;
    out->guard_enabled = 0;
    return 0;
}

int nilm_knn_predict_guarded(const nilm_model_t *model,
                             const float features[NILM_FEATURES],
                             nilm_knn_result_t *out) {
    int rc = nilm_knn_predict(model, features, out);
    if (rc != 0) return rc;
    if (model == &nilm_model_multiload) {
        nilm_knn_result_t g;
        out->guard_enabled = 1;
        if (nilm_knn_predict(&nilm_model_guard_multiload, features, &g) != 0) {
            out->guard_accepted = 0;
            out->accepted = 0;
            out->base_accepted = 0;
            return -2;
        }
        out->guard_score = g.score;
        out->guard_threshold = g.threshold;
        out->guard_accepted = g.accepted;
        copy_name(out->guard_top1, g.top1);
        out->guard_top1_index = g.top1_index;
        out->accepted = out->base_accepted && g.accepted;
    }
    return 0;
}

int nilm_analyze_steady_ctx(const nilm_model_t *model,
                            int n, double v_scale, double i_scale,
                            nilm_knn_result_t *out) {
    if (!model || !out || n <= 0 || n > NILM_RAW_N) return -1;
    float feat[NILM_FEATURES];
    int rc = nilm_compact_extract_i16(g_nilm_ctx.io.raw.v, g_nilm_ctx.io.raw.i, n,
                                      v_scale, i_scale, feat);
    if (rc != 0) return rc;
    return nilm_knn_predict_guarded(model, feat, out);
}
