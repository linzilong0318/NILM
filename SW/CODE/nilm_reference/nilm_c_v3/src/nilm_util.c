#include "nilm_internal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static int cmp_float_asc(const void *a, const void *b)
{
    float x = *(const float *)a;
    float y = *(const float *)b;
    return (x > y) - (x < y);
}

static float median_sorted(const float *buf, int n)
{
    int mid = n / 2;
    if (n & 1) {
        return buf[mid];
    }
    return 0.5f * (buf[mid - 1] + buf[mid]);
}

float nilm_median_range(const float *x, int n, float *scratch)
{
    int i, j;
    if (n <= 0) {
        return 0.0f;
    }
    if (n == 1) {
        return x[0];
    }
    if (n == 2) {
        return 0.5f * (x[0] + x[1]);
    }
    if (n <= 64) {
        for (i = 0; i < n; ++i) {
            float v = x[i];
            j = i - 1;
            while (j >= 0 && scratch[j] > v) {
                scratch[j + 1] = scratch[j];
                --j;
            }
            scratch[j + 1] = v;
        }
        return median_sorted(scratch, n);
    }
    memcpy(scratch, x, (size_t)n * sizeof(float));
    qsort(scratch, (size_t)n, sizeof(float), cmp_float_asc);
    return median_sorted(scratch, n);
}

float nilm_estimate_noise(const float *x, int n, float *buf1, float *buf2)
{
    int i;
    int m;
    float med, mad, sigma;

    if (n < 11) {
        return 1.0f;
    }
    m = n - 1;
    for (i = 0; i < m; ++i) {
        buf1[i] = x[i + 1] - x[i];
    }
    med = nilm_median_range(buf1, m, buf2);
    for (i = 0; i < m; ++i) {
        buf1[i] = fabsf(buf1[i] - med);
    }
    mad = nilm_median_range(buf1, m, buf2);
    sigma = 1.4826f * mad / sqrtf(2.0f);
    return sigma < NILM_SIGMA_MIN ? NILM_SIGMA_MIN : sigma;
}

static float median5(float a, float b, float c, float d, float e)
{
    float v[5];
    int i, j;
    v[0] = a; v[1] = b; v[2] = c; v[3] = d; v[4] = e;
    for (i = 1; i < 5; ++i) {
        float t = v[i];
        j = i - 1;
        while (j >= 0 && v[j] > t) {
            v[j + 1] = v[j];
            --j;
        }
        v[j + 1] = t;
    }
    return v[2];
}

void nilm_despike(const float *x, float *out, int n)
{
    int i;
    for (i = 0; i < n; ++i) {
        int a = i - 2 < 0 ? 0 : i - 2;
        int b = i - 1 < 0 ? 0 : i - 1;
        int d = i + 1 >= n ? n - 1 : i + 1;
        int e = i + 2 >= n ? n - 1 : i + 2;
        float med = median5(x[a], x[b], x[i], x[d], x[e]);
        if (fabsf(x[i] - med) > fabsf(med) * 4.0f + 0.5f) {
            out[i] = med;
        } else {
            out[i] = x[i];
        }
    }
}
