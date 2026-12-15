/*
 * TinyACL v3.0 — Bare-Metal C99 Implementation
 * Strictly ISO C99, zero heap allocation, hardware FP32 FPU friendly (Cortex-M4F / M7).
 */

#include "tinyacl_v3.h"

#include <math.h>
#include <string.h>

#define TINYACL_Q15_MAX 32767.0f
#define TINYACL_Q7_MAX  127.0f
#define TINYACL_EPS     1.0e-12f

static inline size_t low_idx(uint16_t i, uint16_t j) {
    return ((size_t)i * ((size_t)i + 1u)) / 2u + (size_t)j;
}

static inline int16_t quant_q15(float val, float scale) {
    float q = nearbyintf(val / scale);
    if (q > TINYACL_Q15_MAX) {
        return 32767;
    }
    if (q < -TINYACL_Q15_MAX) {
        return -32767;
    }
    return (int16_t)q;
}

static inline int8_t quant_q7(float val, float scale) {
    float q = nearbyintf(val / scale);
    if (q > TINYACL_Q7_MAX) {
        return 127;
    }
    if (q < -TINYACL_Q7_MAX) {
        return -127;
    }
    return (int8_t)q;
}

int tinyacl_init(tinyacl_state_t *st, uint16_t feat_dim, uint16_t num_classes, float c_q) {
    if (st == NULL || feat_dim == 0u || num_classes == 0u ||
        feat_dim > TINYACL_MAX_D || num_classes > TINYACL_MAX_K) {
        return -1;
    }
    memset(st, 0, sizeof(*st));
    st->feat_dim = feat_dim;
    st->num_classes = num_classes;
    st->c_q = c_q;
    st->scale_S = 1.0f;
    for (uint16_t c = 0u; c < num_classes; ++c) {
        st->scale_C[c] = 1.0f;
    }
    return 0;
}

static void requantize_scatter_q15(tinyacl_state_t *st, const float *L_fp32) {
    const size_t tri = TINYACL_TRI_LEN(st->feat_dim);
    float max_abs = TINYACL_EPS;
    for (size_t k = 0u; k < tri; ++k) {
        float a = fabsf(L_fp32[k]);
        if (a > max_abs) {
            max_abs = a;
        }
    }
    const float scale = max_abs / TINYACL_Q15_MAX;
    st->scale_S = scale;
    for (size_t k = 0u; k < tri; ++k) {
        st->S_q15[k] = quant_q15(L_fp32[k], scale);
    }
}

static void requantize_class_col_q7(tinyacl_state_t *st, uint16_t c, const float *col_fp32) {
    const uint16_t D = st->feat_dim;
    float max_abs = TINYACL_EPS;
    for (uint16_t i = 0u; i < D; ++i) {
        float a = fabsf(col_fp32[i]);
        if (a > max_abs) {
            max_abs = a;
        }
    }
    const float scale = max_abs / TINYACL_Q7_MAX;
    st->scale_C[c] = scale;
    int8_t *dst = &st->C_q7[(size_t)c * (size_t)D];
    for (uint16_t i = 0u; i < D; ++i) {
        dst[i] = quant_q7(col_fp32[i], scale);
    }
}

int tinyacl_update_batch(
    tinyacl_state_t *st,
    tinyacl_workspace_t *ws,
    const float *feats,
    const int32_t *labels,
    uint32_t batch_size
) {
    if (st == NULL || ws == NULL || feats == NULL || labels == NULL) {
        return -1;
    }
    if (batch_size == 0u) {
        return 0;
    }

    const uint16_t D = st->feat_dim;
    const uint16_t K = st->num_classes;
    const size_t tri = TINYACL_TRI_LEN(D);

    /* 1. Unpack existing Q15 scatter into FP32 workspace */
    for (size_t k = 0u; k < tri; ++k) {
        ws->L_packed[k] = (float)st->S_q15[k] * st->scale_S;
    }

    /* 2. Chan/Welford exact PSD scatter accumulation per present class */
    for (uint16_t c = 0u; c < K; ++c) {
        uint32_t m_c = 0u;
        for (uint16_t i = 0u; i < D; ++i) {
            ws->tmp_a[i] = 0.0f; /* batch sum -> batch mean */
        }
        for (uint32_t n = 0u; n < batch_size; ++n) {
            if (labels[n] == (int32_t)c) {
                const float *z = &feats[(size_t)n * (size_t)D];
                for (uint16_t i = 0u; i < D; ++i) {
                    ws->tmp_a[i] += z[i];
                }
                m_c++;
            }
        }
        if (m_c == 0u) {
            continue;
        }

        const float inv_mc = 1.0f / (float)m_c;
        for (uint16_t i = 0u; i < D; ++i) {
            ws->tmp_b[i] = ws->tmp_a[i] * inv_mc; /* mean_batch */
        }

        /* Within-batch centered outer products: sum (z - mean_batch)(z - mean_batch)^T */
        for (uint32_t n = 0u; n < batch_size; ++n) {
            if (labels[n] == (int32_t)c) {
                const float *z = &feats[(size_t)n * (size_t)D];
                for (uint16_t i = 0u; i < D; ++i) {
                    ws->tmp_c[i] = z[i] - ws->tmp_b[i];
                }
                for (uint16_t i = 0u; i < D; ++i) {
                    const float di = ws->tmp_c[i];
                    size_t row_off = ((size_t)i * ((size_t)i + 1u)) / 2u;
                    for (uint16_t j = 0u; j <= i; ++j) {
                        ws->L_packed[row_off + (size_t)j] += di * ws->tmp_c[j];
                    }
                }
            }
        }

        /* Cross-batch PSD merge term if class c was previously seen */
        const uint32_t n_old = st->counts[c];
        const int8_t *c_col_q7 = &st->C_q7[(size_t)c * (size_t)D];
        if (n_old > 0u) {
            const float inv_nold = 1.0f / (float)n_old;
            const float coeff = ((float)n_old * (float)m_c) / ((float)n_old + (float)m_c);
            for (uint16_t i = 0u; i < D; ++i) {
                float c_old_i = (float)c_col_q7[i] * st->scale_C[c];
                float mu_old_i = c_old_i * inv_nold;
                ws->tmp_c[i] = ws->tmp_b[i] - mu_old_i;
                ws->tmp_a[i] = c_old_i + ws->tmp_a[i]; /* new C sum */
            }
            for (uint16_t i = 0u; i < D; ++i) {
                const float di = coeff * ws->tmp_c[i];
                size_t row_off = ((size_t)i * ((size_t)i + 1u)) / 2u;
                for (uint16_t j = 0u; j <= i; ++j) {
                    ws->L_packed[row_off + (size_t)j] += di * ws->tmp_c[j];
                }
            }
        }

        /* Re-quantize per-class Q7 prototype sum column */
        requantize_class_col_q7(st, c, ws->tmp_a);
        st->counts[c] = n_old + m_c;
    }

    st->n_total += batch_size;

    /* 3. Re-quantize accumulated scatter back to Q15 */
    requantize_scatter_q15(st, ws->L_packed);
    return 0;
}

int tinyacl_update_sample(
    tinyacl_state_t *st,
    tinyacl_workspace_t *ws,
    const float *feat,
    int32_t label
) {
    return tinyacl_update_batch(st, ws, feat, &label, 1u);
}

static int packed_cholesky_inplace(float *L, uint16_t D) {
    for (uint16_t i = 0u; i < D; ++i) {
        const size_t row_i = ((size_t)i * ((size_t)i + 1u)) / 2u;
        for (uint16_t j = 0u; j <= i; ++j) {
            const size_t row_j = ((size_t)j * ((size_t)j + 1u)) / 2u;
            float sum = L[row_i + (size_t)j];
            for (uint16_t k = 0u; k < j; ++k) {
                sum -= L[row_i + (size_t)k] * L[row_j + (size_t)k];
            }
            if (i == j) {
                if (sum <= TINYACL_EPS) {
                    return -1;
                }
                L[row_i + (size_t)i] = sqrtf(sum);
            } else {
                L[row_i + (size_t)j] = sum / L[row_j + (size_t)j];
            }
        }
    }
    return 0;
}

static void packed_cholesky_solve_inplace(const float *L, float *x, uint16_t D) {
    /* Forward substitution: L y = x */
    for (uint16_t i = 0u; i < D; ++i) {
        const size_t row_i = ((size_t)i * ((size_t)i + 1u)) / 2u;
        float sum = x[i];
        for (uint16_t j = 0u; j < i; ++j) {
            sum -= L[row_i + (size_t)j] * x[j];
        }
        x[i] = sum / L[row_i + (size_t)i];
    }
    /* Backward substitution: L^T w = y */
    for (int32_t i = (int32_t)D - 1; i >= 0; --i) {
        const uint16_t ui = (uint16_t)i;
        float sum = x[ui];
        for (uint16_t j = ui + 1u; j < D; ++j) {
            sum -= L[low_idx(j, ui)] * x[j];
        }
        x[ui] = sum / L[low_idx(ui, ui)];
    }
}

static void load_shrunk_cov(const tinyacl_state_t *st, float *L_out, float alpha) {
    const uint16_t D = st->feat_dim;
    const float scale_over_n = st->scale_S / (float)(st->n_total > 0u ? st->n_total : 1u);
    for (uint16_t i = 0u; i < D; ++i) {
        const size_t row_i = ((size_t)i * ((size_t)i + 1u)) / 2u;
        for (uint16_t j = 0u; j < i; ++j) {
            L_out[row_i + (size_t)j] = (float)st->S_q15[row_i + (size_t)j] * scale_over_n;
        }
        L_out[row_i + (size_t)i] = (float)st->S_q15[row_i + (size_t)i] * scale_over_n + alpha;
    }
}

int tinyacl_consolidate(
    tinyacl_state_t *st,
    tinyacl_workspace_t *ws,
    tinyacl_emit_col_fn emit_cb,
    void *user_ctx,
    tinyacl_solve_info_t *info_out
) {
    if (st == NULL || ws == NULL || st->n_total == 0u) {
        return -1;
    }

    const uint16_t D = st->feat_dim;
    const uint16_t K = st->num_classes;
    const float p = (float)D;
    const float n_f = (float)st->n_total;
    const float scale_over_n = st->scale_S / n_f;

    /* 1. Compute tr(S) and tr(S^2) = ||S||_F^2 in one packed pass (0 extra SRAM) */
    double tr_s = 0.0;
    double tr_s2 = 0.0;
    for (uint16_t i = 0u; i < D; ++i) {
        const size_t row_i = ((size_t)i * ((size_t)i + 1u)) / 2u;
        for (uint16_t j = 0u; j < i; ++j) {
            double v = (double)st->S_q15[row_i + (size_t)j] * (double)scale_over_n;
            tr_s2 += 2.0 * v * v;
        }
        double d = (double)st->S_q15[row_i + (size_t)i] * (double)scale_over_n;
        tr_s += d;
        tr_s2 += d * d;
    }
    if (tr_s < (double)TINYACL_EPS) {
        tr_s = (double)TINYACL_EPS;
    }
    if (tr_s2 < (double)TINYACL_EPS) {
        tr_s2 = (double)TINYACL_EPS;
    }

    /* 2. Closed-form OAS shrinkage + Wigner Q15 quantization noise floor */
    const double dp = (double)p;
    const double dn = (n_f > 2.0f) ? (double)n_f : 2.0;
    const double num = (1.0 - 2.0 / dp) * tr_s2 + tr_s * tr_s;
    double diff_tr = tr_s2 - (tr_s * tr_s) / dp;
    if (diff_tr < (double)TINYACL_EPS) {
        diff_tr = (double)TINYACL_EPS;
    }
    const double den = (dn + 1.0 - 2.0 / dp) * diff_tr;
    double rho = num / den;
    if (rho < 0.0) {
        rho = 0.0;
    }
    if (rho > 0.999) {
        rho = 0.999;
    }
    const float alpha_oas = (float)((rho / (1.0 - rho)) * (tr_s / dp));
    const float alpha_quant = st->c_q * sqrtf(p / 3.0f) * scale_over_n;
    const float alpha_eff = alpha_oas + alpha_quant;

    /* 3. Load S + alpha_eff * I and run in-place packed FP32 Cholesky (with defensive jitter retry) */
    uint32_t retries = 0u;
    float jitter = 0.0f;
    int chol_ok = -1;
    for (uint32_t attempt = 0u; attempt < 8u; ++attempt) {
        load_shrunk_cov(st, ws->L_packed, alpha_eff + jitter);
        if (packed_cholesky_inplace(ws->L_packed, D) == 0) {
            chol_ok = 0;
            break;
        }
        retries++;
        jitter = (jitter == 0.0f) ? fmaxf(1.0e-5f, alpha_eff * 0.5f) : (jitter * 4.0f);
    }
    if (chol_ok != 0) {
        return -2;
    }

    if (info_out != NULL) {
        info_out->alpha_oas = alpha_oas;
        info_out->alpha_quant = alpha_quant;
        info_out->alpha_eff = alpha_eff + jitter;
        info_out->chol_retries = retries;
    }

    /* 4. Column-by-column streaming solve (only 1 column in SRAM at a time) */
    for (uint16_t c = 0u; c < K; ++c) {
        if (st->counts[c] == 0u) {
            st->bias[c] = 0.0f;
            if (emit_cb != NULL) {
                memset(ws->tmp_a, 0, (size_t)D * sizeof(float));
                emit_cb(c, ws->tmp_a, 0.0f, D, user_ctx);
            }
            continue;
        }
        const int8_t *c_col = &st->C_q7[(size_t)c * (size_t)D];
        const float sc = st->scale_C[c] / (float)st->counts[c];
        for (uint16_t i = 0u; i < D; ++i) {
            const float mu_i = (float)c_col[i] * sc;
            ws->tmp_c[i] = mu_i; /* keep mu_c for bias */
            ws->tmp_a[i] = mu_i; /* solved in-place to w_c */
        }

        packed_cholesky_solve_inplace(ws->L_packed, ws->tmp_a, D);

        float dot = 0.0f;
        for (uint16_t i = 0u; i < D; ++i) {
            dot += ws->tmp_c[i] * ws->tmp_a[i];
        }
        const float bias_c = -0.5f * dot;
        st->bias[c] = bias_c;

        if (emit_cb != NULL) {
            emit_cb(c, ws->tmp_a, bias_c, D, user_ctx);
        }
    }

    return 0;
}

int32_t tinyacl_predict_one(
    const tinyacl_state_t *st,
    const float *W_cols,
    const float *feat,
    float *logits_out
) {
    const uint16_t D = st->feat_dim;
    const uint16_t K = st->num_classes;
    int32_t best_c = -1;
    float best_val = -1.0e30f;

    for (uint16_t c = 0u; c < K; ++c) {
        float val;
        if (st->counts[c] == 0u) {
            val = -1.0e9f;
        } else {
            const float *wc = &W_cols[(size_t)c * (size_t)D];
            float acc = st->bias[c];
            for (uint16_t i = 0u; i < D; ++i) {
                acc += feat[i] * wc[i];
            }
            val = acc;
        }
        if (logits_out != NULL) {
            logits_out[c] = val;
        }
        if (val > best_val) {
            best_val = val;
            best_c = (int32_t)c;
        }
    }
    return best_c;
}

uint32_t tinyacl_crc32(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0u; i < len; ++i) {
        crc ^= (uint32_t)p[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = (uint32_t)-(int32_t)(crc & 1u);
            crc = (crc >> 1u) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

void tinyacl_make_flash_header(
    const tinyacl_state_t *st,
    uint32_t generation,
    tinyacl_flash_header_t *hdr_out
) {
    hdr_out->magic = TINYACL_FLASH_MAGIC;
    hdr_out->generation = generation;
    hdr_out->payload_bytes = (uint32_t)sizeof(tinyacl_state_t);
    hdr_out->crc32 = tinyacl_crc32(st, sizeof(tinyacl_state_t));
}

int tinyacl_verify_flash_record(
    const tinyacl_flash_header_t *hdr,
    const tinyacl_state_t *st
) {
    if (hdr == NULL || st == NULL) {
        return 0;
    }
    if (hdr->magic != TINYACL_FLASH_MAGIC ||
        hdr->payload_bytes != (uint32_t)sizeof(tinyacl_state_t)) {
        return 0;
    }
    return (tinyacl_crc32(st, sizeof(tinyacl_state_t)) == hdr->crc32) ? 1 : 0;
}
