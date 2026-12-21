/*
 * TinyACL v3.0 — Bare-Metal C99 Implementation (Gate R56-B / R3-C)
 * Strictly ISO C99, zero heap allocation, hardware FP32 FPU friendly (Cortex-M4F / M7).
 * Supports Q15/Q7 covariance (`TINYACL_COV_BITS`), Q7/Q15 prototypes (`TINYACL_PROTO_BITS`),
 * Cumulative Wigner QA-OAS-Cum (`TINYACL_USE_CUM_WIGNER`, +4 B scalar `sum_delta2`), and
 * tear-safe Dual-Sector A/B Ping-Pong NOR Flash persistence with zero-W-RAM XIP inference.
 */

#include "tinyacl_v3.h"

#include <math.h>
#include <string.h>

#define TINYACL_Q15_MAX 32767.0f
#define TINYACL_Q7_MAX  127.0f
#define TINYACL_EPS     1.0e-12f

#if TINYACL_COV_BITS == 15
#define TINYACL_COV_QMAX TINYACL_Q15_MAX
#else
#define TINYACL_COV_QMAX TINYACL_Q7_MAX
#endif

#if TINYACL_PROTO_BITS == 15
#define TINYACL_PROTO_QMAX TINYACL_Q15_MAX
#else
#define TINYACL_PROTO_QMAX TINYACL_Q7_MAX
#endif

/* Compile-time ISO C99 guard: flash header must stay exactly 32 B (2 x 128-bit H7 flash words) */
typedef char tinyacl_hdr_size_guard_[(sizeof(tinyacl_flash_header_t) == 32u) ? 1 : -1];

static inline size_t low_idx(uint16_t i, uint16_t j) {
    return ((size_t)i * ((size_t)i + 1u)) / 2u + (size_t)j;
}

#if (TINYACL_COV_BITS == 15) || (TINYACL_PROTO_BITS == 15)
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
#endif

#if (TINYACL_COV_BITS == 7) || (TINYACL_PROTO_BITS == 7)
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
#endif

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
    st->sum_delta2 = 0.0f;
    for (uint16_t c = 0u; c < num_classes; ++c) {
        st->scale_C[c] = 1.0f;
    }
    return 0;
}

static void requantize_scatter(tinyacl_state_t *st, const float *L_fp32) {
    const size_t tri = TINYACL_TRI_LEN(st->feat_dim);
    float max_abs = TINYACL_EPS;
    for (size_t k = 0u; k < tri; ++k) {
        float a = fabsf(L_fp32[k]);
        if (a > max_abs) {
            max_abs = a;
        }
    }
    const float scale = max_abs / TINYACL_COV_QMAX;
    st->scale_S = scale;
    st->sum_delta2 += scale * scale;
#if TINYACL_COV_BITS == 15
    for (size_t k = 0u; k < tri; ++k) {
        st->S_cov[k] = quant_q15(L_fp32[k], scale);
    }
#else
    for (size_t k = 0u; k < tri; ++k) {
        st->S_cov[k] = quant_q7(L_fp32[k], scale);
    }
#endif
}

static void requantize_class_col(tinyacl_state_t *st, uint16_t c, const float *col_fp32) {
    const uint16_t D = st->feat_dim;
    float max_abs = TINYACL_EPS;
    for (uint16_t i = 0u; i < D; ++i) {
        float a = fabsf(col_fp32[i]);
        if (a > max_abs) {
            max_abs = a;
        }
    }
    const float scale = max_abs / TINYACL_PROTO_QMAX;
    st->scale_C[c] = scale;
#if TINYACL_PROTO_BITS == 15
    int16_t *dst = &st->C_proto[(size_t)c * (size_t)D];
    for (uint16_t i = 0u; i < D; ++i) {
        dst[i] = quant_q15(col_fp32[i], scale);
    }
#else
    int8_t *dst = &st->C_proto[(size_t)c * (size_t)D];
    for (uint16_t i = 0u; i < D; ++i) {
        dst[i] = quant_q7(col_fp32[i], scale);
    }
#endif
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

    /* 1. Unpack existing Q15/Q7 scatter into FP32 workspace */
    for (size_t k = 0u; k < tri; ++k) {
        ws->L_packed[k] = (float)st->S_cov[k] * st->scale_S;
    }

    /* 2. Chan/Welford exact PSD scatter accumulation per present class */
    for (uint16_t c = 0u; c < K; ++c) {
        uint32_t m_c = 0u;
        for (uint16_t i = 0u; i < D; ++i) {
            ws->tmp_a[i] = 0.0f;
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
            ws->tmp_b[i] = ws->tmp_a[i] * inv_mc;
        }

        /* Within-batch centered outer products */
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
        if (n_old > 0u) {
            const float inv_nold = 1.0f / (float)n_old;
            const float coeff = ((float)n_old * (float)m_c) / ((float)n_old + (float)m_c);
            const size_t col_base = (size_t)c * (size_t)D;
            for (uint16_t i = 0u; i < D; ++i) {
                float c_old_i = (float)st->C_proto[col_base + (size_t)i] * st->scale_C[c];
                float mu_old_i = c_old_i * inv_nold;
                ws->tmp_c[i] = ws->tmp_b[i] - mu_old_i;
                ws->tmp_a[i] = c_old_i + ws->tmp_a[i];
            }
            for (uint16_t i = 0u; i < D; ++i) {
                const float di = coeff * ws->tmp_c[i];
                size_t row_off = ((size_t)i * ((size_t)i + 1u)) / 2u;
                for (uint16_t j = 0u; j <= i; ++j) {
                    ws->L_packed[row_off + (size_t)j] += di * ws->tmp_c[j];
                }
            }
        }

        requantize_class_col(st, c, ws->tmp_a);
        st->counts[c] = n_old + m_c;
    }

    st->n_total += batch_size;
    requantize_scatter(st, ws->L_packed);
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

int tinyacl_update_batch_i8(
    tinyacl_state_t *st,
    tinyacl_workspace_t *ws,
    const int8_t *feats_i8,
    const float *feat_scales,
    const uint8_t *labels,
    uint32_t batch_size
) {
    if (st == NULL || ws == NULL || feats_i8 == NULL || feat_scales == NULL || labels == NULL) {
        return -1;
    }
    if (batch_size == 0u) {
        return 0;
    }

    const uint16_t D = st->feat_dim;
    const uint16_t K = st->num_classes;
    const size_t tri = TINYACL_TRI_LEN(D);

    /* 1. Unpack existing Q15/Q7 scatter into FP32 workspace */
    for (size_t k = 0u; k < tri; ++k) {
        ws->L_packed[k] = (float)st->S_cov[k] * st->scale_S;
    }

    /* 2. Chan/Welford exact PSD scatter accumulation directly from INT8 features */
    for (uint16_t c = 0u; c < K; ++c) {
        uint32_t m_c = 0u;
        for (uint16_t i = 0u; i < D; ++i) {
            ws->tmp_a[i] = 0.0f;
        }
        for (uint32_t n = 0u; n < batch_size; ++n) {
            if ((uint16_t)labels[n] == c) {
                const int8_t *zq = &feats_i8[(size_t)n * (size_t)D];
                const float sc = feat_scales[n];
                for (uint16_t i = 0u; i < D; ++i) {
                    ws->tmp_a[i] += (float)zq[i] * sc;
                }
                m_c++;
            }
        }
        if (m_c == 0u) {
            continue;
        }

        const float inv_mc = 1.0f / (float)m_c;
        for (uint16_t i = 0u; i < D; ++i) {
            ws->tmp_b[i] = ws->tmp_a[i] * inv_mc;
        }

        /* Within-batch centered outer products */
        for (uint32_t n = 0u; n < batch_size; ++n) {
            if ((uint16_t)labels[n] == c) {
                const int8_t *zq = &feats_i8[(size_t)n * (size_t)D];
                const float sc = feat_scales[n];
                for (uint16_t i = 0u; i < D; ++i) {
                    ws->tmp_c[i] = ((float)zq[i] * sc) - ws->tmp_b[i];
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
        if (n_old > 0u) {
            const float inv_nold = 1.0f / (float)n_old;
            const float coeff = ((float)n_old * (float)m_c) / ((float)n_old + (float)m_c);
            const size_t col_base = (size_t)c * (size_t)D;
            for (uint16_t i = 0u; i < D; ++i) {
                float c_old_i = (float)st->C_proto[col_base + (size_t)i] * st->scale_C[c];
                float mu_old_i = c_old_i * inv_nold;
                ws->tmp_c[i] = ws->tmp_b[i] - mu_old_i;
                ws->tmp_a[i] = c_old_i + ws->tmp_a[i];
            }
            for (uint16_t i = 0u; i < D; ++i) {
                const float di = coeff * ws->tmp_c[i];
                size_t row_off = ((size_t)i * ((size_t)i + 1u)) / 2u;
                for (uint16_t j = 0u; j <= i; ++j) {
                    ws->L_packed[row_off + (size_t)j] += di * ws->tmp_c[j];
                }
            }
        }

        requantize_class_col(st, c, ws->tmp_a);
        st->counts[c] = n_old + m_c;
    }

    st->n_total += batch_size;
    requantize_scatter(st, ws->L_packed);
    return 0;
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
    for (uint16_t i = 0u; i < D; ++i) {
        const size_t row_i = ((size_t)i * ((size_t)i + 1u)) / 2u;
        float sum = x[i];
        for (uint16_t j = 0u; j < i; ++j) {
            sum -= L[row_i + (size_t)j] * x[j];
        }
        x[i] = sum / L[row_i + (size_t)i];
    }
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
            L_out[row_i + (size_t)j] = (float)st->S_cov[row_i + (size_t)j] * scale_over_n;
        }
        L_out[row_i + (size_t)i] = (float)st->S_cov[row_i + (size_t)i] * scale_over_n + alpha;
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
            double v = (double)st->S_cov[row_i + (size_t)j] * (double)scale_over_n;
            tr_s2 += 2.0 * v * v;
        }
        double d = (double)st->S_cov[row_i + (size_t)i] * (double)scale_over_n;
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
#if TINYACL_USE_CUM_WIGNER
    const float alpha_quant = st->c_q * sqrtf(p / 3.0f) * (sqrtf(st->sum_delta2) / n_f);
#else
    const float alpha_quant = st->c_q * sqrtf(p / 3.0f) * scale_over_n;
#endif
    const float alpha_eff = alpha_oas + alpha_quant;

    /* 3. Load S + alpha_eff * I and run in-place packed FP32 Cholesky */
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
        const size_t col_base = (size_t)c * (size_t)D;
        const float sc = st->scale_C[c] / (float)st->counts[c];
        for (uint16_t i = 0u; i < D; ++i) {
            const float mu_i = (float)st->C_proto[col_base + (size_t)i] * sc;
            ws->tmp_c[i] = mu_i;
            ws->tmp_a[i] = mu_i;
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

int32_t tinyacl_predict_one_i8(
    const tinyacl_state_t *st,
    const float *W_cols,
    const int8_t *feat_i8,
    float feat_scale,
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
            float dot = 0.0f;
            for (uint16_t i = 0u; i < D; ++i) {
                dot += (float)feat_i8[i] * wc[i];
            }
            val = st->bias[c] + dot * feat_scale;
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

/* ============================================================================
 * Dual-Sector A/B Ping-Pong NOR Flash Persistence (Zero-W-RAM Streaming + XIP)
 * ============================================================================ */

uint32_t tinyacl_flash_state_offset(void) {
    return (uint32_t)TINYACL_ALIGN16(sizeof(tinyacl_flash_header_t));
}

uint32_t tinyacl_flash_w_offset(void) {
    return tinyacl_flash_state_offset() + (uint32_t)TINYACL_ALIGN16(sizeof(tinyacl_state_t));
}

uint32_t tinyacl_flash_required_slot_bytes(uint16_t feat_dim, uint16_t num_classes) {
    uint32_t w_bytes = (uint32_t)feat_dim * (uint32_t)num_classes * (uint32_t)sizeof(float);
    return tinyacl_flash_w_offset() + (uint32_t)TINYACL_ALIGN16(w_bytes);
}

int tinyacl_flash_verify_slot(
    const tinyacl_flash_hal_t *hal,
    uint8_t slot_id,
    tinyacl_flash_header_t *hdr_out
) {
    if (hal == NULL || hal->map_read == NULL || slot_id > 1u) {
        return 0;
    }
    const void *hdr_ptr = hal->map_read(slot_id, 0u, hal->hal_ctx);
    if (hdr_ptr == NULL) {
        return 0;
    }
    tinyacl_flash_header_t hdr;
    memcpy(&hdr, hdr_ptr, sizeof(hdr));
    if (hdr.magic != TINYACL_FLASH_MAGIC ||
        hdr.commit_magic != TINYACL_COMMIT_MAGIC ||
        hdr.state_bytes != (uint32_t)sizeof(tinyacl_state_t) ||
        hdr.format_bits != (uint32_t)TINYACL_FORMAT_TAG ||
        hdr.generation == 0u) {
        return 0;
    }
    const uint32_t st_off = tinyacl_flash_state_offset();
    const uint32_t w_off = tinyacl_flash_w_offset();
    if (w_off + hdr.w_bytes > hal->slot_size_bytes) {
        return 0;
    }
    const void *st_ptr = hal->map_read(slot_id, st_off, hal->hal_ctx);
    const void *w_ptr = hal->map_read(slot_id, w_off, hal->hal_ctx);
    if (st_ptr == NULL || w_ptr == NULL) {
        return 0;
    }
    if (tinyacl_crc32(st_ptr, hdr.state_bytes) != hdr.state_crc32) {
        return 0;
    }
    if (hdr.w_bytes > 0u && tinyacl_crc32(w_ptr, hdr.w_bytes) != hdr.w_crc32) {
        return 0;
    }
    if (hdr_out != NULL) {
        *hdr_out = hdr;
    }
    return 1;
}

int tinyacl_flash_recover(
    const tinyacl_flash_hal_t *hal,
    tinyacl_state_t *st_out,
    uint8_t *active_slot_out,
    uint32_t *generation_out,
    const float **w_xip_out
) {
    tinyacl_flash_header_t h0, h1;
    memset(&h0, 0, sizeof(h0));
    memset(&h1, 0, sizeof(h1));
    int v0 = tinyacl_flash_verify_slot(hal, 0u, &h0);
    int v1 = tinyacl_flash_verify_slot(hal, 1u, &h1);
    if (!v0 && !v1) {
        return -1;
    }
    uint8_t best_slot = 0u;
    tinyacl_flash_header_t best_hdr;
    if (v0 && (!v1 || h0.generation >= h1.generation)) {
        best_slot = 0u;
        best_hdr = h0;
    } else {
        best_slot = 1u;
        best_hdr = h1;
    }
    if (st_out != NULL) {
        const void *st_ptr = hal->map_read(best_slot, tinyacl_flash_state_offset(), hal->hal_ctx);
        if (st_ptr == NULL) {
            return -2;
        }
        memcpy(st_out, st_ptr, sizeof(tinyacl_state_t));
    }
    if (active_slot_out != NULL) {
        *active_slot_out = best_slot;
    }
    if (generation_out != NULL) {
        *generation_out = best_hdr.generation;
    }
    if (w_xip_out != NULL) {
        *w_xip_out = (const float *)hal->map_read(best_slot, tinyacl_flash_w_offset(), hal->hal_ctx);
    }
    return 0;
}

/* Streaming Flash writer context (stages unaligned tails into a tiny 16-byte Flash word!) */
typedef struct {
    const tinyacl_flash_hal_t *hal;
    uint8_t  slot_id;
    uint32_t cur_offset;
    uint8_t  word_buf[16];
    uint32_t word_fill;
    int      error;
} flash_stream_ctx_t;

static void flash_stream_write(flash_stream_ctx_t *ctx, const uint8_t *src, size_t len) {
    if (ctx->error != 0) {
        return;
    }
    const uint32_t align = (ctx->hal->write_align_bytes > 0u && ctx->hal->write_align_bytes <= 16u)
                           ? ctx->hal->write_align_bytes
                           : 16u;
    size_t pos = 0u;
    while (pos < len) {
        uint32_t take = align - ctx->word_fill;
        if ((size_t)take > (len - pos)) {
            take = (uint32_t)(len - pos);
        }
        memcpy(&ctx->word_buf[ctx->word_fill], &src[pos], take);
        ctx->word_fill += take;
        pos += take;
        if (ctx->word_fill == align) {
            if (ctx->hal->program(ctx->slot_id, ctx->cur_offset, ctx->word_buf, align, ctx->hal->hal_ctx) != 0) {
                ctx->error = -1;
                return;
            }
            ctx->cur_offset += align;
            ctx->word_fill = 0u;
        }
    }
}

static void flash_stream_flush(flash_stream_ctx_t *ctx) {
    if (ctx->error != 0 || ctx->word_fill == 0u) {
        return;
    }
    const uint32_t align = (ctx->hal->write_align_bytes > 0u && ctx->hal->write_align_bytes <= 16u)
                           ? ctx->hal->write_align_bytes
                           : 16u;
    while (ctx->word_fill < align) {
        ctx->word_buf[ctx->word_fill++] = 0xFFu;
    }
    if (ctx->hal->program(ctx->slot_id, ctx->cur_offset, ctx->word_buf, align, ctx->hal->hal_ctx) != 0) {
        ctx->error = -1;
        return;
    }
    ctx->cur_offset += align;
    ctx->word_fill = 0u;
}

static void flash_emit_w_col_cb(
    uint16_t class_id,
    const float *w_col,
    float bias_c,
    uint16_t feat_dim,
    void *user_ctx
) {
    (void)class_id;
    (void)bias_c;
    flash_stream_ctx_t *ctx = (flash_stream_ctx_t *)user_ctx;
    flash_stream_write(ctx, (const uint8_t *)w_col, (size_t)feat_dim * sizeof(float));
}

int tinyacl_flash_consolidate_and_commit(
    tinyacl_state_t *st,
    tinyacl_workspace_t *ws,
    const tinyacl_flash_hal_t *hal,
    tinyacl_solve_info_t *info_out,
    uint8_t *committed_slot_out,
    uint32_t *generation_out,
    const float **w_xip_out
) {
    if (st == NULL || ws == NULL || hal == NULL ||
        hal->erase_slot == NULL || hal->program == NULL || hal->map_read == NULL) {
        return -1;
    }
    const uint32_t req_bytes = tinyacl_flash_required_slot_bytes(st->feat_dim, st->num_classes);
    if (req_bytes > hal->slot_size_bytes) {
        return -2;
    }

    /* 1. Determine inactive Ping-Pong slot & next generation */
    uint8_t prev_slot = 1u;
    uint32_t prev_gen = 0u;
    if (tinyacl_flash_recover(hal, NULL, &prev_slot, &prev_gen, NULL) != 0) {
        prev_slot = 1u;
        prev_gen = 0u;
    }
    const uint8_t target_slot = (prev_slot == 0u) ? 1u : 0u;
    const uint32_t next_gen = prev_gen + 1u;

    /* 2. Erase ONLY the inactive Ping-Pong slot (active slot stays untouched until commit!) */
    if (hal->erase_slot(target_slot, hal->hal_ctx) != 0) {
        return -3;
    }

    /* 3. Run consolidation and stream W columns directly to Flash (ZERO W RAM buffer!) */
    flash_stream_ctx_t w_stream;
    memset(&w_stream, 0, sizeof(w_stream));
    w_stream.hal = hal;
    w_stream.slot_id = target_slot;
    w_stream.cur_offset = tinyacl_flash_w_offset();

    if (tinyacl_consolidate(st, ws, flash_emit_w_col_cb, &w_stream, info_out) != 0) {
        return -4;
    }
    flash_stream_flush(&w_stream);
    if (w_stream.error != 0) {
        return -5;
    }

    /* 4. Program updated persistent tinyacl_state_t (including newly solved st->bias[]) */
    flash_stream_ctx_t st_stream;
    memset(&st_stream, 0, sizeof(st_stream));
    st_stream.hal = hal;
    st_stream.slot_id = target_slot;
    st_stream.cur_offset = tinyacl_flash_state_offset();
    flash_stream_write(&st_stream, (const uint8_t *)st, sizeof(tinyacl_state_t));
    flash_stream_flush(&st_stream);
    if (st_stream.error != 0) {
        return -6;
    }

    /* 5. Read back directly from Flash XIP to compute true post-program CRC32 */
    const uint32_t w_bytes = (uint32_t)st->num_classes * (uint32_t)st->feat_dim * (uint32_t)sizeof(float);
    const void *st_xip = hal->map_read(target_slot, tinyacl_flash_state_offset(), hal->hal_ctx);
    const void *w_xip = hal->map_read(target_slot, tinyacl_flash_w_offset(), hal->hal_ctx);
    if (st_xip == NULL || w_xip == NULL) {
        return -7;
    }

    tinyacl_flash_header_t hdr;
    hdr.magic = TINYACL_FLASH_MAGIC;
    hdr.generation = next_gen;
    hdr.state_bytes = (uint32_t)sizeof(tinyacl_state_t);
    hdr.w_bytes = w_bytes;
    hdr.state_crc32 = tinyacl_crc32(st_xip, hdr.state_bytes);
    hdr.w_crc32 = tinyacl_crc32(w_xip, hdr.w_bytes);
    hdr.commit_magic = TINYACL_COMMIT_MAGIC;
    hdr.format_bits = (uint32_t)TINYACL_FORMAT_TAG;

    /* 6. Atomic commit: program 32-byte header LAST */
    if (hal->program(target_slot, 0u, &hdr, (uint32_t)sizeof(hdr), hal->hal_ctx) != 0) {
        return -8;
    }

    /* 7. Final post-commit verification */
    if (!tinyacl_flash_verify_slot(hal, target_slot, NULL)) {
        return -9;
    }

    if (committed_slot_out != NULL) {
        *committed_slot_out = target_slot;
    }
    if (generation_out != NULL) {
        *generation_out = next_gen;
    }
    if (w_xip_out != NULL) {
        *w_xip_out = (const float *)w_xip;
    }
    return 0;
}

void tinyacl_make_flash_header(
    const tinyacl_state_t *st,
    uint32_t generation,
    tinyacl_flash_header_t *hdr_out
) {
    hdr_out->magic = TINYACL_FLASH_MAGIC;
    hdr_out->generation = generation;
    hdr_out->state_bytes = (uint32_t)sizeof(tinyacl_state_t);
    hdr_out->w_bytes = 0u;
    hdr_out->state_crc32 = tinyacl_crc32(st, sizeof(tinyacl_state_t));
    hdr_out->w_crc32 = 0u;
    hdr_out->commit_magic = TINYACL_COMMIT_MAGIC;
    hdr_out->format_bits = (uint32_t)TINYACL_FORMAT_TAG;
}

int tinyacl_verify_flash_record(
    const tinyacl_flash_header_t *hdr,
    const tinyacl_state_t *st
) {
    if (hdr == NULL || st == NULL) {
        return 0;
    }
    if (hdr->magic != TINYACL_FLASH_MAGIC ||
        hdr->commit_magic != TINYACL_COMMIT_MAGIC ||
        hdr->state_bytes != (uint32_t)sizeof(tinyacl_state_t)) {
        return 0;
    }
    return (tinyacl_crc32(st, sizeof(tinyacl_state_t)) == hdr->state_crc32) ? 1 : 0;
}
