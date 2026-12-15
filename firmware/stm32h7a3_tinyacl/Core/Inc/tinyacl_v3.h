/*
 * TinyACL v3.0 — Bare-Metal C99 Second-Order Analytic Continual Learning Engine
 * Target: Sub-256 KB SRAM Microcontrollers (STM32F412ZG Cortex-M4F / STM32H7A3 Cortex-M7)
 *
 * Key design properties:
 *   - ZERO dynamic memory allocation (no malloc/free/calloc).
 *   - Native-dimension Chan/Welford PSD Q15 lower-triangular scatter accumulator (no RP expansion).
 *   - Per-class Q7 prototype sum storage (immune to Si-Blurry class imbalance).
 *   - Closed-form Wigner Quantization-Aware OAS shrinkage (QA-OAS, zero dataset hyperparameters).
 *   - Packed lower-triangular in-place FP32 FPU Cholesky (~63 KB workspace for D=179, reuses Arena).
 *   - Dual-Sector A/B Ping-Pong Flash consolidation record with CRC32 integrity header.
 */

#ifndef TINYACL_V3_H
#define TINYACL_V3_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Compile-time upper bounds (override via -DTINYACL_MAX_D=... -DTINYACL_MAX_K=...) */
#ifndef TINYACL_MAX_D
#define TINYACL_MAX_D 192u
#endif

#ifndef TINYACL_MAX_K
#define TINYACL_MAX_K 100u
#endif

#define TINYACL_TRI_LEN(d) (((size_t)(d) * ((size_t)(d) + 1u)) / 2u)
#define TINYACL_MAX_TRI    TINYACL_TRI_LEN(TINYACL_MAX_D)

#define TINYACL_FLASH_MAGIC 0x54414333u /* 'TAC3' */

/* Persistent MCU SRAM state (~50.1 KB at D=179, K=100; ~56.1 KB at D=192, K=100) */
typedef struct {
    uint16_t feat_dim;
    uint16_t num_classes;
    uint32_t n_total;
    float    c_q;                            /* Wigner quantization floor multiplier (default 2.0f) */
    float    scale_S;                        /* Global Q15 dequant scale for S_q15 */
    int16_t  S_q15[TINYACL_MAX_TRI];         /* Packed lower-triangular within-class scatter (Q15) */
    int8_t   C_q7[TINYACL_MAX_K * TINYACL_MAX_D]; /* Column-major per-class prototype sums (Q7) */
    float    scale_C[TINYACL_MAX_K];         /* Per-class Q7 dequant scales */
    uint32_t counts[TINYACL_MAX_K];          /* Seen sample count per class */
    float    bias[TINYACL_MAX_K];            /* Exact Mahalanobis/LDA bias b_c = -0.5 * mu_c^T w_c */
} tinyacl_state_t;

/* Time-multiplexed transient workspace (~64-75 KB; overlays forward Tensor Arena during updates) */
typedef struct {
    float L_packed[TINYACL_MAX_TRI];         /* Packed lower-triangular FP32 matrix / Cholesky factor */
    float tmp_a[TINYACL_MAX_D];              /* Column / class-mean scratch */
    float tmp_b[TINYACL_MAX_D];              /* Secondary vector scratch */
    float tmp_c[TINYACL_MAX_D];              /* Third vector scratch (old mean / mu_c) */
} tinyacl_workspace_t;

/* Consolidation diagnostic metadata */
typedef struct {
    float    alpha_oas;
    float    alpha_quant;
    float    alpha_eff;
    uint32_t chol_retries;
} tinyacl_solve_info_t;

/* Dual-Sector A/B Ping-Pong Flash persistence header */
typedef struct {
    uint32_t magic;
    uint32_t generation;
    uint32_t payload_bytes;
    uint32_t crc32;
} tinyacl_flash_header_t;

/* Streaming callback invoked once per seen class column w_c[feat_dim] during consolidation */
typedef void (*tinyacl_emit_col_fn)(
    uint16_t class_id,
    const float *w_col,
    float bias_c,
    uint16_t feat_dim,
    void *user_ctx
);

/* Initialize persistent state (zeroes all buffers; no heap allocation). */
int tinyacl_init(tinyacl_state_t *st, uint16_t feat_dim, uint16_t num_classes, float c_q);

/* Exact Chan/Welford PSD batch update: updates S_q15, C_q7, counts, n_total in-place.
 * feats: row-major [batch_size x feat_dim], labels: [batch_size]. */
int tinyacl_update_batch(
    tinyacl_state_t *st,
    tinyacl_workspace_t *ws,
    const float *feats,
    const int32_t *labels,
    uint32_t batch_size
);

/* True single-sample streaming Welford PSD update (zero batch buffer required). */
int tinyacl_update_sample(
    tinyacl_state_t *st,
    tinyacl_workspace_t *ws,
    const float *feat,
    int32_t label
);

/* Consolidate classifier: computes Wigner QA-OAS alpha, runs in-place packed FP32 Cholesky,
 * solves w_c column-by-column, updates st->bias[c], and streams each column to emit_cb. */
int tinyacl_consolidate(
    tinyacl_state_t *st,
    tinyacl_workspace_t *ws,
    tinyacl_emit_col_fn emit_cb,
    void *user_ctx,
    tinyacl_solve_info_t *info_out
);

/* Run inference for a single feature vector z[feat_dim] given column-major W_cols[K * D].
 * Unseen classes (counts[c] == 0) receive -1e9f. Returns predicted argmax class_id. */
int32_t tinyacl_predict_one(
    const tinyacl_state_t *st,
    const float *W_cols,
    const float *feat,
    float *logits_out
);

/* CRC32 (IEEE 802.3 polynomial 0xEDB88320) for Dual-Sector A/B Ping-Pong Flash validation. */
uint32_t tinyacl_crc32(const void *data, size_t len);

/* Prepare a Ping-Pong Flash header for the current state payload. */
void tinyacl_make_flash_header(
    const tinyacl_state_t *st,
    uint32_t generation,
    tinyacl_flash_header_t *hdr_out
);

/* Verify a Flash header + state payload pair (returns 1 if valid, 0 otherwise). */
int tinyacl_verify_flash_record(
    const tinyacl_flash_header_t *hdr,
    const tinyacl_state_t *st
);

#ifdef __cplusplus
}
#endif

#endif /* TINYACL_V3_H */
