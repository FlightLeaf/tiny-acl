/*
 * TinyACL v3.0 — Bare-Metal C99 Fixed-Point Streaming LDA Engine (Gate R56-B / R3-C)
 * Target: Sub-256 KB SRAM Microcontrollers (STM32F412ZG Cortex-M4F / STM32H7A3 Cortex-M7)
 *
 * Key design properties:
 *   - ZERO dynamic memory allocation (no malloc/free/calloc).
 *   - Native-dimension Chan/Welford PSD packed lower-triangular scatter accumulator (no RP expansion).
 *   - Configurable covariance precision via TINYACL_COV_BITS (15 = Q15 default, 7 = Q7 half-SRAM <128 KB).
 *   - Configurable per-class prototype precision via TINYACL_PROTO_BITS (7 = Q7, 15 = Q15).
 *   - Closed-form Cumulative Wigner Quantization-Aware OAS shrinkage (QA-OAS-Cum, +4 B scalar
 *     `sum_delta2`, parameter-free c_q' = 1.0f default; toggleable via TINYACL_USE_CUM_WIGNER).
 *   - Packed lower-triangular in-place FP32 FPU Cholesky (65-75 KB workspace, overlays forward Arena).
 *   - Dual-Sector A/B Ping-Pong NOR Flash persistence with streaming W write, XIP readback,
 *     atomic commit magic, CRC32 integrity verification, and tear-safe A/B rollback recovery.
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

/* Covariance scatter quantization bit-width: 15 (Q15, default) or 7 (Q7, half-SRAM <128 KB mode) */
#ifndef TINYACL_COV_BITS
#define TINYACL_COV_BITS 15
#endif

#if (TINYACL_COV_BITS != 7) && (TINYACL_COV_BITS != 15)
#error "TINYACL_COV_BITS must be either 7 (Q7) or 15 (Q15)"
#endif

/* Prototype quantization bit-width: 7 (Q7, compact) or 15 (Q15, lossless zero-overlap) */
#ifndef TINYACL_PROTO_BITS
#define TINYACL_PROTO_BITS 7
#endif

#if (TINYACL_PROTO_BITS != 7) && (TINYACL_PROTO_BITS != 15)
#error "TINYACL_PROTO_BITS must be either 7 (Q7) or 15 (Q15)"
#endif

/* Cumulative Wigner requantization floor (1 = QA-OAS-Cum [+4 B sum_delta2, default]; 0 = legacy single-shot) */
#ifndef TINYACL_USE_CUM_WIGNER
#define TINYACL_USE_CUM_WIGNER 1
#endif

#if (TINYACL_USE_CUM_WIGNER != 0) && (TINYACL_USE_CUM_WIGNER != 1)
#error "TINYACL_USE_CUM_WIGNER must be either 0 (single-shot) or 1 (cumulative)"
#endif

#define TINYACL_TRI_LEN(d)      (((size_t)(d) * ((size_t)(d) + 1u)) / 2u)
#define TINYACL_MAX_TRI         TINYACL_TRI_LEN(TINYACL_MAX_D)
#define TINYACL_ALIGN16(n)      (((size_t)(n) + 15u) & ~((size_t)15u))

#define TINYACL_FLASH_MAGIC     0x54414333u /* 'TAC3' */
#define TINYACL_COMMIT_MAGIC    0x434F4D54u /* 'COMT' — written atomically LAST */
#define TINYACL_FORMAT_TAG      ((((uint32_t)TINYACL_COV_BITS) << 16) | \
                                 (((uint32_t)TINYACL_USE_CUM_WIGNER) << 8) | \
                                 ((uint32_t)TINYACL_PROTO_BITS))

/* Persistent MCU SRAM state (+4 B `sum_delta2` scalar for QA-OAS-Cum):
 *   D=179, K=100, Q15/Q7  -> 51,340 B (50.14 KB)
 *   D=192, K=100, Q15/Q7  -> 57,476 B (56.13 KB)
 *   D=192, K=100, Q15/Q15 -> 76,676 B (74.88 KB)
 *   D=192, K=100, Q7/Q7   -> 38,948 B (38.04 KB; <128 KB total peak SRAM, single 128 KB Flash sector)
 *   D=179, K=100, Q7/Q7   -> 35,232 B (34.41 KB)
 */
typedef struct {
    uint16_t feat_dim;
    uint16_t num_classes;
    uint32_t n_total;
    float    c_q;                            /* Wigner multiplier (1.0f for Cum default, 2.0f for legacy single-shot) */
    float    scale_S;                        /* Latest global Q15/Q7 dequant scale (Delta_{S,t}) for S_cov */
    float    sum_delta2;                     /* (+4 B) Cumulative sum_t Delta_{S,t}^2 for QA-OAS-Cum */
#if TINYACL_COV_BITS == 15
    int16_t  S_cov[TINYACL_MAX_TRI];         /* Packed lower-triangular within-class scatter (Q15) */
#else
    int8_t   S_cov[TINYACL_MAX_TRI];         /* Packed lower-triangular within-class scatter (Q7, half-SRAM) */
#endif
#if TINYACL_PROTO_BITS == 15
    int16_t  C_proto[TINYACL_MAX_K * TINYACL_MAX_D]; /* Column-major per-class prototype sums (Q15) */
#else
    int8_t   C_proto[TINYACL_MAX_K * TINYACL_MAX_D]; /* Column-major per-class prototype sums (Q7) */
#endif
    float    scale_C[TINYACL_MAX_K];         /* Per-class dequant scales */
    uint32_t counts[TINYACL_MAX_K];          /* Seen sample count per class */
    float    bias[TINYACL_MAX_K];            /* Exact Mahalanobis/LDA bias b_c = -0.5 * mu_c^T w_c */
} tinyacl_state_t;

/* Time-multiplexed transient workspace (65.03 KB at D=179; 74.62 KB at D=192) */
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

/* 32-byte (2 x 128-bit STM32H7 flash-word aligned) Dual-Sector A/B Ping-Pong header.
 * Slot layout in NOR Flash:
 *   [0 .. 31]                            : tinyacl_flash_header_t (written LAST as atomic commit)
 *   [32 .. 32 + ALIGN16(sizeof(state))]  : persistent tinyacl_state_t
 *   [w_offset .. w_offset + K*D*4]       : column-major FP32 classifier W_cols (XIP readable!)
 */
typedef struct {
    uint32_t magic;          /* TINYACL_FLASH_MAGIC */
    uint32_t generation;     /* Monotonically increasing commit counter (1, 2, ...) */
    uint32_t state_bytes;    /* sizeof(tinyacl_state_t) */
    uint32_t w_bytes;        /* num_classes * feat_dim * sizeof(float) */
    uint32_t state_crc32;    /* CRC32 of Flash-resident tinyacl_state_t */
    uint32_t w_crc32;        /* CRC32 of Flash-resident W_cols */
    uint32_t commit_magic;   /* TINYACL_COMMIT_MAGIC — guards against torn writes */
    uint32_t format_bits;    /* TINYACL_FORMAT_TAG: (COV_BITS<<16) | (USE_CUM<<8) | PROTO_BITS */
} tinyacl_flash_header_t;

/* Portable NOR Flash HAL (implemented by tinyacl_flash_sim.c on Host, tinyacl_flash_h7.c on H7A3,
 * or tinyacl_flash_f4.c on F412ZG). Zero dynamic memory allocation. */
typedef struct {
    uint32_t slot_size_bytes;    /* Bytes available in each A/B slot (must hold hdr + state + W) */
    uint32_t write_align_bytes;  /* Hardware program granularity (16 B on H7A3, 4 B on F412/Host) */
    int  (*erase_slot)(uint8_t slot_id, void *hal_ctx);
    int  (*program)(uint8_t slot_id, uint32_t offset, const void *data, uint32_t len, void *hal_ctx);
    const void *(*map_read)(uint8_t slot_id, uint32_t offset, void *hal_ctx);
    void *hal_ctx;
} tinyacl_flash_hal_t;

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

/* Exact Chan/Welford PSD batch update: updates S_cov, sum_delta2, C_proto, counts, n_total in-place. */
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

/* Zero-RAM compact INT8 batch ingestion (reads symmetric INT8 features + per-sample scales
 * directly from Flash .rodata or an INT8 backbone output buffer; zero float batch SRAM). */
int tinyacl_update_batch_i8(
    tinyacl_state_t *st,
    tinyacl_workspace_t *ws,
    const int8_t *feats_i8,
    const float *feat_scales,
    const uint8_t *labels,
    uint32_t batch_size
);

/* End-of-task consolidation:
 *   1. Computes exact OAS shrinkage + Wigner quantization noise floor (QA-OAS-Cum or single-shot).
 *   2. Performs in-place packed FP32 Cholesky on (Sigma_b + alpha_eff * I) in `ws->L_packed`
 *      with an 8-step bounded geometric jitter retry fallback (never mutates persistent state).
 *   3. Streams each seen class column w_c and exact LDA bias b_c = -0.5 * mu_c^T w_c to `emit_cb`.
 */
int tinyacl_consolidate(
    tinyacl_state_t *st,
    tinyacl_workspace_t *ws,
    tinyacl_emit_col_fn emit_cb,
    void *user_ctx,
    tinyacl_solve_info_t *info_out
);

/* Single-sample inference using column-major W_cols[K * D] (from RAM or NOR Flash XIP). */
int32_t tinyacl_predict_one(
    const tinyacl_state_t *st,
    const float *W_cols,
    const float *feat,
    float *logits_out
);

/* Single-sample inference directly from an INT8 feature + scale (zero float feature buffer). */
int32_t tinyacl_predict_one_i8(
    const tinyacl_state_t *st,
    const float *W_cols,
    const int8_t *feat_i8,
    float feat_scale,
    float *logits_out
);

/* Standard IEEE 802.3 CRC32 (tableless bit-loop -> 0 B SRAM/Flash lookup table). */
uint32_t tinyacl_crc32(const void *data, size_t len);

/* Byte offsets inside each A/B NOR Flash slot. */
uint32_t tinyacl_flash_state_offset(void);
uint32_t tinyacl_flash_w_offset(void);
uint32_t tinyacl_flash_required_slot_bytes(uint16_t feat_dim, uint16_t num_classes);

/* Verify a specific Flash slot (0 = Bank A, 1 = Bank B) via header + full Flash XIP CRC32.
 * Returns 1 if valid, 0 if erased/corrupt/torn. */
int tinyacl_flash_verify_slot(
    const tinyacl_flash_hal_t *hal,
    uint8_t slot_id,
    tinyacl_flash_header_t *hdr_out
);

/* Recover the latest valid committed slot after boot / reset (tear-safe automatic A/B rollback).
 * Copies state into `st_out` (if non-NULL) and sets `w_xip_out` to the Flash XIP W pointer.
 * Returns 0 on success, -1 if neither slot holds a valid committed record. */
int tinyacl_flash_recover(
    const tinyacl_flash_hal_t *hal,
    tinyacl_state_t *st_out,
    uint8_t *active_slot_out,
    uint32_t *generation_out,
    const float **w_xip_out
);

/* End-to-end zero-W-RAM consolidation + tear-safe Dual-Sector A/B Ping-Pong Flash commit:
 *   1. Selects inactive Ping-Pong slot and erases it.
 *   2. Runs `tinyacl_consolidate`, streaming each column w_c directly to Flash (0 B W RAM!).
 *   3. Programs persistent `tinyacl_state_t` to Flash.
 *   4. Computes CRC32 over Flash XIP readback pointers and writes commit header LAST.
 *   5. Verifies committed slot and returns XIP `w_xip_out` pointer for zero-RAM inference.
 */
int tinyacl_flash_consolidate_and_commit(
    tinyacl_state_t *st,
    tinyacl_workspace_t *ws,
    const tinyacl_flash_hal_t *hal,
    tinyacl_solve_info_t *info_out,
    uint8_t *committed_slot_out,
    uint32_t *generation_out,
    const float **w_xip_out
);

/* Legacy RAM-only CRC32 helper retained for diagnostics. */
void tinyacl_make_flash_header(
    const tinyacl_state_t *st,
    uint32_t generation,
    tinyacl_flash_header_t *hdr_out
);
int tinyacl_verify_flash_record(
    const tinyacl_flash_header_t *hdr,
    const tinyacl_state_t *st
);

#ifdef __cplusplus
}
#endif

#endif /* TINYACL_V3_H */
