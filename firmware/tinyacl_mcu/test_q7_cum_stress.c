/*
 * Host Gate R3-C / R56-B2 Pure C99 Stress Test: Q7/Q7 (<128 KB Mode) & Cumulative Wigner Bound
 *
 * Strictly ISO C99, zero heap allocation, zero external data dependencies.
 * Verifies inside the actual C99 MCU engine (`tinyacl_v3.c`):
 *   1. Q7/Q7 static SRAM footprint: state = 38,948 B (38.04 KB), total peak < 128 KB (125.66 KB
 *      with 8 KB stack + 5 KB HAL; 118.66 KB with 2 KB stack + 1 KB HAL).
 *   2. Single-128KB-sector Flash A/B slot budget: required_slot_bytes = 115,792 B (113.08 KB < 128 KB).
 *   3. High-frequency streaming micro-batch stress test (T = 200 micro-batches x 8 samples = 1,600
 *      orthogonally-mixed anisotropic samples, D=192, K=20):
 *        - When compiled with TINYACL_USE_CUM_WIGNER=1:
 *            * QA-OAS-Cum (c_q'=1.0f) achieves 0 Cholesky retries (deterministic solve + tear-safe Flash commit).
 *            * OAS-only   (c_q =0.0f) triggers >0 Cholesky retries on the exact same Q7 scatter matrix.
 *        - When compiled with TINYACL_USE_CUM_WIGNER=0 (legacy single-shot):
 *            * Even single-shot c_q=2.0f triggers >0 Cholesky retries under T=200 sequential requantizations,
 *              reproducing the Fig. 7(b) streaming accumulation breakdown directly in C99!
 */

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "tinyacl_flash_sim.h"
#include "tinyacl_v3.h"

#if (TINYACL_COV_BITS != 7) || (TINYACL_PROTO_BITS != 7)
#error "test_q7_cum_stress.c must be compiled with -DTINYACL_COV_BITS=7 -DTINYACL_PROTO_BITS=7"
#endif

static tinyacl_state_t     g_state;
static tinyacl_workspace_t g_workspace;
static tinyacl_flash_sim_t g_flash_sim;

/* Deterministic xorshift32 PRNG (pure ISO C99, zero stdlib rand variance) */
static uint32_t g_rng = 0x12345678u;

static float rng_uniform(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return (float)(x & 0x00FFFFFFu) / 16777216.0f;
}

static float rng_normal(void) {
    /* Box-Muller transform */
    float u1 = rng_uniform();
    float u2 = rng_uniform();
    if (u1 < 1.0e-7f) {
        u1 = 1.0e-7f;
    }
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

/* Exact orthogonal transform on D=192 (= 3 x 64):
 * 3-block 64-pt Walsh-Hadamard (normalized by 1/8) + exact 3x3 orthogonal rotation across blocks.
 * Preserves the exact anisotropic eigenvalue spectrum while spreading energy densely across all
 * coordinates (matching real CNN penultimate features where every S_ij suffers Q7 rounding). */
static void ortho_mix_192(float *v, uint16_t D) {
    if (D != 192u) {
        return;
    }
    /* Step 1: 64-pt normalized Walsh-Hadamard transform on each 64-element block */
    for (uint16_t blk = 0u; blk < 3u; ++blk) {
        float *b = &v[(size_t)blk * 64u];
        for (uint16_t len = 1u; len < 64u; len <<= 1u) {
            for (uint16_t i = 0u; i < 64u; i = (uint16_t)(i + (len << 1u))) {
                for (uint16_t j = 0u; j < len; ++j) {
                    float a = b[i + j];
                    float c = b[i + j + len];
                    b[i + j] = a + c;
                    b[i + j + len] = a - c;
                }
            }
        }
        for (uint16_t i = 0u; i < 64u; ++i) {
            b[i] *= 0.125f; /* 1 / sqrt(64) */
        }
    }
    /* Step 2: Exact 3x3 orthogonal Householder reflection H = I - (2/3) 1 1^T across the 3 blocks */
    for (uint16_t i = 0u; i < 64u; ++i) {
        float x0 = v[i];
        float x1 = v[64u + i];
        float x2 = v[128u + i];
        float s = (2.0f / 3.0f) * (x0 + x1 + x2);
        v[i]        = x0 - s;
        v[64u + i]  = x1 - s;
        v[128u + i] = x2 - s;
    }
}

static void generate_aniso_batch(
    float *feats_out,
    int32_t *labels_out,
    uint32_t batch_size,
    uint16_t D,
    uint16_t K_active,
    const float *centers,
    const float *eigs
) {
    for (uint32_t n = 0u; n < batch_size; ++n) {
        uint16_t c = (uint16_t)(n % K_active);
        labels_out[n] = (int32_t)c;
        float *z = &feats_out[(size_t)n * (size_t)D];
        for (uint16_t i = 0u; i < D; ++i) {
            z[i] = centers[(size_t)c * (size_t)D + (size_t)i] + 0.22f * eigs[i] * rng_normal();
        }
        ortho_mix_192(z, D);
        float norm2 = 0.0f;
        for (uint16_t i = 0u; i < D; ++i) {
            norm2 += z[i] * z[i];
        }
        float inv_norm = 1.0f / sqrtf(norm2 > 1.0e-12f ? norm2 : 1.0e-12f);
        for (uint16_t i = 0u; i < D; ++i) {
            z[i] *= inv_norm;
        }
    }
}

static int run_stream_case(
    const char *label,
    float c_q,
    uint32_t n_microbatches,
    uint32_t mb_size,
    uint16_t D,
    uint16_t K_alloc,
    uint16_t K_active,
    const float *centers,
    const float *eigs,
    uint32_t seed_init,
    tinyacl_solve_info_t *info_out,
    int do_flash_test
) {
    static float   mb_feats[16u * TINYACL_MAX_D];
    static int32_t mb_labels[16u];

    g_rng = seed_init;
    if (tinyacl_init(&g_state, D, K_alloc, c_q) != 0) {
        return -1;
    }
    for (uint32_t b = 0u; b < n_microbatches; ++b) {
        generate_aniso_batch(mb_feats, mb_labels, mb_size, D, K_active, centers, eigs);
        if (tinyacl_update_batch(&g_state, &g_workspace, mb_feats, mb_labels, mb_size) != 0) {
            return -2;
        }
    }

    memset(info_out, 0, sizeof(*info_out));
    if (do_flash_test) {
        tinyacl_flash_hal_t hal;
        tinyacl_flash_sim_init(&g_flash_sim, &hal);
        /* Enforce strict single-128KB-sector slot limit (131,072 B) to verify <128 KB Flash slot! */
        hal.slot_size_bytes = 128u * 1024u;
        uint8_t slot = 255u;
        uint32_t gen = 0u;
        const float *w_xip = NULL;
        int rc = tinyacl_flash_consolidate_and_commit(
            &g_state, &g_workspace, &hal, info_out, &slot, &gen, &w_xip
        );
        if (rc != 0 || w_xip == NULL) {
            fprintf(stderr, "ERROR [%s]: single-128KB-sector Flash commit failed (rc=%d)\n", label, rc);
            return -3;
        }
        /* Commit Gen 2, inject torn write, verify rollback to Gen 1 */
        uint8_t slot2 = 255u;
        uint32_t gen2 = 0u;
        const float *w_xip2 = NULL;
        if (tinyacl_flash_consolidate_and_commit(&g_state, &g_workspace, &hal, NULL, &slot2, &gen2, &w_xip2) != 0) {
            fprintf(stderr, "ERROR [%s]: Gen 2 Flash commit failed\n", label);
            return -4;
        }
        tinyacl_flash_sim_corrupt_byte(&g_flash_sim, slot2, tinyacl_flash_w_offset() + 32u);
        uint8_t rb_slot = 255u;
        uint32_t rb_gen = 0u;
        const float *rb_w = NULL;
        if (tinyacl_flash_recover(&hal, &g_state, &rb_slot, &rb_gen, &rb_w) != 0 ||
            rb_slot != slot || rb_gen != gen || rb_w == NULL) {
            fprintf(stderr, "ERROR [%s]: Torn-write rollback failed\n", label);
            return -5;
        }
    } else {
        if (tinyacl_consolidate(&g_state, &g_workspace, NULL, NULL, info_out) != 0) {
            return -6;
        }
    }

    printf("  %-28s | sum_d2=%.4e | a_oas=%.3e | a_q=%.3e | retries=%u\n",
           label, (double)g_state.sum_delta2,
           (double)info_out->alpha_oas, (double)info_out->alpha_quant,
           (unsigned)info_out->chol_retries);
    return 0;
}

int main(void) {
    const uint16_t D = TINYACL_MAX_D;
    const uint16_t K_alloc = TINYACL_MAX_K;
    const uint16_t K_active = 20u;
    const uint32_t N_MB = 200u;
    const uint32_t MB_SZ = 8u;

    const size_t st_b = sizeof(tinyacl_state_t);
    const size_t ws_b = sizeof(tinyacl_workspace_t);
    const double peak_13k = (double)(st_b + ws_b) / 1024.0 + 13.0;
    const uint32_t req_flash = tinyacl_flash_required_slot_bytes(D, K_alloc);

    printf("================ [Gate R3-C: Q7/Q7 C99 Streaming Stress (USE_CUM=%d)] ================\n",
           (int)TINYACL_USE_CUM_WIGNER);
    printf("Memory Audit (D=%u, K=%u, Q7_S + Q7_C):\n", (unsigned)D, (unsigned)K_alloc);
    printf("  sizeof(tinyacl_state_t)     = %7zu B (%.2f KB) [half-SRAM Q7 cov + 4B sum_delta2]\n",
           st_b, (double)st_b / 1024.0);
    printf("  sizeof(tinyacl_workspace_t) = %7zu B (%.2f KB)\n", ws_b, (double)ws_b / 1024.0);
    printf("  Peak SRAM (+8K stack +5K HAL) = %.2f KB (< 128 KB: %s)\n",
           peak_13k, (peak_13k < 128.0) ? "PASS" : "FAIL");
    printf("  Flash A/B slot required     = %7u B (%.2f KB) (< 128 KB single sector: %s)\n",
           (unsigned)req_flash, (double)req_flash / 1024.0,
           (req_flash < 128u * 1024u) ? "PASS" : "FAIL");

    /* Build realistic strongly anisotropic feature spectrum (mimics frozen INT8 Tiny-DSCNN) */
    static float centers[20u * TINYACL_MAX_D];
    static float eigs[TINYACL_MAX_D];
    g_rng = 0xCAFEBABEu;
    for (uint16_t i = 0u; i < D; ++i) {
        /* Steep exponential eigenvalue decay: 1.0 down to 0.005 -> near-zero tail spectrum */
        float frac = (float)i / (float)(D - 1u);
        eigs[i] = powf(0.005f, frac);
    }
    for (uint16_t c = 0u; c < K_active; ++c) {
        for (uint16_t i = 0u; i < D; ++i) {
            centers[(size_t)c * (size_t)D + (size_t)i] = eigs[i] * rng_normal();
        }
    }

    printf("Streaming Micro-Batch Stress (T=%u requants x %u samples = %u total):\n",
           (unsigned)N_MB, (unsigned)MB_SZ, (unsigned)(N_MB * MB_SZ));

    tinyacl_solve_info_t info_oas, info_main;
    if (run_stream_case("Q7/Q7 OAS-only (c_q=0.0)", 0.0f, N_MB, MB_SZ, D, K_alloc, K_active,
                        centers, eigs, 0x99887766u, &info_oas, 0) != 0) {
        return 1;
    }

#if TINYACL_USE_CUM_WIGNER == 1
    if (run_stream_case("Q7/Q7 QA-OAS-Cum (c_q'=1.0)", 1.0f, N_MB, MB_SZ, D, K_alloc, K_active,
                        centers, eigs, 0x99887766u, &info_main, 1) != 0) {
        return 2;
    }
    int pass = (peak_13k < 128.0) &&
               (req_flash < 128u * 1024u) &&
               (info_oas.chol_retries > 0u) &&
               (info_main.chol_retries == 0u);
    printf("Verification (%s): OAS-only retries=%u, QA-OAS-Cum (c_q'=1.0) retries=%u\n",
           pass ? "CONFIRMED" : "UNEXPECTED",
           (unsigned)info_oas.chol_retries, (unsigned)info_main.chol_retries);
#else
    if (run_stream_case("Q7/Q7 Single-Shot (c_q=2.0)", 2.0f, N_MB, MB_SZ, D, K_alloc, K_active,
                        centers, eigs, 0x99887766u, &info_main, 0) != 0) {
        return 2;
    }
    int pass = (peak_13k < 128.0) &&
               (req_flash < 128u * 1024u) &&
               (info_oas.chol_retries > 0u) &&
               (info_main.chol_retries > 0u);
    printf("Verification (%s): Under T=%u micro-batches, OAS-only retries=%u, Single-Shot (c_q=2.0) retries=%u\n",
           pass ? "CONFIRMED" : "UNEXPECTED",
           (unsigned)N_MB, (unsigned)info_oas.chol_retries, (unsigned)info_main.chol_retries);
#endif

    printf("================ [Gate R3-C Stress Result: %s] ================\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
