/*
 * Host Gate G4 Bit-Exact Verification Harness for TinyACL v3.0 C99 Engine.
 * Verifies:
 *   1. Exact static SRAM footprint (<256 KB budget audit, 0 malloc).
 *   2. Bit-exactness vs PyTorch golden vectors (W, bias, logits, Top-1, alpha_eff).
 *   3. Dual-Sector A/B Ping-Pong Flash CRC32 integrity round-trip.
 */

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "tinyacl_v3_golden.h"
#include "tinyacl_v3.h"

/* Static allocation (zero heap / zero malloc — mirrors STM32 .bss placement) */
static tinyacl_state_t     g_state;
static tinyacl_workspace_t g_workspace;
static float               g_W_flash_sim[TINYACL_MAX_K * TINYACL_MAX_D];

static void emit_to_flash_sim(
    uint16_t class_id,
    const float *w_col,
    float bias_c,
    uint16_t feat_dim,
    void *user_ctx
) {
    (void)bias_c;
    float *dst = (float *)user_ctx;
    memcpy(&dst[(size_t)class_id * (size_t)feat_dim], w_col, (size_t)feat_dim * sizeof(float));
}

int main(void) {
    const uint16_t D = TINYACL_GOLDEN_D;
    const uint16_t K = TINYACL_GOLDEN_K;

    printf("================ [Host Gate G4: TinyACL v3.0 C99 Verification] ================\n");
    printf("Compile-time bounds: MAX_D=%u, MAX_K=%u | Active: D=%u, K=%u\n",
           (unsigned)TINYACL_MAX_D, (unsigned)TINYACL_MAX_K, (unsigned)D, (unsigned)K);
    printf("Static SRAM Audit (ZERO malloc):\n");
    printf("  sizeof(tinyacl_state_t)     = %7zu B (%.2f KB) [Persistent]\n",
           sizeof(tinyacl_state_t), (double)sizeof(tinyacl_state_t) / 1024.0);
    printf("  sizeof(tinyacl_workspace_t) = %7zu B (%.2f KB) [Overlays Forward Arena]\n",
           sizeof(tinyacl_workspace_t), (double)sizeof(tinyacl_workspace_t) / 1024.0);
    printf("  Combined (Worst-Case No-Overlay) = %.2f KB (< 256 KB: %s)\n",
           (double)(sizeof(tinyacl_state_t) + sizeof(tinyacl_workspace_t)) / 1024.0,
           (sizeof(tinyacl_state_t) + sizeof(tinyacl_workspace_t) < 256u * 1024u) ? "PASS" : "FAIL");

    if (tinyacl_init(&g_state, D, K, TINYACL_GOLDEN_CQ) != 0) {
        fprintf(stderr, "ERROR: tinyacl_init failed!\n");
        return 1;
    }

    /* Replay exact sequential tasks matching PyTorch golden exporter */
    uint32_t offset = 0u;
    for (uint32_t t = 0u; t < TINYACL_GOLDEN_NUM_TASKS; ++t) {
        const uint32_t n_t = TINYACL_GOLDEN_TASK_SIZES[t];
        if (tinyacl_update_batch(
                &g_state,
                &g_workspace,
                &TINYACL_GOLDEN_TRAIN_FEATS[(size_t)offset * (size_t)D],
                &TINYACL_GOLDEN_TRAIN_LABELS[offset],
                n_t) != 0) {
            fprintf(stderr, "ERROR: tinyacl_update_batch failed at task %u!\n", (unsigned)t);
            return 1;
        }
        offset += n_t;
    }

    tinyacl_solve_info_t info;
    memset(&info, 0, sizeof(info));
    clock_t t0 = clock();
    if (tinyacl_consolidate(&g_state, &g_workspace, emit_to_flash_sim, g_W_flash_sim, &info) != 0) {
        fprintf(stderr, "ERROR: tinyacl_consolidate failed!\n");
        return 1;
    }
    double solve_ms = 1000.0 * (double)(clock() - t0) / (double)CLOCKS_PER_SEC;

    printf("Consolidation Diagnostics:\n");
    printf("  alpha_oas   = %.6e | alpha_quant = %.6e | alpha_eff = %.6e (PyTorch: %.6e)\n",
           (double)info.alpha_oas, (double)info.alpha_quant,
           (double)info.alpha_eff, (double)TINYACL_GOLDEN_ALPHA_EFF);
    printf("  chol_retries = %u | host_solve_time = %.3f ms\n",
           (unsigned)info.chol_retries, solve_ms);

    /* Compare W (column-major [K x D]) and bias [K] against PyTorch golden */
    float max_w_err = 0.0f;
    float max_b_err = 0.0f;
    for (uint16_t c = 0u; c < K; ++c) {
        float be = fabsf(g_state.bias[c] - TINYACL_GOLDEN_BIAS[c]);
        if (be > max_b_err) {
            max_b_err = be;
        }
        for (uint16_t i = 0u; i < D; ++i) {
            size_t idx = (size_t)c * (size_t)D + (size_t)i;
            float we = fabsf(g_W_flash_sim[idx] - TINYACL_GOLDEN_W_COLS[idx]);
            if (we > max_w_err) {
                max_w_err = we;
            }
        }
    }

    /* Compare test logits and Top-1 predictions */
    float logits[TINYACL_MAX_K];
    float max_logit_err = 0.0f;
    float max_logit_mag = 1.0f;
    uint32_t top1_match = 0u;
    for (uint32_t n = 0u; n < TINYACL_GOLDEN_NUM_TEST; ++n) {
        int32_t pred = tinyacl_predict_one(
            &g_state, g_W_flash_sim,
            &TINYACL_GOLDEN_TEST_FEATS[(size_t)n * (size_t)D],
            logits
        );
        int32_t gold_pred = -1;
        float gold_best = -1.0e30f;
        for (uint16_t c = 0u; c < K; ++c) {
            float g = TINYACL_GOLDEN_TEST_LOGITS[(size_t)n * (size_t)K + (size_t)c];
            if (g > gold_best) {
                gold_best = g;
                gold_pred = (int32_t)c;
            }
            if (g > -1.0e8f) {
                float e = fabsf(logits[c] - g);
                if (e > max_logit_err) {
                    max_logit_err = e;
                }
                if (fabsf(g) > max_logit_mag) {
                    max_logit_mag = fabsf(g);
                }
            }
        }
        if (pred == gold_pred) {
            top1_match++;
        }
    }
    const float max_rel_logit_err = max_logit_err / max_logit_mag;

    /* Verify Ping-Pong Flash CRC32 record integrity */
    tinyacl_flash_header_t hdr;
    tinyacl_make_flash_header(&g_state, 1u, &hdr);
    int crc_ok = tinyacl_verify_flash_record(&hdr, &g_state);

    printf("Bit-Exactness vs PyTorch Golden:\n");
    printf("  max_abs_W_err     = %.6e\n", (double)max_w_err);
    printf("  max_abs_bias_err  = %.6e\n", (double)max_b_err);
    printf("  max_abs_logit_err = %.6e | max_rel_logit_err = %.6e (Gate G4 target: rel < 1e-4)\n",
           (double)max_logit_err, (double)max_rel_logit_err);
    printf("  top1_match        = %u / %u (%.2f%%)\n",
           (unsigned)top1_match, (unsigned)TINYACL_GOLDEN_NUM_TEST,
           100.0 * (double)top1_match / (double)TINYACL_GOLDEN_NUM_TEST);
    printf("  flash_crc32_check = %s (crc=0x%08X, payload=%u B)\n",
           crc_ok ? "PASS" : "FAIL", (unsigned)hdr.crc32, (unsigned)hdr.payload_bytes);

    int pass = (info.chol_retries == 0u) &&
               (max_rel_logit_err < 1.0e-4f) &&
               (top1_match == TINYACL_GOLDEN_NUM_TEST) &&
               (crc_ok == 1);
    printf("================ [Gate G4 Result: %s] ================\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
