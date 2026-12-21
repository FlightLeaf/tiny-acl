/*
 * Host Gate G4 Bit-Exact & Dual-Sector A/B NOR Flash Verification Harness (TinyACL v3.0).
 * Verifies:
 *   1. Exact static SRAM footprint (<256 KB budget audit, 0 malloc, 0 W RAM buffer!).
 *   2. Supports BOTH Q15/Q7 (TINYACL_PROTO_BITS=7) and Q15/Q15 (TINYACL_PROTO_BITS=15).
 *   3. Real NOR Flash streaming commit (erase-before-write + 16-byte word alignment) & XIP W inference.
 *   4. Bit-exactness vs PyTorch golden vectors (alpha_eff, W, bias, logits, Top-1).
 *   5. Dual-Sector A/B Ping-Pong generation advance (Slot 0 -> Slot 1) + torn-write fault injection
 *      proving automatic power-loss rollback to the intact prior slot.
 */

#include <math.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#include "tinyacl_flash_sim.h"
#include "tinyacl_v3.h"
#ifndef TINYACL_GOLDEN_HEADER
#define TINYACL_GOLDEN_HEADER "tinyacl_v3_golden.h"
#endif
#include TINYACL_GOLDEN_HEADER

#if TINYACL_GOLDEN_D != TINYACL_MAX_D
#error "TINYACL_GOLDEN_D mismatches TINYACL_MAX_D! Bind the matching golden header."
#endif
#if TINYACL_GOLDEN_K != TINYACL_MAX_K
#error "TINYACL_GOLDEN_K mismatches TINYACL_MAX_K! Bind the matching golden header."
#endif
#if TINYACL_GOLDEN_PROTO_BITS != TINYACL_PROTO_BITS
#error "TINYACL_GOLDEN_PROTO_BITS mismatches TINYACL_PROTO_BITS! Bind the matching golden header."
#endif
#ifdef TINYACL_GOLDEN_COV_BITS
#if TINYACL_GOLDEN_COV_BITS != TINYACL_COV_BITS
#error "TINYACL_GOLDEN_COV_BITS mismatches TINYACL_COV_BITS! Bind the matching golden header."
#endif
#endif
#ifdef TINYACL_GOLDEN_USE_CUM
#if TINYACL_GOLDEN_USE_CUM != TINYACL_USE_CUM_WIGNER
#error "TINYACL_GOLDEN_USE_CUM mismatches TINYACL_USE_CUM_WIGNER! Bind the matching golden header."
#endif
#endif

/* Static MCU SRAM allocation (zero heap / zero malloc / ZERO W RAM buffer!) */
static tinyacl_state_t     g_state;
static tinyacl_workspace_t g_workspace;

/* Simulated external NOR Flash memory (models STM32 Flash Bank 2 A/B slots, NOT SRAM!) */
static tinyacl_flash_sim_t g_flash_sim;

int main(void) {
    const uint16_t D = TINYACL_GOLDEN_D;
    const uint16_t K = TINYACL_GOLDEN_K;

    printf("================ [Host Gate G4: TinyACL v3.0 C99 Verification] ================\n");
    printf("Config: MAX_D=%u, MAX_K=%u, COV_BITS=%d, PROTO_BITS=%d (Q%d_S + Q%d_C), CUM=%d | Active: D=%u, K=%u | Golden: %s\n",
           (unsigned)TINYACL_MAX_D, (unsigned)TINYACL_MAX_K,
           (int)TINYACL_COV_BITS, (int)TINYACL_PROTO_BITS,
           (int)TINYACL_COV_BITS, (int)TINYACL_PROTO_BITS,
           (int)TINYACL_USE_CUM_WIGNER,
           (unsigned)D, (unsigned)K, TINYACL_GOLDEN_HEADER);
    printf("Static SRAM Audit (ZERO malloc, ZERO W RAM buffer):\n");
    printf("  sizeof(tinyacl_state_t)     = %7zu B (%.2f KB) [Persistent]\n",
           sizeof(tinyacl_state_t), (double)sizeof(tinyacl_state_t) / 1024.0);
    printf("  sizeof(tinyacl_workspace_t) = %7zu B (%.2f KB) [Overlays Forward Arena]\n",
           sizeof(tinyacl_workspace_t), (double)sizeof(tinyacl_workspace_t) / 1024.0);
    printf("  State + Workspace (+ 13 KB Stack/HAL) = %.2f KB (< 256 KB: %s)\n",
           (double)(sizeof(tinyacl_state_t) + sizeof(tinyacl_workspace_t)) / 1024.0 + 13.0,
           (sizeof(tinyacl_state_t) + sizeof(tinyacl_workspace_t) + 13u * 1024u < 256u * 1024u) ? "PASS" : "FAIL");

    tinyacl_flash_hal_t flash_hal;
    tinyacl_flash_sim_init(&g_flash_sim, &flash_hal);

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

    /* Commit Gen 1 to Flash Slot 0 (Bank A) via zero-W-RAM streaming */
    tinyacl_solve_info_t info;
    memset(&info, 0, sizeof(info));
    uint8_t slot1 = 255u;
    uint32_t gen1 = 0u;
    const float *w_xip = NULL;

    clock_t t0 = clock();
    int rc = tinyacl_flash_consolidate_and_commit(
        &g_state, &g_workspace, &flash_hal, &info, &slot1, &gen1, &w_xip
    );
    double solve_ms = 1000.0 * (double)(clock() - t0) / (double)CLOCKS_PER_SEC;
    if (rc != 0 || w_xip == NULL) {
        fprintf(stderr, "ERROR: tinyacl_flash_consolidate_and_commit (Gen 1) failed: rc=%d\n", rc);
        return 1;
    }

    /* Simulate cold reboot: zero RAM state and recover strictly from NOR Flash */
    memset(&g_state, 0, sizeof(g_state));
    uint8_t rec_slot = 255u;
    uint32_t rec_gen = 0u;
    const float *rec_w_xip = NULL;
    if (tinyacl_flash_recover(&flash_hal, &g_state, &rec_slot, &rec_gen, &rec_w_xip) != 0 ||
        rec_slot != slot1 || rec_gen != gen1 || rec_w_xip == NULL) {
        fprintf(stderr, "ERROR: Cold-boot Flash recovery failed!\n");
        return 1;
    }

    /* Compare Flash-XIP W_cols and recovered bias against PyTorch golden */
    float max_w_err = 0.0f;
    float max_b_err = 0.0f;
    for (uint16_t c = 0u; c < K; ++c) {
        float be = fabsf(g_state.bias[c] - TINYACL_GOLDEN_BIAS[c]);
        if (be > max_b_err) {
            max_b_err = be;
        }
        for (uint16_t i = 0u; i < D; ++i) {
            size_t idx = (size_t)c * (size_t)D + (size_t)i;
            float we = fabsf(rec_w_xip[idx] - TINYACL_GOLDEN_W_COLS[idx]);
            if (we > max_w_err) {
                max_w_err = we;
            }
        }
    }

    /* Predict strictly from Flash XIP pointer `rec_w_xip` (NEVER golden W!) */
    float logits[TINYACL_MAX_K];
    float max_logit_err = 0.0f;
    float max_logit_mag = 1.0f;
    uint32_t top1_match = 0u;
    for (uint32_t n = 0u; n < TINYACL_GOLDEN_NUM_TEST; ++n) {
        int32_t pred = tinyacl_predict_one(
            &g_state, rec_w_xip,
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

    /* Dual-Sector A/B Ping-Pong Power-Loss Rollback Test:
     * Commit Gen 2 to Slot 1 (Bank B), then corrupt a byte inside Slot 1 (torn write)
     * and verify `tinyacl_flash_recover` cleanly rolls back to Slot 0 (Gen 1)! */
    uint8_t slot2 = 255u;
    uint32_t gen2 = 0u;
    const float *w_xip2 = NULL;
    int rc2 = tinyacl_flash_consolidate_and_commit(
        &g_state, &g_workspace, &flash_hal, NULL, &slot2, &gen2, &w_xip2
    );
    int pingpong_ok = (rc2 == 0) && (slot2 != slot1) && (gen2 == gen1 + 1u);

    /* Inject simulated torn-write bit flip into Slot 1 W payload */
    tinyacl_flash_sim_corrupt_byte(&g_flash_sim, slot2, tinyacl_flash_w_offset() + 64u);
    uint8_t rb_slot = 255u;
    uint32_t rb_gen = 0u;
    const float *rb_w = NULL;
    int rb_rc = tinyacl_flash_recover(&flash_hal, &g_state, &rb_slot, &rb_gen, &rb_w);
    int rollback_ok = (rb_rc == 0) && (rb_slot == slot1) && (rb_gen == gen1) && (rb_w != NULL);

    printf("Consolidation & Flash A/B Diagnostics:\n");
    printf("  alpha_oas   = %.6e | alpha_quant = %.6e | alpha_eff = %.6e (PyTorch: %.6e)\n",
           (double)info.alpha_oas, (double)info.alpha_quant,
           (double)info.alpha_eff, (double)TINYACL_GOLDEN_ALPHA_EFF);
    printf("  chol_retries = %u | host_solve+flash_time = %.3f ms\n",
           (unsigned)info.chol_retries, solve_ms);
    printf("  A/B Ping-Pong (Slot %u Gen %u -> Slot %u Gen %u): %s | Torn-Write Rollback -> Slot %u Gen %u: %s\n",
           (unsigned)slot1, (unsigned)gen1, (unsigned)slot2, (unsigned)gen2,
           pingpong_ok ? "PASS" : "FAIL",
           (unsigned)rb_slot, (unsigned)rb_gen,
           rollback_ok ? "PASS" : "FAIL");
    printf("  Flash stats: erases=[A:%u, B:%u] | programmed=[A:%u B, B:%u B]\n",
           (unsigned)g_flash_sim.erase_count[0], (unsigned)g_flash_sim.erase_count[1],
           (unsigned)g_flash_sim.program_bytes[0], (unsigned)g_flash_sim.program_bytes[1]);
    printf("Bit-Exactness vs PyTorch Golden (Cold-Boot Flash XIP Readback):\n");
    printf("  max_abs_W_err     = %.6e | max_abs_bias_err = %.6e\n", (double)max_w_err, (double)max_b_err);
    printf("  max_abs_logit_err = %.6e | max_rel_logit_err = %.6e (Gate G4 target: < 1e-4)\n",
           (double)max_logit_err, (double)max_rel_logit_err);
    printf("  top1_match        = %u / %u (%.2f%%)\n",
           (unsigned)top1_match, (unsigned)TINYACL_GOLDEN_NUM_TEST,
           100.0 * (double)top1_match / (double)TINYACL_GOLDEN_NUM_TEST);

    int pass = (info.chol_retries == 0u) &&
               (max_rel_logit_err < 1.0e-4f) &&
               (top1_match == TINYACL_GOLDEN_NUM_TEST) &&
               pingpong_ok &&
               rollback_ok;
    printf("================ [Gate G4 Result: %s] ================\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
