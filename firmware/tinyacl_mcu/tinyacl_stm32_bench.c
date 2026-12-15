/*
 * TinyACL v3.0 — STM32 Cortex-M4F / Cortex-M7 Bare-Metal Benchmark Suite Implementation
 * Strictly ISO C99, zero malloc, zero external HAL/CMSIS dependency.
 */

#include "tinyacl_stm32_bench.h"
#include "tinyacl_v3.h"
#include "tinyacl_v3_golden.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#ifdef TINYACL_HOST_SIM
#include <time.h>
#else
/* Direct ARMv7E-M CoreDebug & DWT memory-mapped registers (identical across Cortex-M4F and M7) */
#define TINYACL_COREDEBUG_DEMCR (*(volatile uint32_t *)0xE000EDFCu)
#define TINYACL_DWT_CTRL        (*(volatile uint32_t *)0xE0001000u)
#define TINYACL_DWT_CYCCNT      (*(volatile uint32_t *)0xE0001004u)
#define TINYACL_DWT_LAR         (*(volatile uint32_t *)0xE0001FB0u) /* Cortex-M7 Lock Access Register */
#define TINYACL_DEMCR_TRCENA    (1u << 24)
#define TINYACL_DWT_CYCCNTENA   (1u << 0)
#define TINYACL_DWT_LAR_KEY     0xC5ACCE55u
#endif

/* Static MCU SRAM buffers (.bss — ZERO malloc) */
static tinyacl_state_t     s_state;
static tinyacl_workspace_t s_workspace;

/* In production STM32 deployment, W_cols is streamed column-by-column into Dual-Sector NOR Flash.
 * For E6/E8 single-chip verification, keep a compact test buffer (or map to Flash sector). */
#ifndef TINYACL_BENCH_NO_W_RAM
static float s_W_buf[TINYACL_MAX_K * TINYACL_MAX_D];
#endif

static void bench_emit_col(
    uint16_t class_id,
    const float *w_col,
    float bias_c,
    uint16_t feat_dim,
    void *user_ctx
) {
    (void)bias_c;
    if (user_ctx == NULL) {
        return;
    }
    float *dst = (float *)user_ctx;
    memcpy(&dst[(size_t)class_id * (size_t)feat_dim], w_col, (size_t)feat_dim * sizeof(float));
}

static void bench_log(tinyacl_print_fn print_fn, const char *fmt, ...) {
    char buf[256];
    va_list args;
    va_start(args, fmt);
    (void)vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    if (print_fn != NULL) {
        print_fn(buf);
    } else {
#ifdef TINYACL_HOST_SIM
        fputs(buf, stdout);
#endif
    }
}

void tinyacl_dwt_init(void) {
#ifdef TINYACL_HOST_SIM
    /* No hardware register init needed on host */
#else
    TINYACL_COREDEBUG_DEMCR |= TINYACL_DEMCR_TRCENA;
    TINYACL_DWT_LAR = TINYACL_DWT_LAR_KEY; /* Required on Cortex-M7 (STM32H7A3); safe no-op on M4F */
    TINYACL_DWT_CYCCNT = 0u;
    TINYACL_DWT_CTRL |= TINYACL_DWT_CYCCNTENA;
#endif
}

uint32_t tinyacl_dwt_get_cycles(void) {
#ifdef TINYACL_HOST_SIM
    return (uint32_t)clock();
#else
    return TINYACL_DWT_CYCCNT;
#endif
}

static double cycles_to_ms(uint32_t cycles, uint32_t cpu_hz) {
#ifdef TINYACL_HOST_SIM
    (void)cpu_hz;
    return 1000.0 * (double)cycles / (double)CLOCKS_PER_SEC;
#else
    return 1000.0 * (double)cycles / (double)(cpu_hz > 0u ? cpu_hz : 1u);
#endif
}

int tinyacl_run_stm32_benchmark(
    uint32_t cpu_hz,
    tinyacl_print_fn print_fn,
    tinyacl_gpio_trigger_fn gpio_trigger_fn,
    uint32_t energy_repeats,
    tinyacl_bench_result_t *result_out
) {
    tinyacl_bench_result_t res;
    memset(&res, 0, sizeof(res));

    const uint16_t D = TINYACL_GOLDEN_D;
    const uint16_t K = TINYACL_GOLDEN_K;

    tinyacl_dwt_init();

    res.state_bytes = (uint32_t)sizeof(tinyacl_state_t);
    res.workspace_bytes = (uint32_t)sizeof(tinyacl_workspace_t);

    bench_log(print_fn, "\r\n================ [TinyACL v3.0 STM32 Bare-Metal Benchmark] ================\r\n");
    bench_log(print_fn, "CPU_HZ=%lu | D=%u | K=%u | Q15_S + Q7_C + FP32_FPU + QA-OAS\r\n",
              (unsigned long)cpu_hz, (unsigned)D, (unsigned)K);
    bench_log(print_fn, "[E5 SRAM] state=%lu B (%.2f KB) | workspace=%lu B (%.2f KB) | sum=%.2f KB (<256KB: %s)\r\n",
              (unsigned long)res.state_bytes, (double)res.state_bytes / 1024.0,
              (unsigned long)res.workspace_bytes, (double)res.workspace_bytes / 1024.0,
              (double)(res.state_bytes + res.workspace_bytes) / 1024.0,
              (res.state_bytes + res.workspace_bytes < 256u * 1024u) ? "PASS" : "FAIL");

    /* --- 1. E8 Replay exact golden tasks & time batch update (E6) --- */
    if (tinyacl_init(&s_state, D, K, TINYACL_GOLDEN_CQ) != 0) {
        bench_log(print_fn, "ERROR: tinyacl_init failed!\r\n");
        return -1;
    }

    uint32_t offset = 0u;
    uint32_t last_batch_cyc = 0u;
    for (uint32_t t = 0u; t < TINYACL_GOLDEN_NUM_TASKS; ++t) {
        const uint32_t n_t = TINYACL_GOLDEN_TASK_SIZES[t];
        const uint32_t c0 = tinyacl_dwt_get_cycles();
        if (tinyacl_update_batch(
                &s_state,
                &s_workspace,
                &TINYACL_GOLDEN_TRAIN_FEATS[(size_t)offset * (size_t)D],
                &TINYACL_GOLDEN_TRAIN_LABELS[offset],
                n_t) != 0) {
            bench_log(print_fn, "ERROR: tinyacl_update_batch failed at task %lu!\r\n", (unsigned long)t);
            return -2;
        }
        last_batch_cyc = tinyacl_dwt_get_cycles() - c0;
        offset += n_t;
    }
    res.batch_update_cycles = last_batch_cyc;

    /* --- 2. E6 Time consolidation (QA-OAS + In-Place Packed FP32 Cholesky + Column Solve) --- */
    tinyacl_solve_info_t info;
    memset(&info, 0, sizeof(info));
#ifndef TINYACL_BENCH_NO_W_RAM
    float *w_target = s_W_buf;
#else
    float *w_target = NULL;
#endif
    const uint32_t c_sol0 = tinyacl_dwt_get_cycles();
    if (tinyacl_consolidate(&s_state, &s_workspace, bench_emit_col, w_target, &info) != 0) {
        bench_log(print_fn, "ERROR: tinyacl_consolidate failed!\r\n");
        return -3;
    }
    res.consolidate_cycles = tinyacl_dwt_get_cycles() - c_sol0;
    res.chol_retries = info.chol_retries;

    /* --- 3. E8 Verify Bit-Exact Logits & Top-1 + Time Single Inference --- */
    float logits[TINYACL_MAX_K];
    float max_err = 0.0f;
    float max_mag = 1.0f;
    uint32_t top1_ok = 0u;
    uint32_t pred_cyc_sum = 0u;

    for (uint32_t n = 0u; n < TINYACL_GOLDEN_NUM_TEST; ++n) {
        const uint32_t cp0 = tinyacl_dwt_get_cycles();
        int32_t pred = tinyacl_predict_one(
            &s_state,
            w_target != NULL ? w_target : TINYACL_GOLDEN_W_COLS,
            &TINYACL_GOLDEN_TEST_FEATS[(size_t)n * (size_t)D],
            logits
        );
        pred_cyc_sum += (tinyacl_dwt_get_cycles() - cp0);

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
                if (e > max_err) {
                    max_err = e;
                }
                if (fabsf(g) > max_mag) {
                    max_mag = fabsf(g);
                }
            }
        }
        if (pred == gold_pred) {
            top1_ok++;
        }
    }
    res.predict_one_cycles = pred_cyc_sum / (TINYACL_GOLDEN_NUM_TEST > 0u ? TINYACL_GOLDEN_NUM_TEST : 1u);
    res.max_rel_logit_err = max_err / max_mag;
    res.top1_match = top1_ok;
    res.top1_total = TINYACL_GOLDEN_NUM_TEST;

    /* --- 4. Dual-Sector A/B Ping-Pong Flash CRC32 Self-Check --- */
    tinyacl_flash_header_t hdr;
    tinyacl_make_flash_header(&s_state, 1u, &hdr);
    res.crc_ok = tinyacl_verify_flash_record(&hdr, &s_state);

    /* --- 5. E6 Single-Sample Streaming Welford Latency (on isolated copy after E8 check) --- */
    const uint32_t cs0 = tinyacl_dwt_get_cycles();
    (void)tinyacl_update_sample(&s_state, &s_workspace, &TINYACL_GOLDEN_TRAIN_FEATS[0], TINYACL_GOLDEN_TRAIN_LABELS[0]);
    res.sample_update_cycles = tinyacl_dwt_get_cycles() - cs0;

    bench_log(print_fn, "[E6 DWT] sample_update = %lu cyc (%.3f ms) | batch_update(%lu) = %lu cyc (%.3f ms)\r\n",
              (unsigned long)res.sample_update_cycles, cycles_to_ms(res.sample_update_cycles, cpu_hz),
              (unsigned long)TINYACL_GOLDEN_TASK_SIZES[TINYACL_GOLDEN_NUM_TASKS - 1u],
              (unsigned long)res.batch_update_cycles, cycles_to_ms(res.batch_update_cycles, cpu_hz));
    bench_log(print_fn, "[E6 DWT] consolidate   = %lu cyc (%.3f ms) | predict_one = %lu cyc (%.4f ms)\r\n",
              (unsigned long)res.consolidate_cycles, cycles_to_ms(res.consolidate_cycles, cpu_hz),
              (unsigned long)res.predict_one_cycles, cycles_to_ms(res.predict_one_cycles, cpu_hz));
    bench_log(print_fn, "[E8 G4/G7] alpha_eff=%.6e | chol_retries=%lu | max_rel_err=%.6e | top1=%lu/%lu | crc32=%s\r\n",
              (double)info.alpha_eff, (unsigned long)res.chol_retries,
              (double)res.max_rel_logit_err, (unsigned long)res.top1_match, (unsigned long)res.top1_total,
              res.crc_ok ? "PASS" : "FAIL");

    /* --- 6. E7 Optional INA219 Active-Window Energy Trigger (N=500..1000 repeats) --- */
    if (energy_repeats > 0u) {
        bench_log(print_fn, "[E7 INA219] Starting active window: N=%lu back-to-back sample updates...\r\n",
                  (unsigned long)energy_repeats);
        if (gpio_trigger_fn != NULL) {
            gpio_trigger_fn(1);
        }
        const uint32_t ce0 = tinyacl_dwt_get_cycles();
        for (uint32_t r = 0u; r < energy_repeats; ++r) {
            uint32_t idx = r % TINYACL_GOLDEN_TASK_SIZES[0];
            (void)tinyacl_update_sample(
                &s_state, &s_workspace,
                &TINYACL_GOLDEN_TRAIN_FEATS[(size_t)idx * (size_t)D],
                TINYACL_GOLDEN_TRAIN_LABELS[idx]
            );
        }
        const uint32_t ce_tot = tinyacl_dwt_get_cycles() - ce0;
        if (gpio_trigger_fn != NULL) {
            gpio_trigger_fn(0);
        }
        bench_log(print_fn, "[E7 INA219] Window complete: total=%lu cyc (%.2f ms) | avg=%.3f ms/update\r\n",
                  (unsigned long)ce_tot, cycles_to_ms(ce_tot, cpu_hz),
                  cycles_to_ms(ce_tot, cpu_hz) / (double)energy_repeats);
    }

    res.gate_pass = (res.chol_retries == 0u) &&
                    (res.max_rel_logit_err < 1.0e-4f) &&
                    (res.top1_match == res.top1_total) &&
                    (res.crc_ok == 1);

    bench_log(print_fn, "================ [STM32 Gate Result: %s] ================\r\n",
              res.gate_pass ? "PASS" : "FAIL");

    if (result_out != NULL) {
        *result_out = res;
    }
    return res.gate_pass ? 0 : -4;
}
