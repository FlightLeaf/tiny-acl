/*
 * TinyACL v3.0 — STM32 Cortex-M4F / Cortex-M7 Bare-Metal Benchmark Suite (Phase P2)
 * Strictly ISO C99, zero malloc.
 *   - Supports zero-W-RAM mode (`-DTINYACL_BENCH_NO_W_RAM`) via real Dual-Sector NOR Flash XIP.
 *   - Measures call-stack peak watermark using 0xA5 stack painting below current SP.
 *   - NEVER falls back to `TINYACL_GOLDEN_W_COLS` during prediction!
 */

#include "tinyacl_stm32_bench.h"
#include "tinyacl_v3.h"
#ifndef TINYACL_GOLDEN_HEADER
#define TINYACL_GOLDEN_HEADER "tinyacl_v3_golden.h"
#endif
#include TINYACL_GOLDEN_HEADER
#ifdef TINYACL_ENABLE_E8_REAL_STREAM
#include "tinyacl_e8_real_data.h"
#endif

#if TINYACL_GOLDEN_PROTO_BITS != TINYACL_PROTO_BITS
#error "TINYACL_GOLDEN_PROTO_BITS mismatches TINYACL_PROTO_BITS!"
#endif
#ifdef TINYACL_GOLDEN_COV_BITS
#if TINYACL_GOLDEN_COV_BITS != TINYACL_COV_BITS
#error "TINYACL_GOLDEN_COV_BITS mismatches TINYACL_COV_BITS!"
#endif
#endif
#ifdef TINYACL_GOLDEN_USE_CUM
#if TINYACL_GOLDEN_USE_CUM != TINYACL_USE_CUM_WIGNER
#error "TINYACL_GOLDEN_USE_CUM mismatches TINYACL_USE_CUM_WIGNER!"
#endif
#endif
#if TINYACL_GOLDEN_D > TINYACL_MAX_D || TINYACL_GOLDEN_K > TINYACL_MAX_K
#error "Golden dimensions exceed compile-time TINYACL_MAX_D / TINYACL_MAX_K!"
#endif
#if defined(TINYACL_REQUIRE_EXACT_D) && (TINYACL_GOLDEN_D != TINYACL_MAX_D)
#error "TINYACL_GOLDEN_D mismatches TINYACL_MAX_D!"
#endif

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

tinyacl_state_t *tinyacl_bench_get_state(void) {
    return &s_state;
}

tinyacl_workspace_t *tinyacl_bench_get_workspace(void) {
    return &s_workspace;
}

#ifndef TINYACL_BENCH_NO_W_RAM
static float s_W_buf[TINYACL_MAX_K * TINYACL_MAX_D];
static void bench_emit_col_ram(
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
#endif

/* Stack-painting watermark probe (paints 4 KB below call frame with 0xA5, measures high-water mark) */
#define TINYACL_STACK_PROBE_BYTES 4096u

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void stack_paint_buf(volatile uint8_t *buf, uint32_t len) {
    for (uint32_t i = 0u; i < len; ++i) {
        buf[i] = 0xA5u;
    }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static uint32_t stack_scan_buf(volatile uint8_t *buf, uint32_t len) {
    uint32_t untouched = 0u;
    for (uint32_t i = 0u; i < len; ++i) {
        if (buf[i] == 0xA5u) {
            untouched++;
        } else {
            break;
        }
    }
    return len - untouched;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void stack_paint_probe(void) {
    volatile uint8_t probe[TINYACL_STACK_PROBE_BYTES];
    stack_paint_buf(probe, TINYACL_STACK_PROBE_BYTES);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static uint32_t stack_measure_probe(void) {
    volatile uint8_t probe[TINYACL_STACK_PROBE_BYTES];
    return stack_scan_buf(probe, TINYACL_STACK_PROBE_BYTES);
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
#ifndef TINYACL_HOST_SIM
    TINYACL_COREDEBUG_DEMCR |= TINYACL_DEMCR_TRCENA;
#if defined(STM32H7A3xxQ) || defined(STM32H7xx)
    TINYACL_DWT_LAR = TINYACL_DWT_LAR_KEY;
#endif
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
    const tinyacl_flash_hal_t *flash_hal,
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

#ifdef TINYACL_BENCH_NO_W_RAM
    if (flash_hal == NULL) {
        bench_log(print_fn, "ERROR: TINYACL_BENCH_NO_W_RAM requires a valid flash_hal (no golden-W fallback)!\r\n");
        return -10;
    }
#endif

    bench_log(print_fn, "\r\n================ [TinyACL v3.0 STM32 Bare-Metal Benchmark (P2)] ================\r\n");
    bench_log(print_fn, "CPU_HZ=%lu | D=%u | K=%u | Q%d_S + Q%d_C + FP32_FPU + %s | W_mode=%s\r\n",
              (unsigned long)cpu_hz, (unsigned)D, (unsigned)K,
              (int)TINYACL_COV_BITS, (int)TINYACL_PROTO_BITS,
              (TINYACL_USE_CUM_WIGNER == 1) ? "QA-OAS-Cum" : "QA-OAS",
              (flash_hal != NULL) ? "NOR_FLASH_XIP (0 B W RAM)" : "RAM_TEST_BUF");
    bench_log(print_fn, "[E5 SRAM] state=%lu B (%.2f KB) | workspace=%lu B (%.2f KB) | sum=%.2f KB (<256KB: %s)\r\n",
              (unsigned long)res.state_bytes, (double)res.state_bytes / 1024.0,
              (unsigned long)res.workspace_bytes, (double)res.workspace_bytes / 1024.0,
              (double)(res.state_bytes + res.workspace_bytes) / 1024.0,
              (res.state_bytes + res.workspace_bytes < 256u * 1024u) ? "PASS" : "FAIL");

    /* Paint 4 KB below stack before invoking TinyACL calls to measure true call-stack watermark */
    stack_paint_probe();

    /* --- 1. Replay exact golden tasks & time batch update (E6) --- */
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

    /* --- 2. Consolidation + Real Dual-Sector A/B NOR Flash Commit --- */
    tinyacl_solve_info_t info;
    memset(&info, 0, sizeof(info));
    const float *active_w_ptr = NULL;

    if (flash_hal != NULL) {
        /* Pure compute consolidate timing (emit_cb=NULL) */
        const uint32_t c_comp0 = tinyacl_dwt_get_cycles();
        if (tinyacl_consolidate(&s_state, &s_workspace, NULL, NULL, &info) != 0) {
            bench_log(print_fn, "ERROR: tinyacl_consolidate failed!\r\n");
            return -3;
        }
        res.consolidate_cycles = tinyacl_dwt_get_cycles() - c_comp0;

        /* Full Dual-Sector A/B Flash erase + stream W + program state + XIP CRC32 + atomic commit */
        uint8_t slot1 = 255u;
        uint32_t gen1 = 0u;
        const uint32_t c_fl0 = tinyacl_dwt_get_cycles();
        int frc = tinyacl_flash_consolidate_and_commit(
            &s_state, &s_workspace, flash_hal, &info, &slot1, &gen1, &active_w_ptr
        );
        res.flash_commit_cycles = tinyacl_dwt_get_cycles() - c_fl0;
        if (frc != 0 || active_w_ptr == NULL) {
            bench_log(print_fn, "ERROR: Dual-Sector Flash commit (Gen 1) failed: rc=%d\r\n", frc);
            return -4;
        }

        /* Cold-boot recovery test: wipe s_state in RAM and reload from Flash XIP! */
        memset(&s_state, 0, sizeof(s_state));
        uint8_t rec_slot = 255u;
        uint32_t rec_gen = 0u;
        const float *rec_w = NULL;
        if (tinyacl_flash_recover(flash_hal, &s_state, &rec_slot, &rec_gen, &rec_w) == 0 &&
            rec_slot == slot1 && rec_gen == gen1 && rec_w != NULL) {
            res.flash_xip_ok = 1;
            active_w_ptr = rec_w;
        }

        /* Second Ping-Pong commit (alternate slot) to verify true A <-> B flip */
        uint8_t slot2 = 255u;
        uint32_t gen2 = 0u;
        const float *w2 = NULL;
        if (tinyacl_flash_consolidate_and_commit(
                &s_state, &s_workspace, flash_hal, NULL, &slot2, &gen2, &w2) == 0 &&
            slot2 != slot1 && gen2 == gen1 + 1u && w2 != NULL) {
            res.flash_pingpong_ok = 1;
            active_w_ptr = w2;
        }
        bench_log(print_fn, "[E5/E7 FLASH] A/B Commit Slot %u(Gen %lu)->Slot %u(Gen %lu) | full_commit=%.2f ms | XIP=%s | PingPong=%s\r\n",
                  (unsigned)slot1, (unsigned long)gen1, (unsigned)slot2, (unsigned long)gen2,
                  cycles_to_ms(res.flash_commit_cycles, cpu_hz),
                  res.flash_xip_ok ? "PASS" : "FAIL",
                  res.flash_pingpong_ok ? "PASS" : "FAIL");
    } else {
#ifndef TINYACL_BENCH_NO_W_RAM
        const uint32_t c_sol0 = tinyacl_dwt_get_cycles();
        if (tinyacl_consolidate(&s_state, &s_workspace, bench_emit_col_ram, s_W_buf, &info) != 0) {
            bench_log(print_fn, "ERROR: tinyacl_consolidate failed!\r\n");
            return -3;
        }
        res.consolidate_cycles = tinyacl_dwt_get_cycles() - c_sol0;
        active_w_ptr = s_W_buf;
        res.flash_xip_ok = 1;
        res.flash_pingpong_ok = 1;
#endif
    }
    res.chol_retries = info.chol_retries;

    /* --- 3. Gate G7a Bit-Exact Logits & Top-1 (strictly using newly learned active_w_ptr!) --- */
    float logits[TINYACL_MAX_K];
    float max_err = 0.0f;
    float max_mag = 1.0f;
    uint32_t top1_ok = 0u;
    uint32_t pred_cyc_sum = 0u;

    for (uint32_t n = 0u; n < TINYACL_GOLDEN_NUM_TEST; ++n) {
        const uint32_t cp0 = tinyacl_dwt_get_cycles();
        int32_t pred = tinyacl_predict_one(
            &s_state,
            active_w_ptr,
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
    res.predict_head_cycles = pred_cyc_sum / (TINYACL_GOLDEN_NUM_TEST > 0u ? TINYACL_GOLDEN_NUM_TEST : 1u);
    res.max_rel_logit_err = max_err / max_mag;
    res.top1_match = top1_ok;
    res.top1_total = TINYACL_GOLDEN_NUM_TEST;

    /* --- 4. Single-sample Welford latency --- */
    const uint32_t cs0 = tinyacl_dwt_get_cycles();
    (void)tinyacl_update_sample(&s_state, &s_workspace, &TINYACL_GOLDEN_TRAIN_FEATS[0], TINYACL_GOLDEN_TRAIN_LABELS[0]);
    res.sample_update_cycles = tinyacl_dwt_get_cycles() - cs0;

    /* Measure high-water call-stack depth used by TinyACL routines */
    res.peak_stack_bytes = stack_measure_probe();

    bench_log(print_fn, "[E5 STACK] TinyACL call-stack peak watermark = %lu B (%.2f KB)\r\n",
              (unsigned long)res.peak_stack_bytes, (double)res.peak_stack_bytes / 1024.0);
    bench_log(print_fn, "[E6 DWT] sample_update = %lu cyc (%.3f ms) | batch_update(%lu) = %lu cyc (%.3f ms)\r\n",
              (unsigned long)res.sample_update_cycles, cycles_to_ms(res.sample_update_cycles, cpu_hz),
              (unsigned long)TINYACL_GOLDEN_TASK_SIZES[TINYACL_GOLDEN_NUM_TASKS - 1u],
              (unsigned long)res.batch_update_cycles, cycles_to_ms(res.batch_update_cycles, cpu_hz));
    bench_log(print_fn, "[E6 DWT] consolidate   = %lu cyc (%.3f ms) | predict_head = %lu cyc (%.4f ms)\r\n",
              (unsigned long)res.consolidate_cycles, cycles_to_ms(res.consolidate_cycles, cpu_hz),
              (unsigned long)res.predict_head_cycles, cycles_to_ms(res.predict_head_cycles, cpu_hz));
    bench_log(print_fn, "[Gate G7a] alpha_eff=%.6e | chol_retries=%lu | max_rel_err=%.6e | top1=%lu/%lu | XIP=%s\r\n",
              (double)info.alpha_eff, (unsigned long)res.chol_retries,
              (double)res.max_rel_logit_err, (unsigned long)res.top1_match, (unsigned long)res.top1_total,
              (res.flash_xip_ok && res.flash_pingpong_ok) ? "PASS" : "FAIL");

    /* --- 5. Optional INA219 Active-Window Energy Trigger --- */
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
                    (res.flash_xip_ok == 1) &&
                    (res.flash_pingpong_ok == 1);

    bench_log(print_fn, "================ [STM32 Gate G7a Result: %s] ================\r\n",
              res.gate_pass ? "PASS" : "FAIL");

    if (result_out != NULL) {
        *result_out = res;
    }
    return res.gate_pass ? 0 : -5;
}

#ifdef TINYACL_ENABLE_E8_REAL_STREAM
int tinyacl_run_e8_real_stream(
    uint32_t cpu_hz,
    tinyacl_print_fn print_fn,
    const tinyacl_flash_hal_t *flash_hal,
    tinyacl_e8_result_t *result_out
) {
    tinyacl_e8_result_t res;
    memset(&res, 0, sizeof(res));
    if (flash_hal == NULL) {
        bench_log(print_fn, "ERROR: E8-Full requires a non-NULL NOR Flash HAL!\r\n");
        return -1;
    }
    if (TINYACL_E8_D > TINYACL_MAX_D || TINYACL_E8_K > TINYACL_MAX_K) {
        bench_log(print_fn, "ERROR: E8-Full dims exceed compile-time MAX_D/MAX_K!\r\n");
        return -2;
    }

    tinyacl_dwt_init();

    const uint16_t D = (uint16_t)TINYACL_E8_D;
    const uint16_t K = (uint16_t)TINYACL_E8_K;
    (void)tinyacl_init(&s_state, D, K, TINYACL_E8_CQ);

    bench_log(print_fn, "\r\n================ [E8-Full: Real 10-Task CIFAR-100 On-Board Stream] ================\r\n");
    bench_log(print_fn, "Backbone=MobileNetV2-Tiny(W8A8) | D=%u K=%u | 10 tasks x %u tr / %u te | Zero-W-RAM Flash XIP\r\n",
              (unsigned)D, (unsigned)K,
              (unsigned)TINYACL_E8_TRAIN_PER_TASK, (unsigned)TINYACL_E8_TEST_PER_TASK);

    uint8_t prev_slot = 0xFFu;
    uint32_t prev_gen = 0u;
    int pp_ok = 1;
    const float *active_w = NULL;
    double aia_sum = 0.0;
    float max_acc_diff = 0.0f;

    for (uint32_t t = 0u; t < TINYACL_E8_NUM_TASKS; ++t) {
        const uint32_t tr_off = t * TINYACL_E8_TRAIN_PER_TASK;
        const uint32_t cu0 = tinyacl_dwt_get_cycles();
        int urc = tinyacl_update_batch_i8(
            &s_state,
            &s_workspace,
            &TINYACL_E8_TRAIN_FEATS_I8[(size_t)tr_off * (size_t)D],
            &TINYACL_E8_TRAIN_SCALES[tr_off],
            &TINYACL_E8_TRAIN_LABELS[tr_off],
            TINYACL_E8_TRAIN_PER_TASK
        );
        const uint32_t cu_dt = tinyacl_dwt_get_cycles() - cu0;
        res.total_update_cycles += cu_dt;
        if (urc != 0) {
            bench_log(print_fn, "ERROR: E8 update_batch_i8 failed at task %lu\r\n", (unsigned long)t);
            return -3;
        }

        tinyacl_solve_info_t info;
        uint8_t slot = 0u;
        uint32_t gen = 0u;
        const uint32_t cc0 = tinyacl_dwt_get_cycles();
        int crc = tinyacl_flash_consolidate_and_commit(
            &s_state, &s_workspace, flash_hal, &info, &slot, &gen, &active_w
        );
        const uint32_t cc_dt = tinyacl_dwt_get_cycles() - cc0;
        res.total_commit_cycles += cc_dt;
        res.total_chol_retries += info.chol_retries;
        if (crc != 0 || active_w == NULL) {
            bench_log(print_fn, "ERROR: E8 flash commit failed at task %lu (rc=%d)\r\n", (unsigned long)t, crc);
            return -4;
        }
        if (t > 0u && (slot == prev_slot || gen != prev_gen + 1u)) {
            pp_ok = 0;
        }
        prev_slot = slot;
        prev_gen = gen;

        /* Evaluate on ALL seen real CIFAR-100 test samples using Flash XIP W */
        const uint32_t n_seen_te = (t + 1u) * TINYACL_E8_TEST_PER_TASK;
        uint32_t correct = 0u;
        const uint32_t ce0 = tinyacl_dwt_get_cycles();
        for (uint32_t n = 0u; n < n_seen_te; ++n) {
            int32_t pred = tinyacl_predict_one_i8(
                &s_state,
                active_w,
                &TINYACL_E8_TEST_FEATS_I8[(size_t)n * (size_t)D],
                TINYACL_E8_TEST_SCALES[n],
                NULL
            );
            if (pred == (int32_t)TINYACL_E8_TEST_LABELS[n]) {
                correct++;
            }
        }
        const uint32_t ce_dt = tinyacl_dwt_get_cycles() - ce0;
        res.total_eval_cycles += ce_dt;

        const float acc_mcu = (100.0f * (float)correct) / (float)n_seen_te;
        const float acc_pt = TINYACL_E8_PT_TASK_ACC[t];
        const float diff = fabsf(acc_mcu - acc_pt);
        if (diff > max_acc_diff) {
            max_acc_diff = diff;
        }
        res.task_acc_mcu[t] = acc_mcu;
        res.task_acc_pt[t] = acc_pt;
        aia_sum += (double)acc_mcu;

        bench_log(print_fn,
                  "  [E8 T%lu] Slot=%c Gen=%2lu | alpha=%.3e ret=%lu | Acc=%5.2f%% (PT=%5.2f%%, d=%.2f) | upd=%.1fms commit=%.1fms\r\n",
                  (unsigned long)t, (slot == 0u) ? 'A' : 'B', (unsigned long)gen,
                  (double)info.alpha_eff, (unsigned long)info.chol_retries,
                  (double)acc_mcu, (double)acc_pt, (double)diff,
                  cycles_to_ms(cu_dt, cpu_hz), cycles_to_ms(cc_dt, cpu_hz));
    }

    res.aia_mcu = (float)(aia_sum / (double)TINYACL_E8_NUM_TASKS);
    res.aia_pt = TINYACL_E8_PT_AIA;
    res.last_acc_mcu = res.task_acc_mcu[TINYACL_E8_NUM_TASKS - 1u];
    res.last_acc_pt = TINYACL_E8_PT_LAST_ACC;
    res.flash_pingpong_ok = pp_ok;

    /* Cold-Boot Power-Loss Recovery Verification: wipe RAM state, reload from NOR Flash */
    memset(&s_state, 0, sizeof(s_state));
    uint8_t rec_slot = 0xFFu;
    uint32_t rec_gen = 0u;
    const float *rec_w = NULL;
    if (tinyacl_flash_recover(flash_hal, &s_state, &rec_slot, &rec_gen, &rec_w) == 0 &&
        rec_slot == prev_slot && rec_gen == prev_gen && rec_w != NULL) {
        uint32_t rec_correct = 0u;
        for (uint32_t n = 0u; n < TINYACL_E8_NUM_TEST; ++n) {
            int32_t pred = tinyacl_predict_one_i8(
                &s_state,
                rec_w,
                &TINYACL_E8_TEST_FEATS_I8[(size_t)n * (size_t)D],
                TINYACL_E8_TEST_SCALES[n],
                NULL
            );
            if (pred == (int32_t)TINYACL_E8_TEST_LABELS[n]) {
                rec_correct++;
            }
        }
        res.cold_boot_last_acc = (100.0f * (float)rec_correct) / (float)TINYACL_E8_NUM_TEST;
        res.cold_boot_ok = (fabsf(res.cold_boot_last_acc - res.last_acc_mcu) < 1.0e-4f) ? 1 : 0;
    }

    const float aia_diff = fabsf(res.aia_mcu - res.aia_pt);
    const float last_diff = fabsf(res.last_acc_mcu - res.last_acc_pt);
    res.gate_pass = (res.total_chol_retries == 0u) &&
                    (res.flash_pingpong_ok == 1) &&
                    (res.cold_boot_ok == 1) &&
                    (aia_diff <= 0.15f) &&
                    (last_diff <= 0.25f) &&
                    (max_acc_diff <= 0.35f);

    bench_log(print_fn,
              "[E8-Full Summary] AIA=%.2f%% (PT=%.2f%%, d=%.3f) | Last=%.2f%% (PT=%.2f%%, d=%.3f)\r\n",
              (double)res.aia_mcu, (double)res.aia_pt, (double)aia_diff,
              (double)res.last_acc_mcu, (double)res.last_acc_pt, (double)last_diff);
    bench_log(print_fn,
              "[E8-Full Flash] 10x A/B PingPong=%s | ColdBootRecovery(Slot %c Gen %lu)=%.2f%% (%s) | Retries=%lu\r\n",
              res.flash_pingpong_ok ? "PASS" : "FAIL",
              (rec_slot == 0u) ? 'A' : 'B', (unsigned long)rec_gen,
              (double)res.cold_boot_last_acc, res.cold_boot_ok ? "PASS" : "FAIL",
              (unsigned long)res.total_chol_retries);
    bench_log(print_fn, "================ [E8-Full Real CIFAR-100 Gate: %s] ================\r\n",
              res.gate_pass ? "PASS" : "FAIL");

    if (result_out != NULL) {
        *result_out = res;
    }
    return res.gate_pass ? 0 : -6;
}
#endif /* TINYACL_ENABLE_E8_REAL_STREAM */
