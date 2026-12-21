/*
 * TinyACL v3.0 — STM32F412ZG Phase P3 Energy Suite (INA219 External Trigger)
 *                & Zero-Flash-Bloat VCP Real-Feature Streaming E8-Val Server
 *
 * Strictly zero malloc, zero extra persistent .bss RAM (reuses bench state/workspace).
 */
#include "tinyacl_f4_p3_suite.h"
#include "tinyacl_v3.h"
#ifndef TINYACL_GOLDEN_HEADER
#define TINYACL_GOLDEN_HEADER "tinyacl_v3_golden.h"
#endif
#include TINYACL_GOLDEN_HEADER

#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>
#include "main.h"
#if (TINYACL_MAX_D == 192)
#include "tiny_dscnn_int8.h"
#include "tiny_dscnn_weights.h"
#endif

extern UART_HandleTypeDef huart3;
extern uint32_t _estack;

#define TINYACL_F4_TOTAL_STACK_BYTES (8192u)

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void tinyacl_f4_stack_paint_full_8kb(void) {
    volatile uint8_t anchor = 0u;
    const uintptr_t sp_approx = (uintptr_t)&anchor;
    const uintptr_t stack_top = (uintptr_t)&_estack;
    const uintptr_t stack_bot = stack_top - (uintptr_t)TINYACL_F4_TOTAL_STACK_BYTES;
    if (sp_approx <= stack_bot + 256u || sp_approx > stack_top) {
        return;
    }
    const uintptr_t paint_end = sp_approx - 256u;
    __disable_irq();
    volatile uint8_t *p = (volatile uint8_t *)stack_bot;
    for (uintptr_t a = stack_bot; a < paint_end; ++a) {
        *p++ = 0xA5u;
    }
    __enable_irq();
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
uint32_t tinyacl_f4_stack_measure_full_8kb(void) {
    const uintptr_t stack_top = (uintptr_t)&_estack;
    const uintptr_t stack_bot = stack_top - (uintptr_t)TINYACL_F4_TOTAL_STACK_BYTES;
    const volatile uint8_t *p = (const volatile uint8_t *)stack_bot;
    uint32_t untouched = 0u;
    while (untouched < TINYACL_F4_TOTAL_STACK_BYTES && p[untouched] == 0xA5u) {
        ++untouched;
    }
    return TINYACL_F4_TOTAL_STACK_BYTES - untouched;
}

static void p3_log(tinyacl_print_fn print_fn, const char *fmt, ...) {
    char buf[256];
    va_list args;
    va_start(args, fmt);
    (void)vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    if (print_fn != NULL) {
        print_fn(buf);
    }
}

static double p3_cyc_to_ms(uint32_t cyc, uint32_t cpu_hz) {
    return 1000.0 * (double)cyc / (double)(cpu_hz > 0u ? cpu_hz : 1u);
}

static void p3_quiet_gap(tinyacl_gpio_trigger_fn trig, uint32_t ms) {
    if (trig != NULL) {
        trig(0);
    }
    HAL_Delay(ms);
}

int tinyacl_f4_run_e7_energy_suite(
    uint32_t cpu_hz,
    tinyacl_print_fn print_fn,
    tinyacl_gpio_trigger_fn gpio_trigger_fn,
    const tinyacl_flash_hal_t *flash_hal,
    tinyacl_flash_f4_ctx_t *flash_ctx
) {
    if (flash_hal == NULL) {
        return -1;
    }

    tinyacl_state_t *st = tinyacl_bench_get_state();
    tinyacl_workspace_t *ws = tinyacl_bench_get_workspace();
    const uint16_t D = TINYACL_GOLDEN_D;
    const uint16_t K = TINYACL_GOLDEN_K;

    tinyacl_dwt_init();

    /* Prepare valid consolidated state + Flash XIP W before energy measurement */
    if (tinyacl_init(st, D, K, TINYACL_GOLDEN_CQ) != 0) {
        return -2;
    }
    uint32_t off = 0u;
    for (uint32_t t = 0u; t < TINYACL_GOLDEN_NUM_TASKS; ++t) {
        uint32_t n_t = TINYACL_GOLDEN_TASK_SIZES[t];
        if (tinyacl_update_batch(
                st, ws,
                &TINYACL_GOLDEN_TRAIN_FEATS[(size_t)off * (size_t)D],
                &TINYACL_GOLDEN_TRAIN_LABELS[off],
                n_t) != 0) {
            return -3;
        }
        off += n_t;
    }
    uint8_t active_slot = 0u;
    uint32_t active_gen = 0u;
    const float *active_w = NULL;
    if (tinyacl_flash_consolidate_and_commit(
            st, ws, flash_hal, NULL, &active_slot, &active_gen, &active_w) != 0 ||
        active_w == NULL) {
        return -4;
    }

    p3_log(print_fn, "\r\n================ [E7 INA219 7-Window Energy Suite (F412ZG @ %lu MHz)] ================\r\n",
           (unsigned long)(cpu_hz / 1000000u));
    p3_log(print_fn, "Trigger GPIO: PD14 (Arduino D10, CN7-16, ALL LEDs OFF) | HIGH=Active Window, LOW=2000ms Quiet Gap\r\n");
    p3_log(print_fn, "Config: D=%u, K=%u, Q%d_S + Q%d_C (CUM=%d), Flash_XIP (0 B W-RAM)\r\n",
           (unsigned)D, (unsigned)K, (int)TINYACL_COV_BITS, (int)TINYACL_PROTO_BITS,
           (int)TINYACL_USE_CUM_WIGNER);

    /* Initial 2 s quiet guard */
    p3_quiet_gap(gpio_trigger_fn, 2000u);

    /* --- Window 1: IDLE_WFI (3,000 ms Sleep Baseline via __WFI) --- */
    p3_log(print_fn, "[E7_W1_START] IDLE_WFI (3000 ms Sleep baseline)\r\n");
    if (gpio_trigger_fn != NULL) gpio_trigger_fn(1);
    {
        const uint32_t t0 = HAL_GetTick();
        const uint32_t c0 = tinyacl_dwt_get_cycles();
        while ((HAL_GetTick() - t0) < 3000u) {
            __WFI();
        }
        const uint32_t dt = tinyacl_dwt_get_cycles() - c0;
        if (gpio_trigger_fn != NULL) gpio_trigger_fn(0);
        p3_log(print_fn, "[E7_W1_END]   IDLE_WFI | dur=%.2f ms (cyc=%lu)\r\n",
               p3_cyc_to_ms(dt, cpu_hz), (unsigned long)dt);
    }
    p3_quiet_gap(gpio_trigger_fn, 2000u);

    /* --- Window 2: IDLE_SPIN (3,000 ms Active Clock NOP Baseline) --- */
    p3_log(print_fn, "[E7_W2_START] IDLE_SPIN (3000 ms Active NOP baseline)\r\n");
    if (gpio_trigger_fn != NULL) gpio_trigger_fn(1);
    {
        const uint32_t t0 = HAL_GetTick();
        const uint32_t c0 = tinyacl_dwt_get_cycles();
        while ((HAL_GetTick() - t0) < 3000u) {
            __NOP(); __NOP(); __NOP(); __NOP();
        }
        const uint32_t dt = tinyacl_dwt_get_cycles() - c0;
        if (gpio_trigger_fn != NULL) gpio_trigger_fn(0);
        p3_log(print_fn, "[E7_W2_END]   IDLE_SPIN | dur=%.2f ms (cyc=%lu)\r\n",
               p3_cyc_to_ms(dt, cpu_hz), (unsigned long)dt);
    }
    p3_quiet_gap(gpio_trigger_fn, 2000u);

    /* --- Window 3: SAMPLE_UPDATE (N=500 back-to-back single-sample updates) --- */
    {
        const uint32_t N = 500u;
        p3_log(print_fn, "[E7_W3_START] SAMPLE_UPDATE (N=%lu)\r\n", (unsigned long)N);
        if (gpio_trigger_fn != NULL) gpio_trigger_fn(1);
        const uint32_t c0 = tinyacl_dwt_get_cycles();
        for (uint32_t r = 0u; r < N; ++r) {
            uint32_t idx = r % TINYACL_GOLDEN_TASK_SIZES[0];
            (void)tinyacl_update_sample(
                st, ws,
                &TINYACL_GOLDEN_TRAIN_FEATS[(size_t)idx * (size_t)D],
                TINYACL_GOLDEN_TRAIN_LABELS[idx]
            );
        }
        const uint32_t dt = tinyacl_dwt_get_cycles() - c0;
        if (gpio_trigger_fn != NULL) gpio_trigger_fn(0);
        const double ms = p3_cyc_to_ms(dt, cpu_hz);
        p3_log(print_fn, "[E7_W3_END]   SAMPLE_UPDATE | N=%lu | dur=%.2f ms | avg=%.3f ms/sample\r\n",
               (unsigned long)N, ms, ms / (double)N);
    }
    p3_quiet_gap(gpio_trigger_fn, 2000u);

    /* --- Window 4: BATCH_UPDATE_48 (N=50 batches = 2,400 samples) --- */
    {
        const uint32_t N_B = 50u;
        const uint32_t B_SZ = TINYACL_GOLDEN_TASK_SIZES[0]; /* 48 */
        p3_log(print_fn, "[E7_W4_START] BATCH_UPDATE(%lu) x %lu (%lu samples)\r\n",
               (unsigned long)B_SZ, (unsigned long)N_B, (unsigned long)(N_B * B_SZ));
        if (gpio_trigger_fn != NULL) gpio_trigger_fn(1);
        const uint32_t c0 = tinyacl_dwt_get_cycles();
        for (uint32_t r = 0u; r < N_B; ++r) {
            (void)tinyacl_update_batch(
                st, ws,
                &TINYACL_GOLDEN_TRAIN_FEATS[0],
                &TINYACL_GOLDEN_TRAIN_LABELS[0],
                B_SZ
            );
        }
        const uint32_t dt = tinyacl_dwt_get_cycles() - c0;
        if (gpio_trigger_fn != NULL) gpio_trigger_fn(0);
        const double ms = p3_cyc_to_ms(dt, cpu_hz);
        p3_log(print_fn, "[E7_W4_END]   BATCH_UPDATE | batches=%lu | dur=%.2f ms | avg=%.3f ms/sample\r\n",
               (unsigned long)N_B, ms, ms / (double)(N_B * B_SZ));
    }
    p3_quiet_gap(gpio_trigger_fn, 2000u);

    /* --- Window 5: CONSOLIDATE_COMPUTE (N=20 pure QA-OAS + Cholesky + 100-class solves) --- */
    {
        const uint32_t N_C = 20u;
        p3_log(print_fn, "[E7_W5_START] CONSOLIDATE_COMPUTE (N=%lu)\r\n", (unsigned long)N_C);
        if (gpio_trigger_fn != NULL) gpio_trigger_fn(1);
        const uint32_t c0 = tinyacl_dwt_get_cycles();
        for (uint32_t r = 0u; r < N_C; ++r) {
            (void)tinyacl_consolidate(st, ws, NULL, NULL, NULL);
        }
        const uint32_t dt = tinyacl_dwt_get_cycles() - c0;
        if (gpio_trigger_fn != NULL) gpio_trigger_fn(0);
        const double ms = p3_cyc_to_ms(dt, cpu_hz);
        p3_log(print_fn, "[E7_W5_END]   CONSOLIDATE_COMPUTE | N=%lu | dur=%.2f ms | avg=%.2f ms/solve\r\n",
               (unsigned long)N_C, ms, ms / (double)N_C);
    }
    p3_quiet_gap(gpio_trigger_fn, 2000u);

    /* --- Window 6: PREDICT_HEAD_XIP (N=2,000 Flash-XIP 100-class head predictions) --- */
    {
        const uint32_t N_P = 2000u;
        float logits[TINYACL_MAX_K];
        volatile int32_t sink = 0;
        p3_log(print_fn, "[E7_W6_START] PREDICT_HEAD_XIP (N=%lu)\r\n", (unsigned long)N_P);
        if (gpio_trigger_fn != NULL) gpio_trigger_fn(1);
        const uint32_t c0 = tinyacl_dwt_get_cycles();
        for (uint32_t r = 0u; r < N_P; ++r) {
            uint32_t idx = r % TINYACL_GOLDEN_NUM_TEST;
            sink ^= tinyacl_predict_one(
                st, active_w,
                &TINYACL_GOLDEN_TEST_FEATS[(size_t)idx * (size_t)D],
                logits
            );
        }
        const uint32_t dt = tinyacl_dwt_get_cycles() - c0;
        if (gpio_trigger_fn != NULL) gpio_trigger_fn(0);
        const double ms = p3_cyc_to_ms(dt, cpu_hz);
        p3_log(print_fn, "[E7_W6_END]   PREDICT_HEAD_XIP | N=%lu | dur=%.2f ms | avg=%.4f ms/pred (sink=%ld)\r\n",
               (unsigned long)N_P, ms, ms / (double)N_P, (long)sink);
    }
    p3_quiet_gap(gpio_trigger_fn, 2000u);

    /* --- Window 7: FLASH_AB_COMMIT (N=4 full A/B erase+consolidate+program+CRC32 commits) --- */
    {
        const uint32_t N_F = 4u;
        if (flash_ctx != NULL) {
            tinyacl_flash_f4_reset_stats(flash_ctx);
        }
        p3_log(print_fn, "[E7_W7_START] FLASH_AB_COMMIT (N=%lu full A/B commits)\r\n", (unsigned long)N_F);
        if (gpio_trigger_fn != NULL) gpio_trigger_fn(1);
        const uint32_t c0 = tinyacl_dwt_get_cycles();
        for (uint32_t r = 0u; r < N_F; ++r) {
            uint8_t sl = 0u;
            uint32_t gn = 0u;
            const float *wp = NULL;
            (void)tinyacl_flash_consolidate_and_commit(st, ws, flash_hal, NULL, &sl, &gn, &wp);
        }
        const uint32_t dt = tinyacl_dwt_get_cycles() - c0;
        if (gpio_trigger_fn != NULL) gpio_trigger_fn(0);
        const double ms = p3_cyc_to_ms(dt, cpu_hz);
        p3_log(print_fn, "[E7_W7_END]   FLASH_AB_COMMIT | N=%lu | dur=%.2f ms | avg=%.2f ms/commit\r\n",
               (unsigned long)N_F, ms, ms / (double)N_F);
        if (flash_ctx != NULL) {
            p3_log(print_fn, "[E7_W7_FLASH] avg_erase=%.2f ms | avg_prog=%.2f ms | prog_per_slot=%lu B | err=0x%08lX\r\n",
                   (double)flash_ctx->total_erase_cycles * 1000.0 / ((double)cpu_hz * (double)N_F),
                   (double)flash_ctx->total_program_cycles * 1000.0 / ((double)cpu_hz * (double)N_F),
                   (unsigned long)(flash_ctx->program_bytes[0] / (flash_ctx->erase_count[0] > 0u ? flash_ctx->erase_count[0] : 1u)),
                   (unsigned long)flash_ctx->last_hal_error);
        }
    }
    p3_quiet_gap(gpio_trigger_fn, 1000u);
    p3_log(print_fn, "================ [E7 INA219 Energy Suite Complete] ================\r\n");
    return 0;
}

/* ============================================================================
 * Zero-Flash-Bloat Binary VCP Streaming Server for Real-Feature E8-Val
 * ============================================================================ */
#define VCP_SYNC0             0x54u /* 'T' */
#define VCP_SYNC1             0x41u /* 'A' */
#define VCP_ACK_BYTE          0xACu

#define VCP_CMD_INIT            0x01u
#define VCP_CMD_UPDATE_CHUNK    0x02u
#define VCP_CMD_COMMIT_FLASH    0x03u
#define VCP_CMD_PREDICT_BATCH   0x04u
#define VCP_CMD_COLD_RECOVER    0x05u
#define VCP_CMD_GET_INFO        0x06u
#define VCP_CMD_GET_INFO_EXT    0x07u
#define VCP_CMD_CONSOLIDATE_ONLY 0x08u
#define VCP_CMD_E2E_STAGE_RAW   0x10u
#define VCP_CMD_E2E_FLUSH_BATCH 0x11u
#define VCP_CMD_E2E_PREDICT_RAW 0x12u
#define VCP_CMD_EXIT            0xFFu

#define VCP_MAX_UPD_CHUNK       8u
#define VCP_MAX_PRED_BATCH      8u

/* Disjoint raw 32x32x3 input staging slice inside ws->L_packed (bytes 32768..35839):
 * CNN Arena uses only bytes 0..30719, so offset 32768 is 100% alias-free with +0 B .bss/+0 B stack! */
#define TINYACL_WS_RAW_IN_OFFSET (32768u)

#if (TINYACL_MAX_D == 192)
static float quantize_feat_to_i8(const float *f192, int8_t *q192);
#endif

static int uart_read_exact(uint8_t *buf, uint32_t len, uint32_t timeout_ms) {
    uint32_t got = 0u;
    while (got < len) {
        uint16_t chunk = (uint16_t)((len - got > 1024u) ? 1024u : (len - got));
        if (HAL_UART_Receive(&huart3, buf + got, chunk, timeout_ms) != HAL_OK) {
            return -1;
        }
        got += chunk;
    }
    return 0;
}

static int uart_write_exact(const uint8_t *buf, uint32_t len) {
    return (HAL_UART_Transmit(&huart3, (uint8_t *)buf, (uint16_t)len, HAL_MAX_DELAY) == HAL_OK) ? 0 : -1;
}

int tinyacl_f4_run_vcp_stream_server(
    uint32_t cpu_hz,
    const tinyacl_flash_hal_t *flash_hal
) {
    if (flash_hal == NULL) {
        return -1;
    }

    tinyacl_state_t *st = tinyacl_bench_get_state();
    tinyacl_workspace_t *ws = tinyacl_bench_get_workspace();
    const float *active_w = NULL;

    /* Transient stack buffers (zero persistent .bss SRAM!) */
    int8_t   upd_feats[VCP_MAX_UPD_CHUNK * TINYACL_MAX_D];
    float    upd_scales[VCP_MAX_UPD_CHUNK];
    uint8_t  upd_labels[VCP_MAX_UPD_CHUNK];
    int16_t  pred_out[VCP_MAX_PRED_BATCH];

    tinyacl_dwt_init();
    tinyacl_f4_stack_paint_full_8kb();

    /* Send ready banner so host Python script synchronizes cleanly */
    const char *ready_msg = "[VCP_STREAM_READY]\r\n";
    (void)uart_write_exact((const uint8_t *)ready_msg, (uint32_t)strlen(ready_msg));

    for (;;) {
        /* Hunt for 2-byte sync header 0x54 0x41 */
        uint8_t b = 0u;
        if (uart_read_exact(&b, 1u, 60000u) != 0) {
            return -2; /* Idle timeout -> exit cleanly back to menu */
        }
        if (b != VCP_SYNC0) {
            continue;
        }
        if (uart_read_exact(&b, 1u, 1000u) != 0 || b != VCP_SYNC1) {
            continue;
        }

        uint8_t cmd = 0u;
        if (uart_read_exact(&cmd, 1u, 1000u) != 0) {
            return -3;
        }

        if (cmd == VCP_CMD_GET_INFO) {
            uint8_t resp[2 + 2 + 2 + 1 + 4 + 4 + 4];
            uint16_t md = (uint16_t)TINYACL_MAX_D;
            uint16_t mk = (uint16_t)TINYACL_MAX_K;
            uint8_t  pb = (uint8_t)TINYACL_PROTO_BITS;
            uint32_t sb = (uint32_t)sizeof(tinyacl_state_t);
            uint32_t wb = (uint32_t)sizeof(tinyacl_workspace_t);
            resp[0] = VCP_ACK_BYTE;
            resp[1] = VCP_CMD_GET_INFO;
            memcpy(&resp[2],  &md, 2u);
            memcpy(&resp[4],  &mk, 2u);
            resp[6] = pb;
            memcpy(&resp[7],  &cpu_hz, 4u);
            memcpy(&resp[11], &sb, 4u);
            memcpy(&resp[15], &wb, 4u);
            (void)uart_write_exact(resp, sizeof(resp));
        } else if (cmd == VCP_CMD_GET_INFO_EXT) {
            uint8_t resp[26];
            uint16_t md = (uint16_t)TINYACL_MAX_D;
            uint16_t mk = (uint16_t)TINYACL_MAX_K;
            uint32_t sb = (uint32_t)sizeof(tinyacl_state_t);
            uint32_t wb = (uint32_t)sizeof(tinyacl_workspace_t);
            uint32_t spk = tinyacl_f4_stack_measure_full_8kb();
            resp[0] = VCP_ACK_BYTE;
            resp[1] = VCP_CMD_GET_INFO_EXT;
            memcpy(&resp[2],  &md, 2u);
            memcpy(&resp[4],  &mk, 2u);
            resp[6] = (uint8_t)TINYACL_COV_BITS;
            resp[7] = (uint8_t)TINYACL_PROTO_BITS;
            resp[8] = (uint8_t)TINYACL_USE_CUM_WIGNER;
            resp[9] = (uint8_t)TINYACL_F4_SLOT_SECTORS;
            memcpy(&resp[10], &cpu_hz, 4u);
            memcpy(&resp[14], &sb, 4u);
            memcpy(&resp[18], &wb, 4u);
            memcpy(&resp[22], &spk, 4u);
            (void)uart_write_exact(resp, sizeof(resp));
        } else if (cmd == VCP_CMD_CONSOLIDATE_ONLY) {
            tinyacl_solve_info_t info;
            memset(&info, 0, sizeof(info));
            const uint32_t c0 = tinyacl_dwt_get_cycles();
            int rc = tinyacl_consolidate(st, ws, NULL, NULL, &info);
            const uint32_t dt = tinyacl_dwt_get_cycles() - c0;
            uint8_t resp[23];
            resp[0] = VCP_ACK_BYTE;
            resp[1] = VCP_CMD_CONSOLIDATE_ONLY;
            resp[2] = (uint8_t)(int8_t)rc;
            memcpy(&resp[3],  &info.alpha_oas, 4u);
            memcpy(&resp[7],  &info.alpha_quant, 4u);
            memcpy(&resp[11], &info.alpha_eff, 4u);
            memcpy(&resp[15], &info.chol_retries, 4u);
            memcpy(&resp[19], &dt, 4u);
            (void)uart_write_exact(resp, sizeof(resp));
#if (TINYACL_MAX_D == 192)
        } else if (cmd == VCP_CMD_E2E_STAGE_RAW) {
            uint8_t hdr[3];
            if (uart_read_exact(hdr, 3u, 2000u) != 0) return -11;
            const uint8_t slot_idx = hdr[0];
            uint16_t lbl16 = 0u;
            memcpy(&lbl16, &hdr[1], 2u);
            int8_t *raw_in = (int8_t *)((uint8_t *)ws->L_packed + TINYACL_WS_RAW_IN_OFFSET);
            if (uart_read_exact((uint8_t *)raw_in, TINY_DSCNN_IN_BYTES, 5000u) != 0) return -12;
            if (slot_idx >= VCP_MAX_UPD_CHUNK || st->feat_dim != 192u) {
                uint8_t resp[7] = { VCP_ACK_BYTE, VCP_CMD_E2E_STAGE_RAW, (uint8_t)(int8_t)-12, 0, 0, 0, 0 };
                (void)uart_write_exact(resp, 7u);
                continue;
            }
            const uint32_t c0 = tinyacl_dwt_get_cycles();
            tiny_dscnn_forward_i8(raw_in, (uint8_t *)ws->L_packed, ws->tmp_a);
            const uint32_t dt = tinyacl_dwt_get_cycles() - c0;
            upd_scales[slot_idx] = quantize_feat_to_i8(ws->tmp_a, &upd_feats[(size_t)slot_idx * 192u]);
            upd_labels[slot_idx] = (uint8_t)(lbl16 & 0xFFu);
            uint8_t resp[7];
            resp[0] = VCP_ACK_BYTE;
            resp[1] = VCP_CMD_E2E_STAGE_RAW;
            resp[2] = 0u;
            memcpy(&resp[3], &dt, 4u);
            (void)uart_write_exact(resp, 7u);
        } else if (cmd == VCP_CMD_E2E_FLUSH_BATCH) {
            uint16_t n_chunk = 0u;
            if (uart_read_exact((uint8_t *)&n_chunk, 2u, 2000u) != 0) return -13;
            if (n_chunk == 0u || n_chunk > VCP_MAX_UPD_CHUNK || st->feat_dim != 192u) {
                uint8_t resp[7] = { VCP_ACK_BYTE, VCP_CMD_E2E_FLUSH_BATCH, (uint8_t)(int8_t)-13, 0, 0, 0, 0 };
                (void)uart_write_exact(resp, 7u);
                continue;
            }
            const uint32_t c0 = tinyacl_dwt_get_cycles();
            int rc = tinyacl_update_batch_i8(st, ws, upd_feats, upd_scales, upd_labels, n_chunk);
            const uint32_t dt = tinyacl_dwt_get_cycles() - c0;
            uint8_t resp[7];
            resp[0] = VCP_ACK_BYTE;
            resp[1] = VCP_CMD_E2E_FLUSH_BATCH;
            resp[2] = (uint8_t)(int8_t)rc;
            memcpy(&resp[3], &dt, 4u);
            (void)uart_write_exact(resp, 7u);
        } else if (cmd == VCP_CMD_E2E_PREDICT_RAW) {
            int8_t *raw_in = (int8_t *)((uint8_t *)ws->L_packed + TINYACL_WS_RAW_IN_OFFSET);
            if (uart_read_exact((uint8_t *)raw_in, TINY_DSCNN_IN_BYTES, 5000u) != 0) return -14;
            if (active_w == NULL || st->feat_dim != 192u) {
                uint8_t resp[13] = { VCP_ACK_BYTE, VCP_CMD_E2E_PREDICT_RAW, (uint8_t)(int8_t)-14, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 };
                (void)uart_write_exact(resp, 13u);
                continue;
            }
            const uint32_t c0 = tinyacl_dwt_get_cycles();
            tiny_dscnn_forward_i8(raw_in, (uint8_t *)ws->L_packed, ws->tmp_a);
            const uint32_t c1 = tinyacl_dwt_get_cycles();
            int32_t pred = tinyacl_predict_one(st, active_w, ws->tmp_a, NULL);
            const uint32_t c2 = tinyacl_dwt_get_cycles();
            const uint32_t bb_cyc = c1 - c0;
            const uint32_t hd_cyc = c2 - c1;
            const int16_t pred16 = (int16_t)pred;
            uint8_t resp[13];
            resp[0] = VCP_ACK_BYTE;
            resp[1] = VCP_CMD_E2E_PREDICT_RAW;
            resp[2] = 0u;
            memcpy(&resp[3], &pred16, 2u);
            memcpy(&resp[5], &bb_cyc, 4u);
            memcpy(&resp[9], &hd_cyc, 4u);
            (void)uart_write_exact(resp, 13u);
#endif
        } else if (cmd == VCP_CMD_INIT) {
            uint8_t req[8];
            if (uart_read_exact(req, 8u, 2000u) != 0) return -4;
            uint16_t d_in = 0u, k_in = 0u;
            float cq_in = 2.0f;
            memcpy(&d_in,  &req[0], 2u);
            memcpy(&k_in,  &req[2], 2u);
            memcpy(&cq_in, &req[4], 4u);
            int rc = tinyacl_init(st, d_in, k_in, cq_in);
            active_w = NULL;
            uint8_t resp[3] = { VCP_ACK_BYTE, VCP_CMD_INIT, (uint8_t)(int8_t)rc };
            (void)uart_write_exact(resp, 3u);
        } else if (cmd == VCP_CMD_UPDATE_CHUNK) {
            uint16_t n_chunk = 0u;
            if (uart_read_exact((uint8_t *)&n_chunk, 2u, 2000u) != 0) return -5;
            if (n_chunk == 0u || n_chunk > VCP_MAX_UPD_CHUNK || st->feat_dim == 0u) {
                uint8_t resp[7] = { VCP_ACK_BYTE, VCP_CMD_UPDATE_CHUNK, (uint8_t)(int8_t)-10, 0, 0, 0, 0 };
                (void)uart_write_exact(resp, 7u);
                continue;
            }
            const uint16_t D = st->feat_dim;
            for (uint16_t i = 0u; i < n_chunk; ++i) {
                uint8_t hdr[6];
                uint16_t lbl16 = 0u;
                if (uart_read_exact(hdr, 6u, 2000u) != 0) return -6;
                memcpy(&lbl16, &hdr[0], 2u);
                upd_labels[i] = (uint8_t)(lbl16 & 0xFFu);
                memcpy(&upd_scales[i], &hdr[2], 4u);
                if (uart_read_exact((uint8_t *)&upd_feats[(size_t)i * (size_t)D], D, 2000u) != 0) return -7;
            }
            const uint32_t c0 = tinyacl_dwt_get_cycles();
            int rc = tinyacl_update_batch_i8(st, ws, upd_feats, upd_scales, upd_labels, n_chunk);
            const uint32_t dt = tinyacl_dwt_get_cycles() - c0;
            uint8_t resp[7];
            resp[0] = VCP_ACK_BYTE;
            resp[1] = VCP_CMD_UPDATE_CHUNK;
            resp[2] = (uint8_t)(int8_t)rc;
            memcpy(&resp[3], &dt, 4u);
            (void)uart_write_exact(resp, 7u);
        } else if (cmd == VCP_CMD_COMMIT_FLASH) {
            tinyacl_solve_info_t info;
            memset(&info, 0, sizeof(info));
            uint8_t slot = 0xFFu;
            uint32_t gen = 0u;
            const uint32_t c0 = tinyacl_dwt_get_cycles();
            int rc = tinyacl_flash_consolidate_and_commit(st, ws, flash_hal, &info, &slot, &gen, &active_w);
            const uint32_t dt = tinyacl_dwt_get_cycles() - c0;
            uint8_t resp[20];
            resp[0] = VCP_ACK_BYTE;
            resp[1] = VCP_CMD_COMMIT_FLASH;
            resp[2] = (uint8_t)(int8_t)rc;
            resp[3] = slot;
            memcpy(&resp[4],  &gen, 4u);
            memcpy(&resp[8],  &info.alpha_eff, 4u);
            memcpy(&resp[12], &info.chol_retries, 4u);
            memcpy(&resp[16], &dt, 4u);
            (void)uart_write_exact(resp, 20u);
        } else if (cmd == VCP_CMD_PREDICT_BATCH) {
            uint16_t n_batch = 0u;
            if (uart_read_exact((uint8_t *)&n_batch, 2u, 2000u) != 0) return -8;
            if (n_batch == 0u || n_batch > VCP_MAX_UPD_CHUNK || active_w == NULL || st->feat_dim == 0u) {
                uint8_t resp[7] = { VCP_ACK_BYTE, VCP_CMD_PREDICT_BATCH, (uint8_t)(int8_t)-11, 0, 0, 0, 0 };
                (void)uart_write_exact(resp, 7u);
                continue;
            }
            const uint16_t D = st->feat_dim;
            /* Receive entire batch BEFORE running XIP inference to eliminate polling UART RX overrun */
            for (uint16_t i = 0u; i < n_batch; ++i) {
                if (uart_read_exact((uint8_t *)&upd_scales[i], 4u, 2000u) != 0) return -9;
                if (uart_read_exact((uint8_t *)&upd_feats[(size_t)i * (size_t)D], D, 2000u) != 0) return -10;
            }
            uint32_t pred_cyc = 0u;
            for (uint16_t i = 0u; i < n_batch; ++i) {
                const uint32_t c0 = tinyacl_dwt_get_cycles();
                int32_t p = tinyacl_predict_one_i8(st, active_w, &upd_feats[(size_t)i * (size_t)D], upd_scales[i], NULL);
                pred_cyc += (tinyacl_dwt_get_cycles() - c0);
                pred_out[i] = (int16_t)p;
            }
            uint8_t hdr[7];
            hdr[0] = VCP_ACK_BYTE;
            hdr[1] = VCP_CMD_PREDICT_BATCH;
            hdr[2] = 0u;
            memcpy(&hdr[3], &pred_cyc, 4u);
            (void)uart_write_exact(hdr, 7u);
            (void)uart_write_exact((const uint8_t *)pred_out, (uint32_t)n_batch * 2u);
        } else if (cmd == VCP_CMD_COLD_RECOVER) {
            memset(st, 0, sizeof(*st));
            uint8_t slot = 0xFFu;
            uint32_t gen = 0u;
            active_w = NULL;
            int rc = tinyacl_flash_recover(flash_hal, st, &slot, &gen, &active_w);
            uint8_t resp[8];
            resp[0] = VCP_ACK_BYTE;
            resp[1] = VCP_CMD_COLD_RECOVER;
            resp[2] = (uint8_t)(int8_t)rc;
            resp[3] = slot;
            memcpy(&resp[4], &gen, 4u);
            (void)uart_write_exact(resp, 8u);
        } else if (cmd == VCP_CMD_EXIT) {
            uint8_t resp[3] = { VCP_ACK_BYTE, VCP_CMD_EXIT, 0u };
            (void)uart_write_exact(resp, 3u);
            return 0;
        }
    }
}

#if (TINYACL_MAX_D == 192)
/* Helper: quantize 192-d FP32 L2-norm feature to symmetric INT8 for micro-batch staging */
static float quantize_feat_to_i8(const float *f192, int8_t *q192) {
    float max_a = 1.0e-12f;
    for (uint32_t i = 0u; i < 192u; ++i) {
        float a = fabsf(f192[i]);
        if (a > max_a) max_a = a;
    }
    float sc = max_a / 127.0f;
    float inv = 127.0f / max_a;
    for (uint32_t i = 0u; i < 192u; ++i) {
        float v = f192[i] * inv;
        int iv = (v >= 0.0f) ? (int)(v + 0.5f) : (int)(v - 0.5f);
        if (iv > 127) iv = 127;
        if (iv < -127) iv = -127;
        q192[i] = (int8_t)iv;
    }
    return sc;
}

int tinyacl_f4_run_stage2_e2e_verify(
    uint32_t cpu_hz,
    tinyacl_print_fn print_fn,
    const tinyacl_flash_hal_t *flash_hal
) {
    if (flash_hal == NULL) {
        return -1;
    }

    tinyacl_state_t *st = tinyacl_bench_get_state();
    tinyacl_workspace_t *ws = tinyacl_bench_get_workspace();
    tinyacl_dwt_init();

    /* Recover active Flash-XIP W from latest committed slot */
    uint8_t act_slot = 0u;
    uint32_t act_gen = 0u;
    const float *active_w = NULL;
    if (tinyacl_flash_recover(flash_hal, st, &act_slot, &act_gen, &active_w) != 0 || active_w == NULL) {
        p3_log(print_fn, "[Stage2 E2E] ERROR: no committed Flash slot for XIP!\r\n");
        return -2;
    }

    p3_log(print_fn, "\r\n================ [Stage 2 Gate G7b: True End-to-End Tiny-DSCNN INT8 + TinyACL] ================\r\n");
    p3_log(print_fn, "Backbone: Tiny-DSCNN INT8 (86.95 KB Flash, 13 BN-folded layers, 32x32x3 raw input)\r\n");
    p3_log(print_fn, "Arena Overlay: CNN Arena = %lu B (30.00 KB) overlaid inside ws->L_packed (%lu B) -> +0 B extra .bss!\r\n",
           (unsigned long)TINY_DSCNN_ARENA_BYTES, (unsigned long)sizeof(ws->L_packed));

    /* Stage raw 3,072 B input in disjoint ws->L_packed tail (bytes 32768..35839 -> 0 B stack, 0 B .bss) */
    int8_t *raw_in = (int8_t *)((uint8_t *)ws->L_packed + TINYACL_WS_RAW_IN_OFFSET);
    float feat[192];

    int all_ok = 1;
    uint32_t bb_cyc = 0u;
    for (uint32_t s = 0u; s < TINY_DSCNN_NUM_GOLDEN; ++s) {
        memcpy(raw_in, &TINY_DSCNN_GOLDEN_INPUT_HWC[s * TINY_DSCNN_IN_BYTES], TINY_DSCNN_IN_BYTES);
        const uint32_t c0 = tinyacl_dwt_get_cycles();
        tiny_dscnn_forward_i8(raw_in, (uint8_t *)ws->L_packed, feat);
        bb_cyc = tinyacl_dwt_get_cycles() - c0;

        float max_err = 0.0f;
        float dot = 0.0f;
        for (uint32_t i = 0u; i < 192u; ++i) {
            float g = TINY_DSCNN_GOLDEN_FEAT_L2[s * 192u + i];
            float e = fabsf(feat[i] - g);
            if (e > max_err) max_err = e;
            dot += feat[i] * g;
        }
        p3_log(print_fn, "  [G7b Sample %lu (KWS lbl=%u)] max_abs_feat_err=%.3e | cos_sim=%.7f | bb_time=%.2f ms\r\n",
               (unsigned long)s, (unsigned)TINY_DSCNN_GOLDEN_LABELS[s],
               (double)max_err, (double)dot, p3_cyc_to_ms(bb_cyc, cpu_hz));
        if (max_err > 1.0e-4f || dot < 0.99999f) {
            all_ok = 0;
        }
    }

    /* End-to-End Inference Timing: Raw 32x32x3 -> Tiny-DSCNN INT8 -> 100-class Flash-XIP Predict */
    const uint32_t cp0 = tinyacl_dwt_get_cycles();
    tiny_dscnn_forward_i8(raw_in, (uint8_t *)ws->L_packed, feat);
    int32_t pred = tinyacl_predict_one(st, active_w, feat, NULL);
    const uint32_t e2e_pred_cyc = tinyacl_dwt_get_cycles() - cp0;

    /* End-to-End Single-Sample Update Timing: Raw 32x32x3 -> Tiny-DSCNN INT8 -> Welford Update */
    const uint32_t cu0 = tinyacl_dwt_get_cycles();
    tiny_dscnn_forward_i8(raw_in, (uint8_t *)ws->L_packed, feat);
    (void)tinyacl_update_sample(st, ws, feat, TINY_DSCNN_GOLDEN_LABELS[1]);
    const uint32_t e2e_upd_cyc = tinyacl_dwt_get_cycles() - cu0;

    /* Gate R56-C1 Hygiene: restore clean committed Flash snapshot so G7b has ZERO state side effects */
    (void)tinyacl_flash_recover(flash_hal, st, &act_slot, &act_gen, &active_w);

    p3_log(print_fn, "[Stage2 DWT] backbone_i8 = %.2f ms | e2e_predict_xip = %.2f ms (pred=%ld) | e2e_sample_update = %.2f ms\r\n",
           p3_cyc_to_ms(bb_cyc, cpu_hz),
           p3_cyc_to_ms(e2e_pred_cyc, cpu_hz), (long)pred,
           p3_cyc_to_ms(e2e_upd_cyc, cpu_hz));
    p3_log(print_fn, "[Stage2 Hygiene] Restored committed Slot %c Gen %lu (zero G7b state side effects)\r\n",
           (act_slot == 0u) ? 'A' : 'B', (unsigned long)act_gen);
    p3_log(print_fn, "================ [Stage 2 Gate G7b Result: %s] ================\r\n",
           all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : -3;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static uint32_t e2e_run_w4_sample_update(
    tinyacl_state_t *st,
    tinyacl_workspace_t *ws,
    uint32_t n_iters
) {
    int8_t *raw_in = (int8_t *)((uint8_t *)ws->L_packed + TINYACL_WS_RAW_IN_OFFSET);
    float feat[192];
    const uint32_t c0 = tinyacl_dwt_get_cycles();
    for (uint32_t r = 0u; r < n_iters; ++r) {
        uint32_t idx = r & 1u;
        memcpy(raw_in, &TINY_DSCNN_GOLDEN_INPUT_HWC[idx * TINY_DSCNN_IN_BYTES], TINY_DSCNN_IN_BYTES);
        tiny_dscnn_forward_i8(raw_in, (uint8_t *)ws->L_packed, feat);
        (void)tinyacl_update_sample(st, ws, feat, TINY_DSCNN_GOLDEN_LABELS[idx]);
    }
    return tinyacl_dwt_get_cycles() - c0;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static uint32_t e2e_run_w5_microbench_48fwd(
    tinyacl_state_t *st,
    tinyacl_workspace_t *ws,
    const tinyacl_flash_hal_t *flash_hal
) {
    int8_t *raw_in = (int8_t *)((uint8_t *)ws->L_packed + TINYACL_WS_RAW_IN_OFFSET);
    int8_t  mb_feats[8 * 192]; /* 1,536 B transient frame (keeps helper < 1,700 B, total 8KB stack < 2.5 KB) */
    float   mb_scales[8];
    uint8_t mb_labels[8];
    const uint32_t c0 = tinyacl_dwt_get_cycles();
    for (uint32_t b = 0u; b < 6u; ++b) {
        for (uint32_t i = 0u; i < 8u; ++i) {
            uint32_t idx = (b * 8u + i) & 1u;
            memcpy(raw_in, &TINY_DSCNN_GOLDEN_INPUT_HWC[idx * TINY_DSCNN_IN_BYTES], TINY_DSCNN_IN_BYTES);
            tiny_dscnn_forward_i8(raw_in, (uint8_t *)ws->L_packed, ws->tmp_a);
            mb_scales[i] = quantize_feat_to_i8(ws->tmp_a, &mb_feats[i * 192u]);
            mb_labels[i] = (uint8_t)TINY_DSCNN_GOLDEN_LABELS[idx];
        }
        (void)tinyacl_update_batch_i8(st, ws, mb_feats, mb_scales, mb_labels, 8u);
    }
    uint8_t sl = 0u;
    uint32_t gn = 0u;
    const float *wp = NULL;
    (void)tinyacl_flash_consolidate_and_commit(st, ws, flash_hal, NULL, &sl, &gn, &wp);
    return tinyacl_dwt_get_cycles() - c0;
}

int tinyacl_f4_run_stage2_e2e_energy(
    uint32_t cpu_hz,
    tinyacl_print_fn print_fn,
    tinyacl_gpio_trigger_fn gpio_trigger_fn,
    const tinyacl_flash_hal_t *flash_hal,
    tinyacl_flash_f4_ctx_t *flash_ctx
) {
    if (flash_hal == NULL) {
        return -1;
    }

    tinyacl_state_t *st = tinyacl_bench_get_state();
    tinyacl_workspace_t *ws = tinyacl_bench_get_workspace();
    tinyacl_dwt_init();
    tinyacl_f4_stack_paint_full_8kb();

    /* Recover valid state + Flash-XIP W */
    uint8_t act_slot = 0u;
    uint32_t act_gen = 0u;
    const float *active_w = NULL;
    if (tinyacl_flash_recover(flash_hal, st, &act_slot, &act_gen, &active_w) != 0 || active_w == NULL) {
        return -2;
    }

    int8_t *raw_in = (int8_t *)((uint8_t *)ws->L_packed + TINYACL_WS_RAW_IN_OFFSET);

    p3_log(print_fn, "\r\n================ [Stage 2 E7-E2E: 5-Window End-to-End INA219 Suite (F412ZG @ %lu MHz)] ================\r\n",
           (unsigned long)(cpu_hz / 1000000u));
    p3_log(print_fn, "Trigger GPIO: PD14 (D10, ALL LEDs OFF) | Backbone=Tiny-DSCNN INT8 (30 KB Arena Overlay) | Head=Q%d/Q%d XIP (CUM=%d)\r\n",
           (int)TINYACL_COV_BITS, (int)TINYACL_PROTO_BITS, (int)TINYACL_USE_CUM_WIGNER);

    p3_quiet_gap(gpio_trigger_fn, 2000u);

    /* W1: IDLE_WFI (3,000 ms Sleep Baseline) */
    p3_log(print_fn, "[E2E_W1_START] IDLE_WFI (3000 ms)\r\n");
    if (gpio_trigger_fn != NULL) gpio_trigger_fn(1);
    {
        const uint32_t t0 = HAL_GetTick();
        const uint32_t c0 = tinyacl_dwt_get_cycles();
        while ((HAL_GetTick() - t0) < 3000u) { __WFI(); }
        const uint32_t dt = tinyacl_dwt_get_cycles() - c0;
        if (gpio_trigger_fn != NULL) gpio_trigger_fn(0);
        p3_log(print_fn, "[E2E_W1_END]   IDLE_WFI | dur=%.2f ms\r\n", p3_cyc_to_ms(dt, cpu_hz));
    }
    p3_quiet_gap(gpio_trigger_fn, 2000u);

    /* W2: BACKBONE_ONLY (N=30 raw 32x32x3 Tiny-DSCNN INT8 inferences) */
    {
        const uint32_t N = 30u;
        volatile float sink = 0.0f;
        p3_log(print_fn, "[E2E_W2_START] BACKBONE_ONLY (N=%lu raw 32x32x3 inferences)\r\n", (unsigned long)N);
        if (gpio_trigger_fn != NULL) gpio_trigger_fn(1);
        const uint32_t c0 = tinyacl_dwt_get_cycles();
        for (uint32_t r = 0u; r < N; ++r) {
            memcpy(raw_in, &TINY_DSCNN_GOLDEN_INPUT_HWC[(r & 1u) * TINY_DSCNN_IN_BYTES], TINY_DSCNN_IN_BYTES);
            tiny_dscnn_forward_i8(raw_in, (uint8_t *)ws->L_packed, ws->tmp_a);
            sink += ws->tmp_a[0];
        }
        const uint32_t dt = tinyacl_dwt_get_cycles() - c0;
        if (gpio_trigger_fn != NULL) gpio_trigger_fn(0);
        const double ms = p3_cyc_to_ms(dt, cpu_hz);
        p3_log(print_fn, "[E2E_W2_END]   BACKBONE_ONLY | N=%lu | dur=%.2f ms | avg=%.2f ms/infer (sink=%.2f)\r\n",
               (unsigned long)N, ms, ms / (double)N, (double)sink);
    }
    p3_quiet_gap(gpio_trigger_fn, 2000u);

    /* W3: E2E_PREDICT (N=30 full Tiny-DSCNN INT8 + 100-class Flash-XIP head) */
    {
        const uint32_t N = 30u;
        volatile int32_t sink = 0;
        p3_log(print_fn, "[E2E_W3_START] E2E_PREDICT (N=%lu backbone + 100-cls Flash-XIP)\r\n", (unsigned long)N);
        if (gpio_trigger_fn != NULL) gpio_trigger_fn(1);
        const uint32_t c0 = tinyacl_dwt_get_cycles();
        for (uint32_t r = 0u; r < N; ++r) {
            memcpy(raw_in, &TINY_DSCNN_GOLDEN_INPUT_HWC[(r & 1u) * TINY_DSCNN_IN_BYTES], TINY_DSCNN_IN_BYTES);
            tiny_dscnn_forward_i8(raw_in, (uint8_t *)ws->L_packed, ws->tmp_a);
            sink ^= tinyacl_predict_one(st, active_w, ws->tmp_a, NULL);
        }
        const uint32_t dt = tinyacl_dwt_get_cycles() - c0;
        if (gpio_trigger_fn != NULL) gpio_trigger_fn(0);
        const double ms = p3_cyc_to_ms(dt, cpu_hz);
        p3_log(print_fn, "[E2E_W3_END]   E2E_PREDICT | N=%lu | dur=%.2f ms | avg=%.2f ms/pred (sink=%ld)\r\n",
               (unsigned long)N, ms, ms / (double)N, (long)sink);
    }
    p3_quiet_gap(gpio_trigger_fn, 2000u);

    /* W4: E2E_SAMPLE_UPDATE (N=20 full Tiny-DSCNN INT8 + tinyacl_update_sample) */
    {
        const uint32_t N = 20u;
        p3_log(print_fn, "[E2E_W4_START] E2E_SAMPLE_UPDATE (N=%lu backbone + sample_update)\r\n", (unsigned long)N);
        if (gpio_trigger_fn != NULL) gpio_trigger_fn(1);
        const uint32_t dt = e2e_run_w4_sample_update(st, ws, N);
        if (gpio_trigger_fn != NULL) gpio_trigger_fn(0);
        const double ms = p3_cyc_to_ms(dt, cpu_hz);
        p3_log(print_fn, "[E2E_W4_END]   E2E_SAMPLE_UPDATE | N=%lu | dur=%.2f ms | avg=%.2f ms/sample\r\n",
               (unsigned long)N, ms, ms / (double)N);
    }
    p3_quiet_gap(gpio_trigger_fn, 2000u);

    /* W5: E2E_MICROBENCH_48FWD (48x backbone forward + 6x batch_i8(8) + consolidate + A/B Flash commit) */
    {
        if (flash_ctx != NULL) {
            tinyacl_flash_f4_reset_stats(flash_ctx);
        }
        p3_log(print_fn, "[E2E_W5_START] E2E_MICROBENCH_48FWD (48x backbone + 6x batch_i8(8) -> A/B Flash commit)\r\n");
        if (gpio_trigger_fn != NULL) gpio_trigger_fn(1);
        const uint32_t dt = e2e_run_w5_microbench_48fwd(st, ws, flash_hal);
        if (gpio_trigger_fn != NULL) gpio_trigger_fn(0);
        const double ms = p3_cyc_to_ms(dt, cpu_hz);
        p3_log(print_fn, "[E2E_W5_END]   E2E_MICROBENCH_48FWD | dur=%.2f ms (48x fwd + 6x batch_i8(8) + A/B Flash commit)\r\n",
               ms);
        if (flash_ctx != NULL) {
            p3_log(print_fn, "[E2E_W5_FLASH] erase=%.2f ms | prog=%.2f ms | err=0x%08lX\r\n",
                   p3_cyc_to_ms(flash_ctx->total_erase_cycles, cpu_hz),
                   p3_cyc_to_ms(flash_ctx->total_program_cycles, cpu_hz),
                   (unsigned long)flash_ctx->last_hal_error);
        }
    }
    p3_quiet_gap(gpio_trigger_fn, 1000u);
    const uint32_t spk = tinyacl_f4_stack_measure_full_8kb();
    p3_log(print_fn, "[E2E_STACK_8KB] Full 8KB stack peak = %lu B / 8192 B (margin = %lu B)\r\n",
           (unsigned long)spk, (unsigned long)(8192u - spk));
    p3_log(print_fn, "================ [Stage 2 E7-E2E Energy Suite Complete] ================\r\n");
    return 0;
}
#endif /* TINYACL_MAX_D == 192 */
