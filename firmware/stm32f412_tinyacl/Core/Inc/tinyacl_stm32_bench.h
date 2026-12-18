/*
 * TinyACL v3.0 — STM32 Cortex-M4F / Cortex-M7 Bare-Metal Benchmark Suite (E5–E8)
 *
 * Phase P2 Upgrades:
 *   - Real Dual-Sector A/B Ping-Pong NOR Flash commit + cold-boot recovery + XIP W inference!
 *   - ZERO fallback to golden W under `-DTINYACL_BENCH_NO_W_RAM` (requires real Flash HAL).
 *   - Built-in 0xA5A5A5A5 stack-painting peak call-stack watermark measurement (bytes).
 *   - Supports both Q15/Q7 (`TINYACL_PROTO_BITS=7`) and Q15/Q15 (`TINYACL_PROTO_BITS=15`).
 */

#ifndef TINYACL_STM32_BENCH_H
#define TINYACL_STM32_BENCH_H

#include <stdint.h>
#include "tinyacl_v3.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef void (*tinyacl_print_fn)(const char *str);
typedef void (*tinyacl_gpio_trigger_fn)(int level); /* 1 = active window high, 0 = low */

typedef struct {
    uint32_t state_bytes;
    uint32_t workspace_bytes;
    uint32_t peak_stack_bytes;
    uint32_t sample_update_cycles;
    uint32_t batch_update_cycles;
    uint32_t consolidate_cycles;      /* Pure compute + Flash stream (or RAM emit) */
    uint32_t flash_commit_cycles;     /* Full A/B erase + consolidate + program + verify */
    uint32_t predict_head_cycles;     /* 100-class head-only inference (excludes backbone) */
    uint32_t chol_retries;
    float    max_rel_logit_err;
    uint32_t top1_match;
    uint32_t top1_total;
    int      flash_xip_ok;
    int      flash_pingpong_ok;
    int      gate_pass;
} tinyacl_bench_result_t;

void tinyacl_dwt_init(void);
uint32_t tinyacl_dwt_get_cycles(void);

/* Accessors to the single static state & workspace buffers (0 B extra SRAM) */
tinyacl_state_t *tinyacl_bench_get_state(void);
tinyacl_workspace_t *tinyacl_bench_get_workspace(void);

/* Execute E5 (SRAM + Stack Watermark) + E6 (DWT cycles) + Real Dual-Sector Flash A/B XIP +
 * E7 (INA219 active window trigger) + Gate G7a (Bit-Exact synthetic verification).
 *
 * Note: Under `-DTINYACL_BENCH_NO_W_RAM`, `flash_hal` MUST be non-NULL (uses real NOR Flash
 * XIP pointer for `predict_head` — NEVER falls back to golden W!).
 */
int tinyacl_run_stm32_benchmark(
    uint32_t cpu_hz,
    tinyacl_print_fn print_fn,
    tinyacl_gpio_trigger_fn gpio_trigger_fn,
    const tinyacl_flash_hal_t *flash_hal,
    uint32_t energy_repeats,
    tinyacl_bench_result_t *result_out
);

#ifdef TINYACL_ENABLE_E8_REAL_STREAM
typedef struct {
    float    task_acc_mcu[10];
    float    task_acc_pt[10];
    float    aia_mcu;
    float    aia_pt;
    float    last_acc_mcu;
    float    last_acc_pt;
    float    cold_boot_last_acc;
    uint32_t total_chol_retries;
    uint32_t total_update_cycles;
    uint32_t total_commit_cycles;
    uint32_t total_eval_cycles;
    int      flash_pingpong_ok;
    int      cold_boot_ok;
    int      gate_pass;
} tinyacl_e8_result_t;

/* Execute E8-Full (R-P2-4): Real 10-task CIFAR-100 continual learning stream using
 * frozen INT8 MobileNetV2-Tiny features in Flash .rodata + 10 real Dual-Sector A/B
 * NOR Flash commits + XIP inference + cold-boot state/W recovery verification. */
int tinyacl_run_e8_real_stream(
    uint32_t cpu_hz,
    tinyacl_print_fn print_fn,
    const tinyacl_flash_hal_t *flash_hal,
    tinyacl_e8_result_t *result_out
);
#endif

#ifdef __cplusplus
}
#endif

#endif /* TINYACL_STM32_BENCH_H */
