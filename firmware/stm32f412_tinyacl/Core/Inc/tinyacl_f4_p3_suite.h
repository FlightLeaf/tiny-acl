/*
 * TinyACL v3.0 — STM32F412ZG Phase P3 Energy Suite (INA219 External Trigger)
 *                & Zero-Flash-Bloat VCP Real-Feature Streaming E8-Val Server
 */
#ifndef TINYACL_F4_P3_SUITE_H
#define TINYACL_F4_P3_SUITE_H

#include <stdint.h>
#include "tinyacl_stm32_bench.h"
#include "tinyacl_flash_f4.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Full 8 KB linker-stack 0xA5 watermark audit (Gate R56-C3):
 * Call paint() once early in main(), then measure() after any stage to read
 * the true full-system stack high-water mark (including HAL/UART/printf/ISR).
 */
void     tinyacl_f4_stack_paint_full_8kb(void);
uint32_t tinyacl_f4_stack_measure_full_8kb(void);

/* Run 7-window INA219 hardware-triggered energy suite:
 *   W1: IDLE_WFI (3 s Sleep baseline)
 *   W2: IDLE_SPIN (3 s Active-NOP baseline)
 *   W3: SAMPLE_UPDATE (N=500)
 *   W4: BATCH_UPDATE_48 (N=50 batches = 2,400 samples)
 *   W5: CONSOLIDATE_COMPUTE (N=20 pure solves)
 *   W6: PREDICT_HEAD_XIP (N=2,000 Flash-XIP 100-class head predictions)
 *   W7: FLASH_AB_COMMIT (N=4 full A/B erase+consolidate+program+CRC32 commits)
 *
 * Each window pulls gpio_trigger_fn(1) HIGH for the exact active duration and
 * returns to 0 (LOW) with a 2,000 ms quiet gap before the next window.
 */
int tinyacl_f4_run_e7_energy_suite(
    uint32_t cpu_hz,
    tinyacl_print_fn print_fn,
    tinyacl_gpio_trigger_fn gpio_trigger_fn,
    const tinyacl_flash_hal_t *flash_hal,
    tinyacl_flash_f4_ctx_t *flash_ctx
);

/* Run binary VCP streaming E8-Val server over USART3 (0 B Flash feature bloat).
 * Returns 0 on clean EXIT command (0xFF), negative on UART error.
 */
int tinyacl_f4_run_vcp_stream_server(
    uint32_t cpu_hz,
    const tinyacl_flash_hal_t *flash_hal
);

#if (TINYACL_MAX_D == 192)
/* Stage 2 Gate G7b: True End-to-End on-board Tiny-DSCNN INT8 (30.00 KB Arena overlaid in
 * s_workspace.L_packed -> 0 B extra SRAM!) + TinyACL v3.0 verification & DWT timing. */
int tinyacl_f4_run_stage2_e2e_verify(
    uint32_t cpu_hz,
    tinyacl_print_fn print_fn,
    const tinyacl_flash_hal_t *flash_hal
);

/* Stage 2 E7-E2E: 5-Window INA219 End-to-End Energy Suite (Trigger=PD14/D10, ALL LEDs OFF):
 *   W1: IDLE_WFI (3 s Sleep baseline)
 *   W2: BACKBONE_ONLY (N=30 raw 32x32x3 Tiny-DSCNN INT8 inferences)
 *   W3: E2E_PREDICT (N=30 Tiny-DSCNN INT8 + 100-class Flash-XIP head)
 *   W4: E2E_SAMPLE_UPDATE (N=20 Tiny-DSCNN INT8 + tinyacl_update_sample)
 *   W5: E2E_ENROLL_48 (1 complete new-keyword enrollment: 48x backbone + 3x batch_i8(16) + A/B Flash commit)
 */
int tinyacl_f4_run_stage2_e2e_energy(
    uint32_t cpu_hz,
    tinyacl_print_fn print_fn,
    tinyacl_gpio_trigger_fn gpio_trigger_fn,
    const tinyacl_flash_hal_t *flash_hal,
    tinyacl_flash_f4_ctx_t *flash_ctx
);
#endif

#ifdef __cplusplus
}
#endif

#endif /* TINYACL_F4_P3_SUITE_H */
