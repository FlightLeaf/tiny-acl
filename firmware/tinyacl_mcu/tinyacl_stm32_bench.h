/*
 * TinyACL v3.0 — STM32 Cortex-M4F / Cortex-M7 Bare-Metal Benchmark Suite (E5–E8)
 *
 * Drop-in compatible with:
 *   - Primary <=256 KB MCU:  ST NUCLEO-F412ZG (STM32F412ZG, Cortex-M4F @ 100 MHz, 256 KB SRAM1)
 *   - Cross-core Control:    ST NUCLEO-H7A3ZI-Q (STM32H7A3ZIT6Q, Cortex-M7 @ 280 MHz, SMPS)
 *   - Host C99 Simulation:   compile with -DTINYACL_HOST_SIM for PC self-test
 *
 * Zero dynamic allocation (no malloc). Uses direct ARMv7E-M CoreDebug/DWT registers
 * (including Cortex-M7 DWT->LAR unlock key 0xC5ACCE55) so it needs zero CMSIS header coupling.
 */

#ifndef TINYACL_STM32_BENCH_H
#define TINYACL_STM32_BENCH_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Optional user callbacks (pass NULL to use defaults / no-op) */
typedef void (*tinyacl_print_fn)(const char *str);
typedef void (*tinyacl_gpio_trigger_fn)(int level); /* 1 = active window high, 0 = low */

typedef struct {
    uint32_t state_bytes;
    uint32_t workspace_bytes;
    uint32_t sample_update_cycles;
    uint32_t batch_update_cycles;
    uint32_t consolidate_cycles;
    uint32_t predict_one_cycles;
    uint32_t chol_retries;
    float    max_rel_logit_err;
    uint32_t top1_match;
    uint32_t top1_total;
    int      crc_ok;
    int      gate_pass;
} tinyacl_bench_result_t;

/* Initialize and enable Cortex-M DWT->CYCCNT cycle counter (safe on both M4F and M7). */
void tinyacl_dwt_init(void);

/* Read current 32-bit cycle counter (or host monotonic clock ticks under TINYACL_HOST_SIM). */
uint32_t tinyacl_dwt_get_cycles(void);

/* Execute full E5 (SRAM) + E6 (DWT cycles) + E7 (optional INA219 window trigger) +
 * E8 (Bit-Exact golden + CRC32 Ping-Pong check) suite on board or host.
 *
 * Parameters:
 *   cpu_hz           : SystemCoreClock in Hz (e.g. 100000000u for F412ZG, 280000000u for H7A3)
 *   print_fn         : UART/printf line output callback (if NULL, uses printf under host sim)
 *   gpio_trigger_fn  : Optional GPIO toggle around active energy window (pass NULL if unused)
 *   energy_repeats   : Number of back-to-back updates for INA219 active window (0 to skip, 500-1000 for E7)
 *   result_out       : Optional struct to capture machine-readable results
 *
 * Returns 0 on Gate PASS, non-zero on failure.
 */
int tinyacl_run_stm32_benchmark(
    uint32_t cpu_hz,
    tinyacl_print_fn print_fn,
    tinyacl_gpio_trigger_fn gpio_trigger_fn,
    uint32_t energy_repeats,
    tinyacl_bench_result_t *result_out
);

#ifdef __cplusplus
}
#endif

#endif /* TINYACL_STM32_BENCH_H */
