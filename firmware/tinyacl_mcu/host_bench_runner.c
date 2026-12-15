/*
 * Standalone Host Simulator Runner for STM32 Benchmark Suite (NO_W_RAM XIP + E8-Val).
 * Compiled by `make test_bench_nowram` and `make test_e8_val` (100% offline reproducible).
 */
#include <stdio.h>
#include "tinyacl_flash_sim.h"
#include "tinyacl_stm32_bench.h"

int main(void) {
    tinyacl_flash_sim_t sim;
    tinyacl_flash_hal_t hal;
    tinyacl_flash_sim_init(&sim, &hal);

    tinyacl_bench_result_t bres;
    int rc1 = tinyacl_run_stm32_benchmark(100000000u, NULL, NULL, &hal, 0u, &bres);

    int rc2 = 0;
#ifdef TINYACL_ENABLE_E8_REAL_STREAM
    tinyacl_e8_result_t eres;
    rc2 = tinyacl_run_e8_real_stream(100000000u, NULL, &hal, &eres);
#endif

    printf("Host Flash Sim Totals: erases=[A:%lu, B:%lu] | programmed=[A:%lu B, B:%lu B]\n",
           (unsigned long)sim.erase_count[0], (unsigned long)sim.erase_count[1],
           (unsigned long)sim.program_bytes[0], (unsigned long)sim.program_bytes[1]);
    return (rc1 == 0 && rc2 == 0) ? 0 : 1;
}
