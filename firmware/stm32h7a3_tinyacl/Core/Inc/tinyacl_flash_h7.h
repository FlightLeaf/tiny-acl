/*
 * TinyACL v3.0 — STM32H7A3 Real Dual-Sector A/B Ping-Pong NOR Flash HAL (Bank 2)
 *
 * Uses STM32H7A3ZIT6Q internal Flash Bank 2 (0x08100000 - 0x081FFFFF, 8 KB/sector,
 * 128-bit = 16 B flashword program granularity) with true Bank-1/Bank-2 Read-While-Write
 * and Cortex-M7 D-Cache invalidation for coherent XIP classifier inference.
 *
 *   Slot 0 (Bank A): 0x08180000 (Bank 2, Sectors 64..87  = 192 KB)
 *   Slot 1 (Bank B): 0x081C0000 (Bank 2, Sectors 96..119 = 192 KB)
 */
#ifndef TINYACL_FLASH_H7_H
#define TINYACL_FLASH_H7_H

#include <stdint.h>
#include "tinyacl_v3.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TINYACL_H7_SLOT_A_SECTOR  (64u)
#define TINYACL_H7_SLOT_B_SECTOR  (96u)
#define TINYACL_H7_SLOT_SECTORS   (24u)
#define TINYACL_H7_SECTOR_BYTES   (8192u)
#define TINYACL_H7_SLOT_BYTES     (TINYACL_H7_SLOT_SECTORS * TINYACL_H7_SECTOR_BYTES) /* 192 KB */
#define TINYACL_H7_SLOT_A_ADDR    (0x08180000UL)
#define TINYACL_H7_SLOT_B_ADDR    (0x081C0000UL)

typedef struct {
    uint32_t erase_count[2];
    uint32_t program_bytes[2];
    uint32_t last_erase_cycles;
    uint32_t last_program_cycles;
    uint64_t total_erase_cycles;
    uint64_t total_program_cycles;
    uint32_t last_hal_error;
    uint32_t last_sector_error;
} tinyacl_flash_h7_ctx_t;

/* Initialize STM32H7A3 Bank-2 Flash HAL descriptor (zero SRAM buffer allocated). */
void tinyacl_flash_h7_init(tinyacl_flash_h7_ctx_t *ctx, tinyacl_flash_hal_t *hal_out);

/* Reset cycle / byte telemetry counters (leaves Flash contents intact). */
void tinyacl_flash_h7_reset_stats(tinyacl_flash_h7_ctx_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* TINYACL_FLASH_H7_H */
