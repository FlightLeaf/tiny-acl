/*
 * TinyACL v3.0 — STM32F412ZG Real Dual-Sector A/B Ping-Pong NOR Flash HAL
 *
 * Target: STM32F412ZGT6 (DS11139 / RM0402 Table 5):
 *   1 MB single-bank internal Flash, 12 sectors:
 *     Sectors  0..7  (0x08000000 - 0x0807FFFF, 512 KB): Firmware + Golden + Stage 2 Tiny-DSCNN
 *     Sectors  8..9  (0x08080000 - 0x080BFFFF, 256 KB): Slot 0 (Bank A)
 *     Sectors 10..11 (0x080C0000 - 0x080FFFFF, 256 KB): Slot 1 (Bank B)
 *
 *   32-bit word programming (FLASH_TYPEPROGRAM_WORD, FLASH_VOLTAGE_RANGE_3 at 3.3 V).
 *   For D=179 Q15/Q7 (122,976 B < 128 KB) and D=192 Q7/Q7 (115,792 B < 128 KB), only
 *   1 x 128 KB sector per slot is erased (Sector 8 / Sector 10). For D=192 Q15/Q7
 *   (134,320 B) and D=192 Q15/Q15 (153,520 B), 2 x 128 KB sectors per slot are erased.
 *   Flushes STM32F4 Flash ART Data Cache after every erase/program for coherent XIP reads.
 */
#ifndef TINYACL_FLASH_F4_H
#define TINYACL_FLASH_F4_H

#include <stdint.h>
#include "tinyacl_v3.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TINYACL_F4_SECTOR_BYTES   (131072u) /* 128 KB per high sector (Sectors 5..11) */
#define TINYACL_F4_SLOT_A_SECTOR  (8u)      /* FLASH_SECTOR_8  (0x08080000) */
#define TINYACL_F4_SLOT_B_SECTOR  (10u)     /* FLASH_SECTOR_10 (0x080C0000) */
#define TINYACL_F4_SLOT_A_ADDR    (0x08080000UL)
#define TINYACL_F4_SLOT_B_ADDR    (0x080C0000UL)

/* Compact 1-sector erase (128 KB) for D=179 Q15/Q7 (122,976 B) and D=192 Q7/Q7 (115,792 B);
 * 2 sectors (256 KB) for D=192 Q15/Q7 (134,320 B) and D=192 Q15/Q15 (153,520 B). */
#if ((TINYACL_MAX_D <= 179u) && (TINYACL_PROTO_BITS == 7)) || ((TINYACL_COV_BITS == 7) && (TINYACL_PROTO_BITS == 7))
#define TINYACL_F4_SLOT_SECTORS   (1u)
#else
#define TINYACL_F4_SLOT_SECTORS   (2u)
#endif

#define TINYACL_F4_SLOT_BYTES     (TINYACL_F4_SLOT_SECTORS * TINYACL_F4_SECTOR_BYTES)

typedef struct {
    uint32_t erase_count[2];
    uint32_t program_bytes[2];
    uint32_t last_erase_cycles;
    uint32_t last_program_cycles;
    uint64_t total_erase_cycles;
    uint64_t total_program_cycles;
    uint32_t last_hal_error;
    uint32_t last_sector_error;
} tinyacl_flash_f4_ctx_t;

/* Initialize STM32F412 internal Flash A/B HAL descriptor (zero SRAM buffer allocated). */
void tinyacl_flash_f4_init(tinyacl_flash_f4_ctx_t *ctx, tinyacl_flash_hal_t *hal_out);

/* Reset cycle / byte telemetry counters (leaves Flash contents intact). */
void tinyacl_flash_f4_reset_stats(tinyacl_flash_f4_ctx_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* TINYACL_FLASH_F4_H */
