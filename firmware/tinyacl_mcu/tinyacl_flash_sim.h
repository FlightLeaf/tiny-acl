/*
 * TinyACL v3.0 — Strict NOR Flash Hardware Simulator (Host Gate G4 / Unit Tests)
 * Enforces real NOR Flash physics:
 *   - Erased bytes are 0xFF.
 *   - Programming can only transition bits 1 -> 0 (fails if writing 0 -> 1 without erase!).
 *   - Enforces 16-byte STM32H7A3 flash-word alignment.
 *   - Supports fault injection (simulated mid-write power loss / bit flip) to prove A/B rollback.
 */

#ifndef TINYACL_FLASH_SIM_H
#define TINYACL_FLASH_SIM_H

#include "tinyacl_v3.h"

#ifdef __cplusplus
extern "C" {
#endif

#define TINYACL_SIM_SLOT_BYTES (256u * 1024u) /* 256 KB per A/B Ping-Pong slot */

typedef struct {
    uint8_t  slots[2][TINYACL_SIM_SLOT_BYTES];
    uint32_t erase_count[2];
    uint32_t program_bytes[2];
} tinyacl_flash_sim_t;

void tinyacl_flash_sim_init(tinyacl_flash_sim_t *sim, tinyacl_flash_hal_t *hal_out);

/* Fault injection: corrupt a byte inside `slot_id` (simulating torn write / power loss). */
void tinyacl_flash_sim_corrupt_byte(tinyacl_flash_sim_t *sim, uint8_t slot_id, uint32_t offset);

#ifdef __cplusplus
}
#endif

#endif /* TINYACL_FLASH_SIM_H */
