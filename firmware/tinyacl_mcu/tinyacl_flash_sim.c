/*
 * TinyACL v3.0 — Strict NOR Flash Hardware Simulator Implementation
 */

#include "tinyacl_flash_sim.h"

#include <string.h>

static int sim_erase_slot(uint8_t slot_id, void *ctx) {
    tinyacl_flash_sim_t *sim = (tinyacl_flash_sim_t *)ctx;
    if (sim == NULL || slot_id > 1u) {
        return -1;
    }
    memset(sim->slots[slot_id], 0xFF, TINYACL_SIM_SLOT_BYTES);
    sim->erase_count[slot_id]++;
    return 0;
}

static int sim_program(uint8_t slot_id, uint32_t offset, const void *data, uint32_t len, void *ctx) {
    tinyacl_flash_sim_t *sim = (tinyacl_flash_sim_t *)ctx;
    if (sim == NULL || slot_id > 1u || data == NULL) {
        return -1;
    }
    if ((offset & 15u) != 0u || (len & 15u) != 0u) {
        return -2; /* Enforce STM32H7A3 128-bit (16-byte) flash-word alignment */
    }
    if (offset + len > TINYACL_SIM_SLOT_BYTES) {
        return -3;
    }
    const uint8_t *src = (const uint8_t *)data;
    uint8_t *dst = &sim->slots[slot_id][offset];
    for (uint32_t i = 0u; i < len; ++i) {
        /* Real NOR Flash invariant: programming cannot flip 0 -> 1 without erase! */
        if ((dst[i] & src[i]) != src[i]) {
            return -4;
        }
        dst[i] = src[i];
    }
    sim->program_bytes[slot_id] += len;
    return 0;
}

static const void *sim_map_read(uint8_t slot_id, uint32_t offset, void *ctx) {
    tinyacl_flash_sim_t *sim = (tinyacl_flash_sim_t *)ctx;
    if (sim == NULL || slot_id > 1u || offset >= TINYACL_SIM_SLOT_BYTES) {
        return NULL;
    }
    return (const void *)&sim->slots[slot_id][offset];
}

void tinyacl_flash_sim_init(tinyacl_flash_sim_t *sim, tinyacl_flash_hal_t *hal_out) {
    memset(sim, 0, sizeof(*sim));
    memset(sim->slots, 0xFF, sizeof(sim->slots));
    hal_out->slot_size_bytes = TINYACL_SIM_SLOT_BYTES;
    hal_out->write_align_bytes = 16u;
    hal_out->erase_slot = sim_erase_slot;
    hal_out->program = sim_program;
    hal_out->map_read = sim_map_read;
    hal_out->hal_ctx = sim;
}

void tinyacl_flash_sim_corrupt_byte(tinyacl_flash_sim_t *sim, uint8_t slot_id, uint32_t offset) {
    if (sim != NULL && slot_id <= 1u && offset < TINYACL_SIM_SLOT_BYTES) {
        sim->slots[slot_id][offset] ^= 0x55u;
    }
}
