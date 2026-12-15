/*
 * TinyACL v3.0 — STM32H7A3 Real Bank-2 Dual-Sector A/B Ping-Pong NOR Flash HAL
 */
#include "tinyacl_flash_h7.h"

#include <string.h>
#include "stm32h7xx_hal.h"

static uint32_t h7_slot_base_addr(uint8_t slot_id) {
    return (slot_id == 0u) ? (uint32_t)TINYACL_H7_SLOT_A_ADDR : (uint32_t)TINYACL_H7_SLOT_B_ADDR;
}

static uint32_t h7_slot_first_sector(uint8_t slot_id) {
    return (slot_id == 0u) ? TINYACL_H7_SLOT_A_SECTOR : TINYACL_H7_SLOT_B_SECTOR;
}

static void h7_invalidate_dcache_range(uint32_t addr, uint32_t len) {
#if defined(__DCACHE_PRESENT) && (__DCACHE_PRESENT == 1U)
    if ((SCB->CCR & SCB_CCR_DC_Msk) != 0u && len > 0u) {
        uint32_t start = addr & ~31u;
        uint32_t end = (addr + len + 31u) & ~31u;
        SCB_InvalidateDCache_by_Addr((uint32_t *)(uintptr_t)start, (int32_t)(end - start));
    }
#else
    (void)addr;
    (void)len;
#endif
}

static uint32_t h7_dwt_now(void) {
    return DWT->CYCCNT;
}

static int h7_erase_slot(uint8_t slot_id, void *hal_ctx) {
    tinyacl_flash_h7_ctx_t *ctx = (tinyacl_flash_h7_ctx_t *)hal_ctx;
    if (ctx == NULL || slot_id > 1u) {
        return -1;
    }

    const uint32_t base_addr = h7_slot_base_addr(slot_id);
    FLASH_EraseInitTypeDef erase_init;
    memset(&erase_init, 0, sizeof(erase_init));
    erase_init.TypeErase = FLASH_TYPEERASE_SECTORS;
    erase_init.Banks = FLASH_BANK_2;
    erase_init.Sector = h7_slot_first_sector(slot_id);
    erase_init.NbSectors = TINYACL_H7_SLOT_SECTORS;
    erase_init.VoltageRange = 0u;

    uint32_t sector_error = 0xFFFFFFFFu;
    const uint32_t c0 = h7_dwt_now();

    if (HAL_FLASH_Unlock() != HAL_OK) {
        ctx->last_hal_error = HAL_FLASH_GetError();
        return -2;
    }
    __HAL_FLASH_CLEAR_FLAG(FLASH_FLAG_ALL_ERRORS_BANK2);

    HAL_StatusTypeDef st = HAL_FLASHEx_Erase(&erase_init, &sector_error);
    (void)HAL_FLASH_Lock();

    const uint32_t dt = h7_dwt_now() - c0;
    ctx->last_erase_cycles = dt;
    ctx->total_erase_cycles += dt;
    ctx->last_sector_error = sector_error;

    h7_invalidate_dcache_range(base_addr, TINYACL_H7_SLOT_BYTES);

    if (st != HAL_OK) {
        ctx->last_hal_error = HAL_FLASH_GetError();
        return -3;
    }

    ctx->erase_count[slot_id]++;
    return 0;
}

static int h7_program(uint8_t slot_id, uint32_t offset, const void *data, uint32_t len, void *hal_ctx) {
    tinyacl_flash_h7_ctx_t *ctx = (tinyacl_flash_h7_ctx_t *)hal_ctx;
    if (ctx == NULL || slot_id > 1u || data == NULL) {
        return -1;
    }
    if ((offset & 15u) != 0u || (len & 15u) != 0u) {
        return -2; /* STM32H7A3 requires 128-bit (16-byte) flashword alignment */
    }
    if (offset > TINYACL_H7_SLOT_BYTES || len > (TINYACL_H7_SLOT_BYTES - offset)) {
        return -3;
    }

    const uint32_t base_addr = h7_slot_base_addr(slot_id);
    const uint8_t *src = (const uint8_t *)data;
    const uint32_t c0 = h7_dwt_now();

    if (HAL_FLASH_Unlock() != HAL_OK) {
        ctx->last_hal_error = HAL_FLASH_GetError();
        return -4;
    }
    __HAL_FLASH_CLEAR_FLAG(FLASH_FLAG_ALL_ERRORS_BANK2);

    HAL_StatusTypeDef st = HAL_OK;
    for (uint32_t pos = 0u; pos < len; pos += 16u) {
        uint32_t flashword[4];
        memcpy(flashword, src + pos, 16u);
        st = HAL_FLASH_Program(
            FLASH_TYPEPROGRAM_FLASHWORD,
            base_addr + offset + pos,
            (uint32_t)(uintptr_t)flashword
        );
        if (st != HAL_OK) {
            ctx->last_hal_error = HAL_FLASH_GetError();
            break;
        }
    }

    (void)HAL_FLASH_Lock();

    const uint32_t dt = h7_dwt_now() - c0;
    ctx->last_program_cycles = dt;
    ctx->total_program_cycles += dt;

    h7_invalidate_dcache_range(base_addr + offset, len);

    if (st != HAL_OK) {
        return -5;
    }

    ctx->program_bytes[slot_id] += len;
    return 0;
}

static const void *h7_map_read(uint8_t slot_id, uint32_t offset, void *hal_ctx) {
    (void)hal_ctx;
    if (slot_id > 1u || offset >= TINYACL_H7_SLOT_BYTES) {
        return NULL;
    }
    return (const void *)(uintptr_t)(h7_slot_base_addr(slot_id) + offset);
}

void tinyacl_flash_h7_init(tinyacl_flash_h7_ctx_t *ctx, tinyacl_flash_hal_t *hal_out) {
    if (ctx == NULL || hal_out == NULL) {
        return;
    }
    memset(ctx, 0, sizeof(*ctx));
    hal_out->slot_size_bytes = TINYACL_H7_SLOT_BYTES;
    hal_out->write_align_bytes = 16u;
    hal_out->erase_slot = h7_erase_slot;
    hal_out->program = h7_program;
    hal_out->map_read = h7_map_read;
    hal_out->hal_ctx = ctx;
}

void tinyacl_flash_h7_reset_stats(tinyacl_flash_h7_ctx_t *ctx) {
    if (ctx == NULL) {
        return;
    }
    memset(ctx, 0, sizeof(*ctx));
}
