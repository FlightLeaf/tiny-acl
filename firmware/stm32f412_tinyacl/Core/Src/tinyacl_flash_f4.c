/*
 * TinyACL v3.0 — STM32F412ZG Real Dual-Sector A/B Ping-Pong NOR Flash HAL
 */
#include "tinyacl_flash_f4.h"

#include <string.h>
#include "stm32f4xx_hal.h"

static uint32_t f4_slot_base_addr(uint8_t slot_id) {
    return (slot_id == 0u) ? (uint32_t)TINYACL_F4_SLOT_A_ADDR : (uint32_t)TINYACL_F4_SLOT_B_ADDR;
}

static uint32_t f4_slot_first_sector(uint8_t slot_id) {
    return (slot_id == 0u) ? FLASH_SECTOR_8 : FLASH_SECTOR_10;
}

/* Flush STM32F4 Flash ART Accelerator Data Cache so XIP reads see newly erased/programmed words */
static void f4_flush_art_dcache(void) {
    __HAL_FLASH_DATA_CACHE_DISABLE();
    __HAL_FLASH_DATA_CACHE_RESET();
    __HAL_FLASH_DATA_CACHE_ENABLE();
    __DSB();
    __ISB();
}

static uint32_t f4_dwt_now(void) {
    return DWT->CYCCNT;
}

static int f4_erase_slot(uint8_t slot_id, void *hal_ctx) {
    tinyacl_flash_f4_ctx_t *ctx = (tinyacl_flash_f4_ctx_t *)hal_ctx;
    if (ctx == NULL || slot_id > 1u) {
        return -1;
    }

    FLASH_EraseInitTypeDef erase_init;
    memset(&erase_init, 0, sizeof(erase_init));
    erase_init.TypeErase    = FLASH_TYPEERASE_SECTORS;
    erase_init.Banks        = FLASH_BANK_1;
    erase_init.Sector       = f4_slot_first_sector(slot_id);
    erase_init.NbSectors    = TINYACL_F4_SLOT_SECTORS;
    erase_init.VoltageRange = FLASH_VOLTAGE_RANGE_3; /* 2.7 V - 3.6 V (NUCLEO 3.3 V) */

    uint32_t sector_error = 0xFFFFFFFFu;
    const uint32_t c0 = f4_dwt_now();

    if (HAL_FLASH_Unlock() != HAL_OK) {
        ctx->last_hal_error = HAL_FLASH_GetError();
        return -2;
    }
    __HAL_FLASH_CLEAR_FLAG(
        FLASH_FLAG_EOP | FLASH_FLAG_OPERR | FLASH_FLAG_WRPERR |
        FLASH_FLAG_PGAERR | FLASH_FLAG_PGPERR | FLASH_FLAG_PGSERR
    );

    HAL_StatusTypeDef st = HAL_FLASHEx_Erase(&erase_init, &sector_error);
    (void)HAL_FLASH_Lock();

    const uint32_t dt = f4_dwt_now() - c0;
    ctx->last_erase_cycles = dt;
    ctx->total_erase_cycles += dt;
    ctx->last_sector_error = sector_error;

    f4_flush_art_dcache();

    if (st != HAL_OK) {
        ctx->last_hal_error = HAL_FLASH_GetError();
        return -3;
    }

    ctx->erase_count[slot_id]++;
    return 0;
}

static int f4_program(uint8_t slot_id, uint32_t offset, const void *data, uint32_t len, void *hal_ctx) {
    tinyacl_flash_f4_ctx_t *ctx = (tinyacl_flash_f4_ctx_t *)hal_ctx;
    if (ctx == NULL || slot_id > 1u || data == NULL) {
        return -1;
    }
    if ((offset & 3u) != 0u || (len & 3u) != 0u) {
        return -2; /* STM32F4 32-bit word programming alignment */
    }
    if (offset > TINYACL_F4_SLOT_BYTES || len > (TINYACL_F4_SLOT_BYTES - offset)) {
        return -3;
    }

    const uint32_t base_addr = f4_slot_base_addr(slot_id);
    const uint8_t *src = (const uint8_t *)data;
    const uint32_t c0 = f4_dwt_now();

    if (HAL_FLASH_Unlock() != HAL_OK) {
        ctx->last_hal_error = HAL_FLASH_GetError();
        return -4;
    }
    __HAL_FLASH_CLEAR_FLAG(
        FLASH_FLAG_EOP | FLASH_FLAG_OPERR | FLASH_FLAG_WRPERR |
        FLASH_FLAG_PGAERR | FLASH_FLAG_PGPERR | FLASH_FLAG_PGSERR
    );

    HAL_StatusTypeDef st = HAL_OK;
    for (uint32_t pos = 0u; pos < len; pos += 4u) {
        uint32_t word32 = 0u;
        memcpy(&word32, src + pos, 4u);
        st = HAL_FLASH_Program(
            FLASH_TYPEPROGRAM_WORD,
            base_addr + offset + pos,
            (uint64_t)word32
        );
        if (st != HAL_OK) {
            ctx->last_hal_error = HAL_FLASH_GetError();
            break;
        }
    }

    (void)HAL_FLASH_Lock();

    const uint32_t dt = f4_dwt_now() - c0;
    ctx->last_program_cycles = dt;
    ctx->total_program_cycles += dt;

    f4_flush_art_dcache();

    if (st != HAL_OK) {
        return -5;
    }

    ctx->program_bytes[slot_id] += len;
    return 0;
}

static const void *f4_map_read(uint8_t slot_id, uint32_t offset, void *hal_ctx) {
    (void)hal_ctx;
    if (slot_id > 1u || offset >= TINYACL_F4_SLOT_BYTES) {
        return NULL;
    }
    return (const void *)(uintptr_t)(f4_slot_base_addr(slot_id) + offset);
}

void tinyacl_flash_f4_init(tinyacl_flash_f4_ctx_t *ctx, tinyacl_flash_hal_t *hal_out) {
    if (ctx == NULL || hal_out == NULL) {
        return;
    }
    memset(ctx, 0, sizeof(*ctx));
    hal_out->slot_size_bytes   = TINYACL_F4_SLOT_BYTES;
    hal_out->write_align_bytes = 4u;
    hal_out->erase_slot        = f4_erase_slot;
    hal_out->program           = f4_program;
    hal_out->map_read          = f4_map_read;
    hal_out->hal_ctx           = ctx;
}

void tinyacl_flash_f4_reset_stats(tinyacl_flash_f4_ctx_t *ctx) {
    if (ctx == NULL) {
        return;
    }
    memset(ctx, 0, sizeof(*ctx));
}
