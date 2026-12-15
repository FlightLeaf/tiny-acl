/**
 * @file    vcp_printf.c
 * @brief   Console helper for the NUCLEO-H7A3ZI-Q CubeMX project.
 *
 * IMPORTANT -- what this project actually needs:
 *
 *   The CubeMX board template enables the "BSP COMMON" component, which calls
 *   BSP_COM_Init(COM1, ...) on USART3 (PD8/PD9). That BSP file already defines
 *
 *       int __io_putchar(int ch)        (in stm32h7xx_nucleo.c)
 *
 *   and Core/Src/syscalls.c implements the weak _write() on top of it. In other
 *   words **printf already works in this project** -- that is why main.c can
 *   print "Welcome to STM32 world !".
 *
 *   Therefore this file must NOT define _write()/__io_putchar() here, or the
 *   build fails (duplicate __io_putchar, and huart3 does not even exist because
 *   USART3 is owned by the BSP handle hcom_uart[COM1]).
 *
 *   What is still worth doing is making stdout unbuffered, so a log line is
 *   flushed immediately instead of waiting for a newline or a full buffer.
 *
 * If you build a project WITHOUT the BSP COM component, set
 *   VCP_BSP_RETARGET=0
 * and this file falls back to its own retarget, selecting the port with
 *   VCP_HUART=huart1   or   VCP_USE_ITM=1
 */
#include "vcp_printf.h"

#include <stdio.h>

#ifndef VCP_BSP_RETARGET
#define VCP_BSP_RETARGET 1
#endif

void vcp_printf_init(void)
{
    /* Unbuffered: a line shows up even if the firmware later hard-faults. */
    (void)setvbuf(stdout, NULL, _IONBF, 0);
}

#if !VCP_BSP_RETARGET
/* ------------------------------------------------------------------------- */
/* standalone retarget (no board BSP involved)                               */
/* ------------------------------------------------------------------------- */
#include "main.h"
#include "usart.h"   /* extern UART_HandleTypeDef huartN; */

#ifndef VCP_USE_ITM
#define VCP_USE_ITM 0
#endif
#ifndef VCP_HUART
#define VCP_HUART huart3
#endif

#define VCP_TIMEOUT_MS 1000U

static void vcp_put_bytes(const char *ptr, int len)
{
    if (ptr == NULL || len <= 0) {
        return;
    }
#if VCP_USE_ITM
    {
        int i;
        for (i = 0; i < len; i++) {
            (void)ITM_SendChar((uint32_t)(uint8_t)ptr[i]);
        }
    }
#else
    (void)HAL_UART_Transmit(&VCP_HUART, (uint8_t *)ptr, (uint16_t)len, HAL_MAX_DELAY);
#endif
}

#if defined(__GNUC__)
int _write(int fd, char *ptr, int len)
{
    (void)fd;
    vcp_put_bytes(ptr, len);
    return len;
}

int __io_putchar(int ch)
{
    char c = (char)ch;
    vcp_put_bytes(&c, 1);
    return ch;
}
#elif defined(__ICCARM__) || defined(__CC_ARM) || defined(__ARMCC_VERSION)
int fputc(int ch, FILE *f)
{
    char c = (char)ch;
    (void)f;
    vcp_put_bytes(&c, 1);
    return ch;
}
#endif
#endif /* !VCP_BSP_RETARGET */
