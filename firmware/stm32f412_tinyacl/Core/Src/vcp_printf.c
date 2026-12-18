/*
 * TinyACL v3.0 — ST-LINK VCP (USART3 PD8/PD9, 115200 8N1) stdout retarget for NUCLEO-F412ZG
 */
#include "vcp_printf.h"

#include <stdio.h>
#include "main.h"

extern UART_HandleTypeDef huart3;

void vcp_printf_init(void) {
    (void)setvbuf(stdout, NULL, _IONBF, 0);
}

int _write(int file, char *ptr, int len) {
    (void)file;
    if (ptr == NULL || len <= 0) {
        return 0;
    }
    (void)HAL_UART_Transmit(&huart3, (uint8_t *)ptr, (uint16_t)len, HAL_MAX_DELAY);
    return len;
}

int __io_putchar(int ch) {
    uint8_t c = (uint8_t)ch;
    (void)HAL_UART_Transmit(&huart3, &c, 1u, HAL_MAX_DELAY);
    return ch;
}
