/**
 * @file    vcp_printf.h
 * @brief   printf() console for the NUCLEO-H7A3ZI-Q CubeMX project.
 *
 * This project needs nothing more than `vcp_printf_init()`:
 * the board BSP already retargets printf to USART3 / ST-LINK VCP via
 * __io_putchar() + syscalls.c.
 *
 * Only if you build a project *without* the BSP COMMON component do you need the
 * standalone retarget, enabled with -DVCP_BSP_RETARGET=0 and optionally
 * -DVCP_HUART=huart1 or -DVCP_USE_ITM=1.
 */
#ifndef VCP_PRINTF_H
#define VCP_PRINTF_H

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Call once after the console is initialized (i.e. after BSP_COM_Init),
 *        to make stdout unbuffered. Safe to call before printf.
 */
void vcp_printf_init(void);

#ifdef __cplusplus
}
#endif

#endif /* VCP_PRINTF_H */
