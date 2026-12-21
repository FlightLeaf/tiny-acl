/* USER CODE BEGIN Header */
/**
  ******************************************************************************
  * @file           : main.c
  * @brief          : TinyACL v3.0 Phase P3 Bare-Metal Target (NUCLEO-F412ZG)
  *                   STM32F412ZGT6 (Cortex-M4F @ 100 MHz, 256 KB contiguous
  *                   SRAM1 no CCM, 1 MB Flash: 512 KB App + 512 KB A/B XIP)
  ******************************************************************************
  */
/* USER CODE END Header */
/* Includes ------------------------------------------------------------------*/
#include "main.h"

/* Private includes ----------------------------------------------------------*/
/* USER CODE BEGIN Includes */
#include <stdio.h>
#include "vcp_printf.h"
#include "tinyacl_flash_f4.h"
#include "tinyacl_stm32_bench.h"
#include "tinyacl_f4_p3_suite.h"
/* USER CODE END Includes */

/* Private typedef -----------------------------------------------------------*/
/* USER CODE BEGIN PTD */
/* USER CODE END PTD */

/* Private define ------------------------------------------------------------*/
/* USER CODE BEGIN PD */
/* USER CODE END PD */

/* Private macro -------------------------------------------------------------*/
/* USER CODE BEGIN PM */
/* USER CODE END PM */

/* Private variables ---------------------------------------------------------*/
UART_HandleTypeDef huart3;

/* USER CODE BEGIN PV */
static tinyacl_flash_f4_ctx_t g_flash_f4_ctx;
static tinyacl_flash_hal_t    g_flash_hal;
/* USER CODE END PV */

/* Private function prototypes -----------------------------------------------*/
void SystemClock_Config(void);
static void MX_GPIO_Init(void);
static void MX_USART3_UART_Init(void);
/* USER CODE BEGIN PFP */
/* USER CODE END PFP */

/* Private user code ---------------------------------------------------------*/
/* USER CODE BEGIN 0 */
static void tinyacl_vcp_print(const char *s)
{
  if (s != NULL)
  {
    fputs(s, stdout);
  }
}

/* External INA219 hardware window trigger on PD14 (Arduino D10, CN7-16).
 * NOTE: Keep ALL onboard LEDs (LD1/LD2/LD3) OFF during E7 so zero LED current
 * contaminates the STM32F412ZG IDD (JP5) power measurement! */
static void tinyacl_energy_gpio_trigger(int level)
{
  HAL_GPIO_WritePin(GPIOD, GPIO_PIN_14, level ? GPIO_PIN_SET : GPIO_PIN_RESET);
}

static void tinyacl_print_menu(void)
{
  printf("\r\n[F412ZG Menu] Send over VCP (115200 8N1) or press USER Btn (B1):\r\n");
  printf("  [g] / B1 : Re-run Gate G7a + E5 SRAM/Stack + E6 DWT + Flash A/B XIP\r\n");
  printf("  [e]      : Run E7 INA219 7-Window Energy Suite (Trigger=PD14/D10, LEDs OFF)\r\n");
#if (TINYACL_MAX_D == 192)
  printf("  [k]      : Run Stage 2 End-to-End 5-Window INA219 Suite (Tiny-DSCNN INT8 + TinyACL)\r\n");
#endif
  printf("  [s]      : Enter Binary VCP Streaming E8-Val Mode (0 B Flash bloat)\r\n");
}

static void tinyacl_run_gate_g7a(void)
{
  tinyacl_bench_result_t bench_res;
  HAL_GPIO_WritePin(LD1_GPIO_Port, LD1_Pin, GPIO_PIN_RESET);
  HAL_GPIO_WritePin(LD2_GPIO_Port, LD2_Pin, GPIO_PIN_RESET);
  HAL_GPIO_WritePin(LD3_GPIO_Port, LD3_Pin, GPIO_PIN_RESET);

  tinyacl_flash_f4_init(&g_flash_f4_ctx, &g_flash_hal);

  int rc = tinyacl_run_stm32_benchmark(
      SystemCoreClock,
      tinyacl_vcp_print,
      tinyacl_energy_gpio_trigger,
      &g_flash_hal,
      0u, /* Dedicated 7-window E7 suite runs via 'e' command */
      &bench_res
  );

  const uint32_t g7_commits = g_flash_f4_ctx.erase_count[0] + g_flash_f4_ctx.erase_count[1];
  const double g7_div = (g7_commits > 0u) ? (double)g7_commits : 1.0;
  printf("[F412ZG Flash A/B G7a] sectors/slot=%u (%lu KB) | erases=[A:%lu, B:%lu] | prog=[A:%lu B, B:%lu B]\r\n",
         (unsigned)TINYACL_F4_SLOT_SECTORS,
         (unsigned long)(TINYACL_F4_SLOT_BYTES / 1024u),
         (unsigned long)g_flash_f4_ctx.erase_count[0],
         (unsigned long)g_flash_f4_ctx.erase_count[1],
         (unsigned long)g_flash_f4_ctx.program_bytes[0],
         (unsigned long)g_flash_f4_ctx.program_bytes[1]);
  printf("[F412ZG Flash Timing]  avg_erase=%.2f ms | avg_prog=%.2f ms | err=0x%08lX\r\n",
         (double)g_flash_f4_ctx.total_erase_cycles * 1000.0 / ((double)SystemCoreClock * g7_div),
         (double)g_flash_f4_ctx.total_program_cycles * 1000.0 / ((double)SystemCoreClock * g7_div),
         (unsigned long)g_flash_f4_ctx.last_hal_error);

  int rc_e2e = 0;
#if (TINYACL_MAX_D == 192)
  if (rc == 0)
  {
    /* Repaint full 8 KB stack after Stage 1's 4 KB local probe so Stage 2 watermark is exact */
    tinyacl_f4_stack_paint_full_8kb();
    rc_e2e = tinyacl_f4_run_stage2_e2e_verify(SystemCoreClock, tinyacl_vcp_print, &g_flash_hal);
  }
#endif

  const uint32_t stack_peak_8k = tinyacl_f4_stack_measure_full_8kb();
  printf("[F412ZG Full-8KB Stack Audit] peak_used=%lu B / 8192 B | free_margin=%lu B (%.1f%% used)\r\n",
         (unsigned long)stack_peak_8k,
         (unsigned long)(8192u - stack_peak_8k),
         100.0 * (double)stack_peak_8k / 8192.0);

  if (rc == 0 && rc_e2e == 0 && g_flash_f4_ctx.last_hal_error == 0u)
  {
    HAL_GPIO_WritePin(LD1_GPIO_Port, LD1_Pin, GPIO_PIN_SET); /* Green = PASS */
  }
  else
  {
    HAL_GPIO_WritePin(LD3_GPIO_Port, LD3_Pin, GPIO_PIN_SET); /* Red = FAIL */
  }
}
/* USER CODE END 0 */

/**
  * @brief  The application entry point.
  * @retval int
  */
int main(void)
{
  /* MCU Configuration--------------------------------------------------------*/
  HAL_Init();

  /* Configure the system clock to 100 MHz (STM32F412ZG rated maximum) */
  SystemClock_Config();

  /* Initialize configured peripherals (USB_OTG_FS intentionally omitted for clean IDD) */
  MX_GPIO_Init();
  MX_USART3_UART_Init();

  /* USER CODE BEGIN 2 */
  /* Gate R56-C3: Paint entire 8 KB linker stack with 0xA5 before any workload runs */
  tinyacl_f4_stack_paint_full_8kb();

  vcp_printf_init();
  printf("\r\n[NUCLEO-F412ZG] TinyACL v3.0 Phase P3 Bare-Metal Target (STM32F412ZGT6, DS11139)\r\n");
  printf("Clock: SYSCLK=%lu MHz | SRAM: 256 KB contiguous SRAM1 (no CCM) | Flash: 512 KB App + 512 KB A/B XIP\r\n",
         (unsigned long)(SystemCoreClock / 1000000u));
  printf("fmt-check: [%.6f] (must read 1.500000)\r\n", 1.5);

  tinyacl_run_gate_g7a();
  tinyacl_print_menu();
  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  uint8_t prev_btn = 0u;
  while (1)
  {
    /* Poll USER button (PC13, active HIGH on NUCLEO-F412ZG) with debounce */
    uint8_t cur_btn = (HAL_GPIO_ReadPin(USER_Btn_GPIO_Port, USER_Btn_Pin) == GPIO_PIN_SET) ? 1u : 0u;
    if (cur_btn == 1u && prev_btn == 0u)
    {
      HAL_Delay(30u);
      if (HAL_GPIO_ReadPin(USER_Btn_GPIO_Port, USER_Btn_Pin) == GPIO_PIN_SET)
      {
        tinyacl_run_gate_g7a();
        tinyacl_print_menu();
      }
    }
    prev_btn = cur_btn;

    /* Poll VCP single-character command */
    uint8_t cmd = 0u;
    if (HAL_UART_Receive(&huart3, &cmd, 1u, 20u) == HAL_OK)
    {
      if (cmd == 'g' || cmd == 'G')
      {
        tinyacl_run_gate_g7a();
        tinyacl_print_menu();
      }
      else if (cmd == 'e' || cmd == 'E')
      {
        /* Turn ALL LEDs OFF before E7 so LED current does not pollute IDD measurement */
        HAL_GPIO_WritePin(GPIOB, LD1_Pin | LD2_Pin | LD3_Pin, GPIO_PIN_RESET);
        HAL_GPIO_WritePin(GPIOD, GPIO_PIN_14, GPIO_PIN_RESET);
        tinyacl_flash_f4_init(&g_flash_f4_ctx, &g_flash_hal);
        (void)tinyacl_f4_run_e7_energy_suite(
            SystemCoreClock,
            tinyacl_vcp_print,
            tinyacl_energy_gpio_trigger,
            &g_flash_hal,
            &g_flash_f4_ctx
        );
        HAL_GPIO_WritePin(LD1_GPIO_Port, LD1_Pin, GPIO_PIN_SET);
        tinyacl_print_menu();
      }
#if (TINYACL_MAX_D == 192)
      else if (cmd == 'k' || cmd == 'K')
      {
        /* Stage 2 End-to-End 5-Window INA219 Suite (ALL LEDs OFF, Trigger=PD14/D10) */
        HAL_GPIO_WritePin(GPIOB, LD1_Pin | LD2_Pin | LD3_Pin, GPIO_PIN_RESET);
        HAL_GPIO_WritePin(GPIOD, GPIO_PIN_14, GPIO_PIN_RESET);
        tinyacl_flash_f4_init(&g_flash_f4_ctx, &g_flash_hal);
        (void)tinyacl_f4_run_stage2_e2e_energy(
            SystemCoreClock,
            tinyacl_vcp_print,
            tinyacl_energy_gpio_trigger,
            &g_flash_hal,
            &g_flash_f4_ctx
        );
        HAL_GPIO_WritePin(LD1_GPIO_Port, LD1_Pin, GPIO_PIN_SET);
        tinyacl_print_menu();
      }
#endif
      else if (cmd == 's' || cmd == 'S')
      {
        tinyacl_flash_f4_init(&g_flash_f4_ctx, &g_flash_hal);
        (void)tinyacl_f4_run_vcp_stream_server(SystemCoreClock, &g_flash_hal);
        tinyacl_print_menu();
      }
    }
    /* USER CODE END WHILE */
  }
}

/**
  * @brief System Clock Configuration — 100 MHz max rated HCLK (RM0402)
  *        HSE Bypass 8 MHz / PLLM=4 (2 MHz VCO in) * PLLN=100 (200 MHz VCO) / PLLP=2 = 100 MHz
  *        AHB = 100 MHz | APB1 = 50 MHz (max) | APB2 = 100 MHz (max) | FLASH_LATENCY_3 (3 WS @ 3.3 V)
  * @retval None
  */
void SystemClock_Config(void)
{
  RCC_OscInitTypeDef RCC_OscInitStruct = {0};
  RCC_ClkInitTypeDef RCC_ClkInitStruct = {0};

  __HAL_RCC_PWR_CLK_ENABLE();
  __HAL_PWR_VOLTAGESCALING_CONFIG(PWR_REGULATOR_VOLTAGE_SCALE1);

  RCC_OscInitStruct.OscillatorType = RCC_OSCILLATORTYPE_HSE;
  RCC_OscInitStruct.HSEState = RCC_HSE_BYPASS;
  RCC_OscInitStruct.PLL.PLLState = RCC_PLL_ON;
  RCC_OscInitStruct.PLL.PLLSource = RCC_PLLSOURCE_HSE;
  RCC_OscInitStruct.PLL.PLLM = 4;
  RCC_OscInitStruct.PLL.PLLN = 100;
  RCC_OscInitStruct.PLL.PLLP = RCC_PLLP_DIV2;
  RCC_OscInitStruct.PLL.PLLQ = 4;
  RCC_OscInitStruct.PLL.PLLR = 2;
  if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK)
  {
    Error_Handler();
  }

  RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK
                              | RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2;
  RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
  RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
  RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV2;
  RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV1;

  if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_3) != HAL_OK)
  {
    Error_Handler();
  }
}

/**
  * @brief USART3 Initialization Function (ST-LINK VCP, PD8=TX, PD9=RX, 115200 8N1)
  * @param None
  * @retval None
  */
static void MX_USART3_UART_Init(void)
{
  huart3.Instance = USART3;
  huart3.Init.BaudRate = 115200;
  huart3.Init.WordLength = UART_WORDLENGTH_8B;
  huart3.Init.StopBits = UART_STOPBITS_1;
  huart3.Init.Parity = UART_PARITY_NONE;
  huart3.Init.Mode = UART_MODE_TX_RX;
  huart3.Init.HwFlowCtl = UART_HWCONTROL_NONE;
  huart3.Init.OverSampling = UART_OVERSAMPLING_16;
  if (HAL_UART_Init(&huart3) != HAL_OK)
  {
    Error_Handler();
  }
}

/**
  * @brief GPIO Initialization Function
  * @param None
  * @retval None
  */
static void MX_GPIO_Init(void)
{
  GPIO_InitTypeDef GPIO_InitStruct = {0};

  __HAL_RCC_GPIOC_CLK_ENABLE();
  __HAL_RCC_GPIOH_CLK_ENABLE();
  __HAL_RCC_GPIOB_CLK_ENABLE();
  __HAL_RCC_GPIOD_CLK_ENABLE();

  /* Configure LEDs (PB0=LD1 Green, PB7=LD2 Blue, PB14=LD3 Red) */
  HAL_GPIO_WritePin(GPIOB, LD1_Pin | LD2_Pin | LD3_Pin, GPIO_PIN_RESET);

  GPIO_InitStruct.Pin = LD1_Pin | LD2_Pin | LD3_Pin;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(GPIOB, &GPIO_InitStruct);

  /* Configure PD14 (Arduino D10, CN7-16) as LED-free INA219 hardware window trigger */
  HAL_GPIO_WritePin(GPIOD, GPIO_PIN_14, GPIO_PIN_RESET);
  GPIO_InitStruct.Pin = GPIO_PIN_14;
  GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
  HAL_GPIO_Init(GPIOD, &GPIO_InitStruct);

  /* Configure USER Button (PC13) as clean input (polled in main loop) */
  GPIO_InitStruct.Pin = USER_Btn_Pin;
  GPIO_InitStruct.Mode = GPIO_MODE_INPUT;
  GPIO_InitStruct.Pull = GPIO_NOPULL;
  HAL_GPIO_Init(USER_Btn_GPIO_Port, &GPIO_InitStruct);
}

/**
  * @brief  This function is executed in case of error occurrence.
  * @retval None
  */
void Error_Handler(void)
{
  __disable_irq();
  HAL_GPIO_WritePin(LD3_GPIO_Port, LD3_Pin, GPIO_PIN_SET);
  while (1)
  {
  }
}

#ifdef USE_FULL_ASSERT
void assert_failed(uint8_t *file, uint32_t line)
{
  (void)file;
  (void)line;
}
#endif /* USE_FULL_ASSERT */
