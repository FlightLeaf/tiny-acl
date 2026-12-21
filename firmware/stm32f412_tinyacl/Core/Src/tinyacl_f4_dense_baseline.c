/*
 * Gate R56-C4: Bare-Metal Dense Deep SLDA (Dense Q15/Q15) Baseline on NUCLEO-F412ZG
 *
 * Strictly matched hardware conditions vs TinyACL v3.0:
 *   - STM32F412ZGT6 @ 100 MHz, FPv4-SP hard-float, Release -O3, Flash ART enabled
 *   - Same D=192, K=100 golden vectors (`tinyacl_v3_golden_d192_q15.h`)
 *   - Same Flash-XIP classifier head assumption (0 B W-RAM)
 *   - Difference: Persistent covariance stored as FULL D x D dense int16_t matrix
 *     `S_dense[192 * 192]` (73,728 B vs packed lower-triangle 37,056 B, +35.81 KB).
 *
 * Build modes:
 *   1. Default (generous hybrid): uses packed FP32 Cholesky workspace (74.62 KB) so
 *      total static RAM (~194.3 KB incl. 8 KB stack) fits inside 256 KB SRAM1 for live DWT timing.
 *   2. -DTINYACL_F4_DENSE_FULL_L=1 (naive dense Cholesky): uses dense `float L_dense[192*192]`
 *      (144.00 KB), proving linker SRAM1 overflow (> 256 KB) on STM32F412ZG.
 */

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "main.h"
#include "vcp_printf.h"
#include "tinyacl_v3.h"
#include "tinyacl_v3_golden_d192_q15.h"

UART_HandleTypeDef huart3;

#define DENSE_D   (192u)
#define DENSE_K   (100u)
#define DENSE_TRI ((DENSE_D * (DENSE_D + 1u)) / 2u)

typedef struct {
    uint16_t feat_dim;
    uint16_t num_classes;
    uint32_t n_total;
    float    eps_shrink;
    float    scale_S;
    int16_t  S_dense[DENSE_D * DENSE_D];   /* 73,728 B (72.00 KB) full D x D Q15 */
    int16_t  C_proto[DENSE_K * DENSE_D];   /* 38,400 B (37.50 KB) Q15 prototypes */
    float    scale_C[DENSE_K];
    uint32_t counts[DENSE_K];
    float    bias[DENSE_K];
} dense_slda_state_t;

typedef struct {
#ifdef TINYACL_F4_DENSE_FULL_L
    float L_buf[DENSE_D * DENSE_D];        /* 147,456 B (144.00 KB) -> OOM on 256 KB SRAM1! */
#else
    float L_buf[DENSE_TRI];                /* 74,112 B (72.38 KB) generous packed solver workspace */
#endif
    float tmp_a[DENSE_D];
    float tmp_b[DENSE_D];
    float tmp_c[DENSE_D];
} dense_slda_ws_t;

static dense_slda_state_t g_dense_st;
static dense_slda_ws_t    g_dense_ws;

static void SystemClock_Config(void);
static void MX_GPIO_Init(void);
static void MX_USART3_UART_Init(void);

static void dwt_init(void) {
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->CYCCNT = 0u;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}

static int16_t quant_q15(float x, float scale) {
    float q = x / scale;
    int32_t iv = (q >= 0.0f) ? (int32_t)(q + 0.5f) : (int32_t)(q - 0.5f);
    if (iv > 32767) iv = 32767;
    if (iv < -32767) iv = -32767;
    return (int16_t)iv;
}

static void dense_init(dense_slda_state_t *st, float eps) {
    memset(st, 0, sizeof(*st));
    st->feat_dim = DENSE_D;
    st->num_classes = DENSE_K;
    st->eps_shrink = eps;
    st->scale_S = 1.0e-12f;
    for (uint16_t c = 0u; c < DENSE_K; ++c) {
        st->scale_C[c] = 1.0e-12f;
        st->bias[c] = -1.0e9f;
    }
}

static void dense_requant_class(dense_slda_state_t *st, uint16_t c, const float *col) {
    float max_a = 1.0e-12f;
    for (uint16_t i = 0u; i < DENSE_D; ++i) {
        float a = fabsf(col[i]);
        if (a > max_a) max_a = a;
    }
    float sc = max_a / 32767.0f;
    st->scale_C[c] = sc;
    int16_t *dst = &st->C_proto[(size_t)c * DENSE_D];
    for (uint16_t i = 0u; i < DENSE_D; ++i) {
        dst[i] = quant_q15(col[i], sc);
    }
}

/* Dense symmetric Q15 batch update: unpacks full D*D S_dense into workspace, updates symmetric
 * entries, and requantizes full D*D symmetric matrix S_dense[i*D + j] = S_dense[j*D + i]. */
static void dense_update_batch(
    dense_slda_state_t *st,
    dense_slda_ws_t *ws,
    const float *feats,
    const int32_t *labels,
    uint32_t batch_size
) {
    /* 1. Unpack full D x D dense S_dense (lower triangle into workspace; mirror on writeback) */
    for (uint16_t i = 0u; i < DENSE_D; ++i) {
        const size_t row_d = (size_t)i * DENSE_D;
        const size_t row_p = ((size_t)i * ((size_t)i + 1u)) / 2u;
        for (uint16_t j = 0u; j <= i; ++j) {
            ws->L_buf[row_p + j] = (float)st->S_dense[row_d + j] * st->scale_S;
        }
    }

    /* 2. Chan/Welford class-wise scatter accumulation */
    for (uint16_t c = 0u; c < DENSE_K; ++c) {
        uint32_t m_c = 0u;
        for (uint16_t i = 0u; i < DENSE_D; ++i) ws->tmp_a[i] = 0.0f;
        for (uint32_t n = 0u; n < batch_size; ++n) {
            if (labels[n] == (int32_t)c) {
                const float *z = &feats[(size_t)n * DENSE_D];
                for (uint16_t i = 0u; i < DENSE_D; ++i) ws->tmp_a[i] += z[i];
                m_c++;
            }
        }
        if (m_c == 0u) continue;
        const float inv_mc = 1.0f / (float)m_c;
        for (uint16_t i = 0u; i < DENSE_D; ++i) ws->tmp_b[i] = ws->tmp_a[i] * inv_mc;

        for (uint32_t n = 0u; n < batch_size; ++n) {
            if (labels[n] == (int32_t)c) {
                const float *z = &feats[(size_t)n * DENSE_D];
                for (uint16_t i = 0u; i < DENSE_D; ++i) ws->tmp_c[i] = z[i] - ws->tmp_b[i];
                for (uint16_t i = 0u; i < DENSE_D; ++i) {
                    const float di = ws->tmp_c[i];
                    const size_t row_p = ((size_t)i * ((size_t)i + 1u)) / 2u;
                    for (uint16_t j = 0u; j <= i; ++j) {
                        ws->L_buf[row_p + j] += di * ws->tmp_c[j];
                    }
                }
            }
        }

        const uint32_t n_old = st->counts[c];
        if (n_old > 0u) {
            const float inv_no = 1.0f / (float)n_old;
            const float coeff = ((float)n_old * (float)m_c) / ((float)n_old + (float)m_c);
            const int16_t *col_old = &st->C_proto[(size_t)c * DENSE_D];
            for (uint16_t i = 0u; i < DENSE_D; ++i) {
                float c_old = (float)col_old[i] * st->scale_C[c];
                ws->tmp_c[i] = ws->tmp_b[i] - c_old * inv_no;
                ws->tmp_a[i] = c_old + ws->tmp_a[i];
            }
            for (uint16_t i = 0u; i < DENSE_D; ++i) {
                const float di = coeff * ws->tmp_c[i];
                const size_t row_p = ((size_t)i * ((size_t)i + 1u)) / 2u;
                for (uint16_t j = 0u; j <= i; ++j) {
                    ws->L_buf[row_p + j] += di * ws->tmp_c[j];
                }
            }
        }
        dense_requant_class(st, c, ws->tmp_a);
        st->counts[c] = n_old + m_c;
    }

    st->n_total += batch_size;

    /* 3. Requantize full symmetric D x D dense S_dense */
    float max_a = 1.0e-12f;
    for (size_t k = 0u; k < DENSE_TRI; ++k) {
        float a = fabsf(ws->L_buf[k]);
        if (a > max_a) max_a = a;
    }
    float sc = max_a / 32767.0f;
    st->scale_S = sc;
    for (uint16_t i = 0u; i < DENSE_D; ++i) {
        const size_t row_d = (size_t)i * DENSE_D;
        const size_t row_p = ((size_t)i * ((size_t)i + 1u)) / 2u;
        for (uint16_t j = 0u; j <= i; ++j) {
            int16_t q = quant_q15(ws->L_buf[row_p + j], sc);
            st->S_dense[row_d + j] = q;
            st->S_dense[(size_t)j * DENSE_D + i] = q;
        }
    }
}

static int dense_cholesky(float *L) {
    for (uint16_t i = 0u; i < DENSE_D; ++i) {
        const size_t ri = ((size_t)i * ((size_t)i + 1u)) / 2u;
        for (uint16_t j = 0u; j <= i; ++j) {
            const size_t rj = ((size_t)j * ((size_t)j + 1u)) / 2u;
            float s = L[ri + j];
            for (uint16_t k = 0u; k < j; ++k) s -= L[ri + k] * L[rj + k];
            if (i == j) {
                if (s <= 1.0e-12f) return -1;
                L[ri + i] = sqrtf(s);
            } else {
                L[ri + j] = s / L[rj + j];
            }
        }
    }
    return 0;
}

/* Dense Deep SLDA consolidate: fixed shrinkage eps=1e-4 + packed Cholesky + 100-class solve */
static uint32_t dense_consolidate(dense_slda_state_t *st, dense_slda_ws_t *ws, float *sink_out) {
    const float inv_n = 1.0f / (float)(st->n_total > 0u ? st->n_total : 1u);
    const float sc_n = st->scale_S * inv_n;
    float alpha = st->eps_shrink;
    uint32_t retries = 0u;
    for (retries = 0u; retries < 8u; ++retries) {
        for (uint16_t i = 0u; i < DENSE_D; ++i) {
            const size_t row_d = (size_t)i * DENSE_D;
            const size_t row_p = ((size_t)i * ((size_t)i + 1u)) / 2u;
            for (uint16_t j = 0u; j < i; ++j) {
                ws->L_buf[row_p + j] = (float)st->S_dense[row_d + j] * sc_n;
            }
            ws->L_buf[row_p + i] = (float)st->S_dense[row_d + i] * sc_n + alpha;
        }
        if (dense_cholesky(ws->L_buf) == 0) break;
        alpha *= 4.0f;
    }

    float acc_sink = 0.0f;
    for (uint16_t c = 0u; c < DENSE_K; ++c) {
        if (st->counts[c] == 0u) {
            st->bias[c] = -1.0e9f;
            continue;
        }
        const float inv_nc = st->scale_C[c] / (float)st->counts[c];
        const int16_t *col = &st->C_proto[(size_t)c * DENSE_D];
        for (uint16_t i = 0u; i < DENSE_D; ++i) {
            ws->tmp_a[i] = (float)col[i] * inv_nc;
            ws->tmp_b[i] = ws->tmp_a[i];
        }
        /* Forward substitution L y = mu */
        for (uint16_t i = 0u; i < DENSE_D; ++i) {
            const size_t ri = ((size_t)i * ((size_t)i + 1u)) / 2u;
            float s = ws->tmp_b[i];
            for (uint16_t j = 0u; j < i; ++j) s -= ws->L_buf[ri + j] * ws->tmp_b[j];
            ws->tmp_b[i] = s / ws->L_buf[ri + i];
        }
        /* Backward substitution L^T w = y */
        for (int32_t i = (int32_t)DENSE_D - 1; i >= 0; --i) {
            float s = ws->tmp_b[i];
            for (uint16_t j = (uint16_t)(i + 1); j < DENSE_D; ++j) {
                const size_t rj = ((size_t)j * ((size_t)j + 1u)) / 2u;
                s -= ws->L_buf[rj + (uint16_t)i] * ws->tmp_b[j];
            }
            const size_t ri = ((size_t)i * ((size_t)i + 1u)) / 2u;
            ws->tmp_b[i] = s / ws->L_buf[ri + (uint16_t)i];
        }
        float dot = 0.0f;
        for (uint16_t i = 0u; i < DENSE_D; ++i) dot += ws->tmp_a[i] * ws->tmp_b[i];
        st->bias[c] = -0.5f * dot;
        acc_sink += ws->tmp_b[0];
    }
    *sink_out = acc_sink;
    return retries;
}

static void trig_pin(int level) {
    HAL_GPIO_WritePin(GPIOD, GPIO_PIN_14, level ? GPIO_PIN_SET : GPIO_PIN_RESET);
}

static void quiet_gap_ms(uint32_t ms) {
    trig_pin(0);
    HAL_Delay(ms);
}

int main(void) {
    HAL_Init();
    SystemClock_Config();
    MX_GPIO_Init();
    MX_USART3_UART_Init();
    vcp_printf_init();
    dwt_init();

    HAL_GPIO_WritePin(GPIOB, LD1_Pin | LD2_Pin | LD3_Pin, GPIO_PIN_RESET);
    trig_pin(0);

    printf("\r\n================ [Gate R56-C4: F412ZG Dense Deep SLDA (Dense Q15/Q15) Baseline] ================\r\n");
    printf("Clock: SYSCLK=%lu MHz | D=%u K=%u | Layout=Dense_S[192x192]_Q15 + Q15_C + Packed_Cholesky_WS\r\n",
           (unsigned long)(SystemCoreClock / 1000000u), (unsigned)DENSE_D, (unsigned)DENSE_K);
    printf("[Dense SRAM] sizeof(dense_slda_state_t) = %lu B (%.2f KB) [vs TinyACL Q15/Q15 76676 B (+%.2f KB)]\r\n",
           (unsigned long)sizeof(dense_slda_state_t), (double)sizeof(dense_slda_state_t) / 1024.0,
           (double)(sizeof(dense_slda_state_t) - 76676u) / 1024.0);
    printf("[Dense SRAM] sizeof(dense_slda_ws_t)    = %lu B (%.2f KB)\r\n",
           (unsigned long)sizeof(dense_slda_ws_t), (double)sizeof(dense_slda_ws_t) / 1024.0);

    dense_init(&g_dense_st, 1.0e-4f);

    /* Replay all 4 golden tasks */
    uint32_t off = 0u;
    for (uint32_t t = 0u; t < TINYACL_GOLDEN_NUM_TASKS; ++t) {
        uint32_t n_t = TINYACL_GOLDEN_TASK_SIZES[t];
        dense_update_batch(&g_dense_st, &g_dense_ws,
                           &TINYACL_GOLDEN_TRAIN_FEATS[(size_t)off * DENSE_D],
                           &TINYACL_GOLDEN_TRAIN_LABELS[off], n_t);
        off += n_t;
    }

    const double hz_ms = (double)SystemCoreClock / 1000.0;
    quiet_gap_ms(2000u);

    /* W1: IDLE_WFI (3,000 ms Sleep Baseline, Trigger=PD14 HIGH, ALL LEDs OFF) */
    printf("[DENSE_W1_START] IDLE_WFI (3000 ms)\r\n");
    trig_pin(1);
    {
        const uint32_t t0 = HAL_GetTick();
        const uint32_t c0 = DWT->CYCCNT;
        while ((HAL_GetTick() - t0) < 3000u) { __WFI(); }
        const uint32_t dt = DWT->CYCCNT - c0;
        trig_pin(0);
        printf("[DENSE_W1_END]   IDLE_WFI | dur=%.2f ms\r\n", (double)dt / hz_ms);
    }
    quiet_gap_ms(2000u);

    /* W2: SAMPLE_UPDATE (N=200 -> ~6 s clean INA219 window) */
    printf("[DENSE_W2_START] SAMPLE_UPDATE (N=200)\r\n");
    trig_pin(1);
    const uint32_t c0 = DWT->CYCCNT;
    for (uint32_t r = 0u; r < 200u; ++r) {
        dense_update_batch(&g_dense_st, &g_dense_ws,
                           &TINYACL_GOLDEN_TRAIN_FEATS[(size_t)(r % 48u) * DENSE_D],
                           &TINYACL_GOLDEN_TRAIN_LABELS[r % 48u], 1u);
    }
    const uint32_t cyc_samp_tot = DWT->CYCCNT - c0;
    trig_pin(0);
    const uint32_t cyc_samp = cyc_samp_tot / 200u;
    printf("[Dense DWT] sample_update   = %.2f ms (%lu cyc | N=200 dur=%.2f ms)\r\n",
           (double)cyc_samp / hz_ms, (unsigned long)cyc_samp, (double)cyc_samp_tot / hz_ms);
    quiet_gap_ms(2000u);

    /* W3: BATCH_UPDATE(48) (N=40 batches = 1,920 samples -> ~6 s clean INA219 window) */
    printf("[DENSE_W3_START] BATCH_UPDATE_48 (N=40 batches = 1920 samples)\r\n");
    trig_pin(1);
    const uint32_t c1 = DWT->CYCCNT;
    for (uint32_t r = 0u; r < 40u; ++r) {
        dense_update_batch(&g_dense_st, &g_dense_ws,
                           &TINYACL_GOLDEN_TRAIN_FEATS[0],
                           &TINYACL_GOLDEN_TRAIN_LABELS[0], 48u);
    }
    const uint32_t cyc_b48_tot = DWT->CYCCNT - c1;
    trig_pin(0);
    const uint32_t cyc_batch48 = cyc_b48_tot / 40u;
    printf("[Dense DWT] batch_update(48)= %.2f ms (%lu cyc | %.2f ms/sample | N=40 dur=%.2f ms)\r\n",
           (double)cyc_batch48 / hz_ms, (unsigned long)cyc_batch48,
           (double)cyc_batch48 / (hz_ms * 48.0), (double)cyc_b48_tot / hz_ms);
    quiet_gap_ms(2000u);

    /* W4: CONSOLIDATE (N=15 solves -> ~5.5 s clean INA219 window) */
    volatile float sink = 0.0f;
    uint32_t retries = 0u;
    printf("[DENSE_W4_START] CONSOLIDATE (N=15)\r\n");
    trig_pin(1);
    const uint32_t c2 = DWT->CYCCNT;
    for (uint32_t r = 0u; r < 15u; ++r) {
        float s_loc = 0.0f;
        retries = dense_consolidate(&g_dense_st, &g_dense_ws, &s_loc);
        sink += s_loc;
    }
    const uint32_t cyc_cons_tot = DWT->CYCCNT - c2;
    trig_pin(0);
    const uint32_t cyc_cons = cyc_cons_tot / 15u;
    printf("[Dense DWT] consolidate     = %.2f ms (%lu cyc | retries=%lu | N=15 dur=%.2f ms | sink=%.2f)\r\n",
           (double)cyc_cons / hz_ms, (unsigned long)cyc_cons, (unsigned long)retries,
           (double)cyc_cons_tot / hz_ms, (double)sink);
    quiet_gap_ms(1000u);
    printf("================ [Gate R56-C4 Dense Baseline Complete] ================\r\n");
    printf("  [s]      : Enter Binary VCP Streaming (sentinel for capture)\r\n");

    HAL_GPIO_WritePin(LD1_GPIO_Port, LD1_Pin, GPIO_PIN_SET);
    while (1) { __WFI(); }
}

static void SystemClock_Config(void) {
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
    if (HAL_RCC_OscConfig(&RCC_OscInitStruct) != HAL_OK) Error_Handler();
    RCC_ClkInitStruct.ClockType = RCC_CLOCKTYPE_HCLK | RCC_CLOCKTYPE_SYSCLK | RCC_CLOCKTYPE_PCLK1 | RCC_CLOCKTYPE_PCLK2;
    RCC_ClkInitStruct.SYSCLKSource = RCC_SYSCLKSOURCE_PLLCLK;
    RCC_ClkInitStruct.AHBCLKDivider = RCC_SYSCLK_DIV1;
    RCC_ClkInitStruct.APB1CLKDivider = RCC_HCLK_DIV2;
    RCC_ClkInitStruct.APB2CLKDivider = RCC_HCLK_DIV1;
    if (HAL_RCC_ClockConfig(&RCC_ClkInitStruct, FLASH_LATENCY_3) != HAL_OK) Error_Handler();
}

static void MX_USART3_UART_Init(void) {
    huart3.Instance = USART3;
    huart3.Init.BaudRate = 115200;
    huart3.Init.WordLength = UART_WORDLENGTH_8B;
    huart3.Init.StopBits = UART_STOPBITS_1;
    huart3.Init.Parity = UART_PARITY_NONE;
    huart3.Init.Mode = UART_MODE_TX_RX;
    huart3.Init.HwFlowCtl = UART_HWCONTROL_NONE;
    huart3.Init.OverSampling = UART_OVERSAMPLING_16;
    if (HAL_UART_Init(&huart3) != HAL_OK) Error_Handler();
}

static void MX_GPIO_Init(void) {
    GPIO_InitTypeDef GPIO_InitStruct = {0};
    __HAL_RCC_GPIOB_CLK_ENABLE();
    __HAL_RCC_GPIOD_CLK_ENABLE();
    __HAL_RCC_GPIOH_CLK_ENABLE();
    HAL_GPIO_WritePin(GPIOB, LD1_Pin | LD2_Pin | LD3_Pin, GPIO_PIN_RESET);
    GPIO_InitStruct.Pin = LD1_Pin | LD2_Pin | LD3_Pin;
    GPIO_InitStruct.Mode = GPIO_MODE_OUTPUT_PP;
    GPIO_InitStruct.Pull = GPIO_NOPULL;
    GPIO_InitStruct.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_Init(GPIOB, &GPIO_InitStruct);

    HAL_GPIO_WritePin(GPIOD, GPIO_PIN_14, GPIO_PIN_RESET);
    GPIO_InitStruct.Pin = GPIO_PIN_14;
    HAL_GPIO_Init(GPIOD, &GPIO_InitStruct);
}

void Error_Handler(void) {
    __disable_irq();
    HAL_GPIO_WritePin(LD3_GPIO_Port, LD3_Pin, GPIO_PIN_SET);
    while (1) {}
}
