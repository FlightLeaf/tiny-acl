/*
 * TinyACL v3.0 — INA219 High-Precision External Energy Meter on NUCLEO-H7A3ZI-Q
 *
 * Hardware target: LingzhiLab / standard INA219 breakout (R100 = 0.100 Ohm shunt,
 * default 7-bit I2C address 0x40, onboard 10 kOhm SDA/SCL pull-ups).
 *
 * Uses exact DWT microsecond open-drain Soft-I2C on PB8 (D15=SCL) & PB9 (D14=SDA)
 * and polls trigger pin PD14 (D10) from NUCLEO-F412ZG.
 * Reads raw Shunt Voltage (Reg 0x01, 10 uV/LSB) and Bus Voltage (Reg 0x02, 4 mV/LSB)
 * directly in double precision with PGA = /1 (+-40 mV -> 0.10 mA/LSB, +-400 mA FS)
 * and 8-sample hardware ADC averaging (4.26 ms/channel).
 */
#include "ina219_meter_h7.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include "main.h"

extern __IO uint32_t BspButtonState;

#define INA219_ADDR_7BIT       (0x40u)
#define INA219_REG_CONFIG      (0x00u)
#define INA219_REG_SHUNT_V     (0x01u)
#define INA219_REG_BUS_V       (0x02u)

/* Config = 0x05DF:
 *   BRNG = 0 (16 V bus full-scale)
 *   PG   = 00 (+-40 mV shunt PGA /1 -> 0.10 mA/LSB on R100=0.100 Ohm!)
 *   BADC = 1011 (12-bit, 8-sample average, 4.26 ms)
 *   SADC = 1011 (12-bit, 8-sample average, 4.26 ms)
 *   MODE = 111 (Shunt and Bus, continuous)
 */
#define INA219_CFG_HIGH_SNR    (0x05DFu)
#define INA219_R_SHUNT_OHM     (0.100)

/* NUCLEO-H7A3ZI-Q Arduino Zio pins (UM2408) */
#define I2C_SCL_PORT           GPIOB
#define I2C_SCL_PIN            GPIO_PIN_8   /* D15 (CN7-2) */
#define I2C_SDA_PORT           GPIOB
#define I2C_SDA_PIN            GPIO_PIN_9   /* D14 (CN7-4) */
#define TRIG_PORT              GPIOD
#define TRIG_PIN               GPIO_PIN_14  /* D10 (CN7-16) */

static void meter_dwt_init(void) {
    CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
    DWT->LAR = 0xC5ACCE55u;
    DWT->CYCCNT = 0u;
    DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;
}

static void delay_us(uint32_t us) {
    const uint32_t ticks = us * (SystemCoreClock / 1000000u);
    const uint32_t t0 = DWT->CYCCNT;
    while ((DWT->CYCCNT - t0) < ticks) {
        __NOP();
    }
}

static inline void scl_high(void) { HAL_GPIO_WritePin(I2C_SCL_PORT, I2C_SCL_PIN, GPIO_PIN_SET); }
static inline void scl_low(void)  { HAL_GPIO_WritePin(I2C_SCL_PORT, I2C_SCL_PIN, GPIO_PIN_RESET); }
static inline void sda_high(void) { HAL_GPIO_WritePin(I2C_SDA_PORT, I2C_SDA_PIN, GPIO_PIN_SET); }
static inline void sda_low(void)  { HAL_GPIO_WritePin(I2C_SDA_PORT, I2C_SDA_PIN, GPIO_PIN_RESET); }
static inline int  sda_read(void) { return (HAL_GPIO_ReadPin(I2C_SDA_PORT, I2C_SDA_PIN) == GPIO_PIN_SET) ? 1 : 0; }
static inline int  trig_read(void){ return (HAL_GPIO_ReadPin(TRIG_PORT, TRIG_PIN) == GPIO_PIN_SET) ? 1 : 0; }

static void i2c_gpio_init(void) {
    GPIO_InitTypeDef g = {0};
    __HAL_RCC_GPIOB_CLK_ENABLE();
    __HAL_RCC_GPIOD_CLK_ENABLE();

    /* Release I2C lines HIGH (open-drain) */
    HAL_GPIO_WritePin(I2C_SCL_PORT, I2C_SCL_PIN, GPIO_PIN_SET);
    HAL_GPIO_WritePin(I2C_SDA_PORT, I2C_SDA_PIN, GPIO_PIN_SET);

    g.Pin   = I2C_SCL_PIN | I2C_SDA_PIN;
    g.Mode  = GPIO_MODE_OUTPUT_OD;
    g.Pull  = GPIO_PULLUP;
    g.Speed = GPIO_SPEED_FREQ_MEDIUM;
    HAL_GPIO_Init(GPIOB, &g);

    /* Trigger input from F412ZG PD14 (D10) with weak pulldown so floating wire reads LOW */
    g.Pin   = TRIG_PIN;
    g.Mode  = GPIO_MODE_INPUT;
    g.Pull  = GPIO_PULLDOWN;
    g.Speed = GPIO_SPEED_FREQ_LOW;
    HAL_GPIO_Init(TRIG_PORT, &g);
}

static void i2c_start(void) {
    sda_high(); scl_high(); delay_us(5u);
    sda_low();  delay_us(5u);
    scl_low();  delay_us(5u);
}

static void i2c_stop(void) {
    sda_low();  delay_us(5u);
    scl_high(); delay_us(5u);
    sda_high(); delay_us(5u);
}

static int i2c_write_byte(uint8_t byte) {
    for (int bit = 7; bit >= 0; --bit) {
        if ((byte & (1u << bit)) != 0u) sda_high(); else sda_low();
        delay_us(3u);
        scl_high(); delay_us(5u);
        scl_low();  delay_us(2u);
    }
    sda_high(); /* Release SDA for ACK */
    delay_us(3u);
    scl_high(); delay_us(5u);
    int ack = (sda_read() == 0) ? 1 : 0;
    scl_low();  delay_us(3u);
    return ack;
}

static uint8_t i2c_read_byte(int send_ack) {
    uint8_t val = 0u;
    sda_high();
    for (int bit = 7; bit >= 0; --bit) {
        delay_us(3u);
        scl_high(); delay_us(5u);
        if (sda_read()) {
            val |= (uint8_t)(1u << bit);
        }
        scl_low();  delay_us(2u);
    }
    if (send_ack) sda_low(); else sda_high();
    delay_us(3u);
    scl_high(); delay_us(5u);
    scl_low();  delay_us(2u);
    sda_high();
    return val;
}

static int ina219_write_reg(uint8_t reg, uint16_t val) {
    i2c_start();
    if (!i2c_write_byte((uint8_t)(INA219_ADDR_7BIT << 1))) { i2c_stop(); return -1; }
    if (!i2c_write_byte(reg))                              { i2c_stop(); return -2; }
    if (!i2c_write_byte((uint8_t)(val >> 8)))              { i2c_stop(); return -3; }
    if (!i2c_write_byte((uint8_t)(val & 0xFFu)))           { i2c_stop(); return -4; }
    i2c_stop();
    return 0;
}

static int ina219_read_reg(uint8_t reg, uint16_t *out) {
    i2c_start();
    if (!i2c_write_byte((uint8_t)(INA219_ADDR_7BIT << 1))) { i2c_stop(); return -1; }
    if (!i2c_write_byte(reg))                              { i2c_stop(); return -2; }
    i2c_start();
    if (!i2c_write_byte((uint8_t)((INA219_ADDR_7BIT << 1) | 1u))) { i2c_stop(); return -3; }
    uint8_t msb = i2c_read_byte(1);
    uint8_t lsb = i2c_read_byte(0);
    i2c_stop();
    *out = (uint16_t)(((uint16_t)msb << 8) | (uint16_t)lsb);
    return 0;
}

static int ina219_read_vi(double *v_bus_v, double *i_ma, double *p_mw) {
    uint16_t raw_shunt_u16 = 0u;
    uint16_t raw_bus_u16   = 0u;
    if (ina219_read_reg(INA219_REG_SHUNT_V, &raw_shunt_u16) != 0) return -1;
    if (ina219_read_reg(INA219_REG_BUS_V,   &raw_bus_u16)   != 0) return -2;

    int16_t raw_shunt = (int16_t)raw_shunt_u16;
    uint16_t bus_cnt  = (uint16_t)(raw_bus_u16 >> 3);

    double v_shunt_mv = (double)raw_shunt * 0.01;         /* 10 uV/LSB = 0.01 mV/LSB */
    double v_bus      = (double)bus_cnt * 0.004;          /* 4 mV/LSB = 0.004 V/LSB */
    double current_ma = v_shunt_mv / INA219_R_SHUNT_OHM;  /* mV / Ohm = mA */
    double power_mw   = v_bus * current_ma;

    *v_bus_v = v_bus;
    *i_ma    = current_ma;
    *p_mw    = power_mw;
    return 0;
}

typedef struct {
    const char *name;
    uint32_t    ops;
    const char *op_unit;
} e7_win_meta_t;

static const e7_win_meta_t E7_WINDOWS[7] = {
    { "W1_IDLE_WFI",          1u,    "win"    },
    { "W2_IDLE_SPIN",         1u,    "win"    },
    { "W3_SAMPLE_UPDATE",     500u,  "sample" },
    { "W4_BATCH_UPDATE_48",   2400u, "sample" },
    { "W5_CONSOLIDATE",       20u,   "solve"  },
    { "W6_PREDICT_HEAD_XIP",  2000u, "pred"   },
    { "W7_FLASH_AB_COMMIT",   4u,    "commit" }
};

void ina219_h7_meter_run_forever(void) {
    meter_dwt_init();
    i2c_gpio_init();

    BSP_LED_Off(LED_GREEN);
    BSP_LED_Off(LED_YELLOW);
    BSP_LED_Off(LED_RED);

    printf("\r\n================ [NUCLEO-H7A3ZI-Q: INA219 Precision Energy Meter] ================\r\n");
    printf("I2C: PB8(D15)=SCL, PB9(D14)=SDA (addr 0x40, R_shunt=0.100 Ohm, PGA=+-40mV, 8-avg)\r\n");
    printf("Trigger In: PD14(D10) <-- Connect to F412ZG PD14(D10) + shared GND\r\n");

    /* Wait until INA219 responds on 0x40 */
    while (1) {
        if (ina219_write_reg(INA219_REG_CONFIG, INA219_CFG_HIGH_SNR) == 0) {
            uint16_t cfg_rb = 0u;
            if (ina219_read_reg(INA219_REG_CONFIG, &cfg_rb) == 0 && cfg_rb == INA219_CFG_HIGH_SNR) {
                printf("[INA219] Detected @ 0x40 | Config=0x%04X (PASS!)\r\n", (unsigned)cfg_rb);
                BSP_LED_On(LED_GREEN);
                break;
            }
        }
        BSP_LED_Toggle(LED_RED);
        printf("[INA219] Not responding @ 0x40! Check 3V3, GND, D15(SCL), D14(SDA)...\r\n");
        HAL_Delay(1000u);
    }
    BSP_LED_Off(LED_RED);

    /* Wait 20 ms for first 8-avg conversion, print live check */
    HAL_Delay(25u);
    double v0 = 0.0, i0 = 0.0, p0 = 0.0;
    if (ina219_read_vi(&v0, &i0, &p0) == 0) {
        printf("[INA219 Live] V_bus=%.4f V | I=%.3f mA | P=%.3f mW | Trig(D10)=%d\r\n",
               v0, i0, p0, trig_read());
        if (i0 < -0.2) {
            printf("  [HINT] Current is negative (%.2f mA): swap INA219 Vin+ and Vin-!\r\n", i0);
        }
    }
    printf("Waiting for F412ZG E7 trigger pulses on D10 (press H7A3 USER B1 to reset window counter)...\r\n");

    uint32_t win_idx = 0u;
    double p_idle_wfi_mw  = 0.0;
    double p_idle_spin_mw = 0.0;
    uint32_t last_live_ms = HAL_GetTick();

    while (1) {
        /* Press H7A3 USER button (B1) to reset window index back to W1 before a fresh run */
        if (BspButtonState == BUTTON_PRESSED) {
            BspButtonState = BUTTON_RELEASED;
            win_idx = 0u;
            p_idle_wfi_mw = 0.0;
            p_idle_spin_mw = 0.0;
            printf("\r\n[INA219] Window counter reset -> ready for W1_IDLE_WFI!\r\n");
        }

        /* Standby heartbeat every 2 seconds while trigger is LOW */
        if (trig_read() == 0) {
            if ((HAL_GetTick() - last_live_ms) >= 2000u) {
                last_live_ms = HAL_GetTick();
                double vv = 0.0, ii = 0.0, pp = 0.0;
                if (ina219_read_vi(&vv, &ii, &pp) == 0) {
                    printf("[Standby] V=%.4f V | I=%6.3f mA | P=%7.3f mW | next=W%lu\r\n",
                           vv, ii, pp, (unsigned long)(win_idx + 1u));
                }
            }
            HAL_Delay(2u);
            continue;
        }

        /* Rising edge detected! Debounce 2 ms to ignore wiring glitches */
        HAL_Delay(2u);
        if (trig_read() == 0) {
            continue;
        }

        BSP_LED_On(LED_YELLOW);
        const uint32_t t_start_ms = HAL_GetTick();
        uint64_t n_samp = 0u;
        double sum_v = 0.0, sum_i = 0.0, sum_i2 = 0.0, sum_p = 0.0;

        /* Integrate while trigger stays HIGH (~115 Hz aligned with 8.5 ms INA219 conversion) */
        while (trig_read() == 1) {
            double vv = 0.0, ii = 0.0, pp = 0.0;
            if (ina219_read_vi(&vv, &ii, &pp) == 0) {
                sum_v  += vv;
                sum_i  += ii;
                sum_i2 += ii * ii;
                sum_p  += pp;
                n_samp++;
            }
            HAL_Delay(8u);
        }

        const uint32_t dur_ms = HAL_GetTick() - t_start_ms;
        BSP_LED_Off(LED_YELLOW);

        if (n_samp == 0u || dur_ms < 50u) {
            continue;
        }

        const double dur_s   = (double)dur_ms / 1000.0;
        const double mean_v  = sum_v / (double)n_samp;
        const double mean_i  = sum_i / (double)n_samp;
        const double var_i   = (sum_i2 / (double)n_samp) - (mean_i * mean_i);
        const double std_i   = (var_i > 0.0) ? sqrt(var_i) : 0.0;
        const double mean_p  = sum_p / (double)n_samp;
        const double e_tot_mj = mean_p * dur_s; /* mW * s = mJ */

        const char *wname = (win_idx < 7u) ? E7_WINDOWS[win_idx].name : "W_EXTRA";
        const uint32_t ops = (win_idx < 7u) ? E7_WINDOWS[win_idx].ops : 1u;
        const char *unit   = (win_idx < 7u) ? E7_WINDOWS[win_idx].op_unit : "win";

        if (win_idx == 0u) {
            p_idle_wfi_mw = mean_p;
        } else if (win_idx == 1u) {
            p_idle_spin_mw = mean_p;
        }

        const double e_dyn_wfi_mj  = (mean_p - p_idle_wfi_mw)  * dur_s;
        const double e_dyn_spin_mj = (mean_p - p_idle_spin_mw) * dur_s;

        printf("[INA219 %s] dur=%lu ms | N=%lu | V=%.4f V | I=%.3f+/-%.3f mA | P=%.3f mW | E_tot=%.3f mJ\r\n",
               wname, (unsigned long)dur_ms, (unsigned long)n_samp,
               mean_v, mean_i, std_i, mean_p, e_tot_mj);

        if (win_idx >= 2u && win_idx < 7u) {
            printf("    -> Per-%s: E_tot=%.4f mJ (%.2f uJ) | E_dyn_vs_WFI=%.4f mJ (%.2f uJ) | E_dyn_vs_SPIN=%.4f mJ (%.2f uJ)\r\n",
                   unit,
                   e_tot_mj / (double)ops,        (e_tot_mj * 1000.0) / (double)ops,
                   e_dyn_wfi_mj / (double)ops,    (e_dyn_wfi_mj * 1000.0) / (double)ops,
                   e_dyn_spin_mj / (double)ops,   (e_dyn_spin_mj * 1000.0) / (double)ops);
        }

        win_idx++;
        if (win_idx == 7u) {
            printf("================ [All 7 E7 Windows Captured! Resetting counter to W1] ================\r\n");
            win_idx = 0u;
        }
        last_live_ms = HAL_GetTick();
    }
}
