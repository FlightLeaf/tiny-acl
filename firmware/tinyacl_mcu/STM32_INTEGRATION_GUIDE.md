# TinyACL v3.0 STM32 裸机上板集成指南（NUCLEO-H7A3ZI-Q & NUCLEO-F412ZG）

本目录中的纯 C99 引擎（**零 `malloc`、零外部依赖**）可直接拖入任意 STM32CubeIDE 工程，同时支持：
- **跨核对照板（现有）**：`NUCLEO-H7A3ZI-Q`（STM32H7A3ZIT6Q, Cortex-M7 @ 280 MHz, USART3 `PD8/PD9` VCP）
- **主目标 ≤256 KB 板（新购）**：`NUCLEO-F412ZG`（STM32F412ZG, Cortex-M4F @ 100 MHz, 256 KB 单一连续 SRAM1 无 CCM）

---

## 1. 需要拷贝进 STM32CubeIDE `Core/Src` 与 `Core/Inc` 的 5 个文件
1. `tinyacl_v3.h` → `Core/Inc/`
2. `tinyacl_v3.c` → `Core/Src/`
3. `tinyacl_stm32_bench.h` → `Core/Inc/`
4. `tinyacl_stm32_bench.c` → `Core/Src/`
5. `tinyacl_v3_golden.h` → `Core/Inc/`（由 `python scripts/export_v3_golden.py --feat-dim 179 --num-classes 100` 生成；该文件全部为 `static const`，自动放入 **NOR Flash**，不占用 1 字节 SRAM！）

---

## 2. 编译与硬件配置红线（必查！）

### A. 通用编译选项（STM32CubeIDE → Project Properties → C/C++ Build → Settings）
- **优化等级**：`-O3`（Release 构建；勿用 `-O0` 测时延！）
- **硬件 FPU**：
  - `NUCLEO-F412ZG`：`-mcpu=cortex-m4 -mfpu=fpv4-sp-d16 -mfloat-abi=hard`
  - `NUCLEO-H7A3ZI-Q`：`-mcpu=cortex-m7 -mfpu=fpv5-d16 -mfloat-abi=hard`
- **宏定义（Preprocessor）**：
  - `TINYACL_MAX_D=179`（`mobilenetv2_tiny`）或 `TINYACL_MAX_D=192`（`tiny_dscnn`）
  - `TINYACL_MAX_K=100`
  - **在 256 KB 的 `NUCLEO-F412ZG` 上开启**：`TINYACL_BENCH_NO_W_RAM`（因为真实部署时分类头 $W$ 按列写入双扇区 NOR Flash，无需在 SRAM 中保存整张 `71.6 KB` 的 `s_W_buf`！这样总静态 SRAM 严格保持在 **`50.1 KB + 65.0 KB = 115.1 KB << 256 KB`**！）
- **链接器**：开启 `-lm`（标准数学库 `sqrtf / nearbyintf`）以及 `-u _printf_float`（允许串口打印浮点）。

### B. 开发板专属硬件红线
- **NUCLEO-H7A3ZI-Q**：`SystemClock_Config` 中**严禁修改 `PWR_DIRECT_SMPS_SUPPLY`**，否则复位后 ST-LINK 会失联！
- **NUCLEO-F412ZG + INA219（E7 能耗实测）**：拔掉 `IDD`（JP6）跳线帽串联 INA219（0.1 Ω 分流），通过 GPIO 触发引脚（如 `PB0` 绿灯引脚）标记活跃窗口起止，设置 `energy_repeats = 500`（或 `1000`），积分后除以 `N` 得活跃 µJ/update。

---

## 3. `main.c` 最小调用示例（约 15 行代码）

```c
#include "tinyacl_stm32_bench.h"
#include <string.h>

extern UART_HandleTypeDef huart3; /* NUCLEO-H7A3ZI-Q / F412ZG 默认 ST-LINK VCP (115200 8N1) */

static void uart_print_cb(const char *s) {
    HAL_UART_Transmit(&huart3, (const uint8_t *)s, (uint16_t)strlen(s), HAL_MAX_DELAY);
}

static void energy_gpio_cb(int level) {
    HAL_GPIO_WritePin(LD1_GPIO_Port, LD1_Pin, level ? GPIO_PIN_SET : GPIO_PIN_RESET);
}

/* 在 main() 完成 HAL_Init() / SystemClock_Config() / MX_USART3_UART_Init() 后调用： */
tinyacl_bench_result_t bench_res;
tinyacl_run_stm32_benchmark(
    SystemCoreClock,  /* F412ZG=100000000u, H7A3=280000000u */
    uart_print_cb,
    energy_gpio_cb,
    500u,             /* E7 活跃窗口重复 500 次（仅测 E5/E6/E8 时可填 0u） */
    &bench_res
);
```

烧录后打开 ST-LINK 虚拟串口（**115200 8N1**），按板载复位键 `B2`，即可看到 `[E5 SRAM]`、`[E6 DWT]`、`[E8 G4/G7]`、`[E7 INA219]` 与 `STM32 Gate Result: PASS` 完整日志，同时通过 `arm-none-eabi-size` 与 `.map` 文件即可直接获取 E5 内存硬审计表。
