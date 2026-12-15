# `stm32h7a3_tinyacl` — NUCLEO-H7A3ZI-Q 跨核对照实测工程（TinyACL v3.0）

本工程基于已实机验证的 `stm32/project/sine_model` 完整移植而来，**100% 保留**原工程经过验证的 **280 MHz 时钟树、`PWR_DIRECT_SMPS_SUPPLY` 电源配置、I/D-Cache、MPU 与 USART3（`PD8/PD9`, ST-LINK VCP 115200 8N1）**，移除了不需要的 `X-CUBE-AI` 运行时，直接集成零 `malloc` 纯 C99 **TinyACL v3.0** 引擎（`D=179, K=100`）。

> **安全红线**：`Core/Src/main.c` 中的 `HAL_PWREx_ConfigSupply(PWR_DIRECT_SMPS_SUPPLY)` 已完整保留，**严禁改为 LDO 模式**。

---

## 30 秒上板实测步骤（STM32CubeIDE）

1. 通过 **CN1（ST-LINK USB）** 连接 **NUCLEO-H7A3ZI-Q**。
2. 在 STM32CubeIDE 选择 `File → Open Projects from File System...`，选择目录：
   `d:\Desktop\L-model\tiny-acl\firmware\stm32h7a3_tinyacl`
   （工程名已改为 `stm32h7a3_tinyacl`，与原 `sine_model` 不冲突）。
3. **强烈建议先切换为 `Release` 构建（已预设 `-O3` 与 `-u _printf_float`）**：
   右键工程 → `Build Configurations → Set Active → Release` → `Project → Build Project`。
   > 也可先用 `Debug` 跑通功能，但论文记录 E6 时延数据务必使用 **`Release (-O3)`**！
4. 点击 **Run** 烧录运行，打开 ST-LINK 虚拟串口（**115200 8N1**），按板载复位键 `B2`（或按蓝色用户按键 `B1` 重新触发测试）。

---

## 预期板端现象与串口输出
- **LED 指示**：运行 `E7` 活跃窗口（500 次连续更新）期间 **黄灯 (`LED_YELLOW`) 亮起**；通过全部 Bit-Exact 与 CRC32 自检后 **绿灯 (`LED_GREEN`) 常亮**（失败亮红灯）。
- **串口日志示例**：
  - `[E5 SRAM]`：`state=51336 B (50.13 KB) | workspace=66588 B (65.03 KB) | sum=115.16 KB (<256KB: PASS)`
  - `[E6 DWT]`：输出 280 MHz Cortex-M7 下 `sample_update`、`batch_update(48)`、`consolidate`（QA-OAS + 原地 Cholesky + 100 类求解）与 `predict_one` 的精确 CPU 周期数与毫秒耗时。
  - `[E8 G4/G7]`：`chol_retries=0 | max_rel_err < 1e-4 | top1=32/32 | crc32=PASS`
  - `STM32 Gate Result: PASS`
- **收集 E5 内存表**：构建完成后，把 STM32CubeIDE 控制台末尾打印的 `arm-none-eabi-size`（`text / data / bss / dec`）与串口日志一起贴回即可直接填入论文 Table 4（M7 跨核实测列）！

> **注意**：`Core/Inc/tinyacl_v3_golden.h` 由 `python scripts/export_v3_golden.py --feat-dim 179 --num-classes 100 --out firmware/stm32h7a3_tinyacl/Core/Inc/tinyacl_v3_golden.h` 生成（全部为 `static const`，存放于 2 MB NOR Flash，不占 1 字节 SRAM）。
