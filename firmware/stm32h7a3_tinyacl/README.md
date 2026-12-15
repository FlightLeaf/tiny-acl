# `stm32h7a3_tinyacl` — NUCLEO-H7A3ZI-Q 真机验证工程（TinyACL v3.0 Phase P2）

本工程基于 `stm32/project/sine_model` 完整移植而来，**100% 保留**原工程经过验证的 **280 MHz 时钟树、`PWR_DIRECT_SMPS_SUPPLY` 电源配置、I/D-Cache 与 USART3（`PD8/PD9`, ST-LINK VCP 115200 8N1）**，并在 Phase P2 升级集成：
- **真 Bank-2 双扇区 A/B Ping-Pong NOR Flash 驱动**（[`tinyacl_flash_h7.{h,c}`](Core/Src/tinyacl_flash_h7.c)）：Slot A `0x08180000` / Slot B `0x081C0000`（Bank 2 各 192 KB，128-bit Flashword 编程 + MPU Region 1 Non-Cacheable 避开 M7 Write-Back D-Cache 陷阱 + 真实擦写周期计时）；
- **零 W-RAM XIP 模式（`-DTINYACL_BENCH_NO_W_RAM`）**：彻底移除 `71.6 KB` `s_W_buf` 静态数组，`.bss` 降至 **`~122 KB`**，推理直接从 Bank 2 Flash XIP 读取分类头 `W`；
- **`0xA5` 栈涂色水位线探针**：直接输出 TinyACL 调用链的实测峰值栈字节数；
- **真实 10 任务 CIFAR-100 `E8-Full`（`-DTINYACL_ENABLE_E8_REAL_STREAM`）**：使用冻结 INT8 `MobileNetV2-Tiny` 真实提取的 100 类特征流（`2,000` 训 / `1,000` 测，`539.1 KB` Bank-1 `.rodata`），在 MCU 上连续完成 10 次真实任务增量更新 + 10 次 Bank-2 A/B Flash 切换提交 + XIP 测试 + 冷启动掉电恢复验证！

> **安全红线**：`Core/Src/main.c` 中的 `HAL_PWREx_ConfigSupply(PWR_DIRECT_SMPS_SUPPLY)` 已完整保留，**严禁改为 LDO 模式**。

---

## Phase P2 上板实测步骤（STM32CubeIDE）

1. 在 STM32CubeIDE Project Explorer 右键 `stm32h7a3_tinyacl` → **Refresh (`F5`)**，确保新文件 `tinyacl_flash_h7.c` 与 `tinyacl_e8_real_data.c` 已出现在 `Core/Src/`。
2. 确认当前活动构建配置为 **`Release`（`-O3`）**：右键工程 → `Build Configurations → Set Active → Release`。
3. 执行 **`Project → Clean...`** 后点击 **`Build Project`**（注意核对控制台末尾 `arm-none-eabi-size`：`.text` 约 `~750 KB < 1024 KB` Bank 1，`.bss` 应从旧版 `194 KB` 降至 **`~122 KB`**！）。
4. 连接 **NUCLEO-H7A3ZI-Q** 并点击 **Run** 烧录运行；打开 ST-LINK 虚拟串口（**115200 8N1**），等待约 8–10 秒完成全部测试（Gate G7a + 500× E7 窗口 + 10-Task E8-Full）。

---

## 预期板端现象与串口输出
- **LED 指示**：`E7` 500 次活跃窗口期间 **黄灯 (`LED_YELLOW`) 亮起**；Gate G7a 与 10 任务 `E8-Full` 全部通过后 **绿灯 (`LED_GREEN`) 常亮**（任一失败亮红灯）。
- **串口日志核心段落**：
  1. `[E5 SRAM]` + `[E5/E7 FLASH]` + `[E5 STACK]`：输出 `state=50.13 KB`, `workspace=65.03 KB`, `W_mode=NOR_FLASH_XIP (0 B W RAM)`, Bank 2 A/B Commit `XIP=PASS | PingPong=PASS` 与实测栈水位线；
  2. `[H7A3 Bank2 Flash G7a]`：真实 Bank-2 NOR Flash 平均擦除与编程毫秒耗时；
  3. `[E8-Full: Real 10-Task CIFAR-100 On-Board Stream]`：逐任务打印 `T0..T9`（Slot A/B 交替 `Gen 3..12`、`MCU Acc` vs `PT Acc`、`upd ms`、`commit ms`），最终输出 `AIA≈66.79% (PT=66.79%) | Last≈46.20% (PT=46.20%) | ColdBootRecovery PASS | E8-Full Real CIFAR-100 Gate: PASS`！
