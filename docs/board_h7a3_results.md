# NUCLEO-H7A3ZI-Q 真机实测记录（TinyACL v3.0 — Phase P0 首测 & Phase P2 全闭环）

> **最新实测日期**：2026-12-15 20:01 CST（Phase P2 零 W-RAM + 真 Bank-2 双扇区 Flash + 10 任务真实 CIFAR-100 `E8-Full` 全项 PASS）  
> **硬件平台**：ST NUCLEO-H7A3ZI-Q（`STM32H7A3ZIT6Q`, Rev Z, Cortex-M7 @ **280 MHz**, FPv5-D16 hard-float, I/D-Cache 开启, MPU Region 1 Non-Cacheable on Bank 2, **`PWR_DIRECT_SMPS_SUPPLY`**, 3.27 V）  
> **工程路径**：`firmware/stm32h7a3_tinyacl`  
> **构建配置**：STM32CubeIDE **Release (`-O3`)**，`0 errors, 0 warnings`（`-DTINYACL_MAX_D=179 -DTINYACL_MAX_K=100 -DTINYACL_PROTO_BITS=7 -DTINYACL_BENCH_NO_W_RAM -DTINYACL_ENABLE_E8_REAL_STREAM`）  
> **原始串口与构建日志留档**：
> - Phase P0 首测（带 RAM `s_W_buf`）：[logs/h7a3_serial_raw_20261215.log](logs/h7a3_serial_raw_20261215.log)
> - **Phase P2 全闭环（真 Bank-2 Flash XIP + 栈水位 + 真实 10 任务 `E8-Full`）**：[logs/h7a3_p2_serial_raw_20261215.log](logs/h7a3_p2_serial_raw_20261215.log)

---

## 1. Phase P2 静态内存与真实 `0xA5` 栈涂色水位线（E5 实测）

通过开启 `-DTINYACL_BENCH_NO_W_RAM`，`71,600 B` 的 `s_W_buf` 从 SRAM 彻底移除，分类器权重 `W` 按列流式写入 Bank 2 NOR Flash 并直接通过 XIP 读取推理：

| 内存段（`arm-none-eabi-size stm32h7a3_tinyacl.elf`） | 首测 (带 `s_W_buf`) | **Phase P2 (零 W-RAM Flash XIP)** | 工程解读 |
| :--- | ---: | ---: | :--- |
| **Flash (`text + data`)** | `205,352 B` (200.54 KB) | **`768,080 B` (750.08 KB)** | 含 539.1 KB 真实 CIFAR-100 100 类 INT8 特征流（Bank 1 `<1024 KB`，Bank 2 完全独立） |
| **Static RAM (`data + bss`)** | `194,644 B` (190.08 KB) | **`123,148 B` (120.26 KB)** | **实测直降 `71,496 B`（`-69.82 KB`）**，零动态堆分配（`malloc = 0 B`） |
| ↳ `tinyacl_state_t`（持久状态） | `51,336 B` (50.13 KB) | **`51,336 B` (50.13 KB)** | 打包下三角 `Q15` $S$（31.5 KB）+ 每类 `Q7` $C$（17.5 KB）+ 计数/缩放/偏置 |
| ↳ `tinyacl_workspace_t`（Cholesky 工作区） | `66,588 B` (65.03 KB) | **`66,588 B` (65.03 KB)** | 原地打包下三角 `FP32` $L$ + 3 列暂存向量（与前向 Arena 时分复用） |
| ↳ `s_W_buf[100×179]`（W 矩阵 RAM 缓冲） | `71,600 B` (69.92 KB) | **`0 B` (0.00 KB)** | **彻底清零！直接由 Bank-2 NOR Flash XIP 读取** |
| ↳ HAL / BSP / Bank-2 句柄杂项 | `5,120 B` (5.00 KB) | **`5,224 B` (5.10 KB)** | 含 `tinyacl_flash_h7_ctx_t` 统计句柄 |
| **实测 `0xA5` 调用栈峰值水位线（E5 Stack）** | 未测 | **`864 B` (0.84 KB)**（Run 2: `863 B`） | 覆盖 `update_batch → flash_consolidate_and_commit → predict_one` 全调用链 |
| **总实测 RAM（含实测调用栈 / 含保守 8 KB 系统栈）** | — | **`121.10 KB` / `128.26 KB`** | **严格 `< 256 KB`（占 256 KB STM32F412ZG SRAM1 仅 `47.3%–50.1%`！）** |

---

## 2. Phase P2 真实 `DWT->CYCCNT` 算子时延与 Bank-2 NOR Flash 实测（E6 / E7）

| 操作阶段（280 MHz Cortex-M7, Release `-O3`） | Run 1 实测 | Run 2 实测 | 工程解读 / 系统协同权衡 |
| :--- | :---: | :---: | :--- |
| **`predict_head`（RAM-W 对照，首测）** | `56,825 cyc` (`0.2029 ms`) | `56,819 cyc` (`0.2029 ms`) | 100 类分类头从 SRAM 读取 `W`（占 `71.6 KB` RAM） |
| **`predict_head`（Bank-2 Flash XIP，Phase P2）** | **`91,434 cyc` (`0.3266 ms`)** | **`91,441 cyc` (`0.3266 ms`)** | **零 W-RAM！仅多 `0.124 ms` 延迟即省下 `71.6 KB` 宝贵片上 SRAM** |
| **`sample_update`（单样本流式更新）** | `1,651,001 cyc` (**`5.896 ms`**) | `1,651,209 cyc` (**`5.897 ms`**) | 每次单独解包/重压缩全部 `16,110` 个 `Q15` 元素 |
| **`batch_update(48)`（48 样本微批更新）** | `10,080,704 cyc` (**`36.003 ms`**) | `10,084,913 cyc` (**`36.018 ms`**) | **均摊 `0.750 ms/样本`**（相对逐样本提速 **7.86×**） |
| **`update_batch_i8(200)`（真实 INT8 200 样本）** | **`123.1 ms`** | **`123.1 ms`** | **均摊仅 `0.616 ms/样本`**，零额外 float 批缓冲 SRAM |
| **`consolidate`（纯计算：QA-OAS + 原地 Cholesky + 100 类求解）** | `22,562,538 cyc` (**`80.580 ms`**) | `22,564,072 cyc` (**`80.586 ms`**) | 纯数值巩固 `< 81 ms`，`chol_retries = 0` |
| **真 Bank-2 NOR Flash 扇区擦除（24×8 KB = 192 KB）** | **`55.29–55.32 ms`** | **`55.28–55.31 ms`** | `~2.30 ms / 8 KB 扇区`，`err = 0x00000000` |
| **真 Bank-2 NOR Flash 编程（`122,976 B`, 128-bit Flashword）** | **`167.79–167.91 ms`** | **`167.87–167.92 ms`** | 实测写入吞吐 `~733 KB/s`，`err = 0x00000000` |
| **完整原子提交（擦除 + 巩固 + 流式写 Flash + CRC32 校验）** | `341.1 → 455.4 ms` (10→100 类) | `341.1 → 455.5 ms` | 含双扇区 Bank A/B 切换与掉电原子 `commit_magic` |
| **`E7 活跃窗口`（500 次连续更新，待接 INA219）** | `2948.15 ms` (`5.896 ms/次`) | `2947.92 ms` (`5.896 ms/次`) | 两次重复性误差 `< 0.008%` |

> **跨硬件复位非易失持久化实证**：固件烧录重启后首次抓包即从 `Gen 13` 开始递增（自动从 Bank 2 恢复了上电首轮提交的 `Gen 12`），历经 2 轮完整测试连续执行 **`Gen 13 → Gen 36` 共 24 次 Bank-2 真 Flash 擦写切换**（总计擦除 A/B 各 12 次、编程 `2.95 MB`），全程 `HAL_FLASH_GetError() == 0x00000000`！

---

## 3. Gate G7a（合成 Bit-Exact）与 `E8-Full`（真实 10 任务 CIFAR-100 全片上闭环）

### 3.1 Gate G7a（零 W-RAM Flash XIP 校验）
- `alpha_eff = 7.059311e-05`（PyTorch: `7.059315e-05`）| `chol_retries = 0` | **`max_rel_err = 8.173661e-06`** | **`top1 = 32/32`** | `XIP = PASS` | `PingPong = PASS`

### 3.2 `E8-Full`：真实 10 任务 CIFAR-100 端到端板载持续学习流（`MobileNetV2-Tiny W8A8`, `D=179, K=100`, `2,000` 训 / `1,000` 测）

| Task | 活跃 Flash 槽位与代际 (Run 1 / Run 2) | `alpha_eff` | Cholesky 重试 | **H7A3 真机 `Acc_t` (%)** | PyTorch `Acc_t` (%) | 误差 `|Δ|` | `update(200)` / `commit` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **T0** (10 类) | `Slot A` (`Gen 15 / 27`) | `3.074e-04` | `0` | **80.00%** | 80.00% | `0.00 pp` | `123.1 ms` / `341.1 ms` |
| **T1** (20 类) | `Slot B` (`Gen 16 / 28`) | `1.566e-04` | `0` | **80.00%** | 80.00% | `0.00 pp` | `123.1 ms` / `353.8 ms` |
| **T2** (30 类) | `Slot A` (`Gen 17 / 29`) | `1.077e-04` | `0` | **79.67%** | 79.67% | `0.00 pp` | `123.1 ms` / `366.6 ms` |
| **T3** (40 类) | `Slot B` (`Gen 18 / 30`) | `8.231e-05` | `0` | **76.50%** | 76.50% | `0.00 pp` | `123.1 ms` / `379.2 ms` |
| **T4** (50 类) | `Slot A` (`Gen 19 / 31`) | `6.584e-05` | `0` | **74.40%** | 74.40% | `0.00 pp` | `123.1 ms` / `392.1 ms` |
| **T5** (60 类) | `Slot B` (`Gen 20 / 32`) | `5.739e-05` | `0` | **67.17%** | 67.17% | `0.00 pp` | `123.1 ms` / `404.6 ms` |
| **T6** (70 类) | `Slot A` (`Gen 21 / 33`) | `5.070e-05` | `0` | **60.00%** | 59.86% | `0.14 pp`* | `123.1 ms` / `417.5 ms` |
| **T7** (80 类) | `Slot B` (`Gen 22 / 34`) | `4.555e-05` | `0` | **54.00%** | 54.00% | `0.00 pp` | `123.1 ms` / `430.0 ms` |
| **T8** (90 类) | `Slot A` (`Gen 23 / 35`) | `4.146e-05` | `0` | **50.11%** | 50.11% | `0.00 pp` | `123.1 ms` / `442.8 ms` |
| **T9** (100 类) | `Slot B` (`Gen 24 / 36`) | `3.823e-05` | `0` | **46.20%** | 46.20% | `0.00 pp` | `123.1 ms` / `455.4 ms` |
| **总评 (AIA / Last)** | **10× A/B Ping-Pong: PASS** | — | **`0`** | **`66.80% / 46.20%`** | `66.79% / 46.20%` | **`0.014 / 0.000 pp`** | **冷启动擦空 RAM 恢复 `46.20%` (PASS)** |

> `*` T6 仅 1 个样本（`1/700 = 0.14%`）因 ARM Cortex-M7 硬件融合乘加（FMA）舍入边界差异反而比 PyTorch 多答对 1 题；两轮独立上板运行完全逐位复现。
