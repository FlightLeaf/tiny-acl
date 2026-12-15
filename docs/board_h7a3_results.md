# NUCLEO-H7A3ZI-Q 真机实测记录（TinyACL v3.0 — Phase P0 首测 & Phase P2 全闭环）

> **最新实测日期**：2026-12-15 21:42 CST（Phase P2 + Round 2 Gate D 三配置全真机矩阵 PASS：`D=179 Q15/Q7`、`D=192 Q15/Q7`、`D=192 Q15/Q15`）  
> **硬件平台**：ST NUCLEO-H7A3ZI-Q（`STM32H7A3ZIT6Q`, Rev Z, Cortex-M7 @ **280 MHz**, FPv5-D16 hard-float, I/D-Cache 开启, MPU Region 1 Non-Cacheable on Bank 2, **`PWR_DIRECT_SMPS_SUPPLY`**, 3.27 V）  
> **工程路径**：`firmware/stm32h7a3_tinyacl`  
> **构建配置**：STM32CubeIDE **Release (`-O3`)**，`0 errors, 0 warnings`（通过 `TINYACL_MAX_D` / `TINYACL_PROTO_BITS` 宏自动分发 3 份独立提交的 Gate A Golden 头文件并启用编译期 `#error` 防错守卫）  
> **原始串口与构建日志留档**：
> - Phase P0 首测（带 RAM `s_W_buf`, `D=179 Q15/Q7`）：[logs/h7a3_serial_raw_20261215.log](logs/h7a3_serial_raw_20261215.log)
> - **Phase P2 全闭环（`D=179 Q15/Q7` + 真 Bank-2 Flash XIP + 真实 10 任务 `E8-Val` 头端校验）**：[logs/h7a3_p2_serial_raw_20261215.log](logs/h7a3_p2_serial_raw_20261215.log)
> - **Round 2 Gate D 实测 1（`D=192 Q15/Q7` — 对应 `Tiny-DSCNN` 骨干）**：[logs/h7a3_d192_q7_serial_raw_20261215.log](logs/h7a3_d192_q7_serial_raw_20261215.log)
> - **Round 2 Gate D 实测 2（`D=192 Q15/Q15` — 无损原型高精版）**：[logs/h7a3_d192_q15_serial_raw_20261215.log](logs/h7a3_d192_q15_serial_raw_20261215.log)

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

> **跨硬件复位非易失持久化实证**：固件烧录重启后首次抓包即从 `Gen 13` 开始递增（自动从 Bank 2 恢复了上电首轮提交的 `Gen 12`），历经 2 轮完整测试连续执行 **`Gen 13 → Gen 36` 共 24 次 Bank-2 真 Flash 擦写切换**（总计擦除 A/B 各 12 次、编程 `2.95 MB`），全程 `HAL_FLASH_GetError() == 0x00000000`！（注：掉电原子回滚由协议设计 + Host 严格 NOR Flash 撕裂写注入仿真 PASS + H7A3 跨硬件复位恢复 PASS 共同支撑；物理擦写中途拉拔断电尚未在硅片实测。）

---

## 3. Gate G7a（合成 Bit-Exact）与 `E8-Val`（Real-Feature 10-Task Head Validation）

### 3.1 Gate G7a（零 W-RAM Flash XIP 校验）
- `alpha_eff = 7.059311e-05`（PyTorch: `7.059315e-05`）| `chol_retries = 0` | **`max_rel_err = 8.173661e-06`** | **`top1 = 32/32`** | `XIP = PASS` | `PingPong = PASS`

### 3.2 `E8-Val`：真实 10 任务 CIFAR-100 板载头端校验流（`MobileNetV2-Tiny W8A8`, `D=179, K=100`, `2,000` 训 / `1,000` 测, `seed-42` 单类序）

> **定位说明（R2-D2）**：本实验旨在验证真实 CIFAR-100 冻结 INT8 特征在 MCU 上历经 10 次连续增量更新 + Bank-2 真 Flash 乒乓持久化 + XIP 分类头推理后与 PyTorch 的数值等价性；采用 `2k/1k` 子集以容纳于 Bank 1 `.rodata`，不替代主表全量 `50k/10k` 的 3 随机类序评测。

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

---

## 4. Round 2 Gate D：三配置全真机硅验证矩阵（H7A3 @ 280 MHz, Zero-W-RAM Flash XIP）

针对论文中使用的两个核心骨干（`MobileNetV2-Tiny` $D=179$ 与 `Tiny-DSCNN` $D=192$）及两种原型量化位宽（`Q15/Q7` 与 `Q15/Q15`），均已在 NUCLEO-H7A3ZI-Q 实板上逐一完成 `Release -O3` 编译（`0 errors, 0 warnings`）、真 Bank-2 NOR Flash 擦写 XIP、`0xA5` 栈涂色和 `DWT->CYCCNT` 周期测量：

| 实测指标（NUCLEO-H7A3ZI-Q @ 280 MHz, `K=100`） | **`D=179, Q15/Q7`**<br>(MV2-Tiny) | **`D=192, Q15/Q7`**<br>(Tiny-DSCNN) | **`D=192, Q15/Q15`**<br>(Tiny-DSCNN Lossless) |
| :--- | :---: | :---: | :---: |
| **Flash 镜像 (`text + data`)** | `768,080 B` (含 539 KB E8 流) | `223,768 B` (218.52 KB) | `222,808 B` (217.59 KB) |
| **Static RAM (`data + bss`, Zero W-RAM)** | **`123,148 B` (120.26 KB)** | **`139,112 B` (135.85 KB)** | **`158,312 B` (154.60 KB)** |
| ↳ `tinyacl_state_t` (`sizeof`) | `51,336 B` (50.13 KB) | `57,472 B` (56.12 KB) | `76,672 B` (74.88 KB) |
| ↳ `tinyacl_workspace_t` (`sizeof`) | `66,588 B` (65.03 KB) | `76,416 B` (74.62 KB) | `76,416 B` (74.62 KB) |
| ↳ `s_W_buf`（RAM 分类头缓冲） | **`0 B`** | **`0 B`** | **`0 B`** |
| **实测 `0xA5` 调用栈峰值水印** | **`864 B` (0.84 KB)** | **`864 B` (0.84 KB)** | **`864 B` (0.84 KB)** |
| **实测总 RAM（含实测栈 / 含 8 KB 保守栈）** | `121.10 / 128.26 KB` | `136.69 / 143.85 KB` | `155.44 / 162.60 KB` |
| **相对 `256 KB` 物理墙余量（STM32F412ZG）** | **`+127.7 KB` (`50.1%` 占用)** | **`+112.1 KB` (`56.2%` 占用)** | **`+93.4 KB` (`63.5%` 占用)** |
| **`sample_update`（单样本更新）** | `5.896 ms` (`1.651M cyc`) | `6.698 ms` (`1.876M cyc`) | `6.695 ms` (`1.875M cyc`) |
| **`batch_update(48)`（48 样本微批）** | `36.003 ms` (`0.750 ms/样本`) | `41.220 ms` (`0.859 ms/样本`) | `41.228–41.231 ms` (`0.859 ms/样本`) |
| **`consolidate`（QA-OAS + 原地 Cholesky）** | `80.580 ms` (`22.56M cyc`) | `94.999–95.005 ms` (`26.60M cyc`) | `95.004–95.015 ms` (`26.60M cyc`) |
| **`predict_head`（Bank-2 NOR Flash XIP）** | **`0.3266 ms`** (`91.4k cyc`) | **`0.3496–0.3497 ms`** (`97.9k cyc`) | **`0.3497 ms`** (`97.9k cyc`) |
| **Bank-2 Flash 编程字节 / 槽位（192 KB 槽）** | `122,976 B` | `134,304 B` | `153,504 B` |
| **Bank-2 Flash 擦除 / 编程均值 (`err=0`)** | `55.29 / 167.87 ms` | `55.46 / 183.62 ms` | `55.44 / 209.49 ms` |
| **完整原子提交 `full_commit`（稳态）** | `379.2 ms` (G7a) / `455.4 ms` (E8) | `415.44–415.89 ms` | `452.85 ms` |
| **`max_rel_err` / `top1` / `chol_retries`** | **`8.17e-6` / `32/32` / `0`** | **`4.80e-5` / `32/32` / `0`** | **`1.50e-5` / `32/32` / `0`** |
| **跨配置槽位校验与双扇区 A/B Ping-Pong** | **`PASS`** (`Gen 13→36`) | **`PASS`** (`Gen 3→6`) | **`PASS`** (`Gen 1→4`, 自动作废旧 Q7 槽) |

### 关键工程结论（支撑 Phase P3 移植至 STM32F412ZG）
1. **`Q15/Q15` 相对 `Q15/Q7` 几乎零推理与算子延迟代价**：从 `D=192 Q15/Q7` 升级到 `Q15/Q15`，SRAM 仅严格增加 `19,200 B`（`18.75 KB`，恰好等于 `100 × 192 × 1 B`），`sample_update`（`6.695 ms`）、`consolidate`（`95.00 ms`）和 Flash XIP `predict_head`（`0.3497 ms`）几乎完全不变，但数值相对误差从 `4.80e-5` 收敛 **3.2×** 至 `1.50e-5`；
2. **跨位宽掉电安全自动隔离实证**：从 `D=192 Q15/Q7` 切到 `Q15/Q15` 烧录启动后，`tinyacl_flash_verify_slot()` 凭 `hdr.proto_bits` 与 `hdr.state_bytes` 校验自动作废旧 Q7 槽位并从 `Gen 1→2` 洁净建链，证明了头校验机制的硬件级鲁棒性；
3. **Phase P3（STM32F412ZG, DS11139）硬件映射规划**：STM32F412ZG 拥有 `256 KB` 连续 SRAM1（无 CCM）与 `1 MB` Flash（`4×16 KB + 1×64 KB + 7×128 KB` 扇区，32-bit `FLASH_TYPEPROGRAM_WORD`）。三种配置的静态 RAM（`120.3–154.6 KB`）均远低于 `256 KB` 硬件上限；在 Flash 端，`D=192` 的 A/B 槽位（`134.3–153.5 KB`）将各分配 `2×128 KB = 256 KB` 扇区，剩余 `512 KB` 容纳固件与 `80 KB Tiny-DSCNN` 骨干，测试特征流通过 VCP 串口实时灌入（`0 B` Flash `.rodata` 膨胀）。
