# NUCLEO-H7A3ZI-Q 真机首测记录（TinyACL v3.0，E5 / E6 / Gate G7a 冒烟）

> **测试日期**：2026-12-15  
> **硬件平台**：ST NUCLEO-H7A3ZI-Q（`STM32H7A3ZIT6Q`, Rev Z, Cortex-M7 @ **280 MHz**, FPv5-D16 hard-float, I/D-Cache 开启, **`PWR_DIRECT_SMPS_SUPPLY`**, 3.27 V）  
> **工程路径**：`firmware/stm32h7a3_tinyacl`  
> **构建配置**：STM32CubeIDE **Release (`-O3`)**，`0 errors, 0 warnings`（`TINYACL_MAX_D=179, TINYACL_MAX_K=100`, `Q15_S + Q7_C`）  
> **原始日志留档**：[logs/h7a3_serial_raw_20261215.log](logs/h7a3_serial_raw_20261215.log)  
> **测试范围界定**：本记录为 **跨核对照平台（Cortex-M7 @ 280 MHz）** 上的 **head-only、`D=179`、`Q15/Q7`、带 RAM `s_W_buf`、合成特征（4 任务 / 192 训练 / 32 测试）Bit-Exact 冒烟测试（Gate G7a）**；真实 NOR Flash 读写、`NO_W_RAM` XIP 预测、`Q15/Q15` 模式、`D=192` 编译与真实 10 任务特征流 `E8-Full` 排入 Phase P2；物理 ≤256 KB 主目标与能耗终测待 `NUCLEO-F412ZG (256 KB 连续 SRAM1 无 CCM, DS11581/RM0402) + INA219` 到货后完成。

---

## 1. E5 静态内存实测（`arm-none-eabi-size stm32h7a3_tinyacl.elf`）

| 内存段 | 实测字节数 | KB | 组成拆解与口径说明 |
| :--- | ---: | ---: | :--- |
| **Flash (`text + data`)** | `205,352 B` | **200.54 KB** | 含 `tinyacl_v3_golden.h` 合成测试向量（~190 KB）+ HAL + TinyACL v3.0 代码（核心代码 `<10 KB`） |
| **RAM (`data + bss`)** | `194,644 B` | **190.08 KB** | 零动态堆分配（`malloc = 0 B`），精确拆解如下： |
| ↳ `tinyacl_state_t`（持久状态） | `51,336 B` | **50.13 KB** | 打包下三角 `Q15` $S$（31.5 KB）+ 每类 `Q7` $C$（17.5 KB）+ 计数/缩放/偏置（1.2 KB） |
| ↳ `tinyacl_workspace_t`（临时工作区） | `66,588 B` | **65.03 KB** | 打包下三角 `FP32` Cholesky $L$（62.9 KB）+ 3 列向量缓冲（2.1 KB），部署时与前向 Arena 时分复用 |
| ↳ `s_W_buf[100×179]`（当前 RAM 自检用） | `71,600 B` | **69.92 KB** | 待 Phase P2 真 Flash-W 驱动与 `NO_W_RAM` XIP 预测落地后移除 |
| ↳ HAL / BSP / 启动杂项 | `5,120 B` | **5.00 KB** | 静态 `.data + .bss` 实测值 |
| **统一口径估算（无 `s_W_buf` + 计入 8 KB 栈）** | **`~131,236 B`** | **`128.16 KB`** | **`50.13 + 65.03 + 5.00 + 8.00 = 128.16 KB`（严格 `< 256 KB`，占 256 KB SRAM1 约 50.1%；真实栈水位线待 Phase P2 `0xA5` 涂色实测）** |

---

## 2. E6 真实片上 `DWT->CYCCNT` 周期时延（280 MHz，连续 2 次独立实测，Head-Only）

| 操作阶段（`D=179, K=100`，仅 TinyACL 分类与学习引擎） | 第 1 次实测（cycles / ms） | 第 2 次实测（cycles / ms） | 折算单样本 / 工程解读 |
| :--- | :---: | :---: | :--- |
| **`predict_head`（100 类线性分类头推理）** | `56,825 cyc` / **`0.2029 ms`** | `56,819 cyc` / **`0.2029 ms`** | **仅分类头耗时（不含骨干前向推理与特征提取）** |
| **`sample_update`（单样本流式更新）** | `1,651,100 cyc` / **`5.897 ms`** | `1,650,428 cyc` / **`5.894 ms`** | 每次单独解包+重压缩全部 16,110 个 `Q15` 元素 |
| **`batch_update(48)`（48 样本微批更新）** | `10,090,896 cyc` / **`36.039 ms`** | `10,091,185 cyc` / **`36.040 ms`** | **均摊仅 `0.751 ms / 样本`**（相对逐样本重压缩提速 **7.85×**） |
| **`consolidate`（QA-OAS + 原地 Cholesky + 100 类列求解）** | `22,891,181 cyc` / **`81.754 ms`** | `22,889,044 cyc` / **`81.747 ms`** | 仅 **`81.75 ms`** 完成整轮 100 类二阶解析求解 |
| **`E7 活跃窗口计时`（500 次连续更新，未接 INA219）** | `825,512,144 cyc` / **`2948.26 ms`** | `825,504,192 cyc` / **`2948.23 ms`** | 均摊 `5.896 ms / 次`，两次重复性误差 `< 0.002%`；待接 INA219 测实际能耗 |

---

## 3. Gate G7a 板端 Bit-Exact 冒烟测试（合成特征，4 任务 / 192 训练 / 32 测试）

| 验收指标 | H7A3 真机实测值 | PC PyTorch 基准 | 状态 |
| :--- | :---: | :---: | :---: |
| `alpha_eff`（Wigner QA-OAS, $c_q=2$） | `7.059311e-05` | `7.059315e-05` | ✅ PASS（6 位有效数字一致） |
| `chol_retries`（Cholesky 失败重试） | **`0`** | `0` | ✅ PASS |
| `max_rel_err`（相对 Logit 最大误差） | **`8.173661e-06`**（8.17 ppm） | `< 1.0e-4` | ✅ PASS |
| `top1`（32 个合成测试样本 Top-1 一致率） | **`32 / 32 (100.00%)`** | `100%` | ✅ PASS |
| 内存态结构体 CRC32 校验（`state_crc32_check`） | **`PASS`**（注：当前为 RAM 内校验，真 Flash 擦写读回见 Phase P2） | `PASS` | ✅ PASS |
| **综合门禁（`STM32 Gate G7a`）** | **`PASS`**（绿灯常亮，按键 `B1` 复测一致） | `PASS` | ✅ **PASS** |
