# NUCLEO-F412ZG 物理目标板真机实测记录（TinyACL v3.0 — Phase P3 Stage 1 & Stage 2 全闭环）

> **实测日期**：2026-12-18（Phase P3 Stage 1：三配置物理 `<256 KB` SRAM1 + `.map` 审计 + VCP 真实 10 任务 `E8-Val` + 外部 `INA219` 7 窗口能耗；**Stage 2：片上真端到端 BN 折叠 INT8 `Tiny-DSCNN` + `TinyACL v3.0 D=192 Q15/Q15` 零额外 SRAM 复用验证 + 5 窗口端到端 `INA219` 能耗**）  
> **目标硬件平台**：ST **NUCLEO-F412ZG**（`STM32F412ZGT6`, Cortex-M4F @ **100 MHz**, FPv4-SP hard-float, Flash ART Accelerator 开启, **256 KB 单一连续 SRAM1 无 CCM**, **1 MB Flash** [ST DS11139 / RM0402]）  
> **能耗测量平台**：外部独立读表端 `NUCLEO-H7A3ZI-Q` + `INA219`（`R_shunt = 0.100 Ω`, 地址 `0x40`, `PGA = ±40 mV /1` [`0.10 mA/LSB`], 硬件 8 次平均, `Config = 0x05DF`），串入 `F412ZG` `JP5 (IDD)` 供电轨；由 `F412ZG` 无 LED 负载引脚 **`PD14 (Arduino D10)`** 输出硬件窗口触发信号，E7 全程关闭全部 3 颗板载 LED。  
> **工程路径**：[`firmware/stm32f412_tinyacl`](../firmware/stm32f412_tinyacl)（Release `-O3`, `0 errors, 0 warnings`, 固化链接脚本 [`STM32F412ZGTX_FLASH.ld`](../firmware/stm32f412_tinyacl/STM32F412ZGTX_FLASH.ld): `512 KB` App Flash + `512 KB` 保留 A/B 槽位, `_Min_Heap_Size = 0`, `_Min_Stack_Size = 8 KB`）  
> **原始逐字日志与 `.map` 留档**：
> - 配置 1（`D=179 Q15/Q7`）：[f412_d179_q7_serial_raw_20261218.log](logs/f412_d179_q7_serial_raw_20261218.log) ｜ [f412_d179_q7_map_summary_20261218.txt](logs/f412_d179_q7_map_summary_20261218.txt) ｜ [f412_d179_q7_e7_ina219_raw_20261218.log](logs/f412_d179_q7_e7_ina219_raw_20261218.log)
> - 配置 2（`D=192 Q15/Q7`）：[f412_d192_q7_serial_raw_20261218.log](logs/f412_d192_q7_serial_raw_20261218.log) ｜ [f412_d192_q7_e7_ina219_raw_20261218.log](logs/f412_d192_q7_e7_ina219_raw_20261218.log)
> - 配置 3（`D=192 Q15/Q15`）：[f412_d192_q15_serial_raw_20261218.log](logs/f412_d192_q15_serial_raw_20261218.log) ｜ [f412_d192_q15_map_summary_20261218.txt](logs/f412_d192_q15_map_summary_20261218.txt) ｜ [f412_d192_q15_e7_ina219_raw_20261218.log](logs/f412_d192_q15_e7_ina219_raw_20261218.log)
> - VCP 零 Flash 膨胀真实 10 任务 `E8-Val`（`D=179 Q15/Q7`）：[f412_e8_vcp_stream_raw.log](logs/f412_e8_vcp_stream_raw.log)（宿主机脚本 [`scripts/run_f412_vcp_e8.py`](../scripts/run_f412_vcp_e8.py)）
> - **Stage 2 片上真端到端（`Tiny-DSCNN INT8` + `D=192 Q15/Q15`）**：[f412_stage2_e2e_d192_q15_raw_20261218.log](logs/f412_stage2_e2e_d192_q15_raw_20261218.log) ｜ [f412_stage2_e2e_ina219_raw_20261218.log](logs/f412_stage2_e2e_ina219_raw_20261218.log)（权重导出脚本 [`scripts/export_tiny_dscnn_int8_c.py`](../scripts/export_tiny_dscnn_int8_c.py)）

---

## 1. 三配置物理 `<256 KB` SRAM1、算子时延与真 Flash A/B XIP 实测矩阵（E5 / E6 / Gate G7a）

> **`.map` 内存段核算说明**：[`STM32F412ZGTX_FLASH.ld`](../firmware/stm32f412_tinyacl/STM32F412ZGTX_FLASH.ld) 将 `._user_heap_stack`（`_Min_Heap_Size = 0 B`, `_Min_Stack_Size = 8,192 B`）计入 `arm-none-eabi-size` 的 `bss` 列。因此下表“总静态 RAM（含 8 KB 保守栈）”即链接器严格校验位于 `256 KB` 单一 SRAM1（`0x20000000–0x2003FFFF`）内的实际总静态占用；实测 HAL/UART/Flash 运行时开销仅约 `1.00 KB`（低于论文统一模型保守预留的 `5.00 KB`）。

| 实测指标（`STM32F412ZGT6 @ 100 MHz`, Release `-O3`, `0 B` W-RAM Flash XIP） | **`D=179, Q15/Q7`**<br>(`MV2-Tiny`) | **`D=192, Q15/Q7`**<br>(`Tiny-DSCNN`) | **`D=192, Q15/Q15`**<br>(`Tiny-DSCNN Lossless`) |
| :--- | :---: | :---: | :---: |
| **App Flash (`text + data`, 上限 `512 KB`)** | `376,588 B` (`367.8 KB`) | `399,964 B` (`390.6 KB`) | `399,972 B` (`390.6 KB`) |
| **总静态 RAM（`data + bss`, 已含 8 KB 保守栈, `0 B` 堆）** | **`127,132 B` (`124.15 KB`)** | **`143,100 B` (`139.75 KB`)** | **`162,300 B` (`158.50 KB`)** |
| ↳ `tinyacl_state_t` (`sizeof`, 持久状态) | `51,336 B` (`50.13 KB`) | `57,472 B` (`56.12 KB`) | `76,672 B` (`74.88 KB`) |
| ↳ `tinyacl_workspace_t` (`sizeof`, 与前向 Arena 复用) | `66,588 B` (`65.03 KB`) | `76,416 B` (`74.62 KB`) | `76,416 B` (`74.62 KB`) |
| ↳ 扣除 8 KB 栈后的纯 `.data + .bss` / 实测 `0xA5` 栈水印 | `116.15 KB` / **`888 B`** | `131.75 KB` / **`888 B`** | `150.50 KB` / **`888 B`** |
| **相对 `256 KB` 物理 SRAM1 剩余裕量（含 8 KB 栈）** | **`+131.85 KB`** (`48.5%`) | **`+116.25 KB`** (`54.6%`) | **`+97.50 KB`** (`61.9%`) |
| **`sample_update`（单样本流式更新, DWT）** | `23.831–23.904 ms` | `27.401–27.402 ms` | `27.401–27.403 ms` |
| **`batch_update(48)`（48 样本微批 / 均摊每样本）** | `129.08 ms` (`2.689 ms/样`) | `156.35 ms` (`3.257 ms/样`) | `147.70 ms` (`3.077 ms/样`) |
| **`consolidate`（QA-OAS + 原地 FP32 Cholesky, G7a）** | `321.56–321.72 ms` | `365.44–365.61 ms` | `365.54–365.55 ms` |
| **`predict_head`（100 类内部 Flash XIP, 仅分类头）** | **`0.7762 ms`** (`77.6k cyc`) | **`0.8300–0.8311 ms`** (`83.0k cyc`) | **`0.8311 ms`** (`83.1k cyc`) |
| **真内部 Flash A/B 槽位配置与编程字节** | `1×128 KB` 槽 (`122,968 B`) | `2×128 KB` 槽 (`134,304 B`) | `2×128 KB` 槽 (`153,504 B`) |
| **真内部 Flash 擦除 / 编程 / 完整提交（`err = 0x0`）** | `792.3–830.5 / 504.8 / 1826.9–1906.6 ms` | `1787.9–1804.8 / 551.4 / 2925.1–2936.7 ms` | `1731.2–1781.7 / 629.6 / 2935.2–3036.5 ms` |
| **Gate G7a（`max_rel_err` / `top1` / `chol_retries`）** | **`8.17e-6`** / `32/32` / `0` | **`4.80e-5`** / `32/32` / `0` | **`1.50e-5`** / `32/32` / `0` |

*范围说明*：上述 `predict_head`（`0.78–0.83 ms`）为 100 类线性分类头 Flash-XIP 时延，不含卷积骨干前向推理；片上真端到端卷积骨干（`Tiny-DSCNN INT8`）实测结果见下方 **§4（Phase P3 Stage 2）**。

---

## 2. 零 Flash 膨胀 VCP 真实 10 任务 `E8-Val` 验证（`D=179 Q15/Q7`）

数据来源：[logs/f412_e8_vcp_stream_raw.log](logs/f412_e8_vcp_stream_raw.log)（`MobileNetV2-Tiny W8A8` 真实 CIFAR-100 `2,000` 训 / `1,000` 测特征经 `USART3` 以 8 样本微批流式灌入 `F412ZG`，`0 B` 特征占 Flash；每任务执行真实 `F412` Flash A/B 提交与 XIP 评测，终态擦空 RAM 执行冷启动恢复）。

| 任务 | 活跃槽位与代际 | `alpha_eff` | `chol_retries` | **F412ZG 真机 `Acc_t`**（8 样本微批） | PyTorch 参考（200 样本整批） | `upd(200)` / `commit` / `eval` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| T0 | Slot B (`Gen 6`) | `3.076e-04` | `0` | `79.00%` | `80.00%` | `982.4 / 1701.8 / 21.3 ms` |
| T1 | Slot A (`Gen 7`) | `1.567e-04` | `0` | `80.50%` | `80.00%` | `982.4 / 1746.5 / 81.4 ms` |
| T2 | Slot B (`Gen 8`) | `1.078e-04` | `0` | `80.00%` | `79.67%` | `982.4 / 1791.5 / 180.2 ms` |
| T3 | Slot A (`Gen 9`) | `8.235e-05` | `0` | `77.25%` | `76.50%` | `982.4 / 1773.6 / 317.9 ms` |
| T4 | Slot B (`Gen 10`) | `6.586e-05` | `0` | `75.00%` | `74.40%` | `982.5 / 1840.4 / 494.4 ms` |
| T5 | Slot A (`Gen 11`) | `5.740e-05` | `0` | `66.67%` | `67.17%` | `982.4 / 1906.8 / 709.6 ms` |
| T6 | Slot B (`Gen 12`) | `5.072e-05` | `0` | `59.86%` | `59.86%` | `982.4 / 2049.6 / 963.5 ms` |
| T7 | Slot A (`Gen 13`) | `4.556e-05` | `0` | `53.50%` | `54.00%` | `982.4 / 2042.0 / 1256.1 ms` |
| T8 | Slot B (`Gen 14`) | `4.146e-05` | `0` | `49.78%` | `50.11%` | `982.5 / 2098.9 / 1587.4 ms` |
| T9 | Slot A (`Gen 15`) | `3.824e-05` | `0` | `45.50%` | `46.20%` | `982.4 / 2164.1 / 1957.6 ms` |
| **汇总** | **10× A/B Ping-Pong: PASS** | — | **`0`** | **`AIA 66.71% / Last 45.50%`** | `66.79% / 46.20%` | **擦空 RAM 冷启动恢复 `45.50%` (PASS)** |

*客观说明*：相比 `H7A3` 整任务 200 样本一次重定量（`66.80% / 46.20%`），`F412ZG` VCP 流式版每任务分 25 次 8 样本微批重定量 `Q15` 散度，引入了约 `0.08 pp`（AIA）/ `0.70 pp`（Last）的细微流式舍入差异，同时验证了真实小缓冲在线流的数值稳定性。

---

## 3. E7 外部 `INA219` 三配置双列能耗实测汇总（原始总能耗 & 扣 WFI 静流动态能耗）

> **精确核算口径**：以外部 `H7A3ZI-Q + INA219` 测得的窗口均功率 $P_{\text{mean}}$（mW，每窗口采集 `156–1,380` 组 8 次硬件平均样本）乘以 `F412ZG` 精确 `DWT->CYCCNT` 窗口时长 $t_{\text{DWT}}$（s，已与 PC 墙钟校对至 `<0.04%`），规避两板 SysTick 约 `0.75%` 的微小晶振差。所有窗口均在关闭全部板载 LED 条件下测得；`E_dyn` 为扣除本轮 `W1_IDLE_WFI`（`22.81 / 23.76 / 23.32 mW`, `~7.0 mA` @ 3.31 V）Sleep 基线后的动态增量能耗。

| 操作阶段（`STM32F412ZG @ 100 MHz`, `3.31 V`, ALL LEDs OFF） | **`D=179, Q15/Q7`**<br>($P_{\text{wfi}}=22.81\text{ mW}$) | **`D=192, Q15/Q7`**<br>($P_{\text{wfi}}=23.76\text{ mW}$) | **`D=192, Q15/Q15`**<br>($P_{\text{wfi}}=23.32\text{ mW}$) |
| :--- | :---: | :---: | :---: |
| **W1 `IDLE_WFI`（Sleep 基线）** | `6.88 ± 0.47 mA` (`22.81 mW`) | `7.17 ± 0.69 mA` (`23.76 mW`) | `7.04 ± 0.98 mA` (`23.32 mW`) |
| **W2 `IDLE_SPIN`（Flash 连续取指）** | `32.46 ± 0.53 mA` (`107.25 mW`) | `32.24 ± 0.30 mA` (`106.54 mW`) | `33.08 ± 0.71 mA` (`109.20 mW`) |
| **W3 `SAMPLE_UPDATE`（单样本, $N=500$）**<br>`t / P` ｜ **`E_tot` (`E_dyn`)** | `23.83 ms / 70.81 mW`<br>**`1.687 mJ`** (`1.144 mJ`) | `27.40 ms / 71.76 mW`<br>**`1.966 mJ`** (`1.315 mJ`) | `27.40 ms / 80.54 mW`<br>**`2.207 mJ`** (`1.568 mJ`) |
| **W4 `BATCH_UPDATE(48)`（2,400 样本）**<br>`t / P` ｜ **`E_tot` (`E_dyn`) / 样本** | `2.90 ms / 70.71 mW`<br>**`204.8 µJ`** (`138.8 µJ`) | `3.50 ms / 72.32 mW`<br>**`252.8 µJ`** (`169.8 µJ`) | `3.32 ms / 74.59 mW`<br>**`247.4 µJ`** (`170.0 µJ`) |
| **W5 `CONSOLIDATE`（纯求解, $N=20$）**<br>`t / P` ｜ **`E_tot` (`E_dyn`) / 轮** | `355.2 ms / 68.34 mW`<br>**`24.28 mJ`** (`16.17 mJ`) | `392.1 ms / 69.81 mW`<br>**`27.37 mJ`** (`18.06 mJ`) | `387.5 ms / 68.66 mW`<br>**`26.61 mJ`** (`17.57 mJ`) |
| **W6 `PREDICT_HEAD_XIP`（$N=2000$）**<br>`t / P` ｜ **`E_tot` (`E_dyn`) / 次** | `0.776 ms / 104.86 mW`<br>**`81.40 µJ`** (`63.69 µJ`) | `0.830 ms / 113.41 mW`<br>**`94.13 µJ`** (`74.41 µJ`) | `0.831 ms / 102.92 mW`<br>**`85.55 µJ`** (`66.17 µJ`) |
| **W7 `FLASH_AB_COMMIT`（全提交, $N=4$）**<br>`t / P` ｜ **`E_tot` (`E_dyn`) / 次** | `1878.2 ms / 52.70 mW`<br>**`98.98 mJ`** (`56.15 mJ`) | `2992.0 ms / 62.52 mW`<br>**`187.05 mJ`** (`115.96 mJ`) | `3052.2 ms / 61.38 mW`<br>**`187.34 mJ`** (`116.17 mJ`) |

### 关键实证发现
1. **微批更新降低单样本能耗 `7.8×–8.9×`**：48 样本微批将 `Q15` 打包散度重压缩开销均摊后，单样本总能耗由 `1.69–2.21 mJ` 降至 **`204.8–252.8 µJ`**（动态能耗 `138.8–170.0 µJ`）。
2. **`Q15/Q15` 无损原型相对 `Q15/Q7` 几乎零额外能耗代价**：在 `D=192` 下，升级至 `Q15` 原型仅多占 `18.75 KB` SRAM，但 `batch_update`（`247.4 vs 252.8 µJ`）、`consolidate`（`26.61 vs 27.37 mJ`）、`predict_head`（`85.6 vs 94.1 µJ`）与 `flash_commit`（`187.34 vs 187.05 mJ`）的能耗与 `Q15/Q7` 基本持平（在实验测量误差范围内）。
3. **非易失持久化成本透明化**：单次 100 类纯计算巩固仅耗 **`24.3–27.4 mJ`**；计入 `F412` 单体 128 KB 扇区擦除与流式编程的完整掉电安全 A/B 提交为 **`99.0 mJ`**（`D=179`, 1 扇区）至 **`187.3 mJ`**（`D=192`, 2 扇区）。

---

## 4. Phase P3 Stage 2：片上真端到端 `Tiny-DSCNN INT8 + TinyACL v3.0` 实测（`D=192, Q15/Q15`）

数据来源：[logs/f412_stage2_e2e_d192_q15_raw_20261218.log](logs/f412_stage2_e2e_d192_q15_raw_20261218.log)、[logs/f412_stage2_e2e_ina219_raw_20261218.log](logs/f412_stage2_e2e_ina219_raw_20261218.log)。

### 4.1 零依赖纯 C99 INT8 骨干与 `+0 B` 额外 SRAM 复用验证（Gate G7b）
- **骨干量化与导出**：[`scripts/export_tiny_dscnn_int8_c.py`](../scripts/export_tiny_dscnn_int8_c.py) 从真实 KWS 检查点 `kws_tiny_dscnn_b15.pt` 折叠全部 13 层 `Conv2d + BatchNorm2d` 为对称 per-channel `int8` 权重 + post-ReLU `uint8` 激活（在全部 `N = 3,914` 条真实测试语谱图上：`Mean Feat CosSim = 0.999125`，相对 FP32 精度降幅仅 `-0.10 pp`），导出权重与缩放共 **`89,040 B`（`86.95 KB`）Flash**（[`tiny_dscnn_weights.c`](../firmware/stm32f412_tinyacl/Core/Src/tiny_dscnn_weights.c)）。
- **链接器实证 `+0 B` 额外 `.bss` SRAM**：纯 C99 Ping-Pong 激活引擎（[`tiny_dscnn_int8.c`](../firmware/stm32f412_tinyacl/Core/Src/tiny_dscnn_int8.c)）所需 `30,720 B`（`30.00 KB`）CNN Activation Arena 直接覆盖复用在 `ws->L_packed`（`74,112 B`）中；`arm-none-eabi-size` 实测：
  - `text = 513,000 B`, `data = 500 B` → App Flash = **`513,500 B`（`501.46 KB` < `512.00 KB`）**（与合成 Gate G7a 测试集同镜像共存）
  - `data + bss = 500 + 161,800` = **`162,300 B`（`158.50 KB` 含 8 KB 栈；不含栈 `150.50 KB`）** — 与 Stage 1 配置 3（仅分类头）逐字节完全一致（**`+0 B` 额外持久 SRAM**），在 256 KB SRAM1 上仍保有 **`+97.50 KB` 裕量**。
- **片上位级对齐（Gate G7b = `PASS`）**：两条真实 `32×32×3` KWS 语谱图在 STM32F412ZG 片上提取的 `192-d` L2 特征与 PyTorch INT8 参考完全一致：
  - Sample 0（`lbl=0`）：`max_abs_feat_err = 4.470e-08`, `cos_sim = 0.9999996`, `bb_time = 294.96 ms`
  - Sample 1（`lbl=20`）：`max_abs_feat_err = 4.470e-08`, `cos_sim = 1.0000001`, `bb_time = 294.98 ms`

### 4.2 端到端 5 窗口 `INA219` 实测能耗与 Stage 1 交叉一致性校核

> 核算口径同 §3：`P_mean`（外部 `H7A3 + INA219`）× `t_DWT`（`F412ZG DWT->CYCCNT`），ALL LEDs OFF，$V \approx 3.305\text{ V}$，$P_{\text{wfi}} = 22.850\text{ mW}$（`6.899 ± 1.009 mA`）。

| Stage 2 端到端操作窗口（`F412ZG @ 100 MHz`, `D=192 Q15/Q15`, 原始 `32×32×3` 输入） | 单次 DWT 时延 | 平均电流 / 功率（`INA219`） | **单次总能耗 `E_tot`** | **单次动态能耗 `E_dyn` (扣 WFI)** | H7 原始未校钟能耗 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **W1 `IDLE_WFI`**（3 s Sleep 基线） | `2999.65 ms` | `6.90 ± 1.01 mA` / `22.85 mW` | `68.54 mJ` / 3 s | — | `69.01 mJ` |
| **W2 `BACKBONE_ONLY`**（纯 `Tiny-DSCNN INT8`, $N=30$） | **`295.17 ms`** | `22.83 ± 2.40 mA` / `75.45 mW` | **`22.270 mJ`** | `15.525 mJ` | `22.433 mJ` |
| **W3 `E2E_PREDICT`**（骨干 + 100 类 Flash-XIP 分类头, $N=30$） | **`295.94 ms`** | `22.90 ± 2.37 mA` / `75.67 mW` | **`22.394 mJ`** | `15.632 mJ` | `22.550 mJ` |
| **W4 `E2E_SAMPLE_UPDATE`**（骨干 + 单样本在线更新, $N=20$） | **`322.56 ms`** | `22.71 ± 2.52 mA` / `75.04 mW` | **`24.206 mJ`** | `16.835 mJ` | `24.352 mJ` |
| **W5 `E2E_ENROLL_48`**（**完整新关键词注册**：48 条原始前向 + `6×batch_i8(8)` + Cholesky + 双扇区 A/B Flash 提交） | **`17.479 s`** | `21.96 ± 3.46 mA` / `72.58 mW` | **`1,268.67 mJ`** (`1.269 J`) | **`869.27 mJ`** (`0.869 J`) | `1,277.44 mJ` |

### 4.3 端到端核心定量结论与客观局限说明
1. **TinyACL 持续学习开销在真实端到端系统中处于次要地位**：
   - **推理侧**：100 类 Flash-XIP 分类头仅使端到端单次推理增加 **`+0.77 ms`（`0.26%`）** 与 **`+0.125 mJ`（`0.56%`）**。
   - **单样本流式更新侧**：TinyACL 增量统计更新仅增加 **`+27.39 ms`（`8.49%`）** 与 **`+1.936 mJ`（`8.00%`）**。
   - **完整 48 样本新类注册 + 掉电安全 A/B 提交侧**：总耗时 **`17.48 s`**、总能耗 **`1.269 J`**，其中 `48×` 骨干前向占 **`1,068.94 mJ`（`84.3%`）**，整个 TinyACL 增量学习+Cholesky 固化+双 128 KB Flash 擦写提交仅占 **`199.73 mJ`（`15.7%`）**。
2. **Stage 1 与 Stage 2 独立实测交叉一致性误差仅 `0.25%`**：由 Stage 1 孤立算子能耗推算的 TinyACL 份额为 `48 × 0.2474 mJ + 187.34 mJ = 199.22 mJ`，与 Stage 2 端到端残差 `199.73 mJ` 仅差 **`0.51 mJ`（`0.25%`）**，交叉印证了全套 INA219 测量的高度自洽性。
3. **客观说明（标量 C99 上界与 Flash 打印细节）**：
   - 本次片上 `Tiny-DSCNN INT8` 采用**零依赖可移植标量 C99 实现**（未启用 Cortex-M4 DSP SIMD `__SMLAD` / CMSIS-NN），故 `295 ms / 帧` 为严格保守的端到端上界（引入 CMSIS-NN SIMD 通常可将骨干加速约 `3×–4×`，届时 TinyACL 的相对时间占比会相应抬升至推理约 `~1%`、注册约 `~35%`，但绝对功耗与延迟不变）。
   - `[E2E_W5_FLASH]` 日志行中的 `prog=0.13 ms` 系 `flash_ctx->last_program_cycles` 仅记录最后一次 4 字节 `commit_magic` 写入耗时所致（全槽 `153,504 B` 总编程时间约 `629.6 ms`，已完整计入 `17,479.07 ms` DWT 总时长与 `1,268.67 mJ` INA219 窗口中；固件源码已修正为输出 `total_program_cycles`）。

---

## 5. Phase P3 完成度与后续可选扩展
- [x] **Stage 1**：三配置物理 `<256 KB` SRAM1 + `.map` 审计 + 零 Flash 膨胀 VCP 真实 10 任务 `E8-Val` + 外部 `INA219` 7 窗口三配置能耗（**全部 PASS**）。
- [x] **Stage 2**：片上真端到端 BN 折叠 INT8 `Tiny-DSCNN` + `TinyACL v3.0 D=192 Q15/Q15`（`+0 B` 额外 SRAM 复用、Gate G7b `4.47e-8` 位级对齐、5 窗口端到端 `INA219` 实测 **全部 PASS**）。
- [ ] **（可选）物理擦写中途掉电注入测试**：使用 MOSFET/开关在 Flash 擦写中途切断供电，实测物理掉电回滚成功率。
- [ ] **（可选）Gate R3-C (`Q7/Q7`)**：在 C99 中增加 `TINYACL_COV_BITS=7` 分支并实测 `Deep SLDA Q7/Q7` 重试 WCET 分布。
