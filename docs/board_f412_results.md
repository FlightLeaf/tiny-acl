# NUCLEO-F412ZG 物理目标板真机实测记录（TinyACL v3.0 — Phase P3 Stage 1 & Stage 2，Gate R56-A 审慎修订版）

> **修订日期**：2026-12-20（依据第五、六轮独立评审执行 `Gate R56-A` 口径纠偏与不确定度核算；原始捕获日期 2026-12-18）  
> **实测范围界定**：
> - **Stage 1（Head-Only）**：三配置物理 `<256 KB` SRAM1 + `.map` 审计 + 零 Flash 膨胀 VCP 10 任务 **`E8-Val`（head-level, host-streamed features）** + 外部 `INA219` 7 窗口单次捕获能耗；
> - **Stage 2（`spectrogram-to-label` 计算流水线与能耗微基准）**：片上纯 C99 BN 折叠 INT8 `Tiny-DSCNN` 骨干 + `TinyACL v3.0 D=192 Q15/Q15` 分类头（`+0 B` 额外 `.bss` Arena 复用、2 条 KWS 样本位级对齐与 5 窗口能耗微基准；不含音频 STFT/Log-Mel 前端，且当前 W5 为 2 条测试样本交替重复 24 次的运行时微基准，尚无片上端到端持续学习准确率——完整真实新类注册与片上准确率闭环见 `Gate R56-C1`）。  
> **目标硬件平台**：ST **NUCLEO-F412ZG**（`STM32F412ZGT6`, Cortex-M4F @ **100 MHz**, FPv4-SP hard-float, Flash ART Accelerator 开启, **256 KB 单一连续 SRAM1 无 CCM**, **1 MB 单 Bank Flash** [ST DS11139 / RM0402]）  
> **能耗测量平台**：外部独立读表端 `NUCLEO-H7A3ZI-Q` + `INA219`（`R_shunt = 0.100 Ω` [标称 1% 容差], 地址 `0x40`, `PGA = ±40 mV /1` [`0.10 mA/LSB`], 硬件 8 次平均, `Config = 0x05DF`），串入 `F412ZG` `JP5 (IDD)` 供电轨；由 `F412ZG` 无 LED 负载引脚 **`PD14 (Arduino D10)`** 输出硬件窗口触发信号，E7 全程关闭全部 3 颗板载 LED。*测量拓扑待补注*：测量期间 ST-LINK VCP 串口保持连接用于窗口日志记录，SWD/UART 潜在回灌检查与多轮独立上电重复实验及两点校准列入 `Gate R56-C2`。  
> **工程路径**：[`firmware/stm32f412_tinyacl`](../firmware/stm32f412_tinyacl)（Release `-O3`, `0 errors, 0 warnings`, 固化链接脚本 [`STM32F412ZGTX_FLASH.ld`](../firmware/stm32f412_tinyacl/STM32F412ZGTX_FLASH.ld): `512 KB` App Flash + `512 KB` 保留 A/B 槽位, `_Min_Heap_Size = 0`, `_Min_Stack_Size = 8 KB`）  
> **原始逐字日志、勘误表与不确定度真源**：
> - 日志勘误说明（原始日志保持逐字未改）：[logs/ERRATA.md](logs/ERRATA.md)
> - 不确定度传播预算 CSV（全 26 窗口）：[`results_summary/r56_ina219_uncertainty_budget.csv`](../results_summary/r56_ina219_uncertainty_budget.csv)
> - 配置 1（`D=179 Q15/Q7`）：[f412_d179_q7_serial_raw_20261218.log](logs/f412_d179_q7_serial_raw_20261218.log) ｜ [f412_d179_q7_map_summary_20261218.txt](logs/f412_d179_q7_map_summary_20261218.txt) ｜ [f412_d179_q7_e7_ina219_raw_20261218.log](logs/f412_d179_q7_e7_ina219_raw_20261218.log)
> - 配置 2（`D=192 Q15/Q7`）：[f412_d192_q7_serial_raw_20261218.log](logs/f412_d192_q7_serial_raw_20261218.log) ｜ [f412_d192_q7_e7_ina219_raw_20261218.log](logs/f412_d192_q7_e7_ina219_raw_20261218.log)
> - 配置 3（`D=192 Q15/Q15`）：[f412_d192_q15_serial_raw_20261218.log](logs/f412_d192_q15_serial_raw_20261218.log) ｜ [f412_d192_q15_map_summary_20261218.txt](logs/f412_d192_q15_map_summary_20261218.txt) ｜ [f412_d192_q15_e7_ina219_raw_20261218.log](logs/f412_d192_q15_e7_ina219_raw_20261218.log)
> - VCP 零 Flash 膨胀 10 任务 `E8-Val`（head-level, host-streamed features, `D=179 Q15/Q7`）：[f412_e8_vcp_stream_raw.log](logs/f412_e8_vcp_stream_raw.log)（[`scripts/run_f412_vcp_e8.py`](../scripts/run_f412_vcp_e8.py)）
> - Stage 2 `spectrogram-to-label` 计算与能耗微基准（`Tiny-DSCNN INT8` + `D=192 Q15/Q15`）：[f412_stage2_e2e_d192_q15_raw_20261218.log](logs/f412_stage2_e2e_d192_q15_raw_20261218.log) ｜ [f412_stage2_e2e_ina219_raw_20261218.log](logs/f412_stage2_e2e_ina219_raw_20261218.log)（[`scripts/export_tiny_dscnn_int8_c.py`](../scripts/export_tiny_dscnn_int8_c.py)）

---

## 1. 三配置物理 `<256 KB` SRAM1、算子时延与真 Flash A/B XIP 实测矩阵（Stage 1: Head-Only）

> **`.map` 内存段与栈水印范围说明**：[`STM32F412ZGTX_FLASH.ld`](../firmware/stm32f412_tinyacl/STM32F412ZGTX_FLASH.ld) 将 `._user_heap_stack`（`_Min_Heap_Size = 0 B`, `_Min_Stack_Size = 8,192 B`）计入 `arm-none-eabi-size` 的 `bss` 列，故下表“总静态 RAM（含 8 KB 栈）”为链接器校验位于 `256 KB` SRAM1 内的总静态占用；实测 HAL/UART/Flash 运行时开销约 `1.00 KB`（低于统一理论模型保守预留的 `5.00 KB`）。  
> **栈水印范围限定**：下表 `888 B` 仅由 `4,096 B` 局部探针（[`tinyacl_stm32_bench.c#L67`](../firmware/tinyacl_mcu/tinyacl_stm32_bench.c#L67)）测得，**仅覆盖 Stage 1 头端算子调用栈，不覆盖 Stage 2 流水线**（Stage 2 栈帧分析见 §4.1）。  
> **持久化协议与单 Bank 阻塞说明**：F412 为单 Bank Flash，约 `1.88–3.05 s` 的 A/B 提交期间为 **blocking persistence commit**（CPU 无法从 Flash 取指，推理服务会暂停，除非关键 ISR/代码驻留 RAM）；该协议为**撕裂写可恢复的双扇区 A/B 提交协议**（由主机严格 NOR 撕裂写仿真与双板跨复位恢复验证，物理写中途供电中断尚未注入实测）。按 ST DS11139 标称每扇区 `10,000` 次擦写耐久，双槽交替均衡可支持 **`20,000` 次完整巩固提交**。

| 实测指标（`STM32F412ZGT6 @ 100 MHz`, Release `-O3`, `0 B` W-RAM Flash XIP） | **`D=179, Q15/Q7`**<br>(`MV2-Tiny`) | **`D=192, Q15/Q7`**<br>(`Tiny-DSCNN`) | **`D=192, Q15/Q15`**<br>(`Tiny-DSCNN Lossless`) |
| :--- | :---: | :---: | :---: |
| **App Flash (`text + data`, 上限 `512 KB`)** | `376,588 B` (`367.8 KB`) | `399,964 B` (`390.6 KB`) | `399,972 B` (`390.6 KB`) |
| **总静态 RAM（`data + bss`, 已含 8 KB 栈, `0 B` 堆）** | **`127,132 B` (`124.15 KB`)** | **`143,100 B` (`139.75 KB`)** | **`162,300 B` (`158.50 KB`)** |
| ↳ `tinyacl_state_t` (`sizeof`, 持久状态) | `51,336 B` (`50.13 KB`) | `57,472 B` (`56.12 KB`) | `76,672 B` (`74.88 KB`) |
| ↳ `tinyacl_workspace_t` (`sizeof`, 与前向 Arena 复用) | `66,588 B` (`65.03 KB`) | `76,416 B` (`74.62 KB`) | `76,416 B` (`74.62 KB`) |
| ↳ 扣除 8 KB 栈后的 `.data + .bss` / Stage 1 头端 `0xA5` 栈水印 | `116.15 KB` / `888 B` *(仅 Stage 1)* | `131.75 KB` / `888 B` *(仅 Stage 1)* | `150.50 KB` / `888 B` *(仅 Stage 1)* |
| **相对 `256 KB` 物理 SRAM1 剩余裕量（含 8 KB 栈）** | **`+131.85 KB`** (`48.5%`) | **`+116.25 KB`** (`54.6%`) | **`+97.50 KB`** (`61.9%`) |
| **`sample_update`（单样本流式更新, DWT）** | `23.83–23.90 ms` | `27.40 ms` | `27.40 ms` |
| **`batch_update(48)`（48 样本微批 / 均摊每样本）** | `129.1 ms` (`2.69 ms/样`) | `156.4 ms` (`3.26 ms/样`) | `147.7 ms` (`3.08 ms/样`) |
| **`consolidate`（QA-OAS + 原地 FP32 Cholesky, G7a）** | `321.6–321.7 ms` | `365.4–365.6 ms` | `365.5 ms` |
| **`predict_head`（100 类内部 Flash XIP, 仅分类头）** | **`0.776 ms`** (`77.6k cyc`) | **`0.830–0.831 ms`** (`83.0k cyc`) | **`0.831 ms`** (`83.1k cyc`) |
| **真内部 Flash A/B 槽位配置与编程字节** | `1×128 KB` 槽 (`122,968 B`) | `2×128 KB` 槽 (`134,304 B`) | `2×128 KB` 槽 (`153,504 B`) |
| **Blocking Flash 擦除 / 编程 / 完整提交（`err = 0x0`）** | `0.79–0.83 / 0.50 / 1.83–1.91 s` | `1.79–1.80 / 0.55 / 2.93–2.94 s` | `1.73–1.78 / 0.63 / 2.94–3.04 s` |
| **Gate G7a（`max_rel_err` / `top1` / `chol_retries`）** | **`8.17e-6`** / `32/32` / `0` | **`4.80e-5`** / `32/32` / `0` | **`1.50e-5`** / `32/32` / `0` |

---

## 2. 零 Flash 膨胀 VCP 10 任务 `E8-Val` 验证（`D=179 Q15/Q7`, Head-Level Host-Streamed Features）

数据来源：[logs/f412_e8_vcp_stream_raw.log](logs/f412_e8_vcp_stream_raw.log)（`MobileNetV2-Tiny W8A8` 预提取 CIFAR-100 `2,000` 训 / `1,000` 测**特征**经 `USART3` 以 8 样本微批流式灌入 `F412ZG`，`0 B` 特征占 Flash；仅验证分类头数值与冷启动恢复，不经片上骨干）。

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

*客观说明*：相比 `H7A3` 整任务 200 样本一次重定量（`66.80% / 46.20%`，10 次重量化），`F412ZG` VCP 流式版每任务分 25 次 8 样本微批重定量 `Q15` 散度（累计 250 次重量化），引入了 `0.08 pp`（AIA）/ `0.70 pp`（Last）的流式重量化累积差异，与 Gate R56-B2 的多步重量化误差累积模型相吻合。

---

## 3. E7 外部 `INA219` 三配置双列估算能耗与不确定度预算（Stage 1: Head-Only）

> **估算口径与不确定度预算**：能耗由外部 `H7A3ZI-Q + INA219` 单次连续窗口均功率 $P_{\text{mean}}$（mW，每窗口 `167–1,380` 组 8 次硬件平均样本）乘以 `F412ZG` `DWT->CYCCNT` 窗口时长 $t_{\text{DWT}}$（s，校钟残差 `<0.04%`）**估算**得到，属于单系统成本测量（非相对基线的能效对比，板上稠密基线见 `Gate R56-C4`）。  
> 下表“±”为依据 [`r56_ina219_uncertainty_budget.csv`](../results_summary/r56_ina219_uncertainty_budget.csv) 合成的**单次捕获 95% 综合不确定度**（合成项：Type-A 窗口内采样标准误 `1.96·SE` + Type-B 未校准仪表误差 [INA219 `±0.5%` 增益、`±1.0%` 分流电阻容差、`0.1 mA` LSB 量化、`±0.2%` 总线电压与 `±0.04%` 时钟残差] = 约 `±1.3%–2.6%`）；**不含跨独立上电的 run-to-run 重复方差**（待 `Gate R56-C2` 补齐 3–5 次独立重复后替换）。`E_dyn` 为扣除同轮 `W1_IDLE_WFI`（`22.8 / 23.8 / 23.3 mW`）基线后的动态估算能耗。

| 操作阶段（`STM32F412ZG @ 100 MHz`, `3.31 V`, ALL LEDs OFF） | **`D=179, Q15/Q7`**<br>($P_{\text{wfi}}=22.8\text{ mW}$) | **`D=192, Q15/Q7`**<br>($P_{\text{wfi}}=23.8\text{ mW}$) | **`D=192, Q15/Q15`**<br>($P_{\text{wfi}}=23.3\text{ mW}$) |
| :--- | :---: | :---: | :---: |
| **W1 `IDLE_WFI`（Sleep 基线, 3 s 窗内电流均值±瞬时 SD）** | `6.88 ± 0.47 mA` (`22.8 mW`) | `7.17 ± 0.69 mA` (`23.8 mW`) | `7.04 ± 0.98 mA` (`23.3 mW`) |
| **W2 `IDLE_SPIN`（Flash 连续取指）** | `32.5 ± 0.5 mA` (`107 mW`) | `32.2 ± 0.3 mA` (`107 mW`) | `33.1 ± 0.7 mA` (`109 mW`) |
| **W3 `SAMPLE_UPDATE`（单样本, $N=500$）**<br>`t / P` ｜ **`E_tot ± U95` (`E_dyn`)** | `23.8 ms / 70.8 mW`<br>**`1.69 ± 0.02 mJ`** (`1.14 mJ`) | `27.4 ms / 71.8 mW`<br>**`1.97 ± 0.03 mJ`** (`1.32 mJ`) | `27.4 ms / 80.5 mW`<br>**`2.21 ± 0.03 mJ`** (`1.57 mJ`) |
| **W4 `BATCH_UPDATE(48)`（2,400 样本）**<br>`t / P` ｜ **`E_tot ± U95` (`E_dyn`) / 样本** | `2.90 ms / 70.7 mW`<br>**`205 ± 3 µJ`** (`139 µJ`) | `3.50 ms / 72.3 mW`<br>**`253 ± 3 µJ`** (`170 µJ`) | `3.32 ms / 74.6 mW`<br>**`248 ± 4 µJ`** (`170 µJ`) |
| **W5 `CONSOLIDATE`（纯求解, $N=20$）**<br>`t / P` ｜ **`E_tot ± U95` (`E_dyn`) / 轮** | `355 ms / 68.3 mW`<br>**`24.3 ± 0.3 mJ`** (`16.2 mJ`) | `392 ms / 69.8 mW`<br>**`27.4 ± 0.4 mJ`** (`18.1 mJ`) | `388 ms / 68.7 mW`<br>**`26.6 ± 0.4 mJ`** (`17.6 mJ`) |
| **W6 `PREDICT_HEAD_XIP`（$N=2000$）**<br>`t / P` ｜ **`E_tot ± U95` (`E_dyn`) / 次** | `0.776 ms / 105 mW`<br>**`81.4 ± 2.1 µJ`** (`63.7 µJ`) | `0.830 ms / 113 mW`<br>**`94.1 ± 1.3 µJ`** (`74.4 µJ`) | `0.831 ms / 103 mW`<br>**`85.5 ± 1.1 µJ`** (`66.2 µJ`) |
| **W7 `FLASH_AB_COMMIT`（Blocking 全提交, $N=4$）**<br>`t / P` ｜ **`E_tot ± U95` (`E_dyn`) / 次** | `1.88 s / 52.7 mW`<br>**`99.0 ± 2.1 mJ`** (`56.2 mJ`) | `2.99 s / 62.5 mW`<br>**`187 ± 4 mJ`** (`116 mJ`) | `3.05 s / 61.4 mW`<br>**`187 ± 4 mJ`** (`116 mJ`) |

### 关键实证观察与功耗物理解释
1. **微批更新降低单样本能耗约 `7.8×–8.9×`**：48 样本微批均摊 `Q15` 打包散度重压缩开销后，单样本总能耗由 `1.69–2.21 mJ` 降至 `205–253 µJ`（动态能耗 `139–170 µJ`）。
2. **`predict_head`（`103–113 mW`）高于 `consolidate`（`68–70 mW`）的物理机理**：`predict_head` 功率与 `IDLE_SPIN`（`107–109 mW`，连续 Flash 取指）处于同一水平，原因在于其内核为紧凑顺序的内部 Flash-XIP 权重流读 + 硬件 FPU 乘加循环，Flash 总线、ART 预取与 FPU 维持高翻转率；而 `consolidate` 包含大量打包下三角地址索引、浮点除法与 `sqrtf` 多周期流水线停顿，平均有效功耗明显更低。
3. **非易失持久化成本透明化**：单次 100 类纯计算巩固耗能约 `24.3–27.4 mJ`；计入单 Bank 128 KB 扇区擦除与流式编程的完整撕裂写可恢复 A/B 提交为 `99.0 mJ`（`D=179`, 1 扇区）至 `187 mJ`（`D=192`, 2 扇区）。

---

## 4. Phase P3 Stage 2：`spectrogram-to-label` 计算与能耗微基准（`Tiny-DSCNN INT8 + TinyACL D=192 Q15/Q15`）

数据来源：[logs/f412_stage2_e2e_d192_q15_raw_20261218.log](logs/f412_stage2_e2e_d192_q15_raw_20261218.log)、[logs/f412_stage2_e2e_ina219_raw_20261218.log](logs/f412_stage2_e2e_ina219_raw_20261218.log)（勘误见 [logs/ERRATA.md](logs/ERRATA.md)）。

### 4.1 零依赖纯 C99 标量参考 INT8 骨干、静态 `.bss` 复用与栈帧审计（Gate G7b）
- **骨干量化与 Flash 核算**：[`scripts/export_tiny_dscnn_int8_c.py`](../scripts/export_tiny_dscnn_int8_c.py) 从真实 KWS 检查点 `kws_tiny_dscnn_b15.pt` 折叠 13 层 `Conv2d + BatchNorm2d` 为对称 per-channel `int8` 权重 + post-ReLU `uint8` 激活（在 `N = 3,914` 条 Base-15 KWS 测试语谱图上：`Mean Feat CosSim = 0.999125`，相对 FP32 精度降幅 `-0.10 pp`）。理论纯参数估算为 `81,648 B`（`79.7 KB`），实际导出表含每通道 FP32 multiplier 与 bias 共 **`89,040 B`（`86.95 KB`）Flash**（[`tiny_dscnn_weights.c`](../firmware/stm32f412_tinyacl/Core/Src/tiny_dscnn_weights.c)）。该纯 C99 骨干系有意替代早期 TFLM/CMSIS-NN 路线，以实现零第三方依赖、确定性静态内存与透明位级核验。
- **静态 `.bss` 复用（`+0 B`）与栈帧安全审计**：纯 C99 Ping-Pong 激活引擎所需 **`30,720 B`（`30.00 KB`）** CNN Arena（低于理论 SRAM 模型中保守预留的 `36 KB`）直接复用在 `ws->L_packed`（`74,112 B`）中；`arm-none-eabi-size` 实测 `data + bss = 162,300 B`（`158.50 KB`，已含 8 KB 栈，App Flash `501.46 KB < 512 KB`），与 Stage 1 配置 3 逐字节一致（`+0 B` 额外 `.bss`）。  
  **但必须透明披露栈帧风险**：GCC `-fstack-usage`（[`tinyacl_f4_p3_suite.su`](../firmware/stm32f412_tinyacl/Release/Core/Src/tinyacl_f4_p3_suite.su)）显示 `tinyacl_f4_run_stage2_e2e_energy` 单函数栈帧达 **`5,968 B`**（`verify` 为 `4,392 B`，`p3_log` 为 `276 B`），主要来自局部 `raw_in[3,072]` 与 `mb_feats[1,536]`；`888 B` 栈水印仅覆 Stage 1，**不能覆盖 Stage 2**。全 8 KB 栈高水位实测及将 `raw_in`/`mb_feats` 迁入 `ws->L_packed` 剩余 `43.4 KB` 空闲尾部的零 `.bss` 栈瘦身已在 `Gate R56-C3` 立项。
- **片上特征位级核验（Gate G7b = `PASS`，仅 2 条样本）**：2 条真实 `32×32×3` KWS 语谱图在片上提取的 `192-d` L2 特征与 PyTorch INT8 参考一致：
  - Sample 0（`lbl=0`）：`max_abs_feat_err = 4.47e-08`, `cos_sim = 1.000000`（原值 `0.9999996`）, `bb_time = 295.0 ms`
  - Sample 1（`lbl=20`）：`max_abs_feat_err = 4.47e-08`, `cos_sim = 1.000000`（FP32 舍入内积 `1.0000001`）, `bb_time = 295.0 ms`
  *(注：当前 G7b 末尾额外调用了一次 `tinyacl_update_sample` 存在状态副作用，将在 `Gate R56-C1` 修复为只读核验。)*

### 4.2 端到端 5 窗口 `INA219` 估算能耗微基准（`spectrogram-to-label`，无音频前端）

> 核算口径同 §3：$V \approx 3.305\text{ V}$，$P_{\text{wfi}} = 22.9\text{ mW}$（`6.90 ± 1.01 mA`）。**重要语义限定**：W5 循环（[`tinyacl_f4_p3_suite.c#L655-L674`](../firmware/stm32f412_tinyacl/Core/Src/tinyacl_f4_p3_suite.c#L655-L674)）实际以 `idx = (b*8 + i) & 1` 交替复用上述 **2 条 KWS 测试样本各 24 次**，且初始头为开机 G7a 合成头（非 KWS Base-15 训练头），无注册后准确率。因此 W5 严格定义为 **“48 次原始张量骨干前向 + 6×`batch_i8(8)` + 巩固 + 双扇区 A/B 提交的运行时与能耗微基准”**，不代表“48 样本新关键词注册学习效果”。

| Stage 2 操作窗口（`F412ZG @ 100 MHz`, `D=192 Q15/Q15`, 标量 C99 骨干, 原始 `32×32×3` 语谱图输入） | 单次 DWT 时延 | 窗内均流±瞬时 SD / 均功率 | **单次估算总能耗 `E_tot ± U95`** | **单次动态能耗 `E_dyn` (扣 WFI)** |
| :--- | :---: | :---: | :---: | :---: |
| **W1 `IDLE_WFI`**（3 s Sleep 基线） | `3.000 s` | `6.90 ± 1.01 mA` / `22.9 mW` | `68.5 ± 1.5 mJ` / 3 s | — |
| **W2 `BACKBONE_ONLY`**（标量 `Tiny-DSCNN INT8`, $N=30$） | **`295.2 ms`** | `22.8 ± 2.4 mA` / `75.4 mW` | **`22.3 ± 0.3 mJ`** | `15.5 mJ` |
| **W3 `E2E_PREDICT`**（骨干 + 100 类 Flash-XIP 分类头, $N=30$） | **`295.9 ms`** | `22.9 ± 2.4 mA` / `75.7 mW` | **`22.4 ± 0.3 mJ`** | `15.6 mJ` |
| **W4 `E2E_SAMPLE_UPDATE`**（骨干 + 单样本在线更新, $N=20$） | **`322.6 ms`** | `22.7 ± 2.5 mA` / `75.0 mW` | **`24.2 ± 0.4 mJ`** | `16.8 mJ` |
| **W5 `E2E_MICROBENCH_48FWD`**（48×骨干前向 [2 样×24] + `6×batch_i8(8)` + Cholesky + 双扇区 A/B 提交） | **`17.48 s`** | `22.0 ± 3.5 mA` / `72.6 mW` | **`1.27 ± 0.02 J`** (`1,269 ± 19 mJ`) | **`0.87 J`** (`869 mJ`) |

### 4.3 审慎定量结论与测量边界说明
1. **分类头推理边际开销低于单次端到端窗口分辨率**：
   - DWT 精确时延差为 `+0.78 ms`（占 `295.2 ms` 的 `~0.26%`，与 Stage 1 孤立 `0.831 ms` 接近）；
   - 能耗侧，两个大窗口直接相减（`W3 - W2`）得 `+0.125 ± 0.216 mJ`（纯采样 95% CI 已大于差值本身，折合 `160 mW` 超出整片活跃功耗），表明其处于测量噪声包络内。因此端到端推理中分类头能耗改引 Stage 1 孤立实测 **`85.5 ± 1.1 µJ`（约 `0.38%`）**，在端到端总能耗中表述为 **`< 测量不确定度（≤ 0.6%）`**。
2. **单样本与 48 次前向微批更新的成本拆解**：
   - 单样本在线更新增加 `+27.4 ms`（`~8.5%`）与 `+1.94 ± 0.50 mJ`（`~8.0%`）；
   - `48×` 骨干前向 + `6×batch_i8(8)` + 巩固 + 双扇区 A/B 提交微基准总耗时 **`17.5 s`**、总估算能耗 **`1.27 ± 0.02 J`**，其中 `48×` 骨干前向约 `1.07 J`（`~84%`），TinyACL 增量统计 + Cholesky + 双扇区擦写提交残差为 **`200 ± 12 mJ`**（采样 95% CI `±6.0%`，约 `~16%`）。
   - *内部算术一致性核对（非独立精度验证）*：Stage 1 孤立算子加和为 `48 × 0.2476 + 187.34 = 199.2 mJ`，与 Stage 2 残差 `199.7 ± 11.9 mJ` 在测量不确定度内保持一致。
3. **标量参考实现边界**：本次片上 `Tiny-DSCNN INT8` 为**未启用 SIMD 的可移植标量 C99 参考实现实测值**（`295 ms / 帧`，不含 STFT/Log-Mel 前端）；若后续启用 SIMD 加速骨干，TinyACL 的绝对耗时与能耗不变，相对占比将相应抬升（未实测加速倍数前不做数值预测）。

---

## 5. Phase P3 状态与 `Gate R56-C/D` 后续硬件工单
- [x] **Stage 1（Head-Only）**：三配置物理 `<256 KB` SRAM1 + `.map` + VCP `E8-Val`（head-level, host-streamed features）+ 单次捕获 `INA219` 7 窗口（附完整不确定度预算）。
- [x] **Stage 2（计算流水线微基准）**：纯 C99 INT8 `Tiny-DSCNN`（`+0 B` `.bss` 复用、2 样本 Gate G7b 位级对齐、5 窗口运行时与能耗微基准）。
- [ ] **`Gate R56-C1`（P1 必做，路线 B）**：修复 G7b 状态副作用；扩展 VCP 支持原始 `32×32×3` `int8` 语谱图流，完成真实 KWS Base-15 初始头 + ≥3 个未见新词（各 48 条互不相同训练集语段）注册 + 冷启动恢复 + 不相交测试集准确率及全量 Zero-20 片上端到端准确率。
- [ ] **`Gate R56-C2`（P1 必做）**：`INA219` 3–5 次独立上电/交叉乱序重复测量（run-level SD）+ 两点电流校准 + 完整供电/VCP 隔离拓扑核查。
- [ ] **`Gate R56-C3`（P1 必做）**：全 8 KB 栈 `0xA5` 涂色高水位实测 + 将 `raw_in`/`mb_feats` 迁入 `ws->L_packed` 空闲尾部使 Stage 2 单帧降至 `<1.5 KB`（`.bss +0 B`）。
- [ ] **`Gate R56-C4`（P1 必做）**：F412ZG 板上稠密 `Deep SLDA Q15/Q15` 时延与能耗对照。
- [ ] **`Gate R56-D1 / D2`（P2 可选）**：`Gate R3-C`（`TINYACL_COV_BITS=7` + 重试 WCET 分布）、`100× MOSFET` 物理写中断回滚测试。
