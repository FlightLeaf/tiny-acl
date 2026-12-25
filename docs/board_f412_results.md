# NUCLEO-F412ZG 物理目标板真机实测记录（TinyACL v3.0 — Phase P3 + Gate R56-C / R3-C 完整硅验证闭环）

> **修订日期**：2026-12-21（完成 **`Gate R3-C` + `Gate R56-C1 / C2 / C3 / C4`** 全部物理真板硬件闭环；保留 2026-12-18 初始 Stage 1/2 逐字日志并新增全部 18 份 R56-C/R3-C 真机日志与 4 份汇总 CSV）  
> **实测范围界定**：
> - **Stage 1（Head-Only）与 `Gate R3-C`（`Q7/Q7 <128 KB SRAM`）**：四配置（`D=179 Q15/Q7`, `D=192 Q15/Q7`, `D=192 Q15/Q15`, **`D=192 Q7/Q7`**）物理 SRAM1 `.map` 审计 + VCP `E8-Val`（head-level, host-streamed features）+ `Gate R3-C` 200 微批真板流式实测最大时延（this-stream observed max）与重试对比 + 单 128 KB 扇区 Flash 提交能耗；
> - **Stage 2（`spectrogram-to-label` 标量 C99 骨干 + `TinyACL`）与 `Gate R56-C1`（路线 B 真端到端 KWS 准确率）**：片上纯 C99 BN 折叠 INT8 `Tiny-DSCNN`（`86.95 KB` Flash、`30.00 KB` Arena 复用 **`+0 B` 额外 `.bss`**，不含 STFT/Log-Mel 音频前端）+ 全 8 KB 栈高水位实测与栈帧瘦身（`Gate R56-C3`）+ $n=3$ 独立冷复位重复 `INA219` 能耗（`Gate R56-C2`）+ **真片上原始 `32×32×3` 语谱图流式 Base-15 + 3 未见新词注册（`yes/stop/left`，`N=1,050` 测试）与全 4 任务 KWS Zero-20（`N=1,000` 测试）冷启动准确率闭环（`Gate R56-C1`）**；
> - **板上稠密基线对照（`Gate R56-C4`）**：`Dense Deep SLDA Q15/Q15` 全稠密 `L_dense` 链接 OOM 证伪（`+10,064 B`）+ 借用打包 Cholesky 工作区的混合稠密 `.map`/DWT/3× `INA219` 实测。  
> **目标硬件平台**：ST **NUCLEO-F412ZG**（`STM32F412ZGT6`, Cortex-M4F @ **100 MHz**, FPv4-SP hard-float, Flash ART Accelerator 开启, **256 KB 单一连续 SRAM1 无 CCM**, **1 MB 单 Bank Flash** [ST DS11139 / RM0402]，ST-LINK SN `066BFF485671664867144117`）  
> **能耗测量平台**：外部独立读表端 `NUCLEO-H7A3ZI-Q`（SN `0034002C3038510634333935`）+ `INA219`（`R_shunt = 0.100 Ω` [标称 1% 容差], 地址 `0x40`, `PGA = ±40 mV /1` [`0.10 mA/LSB`], 硬件 8 次平均, `Config = 0x05DF`），串入 `F412ZG` `JP5 (IDD)` 供电轨；由 `F412ZG` 无 LED 负载引脚 **`PD14 (Arduino D10)`** 输出硬件窗口触发信号，全程关闭全部 3 颗板载 LED；测量期间 ST-LINK VCP 串口保持连接用于窗口日志记录。  
> **工程路径**：[`firmware/stm32f412_tinyacl`](../firmware/stm32f412_tinyacl)（ARM GCC `14.3.rel1`, Release `-O3`, `0 errors, 0 warnings`, 链接脚本 [`STM32F412ZGTX_FLASH.ld`](../firmware/stm32f412_tinyacl/STM32F412ZGTX_FLASH.ld): `512 KB` App Flash + `512 KB` 保留 A/B 槽位, `_Min_Heap_Size = 0`, `_Min_Stack_Size = 8 KB`；自动化构建脚本 [`scripts/build_f412_firmware.py`](../scripts/build_f412_firmware.py)）  
> **原始逐字日志与汇总 CSV 真源**：
> - 日志勘误表：[logs/ERRATA.md](logs/ERRATA.md)
> - **Gate R56-C / R3-C 汇总 CSV（4 份）**：[`r56_f412_ina219_repeat_summary.csv`](../results_summary/r56_f412_ina219_repeat_summary.csv) ｜ [`r56_f412_r3c_q7_wcet.csv`](../results_summary/r56_f412_r3c_q7_wcet.csv) ｜ [`r56_f412_stage2_real_enroll_kws.csv`](../results_summary/r56_f412_stage2_real_enroll_kws.csv) ｜ [`r56_f412_stage2_zero20_e2e_acc.csv`](../results_summary/r56_f412_stage2_zero20_e2e_acc.csv) ｜ [`r56_ina219_uncertainty_budget.csv`](../results_summary/r56_ina219_uncertainty_budget.csv)
> - **Gate R3-C（`D=192 Q7/Q7 <128 KB SRAM` 单扇区 + 200 微批本流最大时延）**：[f412_d192_q7q7_boot_raw.log](logs/f412_d192_q7q7_boot_raw.log) ｜ [f412_d192_q7q7_map_summary.txt](logs/f412_d192_q7q7_map_summary.txt) ｜ [f412_r3c_q7q7_wcet_vcp_raw.log](logs/f412_r3c_q7q7_wcet_vcp_raw.log) ｜ [f412_d192_q7q7_e7_f4_raw.log](logs/f412_d192_q7q7_e7_f4_raw.log) ｜ [f412_d192_q7q7_e7_ina219_raw.log](logs/f412_d192_q7q7_e7_ina219_raw.log)
> - **Gate R56-C1（路线 B 真端到端 KWS 注册 & Zero-20）**：[f412_stage2_real_enroll_kws_raw.log](logs/f412_stage2_real_enroll_kws_raw.log) ｜ [f412_stage2_zero20_e2e_acc_raw.log](logs/f412_stage2_zero20_e2e_acc_raw.log)（[`scripts/run_f412_vcp_e2e_kws.py`](../scripts/run_f412_vcp_e2e_kws.py)）
> - **Gate R56-C2 / C3（`D=192 Q15/Q15` 3× 冷复位重复能耗 & 全 8 KB 栈审计）**：[f412_d192_q15_r56_map_summary.txt](logs/f412_d192_q15_r56_map_summary.txt) ｜ [f412_d192_q15_e7_rep3_f4_raw.log](logs/f412_d192_q15_e7_rep3_f4_raw.log) ｜ [f412_d192_q15_e7_rep3_ina219_raw.log](logs/f412_d192_q15_e7_rep3_ina219_raw.log) ｜ [f412_d192_q15_stage2_rep3_f4_raw.log](logs/f412_d192_q15_stage2_rep3_f4_raw.log) ｜ [f412_d192_q15_stage2_rep3_ina219_raw.log](logs/f412_d192_q15_stage2_rep3_ina219_raw.log)
> - **Gate R56-C4（板上稠密 `Deep SLDA` OOM 证伪 & 混合稠密对照）**：[f412_dense_slda_full_oom_linker.txt](logs/f412_dense_slda_full_oom_linker.txt) ｜ [f412_dense_slda_q15_map_summary.txt](logs/f412_dense_slda_q15_map_summary.txt) ｜ [f412_dense_slda_q15_boot_raw.log](logs/f412_dense_slda_q15_boot_raw.log) ｜ [f412_dense_slda_q15_rep3_ina219_raw.log](logs/f412_dense_slda_q15_rep3_ina219_raw.log)
> - **初始 Stage 1 三配置与 `E8-Val` 历史基线日志（2026-12-18）**：[f412_d179_q7_serial_raw_20261218.log](logs/f412_d179_q7_serial_raw_20261218.log) ｜ [f412_d192_q7_serial_raw_20261218.log](logs/f412_d192_q7_serial_raw_20261218.log) ｜ [f412_d192_q15_serial_raw_20261218.log](logs/f412_d192_q15_serial_raw_20261218.log) ｜ [f412_e8_vcp_stream_raw.log](logs/f412_e8_vcp_stream_raw.log)

---

## 1. 四配置 + 稠密基线物理 SRAM1、算子时延与真 Flash A/B XIP 实测矩阵

> **持久化协议与单 Bank 阻塞说明**：F412 为单 Bank Flash，A/B 擦写提交期间为 **blocking persistence commit**（按 ST DS11139 标称 `10,000` 次/扇区擦写耐久，双槽交替均衡支持 **`20,000` 次提交**）；该协议为**撕裂写可恢复的双扇区 A/B 提交协议**（主机 NOR 撕裂仿真 + 双板跨复位/RAM 擦空恢复实证；物理擦写中途供电切断未注入实测）。  
> **能耗不确定度口径**：`±U95` 由 [`r56_f412_ina219_repeat_summary.csv`](../results_summary/r56_f412_ina219_repeat_summary.csv) 合成，包含跨独立冷复位的 **Type-A 轮间方差**（`n=3` 轮实测 CV 仅 `0.07%–0.50%`）与 **Type-B 未校准仪表系统误差**（INA219 `±0.5%` 增益、`±1.0%` 分流电阻、`0.1 mA` LSB、`±0.2%` 电压、`±0.04%` 时钟，合成 `~1.3%–2.6%`）。

| 实测指标（`STM32F412ZGT6 @ 100 MHz`, Release `-O3`, `0 B` 堆, `0 B` W-RAM XIP） | **`D=179, Q15/Q7`**<br>(`MV2-Tiny`) | **`D=192, Q15/Q7`**<br>(`Tiny-DSCNN`) | **`D=192, Q15/Q15`**<br>(`Lossless`, $n=3$) | **`D=192, Q7/Q7`**<br>(`Gate R3-C`, `<128 KB`) | **`Dense SLDA Q15/Q15`**<br>(`Gate R56-C4`, $n=3$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **App Flash (`text+data`, 上限 `512 KB`)** | `367.8 KB` | `390.6 KB` | `502.61 KB` *(含 DSCNN)* | `502.56 KB` *(含 DSCNN)* | `170.55 KB` *(仅头端)* |
| **总静态 RAM（含 8 KB 栈, `0 B` 堆）** | **`124.15 KB`** (`+131.85`) | **`139.75 KB`** (`+116.25`) | **`158.50 KB`** (`+97.50`) | **`121.65 KB` (`<128 KB`)** | **`194.20 KB`** *(全稠密 $L$: **OOM `+10,064 B`**)* |
| ↳ `state` / `workspace` (`sizeof`) | `50.14 / 65.03 KB` | `56.13 / 74.62 KB` | `74.88 / 74.62 KB` | **`38.04` / `74.62 KB`** | `110.69 (+35.8) / 74.62 KB` |
| ↳ 全 8 KB 栈 `0xA5` 峰值（含 Stage 2 / VCP） | `888 B` *(仅 Stage 1)* | `888 B` *(仅 Stage 1)* | **`2,384 B` (裕量 `5,808 B`)** | **`2,336 B` (裕量 `5,856 B`)** | — |
| **`sample_update` DWT / `E_tot ± U95` (`E_dyn`)** | `23.8 ms`<br>`1.69±0.02 (1.14) mJ` | `27.4 ms`<br>`1.97±0.03 (1.32) mJ` | `26.7 ms`<br>`2.14±0.04 (1.55) mJ` | `27.6 ms`<br>`2.08±0.03 (1.47) mJ` | `21.7 ms`<br>`1.53±0.03 (1.05) mJ` |
| **`batch_update(48)` 每样 / `E_tot ± U95` (`E_dyn`)** | `2.90 ms`<br>`205±3 (139) µJ` | `3.50 ms`<br>`253±3 (170) µJ` | `3.45 ms`<br>`251±4 (174) µJ` | `3.32 ms`<br>`249±3 (176) µJ` | `3.22 ms`<br>`222±3 (151) µJ` |
| **`consolidate` / `E_tot ± U95` (`E_dyn`)** | `355 ms`<br>`24.3±0.3 (16.2) mJ` | `392 ms`<br>`27.4±0.4 (18.1) mJ` | `408 ms`<br>`28.0±0.4 (18.9) mJ` | `360 ms`<br>`24.3±0.3 (16.3) mJ` | `345 ms`<br>`23.9±0.3 (16.3) mJ` |
| **`predict_head` (100 类 XIP) / `E_tot ± U95`** | **`0.776 ms`** / `81.4±2.1 µJ` | **`0.830 ms`** / `94.1±1.3 µJ` | **`0.831 ms`** / `96.5±1.3 µJ` | **`0.757 ms`** / `82.2±1.1 µJ` | 同 Flash-XIP 头 |
| **真内部 Flash A/B 槽位与编程字节** | `1×128 KB` (`122,968 B`) | `2×128 KB` (`134,304 B`) | `2×128 KB` (`153,508 B`) | **`1×128 KB` (`115,780 B`)** | — |
| **Blocking Flash 提交 / `E_tot ± U95` (`E_dyn`)** | `1.88 s`<br>`99.0±2.1 (56.2) mJ` | `2.99 s`<br>`187±4 (116) mJ` | `3.04 s`<br>`182±4 (114) mJ` | **`1.83 s`**<br>**`95.9±2.1 (55.4) mJ` (-47%)** | — |
| **Gate G7a（`max_rel_err` / `top1` / `retries`）** | `8.17e-6` / `32/32` / `0` | `4.80e-5` / `32/32` / `0` | `1.50e-5` / `32/32` / `0` | **`9.39e-7` / `32/32` / `0`** | Fixed $\epsilon=10^{-4}$ (Q7 失败 `48/72`) |

---

## 2. `Gate R3-C`：`D=192 Q7/Q7 (<128 KB SRAM)` 真板 200 微批流式实测最大时延与单扇区实测

数据来源：[logs/f412_r3c_q7q7_wcet_vcp_raw.log](logs/f412_r3c_q7q7_wcet_vcp_raw.log) ｜ [`results_summary/r56_f412_r3c_q7_wcet.csv`](../results_summary/r56_f412_r3c_q7_wcet.csv)（[`scripts/run_f412_r3c_q7_wcet.py`](../scripts/run_f412_r3c_q7_wcet.py)）。在 `NUCLEO-F412ZG` 上烧录 `TINYACL_COV_BITS=7, TINYACL_PROTO_BITS=7, TINYACL_USE_CUM_WIGNER=1`（静态 RAM **`121.65 KB < 128 KB`**，满足 128 KB 级 **SRAM** 预算；注：当前全功能镜像含 `Tiny-DSCNN` 权重与测试服务占 App Flash `502.56 KB` + A/B 双槽 `256 KB` = `758.56 KB`，超出 `STM32F411RE` 的 `512 KB` Flash，故此处仅代表 SRAM 级验证，F411RE 整机部署尚待裁剪 head-only 镜像另行验证），以真实 `Tiny-DSCNN INT8` KWS Zero-20 特征（4 任务 × 5 未知词 = `1,600` 样本，分为 **200 个 8 样本微批**触发 200 次连续 Q7 重量化），同板同流对比 **`QA-OAS-Cum (c_q'=1.0)`** 与 **`OAS-only (c_q=0.0)`**：

| 真板指标（`STM32F412ZG @ 100 MHz`, `D=192 Q7/Q7`, 20 个流式检查点 + 4 任务单扇区 A/B 提交） | **`QA-OAS-Cum (c_q'=1.0, +4 B)`** | **`OAS-only (c_q=0.0)`** | 实测工程差异 |
| :--- | :---: | :---: | :--- |
| **初始 Cholesky 失败/重试步数（总重试 / 单步最大重试）** | **`0 / 20` (`Total=0, Max=0`)** | **`20 / 20` (`Total=87, Max=5`)** | 消除本流 100% 重试抖动（固件仍保留 8 步有界重试兜底） |
| **`consolidate` 时延：Min / P50 / P95 / 本流实测最大值 (`obs. max`)** | `209.6 / 245.8 / 281.7 / 281.8 ms` | `219.2 / 300.2 / 322.8 / 341.5 ms` | 本流观测最大值 `+21.2%`；同类别数下最高 **`+112.2 ms (+53.5%)`**（`mb=10`: `209.6→321.8 ms`） |
| **Zero-20 精度：`AIA` / `Last (N=1,000)` / 冷启动恢复** | **`68.62%` / `61.20%`** / `61.20% (PASS)` | `68.03%` / `60.90%` / `60.90% (PASS)` | 避免几何重试过冲，`AIA +0.59 pp` |
| **单 128 KB 扇区 A/B Flash 提交均值（`PingPong = PASS`）** | **`1,661.0 ms`** (`E7`: `95.9±2.1 mJ`) | `1,714.1 ms` | 相比双扇区 `Q15/Q15` 省能 **47.2%**、提速 **40%** |

*客观工程说明*：`OAS-only` 的重试倍率为实测 `1.21×–1.54×`（并非夸张的 `3×–5×`），因 C99 Cholesky 在首个非正定对角元 $i<D$ 即提前终止并进入几何抖动重试；`QA-OAS-Cum` 则在同一任务类别数内保持 `±0.2 ms` 严格恒定时延。

---

## 3. `Gate R56-C1`（路线 B）：真片上端到端 KWS 新词注册与 Zero-20 准确率闭环

数据来源：[logs/f412_stage2_real_enroll_kws_raw.log](logs/f412_stage2_real_enroll_kws_raw.log) ｜ [logs/f412_stage2_zero20_e2e_acc_raw.log](logs/f412_stage2_zero20_e2e_acc_raw.log) ｜ [`r56_f412_stage2_real_enroll_kws.csv`](../results_summary/r56_f412_stage2_real_enroll_kws.csv) ｜ [`r56_f412_stage2_zero20_e2e_acc.csv`](../results_summary/r56_f412_stage2_zero20_e2e_acc.csv)（[`scripts/run_f412_vcp_e2e_kws.py`](../scripts/run_f412_vcp_e2e_kws.py)）。

- **全链路片上执行、低数据协议口径与 DoD 说明**：主机仅经 `USART3` VCP 发送原始 `32×32×3` `int8` 语谱图（`TINY_DSCNN_INPUT_SCALE = 3.81935901e-02`，`spectrogram-to-label` 不含 STFT 前端），在 `F412ZG` 芯片上依次完成：`tiny_dscnn_forward_i8`（30 KB Arena 复用 `ws->L_packed`，`+0 B .bss`）→ `tinyacl_update_batch_i8(8)` → `tinyacl_flash_consolidate_and_commit` → **`memset(st, 0)` 擦空 RAM + `tinyacl_flash_recover()` 冷启动恢复** → 不相交官方测试语谱图片上 `Tiny-DSCNN + Flash-XIP` 分类；严格使用 Speech Commands v2 官方 `train/test` 划分，**零测试样本参与任何更新**。
  - **与主表 Table 2 的协议区别（R7-3 诚实口径）**：Table 2（`76.62%`）基于完整 Speech Commands v2 训练集与全部 `N=5,504` 官方测试集（head-level）；本节为**低数据量片上探索性部署演示**（Base-15 与 Zero-20 每词仅 `32` 条官方训练语段、`yes/stop/left` 每词 `48` 条；评测集为分层子集 `N=1,050` [Base-15 每类 40 + 新词每类 150] 与 `N=1,000` [Zero-20 每类 50]），因此 Zero-20 `66.10%` 与主表 `76.62%` 约 `10.5 pp` 差值源于训练量差异而非 C99 精度退化；`100.00% / 99.70%` 匹配率是指与**同一低数据协议下的 PyTorch 参考**逐条一致。
  - **DoD 范围修订声明**：原 R56-C1 计划建议“3 新词 × 3 轮独立重复”，当前完成的是**固定 1 轮 3 新词顺序注册（`yes → stop → left`）+ 1 轮完整 20 未见词 4 任务 Zero-20 流**（以 20 词覆盖广度替代单组 3 轮重复；如需补 3 轮多词序重复，列为可选 P2 增量）。

### 3.1 Base-15 初始头 + 3 个未见新词顺序注册（`yes` / `stop` / `left`，每词 48 条互不相同官方训练语段）

| 注册阶段（`D=192 Q15/Q15`, `QA-OAS-Cum`, 全部 `0` 重试） | 原始训练语谱图 | 活跃槽位与代际 | 片上计算+提交耗时 | 冷启动恢复后不相交测试集片上准确率 | 与 PyTorch INT8 预测一致率 |
| :--- | :---: | :---: | :---: | :--- | :---: |
| **Step 0: Base-15 初始头**（15 个预训练已知词） | `480` (`15×32`) | Slot B (`Gen 30`) | `commit 2.84 s` | Base-15 (`N=300`): **`96.00%`** | **`100.00%` (`300/300`)** |
| **Step 1: + `'yes'`**（id=33，骨干未见） | `48` 条独立语段 | Slot A (`Gen 31`) | **`17.16 s`** (`bb 14.13s + upd 0.26s + com 2.77s`) | Base-15 `94.00%` ｜ **`yes = 94.0%`** ｜ All `94.00%` (`N=200`) | **`100.00%` (`200/200`)** |
| **Step 2: + `'stop'`**（id=26，骨干未见） | `48` 条独立语段 | Slot B (`Gen 32`) | **`17.34 s`** (`bb 14.14s + upd 0.26s + com 2.94s`) | Base-15 `91.33%` ｜ `yes 92.0%`, **`stop 90.0%`** ｜ All `91.20%` (`N=250`) | **`100.00%` (`250/250`)** |
| **Step 3: + `'left'`**（id=15，骨干未见） | `48` 条独立语段 | Slot A (`Gen 33`) | **`17.16 s`** (`bb 14.14s + upd 0.26s + com 2.76s`) | **终态 `N=1,050`（`600 Base-15 + 450 Novel`）**：<br>**Base-15 保持 `95.00%`**（仅 `-1.00 pp`）｜ **3 新词均值 `85.33%`**（`yes 89.3%`, `stop 84.0%`, `left 82.7%`）｜ **18 类总计 `90.86%`** | **`100.00%` (`1,050/1,050`)** |

### 3.2 全 4 任务 KWS Zero-20 片上端到端流式增量学习（20 个骨干未见词，`N=1,000` 测试）

| 增量任务（每词 32 条官方训练语谱图，全部 `0` 重试） | 新增 5 个未见词 | 槽位与提交耗时 | 冷启动后片上端到端准确率 | PyTorch INT8 参考 / 逐条一致率 | 单帧推理 (`bb + XIP head`) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **T0** | `backward, bed, bird, cat, dog` | Slot B Gen 34 (`2.81 s`) | `76.00%` (`N=100`) | `76.00%` / `100.00%` | `294.50 + 0.114 ms` |
| **T1** | `follow, forward, go, happy, house` | Slot A Gen 35 (`2.82 s`) | `65.00%` (`N=200`) | `65.00%` / `100.00%` | `294.50 + 0.208 ms` |
| **T2** | `learn, left, nine, one, right` | Slot B Gen 36 (`2.82 s`) | `61.67%` (`N=300`) | `62.00%` / `99.33%` | `294.49 + 0.302 ms` |
| **T3** | `stop, three, tree, wow, yes` | Slot A Gen 37 (`2.76 s`) | **`66.10%` (`N=1,000`)** | **`66.10%` / `99.70%` (`997/1,000`)** | `294.48 + 0.396 ms` |
| **汇总** | **20 类全零重叠** | **4× PingPong PASS** | **`AIA 67.19%` / `Last 66.10%`** | `AIA 67.28%` / `Last 66.10%` (`d=0.00 pp`) | **全 8 KB 栈峰值 `2,328 B / 8,192 B`** |

---

## 4. `Gate R56-C2` & `Gate R56-C3`：Stage 2 3× 独立冷复位重复能耗与全 8 KB 栈瘦身审计

数据来源：[`r56_f412_ina219_repeat_summary.csv`](../results_summary/r56_f412_ina219_repeat_summary.csv)、[logs/f412_d192_q15_stage2_rep3_ina219_raw.log](logs/f412_d192_q15_stage2_rep3_ina219_raw.log)、[logs/f412_d192_q15_r56_map_summary.txt](logs/f412_d192_q15_r56_map_summary.txt)。

- **零 `.bss` 栈帧瘦身与全 8 KB 栈 `0xA5` 实测（`Gate R56-C3`）**：将 `raw_in[3,072]` 迁至 `ws->L_packed + 32768` 空闲尾部（CNN Arena 仅占 `0..30719`，零地址混叠、`+0 B .bss`），消除 `logits[100]` 栈数组并拆离 W4/W5 辅助函数后：
  - `arm-none-eabi-gcc -fstack-usage`（以当前终版构建目录 `build_d192_q15` 为准，取代旧 `Release/` 历史残留产物）确认全部应用函数单帧 **`≤ 1,736 B`**（`stage2_e2e_verify`: `4,392 B → 920 B`；`stage2_e2e_energy`: `5,968 B → <276 B`，W5 帧 `1,672 B`），且 `D=192 Q15/Q15` 总静态 RAM 仍精确保持 **`162,300 B`（`158.50 KB`，`+0 B`）**；
  - 入口对 `_estack - 8192` 全栈涂色 `0xA5` 后实测真实全系统高水位（含 `main` + HAL + UART + `printf` + SysTick ISR + `Tiny-DSCNN` + `TinyACL`）：**Stage 2 全 5 窗口后 `2,384 B / 8,192 B`（裕量 `5,808 B`，占 29.1%）**，**2,424 帧 VCP E2E 后 `2,328 B / 8,192 B`（裕量 `5,864 B`）**，且 G7b 末尾自动恢复 Flash 快照彻底消除状态副作用。
- **Stage 2 标量 C99 5 窗口 $n=3$ 独立冷复位重复能耗（`Gate R56-C2`，`D=192 Q15/Q15`, `P_wfi = 22.27±0.06 mW`）**：

| Stage 2 窗口（$n=3$ 次独立冷复位重复，`F412ZG @ 100 MHz`） | DWT 单次时延 | 均功率（均值±轮间 SD） | 轮间 `E_tot` 均值±SD (`CV`) | 合成 `E_tot ± U95` (`E_dyn`) | 边际拆解与说明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **W1 `IDLE_WFI`**（3 s Sleep 基线） | `3.000 s` | `22.27 ± 0.06 mW` | `66.81 ± 0.19 mJ` (`0.28%`) | `66.81 ± 1.24 mJ` | — |
| **W2 `BACKBONE_ONLY`**（标量 `Tiny-DSCNN INT8`, $N=30$） | `294.7 ms` | `75.16 ± 0.18 mW` | `22.15 ± 0.05 mJ` (`0.24%`) | `22.15 ± 0.33 (15.58) mJ` | 标量参考实现（未启用 SIMD） |
| **W3 `E2E_PREDICT`**（骨干 + 100 类 Flash-XIP, $N=30$） | `295.5 ms` | `75.05 ± 0.12 mW` | `22.18 ± 0.03 mJ` (`0.15%`) | `22.18 ± 0.33 (15.60) mJ` | 头端时延 `+0.77 ms (~0.26%)`；差值能耗低于测量分辨率，孤立 Stage 1 头为 `96.5±1.3 µJ (~0.44%)` |
| **W4 `E2E_SAMPLE_UPDATE`**（骨干 + 单样本更新, $N=20$） | `321.3 ms` | `75.53 ± 0.15 mW` | `24.27 ± 0.05 mJ` (`0.20%`) | `24.27 ± 0.39 (17.11) mJ` | 头端增加 `+26.7 ms (+9.0%)` / `+2.12 mJ (+9.6%)` |
| **W5 `MICROBENCH_48FWD`**（48×前向 + `6×batch(8)` + 双扇区提交） | **`17.46 s`** | `72.24 ± 0.09 mW` | `1,261.1 ± 3.9 mJ` (`0.31%`) | **`1.26 ± 0.02 (0.87) J`** | 含全 8 KB 栈实测 `2,384 B`；对应真实注册准确率见 §3.1 |

---

## 5. `Gate R56-C4`：F412ZG 板上稠密 `Deep SLDA Q15/Q15` 基线对照与 OOM 证伪

数据来源：[`tinyacl_f4_dense_baseline.c`](../firmware/stm32f412_tinyacl/Core/Src/tinyacl_f4_dense_baseline.c)、[logs/f412_dense_slda_full_oom_linker.txt](logs/f412_dense_slda_full_oom_linker.txt)、[logs/f412_dense_slda_q15_map_summary.txt](logs/f412_dense_slda_q15_map_summary.txt)、[logs/f412_dense_slda_q15_rep3_ina219_raw.log](logs/f412_dense_slda_q15_rep3_ina219_raw.log)。
1. **朴素全稠密布局无法在 256 KB F412ZG 链接**：当协方差状态 `S_dense[192×192]`（`72.00 KB`）与求解工作区 `L_dense[192×192]`（`144.00 KB`）均采用稠密存储时，ARM GCC 链接器直接报错 **`region 'RAM' overflowed by 10064 bytes`**（即使已将分类头权重卸载至 Flash XIP），从物理链接器层面证实了 TinyACL 打包下三角 Cholesky 工作区的必要性。
2. **混合稠密对照的真实工程权衡**：即便慷慨地为 `Dense Deep SLDA Q15/Q15` 借用 TinyACL 的打包 Cholesky 工作区（`74.62 KB`），其静态 RAM 仍高达 **`198,864 B`（`194.20 KB`）**，较 TinyACL `Q15/Q15`（`158.50 KB`）多占 **`+35.71 KB`**、较 `Q7/Q7`（`121.65 KB`）多占 **`+72.55 KB`**；在算子耗时与能耗侧，其 `batch_update(48)`（`3.22 ms / 222 µJ/样`）与 `consolidate`（`345 ms / 23.9 mJ`，采用固定 $\epsilon=10^{-4}$ 且**不含 OAS/Cum 统计遍历**，因此 `6–15%` 的巩固时延差同时包含布局与 OAS 统计开销，并非纯布局差）。这清晰、诚实地量化了 TinyACL 的系统权衡：以可忽略的离线巩固增量换取**免链接器 OOM、节省 35.7–72.6 KB 稀缺 SRAM、实现 `<128 KB SRAM` 单扇区 Flash 省能 47% 与跨位宽免调参 0 重试**。

---

## 6. 零 Flash 膨胀 VCP 10 任务 `E8-Val` 验证（`D=179 Q15/Q7`, Head-Level Host-Streamed Features）

数据来源：[logs/f412_e8_vcp_stream_raw.log](logs/f412_e8_vcp_stream_raw.log)（[`scripts/run_f412_vcp_e8.py`](../scripts/run_f412_vcp_e8.py)）：`MobileNetV2-Tiny W8A8` 预提取 CIFAR-100 `2,000` 训 / `1,000` 测特征经 `USART3` 以 8 样本微批（250 次重量化）灌入 `F412ZG`，10 任务 A/B Ping-Pong 全部 `0` 重试，取得 **`AIA 66.71% / Last 45.50%`**（PyTorch 整批参照 `66.79% / 46.20%`），擦空 RAM 冷启动恢复 `45.50% PASS`。

---

## 7. Phase P3 & `Gate R56-C / R3-C` 硬件工单终态核验表
- [x] **Stage 1（Head-Only）**：三配置物理 `<256 KB` SRAM1 + VCP `E8-Val` + `INA219` 误差预算。
- [x] **`Gate R3-C`（真板 `Q7/Q7 <128 KB SRAM` + 单扇区 + 200 微批实测最大时延）**：`121.65 KB < 128 KB` SRAM（全镜像 Flash `758.56 KB`），单 128 KB 扇区 `95.9 mJ`（`-47%`），`QA-OAS-Cum` `0/20` 重试（本流最大 `281.8 ms`）vs `OAS-only` `20/20`（`87` 重试，最大 `341.5 ms`）。
- [x] **`Gate R56-C1`（路线 B 真片上低数据端到端 KWS 注册与 Zero-20 准确率，修订后 DoD：单轮 3 新词 + 20 词 Zero-20）**：Base-15 (`96.0%→95.0%`) + `yes/stop/left` (`85.33%`)，终态 `N=1,050` **`90.86%` (`100.00%` 匹配同协议 PyTorch)**；Zero-20 `N=1,000` **`66.10%` (`99.70%` 匹配同协议 PyTorch)**，全 `0` 重试冷启动 PASS。
- [x] **`Gate R56-C2`（`INA219` 多轮独立冷复位重复）**：Stage 1×3、Stage 2×3、Dense SLDA×3 轮间 CV `0.07%–0.50%`，合成 95% 不确定度入表。
- [x] **`Gate R56-C3`（全 8 KB 栈水印与零 `.bss` 帧瘦身）**：应用单帧 `≤1,736 B`，全系统 8 KB 栈实测峰值 **`2,328–2,384 B / 8,192 B`**（裕量 `>5.8 KB`），G7b 副作用清零。
- [x] **`Gate R56-C4`（板上稠密 `Deep SLDA` 对照）**：全稠密 $L$ 链接器 OOM (`+10,064 B`)；混合稠密 `194.20 KB` + 3× DWT/INA219 入表。
- [ ] **`Gate R56-D2`（P2 可选）**：`100× MOSFET` 物理擦写中途供电切断注入（不阻塞会议主线，当前严格保持“撕裂写安全”准确表述）。
