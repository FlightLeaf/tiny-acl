# TinyACL v3.0 阶段总结报告（Phase P0–P2 整改闭环与 H7A3 真机实测）

> **报告日期**：2026-12-15  
> **数据原则**：本报告严格以仓库内已入库的单一事实真源（`results_summary/*.csv|json`、`docs/logs/h7a3*_raw_20261215.log`、`paper_assets/tables/table1–4.tex`）为唯一依据，**不夸大收益、不隐瞒弱项与未测项、明确区分“已实证结论”与“待 Phase P3 验证边界”**。  
> **对照基线**：[review_report_20261215.md](review_report_20261215.md) ｜ [review_response_20261215.md](review_response_20261215.md) ｜ [rectification_plan_20261215.md](rectification_plan_20261215.md)

---

## 1. 阶段完成总览（截至 2026-12-15 20:05）

| 阶段 | 对应工单 | 完成状态 | 核心事实产出 |
| :---: | :--- | :---: | :--- |
| **Phase P0** | `R-P0-1 ~ R-P0-5`（红线止血与口径统一） | ✅ **100% 完成** | 统一全方法对称 Peak SRAM 公式；撤回 `<128 KB` / `zero-tuning` / `FP32 Upper` 等过度措辞；输出 `e0_verdict.json` 自动裁决与 `e1_verified_final_ckpt.json` 同权重复验；固化原始日志与精简 CSV 入库。 |
| **Phase P1** | `R-P1-1 ~ R-P1-4`（生死消融 + 强基线 + 协议合规） | ✅ **100% 完成** | 在 AutoDL Tesla T4 上跑完 4 组完整整改实验，补齐 `OAS-only (c_q=0)`、`Deep SLDA`、`FeCAM`、视觉真多类序 3-Seed、标准 `B50-Inc50`、音频 KWS 3-Seed E4 与 `Raw Ridge` 归因审计；一键重生成出版级 Fig.1–4 与 Table 1–4。 |
| **Phase P2** | `R-P2-1 ~ R-P2-4`（C99 固件 + 真 Flash + E8-Full） | ✅ **100% 完成** | 实现通用双扇区 A/B NOR Flash HAL、Host 物理仿真器、H7A3 真 Bank-2 驱动（MPU Region 1 Non-Cacheable）、零 W-RAM XIP、`Q15/Q15` C99、`0xA5` 栈涂色与真实 10 任务 CIFAR-100 `E8-Full`；**5 套 Host 配置 + NUCLEO-H7A3ZI-Q 真机 2 轮复测全部 0 warnings PASS**。 |
| **Phase P3** | `R-P3-1 ~ R-P3-3`（主目标板 + 能耗 + 投稿成稿） | ⏳ **待硬件到货** | **尚未执行**：`NUCLEO-F412ZG`（物理 256 KB SRAM1）实板链接与测试、端到端 CNN 骨干推理延迟、`INA219` 活跃窗口能耗实测与英文论文成稿。 |

---

## 2. Phase P0 核实结论（口径纠偏与历史 Bug 清理）

1. **统一对称 Peak SRAM 核算（`src/tinyacl/utils/sram_estimator.py`）**：
   - 全部方法（含 TinyACL 与全部基线）统一按
     $$\text{Peak SRAM} = \text{State} + \max(\text{Forward\_Arena},\ \text{Solver\_Workspace}) + 8\text{ KB (Stack)} + 5\text{ KB (HAL)}$$
     核算（`D=179` 工作区 `65.03 KB`，`D=192` 工作区 `74.62 KB`）。
   - **已撤回的旧表述**：此前仅计 `State + Arena` 而漏计 `74.6 KB` Cholesky 工作区的“严格 `<128 KB`”说法已全仓撤回；诚实口径下 TinyACL 各配置统一 Peak SRAM 为 **`127.8–162.5 KB`**（仍严格 `< 256 KB`，为 STM32F412ZG 保留 `93–128 KB` 裕量）。
2. **E0 预注册门控自动裁决（`results_summary/e0_verdict.json`）**：
   - 自动判定为 **`BRANCH_B_LESS_IS_MORE_NATIVE_D_WINS`**：在 `≤96 KB` 状态下，最优固定线性 RP 投影臂 `A2 (SeedRP512 CORE-ACL r=32, 85.06 KB)` 在 Hard CIL 上较原生维 `A0 (49.64 KB)` 低 **`-1.80 pp`**（95% CI `[-1.94, -1.68]`）且状态大 **`1.71×`**。
   - **诚实范围限定**：该证伪仅针对“冻结极小骨干 + 固定线性随机投影 + `<256 KB` 预算”区间，且 `e0_verdict.json` 已明确记录**远域 CORe50 的 Branch C 检验尚未执行**。
3. **E1 同 Checkpoint 精度复验（`results_summary/e1_verified_final_ckpt.json`）**：
   - 纠正旧脚本“FP32 报 best epoch、INT8/INT4 测 final epoch”的不一致问题，对 4 个本地视觉 `.pt` 统一用最终权重复评：INT8 PTQ 掉点均 `≤ 0.10 pp`（`MV2 C100 B50`: `75.82→75.72%`，`DSCNN C100 B50`: `71.36→71.48%`，`MV2 C10`: `91.81→91.76%`，`DSCNN C10`: `88.13→88.26%`）；而 **INT4 PTQ 在视觉上严重退化**（`-8.05 ~ -27.21 pp`），已撤回旧 `phase0` 中基于 4 类子集得出的“INT4 仅掉 2.95 pp”错误结论。

---

## 3. Phase P1 实证结果与客观边界分析（真源：`results_summary/p1_*.csv`）

### 3.1 `R-P1-1` 生死消融：`OAS-only (c_q=0)` vs `Deep SLDA Fixed (1e-4)` vs `QA-OAS (c_q=0.5..4.0)`

覆盖 **10 组完整轨道**（视觉 `MV2 50%-Ov.` W8/W4 × CIL/Si-Blurry、视觉 `DSCNN Zero-Ov.` W8/W4 × CIL/Si-Blurry、音频 `KWS Zero-Ov.` W8 × CIL/Si-Blurry，每组 3 seeds × 5 种协方差位宽 = 共 1,320 次任务 Cholesky 求解）。关键事实摘录（W8 CIL，详见 `results_summary/p1_1_oas_ablation_summary.csv`）：

| 收缩规则 | 位宽 | 视觉 50%-Ov. (`MV2`, 3s) | 视觉零重叠 (`DSCNN`, 3s) | 音频零重叠 (`KWS`, 3s) |
| :--- | :---: | :---: | :---: | :---: |
| `Deep SLDA Fixed (1e-4)` | `Q15` | `50.49±0.01%` (`0/30`) | `34.12±0.01%` (`0/30`) | `72.50±0.02%` (`0/12`) |
| **`OAS-only (c_q=0)`** | `Q15` | `50.69±0.01%` (`0/30`) | `35.96±0.06%` (`0/30`) | `76.44±0.10%` (`0/12`) |
| **`QA-OAS (c_q=2.0, Ours)`** | `Q15` | `50.68±0.01%` (`0/30`) | `35.89±0.04%` (`0/30`) | `76.24±0.05%` (`0/12`) |
| `Deep SLDA Fixed (1e-4)` | `Q10` | `50.55±0.12%` (`0/30`) | `34.10±0.06%` (`0/30`) | `72.61±0.13%` (`0/12`) |
| **`OAS-only (c_q=0)`** | `Q10` | `50.55±0.16%` (`0/30`) | `34.11±0.60%` (**`30/30`**, 60 ret) | `74.33±0.25%` (**`12/12`**, 24 ret) |
| `QA-OAS (c_q=1.0)` | `Q10` | `50.66±0.03%` (`0/30`) | `32.70±1.94%` (`0/30`, 方差放大) | `74.29±0.24%` (`0/12`) |
| **`QA-OAS (c_q=2.0, Ours)`** | `Q10` | `50.59±0.05%` (`0/30`) | `34.43±0.08%` (**`0/30`**) | `72.87±0.14%` (**`0/12`**) |
| `Deep SLDA Fixed (1e-4)` | `Q7` | `48.21±3.46%` (**`6/30`**) | `32.58±0.16%` (**`30/30`**, 49 ret) | `70.77±0.12%` (**`12/12`**, 22 ret) |
| **`OAS-only (c_q=0)`** | `Q7` | `50.10±0.29%` (**`30/30`**, 82 ret) | `31.27±0.03%` (**`30/30`**, 103 ret) | `68.68±0.06%` (**`12/12`**, 43 ret) |
| `QA-OAS (c_q=1.0)` | `Q7` | `50.04±0.26%` (`0/30`) | `33.09±0.16%` (**`16/30`**, 16 ret) | `71.21±0.07%` (**`3/12`**, 3 ret) |
| **`QA-OAS (c_q=2.0, Ours)`** | `Q7` | `50.19±0.04%` (**`0/30`**) | `32.56±0.17%` (**`0/30`**) | `70.38±0.09%` (**`0/12`**) |

**实事求是的双面结论（必须向审稿人清晰交代两项各自职责）**：
- **在主工作点 `Q15` 上**：`OAS-only (c_q=0)` 本身也没有初始分解失败（`0/72`），此时 **`α_OAS`（数据自适应收缩）** 是比 `Deep SLDA Fixed (1e-4)` 高出 **`+1.77 ~ +3.74 pp`** 的主因，而 Wigner 项在 `Q15` 下仅引入 `0.01–0.20 pp` 极小代价；
- **在低位宽 `Q12 / Q10 / Q7` 上**：**Wigner 量化底噪项 `α_quant` 是决定性的**——无 Wigner 项的 `OAS-only` 在 `Q12` 即开始漏失（视觉 W8 `8/30`、W4 `15/30`、音频 `4/12`；W8 Si-Blurry `Q12` 出现 `24.93±17.04%` 崩塌），在 `Q7` 全部 10 组轨道达到 **`264/264`（100% 失败）**；`c_q=1.0` 仍处在半圆边沿存在泄漏（`Q7` 视觉 `16/30`、音频 `3/12`，W4 `Q10` 方差 `±6.65%`）；**`c_q=2.0` 是跨全部 10 组轨道 × 5 位宽实现 `0 / 1,320` 失败的最小整数安全边界**。
- **诚实权衡**：在音频 `Q10/Q7` 上，`c_q=2.0` 因保守系数略高于临界值，Last Acc 较有泄漏风险的 `c_q=1.0` 低 `0.83–1.42 pp`，这是“零失败硬实时确定性（MCU 禁止不可预测的抖动重试循环）”与极限精度之间的客观权衡。

### 3.2 `R-P1-2 & R-P1-4` 强基线对标（`Deep SLDA` / `FeCAM`）、真多类序与标准 `B50-Inc50`

1. **视觉真多类序 3-Seed（`results_summary/p1_2_vision_multiorder_summary.csv`）与标准 `B50-Inc50`（`p1_2_vision_std_b50inc50_summary.csv`）**：
   - **明确领先区间**：
     - **标准 `B50-Inc50`（`T0=50 + 10×5`, 3 类序）**：`MV2-Tiny` 下 `TinyACL Q15/Q7`（Peak `128.2 KB`）达 `49.75 / 39.92%`，领先 O-FSCIL†（`34.22%`）**`+5.70 pp`**、FP32 Deep SLDA（`38.95%`）**`+0.97 pp`**、FeCAM-Shared（`39.58%`）**`+0.34 pp`**；`Tiny-DSCNN` 下达 `50.89 / 43.89%`，领先 O-FSCIL† **`+6.04 pp`**、FP32 Deep SLDA **`+0.44 pp`**（而 `Deep SLDA Q7/Q7` 跌至 `36.34%`）。
     - **视觉零重叠 C10→C100（`Tiny-DSCNN`, 3 类序）**：`TinyACL Q15/Q15`（Peak `162.5 KB`）达 **`49.24 / 36.75%`**（Si-Blurry `39.81 / 36.71%`），领先 FP32 Deep SLDA（`34.15%`）**`+2.60 pp`**、FeCAM-Shared（`31.11%`）**`+5.64 pp`**、O-FSCIL†（`20.74%`）**`+16.01 pp`**。
   - **必须如实承认的持平 / 落后区间**：
     - **视觉 50%-Overlap 10 任务**：`TinyACL Q15/Q7`（MV2 `50.68%` / DSCNN `50.60%`）与 `Deep SLDA Plastic Q15/Q7`（`50.49% / 50.54%`）、`FeCAM-Shared FP32`（`50.76% / 49.98%`）**精度基本持平（±0.2 pp 内）**；此处 TinyACL 的净优势主要是相对 FP32 基线节省 **`2.6×` 状态内存** 以及低位宽零失败，而非精度大涨。
     - **视觉 `MV2 Zero-Overlap` Si-Blurry**：`TinyACL Q15/Q7`（`17.84%`, `Fgt=7.18%`）落后于 `Q15/Q15`（`19.51%`, `Fgt=1.58%`）与 `Deep SLDA Q15/Q7`（`18.78%`），实证在强域偏移 + 模糊复现流下 `Q7` 原型多次重定量会引入漂移，因此 **C99 固件必须支持 `Q15/Q15`（`TINYACL_PROTO_BITS=15`，已在 Phase P2 落地）**。
     - **非受限参考 `FeCAM_PerClass_OOM`**：在视觉 CIFAR-100 上，每类独立协方差（`6.4–7.4 MB`，超出 256 KB MCU 约 **29×**）比所有共享协方差方案高 **`+0.5 ~ +3.6 pp`**（例如 MV2 50%-Ov. `54.33%` vs `50.74%`；DSCNN B50-Inc50 `49.03%` vs `43.89%`）。这是极小 SRAM 下采用共享协方差的结构性上界差距，报告与论文均已如实列出。
     - **对照实现说明**：评测表中 `DeepSLDA_Plastic_Q15Q7` 在我们代码中已复用 Chan/Welford PSD 更新以单独剥离“固定收缩 `1e-4` vs `QA-OAS`”的效应；Chan/Welford 消除混合精度减法相消的独立贡献已由 E0c（`5/5 → 0/5` 负特征值）另行证伪。
2. **音频 KWS 3-Seed（`results_summary/p1_2_kws_slda_fecam_summary.csv`）**：
   - 在官方跨说话人划分的全部 4 组设定上，`TinyACL Q15/Q7`（`43.2 KB` 状态, `130.8 KB` Peak）全面超越 FP32 Deep SLDA **`+2.51 ~ +3.87 pp`**（`Q15/Q15` 达 **`+2.62 ~ +4.15 pp`**）、超越 FeCAM-Shared **`+4.43 ~ +8.51 pp`**，且**在全部 4 组设定上均反超 60× 体积的 `FeCAM_PerClass_OOM`（~2.6 MB 协方差，`+0.63 ~ +3.58 pp`）**（原因：每类说话人样本数有限时，共享收缩协方差的估计方差显著低于每类独立协方差）。

### 3.3 `R-P1-3` 音频 `Raw Ridge` 崩盘归因审计（诚实纠错）

- **真实根因**：此前 `Raw_Ridge_M=D_Q15` 在 KWS 35 词跌至 `40.80%` **并非二阶岭回归原理本身的崩盘**，而是旧基线类 `LowRankQRLS`（`src/tinyacl/algorithms/lowrank_qrls.py:163`）在 `740` 次 mini-batch 中对 `C` 矩阵反复执行**全局单尺度 `Q7` 量化**，造成少数类原型舍入下溢归零。
- **修复后的公平对比（`results_summary/p1_3_kws_ridge_diag_summary.csv`）**：改用按类独立缩放的 Clean `raw_q15`（$\lambda=1.0$: `71.49±2.02%`；最优调参 `raw_fp32` $\lambda=0.01$: `74.17±1.78%`；`balanced_q15`: `75.75%`；最优 `cos_head_q15` $\lambda=0.1$: `76.78±1.01%`）后，**`TinyACL QA-OAS Q15/Q7`（`78.98±0.74%`，无逐数据集调参）仍稳定领先全部调优 Ridge 变体 `+2.20 ~ +7.49 pp`**。论文主表（Table 2）与 Fig.1 已全部替换为修复后的 Clean `Raw Ridge` 数据。

---

## 4. Phase P2 裸机固件与 STM32H7A3 真机实测闭环

### 4.1 Host Gate G4/G7a（纯 C99 零 `malloc`，`-Wall -Wextra -Werror -pedantic` 全 0 警告）

在补齐 `TINYACL_PROTO_BITS=7|15` 期间，Host Gate G4 还顺手捕获并修复了 `src/tinyacl/models/quant_sim.py` 中 `q15` 忽略 `block_dim` 的隐蔽 Bug（使 `D=192 Q15/Q15` 相对误差从 `4.79e-4` 降至 `1.51e-5`）。全部 5 套主机验证结果：

| 配置 | 编译器 | 持久 State | Cholesky Workspace | 统一 Peak (+13 KB) | 相对 Logit 误差 | Top-1 | NOR Flash A/B + 撕裂回滚 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `D=179 Q15/Q7` | GCC | `50.13 KB` | `65.03 KB` | `128.16 KB` | `8.05e-6` | `32/32` | ✅ PASS |
| `D=192 Q15/Q7` | GCC | `56.12 KB` | `74.62 KB` | `143.75 KB` | `2.06e-5` | `32/32` | ✅ PASS |
| `D=192 Q15/Q15` | GCC / Clang | `74.88 KB` | `74.62 KB` | `162.50 KB` | `1.51e-5` | `32/32` | ✅ PASS |
| `NO_W_RAM` 基准仿真 | GCC | `50.13 KB` | `65.03 KB` | `128.16 KB` | `8.05e-6` | `32/32` | ✅ PASS (`0 B` W-RAM XIP) |

### 4.2 NUCLEO-H7A3ZI-Q 真机 2 轮实测结果（原始日志：`docs/logs/h7a3_p2_serial_raw_20261215.log`）

平台：`STM32H7A3ZIT6Q` Rev Z（Cortex-M7 @ **280 MHz**, SMPS, I/D-Cache 开, MPU Region 1 将 Bank 2 `0x08180000` 512 KB 设为 Normal Non-Cacheable 以避开 M7 Write-Back D-Cache 写 Flash 陷阱），STM32CubeIDE **Release (`-O3`) `0 errors, 0 warnings`**：

1. **E5 静态内存与 `0xA5` 栈水位实测**：
   - `arm-none-eabi-size`：`text = 767,604 B`（含 539.1 KB 真实 CIFAR-100 INT8 特征 `.rodata`，完全装入 1 MB Bank 1），`data = 476 B`，**`bss = 122,672 B`**（总静态 RAM **`123,148 B = 120.26 KB`**，较带 `s_W_buf` 首测直降 **`71,496 B`**）；
   - **`0xA5` 栈涂色实测调用栈峰值**：Run 1 = **`864 B (0.84 KB)`**，Run 2 = **`863 B (0.84 KB)`**；
   - 实测静态 RAM + 实测调用栈 = **`121.10 KB`**（即使叠加保守 8 KB 系统栈仍仅 **`128.26 KB < 256 KB`**）。
2. **真 Bank-2 双扇区 NOR Flash 读写实测与 RAM-W vs XIP 权衡**：
   - 跨硬件复位自动恢复上电首轮的 `Gen 12`，2 轮完整实测连续执行 **`Gen 13 → Gen 36` 共 24 次真 Bank-2 扇区擦写提交**（总计擦除 24 次、编程 `2.95 MB`），全程 **`HAL_FLASH_GetError() == 0x00000000`**；
   - 实测 Flash 耗时：**`avg_erase = 55.28–55.32 ms`**（24×8 KB = 192 KB），**`avg_prog = 167.79–167.92 ms`**（122,976 B, 128-bit Flashword, `~733 KB/s`）；
   - **`predict_head`（100 类线性分类头，不含 CNN 骨干）**：SRAM-W 为 `0.2029 ms`（占 `71.6 KB` RAM），Bank-2 Flash XIP 为 **`0.3266 ms`**（`0 B` W-RAM）——**以 `+0.124 ms` 延迟换取 `71.6 KB` SRAM 释放**；
   - `sample_update = 5.896 ms`｜`batch_update(48) = 36.003 ms`（`0.750 ms/样`）｜`update_batch_i8(200) = 123.1 ms`（`0.616 ms/样`）｜纯计算 `consolidate = 80.580 ms`｜完整原子提交（擦+算+写+CRC）`341.1 → 455.4 ms`（10→100 类）。
3. **真实 10 任务 CIFAR-100 `E8-Full`（`MobileNetV2-Tiny W8A8`, `2,000` 训 / `1,000` 测, 全 100 类）**：
   - 10 任务中 9 个任务与 PyTorch 误差 **`0.00 pp`**，仅 T6 因 Cortex-M7 硬件 FMA 舍入边界反超 1 个样本（`60.00%` vs `59.86%`, `+0.14 pp`），两轮复测完全逐位一致：
     - **`AIA_mcu = 66.80%`** vs `AIA_pt = 66.79%`（`|Δ| = 0.014 pp`）
     - **`Last_mcu = 46.20%`** vs `Last_pt = 46.20%`（`|Δ| = 0.000 pp`）
     - 10 次连续 A/B Ping-Pong 切换 `PASS`，擦空 RAM 冷启动从 Bank 2 Slot B 恢复复测 **`46.20% PASS`**，`chol_retries = 0`。

---

## 5. 诚实的当前局限与尚未闭环项（Phase P3 必做清单）

为了保证后续论文写作与答辩零漏洞，明确列出**截至当前尚未被实证覆盖的 6 项边界**：

1. **主目标 `<256 KB` 物理芯片尚未上板**：当前硅片实测均在 **NUCLEO-H7A3ZI-Q（1.4 MB SRAM, 280 MHz M7）** 上完成，属于跨核验证；物理强制 256 KB SRAM1 链接脚本与 100 MHz Cortex-M4F 实测必须等待 **`NUCLEO-F412ZG`** 到货完成（`R-P3-1`）。
2. **尚未测量端到端 CNN 骨干推理时间**：当前 `0.3266 ms` 严格是 **100 类线性分类头（head-only）耗时**，`E8-Full` 读取的是预先提取存放在 Bank 1 `.rodata` 的真实 INT8 特征，尚未在 MCU 上串联运行 `Tiny-DSCNN` / `MobileNetV2-Tiny` INT8 骨干前向（CMSIS-NN / TFLM）以给出端到端帧率与延迟。
3. **尚未实测物理能耗（E7）**：`INA219` 模块尚未到货，当前仅有 500 次活跃窗口的精确 DWT 计时（`2948 ms`），尚无实测 `µJ/update`、`mJ/consolidate` 功耗数据（`R-P3-2`）。
4. **`D=192` 与 `Q15/Q15` 尚未在 STM32 实体上单独烧录**：这两组规格目前已在 Host GCC & Clang 上 0 警告通过（`1.51e-5` / `2.06e-5`），计划在 F412ZG 到货后连同 `D=179 Q15/Q7` 一并产出三组真机 `.map` 与栈水位表。
5. **`E8-Full` 样本规模与物理断电测试边界**：为将 100 类特征装入 H7A3 1 MB Bank 1，`E8-Full` 采用了每类 20 训 / 10 测子集（因此 Last Acc 为 `46.20%`，低于全量 50k/10k 的 `50.68%`）；掉电撕裂回滚目前在 Host 严格 Flash 仿真器中验证通过，H7A3 硅片实测的是跨硬件复位恢复，尚未做物理写中途断电拉拔测试。
6. **算法范式固有边界（论文 Limitations 必须坦诚说明）**：冻结小骨干无法适应强远域分布漂移（且远域 CORe50 实验未跑）；原型存储随类别数 $K$ 线性增长（$K>500$ 时会挤占 256 KB SRAM）；视觉上共享协方差系统性弱于非受限每类协方差 `FeCAM_PerClass`（换取 `~130×` 协方差内存压缩）。

---

## 6. 当前论文投稿就绪度评估与下一步建议

- **当前就绪度**：
  - **算法与仿真（E0–E4, P1）**：**100% 就绪**（无剩余云 GPU 算力需求，AutoDL 实例可安全释放）；4 张高清图（[fig1–fig4](file:///d:/Desktop/L-model/tiny-acl/paper_assets/figures/)）与 4 张 LaTeX 表（[table1–table4](file:///d:/Desktop/L-model/tiny-acl/paper_assets/tables/)）已全自动生成且经人工逐张视觉核验。
  - **裸机固件与实测（G4, P2）**：C99 核心引擎与 H7A3 跨核实测 **100% 就绪**；仅缺 **Phase P3（`NUCLEO-F412ZG` + `INA219` + 端到端骨干延迟）** 即可达到 **IEEE DATE / DAC / ICCAD** 与 **MLSys / ACM SenSys** 完整投稿闭环。
- **推荐下一步**：
  1. 在等待 F412ZG & INA219 到货期间，先提前编写好 `STM32F412ZG` 专用的 `tinyacl_flash_f4.{h,c}`（单 Bank 128 KB Sector 10/11 驱动）与 `INA219` 采集脚本，做到硬件一到即可半小时出终测数据；
  2. 同步启动英文论文初稿撰写（优先用 `intro-drafter` 与 `paper-writer` 完成 Abstract、Intro、Related Work、Methodology、Sec 5.1–5.3 与 H7A3 对照表，F412ZG/INA219 仅留精确占位列）。
