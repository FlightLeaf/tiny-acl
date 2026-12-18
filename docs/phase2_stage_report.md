# TinyACL v3.0 阶段总报告（Phase P0–P2 & Round 2 Gate A–D 全闭环）

> **报告日期**：2026-12-15 22:05 CST（**现行唯一阶段总报告 SSOT**；早期 `phase0_stage_report.md` 与 `phase1_stage_report.md` 已标为历史快照）  
> **数据原则**：严格以仓库内已入库的单一事实真源（`results_summary/*.csv|json`、`docs/logs/host_gate_g4_all_raw.log`、`docs/logs/h7a3*_raw_20261215.log`、`paper_assets/tables/table1–5.tex` & `tables_auto.md`）为唯一依据，**不夸大收益、不隐瞒弱项与未测边界**。  
> **对照档案**：[review_report_round2_20261215.md](review_report_round2_20261215.md) ｜ [review_response_round2_20261215.md](review_response_round2_20261215.md) ｜ [rectification_plan_round2_20261215.md](rectification_plan_round2_20261215.md)

---

## 1. 阶段完成总览（Round 2 Gate A–D 全部 100% 闭环）

| 阶段 / Gate | 对应工单 | 完成状态 | 核心实证产出 |
| :---: | :--- | :---: | :--- |
| **Phase P0** | `R-P0-1 ~ R-P0-5` | ✅ **100% 完成** | 统一对称 Peak SRAM 公式；输出 `e0_verdict.json` 自动裁决与 `e1_verified_final_ckpt.json` 同权重复验；原始日志与精简 CSV 全部纳入 Git。 |
| **Phase P1 + Gate B/C** | `R-P1-1 ~ R-P1-4`<br>`R2-B1 ~ R2-C2` | ✅ **100% 完成** | 补齐双轨 SRAM 模型（Actual Code vs Packed LB）、`OAS-only (c_q=0)` 精确计数（`0/1,320`）、`Deep SLDA`、`FeCAM-Shared`（FP32 + `<256 KB` 量化 `Q15/Q7` & `Q7/Q7`）、`QA-Cond`、5 个头端 MCU 系统基线、视觉 3 随机类序 2×2 & 标准 `B50-Inc50`、音频 KWS 3 随机类序与 `Raw Ridge` 归因审计；一键重生成出版级 **Fig. 1–4** 与 **Table 1–5**。 |
| **Phase P2 + Gate A/D** | `R-P2-1 ~ R-P2-4`<br>`R2-A1 ~ R2-D4` | ✅ **100% 完成** | 拆分 3 份独立入库 Golden + `#error` 编译期防错；**GCC 16.2 & Clang 双编译器 5 目标 + 2 负例离线全过（0 warnings）**；**NUCLEO-H7A3ZI-Q @ 280 MHz 完成全部 3 配置（`D=179 Q15/Q7`, `D=192 Q15/Q7`, `D=192 Q15/Q15`）零 W-RAM Bank-2 真 Flash XIP + `864 B` 栈水印实测** + 真实 10 任务 CIFAR-100 **`E8-Val`** 验证闭环；全仓文档 SSOT 彻底统一。 |
| **Phase P3** | `R2-P3-1 ~ R2-P3-3` | ⏳ **待硬件到货** | **尚未执行**：主目标板 `NUCLEO-F412ZG`（`STM32F412ZGT6`, 256 KB 连续 SRAM1 无 CCM, 1 MB Flash [ST **DS11139** / RM0402]）实板链接与 VCP 流式测试、端到端 INT8 `Tiny-DSCNN` 骨干延迟、`INA219` 活跃窗口能耗实测与英文成稿。 |

---

## 2. Phase P0 + Gate B 双轨 SRAM 与前置核验结论

1. **双轨透明 SRAM 核算（[`src/tinyacl/utils/sram_estimator.py`](../src/tinyacl/utils/sram_estimator.py) & [`tables_auto.md`](../paper_assets/tables/tables_auto.md)）**：
   - 统一公式：$\text{Peak SRAM} = \text{State} + \max(\text{Forward\_Arena},\ \text{Solver\_Workspace}) + 8\text{ KB (Stack)} + 5\text{ KB (HAL)}$，所有方法统一假设 Flash-XIP `W`（`0 B` W-RAM）。
   - **Actual Code Layout（主表与 Fig. 2/3 唯一采用）**严格对应 `baselines.py` 与 C99 `sizeof`：
     - `TinyACL v3.0`: `D=179 Q15/Q7` = `50.1 / 128.2 KB`；`D=192 Q15/Q7` = `56.1 / 143.8 KB`；`D=192 Q15/Q15` = `74.9 / 162.5 KB`；KWS 35w = `43.2 / 130.8 KB`（`Q15/Q7`）与 `49.7 / 137.4 KB`（`Q15/Q15`）；KWS Zero-20 = `40.2 / 127.8 KB`（`Q15/Q7`）与 `43.9 / 131.6 KB`（`Q15/Q15`）。（全场景统一区间 **`127.8–162.5 KB`**。）
     - `Deep SLDA (Dense FP32)`: `195.9 / 273.9 KB OOM`（`D=179`）、`219.8 / 307.4 KB OOM`（`D=192`）、`170.5 / 258.1 KB OOM`（KWS 35w）；其 **Packed Lower-Bound** 为 `134.0 / 212.1 KB`（`D=179`）与 `148.6 / 236.2 KB`（`D=192`）。
     - `FeCAM-Shared (Dense+Prec FP32)`: `321.0 / 399.1 KB OOM`（`D=179`）、`363.8 / 451.4 KB OOM`（`D=192`）；其无常驻逆矩阵量化版 **`FeCAM-Shared (Dense Q15/Q7)`** 与 **`Deep SLDA (Dense Q15/Q7)`** 均为 `81.2 / 159.3 KB`（`D=179`）与 `91.9 / 179.6 KB`（`D=192`），可放入 `<256 KB` MCU，但仍较 TinyACL 打包下三角布局多占 **`31.1–35.7 KB`**（`1.6×` 状态内存）。
     - `FeCAM (Per-Class, Dense+Prec FP32)`: `24.5–28.2 MB OOM`（视觉，约 **98–113× OOM**；即使按打包下三角单份协方差下界仍需 `6.2–7.1 MB`）。
2. **E0 自动裁决（`results_summary/e0_verdict.json`）**：自动判定 **`BRANCH_B_LESS_IS_MORE_NATIVE_D_WINS`**（`A2` 较 `A0` 低 `-1.80 pp`, 95% CI `[-1.94, -1.68]`, 状态大 `1.71×`）；严格限定在固定线性 RP + `<256 KB` 预算区间，且明确记录远域 CORe50 Branch C 尚未执行。
3. **E1 同 Checkpoint 核验（`results_summary/e1_verified_final_ckpt.json`）**：5 组骨干预训练最终保存权重的 INT8 PTQ 变化为 **`-0.13 ~ +0.10 pp`**（`|Δ| ≤ 0.13 pp`）；视觉 INT4 退化 `-8.05 ~ -27.21 pp`（音频 `-0.61 pp`）。

---

## 3. Phase P1 + Gate B/C 多模态算法实证（真源：`results_summary/p1_*.csv` & `r2_*.csv`）

### 3.1 `R-P1-1 / Gate C` 低位宽 Cholesky 稳定性消融精确统计（`p1_1_oas_ablation_summary.csv` 全 350 行核验）

- **实验规模**：W8 CIL 3 轨 = 视觉 50%-Ov. (`MV2`, `30t`) + 视觉 Zero-Ov. (`DSCNN`, `30t`) + 音频 Zero-Ov. (`KWS`, `12t`) = **`72` 次求解/精度**；全 10 轨（含 W4 与 Si-Blurry）= `264` 次/精度，跨 5 种协方差位宽（`FP32/Q15/Q12/Q10/Q7`）合计 **`1,320` 次 Cholesky 求解**。
- **术语消歧**：消融表中在线 Welford 协方差 + 固定 `1e-4` 收缩命名为 **`Fixed-Shrinkage SLDA (1e-4, online cov)`**，与主表首任务冻结协方差的 `Deep SLDA (Fixed-Cov, Dense FP32)` 严格区分。
- **实事求是的双面结论**：
  1. **在主工作点 `Q15`**：`OAS-only (c_q=0)` 本身亦无初始失败（`0/72`），此时 **`α_OAS`（数据自适应收缩）** 是相对 `Fixed-Shrinkage SLDA (1e-4, online cov)` 获得 **`+0.19 ~ +3.74 pp`** 增益的主因；Wigner 底噪项在 `Q15` 仅引入 `0.01–0.20 pp` 极小代价（且在 MV2 50%-Ov. 上 `Naive 2e-5` 为 `50.76%`，略高于 `QA-OAS c_q=2.0` 的 `50.68%`、`-0.08 pp`）。
  2. **在低位宽 `Q12 / Q10 / Q7`**：**Wigner 项是决定零初始失败与无重试 WCET 确定性的核心模块**——纯 `OAS-only (c_q=0)` 在 `Q10` 发生轨道依赖失败（W8 CIL **`42/72`**：MV2 `0/30`、DSCNN Zero-Ov. `30/30`、Audio `12/12`），在 `Q7` 发生**普适必败**（W8 CIL **`72/72`**，全 10 轨 **`264/264`**）；`Fixed-Shrinkage SLDA (1e-4)` 在 `Q7` 亦失败 **`48/72`**（全 10 轨 `197/264`）；`QA-OAS (c_q=1.0)`（对应 Wigner 半圆律渐近谱边界 $\Delta\sqrt{D/3}$）在 `Q7` 仍有有限维外溢泄漏（W8 CIL `19/72`，全 10 轨 `58/264`）；**`QA-OAS (c_q=2.0)` 为解析 $2\times$ 安全裕量（且在 10/10 LOTO 与 2/2 跨模态 CV 中全部被确定性选中），实现全 10 轨 × 5 精度 `0 / 1,320` 初始失败**（`c_q=4.0` 亦 0 失败，在低位宽 `Q10/Q7` 下因过收缩相对 `c_q=2.0` 掉点 `0.17–1.87 pp`，在 `Q15` 下与 `c_q=2.0` 基本持平：`50.68 / 35.91 / 76.25%` vs `50.68 / 35.89 / 76.24%`）。

### 3.2 `Gate B` 强基线正面交锋（量化 `FeCAM-Shared`、`Deep SLDA`、`QA-Cond` 与 5 个头端 MCU 基线）

全部基于 **3 个独立随机类序 on deterministic INT8 features（`seeds 42/43/44`；注：解析解终局对类序置换不变，表内 `±std` 反映舍入路径噪声，方法间显著性见 Round 3 配对 McNemar / Bootstrap 检验）**，并列报告 **iso-SRAM（更低或同等 Peak SRAM）** 与 **同精度（`Q15/Q7 vs Q15/Q7`）** 两套 Δ：
1. **明确显著领先区间（均经完整测试集配对精确 McNemar & 10k Bootstrap 95% CI 核验）**：
   - **标准 `B50-Inc50`（Table 4，Novel-50 $N=5,000$ 检验）**：DSCNN 上 `TinyACL Q15/Q7` (`43.89%`, 省 `35.8 KB`) 同精度显著领先 `Deep SLDA Q15/Q7` **`+0.48 pp`**（Novel-50 `+0.52 pp`, $p=0.027$ `*`）与量化 `FeCAM-Shared Q15/Q7` **`+1.03 pp`**（Novel-50 `+1.12 pp`, $p=0.023$ `*`）；MV2 上 `TinyACL Q15/Q7` (`39.92%`, 省 `31.1 KB`) 显著领先 `Deep SLDA Q15/Q7` **`+0.88 pp`**（Novel-50 `+1.06 pp`, $p=5.0\times 10^{-5}$ `***`），但相对量化 `FeCAM-Shared Q15/Q7` (`39.47%`) 的 Novel-50 优势（`+0.58 pp`, 95% CI `[-0.34, +1.52]`, $p=0.247$）属**统计持平（`ns`）**，Table 4 已双加粗并如实标注。
   - **视觉零重叠 C10→C100（Table 1，`dscnn_zero` & `mv2_zero`, $N=10,000$）**：`dscnn_zero` 上 `TinyACL Q15/Q15`（`162.5 KB`, 较 Dense `Q15/Q15` 省 `35.8 KB`）达 **`49.24 / 36.75±0.03%`**（Si-Blurry `39.81 / 36.71±0.07%`），同精度 `Q15/Q15` 显著领先 `Deep SLDA` **`+2.61 / +2.55 pp`** ($p < 10^{-20}$ `***`)、领先 `FeCAM-Shared` **`+5.64 / +5.60 pp`** ($p < 10^{-52}$ `***`)；同精度 `Q15/Q7`（`35.89% / 34.65%`）亦双胜（$p \le 2.9\times 10^{-4}$ `***`）。`mv2_zero` 上 `TinyACL Q15/Q15` (`19.55% / 19.51%`, `145.6 KB`) 显著领先全部二阶基线（`+0.85 ~ +2.07 pp`, $p \le 1.7\times 10^{-4}$ `***`），但需如实指出 `mv2_zero Si-Blurry` 下同精度 `Q15/Q7`（`17.84%`）因 blurry 反复重定量化略低于 `Deep SLDA Q15/Q7`（`18.78%`, $p=0.018$ `*`），升级 `Q15/Q15` 才彻底收回并反超。
   - **音频 KWS 35 词 & 20 未见词（Table 2，$N=11,005 / 5,504$）**：全部 4 列上同精度 `Q15/Q7` 与 `Q15/Q15` 均以极高显著性（$p < 10^{-20}$ 至 $10^{-61}$ `***`）全面领先 `Deep SLDA`（`+2.54 ~ +4.16 pp`）、`FeCAM-Shared`（`+4.42 ~ +8.51 pp`）及 `O-FSCIL†`（`+10.21 ~ +17.18 pp`），并反超 `9.9 MB` 的 `FeCAM Per-Class OOM`（`+0.74 ~ +3.58 pp`）。
   - **`QA-OAS` vs `QA-Cond` 与 MCU 系统基线（Table 5）**：在同一 3 类序下，`QA-OAS` 在 10/10 场景稳定超越 `QA-Cond`（Zero-Overlap 视觉和音频上优势 **`+2.2 ~ +4.7 pp`**）；5 个头端梯度/回放基线（`Finetune` / `Light-EWC` / `Light-LwF` / `LifeLearner-64KB` / `TTE-SparseCL`）在全场景落后 **`31–60 pp`**。
2. **如实承认的统计持平 / 结构性边界**：
   - 在 **视觉同域 `50%-Overlap`（`mv2_50ov` 与 `dscnn_50ov`）** 上，`TinyACL Q15/Q15` 与最优二阶基线处于**统计持平**：`mv2_50ov` 上与 `FeCAM-Shared Q15/Q15`（`50.76%`, $p=0.87 / 1.00$ `ns`）及 CIL `Deep SLDA`（$p=0.10$ `ns`）不可区分；`dscnn_50ov` 上虽显著优于 `FeCAM-Shared Q15/Q15`（`+0.68 ~ +0.70 pp`, $p \le 0.036$ `*`），但与 `Deep SLDA Q15/Q15`（`50.60 / 50.59%`, $p=0.61 / 0.66$ `ns`）持平。该区间 TinyACL 的核心价值在于节省 **`31.1–35.8 KB`** SRAM 与低位宽零失败确定性。
   - 量化 `FeCAM-Shared (Q7/Q7)` 因论文默认强收缩（$\gamma_1=1.0$ 叠加 100% 平均对角方差）在 `Q7` 亦无 Cholesky 失败，但也正是该一刀切过收缩导致其在标准 `B50-Inc50`、零重叠视觉与音频上系统性落后同精度 `QA-OAS (Q15/Q7)` `0.45–8.15 pp`（iso-SRAM `Q15/Q15` 下 `0.49–8.43 pp`）。
   - 视觉 CIFAR-100 上，非受限 `FeCAM Per-Class`（`24.5–28.2 MB`, `~100× OOM`）仍比所有共享协方差方案高 `+0.5 ~ +5.1 pp`，反映 `<256 KB` 共享协方差的结构性上界权衡。

---

## 4. Phase P2 + Gate A/D：离线双编译器回归与 H7A3 三配置硅验证

### 4.1 Gate A：100% 离线双编译器复现（原始日志：`docs/logs/host_gate_g4_all_raw.log`）

3 份独立入库 Golden（`d179_q7`、`d192_q7`、`d192_q15`）+ 编译期 `#error` 防错守卫，在 **GCC 16.2** 与 **Clang**（`-std=c99 -O3 -Wall -Wextra -Werror -pedantic`）下全部 5 目标 + 2 项编译期负例校验 **0 warnings 全过**：

| Host 目标 | 维度 / 原型位宽 | State / Workspace | GCC & Clang `max_rel_err` | Top-1 / Flash 回滚 |
| :--- | :---: | :---: | :---: | :---: |
| `test_d179` | `D=179, Q15/Q7` | `50.13 / 65.03 KB` | **`8.05e-6`** | `32/32` / PASS |
| `test_d192` | `D=192, Q15/Q7` | `56.12 / 74.62 KB` | **`4.79e-5`** (`< 1e-4`) | `32/32` / PASS |
| `test_d192_q15` | `D=192, Q15/Q15` | `74.88 / 74.62 KB` | **`1.51e-5`** | `32/32` / PASS |
| `test_bench_nowram` | `D=179, Q15/Q7` (`0 B` W) | `50.13 / 65.03 KB` | **`8.05e-6`** | `32/32` / XIP PASS |
| `test_e8_val` | `D=179, Q15/Q7` (10-Task) | `50.13 / 65.03 KB` | `0.000 pp` vs PyTorch | Cold-Boot PASS |

### 4.2 Gate D：NUCLEO-H7A3ZI-Q @ 280 MHz 三配置真机硅矩阵（完整日志见 `docs/board_h7a3_results.md`）

全部 3 配置均以 STM32CubeIDE **Release (`-O3`) `0 errors, 0 warnings`** 烧录实测（Zero-W-RAM Bank-2 NOR Flash XIP，`HAL_FLASH_GetError() == 0x00000000`）：

| 实测指标 (`K=100`, 280 MHz SMPS) | **`D=179, Q15/Q7`** (MV2-Tiny) | **`D=192, Q15/Q7`** (Tiny-DSCNN) | **`D=192, Q15/Q15`** (DSCNN Lossless) |
| :--- | :---: | :---: | :---: |
| **Static RAM (`data + bss`, `0 B` W-RAM)** | **`120.26 KB`** (`123,148 B`) | **`135.85 KB`** (`139,112 B`) | **`154.60 KB`** (`158,312 B`) |
| **实测 `0xA5` 调用栈峰值 / 含 8 KB 栈总 RAM** | **`864 B`** / `128.26 KB` | **`864 B`** / `143.85 KB` | **`864 B`** / `162.60 KB` |
| **`sample_update` / `batch_update(48)`** | `5.896 ms` / `36.00 ms` | `6.698 ms` / `41.22 ms` | `6.695 ms` / `41.23 ms` |
| **`consolidate` / Bank-2 Flash XIP `predict_head`** | `80.58 ms` / **`0.3266 ms`** | `95.00 ms` / **`0.3497 ms`** | `95.00 ms` / **`0.3497 ms`** |
| **Bank-2 Flash 编程字节 / `avg_erase` / `avg_prog`** | `122,976 B` / `55.3` / `167.9 ms` | `134,304 B` / `55.5` / `183.6 ms` | `153,504 B` / `55.4` / `209.5 ms` |
| **Gate G7a (`max_rel_err` / `top1` / `retries`)** | **`8.17e-6`** / `32/32` / `0` | **`4.80e-5`** / `32/32` / `0` | **`1.50e-5`** / `32/32` / `0` |

- **`E8-Val`（Real-Feature 10-Task Head Validation: 2k/1k, seed-42 order, MV2）**（`D=179 Q15/Q7` 两轮实板复测）：`AIA_mcu = 66.80%` vs `AIA_pt = 66.79%`（`|Δ|=0.014 pp`）、`Last_mcu = 46.20%` vs `Last_pt = 46.20%`（`|Δ|=0.000 pp`）、连续 `Gen 13→36` 共 24 次 Bank-2 真 Flash 提交与擦空 RAM 冷启动恢复 `46.20% PASS`（注：定位为板端数值与持久化链路校验，不替代主表全量 50k/10k 3-随机类序评测）。

---

## 5. 诚实的当前剩余边界（Phase P3 待硬件到货闭环清单）

经过 Round 2 Gate A–D 收口后，**算法、仿真、离线双编译器复现与 H7A3 三配置硅验证已 100% 清零**；仅余以下 **5 项硬件物理边界** 需待 `NUCLEO-F412ZG` 与 `INA219` 到货后于 Phase P3 闭合：

1. **主目标 `<256 KB` 物理芯片尚未上板**：当前三配置硅验证均在跨核对照板 `NUCLEO-H7A3ZI-Q`（1.4 MB SRAM, 280 MHz M7）完成；物理 `256 KB` SRAM1 链接脚本（`ORIGIN=0x20000000, LENGTH=256K`）与 100 MHz Cortex-M4F 实测待 `NUCLEO-F412ZG`（**ST DS11139 / RM0402**）到货执行。
   - **已敲定的 F412ZG 1 MB Flash 方案（R2-D4）**：`4×16 KB + 1×64 KB + 7×128 KB`（32-bit `FLASH_TYPEPROGRAM_WORD`）；**取消片内 `.rodata` 特征流**，改由 PC 经 VCP UART 二进制帧流式灌入（`0 B` Flash 占容）；`D=179 Q15/Q7`（120.1 KB）每槽单 128 KB 扇区（余 768 KB），`D=192 Q15/Q7 & Q15/Q15`（131.2 / 149.9 KB）每槽双 128 KB 扇区（余 512 KB 完整容纳固件与 80 KB `Tiny-DSCNN` INT8 骨干）。
2. **尚未实测端到端 CNN 骨干推理时间**：当前 `0.3266 / 0.3497 ms` 严格为 100 类线性分类头耗时，尚未在 MCU 上串联 CMSIS-NN / TFLM 测量 `Tiny-DSCNN` INT8 骨干前向耗时。
3. **尚未实测物理动态能耗（E7）**：`INA219` 尚未到货，当前仅有 500 次活跃更新窗口的精确 DWT 计时（`2948 / 3348 ms`），待实测 `µJ/update`、`mJ/consolidate`（明确仅测活跃动态能耗，不测 µA 深度休眠）。
4. **物理写中途拉拔断电尚未在硅片实测**：当前掉电原子回滚由“原子提交协议设计 + Host 严格 NOR Flash 撕裂写注入仿真 PASS + H7A3 跨硬件复位非易失恢复（`Gen 12→36`）PASS”共同支撑，物理擦写中途断电拉拔留作硬件边界声明或 Phase P3 扩展验证。
5. **算法范式固有边界（论文 Limitations 坦诚披露）**：冻结小骨干无法适应强远域漂移（远域 CORe50 Branch C 未跑）；原型内存随类别数 $K$ 线性增长（$K>500$ 时挤占 256 KB SRAM）；视觉上共享协方差弱于非受限每类协方差 `FeCAM Per-Class`（换取 `~100×` 内存压缩）。

---

## 6. 当前就绪度与下一步建议

- **云端 GPU 算力**：全部算法、消融与补测（E0–E4, P1, Gate B/C）已 **100% 跑完并入库 `results_summary/`**，AutoDL 实例可立即安全关机释放！
- **论文写作就绪度**：**Fig. 1–4** 与 **Table 1–5** 全部通过自动化脚本生成并经人工视觉与统计核查，**现在即可直接启动英文初稿撰写**（Abstract、Sec. 1–4、Sec. 5.1–5.3、Sec. 5.4 H7A3 三配置对照列与 Sec. 5.5 均可定稿，仅留 F412ZG + INA219 两列待 Phase P3 填入）。
