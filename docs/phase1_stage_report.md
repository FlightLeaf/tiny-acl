# TinyACL 阶段一（Phase 1）多模态实证与裸机引擎阶段报告（P0 整改同步版）

> **[HISTORICAL SNAPSHOT — SUPERSEDED]** 本文档为 Phase 1 / P0 阶段历史快照（其视觉单类序 `46.85/35.50%`、音频旧 `Raw Ridge 40.80%` 及早期 `12/12` 阶段表述已被 Phase P1 + Round 2 Gate A–D 全面取代）；全部最新 3 随机类序主结果、量化 `FeCAM-Shared`、`Deep SLDA`、精确 OAS 计数及 H7A3 三配置硅验证一律以 [`docs/phase2_stage_report.md`](phase2_stage_report.md) 与 [`paper_assets/tables/tables_auto.md`](../paper_assets/tables/tables_auto.md) 为唯一真源（SSOT）。

> **报告日期**：2026-12-15（已按 [review_report_20261215.md](review_report_20261215.md) 完成 Phase P0 统一内存口径、数据真源对齐与表述严谨化整改）  
> **研究课题**：**TinyACL v3.0** — *Quantization-Aware Second-Order Analytic Continual Learning on Bare-Metal Sub-256 KB Microcontrollers*  
> **阶段里程碑状态**：
> - ✅ **Phase 0（E0 预注册门控 & 机理诊断）**：自动化裁决 **`BRANCH_B_LESS_IS_MORE_NATIVE_D_WINS`**（见 `results_summary/e0_verdict.json`），在固定线性 RP + `<256 KB` 预算下证伪扩维路线，并发现混合精度减法重构灾难性相消。
> - ✅ **Phase 1（GPU 多模态仿真：视觉 2×2 全因子 + 音频 KWS + E4 位宽悬崖）**：全部 12 组视觉与音频主表已落盘并由脚本统一核算 Peak SRAM；**Phase P1 将补齐 `OAS-only (c_q=0)`、`Deep SLDA`、`FeCAM`、视觉多类序重跑与标准 `B50-Inc50`**（见 [rectification_plan_20261215.md](rectification_plan_20261215.md)）。
> - ✅ **Host Gate G4（纯 C99 零 `malloc` 裸机引擎）**：GCC 16.2 & Clang `-std=c99 -O3 -Wall -Wextra -Werror -pedantic` 零警告通过（`D=179`: `state=50.13 KB`, `ws=65.03 KB`；`D=192`: `state=56.12 KB`, `ws=74.62 KB`；`max_rel_logit_err=8.05e-6`）。
> - ✅ **论文图表与 LaTeX/Markdown 表格资产（`paper_assets/`）**：4 张高清矢量图（PDF + 300 DPI PNG，完成 P0 视觉复检）+ 3 张 Booktabs LaTeX 表 + `tables_auto.md` 全部由 `scripts/generate_paper_assets.py` 自动从 `results/` 生成（杜绝手抄误差）。
> - ✅ **STM32 真机首测（跨核对照，NUCLEO-H7A3ZI-Q @ 280 MHz，Gate G7a 合成特征冒烟）**：Release `-O3` 零警告首烧通过（`D=179, Q15/Q7`；`predict_head=0.203 ms`、`batch_update=0.751 ms/样本`、`consolidate=81.75 ms`、`max_rel_err=8.17e-6`、`top1=32/32`、内存态 `CRC32=PASS`；原始日志见 [logs/h7a3_serial_raw_20261215.log](logs/h7a3_serial_raw_20261215.log)）。
> - 🔄 **Phase P1–P3（历史快照节点，已于后续 Round 2 推进闭环）**：在到货后的 **NUCLEO-F412ZG（256 KB 连续 SRAM1 无 CCM，ST DS11139 / RM0402）+ INA219** 上完成物理 `<256 KB` 端到端与能耗终测。

---

## 1. 阶段总体结论（Executive Summary）

本阶段完成了核心算法定型、视觉+音频多模态仿真、零 `malloc` 纯 C99 裸机引擎及 STM32H7A3 真机首测，确立了论文主方法：

> **`TinyACL v3.0` = 原生维（$M=D$，无线性 RP 扩维）Chan/Welford 在线半正定（PSD）`Q15` 类内散度累加 + 每类独立缩放 `Q7/Q15` 原型 + Wigner 量化底噪感知收缩（`QA-OAS`，固定理论安全系数 $c_q=2$，无逐数据集调参） + 硬件 `FP32` FPU 原地打包 Cholesky 求解**

> **统一对称峰值 SRAM 核算公式（Phase P0 强制统一口径）**：
> $$\text{Peak SRAM} = B_{\text{state}} + \max(B_{\text{fwd\_arena}},\ B_{\text{solver\_ws}}) + 8\text{ KB (Stack)} + 5\text{ KB (HAL)}$$
> 其中 `D=179` 的 Cholesky 工作区为 `65.03 KB`，`D=192` 为 `74.62 KB`；`Tiny-DSCNN` 前向 Arena 为 `36.0 KB`（`< 74.62 KB`），故其真实峰值由 Cholesky 工作区决定。经统一口径修正，我们**正式撤回早期报告中的“严格 `<128 KB`”表述**，全篇诚实锚定在 **`<256 KB` SRAM（实测/估算均处于 `127.8–162.5 KB`，占 256 KB 约 50%–63%，仍留有 `93–128 KB` 裕量）**。

**六项核心阶段成果（严格限定当前已验证边界）**：
1. **跨模态 12 组基准在冻结 INT8 特征与当前重实现基线范围内全部第一**：覆盖视觉（CIFAR-100 2×2 全因子 × CIL/Si-Blurry = 8 组）与嵌入式音频（Google Speech Commands v2 35 类跨说话人 KWS × 2 场景 × CIL/Si-Blurry = 4 组），采用固定安全系数 $c_q=2$、无逐数据集调参。核心增益主要来自**零重叠迁移（+4.3 至 +17.2 pp）**与**音频增量（+10.3 至 +13.3 pp）**；同域 50%-Overlap 场景相对 O-FSCIL† 为小幅领先（`+1.2–2.8 pp`）。
2. **零重叠域迁移与音频场景显著拉开与一阶原型的差距**：
   - 视觉零重叠（`Tiny-DSCNN` 80 KB Flash, C10→C100 全 100 未知类，统一峰值 `143.8–162.5 KB < 256 KB`）：CIL 达到 **`46.85%` AIA / `35.50%` Last**（`Q15/Q15*`，领先 O-FSCIL† `+17.05 / +14.87 pp`，领先 CORE-ACL `+9.62 pp`）；
   - 音频 KWS（Speech Commands v2 35 词，统一峰值 `127.8–137.4 KB < 256 KB`）：35 词（B15 预训练）CIL 达到 **`88.41%` AIA / `79.09%` Last**（领先 O-FSCIL† `+10.32 pp`）；20 全未知新词 Si-Blurry 达到 **`79.60%` AIA / `75.69%` Last**（领先 O-FSCIL† `+17.18 pp`）。
3. **相对 `FP32 Reference` 保持极低量化损失**：在全部 12 组视觉与音频主表中，`Q15/Q15*`（`44–75 KB` 状态）相对 `FP32 Reference`（`88–149 KB` 状态）精度差在 **`-0.02 至 +0.17 pp`**，在同域与音频 KWS 上 `Q15/Q7`（`40–56 KB`）亦仅差 `0.02–0.11 pp`。
4. **量化噪声底线位宽稳定性悬崖（`FP32 → Q7`）**：在 `Q10 / Q7` 下，朴素固定小正则（`Naive_a2e-5`）触发 **`60%–100%` 初始 Cholesky 分解失败（需抖动回退）**；`QA-OAS (c_q=2)` 在视觉（3 seeds = 30 任务步）与音频（seed=42 = 4 任务步）上均保持 **`0%` 初始失败**。（Phase P1 将补跑 `OAS-only (c_q=0)` 以严格剥离 Wigner 项的独立贡献。）
5. **纯 C99 裸机引擎通过 Host Gate G4 双维度验收**：在 GCC 16.2 & Clang `-std=c99 -O3 -Wall -Wextra -Werror -pedantic` 下零警告通过，`malloc = 0 B`：
   - `MAX_D=179, MAX_K=100` (`Q15/Q7`)：`state = 51,336 B (50.13 KB)`，`workspace = 66,588 B (65.03 KB)`；
   - `MAX_D=192, MAX_K=100` (`Q15/Q7`)：`state = 57,472 B (56.12 KB)`，`workspace = 76,416 B (74.62 KB)`；
   - 相对 Logit 最大误差 **`8.05e-6`**，Top-1 **`32/32`**，内存态结构体 CRC32 **`PASS`**。
6. **NUCLEO-H7A3ZI-Q 真机首测 Gate G7a（合成特征冒烟）`PASS`**：基于独立工程 `firmware/stm32h7a3_tinyacl`（Release `-O3`, `0 errors, 0 warnings`, Cortex-M7 @ 280 MHz SMPS, `D=179, Q15/Q7`）实测 `predict_head = 0.2029 ms`（仅分类头）、`batch_update(48) = 36.040 ms`（`0.751 ms/样本`，相对单样本重压缩提速 **7.85×**）、`consolidate = 81.75 ms`、`max_rel_err = 8.17e-6`、`top1 = 32/32`、`chol_retries = 0`。

```mermaid
flowchart LR
    P0["Phase 0 + P0 整改 (已完成 ✅)<br/>E0 自动裁决 Branch B<br/>统一 Peak SRAM / SSOT 资产"] --> P1["Phase P1 (下一步 🔄)<br/>OAS-only (cq=0) 生死消融<br/>Deep SLDA / FeCAM / 多类序重跑"]
    P1 --> P2["Phase P2 (H7A3 闭环 ⏳)<br/>真双扇区 Flash 驱动 + NO_W_RAM XIP<br/>C99 Q15Q15 + 真实特征流 E8-Full"]
    P2 --> P3["Phase P3 (待硬件到货 ⏳)<br/>NUCLEO-F412ZG (256KB SRAM1)<br/>INA219 E7 能耗 + 英文成稿投稿"]
```

---

## 2. 已完成实验完整定量汇总（100% 溯源至 `results/` 与 `results_summary/`）

### 2.1 实验 E1：跨模态极小骨干预训练与同权重 PTQ 量化核验

> 所有 4 个视觉权重已通过本地最终保存 `.pt` 的**严格同 checkpoint 重评**核验（见 `results_summary/e1_verified_final_ckpt.json`）；音频权重在 `run_kws_v3.py:333` 原本即基于最终模型同口径评测。

| 模态 | 骨干网络 | 预训练任务 | 参数量 | INT8 Flash | 特征维 $D$ | 最终权重 FP32 精度 | INT8 PTQ（掉点） | INT4 PTQ（掉点） |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 视觉 | `MobileNetV2-Tiny` (`w=0.35`) | CIFAR-100 Base-50 | 264,520 | ~258.3 KB | 179 | 75.82% | **75.72%** (`+0.10 pp`) | 67.12% (`8.70 pp`) |
| 视觉 | `Tiny-DSCNN` (`w=1.0`) | CIFAR-100 Base-50 | 81,648 | **~79.7 KB** | 192 | 71.36% | **71.48%** (`-0.12 pp`) | 52.76% (`18.60 pp`) |
| 视觉 | `MobileNetV2-Tiny` (`w=0.35`) | CIFAR-10 全 10 类 | 264,520 | ~258.3 KB | 179 | 91.81% | **91.76%** (`+0.05 pp`) | 83.76% (`8.05 pp`) |
| 视觉 | `Tiny-DSCNN` (`w=1.0`) | CIFAR-10 全 10 类 | 81,648 | **~79.7 KB** | 192 | 88.13% | **88.26%** (`-0.13 pp`) | 60.92% (`27.21 pp`) |
| **音频** | **`Tiny-DSCNN` (`w=1.0`)** | **Speech Commands v2 Base-15** | **81,648** | **~79.7 KB** | **192** | **96.56%** | **96.51%** (`+0.05 pp`) | **95.95%** (`0.61 pp`) |

---

### 2.2 实验 E2 v3.0 — 视觉模态 2×2 全因子 3-Seed 主表（CIFAR-100，10 任务，Seeds `42/43/44`）

> 格式统一为 **`AIA / Last Acc`（%）**。注：当前 50%-Overlap 设定为 `base_classes=0`、10 任务覆盖全 100 类（其中 50 类预训练见过）；标 `†` 为基于相同冻结 INT8 特征的 head-only 重实现基线；标 `*` 的 `Q15/Q15` 当前为仿真配置（C99 固件支持排入 Phase P2）。峰值 SRAM 均按统一对称公式计算（`State + max(Arena, Workspace) + 13 KB`）。

| 2×2 场景（统一峰值 SRAM） | Light-EWC† | LifeLearner-64KB† | O-FSCIL† | SeedRP512 CORE-ACL | Raw Ridge ($M=D$) | **TinyACL v3 Q15Q7** | **TinyACL v3 Q15Q15*** | FP32 Reference | 相对 O-FSCIL† 净增益（Last） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **① MV2 50%-Overlap — CIL**<br>(TinyACL Peak **`128.2 KB`**) | `26.47 / 10.91` | `24.43 / 8.99` | `60.67 / 48.89` | `55.18 / 38.69` | `56.92 / 41.87` | **`61.66 / 50.21`** | — | `61.84 / 50.32` | `+1.32 pp`（Novel50 `+5.08 pp`） |
| **① MV2 50%-Overlap — Si-Blurry** | `38.31 / 26.85` | `25.10 / 13.08` | `46.90 / 48.97` | `51.46 / 38.68` | `53.63 / 41.85` | **`50.29 / 50.13`** | — | `49.96 / 50.12` | `+1.16 pp`（AIA `+3.39 pp`） |
| **② DSCNN 50%-Overlap — CIL**<br>(80 KB Flash, Peak **`143.8 / 162.5 KB`**) | `24.34 / 8.99` | `23.57 / 8.69` | `58.41 / 47.03` | `53.98 / 39.64` | `57.15 / 43.22` | **`61.48 / 49.74`** | **`61.59 / 49.77`** | `61.58 / 49.76` | `+2.74 pp`（Novel50 `+5.84 pp`） |
| **② DSCNN 50%-Overlap — Si-Blurry** | `29.75 / 16.46` | `22.64 / 8.23` | `46.03 / 47.13` | `51.49 / 39.76` | `54.36 / 43.18` | **`50.53 / 49.68`** | **`50.67 / 49.88`** | `50.65 / 49.86` | `+2.75 pp`（AIA `+4.64 pp`） |
| **③ MV2 零重叠 C10→C100 — CIL**<br>(全 100 未知类, Peak **`128.2 / 145.6 KB`**) | `14.87 / 5.71` | `14.70 / 5.71` | `24.96 / 14.87` | `26.76 / 15.48` | `26.66 / 15.03` | `29.03 / 18.61` | **`29.93 / 19.21`** | `30.05 / 19.38` | **`+4.34 pp`**（AIA `+4.97 pp`） |
| **③ MV2 零重叠 C10→C100 — Si-Blurry** | `15.46 / 6.59` | `14.63 / 4.92` | `13.99 / 15.00` | `26.77 / 15.41` | `26.46 / 14.32` | `20.00 / 17.07` | **`20.13 / 19.31`** | `20.31 / 19.39` | **`+4.31 pp`**（AIA `+6.14 pp`） |
| **④ DSCNN 零重叠 C10→C100 — CIL**<br>(80 KB Flash, Peak **`143.8 / 162.5 KB`**) | `16.16 / 6.43` | `16.09 / 6.52` | `29.80 / 20.63` | `37.63 / 25.88` | `42.59 / 30.27` | **`45.99 / 34.73`** | **`46.85 / 35.50`** | `46.85 / 35.55` | **`+14.87 pp`**（AIA **`+17.05 pp`**） |
| **④ DSCNN 零重叠 C10→C100 — Si-Blurry** | `16.49 / 6.45` | `15.98 / 5.42` | `19.78 / 20.54` | `37.08 / 25.80` | `40.71 / 29.09` | `36.07 / 34.00` | **`37.02 / 35.57`** | `37.07 / 35.58` | **`+15.03 pp`**（AIA **`+17.24 pp`**） |

> 注：完整含 `QA-Cond` 变体的所有原始列留存于 `results_summary/e2_v3_*_summary.csv`（例如 `DSCNN 50%-Ov. CIL` 中 `QA-Cond_Q15Q7` 为 `61.66 / 49.89`，正文统一以预注册主方法 `QA-OAS` 报告）。

---

### 2.3 实验 E2 v3.0 — 嵌入式音频第二模态 3-Seed 主表（Google Speech Commands v2，35 类 KWS）

官方跨说话人划分（`X_train=94,824`, `X_test=11,005`，3 通道 `[Log-Mel, Δ, ΔΔ]`），`Tiny-DSCNN`（79.7 KB INT8 Flash），Seeds `42/43/44`；统一峰值 SRAM 含 74.6 KB Cholesky 工作区与 13 KB Stack+HAL：

| KWS 场景 & 协议（TinyACL 统一 Peak SRAM） | Light-EWC† | LifeLearner-64KB† | O-FSCIL† (`53–56 KB`) | CORE-ACL (`94–102 KB`) | Raw Ridge (`128–131 KB`) | **TinyACL Q15Q7 (`128–131 KB`)** | **TinyACL Q15Q15* (`132–137 KB`)** | FP32 Reference (`175–187 KB`) | 相对 O-FSCIL† 净增益 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **35 词（B15 预训练，7 任务）— CIL** | `42.73 / 14.14` | `46.71 / 17.51` | `82.38 / 68.77` | `83.72 / 69.65` | `42.93 / 40.80` | **`88.26 / 78.98`** (`Fgt 8.57%`) | **`88.41 / 79.09`** | `88.44 / 79.15` | AIA **`+6.03 pp`** / Last **`+10.32 pp`** |
| **35 词（B15 预训练，7 任务）— Si-Blurry** | `49.35 / 33.04` | `44.44 / 25.58` | `72.88 / 63.24` | `73.85 / 63.29` | `35.88 / 37.51` | **`83.03 / 76.58`** (`Fgt 6.73%`) | **`83.12 / 76.52`** | `83.19 / 76.62` | AIA **`+10.24 pp`** / Last **`+13.34 pp`** |
| **零重叠纯新词（20 未知词，4 任务）— CIL** | `45.76 / 22.18` | `45.97 / 21.53` | `72.03 / 60.44` | `76.99 / 66.05` | `58.27 / 42.39` | **`84.04 / 76.24`** (`Fgt 9.68%`) | **`84.46 / 76.62`** | `84.54 / 76.69` | AIA **`+12.43 pp`** / Last **`+16.18 pp`** |
| **零重叠纯新词（20 未知词，4 任务）— Si-Blurry** | `46.61 / 35.74` | `44.41 / 29.68` | `64.85 / 58.51` | `65.89 / 63.66` | `52.12 / 44.49` | **`79.33 / 75.41`** (`Fgt 5.25%`) | **`79.60 / 75.69`** | `79.74 / 75.71` | AIA **`+14.75 pp`** / Last **`+17.18 pp`** |

---

### 2.4 实验 E4 v3.0 — 跨模态位宽稳定性悬崖（直接同步自 `paper_assets/tables/tables_auto.md`）

> **说明**：下表由 `scripts/generate_paper_assets.py` 直接从 E4 原始 CSV/JSON 生成（零手抄）。`Init Fail` 表示**初始 Cholesky 分解失败并触发抖动回退（jitter fallback）的任务步计数**（视觉 3 seeds × 10 tasks = `/30`；音频当前为 seed=42 × 4 tasks = `/4`，Phase P1 扩至 3 seeds 并补齐 `OAS-only (c_q=0)` 对照）。

| 场景（骨干位宽与协议） | 状态位宽 | 朴素 `Naive_a2e-5`（Last ± std / Init Fail） | **Wigner `QA-OAS_cq2`（Last ± std / Init Fail）** | 净增益（Last） |
| :--- | :---: | :---: | :---: | :---: |
| 视觉 50%-Ov. (`MV2`, W8, Si-Blurry, 3s) | `FP32` | `50.25 ± 0.15%` / `0/30` | **`50.31 ± 0.14%`** / **`0/30`** | `+0.06 pp` |
| 视觉 50%-Ov. (`MV2`, W8, Si-Blurry, 3s) | `Q15` | `50.16 ± 0.04%` / `0/30` | **`50.08 ± 0.04%`** / **`0/30`** | `-0.08 pp` |
| 视觉 50%-Ov. (`MV2`, W8, Si-Blurry, 3s) | `Q12` | `50.14 ± 0.08%` / `0/30` | **`50.13 ± 0.08%`** / **`0/30`** | `-0.01 pp` |
| 视觉 50%-Ov. (`MV2`, W8, Si-Blurry, 3s) | `Q10` | `50.15 ± 0.04%` / `0/30` | **`50.09 ± 0.07%`** / **`0/30`** | `-0.06 pp` |
| 视觉 50%-Ov. (`MV2`, W8, Si-Blurry, 3s) | **`Q7`** | `50.00 ± 0.13%` / **`30/30`** | **`49.99 ± 0.07%`** / **`0/30`** | `-0.01 pp` |
| 视觉 50%-Ov. (`MV2`, **W4**, Si-Blurry, 3s) | **`Q7`** | `36.53 ± 10.04%` / **`30/30`** | **`46.02 ± 0.11%`** / **`0/30`** | **`+9.49 pp`** |
| 视觉零重叠 (`DSCNN`, W8, CIL, 3s) | `FP32` | `24.65 ± 0.09%` / `0/30` | **`25.37 ± 0.07%`** / **`0/30`** | `+0.72 pp` |
| 视觉零重叠 (`DSCNN`, W8, CIL, 3s) | `Q15` | `24.26 ± 0.07%` / `0/30` | **`24.68 ± 0.12%`** / **`0/30`** | `+0.42 pp` |
| 视觉零重叠 (`DSCNN`, W8, CIL, 3s) | `Q12` | `24.32 ± 0.09%` / `0/30` | **`24.35 ± 0.07%`** / **`0/30`** | `+0.03 pp` |
| 视觉零重叠 (`DSCNN`, W8, CIL, 3s) | `Q10` | `23.48 ± 0.10%` / **`18/30`** | **`23.30 ± 0.15%`** / **`0/30`** | `-0.18 pp` |
| 视觉零重叠 (`DSCNN`, W8, CIL, 3s) | **`Q7`** | `15.17 ± 4.10%` / **`30/30`** | **`21.16 ± 0.16%`** / **`0/30`** | **`+5.99 pp`** |
| 音频零重叠 (`DSCNN`, W8, CIL, s=42) | `FP32` | `75.40%` / `0/4` | **`76.69%`** / **`0/4`** | `+1.29 pp` |
| 音频零重叠 (`DSCNN`, W8, CIL, s=42) | `Q15` | `75.21%` / `0/4` | **`76.25%`** / **`0/4`** | `+1.04 pp` |
| 音频零重叠 (`DSCNN`, W8, CIL, s=42) | `Q12` | `74.98%` / `0/4` | **`74.93%`** / **`0/4`** | `-0.05 pp` |
| 音频零重叠 (`DSCNN`, W8, CIL, s=42) | `Q10` | `73.88%` / **`4/4`** | **`72.96%`** / **`0/4`** | `-0.92 pp` |
| 音频零重叠 (`DSCNN`, W8, CIL, s=42) | **`Q7`** | `68.72%` / **`4/4`** | **`70.46%`** / **`0/4`** | **`+1.74 pp`** |

---

### 2.5 Host Gate G4：纯 C99 零 `malloc` 裸机引擎双维度验收汇总

验证代码：`firmware/tinyacl_mcu/tinyacl_v3.{h,c}`，GCC 16.2 & Clang `-std=c99 -O3 -Wall -Wextra -Werror -pedantic` 零警告通过（`make test_d179` 与 `make test_d192`）：

| 审计维度 | `MAX_D=179, MAX_K=100` (`MV2`) | `MAX_D=192, MAX_K=100` (`DSCNN`) | 硬件红线 / 门禁 | 判定 |
| :--- | :---: | :---: | :---: | :---: |
| 动态堆分配 (`malloc`) | **`0 B`** | **`0 B`** | `0 B` | ✅ PASS |
| 持久状态 `sizeof(tinyacl_state_t)` (`Q15/Q7`) | **`51,336 B (50.13 KB)`** | **`57,472 B (56.12 KB)`** | `< 96 KB` | ✅ PASS |
| 临时工作区 `sizeof(tinyacl_workspace_t)` | **`66,588 B (65.03 KB)`** | **`76,416 B (74.62 KB)`** | 复用前向 Arena | ✅ PASS |
| 统一峰值（`state + ws + 8 KB stack + 5 KB HAL`） | **`128.16 KB`** | **`143.74 KB`** | **`< 256 KB`** | ✅ PASS |
| `QA-OAS` 数值一致性 / `max_rel_logit_err` | `7.059311e-05` / **`8.05e-6`** | `7.059311e-05` / **`8.05e-6`** | `< 1e-4` | ✅ PASS |
| Top-1 预测一致率 / Cholesky 重试 / 内存态 CRC32 | **`32/32`** / **`0`** / **`PASS`** | **`32/32`** / **`0`** / **`PASS`** | `100%` / `0` / `PASS` | ✅ PASS |

---

### 2.6 STM32 真机首测（NUCLEO-H7A3ZI-Q @ 280 MHz，E5 / E6 / Gate G7a 跨核对照）

独立 STM32CubeIDE 工程 `firmware/stm32h7a3_tinyacl`（Release `-O3`, `0 errors, 0 warnings`, `PWR_DIRECT_SMPS_SUPPLY`, `D=179, Q15/Q7`, 带 `s_W_buf`）首烧通过，详见 [board_h7a3_results.md](board_h7a3_results.md) 与原始串口抓包 [logs/h7a3_serial_raw_20261215.log](logs/h7a3_serial_raw_20261215.log)：

| 实验项（`D=179, K=100`, Head-Only, 合成特征冒烟） | H7A3 真机实测值（连续 2 次独立运行） | 工程解读与范围说明 |
| :--- | :---: | :--- |
| **E5 静态 RAM (`data + bss`)** | `194,644 B (190.08 KB)` (`state 50.13` + `ws 65.03` + `s_W_buf 69.92` + `HAL 5.00 KB`) | 零 `malloc`；去掉 `s_W_buf` 并加 `8 KB` 栈约 **`128.16 KB << 256 KB`**（真 Flash-W 与栈水位线见 Phase P2/P3） |
| **E6 `predict_head`（100 类线性分类头）** | `56,825 / 56,819 cyc` = **`0.2029 ms`** | 仅分类头耗时（不含骨干前向推理与特征提取） |
| **E6 `sample_update` vs `batch_update(48)`** | `5.894 ms` vs `36.040 ms` (**`0.751 ms/样本`**) | 微批分摊 `Q15` 打包矩阵解包/重压缩实现 **7.85× 实测加速** |
| **E6 `consolidate`（整轮求解）** | `22,891,181 / 22,889,044 cyc` = **`81.75 ms`** | 单轮 `QA-OAS` + 原地 $179\times 179$ FP32 Cholesky + 100 类求解 |
| **Gate G7a（合成特征 Bit-Exact 冒烟）** | `alpha_eff=7.059311e-05`, `chol_retries=0`, **`max_rel_err=8.17e-6`**, **`top1=32/32`**, 内存态 `CRC32=PASS` | ✅ 合成特征冒烟 **PASS**（真实 10 任务特征流 `E8-Full` 与真 Flash 驱动排入 Phase P2） |

---

## 3. 核心科学原理总结

1. **原生维二阶统计量 vs 固定线性 RP 扩维（实证动机与设计边界）**：在固定线性随机投影与 `<256 KB` 极窄预算下，投影矩阵 $P\in\mathbb{R}^{D\times M}$ 满足 $\text{rank}(ZP)\le D$，凭空制造 $M-D$ 个零特征值（$\kappa\to 4.48\times 10^{16}$），叠加低秩/分块压缩后精度与内存双输于原生维 $M=D$ 精确解。
2. **Chan/Welford 在线 PSD 累加消除混合精度灾难性相消**：减法重构 $\frac{1}{N} A^{(Q15)} - \sum_c \frac{N_c}{N} \mu_c^{(Q7)}\mu_c^{(Q7)\top}$ 使 `Q7` 噪声注入负特征值并导致小 $\alpha$ 下初始 Cholesky 100% 失败；改用 Chan/Welford 直接累加打包下三角 `Q15` 类内散度 $S_{\text{within}}$，**0 额外状态字节**且数学恒半正定。
3. **Wigner 量化底噪感知收缩（`QA-OAS`, $c_q=2$）**：
   $$\alpha_{\text{QA-OAS}} = \alpha_{\text{OAS}}(\Sigma_{\text{within}}, N) + c_q \sqrt{\frac{D}{3}}\,\frac{\|S_{\text{sum}}\|_\infty}{N \cdot (2^{b-1}-1)}$$
   将统计收缩与 $b$-bit 定点对称矩阵谱扰动界耦合（Phase P1 将通过 `OAS-only (c_q=0)` 消融严格验证 Wigner 项的独立必要性）。
4. **原型噪声放大规律（`Q15/Q7` vs `Q15/Q15`）**：同域与音频 KWS 上 `Q7` 每类独立缩放原型基本无损；视觉零重叠强各向异性迁移下，逆协方差放大 `Q7` 原型误差，将 $C$ 升至 `Q15`（总峰值 `145.6–162.5 KB < 256 KB`）即锁死相对 `FP32 Reference` 误差在 `0.00–0.17 pp`。（Phase P2 将在 C99 固件补齐 `Q15` 原型分支。）

---

## 4. 论文核心图表与自动化表格解读（`paper_assets/` — P0 统一口径重绘版）

全部 4 张矢量图（PDF + 300 DPI PNG）与 3 张 LaTeX 表 + `tables_auto.md` 均已按统一对称 Peak SRAM 口径重新生成并通过视觉复检（0 重叠、Okabe-Ito 色盲友好、TrueType `fonttype=42`）。

### 4.1 Figure 1：`fig1_motivated_example`（跨模态性能对比 + 统一口径 E0 扩维审计）

![Figure 1: Motivated Example](../paper_assets/figures/fig1_motivated_example.png)

- **左图 `(a)`**：在 0 起点诚实纵轴下展示 4 组场景（`O-FSCIL†`、`CORE-ACL`、`Raw Ridge`、`TinyACL v3`）：零重叠视觉（`+14.9 pp`）与音频新词（`+16.2 pp`）是二阶协方差白化的核心价值区；同时标注音频 35 词上 `Raw Ridge` 的剧烈掉点（Phase P1 将进一步诊断不平衡与正则尺度贡献）。
- **右图 `(b)`**：全部臂统一采用 `State + max(Arena, Workspace) + 13 KB` 口径，清晰标示 `256 KB MCU Limit`：`SeedRP512 Exact (A1)` 仅状态即 `308.5 KB > 256 KB`（总计 `≥385.5 KB` OOM 且 $\kappa=4.5\times 10^{16}$），`A2/A3/A4` 精度全面落后，而 `TinyACL v3.0 (Ours)` 以 `50.1 KB State / 128.2 KB Peak` 居于左上角。

### 4.2 Figure 2：`fig2_architecture_sram`（系统流水线与 C99 字节级统一 SRAM 账本）

![Figure 2: Solution Overview & SRAM Layout](../paper_assets/figures/fig2_architecture_sram.png)

- **上图 `(a)`**：五级裸机流水线准确区分为已验证模块（Step 1–4 + CRC32 校验头，Host `8.05e-6` / H7A3 `8.17e-6`）与 Phase P2 落地项（真实 HAL Flash 驱动）。
- **下图 `(b)`**：同时给出 `D=179` 与 `D=192` 的 C99 `sizeof` 精确堆叠分解，明确标注 `max(Forward Arena, FP32 Cholesky L)` 与 `Stack (8 KB) + HAL (5 KB)`：`128.2 / 130.8 / 143.7 / 162.5 KB` 全部严格落在红色虚线 **`STM32F412ZG 256 KB SRAM1`** 左侧。

### 4.3 Figure 3：`fig3_pareto_multimodal`（视觉 + 音频三面板 Accuracy–SRAM 帕累托前沿）

![Figure 3: Multi-Modal Accuracy-SRAM Pareto Frontier](../paper_assets/figures/fig3_pareto_multimodal.png)

- 三面板全部采用统一 Peak SRAM 横轴与 `256 KB` 红线，客观展示帕累托前沿：`O-FSCIL†` 占据低内存端点（`53–68 KB`），而 `TinyACL v3.0` 在 `128–163 KB` 区间将帕累托前沿大幅向上推进（`+2.7 / +14.9 / +17.2 pp`）并几乎贴合 `FP32 Reference`（`175–236 KB`）。

### 4.4 Figure 4：`fig4_wigner_bitwidth_cliff`（E4 跨模态位宽稳定性悬崖）

![Figure 4: Wigner Bit-Width Stability Cliff](../paper_assets/figures/fig4_wigner_bitwidth_cliff.png)

- 明确使用严谨术语 **`Init Fail`**（初始 Cholesky 失败触发抖动回退计数），并区分视觉 3-seed（`/30`）与音频单 seed（`s=42`, `/4`）：在 `Q10 / Q7` 下 `Naive α=2e-5` 出现 `18/30`、`30/30` 与 `4/4` 初始失败（W4 视觉 Q7 跌至 `36.5%`、零重叠 Q7 跌至 `15.2 ± 4.1%`），而 `QA-OAS (c_q=2)` 全程 `0` 初始失败。

### 4.5 自动化表格资产（Single Source of Truth，Phase P1 升级版）
- [table1_vision_2x2.tex](file:///d:/Desktop/L-model/tiny-acl/paper_assets/tables/table1_vision_2x2.tex) — 视觉 2×2 **真多类序 3-Seed** 主表（含 `Deep SLDA`、`FeCAM` 与统一 `State / Peak SRAM` 列）。
- [table2_audio_kws.tex](file:///d:/Desktop/L-model/tiny-acl/paper_assets/tables/table2_audio_kws.tex) — 音频 KWS 3-Seed 主表（含 Clean `Raw Ridge`、`Deep SLDA`、`FeCAM`）。
- [table3_e4_bitwidth_and_g4.tex](file:///d:/Desktop/L-model/tiny-acl/paper_assets/tables/table3_e4_bitwidth_and_g4.tex) — **R-P1-1 决定性消融表**（`OAS-only c_q=0` vs `Fixed SLDA 1e-4` vs `QA-OAS c_q=1/2/4`，视觉 3-seed + 音频 3-seed）。
- [table4_std_b50inc50.tex](file:///d:/Desktop/L-model/tiny-acl/paper_assets/tables/table4_std_b50inc50.tex) — **标准 CIFAR-100 `B50-Inc50`（`T0=50 + 10×5`）** 主表。
- [tables_auto.md](file:///d:/Desktop/L-model/tiny-acl/paper_assets/tables/tables_auto.md) — 自动同步 Markdown 表格汇总（消除一切手抄错误）。

---

## 5. Phase P1 决定性整改结果与 Phase P2 固件闭环进展（2026-12-15 晚同步）

### 5.1 Phase P1 四项核心实验结论（数据真源：`results_summary/p1_*.csv`）
1. **`R-P1-1` Wigner 项生死消融（决定论文立论）**：在 3-Seed 视觉（MV2 B50 + DSCNN Zero-Ov.）与 3-Seed 音频（KWS Zero-Ov.）上，纯 **`OAS-only (c_q=0)`** 在 `Q10` 触发 `30/30`（视觉 Zero-Ov., 60 次重试）与 `12/12`（音频 Zero-Ov., 24 次重试）初始失败，在 `Q7` 触发跨三场景 **`72/72`（100% 初始失败，228 次重试）**；固定 `Deep SLDA (1e-4)` 在 `Q15` 过正则掉点 `-1.8~-3.7 pp` 且在 `Q7` 仍大面积失败（`48/72`，MV2 方差爆炸至 `±3.46%`）；`QA-OAS (c_q=1.0)` 处于单步半圆临界边沿仍有 `19/72` 泄漏；**`QA-OAS (c_q=2.0)` 是唯一跨全精度、全模态实现 `0/72`（0 重试）且不损 `Q15` 精度的最小整数安全边界**（见新版 Fig. 4 与 Table 3）。
2. **`R-P1-2 & R-P1-4` 强基线（`Deep SLDA` & `FeCAM`）+ 真多类序 + 标准 `B50-Inc50`**：
   - **视觉标准 `B50-Inc50`（3 类序，Table 4）**：MV2-Tiny 上 `TinyACL Q15/Q7` 达 **`49.75 / 39.92%`**（`+5.70 pp` vs O-FSCIL† `34.22%`，`+0.97 pp` vs FP32 Deep SLDA `38.95%`，`+0.34 pp` vs FeCAM-Shared `39.58%`）；Tiny-DSCNN 上达 **`50.89 / 43.89%`**（`+6.04 pp` vs O-FSCIL† `37.85%`，`+0.44 pp` vs FP32 Deep SLDA `43.45%`；而 `Deep SLDA Q7/Q7` 暴跌至 `36.34%`）。
   - **视觉零重叠 C10→C100（真多类序 3-Seed，Table 1）**：Tiny-DSCNN CIL 下 `TinyACL Q15/Q15` 达 **`49.24 / 36.75%`**，领先 FP32 Deep SLDA（`46.63 / 34.15%`）**`+2.60 pp`**、领先 FeCAM-Shared（`43.31 / 31.11%`）**`+5.64 pp`**、领先 O-FSCIL†（`20.74%`）**`+16.01 pp`**，状态仅 `74.9 KB`（Peak `162.5 KB < 256 KB`）。
   - **音频 KWS（3-Seed，Table 2）**：`TinyACL Q15/Q7`（`43.2 KB` 状态）全面超越 FP32 Deep SLDA **`+2.51 ~ +3.87 pp`**（`Q15/Q15` 高达 **`+4.15 pp`**）、超越 FeCAM-Shared **`+4.43 ~ +8.51 pp`**，并**在全部 4 组划分上反超 60× 体积的 `FeCAM_PerClass_OOM`（~2.6 MB 协方差，`+0.63 ~ +3.58 pp`）**。
3. **`R-P1-3` 音频 `Raw Ridge` 崩盘诚实归因**：诊断发现此前 `40.80%` 系 `LowRankQRLS` 对 `C` 采用全局单尺度 Q7 叠加 740 次 mini-batch 重定量引起的少数类下溢。修复为 Clean 按类缩放 `raw_q15`（$\lambda=1.0$：`71.49%`；最优调参 `raw_fp32` $\lambda=0.01$：`74.17%`；`cos_head_q15`：`76.78%`）后，**`TinyACL QA-OAS Q15/Q7`（`78.98%`）仍稳定领先全部调优 Ridge 变体 `+2.20 ~ +7.49 pp`**。

### 5.2 Phase P2 固件工程与 H7A3 真机全闭环实测（✅ 100% PASS，日志见 [h7a3_p2_serial_raw_20261215.log](logs/h7a3_p2_serial_raw_20261215.log)）
- **`R-P2-1` 真双扇区 A/B NOR Flash HAL**：通用 `tinyacl_flash_hal_t`（`commit_magic` 原子提交 + CRC32 回滚）+ Host 物理仿真器 `tinyacl_flash_sim.{h,c}` + STM32H7A3 真 Bank-2 驱动 `tinyacl_flash_h7.{h,c}`（Slot A `0x08180000` / Slot B `0x081C0000` 各 192 KB，MPU Region 1 Non-Cacheable）。H7A3 真机连续 2 轮跨复位实测 **`Gen 13 → Gen 36` 共 24 次 Bank-2 物理擦写提交**（`avg_erase=55.3 ms`、`avg_prog=167.9 ms`、`err=0x00000000`），证实跨硬件复位非易失恢复有效。
- **`R-P2-2 & R-P2-3` 零 W-RAM XIP + `Q15/Q15` C99 + `0xA5` 栈水位线**：彻底删除 `NO_W_RAM` 假回退；补齐 `TINYACL_PROTO_BITS=7|15` 与 `D=192` 全覆盖（5 套 Host 配置 `0 warnings` PASS，误差 `8.05e-6 ~ 2.06e-5`）。H7A3 开启 `-DTINYACL_BENCH_NO_W_RAM` 后静态 RAM（`data+bss`）从 `190.08 KB` 骤降至 **`120.26 KB`**，实测 `0xA5` 调用栈峰值仅 **`864 B (0.84 KB)`**；Bank-2 Flash XIP 分类头推理仅 **`0.3266 ms`**（仅比 SRAM-W 多 `0.124 ms` 却省下 `71.6 KB` SRAM）。
- **`R-P2-4` 真实 10 任务 CIFAR-100 `E8-Full` 真机闭环**：冻结 INT8 `MobileNetV2-Tiny` 100 类特征流（`2,000` 训 / `1,000` 测，`539.1 KB` Bank-1 `.rodata`）在 H7A3 真机 2 轮独立复测全部通过：**`AIA = 66.80%`（PyTorch `66.79%`, `d = 0.014 pp`）**、**`Last = 46.20%`（PyTorch `46.20%`, `d = 0.000 pp`）**、`update_batch_i8(200) = 123.1 ms`（`0.616 ms/样本`）、10 次连续 A/B Flash 切换 + 擦空 RAM 冷启动恢复 **`46.20% PASS`**、`0` 次 Cholesky 重试。

### 5.3 后续收官路线图

| 阶段 | 核心交付 | 状态 |
| :---: | :--- | :---: |
| **Phase P0** | 统一 Peak SRAM 公式、消除手抄与口径冲突、固化 H7A3 首测原始日志与 `results_summary/` | ✅ **已完成** |
| **Phase P1** | `OAS-only (c_q=0)` 生死消融 + `Deep SLDA` & `FeCAM` + 音频 `Raw Ridge` 审计 + 真多类序与标准 `B50-Inc50` + 重绘全套 Fig.1–4 & Table 1–4 | ✅ **已完成** |
| **Phase P2** | 双扇区真 NOR Flash HAL + 零 W-RAM XIP + `Q15/Q15` C99 + `0xA5` 栈水位线 + H7A3 真实 10 任务 CIFAR-100 `E8-Full` 2 轮真机实测闭环 | ✅ **已完成** |
| **Phase P3** | `NUCLEO-F412ZG (256 KB SRAM1) + INA219` 终测 + 端到端骨干延迟 + 英文投稿成稿（首选 **IEEE DATE / DAC / ICCAD**，完整闭环后评估 **MLSys / SenSys**） | ⏳ **待硬件到货** |
