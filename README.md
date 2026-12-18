# TinyACL v3.0 — Quantization-Aware Second-Order Analytic Continual Learning Under 256 KB SRAM

**Bare-Metal Fixed-Point Streaming Second-Order Continual Learning on Sub-256 KB Microcontrollers**

> **项目当前状态（Round 2–4 算法/统计整改 + Phase P3 `NUCLEO-F412ZG` & `INA219` Stage 1 & Stage 2 真机端到端全闭环，100% 以 `results_summary/`、`docs/board_f412_results.md` 与 `scripts/generate_paper_assets.py` 为唯一事实真源）**：
> - ✅ **Gate A（多配置离线可复现 C99 引擎，GCC 16.2 & Clang 双编译器 0 warnings PASS）**：独立提交 3 份不互覆 Golden 头文件（`d179_q7`、`d192_q7`、`d192_q15`）+ 编译期 `#error` 维度/位宽失配断言 + 全量宿主机脚本 [`run_host_gate_all.py`](scripts/run_host_gate_all.py)；5 目标 × 双编译器 + 2 项编译期负例全部 PASS（`D=179 Q15/Q7`: `8.05e-6`、`D=192 Q15/Q7`: `4.79e-5`、`D=192 Q15/Q15`: `1.51e-5`、`test_bench_nowram` & `test_e8_val`: `0.000 pp`），逐字原始日志归档至 [`docs/logs/host_gate_g4_all_raw.log`](docs/logs/host_gate_g4_all_raw.log)。
> - ✅ **Gate B（双轨 SRAM 透明度 + 量化 `FeCAM-Shared` + MCU 系统基线与 `QA-Cond` 同协议补齐）**：
>   - [`sram_estimator.py`](src/tinyacl/utils/sram_estimator.py) 严格区分 **Actual Code Layout**（按 `baselines.py` 与 C99 `sizeof` 实算：Dense FP32 Deep SLDA `273.9–307.4 KB OOM`、Dense+Prec FP32 FeCAM-Shared `399.1–451.4 KB OOM`、Per-Class FeCAM `24.5–28.2 MB OOM`）与 **Packed Lower-Bound**（若将基线手工重写为本文打包下三角无常驻逆布局后的理论下界），全表透明公开；
>   - 补齐无常驻逆矩阵的 `<256 KB` 量化基线 `FeCAM_Shared_Q15Q7` / `Q7Q7`、`TinyACL_v3_QA-Cond_Q15Q7` 以及 5 个 MCU 头端梯度/回放基线（`Finetune` / `Light-EWC` / `Light-LwF` / `LifeLearner-64KB` / `TTE-SparseCL`），全部在统一 3 随机类序（`seeds 42/43/44`）下评测并自动合入 **Table 1–5** 与 **Fig. 3**；旧 `Raw Ridge` 下溢 Bug 行已明确标记为 `Raw_Ridge_LegacyBug_Deprecated`，主表统一使用修复后的 Clean `Raw Ridge`（R-P1-3）。
> - ✅ **Gate C（低位宽 Cholesky 稳定性消融精确计数与术语消歧）**：覆盖 W8 CIL 3 轨（`30+30+12 = 72` 次求解/精度）与全 10 轨 × 5 精度（共 **`1,320`** 次求解）：
>   - 纯 `OAS-only (c_q=0)` 在 `Q10` 出现轨道依赖失败（W8 CIL `42/72`：`0/30` MV2、`30/30` DSCNN Zero-Ov.、`12/12` Audio），在 `Q7` 发生普适失败（W8 CIL **`72/72`**，全 10 轨 **`264/264`**）；
>   - `Fixed-Shrinkage SLDA (1e-4, online cov)`（已与主表 `Fixed-Cov Deep SLDA` 彻底消歧）在 `Q15` 掉点 `0.19–3.74 pp`，在 `Q7` 仍失败 `48/72`（全 10 轨 `197/264`）；
>   - **`QA-OAS (c_q=2.0)`** 为 Wigner 半圆律渐近谱边界 $\Delta\sqrt{D/3}$ 的解析 $2\times$ 安全裕量（且在 10/10 LOTO 与 2/2 跨模态 CV 中全部被确定性选中），达成 **`0 / 1,320`** 初始失败（`c_q=4.0` 亦 0 失败，在 `Q10/Q7` 下因过收缩掉点 `0.17–1.87 pp`，在 `Q15` 下与 `c_q=2.0` 基本持平；`Q15` 代价仅 `0.01–0.20 pp`，含 MV2 较 Naive `50.76%` 低 `-0.08 pp`）。
> - ✅ **Gate D（H7A3 三配置全真机硅矩阵 + `E8-Val` 验证 + 全仓文档 SSOT 统一）**：
>   - **NUCLEO-H7A3ZI-Q @ 280 MHz 实板三配置全 PASS**（`Release -O3`, `0 errors, 0 warnings`，Bank-2 真 NOR Flash XIP，`0 B` W-RAM，实测 `0xA5` 调用栈峰值均严格 **`864 B`**）：`D=179 Q15/Q7`（`120.26 KB` 静态 RAM, `8.17e-6`）、`D=192 Q15/Q7`（`135.85 KB`, `4.80e-5`）、`D=192 Q15/Q15`（`154.60 KB`, `1.50e-5`），完整日志见 [`docs/logs/`](docs/logs/) 与 [`docs/board_h7a3_results.md`](docs/board_h7a3_results.md)；
>   - **`E8-Val`（Real-Feature 10-Task Head Validation: 2k/1k, seed-42, MV2）**两轮真机 PASS：`AIA = 66.80%`（PyTorch `66.79%`, `|Δ|=0.014 pp`）、`Last = 46.20%`（PyTorch `46.20%`, `|Δ|=0.000 pp`）、跨复位 `Gen 13→36` 连续 24 次 Bank-2 真 Flash 提交（`err=0x00000000`）与擦空 RAM 冷启动恢复 `46.20% PASS`（注：掉电原子回滚由协议设计 + Host 撕裂写仿真 PASS + H7A3 跨硬件复位恢复 PASS 共同支撑，物理写中途拉拔断电尚未在硅片实测）。
> - ✅ **Phase P3（物理 `<256 KB` 目标板 `ST NUCLEO-F412ZG` @ 100 MHz + 外部 `INA219` Stage 1 & Stage 2 全部闭环！）**：完整原始日志与 `.map` 见 [`docs/board_f412_results.md`](docs/board_f412_results.md) 与 [`docs/logs/f412_*`](docs/logs/)：
>   - **Stage 1（三配置物理 `<256 KB` SRAM1 + 零 Flash 膨胀 VCP 10 任务 `E8-Val` + 7 窗口 `INA219` 能耗）**：`D=179 Q15/Q7`（`124.15 KB` 含 8 KB 栈，`+131.85 KB` 裕量，XIP `0.776 ms / 81.4 µJ`）、`D=192 Q15/Q7`（`139.75 KB`，XIP `0.830 ms / 94.1 µJ`）、`D=192 Q15/Q15`（`158.50 KB`，`+97.50 KB` 裕量，XIP `0.831 ms / 85.6 µJ`，`batch48 = 247.4 µJ/样`），实测 `0xA5` 栈峰值均为 `888 B`，真 F4 内部 Flash A/B 提交 `err=0x0`；VCP 实时 10 任务 `E8-Val`：`AIA 66.71% / Last 45.50%`，擦空 RAM 冷启动恢复 `45.50% PASS`；
>   - **Stage 2（片上真端到端 BN 折叠 INT8 `Tiny-DSCNN` + `TinyACL v3.0 D=192 Q15/Q15`）**：`86.95 KB` INT8 权重 Flash，`30.00 KB` CNN Arena 直接复用在 `ws->L_packed` 中实现 **`+0 B` 额外 `.bss` SRAM**（静态总 RAM 仍严格 `162,300 B = 158.50 KB`），Gate G7b 位级对齐 `max_abs_feat_err = 4.47e-08`（`cos_sim = 0.9999996–1.0000001`）；端到端推理 `295.94 ms / 22.39 mJ`（TinyACL 分类头仅占 `+0.26%` 时延 / `+0.56%` 能耗），完整 48 样本新关键词注册 + 双扇区 A/B Flash 提交 `17.48 s / 1.269 J`（其中 TinyACL 占 `199.7 mJ = 15.7%`，与 Stage 1 孤立算子推算 `199.2 mJ` 交叉吻合至 `0.25%`）。

---

## 核心方法与 Round 2 SSOT 主结果摘要

**TinyACL v3.0** 针对物理片上 SRAM ≤256 KB 的裸机 MCU（无原生 FP16 算术、零动态堆分配），在冻结 INT8 极小骨干的原生特征维度（$M=D\in\{179,192\}$）上构建三项算法-数值-硬件协同设计：
1. **Chan/Welford 在线半正定（PSD）`Q15` 类内散度累加器**：打包下三角 `Q15` $S$ + 按类独立缩放 `Q7/Q15` 原型 $C$，零额外状态字节消除混合精度减法重构灾难性相消；
2. **Wigner 量化底噪感知收缩（`QA-OAS`，固定安全系数 $c_q=2.0$，无逐数据集调参）**：$\alpha = \alpha_{\text{OAS}}(\Sigma_{\text{within}}, N) + c_q\sqrt{D/3}\,\frac{\|S\|_\infty}{N(2^{b-1}-1)}$；
3. **存储-计算解耦的零 `malloc` 纯 C99 静态运行时 + 双扇区 A/B NOR Flash XIP**：`FP32` FPU 原地打包 Cholesky 与前向激活 Arena 时分复用；分类头权重 `W` 流式直写双扇区 NOR Flash 并经 XIP 读取预测（**`0 B` W-RAM**）。

### 跨模态主结果速览（Round 2 SSOT：3 个独立随机类序 on deterministic INT8 features，格式：`AIA / Last±std %`）

> **统一 Peak SRAM 公式（Actual Code Layout，所有方法统一假设 Flash-XIP `W`）**：
> $$\text{Peak SRAM} = \text{State} + \max(\text{Forward\_Arena},\ \text{Solver\_Workspace}) + 8\text{ KB (Stack)} + 5\text{ KB (HAL)}$$
> 完整 5 张 LaTeX 表格（Table 1–5）、双轨 SRAM 对比表（Actual Code vs Packed Lower-Bound）及全部 `AIA ± std` 见 [`paper_assets/tables/tables_auto.md`](paper_assets/tables/tables_auto.md) 与 [`paper_assets/tables/`](paper_assets/tables/)。

| 模态与场景（3 随机类序，均基于冻结 INT8 特征 head-level） | TinyACL Actual Peak (`Q15Q7 / Q15Q15`) | O-FSCIL† (`56–95 KB`) | Deep SLDA Q15/Q7 (`159–180 KB`) | FeCAM-Shared Q15/Q7 (`159–180 KB`) | **TinyACL v3.0 (`Q15Q7 / Q15Q15`)** | FP32 Ref (Packed) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **视觉标准 `B50-Inc50`** (`MV2-Tiny`, `T0=50 + 10×5`) | `128.2 / 145.6 KB` | `45.09 / 34.22±0.00` | `49.01 / 39.04±0.01` | `49.66 / 39.47±0.00` | `49.75 / 39.92±0.04`<br>**`49.81 / 39.96±0.01`** | `49.81 / 39.89±0.00` |
| **视觉标准 `B50-Inc50`** (`Tiny-DSCNN` 80 KB Flash) | `143.8 / 162.5 KB` | `45.98 / 37.85±0.00` | `50.54 / 43.41±0.01` | `50.02 / 42.86±0.01` | **`50.89 / 43.89±0.00`**<br>`50.96 / 43.82±0.02` | `50.95 / 43.82±0.00` |
| **视觉 50%-Ov. 多类序** (`MV2-Tiny`, CIL / Si-Blurry) | `128.2 / 145.6 KB` | `63.52 / 48.73±0.00`<br>`53.18 / 48.73±0.00` | `64.57 / 50.49±0.01`<br>`55.34 / 50.37±0.07` | `64.80 / 50.68±0.00`<br>`54.72 / 50.73±0.02` | **`64.56 / 50.74±0.02`** *(Q15Q15)*<br>**`55.68 / 50.74±0.01`** *(Q15Q15)* | `64.56 / 50.66±0.00`<br>`55.67 / 50.66±0.00` |
| **视觉零重叠 C10→C100** (`Tiny-DSCNN`, 全 100 未知类) | `143.8 / 162.5 KB` | `31.19 / 20.74±0.00`<br>`20.81 / 20.74±0.00` | `46.62 / 34.12±0.01`<br>`36.49 / 33.84±0.05` | `43.29 / 31.10±0.01`<br>`32.49 / 31.00±0.04` | `48.45 / 35.89±0.04` *(Q15Q7, 同精 +1.77/+4.79)*<br>**`49.24 / 36.75±0.03`** *(Q15Q15, iso-SRAM +2.63/+5.65)*<br>**`39.81 / 36.71±0.07`** *(Si-Blurry iso-SRAM +2.87/+5.71)* | `49.29 / 36.72±0.01`<br>`39.82 / 36.72±0.01` |
| **音频 KWS 35 词（B15 预训练）** (Speech Commands v2) | `130.8 / 137.4 KB` | `82.38 / 68.77±1.63`<br>`72.88 / 63.24±6.74` | `86.92 / 76.44±0.99`<br>`80.62 / 73.05±3.50` | `85.70 / 74.56±1.01`<br>`78.91 / 71.07±3.85` | `88.26 / 78.98±0.74` *(Q15Q7, 同精 +2.54/+4.42)*<br>**`88.41 / 79.09±0.75`** *(Q15Q15, iso-SRAM +2.65/+4.53)*<br>**`83.03 / 76.58±2.42`** *(Si-Blurry Q15Q7, 同精 +3.53/+5.51)* | `88.44 / 79.15±0.75`<br>`83.19 / 76.62±2.36` |
| **音频 KWS 零重叠** (20 全未知新词，官方跨说话人) | `127.8 / 131.6 KB` | `72.03 / 60.44±0.14`<br>`64.85 / 58.51±1.90` | `81.27 / 72.50±0.02`<br>`76.01 / 71.39±0.31` | `78.20 / 68.62±0.04`<br>`72.54 / 67.26±0.54` | `84.04 / 76.24±0.05` *(Q15Q7, 同精 +3.74/+7.62)*<br>**`84.46 / 76.62±0.07`** *(Q15Q15, iso-SRAM +4.12/+8.00)*<br>**`79.60 / 75.69±0.51`** *(Si-Blurry iso-SRAM +4.30/+8.43; 同精 +4.02/+8.15)* | `84.54 / 76.69±0.01`<br>`79.74 / 75.71±0.54` |

---

### STM32 双平台裸机真机硅验证速览（主目标 `NUCLEO-F412ZG` 256 KB SRAM1 + 跨核对照 `NUCLEO-H7A3ZI-Q`）

#### (A) 主目标板 `NUCLEO-F412ZG`（`STM32F412ZGT6` @ 100 MHz, 物理 256 KB 连续 SRAM1, `INA219` 实测能耗）

| 实测指标 (`K=100`, Release `-O3`, `0 B` 堆, `0 B` W-RAM Flash XIP, ALL LEDs OFF) | **`D=179, Q15/Q7`** (MV2-Tiny) | **`D=192, Q15/Q7`** (Tiny-DSCNN) | **`D=192, Q15/Q15`** (DSCNN + **Stage 2 E2E**) |
| :--- | :---: | :---: | :---: |
| **总静态 RAM (`data+bss`, 已含 8 KB 栈) / 256 KB 剩余裕量** | **`124.15 KB`** (`+131.85 KB`) | **`139.75 KB`** (`+116.25 KB`) | **`158.50 KB`** (`+97.50 KB`, **CNN 复用 `+0 B`**) |
| **实测 `0xA5` 栈水印 / `batch_update(48)` 每样本时延与能耗** | `888 B` / `2.90 ms` (`204.8 µJ`) | `888 B` / `3.50 ms` (`252.8 µJ`) | `888 B` / `3.32 ms` (`247.4 µJ`) |
| **`consolidate` / 100 类 Flash-XIP `predict_head`** | `355.2 ms` (`24.3 mJ`) / **`0.776 ms`** (`81.4 µJ`) | `392.1 ms` (`27.4 mJ`) / **`0.830 ms`** (`94.1 µJ`) | `387.5 ms` (`26.6 mJ`) / **`0.831 ms`** (`85.6 µJ`) |
| **真 F4 Flash A/B 提交（`err=0x0`） / VCP `E8-Val` 或 Stage 2 E2E** | `1.88 s` (`99.0 mJ`) / VCP `E8-Val`: `66.71/45.50%` (冷启动 PASS) | `2.99 s` (`187.1 mJ`) / Gate G7a `4.80e-5` | `3.05 s` (`187.3 mJ`) / **Stage 2 E2E**: 推理 `295.9 ms (22.39 mJ)`, 48 样注册 `17.48 s (1.269 J)` |

#### (B) 跨核对照板 `NUCLEO-H7A3ZI-Q`（Cortex-M7 @ 280 MHz, Zero-W-RAM Bank-2 Flash XIP）

| 实测指标 (`K=100`, Release `-O3`, `0 errors, 0 warnings`) | **`D=179, Q15/Q7`** (MV2-Tiny) | **`D=192, Q15/Q7`** (Tiny-DSCNN) | **`D=192, Q15/Q15`** (DSCNN Lossless) |
| :--- | :---: | :---: | :---: |
| **Static RAM (`data + bss`, `0 B` W-RAM)** | **`120.26 KB`** (`123,148 B`) | **`135.85 KB`** (`139,112 B`) | **`154.60 KB`** (`158,312 B`) |
| ↳ `state` / `workspace` (`sizeof`) | `50.13 / 65.03 KB` | `56.12 / 74.62 KB` | `74.88 / 74.62 KB` |
| **实测 `0xA5` 调用栈峰值 / 含 8 KB 保守栈总 RAM** | **`864 B`** / `128.26 KB` | **`864 B`** / `143.85 KB` | **`864 B`** / `162.60 KB` |
| **`sample_update` / `batch_update(48)`** | `5.896 ms` / `36.00 ms` | `6.698 ms` / `41.22 ms` | `6.695 ms` / `41.23 ms` |
| **`consolidate` / Bank-2 Flash XIP `predict_head`** | `80.58 ms` / **`0.3266 ms`** | `95.00 ms` / **`0.3497 ms`** | `95.00 ms` / **`0.3497 ms`** |
| **Bank-2 Flash 编程字节 / 稳态 `full_commit`** | `122,976 B` / `379.2 ms` | `134,304 B` / `415.4 ms` | `153,504 B` / `452.9 ms` |
| **Gate G7a (`max_rel_err` / `top1` / `HAL err`)** | **`8.17e-6`** / `32/32` / `0` | **`4.80e-5`** / `32/32` / `0` | **`1.50e-5`** / `32/32` / `0` |
| **`E8-Val`（真实 10 任务 CIFAR-100, 2k/1k, seed-42）** | **`AIA 66.80% / Last 46.20%`** (PT 差 Last `0.000` / AIA `0.014 pp`), 冷启动 PASS | —（`D=179` 特征流） | —（`D=179` 特征流） |

---

## 现行唯一文档导航表（SSOT vs 历史快照）

| 类别 | 文档路径 | 说明 |
| :--- | :--- | :--- |
| **★ 现行核心真源（Active SSOT）** | [`paper_assets/tables/tables_auto.md`](paper_assets/tables/tables_auto.md) & [`paper_assets/`](paper_assets/) | 由 `results_summary/` 全自动生成的 Fig.1–6、Table 1–8（含 Holm 校正与 F412ZG Table 8）与双轨 SRAM 台账 |
| **★ 现行第三阶段综合报告（Active SSOT）** | [`docs/phase3_stage_report.md`](docs/phase3_stage_report.md) | 覆盖研究理论与数学推导、全量实验数据台账（含 Holm 校正、R3-D1 3 骨干种子、R4 Wigner-only 消融与 F412ZG P3 实测）、Fig.1–6/Table 1–8 剖析与四轮评审闭环核查 |
| **历史阶段报告（Phase 2 / 早期快照）** | [`docs/phase2_stage_report.md`](docs/phase2_stage_report.md) ｜ [`docs/phase0_stage_report.md`](docs/phase0_stage_report.md) ｜ [`docs/phase1_stage_report.md`](docs/phase1_stage_report.md) | Phase P0–P2 阶段记录及早期归档（Phase 0/1 顶部已标 `SUPERSEDED`，最新汇总以 `phase3_stage_report.md` 与 `tables_auto.md` 为准） |
| **★ 现行主目标板实测报告（Active SSOT）** | [`docs/board_f412_results.md`](docs/board_f412_results.md) & [`docs/logs/f412_*`](docs/logs/) | **NUCLEO-F412ZG（256 KB SRAM1）+ INA219 Stage 1 & Stage 2 端到端全硅验证报告**与 11 份原始串口/能耗/`.map` 日志 |
| **★ 跨核对照板实测报告（Active SSOT）** | [`docs/board_h7a3_results.md`](docs/board_h7a3_results.md) & [`docs/logs/h7a3_*`](docs/logs/) | NUCLEO-H7A3ZI-Q 三配置硅验证矩阵、`E8-Val` 与 4 份原始逐字日志 |
| **★ 现行论文骨架与实验矩阵** | [`paper_skeleton.md`](paper_skeleton.md) ｜ [`experiment_matrix.md`](experiment_matrix.md) | 同步至 Round 3 口径（含 F412ZG `DS11139` Phase P3 规划） |
| **评审与投稿规划档案（Audit Trail）** | [`docs/review_report_round4_20261216.md`](docs/review_report_round4_20261216.md) ｜ [`docs/contribution_positioning_20261216.md`](docs/contribution_positioning_20261216.md) ｜ [`docs/iccad_submission_plan_20261216.md`](docs/iccad_submission_plan_20261216.md) | 第四轮复核、贡献定位与 ICCAD 2027 路线图（第一至三轮见 `docs/review_*_20261215.md` 与 `*_round3_*.md`） |

---

## 快速离线复现指南

### 1. 纯 C99 宿主机全目标离线回归（无需 Python，GCC & Clang 0 warnings）
```bash
make -C firmware/tinyacl_mcu test_all        # 覆盖 d179 / d192 / d192_q15 / bench_nowram / e8_val
python scripts/run_host_gate_all.py          # 双编译器（GCC + Clang）+ 2 项编译期防错负例全量复核
```

### 2. 由 `results_summary/` 一键重生成全部论文图表（Fig.1–6）与 LaTeX 表格（Table 1–8）
```bash
python scripts/generate_paper_assets.py
```

### 3. STM32 物理板级部署（主目标 `F412ZG` + 跨核对照 `H7A3` + `INA219` 读表端）
- **主目标板（`ST NUCLEO-F412ZG` @ 100 MHz，256 KB 连续 SRAM1，Stage 1 & Stage 2 已全量验证）**：在 STM32CubeIDE 中打开 [`firmware/stm32f412_tinyacl`](firmware/stm32f412_tinyacl) → **Release (`-O3`)** 编译烧录；串口菜单支持 `[g]`（Gate G7a + Stage 2 Gate G7b）、`[e]`（7 窗口 E7 能耗）、`[k]`（Stage 2 端到端 5 窗口能耗）、`[s]`（零 Flash 膨胀 VCP `E8-Val`，宿主机执行 `python scripts/run_f412_vcp_e8.py --port COMx`）。
- **跨核对照板 & `INA219` 读表端（`ST NUCLEO-H7A3ZI-Q` @ 280 MHz）**：打开 [`firmware/stm32h7a3_tinyacl`](firmware/stm32h7a3_tinyacl) → **Release (`-O3`)**（通过 `ina219_meter_h7.h` 中 `TINYACL_H7_INA219_METER_MODE` 切换 H7A3 自身硅验证与 `INA219` 精密功耗采集模式；**严禁修改 `PWR_DIRECT_SMPS_SUPPLY`**）。
