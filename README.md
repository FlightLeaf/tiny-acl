# TinyACL v3.0 — Quantization-Aware Fixed-Point Streaming LDA Under 256 KB SRAM

**Bare-Metal Fixed-Point Streaming Second-Order Analytic Continual Learning on Sub-256 KB Microcontrollers**

> **项目当前状态（2026-12-21，Gate R56-A/B 理论与口径闭环 + Phase P3 `NUCLEO-F412ZG` & `INA219` Stage 1 & 2 微基准验证，100% 以 `results_summary/`、`docs/phase3_stage_report.md`、`docs/board_f412_results.md` 与 `scripts/generate_paper_assets.py` 为唯一事实真源）**：
> - ✅ **Gate R56-B（A8 误差分解、累积 Wigner 界 `QA-OAS-Cum`、$\sqrt{D}$ 缩放、诚实归因与单环境确定性单调性全闭环）**：
>   - **A8 全 1,056 步谱分解**（[`r56_a8_spectral_audit.csv`](results_summary/r56_a8_spectral_audit.csv)）：单次量化误差精确吻合 Wigner 半圆律（中位比 `0.984–0.987×`）；证实此前需 $c_q\approx 1.5\text{–}2.0$ 的主因是**顺序 $T$ 步重量化方差累积** $\sqrt{\sum_{t=1}^{T}\Delta_{S,t}^2}$ 而非 Tracy–Widom。在线追踪标量 `sum_delta2`（**仅 +4 B**）构成零自由参数累积界 **`QA-OAS-Cum`（$c_q'=1.0$）**：全 10 轨达成 **`0 / 1,056`** 经验零初始失败（10/10 LOTO 全选 `1.0`），在流式微批压测 $T\in\{100, 500\}$ 下持续 PASS（旧单步 $c_q=2.0$ 已失效，[`r56_a8_microbatch_audit.csv`](results_summary/r56_a8_microbatch_audit.csv)），受控合成 $\sqrt{D}$ 缩放（$D\in\{64..384\}$）拟合斜率 **`0.49–0.52`**（$R^2\ge 0.997$，[`r56_dim_scaling_audit.csv`](results_summary/r56_dim_scaling_audit.csv)）；固件保留 8 步有界重试回退兜底。
>   - **诚实归因（9 点扫描 + 无泄漏 `Base-CV Deep SLDA`）**（[`r56_slda_base_cv_summary.csv`](results_summary/r56_slda_base_cv_summary.csv)、[`r56_fixed_shrink_extended_summary.csv`](results_summary/r56_fixed_shrink_extended_summary.csv)）：在 Q15 上调小固定 $\epsilon$（Task-0 5 折 CV）可收回相对默认 `1e-4` 的大部分精度差距，但将 Q15 调优 $\epsilon$ 移至 Q7 失败 `12/30` MV2、`30/30` DSCNN、`12/12` KWS，而 Q7 安全固定值 `3e-4` 在 Q15 掉点 `0.56–5.80 pp`。`QA-OAS-Cum` 实现**跨数据集/跨位宽免调参**，并在 Q7 (simulation) KWS 达 `71.30%`（超过 `3e-4` oracle `+0.50 pp`）。
>   - **单环境 CPU IEEE-754 确定性重跑**（[`r56_deterministic_ablation_cond.csv`](results_summary/r56_deterministic_ablation_cond.csv)）：全 10 轨 × 4 位宽严格满足单调性（**0 例违背**），同步公开条件数 $\kappa_{\text{p50/p95/max}}$ 与谱余量分布。
> - ✅ **Gate A（双编译器离线 C99 引擎，GCC 16.2 & Clang 23.1 0 warnings PASS）**：3 份独立 Golden（`d179_q7`、`d192_q7`、`d192_q15`）+ 编译期 `#error` 防错断言；5 目标 × 双编译器 + 2 负例全 PASS（[`host_gate_g4_all_raw.log`](docs/logs/host_gate_g4_all_raw.log)）。
> - ✅ **跨核对照板 `NUCLEO-H7A3ZI-Q` @ 280 MHz 三配置硅验证 PASS**（[`docs/board_h7a3_results.md`](docs/board_h7a3_results.md)）：`120.26 / 135.85 / 154.60 KB` 静态 RAM（`0 B` W-RAM Bank-2 Flash XIP、`864 B` 栈水印）、XIP `0.327–0.350 ms`、`E8-Val`（head-level）`AIA 66.80% / Last 46.20%`（PyTorch 差 `0.014 / 0.000 pp`）。
> - ✅ **主目标板 `ST NUCLEO-F412ZG` @ 100 MHz（物理 256 KB 连续 SRAM1）+ 外部 `INA219` Stage 1 & Stage 2 微基准验证**（[`docs/board_f412_results.md`](docs/board_f412_results.md)，原始日志勘误隔离于 [`docs/logs/ERRATA.md`](docs/logs/ERRATA.md)，误差预算见 [`r56_ina219_uncertainty_budget.csv`](results_summary/r56_ina219_uncertainty_budget.csv)）：
>   - **Stage 1（三配置 + VCP `E8-Val` + 7 窗口能耗）**：静态 RAM `124.15 / 139.75 / 158.50 KB`（含 8 KB 栈，`+97.50 KB` 裕量，Stage 1 头部 `0xA5` 栈水印 `888 B`），100 类 Flash XIP `predict_head` `0.776–0.831 ms` / `81.4±2.1 – 94.1±1.3 µJ`（单次捕获组合 95% 不确定度 `1.30–2.59%`），单 Bank 阻塞撕裂安全 A/B 提交（`err=0x0`，寿命 `20,000` 次提交），VCP 10 任务 `E8-Val`（head-level, host-streamed features）`AIA 66.71% / Last 45.50%` 冷启动恢复 PASS；
>   - **Stage 2（`spectrogram-to-label` 标量 C99 INT8 `Tiny-DSCNN` + `TinyACL D=192 Q15/Q15` 微基准）**：`86.95 KB` 折叠 INT8 权重 Flash，`30.00 KB` Ping-Pong Arena 直接复用在 `ws->L_packed` 中实现 **`+0 B` 额外 `.bss`**（静态 RAM 仍 `158.50 KB`；`.su` 单函数栈帧 `5,968 B`，优化排入 `R56-C3`），Gate G7b 2 样本对齐误差 `4.47e-08`（`cos_sim = 1.000000`）；端到端推理 `295.9 ms / 22.4±0.3 mJ`（分类头时延 `+0.78 ms ≈ 0.26%`，差值能耗低于测量不确定度 `≤0.6%`，孤立头能耗为 `85.5±1.1 µJ`）；`W5` 48 次前向计算/能耗微基准（2 条测试语谱图×24 + `6×batch(8)` + G7a 合成头 A/B 提交，无片上 CL 准确率）耗时 `17.48 s / 1.27±0.02 J`（TinyACL 占 `200±12 mJ ≈ 16%`）。
> - ⏳ **下一步硬件深化（`Gate R56-C` + `R3-C`）**：VCP 原始语谱图真端到端新词注册与 Zero-20 片上准确率（`R56-C1`）、`INA219` 多轮独立重测与电阻校准（`R56-C2`）、Stage 2 栈帧瘦身至 `<1.5 KB` 与 8 KB 完整水印（`R56-C3`）、F412ZG 板上稠密 `Deep SLDA` 与 `Q7/Q7 (QA-OAS-Cum)` 重试 WCET 实测（`R56-C4` + `R3-C`）。

---

## 核心方法（Fixed-Point Streaming LDA）与核心公式

**TinyACL v3.0** 针对物理片上 SRAM ≤256 KB、零 `malloc`、无原生 FP16 ALU 的裸机 MCU，在冻结 INT8 极小骨干的原生特征维度（$M=D\in\{179,192\}$）上实现三项数值–存储–硬件协同设计（共享协方差 MLE $\hat{\Sigma}_b = \tilde{S}^{(b)}/N$ 与等类先验 $\pi_c=1/K$）：

1. **打包下三角 Chan/Welford 在线 PSD 散度累加器**：仅存下三角 $T_D=D(D+1)/2$ 个 `Q15` 元素 + 按类独立缩放 `Q7/Q15` 原型 $C$，避免教科书单遍二阶矩减法重构在混合定点下的灾难性相消（[`e0c_subtraction_vs_welford_summary.csv`](results_summary/e0c_subtraction_vs_welford_summary.csv): `60/90 → 0/90`），相对稠密 $D\times D$ 布局节省 `31.1–35.8 KB` 状态 SRAM；
2. **累积重量化 Wigner 底噪感知收缩（`QA-OAS-Cum`，零自由参数 $c_q'=1.0$，仅 +4 B 标量 `sum_delta2`）**：
   $$\Delta_{S,t} = \frac{\|S_t\|_{\max}}{2^{b-1}-1}, \qquad \alpha_{\text{eff}} = \alpha_{\text{OAS}}(\hat{\Sigma}_b, N) + c_q'\sqrt{\frac{D}{3}}\,\frac{\sqrt{\sum_{t=1}^{T}\Delta_{S,t}^2}}{N}$$
   全 10 轨达成 **`0 / 1,056`** 经验零初始失败（固件保留 8 步有界重试兜底），横跨 Q15–Q7 免调参自适应；
3. **存储–计算解耦零 `malloc` 纯 C99 静态运行时 + 撕裂安全双扇区 A/B NOR Flash XIP**：硬件 `FP32` FPU 原地打包 Cholesky 与前向激活 Arena 时分复用；分类头权重 `W` 流式写回 NOR Flash 并经 XIP 读取预测（**`0 B` W-RAM**）。

---

## 跨模态主结果速览（Active SSOT：3 随机类序均值，`AIA / Last±std %`，Holm FWER=0.05 核验）

> **统一 Peak SRAM 公式（Actual Code Layout，全方法统一假设 Flash-XIP `W`）**：
> $$\text{Peak SRAM} = B_{\text{state}} + \max(B_{\text{fwd\_arena}},\ B_{\text{solver\_ws}}) + 8\text{ KB (Stack)} + 5\text{ KB (HAL)}$$
> 完整 **Table 1–8**（含 Actual Code vs Packed Lower-Bound 双轨 SRAM、Holm 校正配对检验、Table 4 `Novel-50` 实测终点与 `All-100` 对照、Table 6 诚实归因与 Table 7 `Tiny-DSCNN` 3 种子/任务）见 [`paper_assets/tables/tables_auto.md`](paper_assets/tables/tables_auto.md) 与 [`paper_assets/tables/`](paper_assets/tables/)。注：`Deep SLDA` 主表行采用原论文默认 $\epsilon=10^{-4}$；调优固定 $\epsilon$（无泄漏 Task-0 5 折 `Base-CV`）对照见 Table 6 及 [`r56_slda_base_cv_summary.csv`](results_summary/r56_slda_base_cv_summary.csv)。

| 模态与场景（3 随机类序，head-level on frozen INT8 features） | TinyACL Actual Peak (`Q15Q7 / Q15Q15`) | O-FSCIL† (`56–95 KB`) | Deep SLDA Q15/Q15 (`167–198 KB`, `1e-4`) | FeCAM-Sh. Q15/Q15 (`167–198 KB`) | **TinyACL v3.0 (`Q15Q7 / Q15Q15`)** | Holm 判定（seed-42 配对检验） |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **视觉 `Std B50-Inc50`** (`MV2-Tiny`, Last / **Novel-50**) | `128.2 / 145.6 KB` | `34.22 / 31.00` | `38.94 / 36.38` | `39.60 / 37.12` | `39.92 / 37.53`<br>**`39.96 / 37.57`** | **Novel-50**: 胜 SLDA，与 FeCAM 持平；All-100 持平（省 `31.1 KB`） |
| **视觉 `Std B50-Inc50`** (`Tiny-DSCNN`, Last / **Novel-50**) | `143.8 / 162.5 KB` | `37.85 / 35.76` | `43.45 / 41.86` | `42.72 / 41.11` | **`43.89 / 42.40`**<br>**`43.82 / 42.30`** | **Novel-50 & All-100**: 三者 Holm 持平（省 `35.8 KB`） |
| **视觉 `50%-Ov.`** (`MV2-Tiny`, CIL / Si-Blurry) | `128.2 / 145.6 KB` | `63.52 / 48.73`<br>`53.18 / 48.73` | `64.56 / 50.44`<br>`55.40 / 50.43` | `64.81 / 50.76`<br>`54.72 / 50.76` | `64.56 / 50.74`<br>`55.68 / 50.74` *(Q15Q15)* | 同域三者 Holm 持平（省 `31.1 KB`） |
| **视觉零重叠 `C10→C100`** (`Tiny-DSCNN`, CIL / Si-Blurry) | `143.8 / 162.5 KB` | `31.19 / 20.74`<br>`20.81 / 20.74` | `46.63 / 34.14`<br>`36.63 / 34.16` | `43.31 / 31.11`<br>`32.56 / 31.11` | `48.45 / 35.89` *(Q15Q7)*<br>**`49.24 / 36.75`** *(CIL Q15Q15)*<br>**`39.81 / 36.71`** *(SiB Q15Q15)* | **Holm 显著领先**默认 `1e-4` SLDA & FeCAM（`Base-CV` 追至 `36.62%` 但在 Q7 失败 `30/30`） |
| **音频 KWS 35 词（B15-Pre）** (Speech Commands v2) | `130.8 / 137.4 KB` | `82.38 / 68.77`<br>`72.88 / 63.24` | `86.93 / 76.47`<br>`80.66 / 73.10` | `85.68 / 74.55`<br>`78.90 / 71.03` | **`88.26 / 78.98`** *(Q15Q7)*<br>**`88.41 / 79.09`** *(CIL Q15Q15)*<br>**`83.03 / 76.58`** *(SiB Q15Q7)* | **Holm 显著领先**（`Q15/Q7` 与 `Q15/Q15` 并列最优） |
| **音频 KWS 零重叠（20 未知词）** (官方跨说话人) | `127.8 / 131.6 KB` | `72.03 / 60.44`<br>`64.85 / 58.51` | `81.39 / 72.75`<br>`76.10 / 71.53` | `78.14 / 68.57`<br>`72.50 / 67.18` | **`84.04 / 76.24`** *(Q15Q7)*<br>**`84.46 / 76.62`** *(CIL Q15Q15)*<br>**`79.60 / 75.69`** *(SiB Q15Q15)* | **Holm 显著领先**默认 `1e-4` SLDA & FeCAM（`Base-CV` 追至 `76.62%` 但在 Q7 失败 `12/12`） |

---

## STM32 双平台真机硅验证速览（`NUCLEO-F412ZG` 256 KB + `NUCLEO-H7A3ZI-Q` 对照）

| 实测指标（`K=100`, Release `-O3`, `0 B` 堆, `0 B` W-RAM Flash XIP） | **`F412ZG` `D=179 Q15/Q7`** | **`F412ZG` `D=192 Q15/Q7`** | **`F412ZG` `D=192 Q15/Q15` (+Stage 2)** | **`H7A3` 对照（3 配置）** |
| :--- | :---: | :---: | :---: | :---: |
| **静态 RAM (`data+bss`, F412 含 8 KB 栈) / 裕量** | **`124.15 KB`** (`+131.85 KB`) | **`139.75 KB`** (`+116.25 KB`) | **`158.50 KB`** (`+97.50 KB`, CNN **`+0 B`**) | `120.3 / 135.9 / 154.6 KB` *(未含栈)* |
| **Stage 1 `0xA5` 栈水印 / `batch(48)` 每样时延与能耗** | `888 B` / `2.90 ms` (`205±3 µJ`) | `888 B` / `3.50 ms` (`253±3 µJ`) | `888 B` / `3.32 ms` (`248±4 µJ`) | `864 B` / `0.75–0.86 ms` |
| **`consolidate` / 100 类 Flash-XIP `predict_head`** | `355 ms` (`24.3±0.3 mJ`)<br>**`0.776 ms`** (`81.4±2.1 µJ`) | `392 ms` (`27.4±0.4 mJ`)<br>**`0.830 ms`** (`94.1±1.3 µJ`) | `388 ms` (`26.6±0.4 mJ`)<br>**`0.831 ms`** (`85.5±1.1 µJ`) | `80.6–95.0 ms`<br>**`0.327–0.350 ms`** |
| **阻塞 A/B Flash 提交（`err=0x0`） / 扩展实测** | `1.88 s` (`99.0±2.1 mJ`)<br>VCP `E8-Val`: `66.71/45.50%` | `2.99 s` (`187±4 mJ`)<br>G7a `4.80e-5` | `3.05 s` (`187±4 mJ`)<br>Stage 2 推理 `295.9 ms (22.4±0.3 mJ)`<br>W5 微基准 `17.48 s (1.27±0.02 J)` | `379–453 ms`<br>`E8-Val`: `66.80/46.20%` |

---

## 现行文档导航表（Active SSOT vs 过程档案）

| 类别 | 文档路径 | 说明 |
| :--- | :--- | :--- |
| **★ 现行自动图表真源（Active SSOT）** | [`paper_assets/tables/tables_auto.md`](paper_assets/tables/tables_auto.md) & [`paper_assets/`](paper_assets/) | 由 `results_summary/` 全自动生成的 **Fig. 1–7**、**Table 1–8** 与双轨 SRAM 台账 |
| **★ 现行综合报告（Active SSOT）** | [`docs/phase3_stage_report.md`](docs/phase3_stage_report.md) | 精简现行真源：覆盖 Fixed-Point Streaming LDA 理论、Gate R56-A/B 实证数据与 Fig.1–7 / Table 1–8 总览 |
| **★ 现行主目标板报告（Active SSOT）** | [`docs/board_f412_results.md`](docs/board_f412_results.md) & [`docs/logs/ERRATA.md`](docs/logs/ERRATA.md) | `NUCLEO-F412ZG` + `INA219` Stage 1 & 2 硅验证报告、误差预算与独立原始日志勘误 |
| **★ 跨核对照板报告（Active SSOT）** | [`docs/board_h7a3_results.md`](docs/board_h7a3_results.md) | `NUCLEO-H7A3ZI-Q` 三配置硅验证与 `E8-Val` |
| **★ 论文骨架、实验矩阵与复现手册** | [`paper_skeleton.md`](paper_skeleton.md) ｜ [`experiment_matrix.md`](experiment_matrix.md) ｜ [`docs/verification_runbook.md`](docs/verification_runbook.md) | 全部同步至 Gate R56-A/B 现行口径 |
| **评审台账与文献底稿（Audit Trail）** | [`docs/review_audit_ledger.md`](docs/review_audit_ledger.md) ｜ [`docs/review_response_round5_6_20261220.md`](docs/review_response_round5_6_20261220.md) ｜ [`docs/rectification_plan_round5_6_20261220.md`](docs/rectification_plan_round5_6_20261220.md) ｜ [`docs/literature_review_2023_2026_key_works.md`](docs/literature_review_2023_2026_key_works.md) | 六轮评审全闭环台账、Round 5/6 联合回复与整改计划、2023–2026 关键文献综述（26 篇） |

---

## 快速离线复现指南（完整 6 步见 [`docs/verification_runbook.md`](docs/verification_runbook.md)）

```bash
# 1. 纯 C99 宿主机双编译器回归（GCC + Clang, 0 warnings）
make -C firmware/tinyacl_mcu test_all
python scripts/run_host_gate_all.py

# 2. 复现 Gate R56-B 理论/归因/单调性套件与 E0c/INA219 误差预算（确定性 CPU IEEE-754）
python scripts/run_r56_gate_b_suite.py
python scripts/run_r56_export_e0c_and_ina_budget.py

# 3. 一键重生成全部论文图表（Fig. 1–7）与 LaTeX 表格（Table 1–8）
python scripts/generate_paper_assets.py
```
