# TinyACL v3.0 — Quantization-Aware Fixed-Point Streaming LDA Under 256 KB SRAM

**Bare-Metal Fixed-Point Streaming Second-Order Analytic Continual Learning on Sub-256 KB Microcontrollers**

> **项目当前状态（2026-12-21，`Gate R56-A/B/C` + `Gate R3-C` 理论、双编译器 C99 引擎与 `NUCLEO-F412ZG + INA219` 真板硅验证全部闭环，100% 以 `results_summary/`、`docs/phase3_stage_report.md`、`docs/board_f412_results.md` 与 `scripts/generate_paper_assets.py` 为唯一事实真源）**：
> - ✅ **Gate R56-B（A8 误差分解、累积经验缩放模型 `QA-OAS-Cum`、$\sqrt{D}$ 缩放、诚实归因与单环境确定性单调性全闭环）**：
>   - **A8 全 1,056 步谱分解**（[`r56_a8_spectral_audit.csv`](results_summary/r56_a8_spectral_audit.csv)）：单次量化误差吻合 Wigner 半圆律（中位比 `0.984–0.987×`）；证实此前需 $c_q\approx 1.5\text{–}2.0$ 的主因是**顺序 $T$ 步重量化方差累积** $\sqrt{\sum_{t=1}^{T}\Delta_{S,t}^2}$ 而非 Tracy–Widom。在线追踪标量 `sum_delta2`（**仅 +4 B**）构成累积重量化经验缩放模型 **`QA-OAS-Cum`（保守固定 $c_q'=1.0$，非严格上界：1,056 步中位比 `0.985–1.006×`、全量 `0.94–6.55×`、$T=500$ `3.8–4.2×`、跨模态 `a2v 0/960` vs `v2a 5/96 @ 0.75`）**：全 10 轨达成 **`0 / 1,056`** 经验初始失败（10/10 LOTO 全选 `1.0`），在流式微批压测 $T\in\{100, 500\}$ 下持续 PASS（旧单步 $c_q=2.0$ 已失效，[`r56_a8_microbatch_audit.csv`](results_summary/r56_a8_microbatch_audit.csv)），受控合成 $\sqrt{D}$ 缩放（$D\in\{64..384\}$）拟合斜率 **`0.49–0.52`**（$R^2\ge 0.997$，[`r56_dim_scaling_audit.csv`](results_summary/r56_dim_scaling_audit.csv)）；固件保留 8 步有界重试回退兜底。
>   - **诚实归因（9 点扫描 + 无泄漏 `Base-CV Deep SLDA`）**（[`r56_slda_base_cv_summary.csv`](results_summary/r56_slda_base_cv_summary.csv)、[`r56_fixed_shrink_extended_summary.csv`](results_summary/r56_fixed_shrink_extended_summary.csv)）：在 Q15 上调小固定 $\epsilon$（Task-0 5 折 CV）可收回相对默认 `1e-4` 的大部分精度差距，但将 Q15 调优 $\epsilon$ 移至 Q7 失败 `12/30` MV2、`30/30` DSCNN、`12/12` KWS，而 Q7 安全固定值 `3e-4` 在 Q15 掉点 `0.56–5.80 pp`。`QA-OAS-Cum` 实现**跨数据集/跨位宽免调参**，并在 Q7 (simulation) KWS 达 `71.30%`（超过 `3e-4` oracle `+0.50 pp`）。
>   - **双架构多骨干种子稳健性（Table 7，`E-1` + `R3-D1`）**：覆盖 **15 个独立骨干**（9 `Tiny-DSCNN` + 6 `MV2-Tiny`，[`r56_e1_mv2_multiseed_summary.csv`](results_summary/r56_e1_mv2_multiseed_summary.csv)）；全 12 组场景×协议上 `Q15/Q15` 均 `3/3` 种子领先默认 `1e-4` SLDA（合计 **`0/1,242`** 次初始失败），且 `MV2-Tiny` 3 种子复现 `Base-CV` 跨阶段分布偏移退化（`50%-Ov. CIL -1.15 pp`, `Std B50 -4.60 pp`）。
>   - **单环境 CPU IEEE-754 确定性重跑**（[`r56_deterministic_ablation_cond.csv`](results_summary/r56_deterministic_ablation_cond.csv)）：全 10 轨 × 4 位宽严格满足单调性（**0 例违背**），同步公开条件数 $\kappa_{\text{p50/p95/max}}$ 与谱余量分布。
> - ✅ **Gate A + R3-C（双编译器离线 C99 引擎，GCC 16.2 & Clang 23.1 0 warnings PASS）**：4 份独立累积 Golden（含 **`d192_q7q7`**）+ 编译期 `#error` 防错断言；**8 目标 × 双编译器 + 3 负例全 PASS**（[`host_gate_g4_all_raw.log`](docs/logs/host_gate_g4_all_raw.log)）。
> - ✅ **跨核对照板 `NUCLEO-H7A3ZI-Q` @ 280 MHz 三配置硅验证 PASS**（[`docs/board_h7a3_results.md`](docs/board_h7a3_results.md)）：`120.26 / 135.85 / 154.60 KB` 静态 RAM（`0 B` W-RAM Bank-2 Flash XIP、`864 B` 栈水印）、XIP `0.327–0.350 ms`、`E8-Val`（head-level）`AIA 66.80% / Last 46.20%`（PyTorch 差 `0.014 / 0.000 pp`）。
> - ✅ **主目标板 `ST NUCLEO-F412ZG` @ 100 MHz（物理 256 KB 连续 SRAM1）+ 外部 `H7A3/INA219` 全套硅验证闭环（`Gate R3-C` + `Gate R56-C1~C4`，详见 [`docs/board_f412_results.md`](docs/board_f412_results.md)）**：
>   - **真板 `Q7/Q7 (<128 KB SRAM)` 单扇区 + 200 微批实测最大时延（`Gate R3-C`）**：静态 RAM **`121.65 KB < 128 KB`**（SRAM 级满足；全镜像 Flash `758.56 KB > 512 KB`），单 128 KB 扇区阻塞提交 **`1.83 s / 95.9±2.1 mJ`**（较双扇区省能 47%、提速 40%）；同板 200 微批 KWS Zero-20 实测 **`QA-OAS-Cum` `0/20` 重试（本流最大 `281.8 ms`, `AIA 68.62%`）** vs **`OAS-only` `20/20`（`87` 重试，最大 `341.5 ms`、同类别数最高 `+53.5%`）**；
>   - **真片上低数据端到端 KWS 注册 & Zero-20 准确率（`Gate R56-C1` 路线 B，零测试泄漏）**：低数据单轮部署演示（`32–48` 语段/词；与全量主表 `76.62%` 协议不同），原始 `32×32×3` `int8` 语谱图直通片上 `Tiny-DSCNN INT8 + TinyACL Q15/Q15 QA-OAS-Cum + Flash-XIP`，Base-15（`96.00%→95.00%`）依次注册 `yes/stop/left` 3 未见新词（`17.16–17.34 s`），冷启动恢复后 `N=1,050` 分层测试子集达 **`90.86%`**（3 新词均值 **`85.33%`**，**`1,050/1,050 = 100.00%` 匹配同协议 PyTorch**）；全 4 任务 KWS Zero-20（`N=1,000`）达 **`66.10%`**（`AIA 67.19%`，`997/1,000` 匹配同协议 PyTorch，`0` 重试）；
>   - **$n=3$ 独立冷复位重复能耗、全 8 KB 栈审计与板上稠密 `Deep SLDA` 对照（`Gate R56-C2/C3/C4`）**：跨独立冷复位能耗轮间 CV 仅 **`0.07–0.50%`**（[`r56_f412_ina219_repeat_summary.csv`](results_summary/r56_f412_ina219_repeat_summary.csv)）；`build_d192_q15` 全部应用函数 `.su` 帧 `≤1,736 B`，全 8 KB 栈 `0xA5` 实测峰值 **`2,328–2,384 B / 8,192 B`**（裕量 `>5.8 KB`，`+0 B .bss`）；板上全稠密 `Deep SLDA` 链接器直接 **OOM `+10,064 B`**，借用打包工作区的混合稠密占 `194.20 KB`（`+35.7–72.6 KB`，固定 $\epsilon$ 无 OAS 遍历）。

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

| 实测指标（`K=100`, Release `-O3`, `0 B` 堆, `0 B` W-RAM Flash XIP） | **`F412ZG` `D=179 Q15/Q7`** | **`F412ZG` `D=192 Q15/Q15` (+Stage 2, $n=3$)** | **`F412ZG` `D=192 Q7/Q7` (`<128 KB`, R3-C)** | **`F412ZG` 稠密 `Deep SLDA` (R56-C4)** |
| :--- | :---: | :---: | :---: | :---: |
| **静态 RAM (`data+bss`, 含 8 KB 栈) / 裕量** | **`124.15 KB`** (`+131.85 KB`) | **`158.50 KB`** (`+97.50 KB`, CNN **`+0 B`**) | **`121.65 KB` (`<128 KB` PASS)** | `194.20 KB` *(全稠密 $L$: **OOM `+10 KB`**)* |
| **全 8 KB 栈实测峰值 / `batch(48)` 每样时延与能耗** | `888 B` *(S1)* / `2.90 ms` (`205±3 µJ`) | **`2,384 B`** / `3.45 ms` (`251±4 µJ`) | **`2,336 B`** / `3.32 ms` (`249±3 µJ`) | — / `3.22 ms` (`222±3 µJ`) |
| **`consolidate` / 100 类 Flash-XIP `predict_head`** | `355 ms` (`24.3±0.3 mJ`)<br>**`0.776 ms`** (`81.4±2.1 µJ`) | `408 ms` (`28.0±0.4 mJ`)<br>**`0.831 ms`** (`96.5±1.3 µJ`) | `360 ms` (`24.3±0.3 mJ`)<br>**`0.757 ms`** (`82.2±1.1 µJ`) | `345 ms` (`23.9±0.3 mJ`)<br>同 Flash-XIP 头 |
| **阻塞 A/B Flash 提交 / 关键硅实测里程碑** | `1.88 s` (`99.0±2.1 mJ`)<br>VCP `E8-Val`: `66.71/45.50%` | `3.04 s` (`182±4 mJ`)<br>**低数据 KWS 3 新词 `90.86%` (`N=1,050`)**<br>**Zero-20 `66.10%` (`N=1,000`)** | **`1.83 s` (`95.9±2.1 mJ`, -47%)**<br>**200 微批 `0/20` 重试 (最大 `281.8 ms`)**<br>vs `OAS-only 20/20 (341.5 ms)` | 省 `35.7–72.6 KB` SRAM<br>vs 6–15% 巩固差 *(无 OAS)* |

---

## 现行文档导航表（Active SSOT vs 过程档案）

| 类别 | 文档路径 | 说明 |
| :--- | :--- | :--- |
| **★ 现行自动图表与核验引文（Active SSOT）** | [`paper_assets/tables/tables_auto.md`](paper_assets/tables/tables_auto.md) ｜ [`paper_assets/references_r56_verified.bib`](paper_assets/references_r56_verified.bib) | 由 `results_summary/` 全自动生成的 **Fig. 1–7**、**Table 1–8** 与全网核验的 22 条 BibTeX（12 篇最小核心 + 10 篇同伴/基石） |
| **★ 第四阶段终版总报告（Phase P4 SSOT）** | [`docs/phase4_stage_report.md`](docs/phase4_stage_report.md) | 第四阶段全闭环验收：`E-1` MV2 3 种子程序化审计、`Gate R56-A/B/C` + `R3-C` 总闭环与投前清单 |
| **★ 现行综合报告（Active SSOT）** | [`docs/phase3_stage_report.md`](docs/phase3_stage_report.md) | 精简现行真源：覆盖 Fixed-Point Streaming LDA 理论、Gate R56-A/B 实证数据与 Fig.1–7 / Table 1–8 总览 |
| **★ 现行主目标板报告（Active SSOT）** | [`docs/board_f412_results.md`](docs/board_f412_results.md) & [`docs/logs/ERRATA.md`](docs/logs/ERRATA.md) | `NUCLEO-F412ZG` + `INA219` Stage 1 & 2 硅验证报告、误差预算与独立原始日志勘误 |
| **★ 跨核对照板报告（Active SSOT）** | [`docs/board_h7a3_results.md`](docs/board_h7a3_results.md) | `NUCLEO-H7A3ZI-Q` 三配置硅验证与 `E8-Val` |
| **★ 论文骨架、实验矩阵与复现手册** | [`paper_skeleton.md`](paper_skeleton.md) ｜ [`experiment_matrix.md`](experiment_matrix.md) ｜ [`docs/verification_runbook.md`](docs/verification_runbook.md) | 全部同步至 Gate R56-A/B 现行口径 |
| **评审台账、文献与历史归档（Audit Trail）** | [`docs/review_audit_ledger.md`](docs/review_audit_ledger.md) ｜ [`docs/literature_review_2023_2026_key_works.md`](docs/literature_review_2023_2026_key_works.md) ｜ [`docs/archive/README.md`](docs/archive/README.md) | 六轮评审全闭环台账、2023–2026 关键文献综述（含 Gate R56-D3 核验台账）及 Round 1–4 历史归档 |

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
