# TinyACL 实验验证矩阵（Experiment Matrix — Gate R56-A/B 闭环与 R56-C 硬件深化版）

> **更新日期**：2026-12-21（100% 对齐 `results_summary/`、[`paper_assets/tables/tables_auto.md`](paper_assets/tables/tables_auto.md)、[`docs/phase3_stage_report.md`](docs/phase3_stage_report.md) 与 [`docs/board_f412_results.md`](docs/board_f412_results.md) 唯一事实真源）  
> **状态总览**：
> - **Phase 0–2 & Round 1–4（E0–E4 全算法基线 / 112 组 Holm 校正 / `Tiny-DSCNN` 3 骨干种子 / Host G4 双编译器 / `H7A3` 3 配置）**：✅ **100% 完成**
> - **Phase P3 Stage 1 & Stage 2 微基准（主目标 `NUCLEO-F412ZG` 256 KB SRAM1 + `INA219`）**：✅ **已完成**（Stage 1 3 配置 + VCP `E8-Val` + Stage 2 标量 C99 `spectrogram-to-label` 微基准）
> - **Gate R56-A/B + E-1/E-2/E-3（A8 1,056 步误差分解 + `QA-OAS-Cum` 累积经验模型 [+4 B] + $T=500$ 微批压测 + $\sqrt{D}$ 缩放 + 9 点扫描与全 14 组 `Base-CV` + 小样本 $N\sim D$ 双分离 + 15 独立骨干多训练种子 + 单环境确定性单调性 + Table 1–8 Round 7 同步）**：✅ **全部完成**
> - **Gate R56-C1~C4 + R3-C（`NUCLEO-F412ZG + H7A3/INA219` 完整硅验证闭环）**：✅ **全部完成**（`Q7/Q7 <128 KB SRAM` 单扇区 `95.9 mJ` & 200 微批 `0/20 vs 20/20` 本流最大 `281.8 vs 341.5 ms`、路线 B 低数据单轮真片上 KWS 3 新词注册 `90.86%` & Zero-20 `66.10%`、$n=3$ 冷复位重复 INA219 CV `0.07–0.50%`、全 8 KB 栈 `2,328–2,384 B`、板上稠密 `Deep SLDA` OOM `+10,064 B` 与 `194.20 KB` [无 OAS] 对照）

---

## 1. 硬件平台分工与双轨 SRAM 核算口径

> **双轨透明 SRAM 核算**：
> `Peak SRAM = Persistent_State + max(Forward_Arena, FP32_Cholesky_Workspace) + Stack (8 KB) + HAL (5 KB)`（全方法统一假设 Flash-XIP `W`、`0 B` W-RAM）。主表与 Fig. 2/3 报告 **Actual Code Layout**，[`tables_auto.md`](paper_assets/tables/tables_auto.md) 同步列出 **Packed Lower-Bound**。

| 角色 | 硬件规格 | 核心职责 | 关键约束与状态 |
| :--- | :--- | :--- | :--- |
| **本地 / Colab GPU 端** | 本地 MX450 / Colab T4 | E0–E4 预训练、多骨干种子（`Tiny-DSCNN` 已完成，`MV2-Tiny` 见 `run_r56_e1_mv2_multiseed.py`）、确定性 CPU 理论/归因套件 | 线性代数强制 CPU IEEE-754（关闭 TF32），全量结果落盘 `results_summary/` |
| **跨核对照 MCU（已实测 3 配置）** | **ST NUCLEO-H7A3ZI-Q**（Cortex-M7 @ 280 MHz, 1.4 MB SRAM, 2 MB 双 Bank Flash） | ✅ 三配置真 Bank-2 Flash XIP、`864 B` 栈水印、`E8-Val`（head-level, `66.80/46.20%`）+ 兼任 `INA219` 精密采样读表端 | 强制保留 `PWR_DIRECT_SMPS_SUPPLY`；MPU Region 1 覆盖 Bank 2 Non-Cacheable |
| **主目标 MCU（Stage 1–2 + `R56-C` + `R3-C` 全部实测闭环）** | **ST NUCLEO-F412ZG**（`STM32F412ZGT6`, Cortex-M4F @ 100 MHz, **256 KB 连续 SRAM1**, 1 MB 单 Bank Flash [ST DS11139 / RM0402]） | ✅ Stage 1–2 四配置（含 `Q7/Q7 121.65 KB < 128 KB SRAM` 与 `Q15/Q15 158.50 KB`，含 8 KB 栈，`+0 B` Arena 复用）+ `R56-C1` 路线 B 真片上低数据 KWS 注册 & Zero-20 + `R56-C2` 3× 冷复位 INA219 + `R56-C3` 全 8 KB 栈实测 + `R56-C4` 板上稠密 `Deep SLDA` / OOM 证伪 + `R3-C` 200 微批 Q7 本流最大时延实测 | 单 Bank 擦写期间 CPU 阻塞（blocking commit）；寿命 `20,000` 次 A/B 提交；全功能镜像 App Flash `502.56 KB` + A/B `256 KB` = `758.56 KB`（不适配未裁剪 512 KB Flash 的 F411RE），片上 KWS 走 VCP 流式原始语谱图 |
| **功耗测量模块（已测单次误差预算；待 `R56-C2` 重复）** | **INA219**（`0.1 Ω` 分流电阻，断开 ST-Link 串接 `IDD` 跳线，ALL LEDs OFF） | DWT 校钟能量估算 $E = P_{\text{mean}}\cdot t_{\text{DWT}}$，同步报总能耗与扣 WFI 动态能耗 + 95% 组合不确定度（`1.30–2.59%`） | `W3−W2` 低于测量分辨率（`≤0.6%`），头能耗引用 Stage 1 孤立 `85.5±1.1 µJ`；`R56-C2` 补 $n=5$ 独立重复与电阻单点校准 |

---

## 2. 算法、理论与归因矩阵（E0–E4 + Gate R56-B）

| 实验 ID | 脚本与数据真源 | 覆盖范围 | 状态 | 核心实测结论（Active SSOT） |
| :---: | :--- | :--- | :---: | :--- |
| **E1 / E0 / E0c** | `run_e1_pretrain.py`、`run_e0_kill_gate.py`、`run_r56_export_e0c_and_ina_budget.py`<br>`e1_verified_final_ckpt.json`、`e0_verdict.json`、`e0c_subtraction_vs_welford_summary.csv` | 5 组骨干同权重 PTQ；固定线性 RP 门控（108 runs）；单遍减法重构 vs Chan/Welford（10 轨） | ✅ | INT8 PTQ 变化 `-0.13 ~ +0.10 pp`；`<256 KB` 线性 RP 劣于 $M=D$ `-1.80 pp`（`A1` $\kappa=4.48\times 10^{16}$）；E0c 减法反例失败 `60/90` vs Welford `0/90` |
| **E2 主基准 & Table 4/7** | `run_p1_rectification.py`、`run_r3_rectification.py`、`run_r3_multiseed_backbone.py`、`run_r56_gate_b_suite.py`<br>`table1/2/4/5/7`、`r3_paired_significance.csv`、`r56_std_b50_last_paired_significance.csv` | 视觉 2×2、标准 `B50-Inc50`、音频 KWS（3 类序 + Holm 校正）+ `Tiny-DSCNN` 3 种子/任务（9 独立骨干） | ✅ | 零重叠视觉（4/4）与音频（4/4）Holm 显著优于默认 `1e-4` SLDA & FeCAM；同域 `50%-Ov.` 与 `Std B50` All-100 Holm 持平（省 `31.1–35.8 KB`）；Table 4 严格仅加粗实测 `Novel-50` 终点；`Tiny-DSCNN` 每场景 `3/3` 种子领先（`0/477` 失败） |
| **R56-B1（诚实归因）** | `run_r56_gate_b_suite.py`<br>`r56_fixed_shrink_extended_summary.csv`、`r56_slda_base_cv_summary.csv`、`r56_alpha_magnitude_audit.csv`、`fig5/6`、`table6` | 9 点固定收缩（$10^{-6}\text{–}3\times 10^{-2}$）+ 无泄漏 Task-0 5 折 `Base-CV Deep SLDA` + 实际 $\alpha$ 量级审计 | ✅ | Q15 `Base-CV` 可追平默认 `1e-4` 大部分差距，但部署至 Q7 失败 `54/72`（MV2 `12/30`、DSCNN `30/30`、KWS `12/12`）；Q7 安全值 `3e-4` 在 Q15 掉点 `0.56–5.80 pp`；`QA-OAS-Cum` 免调参自动追踪最优量级 |
| **R56-B2/B3/B4（A8 模型闭环）** | `run_r56_gate_b_suite.py`<br>`r56_a8_spectral_audit.csv`、`r56_a8_microbatch_audit.csv`、`r56_dim_scaling_audit.csv`、`r56_cq_fine_cv.csv`、`r56_deterministic_ablation_cond.csv`、`fig4/7`、`table3` | 1,056 步四路误差分解 + 累积经验缩放模型 `QA-OAS-Cum`（+4 B）+ $T\in\{10,100,500\}$ 微批压测 + $D\in\{64..384\}$ 缩放 + 细网格 CV + 单环境 CPU 确定性单调性 | ✅ | 单步中位比 `0.984–0.987×`；多步中位比 `1.48–1.86×`；**`QA-OAS-Cum (c_q'=1.0)` 中位比 `0.985–1.006×`（全量 `0.94–6.55×`, $T=500$ `3.8–4.2×`, `v2a 5/96 @ 0.75`）、`0/1,056` 失败、$T=500$ 全 PASS、Q7 KWS `71.30%`**；$\sqrt{D}$ 斜率 `0.49–0.52`（$R^2\ge 0.997$）；单环境 `0` 例单调性违背 |
| **E-2 / E-3（小样本双分离 & 全 14 组 Base-CV）** | `run_r56_e2_e3_supplements.py`<br>`r56_e2_small_n_oas_ablation.csv`、`r56_e3_full_base_cv_summary.csv` | **E-2**：$N\sim D$ 单任务 & 增量小样本流（5 seeds × 4 精度）；**E-3**：全部 14 组主基准无泄漏 `Base-CV` × 3 类序 × 3 档精度 | ✅ **已完成** | **E-2**：$N\approx D$ Q15 下去 OAS 掉点 **`-17.52 ~ -21.76 pp`**（FP32 `-33.02 pp`），去 Wigner 在 Q7 失败 `15/20–40/50`，`QA-OAS-Cum` 全 `0` 失败；**E-3**：`Base-CV` 在 `Std B50` & `KWS 35w SiB` 因分布偏移反跌 **`-1.98 ~ -4.64 pp`** 且 Q15→Q7 大面积崩溃，`QA-OAS-Cum` 全 14 组 `0` 失败 |
| **E-1（Colab `MV2-Tiny` 3 骨干种子）** | `run_r56_e1_mv2_multiseed.py`<br>`r56_e1_mv2_multiseed_summary.csv`、`r56_e1_mv2_multiseed_raw.csv` | `MobileNetV2-Tiny` 3 独立训练种子（42/101/202）× 5 场景（6 骨干，合 `Tiny-DSCNN` 共 15 独立骨干） | ✅ **已完成** | `QA-OAS-Cum Q15/Q15` 在 5/5 场景均 `3/3` 领先默认 `1e-4` SLDA（`0/765` 失败）；`Base-CV` 在 `50%-Ov. CIL` (`-1.15 pp`) 与 `Std B50` (`-4.60 pp`) 复现分布偏移退化 |

---

## 3. 纯 C99 引擎与 STM32 双平台硅验证矩阵（Host / H7A3 / F412ZG）

| 实验 ID | 对应代码与日志 | 实测内容与验收标准 | 状态 |
| :---: | :--- | :--- | :---: |
| **Host Gate G4** | `firmware/tinyacl_mcu/`、`docs/logs/host_gate_g4_all_raw.log` | GCC 16.2 & Clang 23.1 双编译器 5 目标 + 2 负例 + 严格 NOR 撕裂写仿真 | ✅ **PASS（0 warnings）** |
| **H7A3 跨核对照（3 配置）** | `firmware/stm32h7a3_tinyacl/`、`docs/board_h7a3_results.md` | 280 MHz 三配置真 Bank-2 Flash XIP、`864 B` 栈水印、`E8-Val` `66.80/46.20%` 冷启动 PASS | ✅ **全部 PASS** |
| **F412ZG Stage 1 & Stage 2 微基准** | `firmware/stm32f412_tinyacl/`、`docs/board_f412_results.md`、`r56_ina219_uncertainty_budget.csv`、`table8` | 100 MHz 物理 256 KB SRAM1：三配置 `124.2–158.5 KB`（含 8 KB 栈）、VCP `E8-Val`（head-level）`66.71/45.50%`、Stage 2 `Tiny-DSCNN INT8` (`+0 B` `.bss`, G7b `4.47e-08`, `cos=1.000000`) 推理 `295.9 ms / 22.4±0.3 mJ`、W5 48× 微基准 `17.48 s / 1.27±0.02 J`（±U95 `1.30–2.59%`） | ✅ **微基准 PASS** |
| **Gate R56-C1~C4 + R3-C（硬件总闭环）** | `tinyacl_v3.{h,c}` + `firmware/stm32f412_tinyacl/` + `docs/board_f412_results.md` + `r56_f412_*.csv` | 固件合入 `QA-OAS-Cum (+4 B)` & `Q7/Q7`；真片上 KWS 注册 & Zero-20；$n=3$ 重复 INA219；全 8 KB 栈瘦身；板上稠密 `Deep SLDA` OOM & 对照 | ✅ **全部 PASS** |
