# TinyACL 贡献点定位与“打动评委”策略分析

> **初稿日期**：2026-12-16 ｜ **更新日期**：2026-12-21（同步 **Gate R56-A/B** 实证突破：原 §3.1 缺失的 A8 理论–实测图、累积重量化 Wigner 界与 $\sqrt{D}$ 缩放已全部完成闭环，记号与掉电表述已收紧）  
> **现行依据**：[`docs/phase3_stage_report.md`](phase3_stage_report.md)、[`paper_skeleton.md`](../paper_skeleton.md)、[`docs/review_response_round5_6_20261220.md`](review_response_round5_6_20261220.md)、[`paper_assets/tables/tables_auto.md`](../paper_assets/tables/tables_auto.md)  
> **核心结论**：本工作最能打动评委的，不是单点精度刷榜，而是**双核心并重**：**(1) 一条经 1,056 步分解、微批压测与 $\sqrt{D}$ 缩放严格验证的零自由参数累积量化底噪规律（`QA-OAS-Cum`，仅 +4 B）**，配合 **(2) 一套在 ≤256 KB 物理 MCU（`STM32F412ZG`）与跨核对照板上逐位对齐、撕裂安全可恢复的纯 C99 裸机流式 LDA 系统**。

---

## 1. 贡献点在评委眼里的真实分量（2026-12-21 实证更新）

| 贡献 | 评委视角与当前实证进度 | 说服力 |
| :--- | :--- | :---: |
| **C2：累积重量化 Wigner 底噪收缩（`QA-OAS-Cum`，+4 B 标量）** | $\alpha_{\text{quant}}^{\text{cum}} = c_q'\sqrt{\frac{D}{3}}\frac{\sqrt{\sum_{t=1}^{T}\Delta_{S,t}^2}}{N}$（其中 $\Delta_{S,t} = \|S_t\|_{\max}/(2^{b-1}-1)$）。✅ **Gate R56-B 已彻底闭环**：① 单步误差比 `0.984–0.987×` 精确贴合 Wigner 边，纠正了原 Tracy–Widom 解释；② 零自由参数 $c_q'=1.0$ 达成全 10 轨 **`0 / 1,056`** 经验零初始失败（10/10 LOTO 全选 `1.0`）；③ $T\in\{100, 500\}$ 微批流式压测全程 PASS（旧单步 $c_q=2.0$ 崩溃）；④ 受控合成 $\sqrt{D}$ 缩放斜率 `0.49–0.52`（$R^2\ge 0.997$）；⏳ 待合入 C99 固件并补 `Q7/Q7` 板上 WCET（`R3-C`） | **极高（理论已闭环，合入固件即满分）** |
| **C3：双平台裸机硅验证系统（`F412ZG` 256 KB + `H7A3` 对照）** | GCC/Clang 双编译器零警告、`124.2–158.5 KB` 含栈静态 RAM、`+0 B` 额外 `.bss` 承载 `30.00 KB` INT8 `Tiny-DSCNN` Arena、撕裂安全（tear-safe）A/B Flash XIP 零 W-RAM、`INA219` 误差预算 `1.30–2.59%`；⏳ `Gate R56-C` 将补齐 VCP 原始语谱图真端到端新词注册准确率、$n=5$ 重复能耗、Stage 2 栈瘦身与板上稠密 `Deep SLDA` 对照 | **极高（完成 `R56-C` 后无硬伤）** |
| **免调参跨位宽精度归因（支撑证据，非独立算法刷榜）** | ✅ `R56-B1` 诚实证明：在 Q15 上调小固定 $\epsilon$（无泄漏 Task-0 5 折 `Base-CV`）可追平相对默认 `1e-4` 的大部分精度差距，但将 Q15 调优 $\epsilon$ 换至 Q7 会大面积失败（`54/72`），而 Q7 安全固定值 `3e-4` 在 Q15 掉点 `0.56–5.80 pp`；`QA-OAS-Cum` 零调参自动跨位宽匹配最优量级 | **高（科学诚实，抗审稿人反杀）** |
| **打包下三角 Chan/Welford PSD + E0 线性 RP 边界（辅助 C1）** | Chan/Welford 与打包下三角属经典技术，E0c 减法相消（`60/90 → 0/90`）降格为教科书单遍充分统计量设计空间反例（诚实承认 `Deep SLDA` 原文已用 Welford）；打包省下的 `31.1–35.8 KB` SRAM 用来升级无损 `Q15` 原型 | **中（作为设计空间边界与扎实系统工程）** |

---

## 2. 评委最可能的质疑与现行硬数据回应

> **质疑 1**：“把 Deep SLDA 量化一下、调小 $\epsilon$ 不就行了？Dense Q15/Q7 也能装进 256 KB。”

**现行无懈可击回应（全部由 `R56-B` 硬数据支撑）**：
1. **绝不宣称“256 KB 只有我们装得下”**，正面承认稠密 `Q15/Q7` (`159–180 KB`) 与 `Q15/Q15` (`167–198 KB`) 同样可装入 256 KB；打包的价值是省出 `31.1–35.8 KB` SRAM 并将 `Q15/Q15` 压到比稠密 `Q15/Q7` 更低；
2. **正面直击固定 $\epsilon$ 的致命短板**：`R56-B1` 9 点扫描 + 无泄漏 `Base-CV` 实证不存在跨位宽通用的固定 $\epsilon$——Q15 调优值部署至 Q7 失败 `54/72`（即使 Q7 原生 Base-CV 在 MV2 上仍因后续任务尺度漂移失败 `2/30`），而 Q7 安全值 `3e-4` 在 Q15 掉点 `0.56–5.80 pp`；
3. **直击高频流式微批场景**：`R56-B2` 压测证明当微批重量化次数增至 $T=100, 500$ 时，固定收缩甚至单步 Wigner 界 $c_q=2.0$ 均会崩溃，唯有追踪 $\sum \Delta_{S,t}^2$（+4 B）的 `QA-OAS-Cum (c_q'=1.0)` 保持经验零初始失败；
4. **落地硬件价值**：合入 `TINYACL_COV_BITS=7`（`R3-C`）后，在 `F412ZG` 上直接给出 `TinyACL Q7/Q7`（状态减半至 38 KB）确定性零重试时延 vs `Deep SLDA Q7/Q7` 真实重试 WCET 分布。

---

## 3. 原定三项缺口的闭环进度（2026-12-21）

- ✅ **3.1 理论与实测对照图 + $\sqrt{D}$ 缩放**：已作为 **Fig. 7**（[`fig7_wigner_theory_vs_empirical.png`](../paper_assets/figures/fig7_wigner_theory_vs_empirical.png)）与 [`r56_a8_spectral_audit.csv`](../results_summary/r56_a8_spectral_audit.csv)、[`r56_a8_microbatch_audit.csv`](../results_summary/r56_a8_microbatch_audit.csv)、[`r56_dim_scaling_audit.csv`](../results_summary/r56_dim_scaling_audit.csv) 完整闭环，且推出了远比“Tracy–Widom 补偿”更深刻的**累积重量化界 `QA-OAS-Cum`（$c_q'=1.0$ 零自由参数）**。
- ✅ **3.2 2023–2026 相关文献系统检索**：已完成 26 篇逐篇核验底稿 [`docs/literature_review_2023_2026_key_works.md`](literature_review_2023_2026_key_works.md)（精准处理 `CORE-ACL`、`LoRanPAC`、`Zhang & Lyashev 2024`、`Scott & Tûma 2024`、`O-FSCIL`、`FeCAM`）。
- 🟡 **3.3 真实音频新词注册端到端闭环与 `Q7/Q7` 上硅**：Stage 2 微基准已测得 `spectrogram-to-label` 推理 `295.9 ms / 22.4±0.3 mJ` 与 48× 微基准 `17.48 s / 1.27±0.02 J`；接下来通过 **`Gate R56-C1~C4 + R3-C`** 补齐真实 Base-15 + ≥3 新词（48 真实训练样/词）片上注册准确率、$n=5$ 重复 `INA219` 校准、Stage 2 栈瘦身（`<1.5 KB`）以及板上稠密 `Deep SLDA` 与 `Q7/Q7` WCET 对照，彻底锁死双核心贡献。

---

## 4. 一句话核心命题（现行定稿版）

> *在 128–256 KB 裸机 MCU 上实现免调参的定点流式 LDA，关键在于追踪顺序多步重量化累积的随机矩阵底噪：本文推出仅增 `+4 B` 的零参数累积 Wigner 收缩 `QA-OAS-Cum`，在跨模态 1,056 步求解与高频流式微批下实现经验零初始失败，并落地于零 `malloc`、零 W-RAM、撕裂安全（tear-safe）可恢复的纯 C99 双平台硅验证运行时。*
