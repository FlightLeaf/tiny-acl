# TinyACL 论文逻辑骨架（Paper Skeleton — v3.0 整改同步版）

> **更新日期**：2026-12-15（同步自 [rectification_plan_20261215.md](docs/rectification_plan_20261215.md) 与 `paper_assets/tables/tables_auto.md` 单一真源）  
> **主选标题**：*Quantization-Aware Streaming Second-Order Analytic Continual Learning on Sub-256 KB Bare-Metal Microcontrollers*  
> **备选标题**：*Less Is More Under 256 KB SRAM: Quantized Second-Order Continual Learning for Bare-Metal Microcontrollers*  
> **投稿定位**：优先冲刺 **IEEE DATE / DAC / ICCAD**（完成 Phase P1 + P2 即可达扎实投稿线）；待 `NUCLEO-F412ZG + INA219` 端到端闭环数据到位后评估 **MLSys / ACM SenSys**。

---

## 第一部分：核心逻辑蓝图与定位调整

### 1. Paper-Type Positioning（论文定位）
- **Type**：**Algorithm–Numerical–Hardware Co-Design & Empirical Systems Study**
- **Core Thesis（一句话核心命题）**：针对物理 SRAM ≤256 KB、无原生 FP16 算术的商用裸机 MCU，本文提出 **TinyACL v3.0**——一套基于原生特征维（$M=D$）的量化流式二阶解析持续学习系统：通过 **(1) Chan/Welford 在线半正定 `Q15` 散度累加器** 消除混合精度减法重构的灾难性相消，**(2) Wigner 量化底噪感知收缩 `QA-OAS`（固定理论安全系数 $c_q=2$，无逐数据集调参）** 消除低位宽初始 Cholesky 失败，以及 **(3) 存储-计算解耦的零 `malloc` 纯 C99 静态运行时（`Q15/Q7` 存储 + 硬件 `FP32` FPU 原地 Cholesky + 双扇区 Flash 持久化）**，在 `128–163 KB` 统一峰值 SRAM 内同时跨越视觉与音频两类端侧模态，显著推进 `<256 KB` 精度–内存帕累托前沿。
- **E0 线性 RP 证伪的定位**：作为 **Section 3.1 实证动机与同预算设计边界**（严格限定在固定线性随机投影 + `<256 KB` 预算区间内），而非宣称否定所有随机投影范式；核心对标基线确立为 **Deep SLDA**（Hayes & Kanan, CVPRW 2020）与 **O-FSCIL**（Wibowo et al., DATE 2024）。

### 2. Thinking Template（七格核心逻辑链）

| Stage | Content（核心逻辑内容） |
| :--- | :--- |
| **Research background** | 物理片上 SRAM ≤256 KB 的微控制器（如 STM32F412ZG，256 KB 连续 SRAM1 无 CCM）广泛用于边缘感知终端，面临非平稳类别新增与域漂移挑战。既有研究包括 MCU 推理/微调（MCUNetV2 [1]、TTE [2]、PockEngine [3]）、MCU 持续学习（O-FSCIL [4]、Paissan et al. [5]、LifeLearner [6]），以及服务器端解析/判别持续学习（Deep SLDA [7]、ACIL [8]、RanPAC [9]、FeCAM [10]、LoRanPAC [11]、CORE-ACL [12]）。 |
| **Limitation 1（一阶原型在零重叠迁移下的精度瓶颈）** | 一阶余弦原型方案（如 O-FSCIL）不建模类内二阶协方差：在预训练重叠类上受惠于 Neural Collapse 表现尚可，但在端侧常见的**零重叠未知新类迁移**中，冻结小骨干特征高度各向异性，导致一阶原型精度显著落后（视觉 `20.63%` vs `35.50%`；音频 `58.51%` vs `75.69%`）。 |
| **Limitation 2（固定线性 RP 扩维在 `<256 KB` 预算下的负收益）** | 在 `<256 KB` 极窄 SRAM 约束下对小骨干（$D\in[179,192]$）实施固定线性随机投影扩维（$M=512/1024$），受限于 $\text{rank}(ZP)\le D$ 制造大量零特征值（$\kappa\to 4.48\times 10^{16}$），配合低秩/分块压缩后既多占 1.7×–2.8× 状态内存，又低于原生维 $M=D$ 精确二阶解。 |
| **Limitation 3（将二阶流式 LDA 定点化到裸机 MCU 的数值失效）** | 将 Deep SLDA 类二阶流式判别压入无 FP16 ALU 的 Cortex-M4F/M7（`Q15/Q7` 存储 + `FP32` FPU 求解）暴露两大被忽视的硬件-数值缺陷：（a）减法重构 $\frac{1}{N}A^{(Q15)}-\Sigma_{\text{between}}^{(Q7)}$ 触发**混合精度灾难性相消**，注入负特征值；（b）固定小正则在低位宽（`Q10/Q7`）下低于定点量化谱噪底，触发 `60%–100%` 初始 Cholesky 分解失败（需抖动回退）。 |
| **Key Idea / Our Goal** | 放弃线性 RP 扩维，直接在原生维 $M=D$ 结合 **Chan/Welford 在线 PSD `Q15` 散度累加**、**Wigner 量化底噪感知 `QA-OAS` 收缩（$c_q=2$）** 与 **零 `malloc` 解耦 FPU 静态运行时**，在 `<256 KB` 统一峰值 SRAM 内实现跨模态高稳健端侧持续学习。 |
| **Challenge 1 → Module A** | **消除混合精度灾难性相消（零额外字节）** → 原生维打包下三角 `Q15` Chan/Welford 在线 PSD 累加器 + 每类独立缩放 `Q7/Q15` 原型存储。 |
| **Challenge 2 → Module B** | **跨场景/跨位宽免逐数据集调参收缩** → $\alpha_{\text{QA-OAS}} = \alpha_{\text{OAS}}(\Sigma_{\text{within}}, N) + c_q\sqrt{D/3}\frac{\|S\|_\infty}{N(2^{b-1}-1)}$（$c_q=2$；Phase P1 通过 `OAS-only` 消融严格剥离 Wigner 项贡献）。 |
| **Challenge 3 → Module C** | **零 `malloc` 裸机静态池与掉电安全持久化** → 编译期静态 `.bss` 状态 + 与前向激活 Arena 时分复用的 `FP32` 打包原地 Cholesky 工作区 + 双扇区 A/B Ping-Pong NOR Flash（CRC32 校验，Phase P2 补齐真 HAL 驱动与 XIP 预测）。 |
| **Contribution 1** | **问题剖析与同预算实证**：在统一 `<256 KB` 峰值 SRAM 口径下，通过自动化预注册 E0 门控与跨模态（视觉 + 音频）实证，界定线性 RP 扩维与一阶原型在极小 MCU 上的失效边界。 |
| **Contribution 2** | **算法与数值协同设计**：提出 Chan/Welford 在线 PSD 定点累加器与 Wigner 量化底噪感知收缩 `QA-OAS`，在视觉与音频 `FP32→Q7` 全位宽消除初始 Cholesky 失败，且相对 `FP32 Reference` 误差控制在 `0.00–0.17 pp`（将在 Phase P1 与 Deep SLDA、FeCAM 及 `OAS-only` 严格对标）。 |
| **Contribution 3** | **纯 C99 裸机引擎与实测验证**：构建零 `malloc` 纯 C99 引擎（Host Gate G4 `8.05e-6`、NUCLEO-H7A3ZI-Q Gate G7a `8.17e-6` 与 `7.85×` 微批分摊加速），并计划于 Phase P2/P3 完成真 Flash 持久化、真实特征流 `E8-Full` 与 `STM32F412ZG + INA219` 物理 `<256 KB` 终测。 |

---

## 第二部分：论文章节骨架与最新同步数据

- **Abstract**：以视觉 CIFAR-100（2×2 全因子）与音频 Speech Commands v2（35 词跨说话人 KWS）双模态为核心实证：在 **`128–163 KB < 256 KB`** 统一峰值 SRAM 下，视觉零重叠达到 **`46.85%` AIA / `35.50%` Last**（`+14.9 pp` vs O-FSCIL†），音频 35 词达到 **`88.41% / 79.09%`**（`+10.3 pp`），音频 20 新词 Si-Blurry 达到 **`79.60% / 75.69%`**（`+17.2 pp`）；在 `FP32→Q7` 全位宽保持 `0%` 初始 Cholesky 失败；并给出 H7A3（已测）与 F412ZG + INA219（待测 `[TODO]`）硬件剖析。
- **Section 1 (Introduction)**：动机 + **Figure 1**（跨模态 CIL 柱状图 + 统一口径 E0 散点图）+ 3 大局限 + Key Idea + 3 挑战 + 3 贡献。
- **Section 2 (Related Work)**：
  - 2.1 TinyML 推理与端侧微调（MCUNetV2, TTE, PockEngine, StreamNet++, AdaptQNet）；
  - 2.2 MCU 持续学习（O-FSCIL [DATE 2024], Paissan et al. [CVPRW 2024], LifeLearner [SenSys 2023], TinyTTA, Hyb-Learn）；
  - 2.3 解析与流式判别持续学习（**Deep SLDA [Hayes & Kanan, CVPRW 2020]** — 重点辨析与本文在定点 PSD 零相消、量化底噪收缩及 `<256 KB` 裸机部署的本质差异；**FeCAM [NeurIPS 2023]**；ACIL / RanPAC / DS-AL / GACL / LoRanPAC / CORE-ACL）。
- **Section 3 (Methodology)**：**Figure 2**（五级流水线 + 统一 SRAM 字节账本）+ 3.1 实证动机（E0 线性 RP 退化与零重叠各向异性）+ 3.2 Chan/Welford PSD 定点累加 + 3.3 量化底噪感知收缩 `QA-OAS` + 3.4 零 `malloc` 静态运行时与双扇区 Flash 固化。
- **Section 4 (Experimental Setup)**：统一 Peak SRAM 核算公式；视觉 2×2（标注 `50%-Overlap 10-Task CIL` 与 Phase P1 新增的 `Standard B50-Inc50` + 多类序 3-seed）与音频 KWS（官方跨说话人划分）；明确标注 head-only 基线与新增的 `Deep SLDA` / `FeCAM`；硬件平台（**ST NUCLEO-F412ZG**: `STM32F412ZGT6`, Cortex-M4F @ 100 MHz, 256 KB 连续 SRAM1 无 CCM [DS11581/RM0402], 1 MB Flash；**ST NUCLEO-H7A3ZI-Q**: Cortex-M7 @ 280 MHz, SMPS 跨核对照；**INA219** 活跃窗口能耗）。
- **Section 5 (Results & Analysis)**：
  - 5.1 E0 自动化预注册门控结果（`results_summary/e0_verdict.json`）；
  - 5.2 视觉 2×2（**Table 1**）与音频 KWS（**Table 2**）主表 + 帕累托前沿（**Figure 3**）；
  - 5.3 数值消融：Chan/Welford 零相消 + **`OAS-only (c_q=0)` vs `QA-OAS` 敏感性消融** + 跨模态位宽悬崖（**Figure 4**, **Table 3**）；
  - 5.4 STM32 裸机实测（E5–E8）：H7A3 跨核对照列（已填 Gate G7a，Phase P2 补真 Flash 与 `E8-Full`）+ F412ZG + INA219 主目标列（`[TODO: Phase P3]`）；
  - 5.5 Limitations & Failure Modes（冻结骨干远域表达上限、INA219 仅测活跃动态能耗、大类数 $K>500$ 下原型内存线性增长、当前 `Q15/Q15` 固件待 P2 补齐）。
- **Section 6 (Conclusion)**：`[TODO: Phase P3 收束定稿]`。
