# TinyACL 论文逻辑骨架（Paper Skeleton — Round 2 Gate A–D 终版同步）

> **更新日期**：2026-12-15（100% 对齐 [paper_assets/tables/tables_auto.md](paper_assets/tables/tables_auto.md)、[docs/phase2_stage_report.md](docs/phase2_stage_report.md) 与 [docs/board_h7a3_results.md](docs/board_h7a3_results.md) 唯一事实真源）  
> **主选标题**：*Quantization-Aware Streaming Second-Order Analytic Continual Learning on Sub-256 KB Bare-Metal Microcontrollers*  
> **备选标题**：*Less Is More Under 256 KB SRAM: Quantized Second-Order Continual Learning for Bare-Metal Microcontrollers*  
> **投稿定位**：算法、离线双编译器复现与 H7A3 三配置硅验证已全面达到 **IEEE DATE / DAC / ICCAD** 扎实投稿线；待 Phase P3（`NUCLEO-F412ZG + INA219` 端到端骨干与物理能耗）到位后同步评估 **MLSys / ACM SenSys**。

---

## 第一部分：核心逻辑蓝图

### 1. Paper-Type Positioning（论文定位）
- **Type**：**Algorithm–Numerical–Hardware Co-Design & Empirical Systems Study**
- **Core Thesis（一句话核心命题）**：针对物理 SRAM ≤256 KB、无原生 FP16 算术的商用裸机 MCU，本文提出 **TinyACL v3.0**——一套基于原生特征维（$M=D$）的量化流式二阶解析持续学习系统：通过 **(1) Chan/Welford 在线半正定 `Q15` 类内散度累加器** 消除混合精度减法重构的灾难性相消，**(2) Wigner 量化底噪感知收缩 `QA-OAS`（固定安全系数 $c_q=2.0$，无逐数据集调参）** 实现全 10 轨 × 5 位宽 **`0 / 1,320`** 初始 Cholesky 失败，以及 **(3) 存储-计算解耦的零 `malloc` 纯 C99 静态运行时（`Q15/Q7|Q15` 打包存储 + 硬件 `FP32` FPU 原地 Cholesky + 双扇区 A/B NOR Flash XIP 零 W-RAM）**，在 `127.8–162.5 KB` 实际代码峰值 SRAM 内横跨视觉与音频双模态，显著推进 `<256 KB` 精度–内存帕累托前沿。
- **E0 线性 RP 证伪的定位**：作为 **Section 3.1 实证动机与同预算设计边界**（严格限定在“冻结极小骨干 + 固定线性随机投影 + `<256 KB` 预算”区间内，明确说明远域 CORe50 Branch C 尚未执行）；核心同级竞争对手确立为 **Deep SLDA**（Hayes & Kanan, CVPRW 2020）、**FeCAM-Shared**（Goswami et al., NeurIPS 2023，含本文补充的 `<256 KB` 量化版 `Q15/Q7`）与 **O-FSCIL**（Wibowo et al., IEEE DATE 2024）。

### 2. Thinking Template（七格核心逻辑链）

| Stage | Content（核心逻辑内容） |
| :--- | :--- |
| **Research background** | 物理片上 SRAM ≤256 KB 的微控制器（如 ST NUCLEO-F412ZG，`STM32F412ZGT6`，256 KB 连续 SRAM1 无 CCM [ST DS11139 / RM0402]）广泛用于边缘感知终端，面临非平稳新类接入与域漂移挑战。既有研究包括 MCU 推理/微调（MCUNetV2 [1]、TTE [2]、PockEngine [3]）、MCU 持续学习（O-FSCIL [4]、Paissan et al. [5]、LifeLearner [6]），以及服务器端二阶/解析持续学习（Deep SLDA [7]、FeCAM [8]、ACIL [9]、RanPAC [10]、LoRanPAC [11]、CORE-ACL [12]）。 |
| **Limitation 1（一阶原型在零重叠迁移与音频上的瓶颈）** | 一阶余弦原型方案（如 O-FSCIL）不建模类内协方差：在预训练重叠类上受惠于 Neural Collapse 表现尚可，但在端侧常见的**零重叠未知新类迁移**与**跨说话人音频增量**中，冻结小骨干特征高度各向异性，导致一阶原型精度严重落后（视觉零重叠 `20.74%` vs `36.75%`；音频 20 未见词 `58.51%` vs `75.69%`）。 |
| **Limitation 2（固定线性 RP 扩维在 `<256 KB` 预算下的负收益）** | 在 `<256 KB` 极窄 SRAM 下对小骨干（$D\in\{179,192\}$）实施固定线性随机投影扩维（$M=512/1024$），受限于 $\text{rank}(ZP)\le D$ 制造大量零特征值（$\kappa\to 4.48\times 10^{16}$），配合低秩/分块压缩后既多占 1.7×–2.8× 状态内存，又低于原生维 $M=D$ 精确二阶解（E0 预注册门控自动裁决 Branch B，`-1.80 pp`, 95% CI `[-1.94, -1.68]`）。 |
| **Limitation 3（将二阶流式判别直接压入 `<256 KB` 裸机 MCU 的内存与数值失效）** | 原版 FP32 二阶基线在实际密集矩阵布局下直接 OOM（`Deep SLDA Dense FP32` 需 `273.9–307.4 KB`、`FeCAM-Shared Dense+Prec FP32` 需 `399.1–451.4 KB`、`FeCAM Per-Class` 需 `24.5–28.2 MB`）；将其直接定点化到无 FP16 ALU 的 Cortex-M4F/M7 还会暴露两大数值失效：（a）减法重构触发混合精度灾难性相消（E0c `5/5` 负特征值）；（b）纯 `OAS-only (c_q=0)` 在低位宽 `Q10`（`42/72` W8 CIL）与 `Q7`（`72/72` W8 CIL，全 10 轨 `264/264`）发生大面积初始 Cholesky 失败，而固定过收缩（`Fixed-Shrinkage SLDA 1e-4` 或 `FeCAM-Shared γ1=1`）则在零重叠与音频上损失 `0.19–8.43 pp` 精度。 |
| **Key Idea / Our Goal** | 放弃线性 RP 扩维，直接在原生维 $M=D$ 结合 **Chan/Welford 在线 PSD `Q15` 散度累加**、**Wigner 量化底噪感知收缩 `QA-OAS`（$c_q=2.0$）** 与 **零 `malloc` 打包下三角 + 双扇区 NOR Flash XIP（`0 B` W-RAM）纯 C99 静态运行时**，在 `128–163 KB` 实际峰值 SRAM 内同时拿下跨模态精度帕累托最优与全位宽 `0/1,320` 确定性求解。 |
| **Challenge 1 → Module A** | **消除混合精度灾难性相消与密集内存膨胀** → 原生维打包下三角 `Q15` Chan/Welford 在线 PSD 累加器 + 每类独立缩放 `Q7/Q15` 原型存储（`43–75 KB` State，较 Dense FP32 SLDA 省 `3.9×`，较 Dense Q15/Q7 基线省 `1.6×`）。 |
| **Challenge 2 → Module B** | **跨模态/跨位宽零失败且免逐数据集调参的自适应收缩** → $\alpha_{\text{QA-OAS}} = \alpha_{\text{OAS}}(\Sigma_{\text{within}}, N) + c_q\sqrt{D/3}\frac{\|S\|_\infty}{N(2^{b-1}-1)}$（$c_q=2.0$ 为 `{0.5, 1, 2, 4}` 中最小安全整数因子，实现 `0/1,320` 初始失败，且在 Q15 仅付出 `0.01–0.20 pp` 代价）。 |
| **Challenge 3 → Module C** | **零 `malloc` 裸机静态池、零 W-RAM XIP 与可信持久化** → 编译期 `.bss` 静态分配 + 与前向激活 Arena 时分复用的 `FP32` 打包原地 Cholesky 工作区 + 双扇区 A/B Ping-Pong NOR Flash 流式写 `W` 与 XIP 预测（实测 `0 B` W-RAM、`864 B` 调用栈峰值、Bank-2 XIP `0.33–0.35 ms`）。 |
| **Contribution 1** | **问题剖析与同预算实证**：在双轨透明 SRAM 口径（实际代码布局 vs 理论打包下界）与预注册 E0 门控下，界定固定线性 RP、一阶原型与密集 FP32 二阶基线在 `<256 KB` MCU 上的失效边界。 |
| **Contribution 2** | **算法-数值协同设计（Chan/Welford PSD + Wigner `QA-OAS`）**：在 3 随机类序视觉（2×2 + 标准 `B50-Inc50`）与音频（Speech Commands v2 35w / Zero-20）上全面推进 `<256 KB` 帕累托前沿（领先 O-FSCIL† `+5.7–17.2 pp`、量化 Deep SLDA `+0.5–4.3 pp`、量化 FeCAM-Shared `+0.5–8.4 pp`、头端梯度/回放基线 `+31–60 pp`），并在 10 轨 × 5 精度实现 `0 / 1,320` 初始 Cholesky 失败。 |
| **Contribution 3** | **纯 C99 裸机引擎与三配置真机硅验证**：实现零 `malloc`、零 W-RAM Flash XIP 纯 C99 引擎，通过 GCC & Clang 双编译器 5 目标离线位精确回归（`8.05e-6 ~ 4.79e-5`）与 NUCLEO-H7A3ZI-Q @ 280 MHz 全部 3 配置真机验证（`120.3–154.6 KB` 静态 RAM、`864 B` 栈水印、Bank-2 Flash XIP `0.33–0.35 ms`、`E8-Val` `66.80/46.20%` 与 PyTorch 差 `0.000 pp`），并规划 Phase P3 在 `NUCLEO-F412ZG (DS11139) + INA219` 上完成物理 `<256 KB` 与能耗闭环。 |

---

## 第二部分：论文章节骨架与最新 SSOT 图表映射

- **Abstract**：基于 `results_summary/` 与 `tables_auto.md` 精确填数：在 **`127.8–162.5 KB < 256 KB`** 实际代码峰值 SRAM 下，覆盖视觉 CIFAR-100（2×2 全因子 + 标准 `B50-Inc50`，3 随机类序）与音频 Speech Commands v2（35 词 / 20 未见词 Zero-Overlap，3 随机类序）：视觉零重叠达 **`49.24%` AIA / `36.75%` Last**（`+16.01 pp` vs O-FSCIL†, `+2.63 pp` vs Deep SLDA Q15/Q7, `+5.65 pp` vs FeCAM-Shared Q15/Q7），音频 35 词 CIL 达 **`88.41% / 79.09%`**，音频 20 未见词 Si-Blurry 达 **`79.60% / 75.69%`**（`+17.18 pp` vs O-FSCIL†, `+4.30 pp` vs Deep SLDA Q15/Q7, `+8.43 pp` vs FeCAM-Shared Q15/Q7）；Wigner `QA-OAS (c_q=2.0)` 在 10 轨 × 5 位宽实现 **`0 / 1,320`** 初始 Cholesky 失败；NUCLEO-H7A3ZI-Q 三配置真机实测 `120.3–154.6 KB` 静态 RAM（`0 B` W-RAM）、`864 B` 调用栈峰值、XIP 推理 `0.33–0.35 ms`、`E8-Val` `66.80/46.20%`（相对 PyTorch `0.000 pp`）；并留出 F412ZG + INA219（Phase P3 `[TODO]`）槽位。
- **Section 1 (Introduction)**：动机 + **Figure 1**（[`fig1_motivated_example.pdf`](paper_assets/figures/fig1_motivated_example.pdf)：跨模态 CIL 柱状图 + 统一口径 E0 散点图）+ 3 大局限 + Key Idea + 3 挑战 + 3 贡献。
- **Section 2 (Related Work)**：
  - 2.1 TinyML 推理与端侧微调（MCUNetV2, TTE, PockEngine, StreamNet++, AdaptQNet）；
  - 2.2 MCU 持续学习（O-FSCIL [IEEE DATE 2024], Paissan et al. [CVPRW 2024], LifeLearner [ACM SenSys 2023], TinyTTA, Hyb-Learn）；
  - 2.3 解析与流式判别持续学习（**Deep SLDA** [Hayes & Kanan, CVPRW 2020]；**FeCAM** [Goswami et al., NeurIPS 2023]；ACIL / RanPAC / DS-AL / GACL / LoRanPAC / CORE-ACL）。
- **Section 3 (Methodology)**：**Figure 2**（[`fig2_architecture_sram.pdf`](paper_assets/figures/fig2_architecture_sram.pdf)：五级裸机流水线 + 实际代码 SRAM 字节拆解，三组 H7A3 Verified 标注 + STM32F412ZG DS11139 256 KB 红线）+ 3.1 E0 实证动机 + 3.2 Chan/Welford PSD 定点累加 + 3.3 Wigner 量化底噪感知收缩 `QA-OAS` + 3.4 零 `malloc` 静态运行时与双扇区 Flash XIP 持久化。
- **Section 4 (Experimental Setup)**：双轨透明 SRAM 核算公式（Actual Code Layout vs Packed Lower-Bound）；视觉 2×2 + 标准 `B50-Inc50`（3 random class orderings on deterministic INT8 features）与音频 KWS（官方跨说话人划分）；明确所有方法均为冻结 INT8 特征上的 head-level 评测（O-FSCIL† 为简化原型实现，Table 5 附录统一呈现 5 个头端梯度/回放 MCU 系统基线与 `QA-Cond` 消融）；硬件平台（**ST NUCLEO-H7A3ZI-Q** 跨核对照已实测 3 配置；**ST NUCLEO-F412ZG** [`STM32F412ZGT6`, Cortex-M4F @ 100 MHz, 256 KB 连续 SRAM1 无 CCM, 1 MB Flash, **ST DS11139 / RM0402**] + **INA219** 为 Phase P3 主目标板，采用 VCP UART 流式特征避免 `.rodata` 膨胀）。
- **Section 5 (Results & Analysis)**：
  - 5.1 E0 预注册门控裁决（`results_summary/e0_verdict.json`）；
  - 5.2 视觉 2×2（**Table 1**）、音频 KWS（**Table 2**）、标准 `B50-Inc50`（**Table 4**）主表 + 跨模态实际 SRAM 帕累托前沿（**Figure 3**）+ MCU 头端系统基线与 `QA-Cond` 附录（**Table 5**）；
  - 5.3 数值生死消融：Chan/Welford 零相消（E0c）+ **`OAS-only (c_q=0)` vs `Fixed-Shrinkage SLDA (1e-4, online cov)` vs `QA-OAS (c_q ∈ {0.5,1,2,4})`**（**Table 3**, **Figure 4**）；明确交代 Q15 下 `α_OAS` 贡献主增益（Wigner 代价 `0.01–0.20 pp`，MV2 较 Naive `50.76%` 低 `-0.08 pp`），而低位宽 `Q10/Q7` 下 Wigner 项决定零失败稳定性；
  - 5.4 STM32 裸机实测（G4 / E5–E8）：离线 GCC & Clang 双编译器 5 目标全过（`host_gate_g4_all_raw.log`）+ **H7A3 三配置硅验证矩阵**（`D=179 Q15/Q7`, `D=192 Q15/Q7`, `D=192 Q15/Q15`）+ **`E8-Val`**（Real-Feature 10-Task Head Validation）+ F412ZG + INA219 主目标列（`[TODO: Phase P3]`）；
  - 5.5 Limitations & Failure Modes（诚实披露 6 项边界：视觉 50%-Ov. 下与量化 FeCAM-Shared/Deep SLDA 持平；共享协方差在视觉上弱于 24.5–28.2 MB 每类协方差 FeCAM 上界；冻结小骨干远域表达上限与 CORe50 未跑；大类数 $K>500$ 原型线性增长；当前 `0.33–0.35 ms` 严格为分类头耗时不含 CNN 骨干；硅片写中途物理断电拉拔与 F412ZG/INA219 实测留待 Phase P3）。
- **Section 6 (Conclusion)**：`[TODO: Phase P3 硬件终测收束后定稿]`。
