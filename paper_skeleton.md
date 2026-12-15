# TinyACL 论文逻辑骨架（Paper Skeleton — v3.0 实证定稿版）

> **课题名称**：**TinyACL v3.0** — *Less Is More Under 256 KB SRAM: Quantization-Aware Second-Order Analytic Continual Learning on Bare-Metal Microcontrollers*
> **v3.0 重大演进（基于 AutoDL Tesla T4 真实预注册门控 E0 / E0b / E0c / E2 / E4 实测结果定盘）**：
> 1. **E0 预注册门控正式裁决：PASS（Branch B 升级路线胜出，Branch A `SeedRP` 扩维路线被严格证伪）**；
> 2. **核心算法正式锁定为唯一零超参方案**：**Chan/Welford 在线半正定（PSD）`Q15` 类内散度累加器** + **每类 `Q7` 原型存储** + **Wigner 量化底噪感知自适应收缩（`QA-OAS`）** + **Cortex-M4F 单精度 FPU 原地 Cholesky 求解**（50.1–56.1 KB 状态 SRAM，峰值 SRAM `108–130 KB < 256 KB`）；
> 3. **逻辑与实证状态声明**：`Logic consistency: PASS. Phase-0/1 GPU empirical validation: PASS (3-seed E2/E4 confirmed). Phase-2 STM32 hardware measurement: IN PROGRESS (C99 engine ready, awaiting NUCLEO-F412ZG + INA219).`
>
> **目标顶会**：**MLSys（首选）/ ACM SenSys / IEEE DATE / DAC-ICCAD**

---

## 第一部分：`tech-paper-template` 顶层逻辑蓝图与一致性审计

### 1. Paper-Type Positioning（论文类型定位）
- **Type**：**Technique + Systems & Measurement Paper（算法-数值-硬件全栈协同与实证研究）**
- **Core Thesis（一句话核心命题）**：在物理 ≤256 KB SRAM 的极小 MCU 持续学习中，**（1）服务器端依赖的高维随机投影扩维（Random Projection）反而引发秩亏与条件数爆炸，直接保留原生特征维 $M=D$ 精确二阶统计量同时实现更高精度与更低内存；**（2）一阶原型（如 O-FSCIL）仅在预训练重叠类上受惠于 Neural Collapse，在真实端侧常见的零重叠新类迁移下崩盘（`8.0%`），必须引入二阶类内协方差白化（跃升 **3.1×–3.4×**）；（3）通过 **Chan/Welford 在线 PSD 累加消除混合精度灾难性相消** 与 **Wigner 定点底噪感知自适应收缩（`QA-OAS`）**，仅需 ~50 KB `Q15/Q7` 状态即可在全位宽（`FP32 → Q7`）实现 0 崩溃且相对 `FP32` 误差 `<0.11 pp`。

### 2. Thinking Template（七格核心逻辑链 — v3.0 定稿）

| Stage | Content（核心逻辑内容） |
| :--- | :--- |
| **Research background** | 物理片上 SRAM ≤256 KB 的微控制器（MCU）广泛部署于工业检测、穿戴医疗与物联网终端，面临非平稳类别新增与域漂移挑战。近年来，MCUNetV2 [1] 与 TTE [2] 推进了 256 KB 内推理与单任务微调；O-FSCIL [3]（GAP9, 60 mW, 12 mJ/新类）与 Paissan et al. [4]（CVPRW 2024）探索了 MCU 持续学习；服务器端 ACIL [5]、RanPAC [6]、DS-AL [7]、GACL [8]、LoRanPAC [9]、CORE-ACL [10] 与 Deep SLDA [11] 建立了免反传解析式/判别式持续学习体系。 |
| **Limitation 1（为何不能只用一阶原型或稀疏反传/回放？）** | 现有 MCU 方案存在根本瓶颈：稀疏反传（TTE [2]）无抗遗忘约束；潜空间/压缩回放（LifeLearner [12]、Paissan et al. [4]）需要历史缓存与迭代反传；已部署的一阶余弦原型方案（O-FSCIL [3]）不建模特征二阶协方差——实证表明，它仅在预训练重叠基类上受益于 Neural Collapse，一旦面对真实端侧部署的**零重叠新类/域偏移**，极小 INT8 骨干的特征空间高度各向异性（$\kappa \sim 2.5\times 10^4$），导致一阶原型精度直接崩盘至 `8.0%`。 |
| **Limitation 2（为何服务器端 ACL 的随机投影扩维在 MCU 上失效？）** | 现有内存受限解析持续学习（RanPAC [6]、LoRanPAC [9]、CORE-ACL [10]）沿袭服务器 ViT（$D=768, M\ge 2000$）的随机投影扩维思路。然而我们在 <256 KB MCU 极窄预算区间（$D \in [179,192], M/D \in [1, 5.7]$）的严格 Iso-Byte 实证发现：线性随机投影不增加有效秩（$\text{rank}(ZP)\le D$），反而制造 $M-D$ 个零特征值使条件数飙至 $4.48\times 10^{16}$，配合低秩/分块近似后既多占 1.7×–2.8× SRAM，精度反而不如原生维 $M=D$ 精确二阶解（低 `2.5–11.5 pp`）。 |
| **Limitation 3（为何直接把二阶解析量化到 MCU 会数值崩溃？）** | 将二阶类内解析（如 Deep SLDA [11] 或岭回归）压进 <256 KB 商用 Cortex-M4F/M7（无原生 FP16 算术，须采用 `Q15/Q7` 压缩存储 + `FP32` FPU 求解）时，暴露出两大被忽视的硬件-数值失效：（a）用减法 $\Sigma_{\text{within}} = \frac{1}{N} A^{(Q15)} - \sum_c \frac{N_c}{N} \mu_c^{(Q7)} \mu_c^{(Q7)\top}$ 会触发**混合精度灾难性相消**，注入负特征值导致 Cholesky 100% 失败；（b）固定岭正则 $\lambda$ 既无法同时适配同域/零重叠两种特征谱，又在低位宽（`Q10/Q7`）下因量化底噪高于正则项而引发 `60%–100%` Cholesky 崩溃。 |
| **Key Idea / Our Goal** | **Key Idea**：在物理 ≤256 KB 裸机 MCU 上，**彻底抛弃随机投影扩维**，直接在原生特征维 $M=D$ 构建 **Chan/Welford 在线半正定（PSD）`Q15` 类内散度累加器** 与 **Wigner 定点底噪感知自适应收缩（`QA-OAS`）**，辅以存储-计算精度解耦（`Q15/Q7` 存储 + 硬件 `FP32` FPU 原地 Cholesky）与双扇区 Ping-Pong 静态运行时，以 ~50 KB 状态实现零超参、零崩溃、近 FP32 无损的跨场景端侧持续学习。 |
| **Challenge 1** | **如何在 <256 KB SRAM 下消除混合精度类内协方差重构的灾难性相消，同时不增加任何样本缓存与额外内存？** |
| **Challenge 2** | **如何在不依赖数据集手工调参的前提下，用一套封闭公式同时适应高重叠同域流（B50）、零重叠各向异性迁移流（C10→C100）、非平稳不平衡流（Si-Blurry）以及低位宽定点噪声（`Q15 → Q7`）？** |
| **Challenge 3** | **如何在零 `malloc` 裸机 MCU（如 STM32F412ZG 256 KB 单一连续 SRAM1）上实现静态 Arena 复用、单样本/批流式 Cholesky 求解与掉电安全的双扇区 NOR Flash 固化？** |
| **Methodology topic sentence** | We present **TinyACL**, a zero-tuning, bare-metal second-order analytic continual learning system that couples native-dimension Chan/Welford PSD quantized scatter accumulation, Wigner quantization-noise-aware OAS shrinkage, and static ping-pong FPU execution for physical sub-256 KB microcontrollers. |
| **Module A (addresses Challenge 1)** | **Native-Dimension Chan/Welford PSD Quantized Accumulator（零相消 `Q15/Q7` 累加器）**：抛弃 `SeedRP` 扩维与减法重构，直接按 Chan/Welford 在线半正定公式逐样本/逐批更新上三角打包 `Q15` 类内散度 $S_{\text{within}}$（32–36 KB）与每类独立缩放 `Q7` 原型 $C$（17.5–19 KB），数学保证每步更新恒半正定、彻底消除混合精度灾难性相消，且单样本流式更新仅需一次秩-1 外积。 |
| **Module B (addresses Challenge 2)** | **Wigner Quantization-Aware OAS Shrinkage（`QA-OAS` 硬件底噪感知零超参收缩）**：将无样本缓存的封闭 Oracle Approximating Shrinkage（$\alpha_{\text{OAS}}$）与 $b$-bit 定点存储的 Wigner 谱扰动上界 $\alpha_{\text{quant}}(b) = c_q \sqrt{D/3}\,\frac{\|S\|_\infty}{N(2^{b-1}-1)}$ 显式相加（$\alpha = \alpha_{\text{OAS}} + \alpha_{\text{quant}}(b)$），以 $O(D^2)$ 代价自动在同域/零重叠/不平衡流及 `FP32→Q7` 全位宽上同时实现零调参与零 Cholesky 崩溃。 |
| **Module C (addresses Challenge 3)** | **Decoupled-FPU BareMetal-ACLR Runtime & Dual-Sector Ping-Pong Consolidation**：严格解耦 `Q15/Q7` 压缩存储与 Cortex-M4F/M7 原生 `FP32` FPU 原地 Cholesky 计算；编译期静态复用前向推理 Arena 与更新工作区（零 `malloc`）；分类头与马氏偏置按双扇区 A/B Ping-Pong 整批写 NOR Flash，每任务仅 1 次扇区擦除且掉电安全。 |
| **Contribution 1（范式实证与机理发现）** | 通过 2×2 全因子（骨干规模 × 类别重叠度）与 Iso-Byte 实证，**首次在 <256 KB MCU 尺度证伪随机投影扩维（Less Is More）**，并揭示一阶原型（O-FSCIL）在零重叠迁移下的各向异性崩盘机理与二阶类内白化 **3.1×–3.4×** 精度增益（Section 3.1 & Section 5.1）。 |
| **Contribution 2（数值算法与硬件-统计耦合定律）** | 发现定点二阶持续学习中的**混合精度灾难性相消**与**低位宽正则悬崖**，提出 **Chan/Welford PSD 累加器 + Wigner `QA-OAS` 零超参收缩**，在 `FP32→Q7` 全位宽实现 `0/10` Cholesky 崩溃（朴素小正则 `Q7` 为 `10/10` 崩溃），且 `Q15/Q7` 相对 `FP32` 上限精度差仅 **`0.00–0.11 pp`**（Section 3.2–3.3 & Section 5.2–5.3）。 |
| **Contribution 3（全栈裸机 C99 系统与物理 ≤256 KB 板级实测）** | 实现零 `malloc`、静态 SRAM 池的纯 C99 引擎 `tinyacl_mcu`（Host Bit-Exact 误差 `<1e-4`），在物理 ≤256 KB 商用 MCU（STM32F412ZG，256 KB 单一连续 SRAM1，对齐 MCUNetV2-M4）与跨核对照板（STM32H7A3）上完成 `.map` 内存审计、DWT 时延、INA219 窗口活跃能耗与双扇区 Flash 擦写实测（Section 3.4 & Section 5.4）。 |

### 3. Self-Consistency Checks（四项逻辑自洽性检查）
- **Check 1 (Limitations → Key Idea)**：**PASS**
- **Check 2 (Key Idea → Challenges)**：**PASS**
- **Check 3 (Challenges → Methodology)**：**PASS**
- **Check 4 (Methodology → Contributions)**：**PASS**
- **实证状态**：**Phase-0/1 3-Seed GPU 仿真核心结论已验证 PASS**；Phase-2 STM32 裸机 C99 引擎与板级实测进行中。

---

## 第二部分：完整论文章节骨架（含已验证数据占位与待填项）

### Title（v3.0 定稿标题）
- **主选标题**：`Less Is More Under 256 KB SRAM: Quantization-Aware Second-Order Analytic Continual Learning on Bare-Metal Microcontrollers`
- **备选标题**：`TinyACL: Zero-Tuning Quantized Second-Order Continual Learning for Sub-256 KB Microcontrollers`

### Abstract（摘要逻辑）
- 指出 <256 KB 裸机 MCU 持续学习的内存、隐私与能耗墙；
- 揭示两大反直觉实证发现：（1）服务器级随机投影扩维在 MCU 窄预算下反致条件数爆炸（$4.48\times 10^{16}$）并拉低精度；（2）一阶原型（O-FSCIL）在零重叠新类迁移下崩盘至 `8.0%`；
- 提出 **TinyACL**（原生维 Chan/Welford PSD `Q15/Q7` 累加器 + Wigner 量化底噪感知零超参收缩 `QA-OAS` + 解耦 FPU 静态 Ping-Pong 运行时）；
- 报告核心结果：仅占 `50.1–56.1 KB` 状态（峰值 SRAM `108–130 KB`），在 CIFAR-100 B50-Inc50 的 CIL（`61.66%` AIA / `50.21%` Last）与 Si-Blurry（`50.29%` AIA / `50.13%` Last）双线超越 O-FSCIL，在零重叠迁移（C10→C100）上达到 `35.52%` AIA / `24.76%` Last（**O-FSCIL 的 3.1×**），在 `FP32→Q7` 全位宽 `0/10` 崩溃且 `Q15/Q7` 相对 `FP32` 损 `<0.11 pp`，并报告 STM32F412ZG 实测 `[TODO: ms/update, µJ/update, Peak SRAM KB]`。

### Section 1: Introduction（6 段标准逻辑流）
- **P1**：物理 ≤256 KB MCU 端侧持续学习需求 + **Figure 1（Motivated Example）**：左图展示同域 B50 vs 零重叠迁移的特征奇异谱坍缩（$\kappa$ 跃升至 $2.5\times 10^4$）及 O-FSCIL 崩盘至 `8.0%`；右图展示 `Peak SRAM vs. Accuracy` 帕累托前沿（`O-FSCIL`、`LifeLearner`、`CORE-ACL`、`Raw-Ridge` vs. `TinyACL`）。
- **P2**：系统剖析三族现有工作局限（Limitations 1–3）。
- **P3**：提出反直觉的 Key Idea（抛弃 RP 扩维 + 原生维 PSD 二阶累加 + Wigner `QA-OAS`）。
- **P4**：凝练三大技术挑战（混合精度灾难性相消、跨场景/跨位宽零超参收缩、零 `malloc` 静态 Ping-Pong 运行时）。
- **P5**：概述 TinyACL 架构与关键跨平台实测数字 `[TODO: 补齐 F412ZG 实测]`。
- **P6**：与上表严格一一对应的 3 条贡献。

### Section 2: Related Work（完整可核验文献谱系）
- **2.1 TinyML Inference & On-Device Training**：MCUNetV2（Lin et al., NeurIPS 2021）、TTE（Lin et al., NeurIPS 2022）、PockEngine（Zhu et al., MICRO 2023）、StreamNet++（Hsu et al., ACM TECS 2025）、AdaptQNet（Sun et al., ACM MobiCom 2025）。
- **2.2 Continual Learning on Microcontrollers**：O-FSCIL（Wibowo et al., IEEE DATE 2024, GAP9）、Paissan et al.（CVPRW 2024, RISC-V MCU 稀疏反传 + 潜空间回放）、LifeLearner（Kwon et al., ACM SenSys 2023）、Rüb et al.（arXiv:2409.07114, 2024）、TinyTTA（Jia et al., NeurIPS 2024）、Hyb-Learn（Zhang et al., DAC 2024）。
- **2.3 Analytic & Discriminant Continual Learning**：**Deep SLDA**（Hayes & Kanan, CVPRW 2020 — 明确交代理论同源性并对比本文在定点 PSD 零相消累加、Wigner 位宽底噪定律、存储-计算解耦与 <256 KB 裸机部署上的本质差异）、ACIL（Zhuang et al., NeurIPS 2022）、RanPAC（McDonnell et al., NeurIPS 2023）、DS-AL（Zhuang et al., AAAI 2024）、GACL（Zhuang et al., NeurIPS 2024）、LoRanPAC（Peng et al., ICLR 2025）、CORE-ACL（arXiv:2611.23040, 2026）。

### Section 3: Methodology（核心方法 — 含严格数学推导）
- **3.1 Empirical Motivation: Why Random Projection Hurts and When First-Order Prototypes Collapse**：给出 $\text{rank}(ZP)\le D$ 谱退化分析、精确字节账本 $B_{\text{state}} = \frac{D(D+1)}{2}b_S + D K b_C + 12K$，以及 Neural Collapse（同域）vs 特征各向异性（零重叠迁移）分析。
- **3.2 Module A: Zero-Cancellation Chan/Welford PSD Quantized Scatter Accumulator**：
  - 证明减法重构 $\frac{1}{N} A^{(Q15)} - \sum_c \frac{N_c}{N} \mu_c^{(Q7)}\mu_c^{(Q7)\top}$ 的误差下界由 $O(2^{-7})$ 项主导（注入负特征值）；
  - 给出单样本（Welford 秩-1）与批合并（Chan）在线半正定更新方程，证明零额外字节（49.6–56.1 KB）且恒 PSD；
  - 采用每类独立 `float32` 缩放因子的 `Q7` 列存储 $C$（仅增 $4K=400$ B），天然免疫 `Si-Blurry` 类别样本量极度不平衡。
- **3.3 Module B: Wigner Quantization-Aware OAS Shrinkage (`QA-OAS`)**：
  - 结合 Chen et al.（IEEE TSP 2010）封闭 $\alpha_{\text{OAS}}(S, N)$ 与随机对称矩阵 Wigner 半圆谱扰动界：
    $$\alpha_{\text{quant}}(b) = c_q \sqrt{\frac{D}{3}} \cdot \frac{\|S_{\text{sum}}\|_\infty}{N \cdot (2^{b-1}-1)}, \quad \alpha_{\text{QA-OAS}} = \alpha_{\text{OAS}} + \alpha_{\text{quant}}(b)$$
  - 给出 `FP32` FPU 原地 Cholesky 求解 $w_c = (\Sigma_{\text{within}} + \alpha I)^{-1}\mu_c$ 与马氏偏置 $b_c = -\frac{1}{2}\mu_c^\top w_c$，说明为何仅需单次 $O(D^2)$ 迹/Frobenius 范数扫描与 $O(D^3/3)$ 原地分解，零超参、零样本缓存。
- **3.4 Module C: BareMetal-ACLR Runtime & Dual-Sector Ping-Pong Consolidation**：
  - 编译期静态内存池（零 `malloc`），前向推理 Arena 与 Cholesky 临时缓冲时分复用；
  - 逐类求解并整批刷写双扇区 A/B Ping-Pong NOR Flash（CRC32 校验头，掉电安全，每任务仅 1 次扇区擦除）。

### Section 4: Experimental Setup
- **仿真平台**：AutoDL Tesla T4 / PC RTX 5070 Ti（PyTorch + 纯 C99 宿主机 Bit-Exact 验证器）。
- **主目标 MCU（物理 ≤256 KB）**：ST **NUCLEO-F412ZG**（STM32F412ZG, Cortex-M4F @ 100 MHz, FPv4-SP 单精度 FPU, **256 KB 单一连续 SRAM1 无 CCM** / 1 MB Flash，对齐 MCUNetV2-M4）。
- **跨核对照 MCU（现有）**：ST **NUCLEO-H7A3ZI-Q**（Cortex-M7 @ 280 MHz, `PWR_DIRECT_SMPS_SUPPLY`，仅作跨核/主频对照）。
- **能耗协议**：INA219 串联 `IDD` 跳线（断 ST-Link），采用 **$N=500\text{–}1000$ 次连续重复窗口积分 ÷ $N$** 实测活跃 µJ/update（诚实注明不测 µA 深度休眠）。
- **基准与基线**：CIFAR-100 2×2 全因子矩阵（`{MobileNetV2-Tiny, Tiny-DSCNN} × {B50-Inc50, Zero-Overlap C10→C100}`，均测 `CIL hard` + `Si-Blurry medium`，3 seeds `42/43/44`）+ `[TODO: 嵌入式第二模态 Google Speech Commands v2 / UCI-HAR]`；12 组基线公平对比。

### Section 5: Results and Analysis
- **5.1 E0 Iso-Byte 门控实证：为什么 Random Projection 在 <256 KB MCU 上是负优化**（已完备：`A0–A4` 108 组 95% CI 数据）。
- **5.2 E2 v3.0 2×2 全因子多随机种子主表**（`b50_mv2` & `zero_overlap_dscnn` 已出表，`b50_dscnn_w1` & `zero_overlap_mv2_c10all` 补测运行中）。
- **5.3 数值机理消融：Chan/Welford 零相消效应与 E4 v3.0 Wigner 位宽悬崖（`FP32→Q7` × `W32/W8/W4`）**（已完备：3-seed 全矩阵证实 `Naive 10/10 崩溃` vs `QA-OAS 0/10 崩溃`）。
- **5.4 物理 ≤256 KB MCU 板级全栈实测（E5–E8）** `[TODO: 填入 C99 宿主机对齐 + H7A3/F412ZG 实测数据]`。
- **5.5 Limitations & Failure Modes**：明确界定冻结骨干对极端远域特征漂移的表达上限、INA219 仅测活跃能耗的仪器边界、以及超大规模类别数（$K > 500$）下的 `Q7` 原型内存线性增长边界。

### Section 6: Conclusion
- `[TODO: 待补齐 F412ZG + INA219 实测后收束定稿]`
