# TinyACL 论文逻辑骨架（Paper Skeleton — 基于 `tech-paper-template` 规范）

> **课题名称**：TinyACL — 面向 <256 KB 裸机 MCU 的定点低秩解析式持续学习
> **目标硬件**：训练/仿真端 **RTX 5070 Ti (PC)**；部署端 **新购物理 ≤256 KB SRAM 裸机 MCU（如 STM32F412 / STM32F446 级）** + **现有 NUCLEO-H7A3ZI-Q（STM32H7A3ZIT6Q）跨算力对照** + **INA219 功耗采集**
> **目标顶会建议**：ACM SenSys / MLSys / NeurIPS（Edge & Systems Track）/ ACM MobiSys

---

## 第一部分：`tech-paper-template` 顶层逻辑蓝图与一致性审计

### 1. Paper-Type Positioning（论文类型定位）
- **Type**：**Technique Paper（技术方法与系统协同类论文）**
- **Rationale**：论文以“将闭式解析持续学习压缩为可在 <256 KB 裸机 MCU 上运行的零存储流式投影 + 定点/混合精度低秩递推更新”这一核心技术机制（Key Idea）驱动全文叙事，并将“<256 KB 零回放、抗遗忘端侧持续学习”作为落地目标桥梁。

### 2. Thinking Template（七格核心逻辑链）

| Stage | Content（核心逻辑内容） |
| :--- | :--- |
| **Research background** | 部署于工业监测、穿戴医疗与无人值守物联网的微控制器（MCU，典型片上 SRAM ≤256 KB、Flash ≤1–2 MB）面临持续的环境与任务分布演化，亟需在不上传隐私数据、不依赖云端重训的前提下实现本地持续学习（Edge Continual Learning）。近年来，MCUNetV2 [1] 与 TTE [2] 实现了 256 KB 内的推理与单任务稀疏微调，而 RanPAC [3] 与 GACL [4] 证明了基于冻结特征底座的解析式持续学习可在无需回放样本的情况下消除灾难性遗忘。 |
| **Limitation 1** | 现有 MCU 端上训练系统（如 TTE [2]）依赖编译期固化的静态稀疏反向图且面向单一下游任务微调，在顺序多任务流上缺乏防遗忘机制，且反向传播激活缓存与频繁参数改写受限于极小 SRAM 与 NOR Flash 擦写寿命。 |
| **Limitation 2** | 现有嵌入式持续学习回放方案（如 LifeLearner [5]）仍需在片上存储压缩历史样本并执行多轮迭代梯度更新，带来额外的存储与能耗负担，且在隐私敏感场景下留存历史样本存在合规风险。 |
| **Limitation 3** | 现有零回放解析式持续学习方法（如 RanPAC [3]、GACL [4]）虽在理论上实现了免反传与等价联合训练的抗遗忘特性，但其高维随机投影权重与 $O(M^2)$ 浮点自相关矩阵求逆需数十至数百 MB 内存，完全无法装入 <256 KB 裸机 MCU。 |
| **Key Idea / Our Goal** | **Key Idea**：在只读 Flash 中冻结轻量化量化（INT8/INT4）骨干网络，通过按块动态重算的零权重存储结构化随机投影与低秩/分块定点数递推最小二乘（RLS）更新，将闭式解析持续学习的峰值工作内存压入 <256 KB 裸机 SRAM，在不依赖反向传播与历史样本回放的前提下消除端侧灾难性遗忘。 |
| **Challenge 1** | **高维随机投影的存储墙**：解析式持续学习依赖将轻量骨干的紧凑特征升维至 $M$ 维（典型 $M \in [512, 4096]$）以恢复线性可分性，朴素稠密投影矩阵 $W_p \in \mathbb{R}^{d \times M}$ 会直接耗尽 MCU 的 SRAM 或大幅挤占 Flash。 |
| **Challenge 2** | **自相关矩阵求逆的平方级内存与低比特数值崩塌**：维护与递推更新 $M \times M$ 逆自相关矩阵 $R \in \mathbb{R}^{M \times M}$ 需要 $O(M^2)$ 内存，且在 INT8/INT4 骨干特征与低精度定点/半精度算术下，传统 Woodbury 递推极易出现矩阵病态、特征值坍缩或误差累积。 |
| **Challenge 3** | **裸机 MCU 端侧内存碎片、时延与闪存擦写寿命约束**：即使算法内存理论达标，缺乏面向裸机编译期的静态 Arena 规划与闪存持久化协议仍会导致前向推理缓冲区与解析更新缓冲区叠加溢出 256 KB，并因频繁写 Flash 缩短设备寿命。 |
| **Methodology topic sentence** | We present **TinyACL**, a backprop-free, exemplar-free continual learning system that executes streaming structured projections and numerically stable low-rank fixed-point analytic updates within a strict 256 KB bare-metal MCU SRAM budget. |
| **Module A (addresses Challenge 1)** | **SeedRP（零存储流式结构化随机投影）**：利用确定性伪随机种子（PRNG）与分块 Rademacher / Hadamard 结构化算子在寄存器与极小临时缓冲内按需生成投影列，将投影矩阵的常驻存储开销压缩至 $O(1)$。 |
| **Module B (addresses Challenge 2)** | **LowRank-QRLS（数值稳定的低秩/分块定点递推解析更新）**：将 $M \times M$ 自相关逆矩阵重构为低秩（秩 $r \ll M$）或分块对角 Cholesky 因子分解结构，结合动态量化缩放与自适应岭正则（Tikhonov Damping）维持低精度递推的条件数稳定性，将状态内存从 $O(M^2)$ 降至 $O(M \cdot r)$ 或 $O(M \cdot b)$。 |
| **Module C (addresses Challenge 3)** | **BareMetal-ACLR（裸机生命周期复用运行时与零磨损持久化）**：在编译期将冻结骨干的前向激活 Arena 与解析更新状态缓冲按时间片复用并严格封顶于 <256 KB SRAM，仅在任务巩固节点将 KB 级紧凑分类头落盘至 NOR Flash。 |
| **Contribution 1** | 提出面向超受限裸机 MCU 的免反传、零回放解析式持续学习框架 **TinyACL**，通过 **SeedRP** 消除高维随机投影存储开销（Section 3.2）。 |
| **Contribution 2** | 设计低秩/分块定点递推更新算法 **LowRank-QRLS**，在理论与数值层面解决低比特量化特征与低精度矩阵求逆下的内存爆炸与数值发散难题（Section 3.3）。 |
| **Contribution 3** | 实现面向 Cortex-M 裸机环境的静态内存复用运行时 **BareMetal-ACLR**，在物理 <256 KB SRAM 商用 MCU 上完成端到端部署，并通过 DWT 与 INA219 实测验证内存、时延、能耗与抗遗忘综合优势（Section 3.4 & Section 5）。 |

### 3. Self-Consistency Checks（四项逻辑自洽性检查）
- **Check 1 (Limitations → Key Idea)**：**PASS**（Limitation 1 反向传播与遗忘、Limitation 2 回放存储与隐私、Limitation 3 解析矩阵 $O(M^2)$ 内存墙，全部被 Key Idea 的“冻结量化骨干 + 零存储投影 + 低秩定点解析更新”精准一一回应）。
- **Check 2 (Key Idea → Challenges)**：**PASS**（三条挑战均直接诞生于将 Key Idea 朴素落地到 <256 KB MCU 的物理阻碍：投影占内存、求逆 $O(M^2)$ 且低精度不稳、推理与更新 Arena 叠加溢出与 Flash 损耗，无臆造挑战）。
- **Check 3 (Challenges → Methodology)**：**PASS**（Challenge 1 → Module A `SeedRP`；Challenge 2 → Module B `LowRank-QRLS`；Challenge 3 → Module C `BareMetal-ACLR`，严格 1-to-1 映射，无孤儿模块）。
- **Check 4 (Methodology → Contributions)**：**PASS**（三大贡献完整覆盖全部三个方法模块与端侧实测系统验证，且均绑定到明确章节号，无过度承诺）。

### 4. Severity Summary & Next Suggested Skill
- **Severity summary**：`0 CRITICAL, 0 MAJOR, 0 MINOR`（逻辑链闭环完整，已就绪进入实验验证与写作阶段）。
- **Next suggested skill**：待 `experiment_matrix.md` 的 Host 门禁（G0–G4）核心数值结果出炉后，调用 `intro-drafter` 生成高质量英文 Introduction 段落，并配合 `figure-designer` 设计 Figure 1（动机对比图）与 Figure 2（TinyACL 系统架构图）。

---

## 第二部分：完整论文章节骨架与核心写作逻辑（带 Placeholders）

### Title（标题候选）
- **候选 1（推荐，突出硬约束与核心机制）**：`TinyACL: Fixed-Point Low-Rank Analytic Continual Learning on Sub-256KB Bare-Metal Microcontrollers`
- **候选 2（突出无反传与无回放范式）**：`Backprop-Free and Exemplar-Free Continual Learning Under 256KB SRAM via Low-Rank Quantized Analytic Updates`
- **最终定稿标题**：`[TODO: 确定最终英文标题与项目简称]`

---

### Abstract（摘要 — 5 句紧凑结构）
- **核心写作逻辑**：事实开场（MCU 硬件红线与非平稳需求）→ 现有矛盾（端上反传易遗忘且耗内存，云端解析 CL 需数百 MB 矩阵）→ 核心方法（一句话提出 TinyACL 及其三大模块）→ 关键量化结果（5070 Ti 仿真精度/遗忘 + 物理 <256 KB MCU 内存/时延/INA219 能耗）→ 领域意义。
- **Draft Placeholder**：
  > Deploying continual learning on microcontroller units (MCUs) with under 256 KB SRAM is bottlenecked by catastrophic forgetting, prohibitive backpropagation memory, and replay-buffer overhead. While recent analytic continual learning (ACL) achieves exemplar-free, near-forgetting-free updates via closed-form matrix algebra, its dense random projections and $O(M^2)$ floating-point matrix inversions demand tens to hundreds of megabytes of memory. We present **TinyACL**, a backprop-free and exemplar-free continual learning framework tailored for sub-256 KB bare-metal MCUs. TinyACL pairs a frozen quantized (INT8/INT4) backbone in read-only Flash with (1) *SeedRP*, a zero-storage streaming structured random projection; (2) *LowRank-QRLS*, a numerically stable low-rank/block-diagonal fixed-point recursive least-squares updater; and (3) *BareMetal-ACLR*, a compile-time memory-reusing runtime with wear-aware Flash consolidation. Evaluated across `[TODO: N]` sequential benchmarks (`[TODO: CIFAR-100 / CORE50 / KWS / HAR]`) and deployed on `[TODO: 目标 <256 KB MCU 型号]` (and cross-validated on STM32H7A3ZIT6Q), TinyACL reduces peak training SRAM to `[TODO: XX.X]` KB (`[TODO: X.X]×` smaller than `[TODO: Baseline]`), achieves `[TODO: XX.X]%` average incremental accuracy with `[TODO: X.X]%` forgetting, executes each on-device update in `[TODO: XX.X]` ms at `[TODO: XX.X]` µJ measured via INA219, and extends NOR Flash endurance by `[TODO: XX]×`.

---

### Section 1: Introduction（引言 — 6 段逻辑流）
- **Paragraph 1（背景与具象场景）**：直接以具体硬件数字开篇（商用 Cortex-M MCU 仅有 ≤256 KB SRAM、≤1–2 MB Flash 与毫瓦级电池预算），举例工业异常检测、穿戴医疗或关键词识别部署后遇到的非平稳新类别/域演化，引出 Figure 1（对比传统回放/稀疏反传 vs. 云端解析 CL vs. TinyACL 在 SRAM 与遗忘率上的位置）。
  - `[TODO: 补充 Figure 1 动机对比图与具体场景案例]`
- **Paragraph 2（现有工作局限）**：精准剖析三类现有路线的结构性局限——（a）静态推理优化（MCUNetV2、StreamNet++、AdaptQNet）冻结权重无法适应；（b）端上反传与压缩回放（TTE、LifeLearner）仍背负编译图刚性/灾难性遗忘或历史样本存储隐私风险；（c）闭式解析持续学习（RanPAC、GACL）消除遗忘却撞上 $O(M^2)$ 浮点内存墙。
  - `[TODO: 插入本地与前沿实证数字，如 TTE 141–173 KB 但单任务无抗遗忘、GACL M=4096 需 ~64 MB FP32]`
- **Paragraph 3（核心思想 Key Idea）**：一针见血抛出本论文的 Key Idea——能否在 <256 KB 裸机 MCU 上完全抛弃反向传播与回放缓冲区，将闭式解析持续学习压缩至几十 KB 定点/低秩状态空间？
- **Paragraph 4（三大核心技术挑战）**：顺理成章引出 Challenge 1（高维投影存储墙）、Challenge 2（$O(M^2)$ 矩阵求逆内存与低比特数值发散）、Challenge 3（裸机推理/更新 Arena 叠加与 Flash 擦写损耗）。
- **Paragraph 5（方案概述 Solution Overview）**：简要介绍 **TinyACL** 及三大模块（`SeedRP`、`LowRank-QRLS`、`BareMetal-ACLR`）如何逐一击破上述挑战，并概述 5070 Ti 仿真与物理 <256 KB MCU + INA219 真机验证结果占位。
  - `[TODO: 填入核心量化结果摘要]`
- **Paragraph 6（贡献清单 Contributions）**：列出与 Thinking Template 严格对应的 3 条贡献，每条标注所在章节号。

---

### Section 2: Related Work（相关工作 — 3 个主题聚类，采用句内跨文献对比）
- **2.1 Memory-Efficient TinyML Inference and On-Device Training**：对比 MCUNetV2（分块推理）、StreamNet++（流式复用）、AdaptQNet（异构 FPU 混合精度）、TTE（256 KB 实量化稀疏反传）与 PockEngine（编译优先稀疏微调）——指出其共同盲区在于静态离线图或单任务无抗遗忘。
- **2.2 Continual Learning Under Resource Constraints**：对比轻量化正则（EWC/LwF）、压缩回放与蒸馏（LifeLearner、Rüb et al. 数据集蒸馏）、无监督测试时适应（EcoTTA、MECTA、TinyTTA）以及软硬协同（DaCapo、Hyb-Learn）——说明本工作在零回放、类增量抗遗忘与通用商用 MCU 落地上的独特位置。
- **2.3 Analytic and Backprop-Free Continual Learning**：对比 ACIL、RanPAC、GACL、Bio-FO 与 FoRo——明确指出解析式学习在无回放类增量上具备最强数学保障，但面向 <256 KB 定点裸机 MCU 的低秩化、流式化与数值稳定化此前仍属空白。
  - `[TODO: 补全完整文献对比表 Table 1（按是否需反传、是否需回放、SRAM 量级、抗遗忘能力、硬件平台对比）]`

---

### Section 3: Methodology（核心方法 — 重点展开定点低秩解析式算法设计）

- **3.1 Problem Formulation & Analytic CL Preliminaries（问题形式化与解析预备）**
  - **写作逻辑**：定义裸机 MCU 上的顺序类增量学习流 $\mathcal{D}_1, \dots, \mathcal{D}_T$（含类别均衡 CIL 与混合不均衡 GCIL 设定），硬约束：$\text{SRAM}_{\text{peak}} \le B_{\text{SRAM}}$（如 256 KB / 128 KB），$\text{Flash}_{\text{total}} \le B_{\text{Flash}}$，零原始样本留存。
  - 给出标准闭式岭回归与 Woodbury 递推更新公式，显式暴露朴素实现的内存瓶颈 $\text{Mem}_{\text{naive}} = dM + M^2 + MK$（其中 $d$ 为冻结骨干输出维度，$M$ 为投影扩展维度，$K$ 为类别数）。
  - `[TODO: 给出完整公式 (1)–(4) 及朴素内存与 TinyACL 内存复杂度对比表]`

- **3.2 Module A: SeedRP — Zero-Storage Streaming Structured Random Projection（解决 Challenge 1）**
  - **写作逻辑**：说明为何不能直接丢弃投影层（轻量 INT8 CNN 输出维度 $d$ 较小且表征线性可分性弱，升维至 $M$ 是解析分类器高精度的前提）。
  - **核心设计**：
    1. 采用 **分块结构化符号/二值投影矩阵**（如基于轻量 Xorshift32 / LFSR 伪随机种子生成的 Rademacher $\{\pm 1\}$ 矩阵或 Walsh-Hadamard 变换块），仅在 Flash 存储 4 字节初始种子与尺度因子，零权重常驻存储。
    2. **流式按块计算（Tile-wise Projection）**：每次仅生成尺寸为 $b$ 的特征子块 $z_j = \sigma(P_j(\text{seed}_j) \cdot f_{\text{int8}}(x)) \in \mathbb{R}^b$，直接喂入后续分块解析更新器后即覆写临时缓冲，将投影临时 SRAM 压至 $O(b)$。
  - `[TODO: 补充 SeedRP 数学定义、与高斯稠密投影的 Johnson-Lindenstrauss 保距误差分析占位]`

- **3.3 Module B: LowRank-QRLS — Numerically Stable Low-Rank Fixed-Point Analytic Update（解决 Challenge 2 — 本文核心算法章节）**
  - **写作逻辑**：逐层推导如何把 $O(M^2)$ 浮点逆自相关矩阵压进数十 KB SRAM，同时防止低比特特征与低精度运算导致的数值发散。
  - **核心设计（三层协同）**：
    1. **结构化压缩自相关表示（双方案可配置消融）**：
       - **方案 B1（分块对角解析更新 Block-Diagonal RLS）**：将 $M$ 维流式投影特征划分为 $G = M / b$ 个相互解耦的 $b$ 维子块（例如 $M=1024, b=32 \Rightarrow G=32$），仅维护 $G$ 个 $b \times b$ 局部逆自相关块 $R_g \in \mathbb{R}^{b \times b}$，内存从 $M^2$ 骤降至 $M \cdot b$（缩减 $G = M/b$ 倍），并引入轻量跨块原型校准项弥补块间相关损失。
       - **方案 B2（低秩近似 + 对角补偿 Low-Rank + Diagonal / Nyström RLS）**：将特征自相关矩阵近似为 $A \approx D + U \Sigma U^\top$（秩 $r \ll M$），利用扩展 Woodbury 恒等式在 $O(M \cdot r)$ 空间内完成增量奇异值/因子更新，系统研究不同秩 $r \in \{8, 16, 32, 64, 128\}$ 下的精度—内存权衡。
    2. **定点量化感知数值稳定化（Fixed-Point / Mixed-Precision Stabilization）**：
       - 剖析 INT8/INT4 骨干特征进入 RLS 后动态范围收缩与量化噪声引发的条件数恶化机理。
       - 设计 **平方根 Cholesky / UD 分解递推** 替代直接 Woodbury 减法更新（保证半正定性永不破坏，杜绝低比特舍入导致负特征值发散），并结合 **动态块指数缩放（Block Floating-Point / Q15-Q31 混合累加）** 与 **自适应岭正则阻尼 $\lambda_{\text{adapt}}$**（针对已暴露类/未暴露类参考 GACL 暴露类标签增益思想进行平衡校准）。
    3. **精度—内存理论复杂度边界**：给出 `TinyACL` 随 $(M, r, b, \text{bits})$ 变化的精确 SRAM 公式与误差上界分析。
  - `[TODO: 写入 Algorithm 1 (LowRank-QRLS 伪代码)、误差界引理/推导占位、以及与 FP32 全秩 GACL 的逐项复杂度表]`

- **3.4 Module C: BareMetal-ACLR — Static Arena Reuse & Wear-Aware Flash Consolidation（解决 Challenge 3）**
  - **写作逻辑**：展示算法如何在物理 <256 KB 裸机 MCU 上跑出零动态内存分配（zero-`malloc`）、确定性内存上限与低闪存磨损。
  - **核心设计**：
    1. **前向—更新时分 Arena 复用（Time-Multiplexed Static Arena）**：由于冻结骨干前向推理与末层解析更新严格串行发生，编译期静态规划使骨干层激活缓冲（兼容 MCUNetV2 分块推理或 CMSIS-NN 逐层缓冲）与 `LowRank-QRLS` 临时工作区重叠复用，总峰值 SRAM 等于 $\max(\text{SRAM}_{\text{fwd}}, \text{SRAM}_{\text{upd\_scratch}}) + \text{SRAM}_{\text{state}}$。
    2. **CMSIS-DSP / FPU 算子特化**：针对 Cortex-M4F / Cortex-M7 的 DSP SIMD 与单精度 FPU 指令优化分块矩阵—向量乘与 Cholesky 递推内核。
    3. **磨损感知闪存持久化（Wear-Aware Consolidation）**：在线流式样本更新全部在 SRAM 完成（零 Flash 写操作），仅在任务边界或能量安全窗口将紧凑分类头 $W_{\text{cls}}$（仅数 KB）与压缩充分统计量顺序轮换写入 NOR Flash 保留扇区，对比常规权重更新将 Flash 擦写次数降低数个数量级。
  - `[TODO: 插入 Figure 2 系统架构图与 Figure 3 片上 SRAM 静态布局（Memory Map）示意图]`

---

### Section 4: Experimental Setup（实验设置）
- **核心写作逻辑**：透明交代双端硬件平台、工具链、测量仪器、数据集流协议与所有对标基线，杜绝“仿真与真机脱节”（吸取此前本地文献库的教训）。
- **4.1 Dual-Platform Hardware & Measurement Setup**：
  - **PC 训练与仿真端**：配备 **NVIDIA RTX 5070 Ti** GPU（PyTorch + 自定义 C Bit-Exact 定点仿真器），用于轻骨干预训练、INT8/INT4 量化、基线复现与 Rank/位宽大网格扫描。
  - **MCU 端侧部署平台**：
    - **主目标板（物理 <256 KB SRAM）**：`[TODO: 填写新购物理 ≤256 KB SRAM 开发板确切型号，如 STM32F412ZG (256 KB SRAM / 1 MB Flash) 或 STM32F446RE (128 KB SRAM / 512 KB Flash)]`。
    - **跨平台对照板（现有）**：**ST NUCLEO-H7A3ZI-Q**（STM32H7A3ZIT6Q，Cortex-M7 @ 280 MHz，FPU/MPU/DSP，2 MB Flash，1.4 MB 物理 SRAM，严格保持 `PWR_DIRECT_SMPS_SUPPLY`），用于跨架构/跨主频扩展性验证。
  - **测量仪器与方法**：时延采用 Cortex-M 片上 **DWT 周期计数器**（100% 周期精确）；能耗采用 **INA219** 串联 MCU 供电跳线（`IDD`）实测电压/电流积分计算 µJ/样本；内存采用编译器 `.map` 与栈水位线（stack watermark）双重审计。
- **4.2 Datasets & Continual Learning Protocols**：
  - 覆盖视觉与非视觉多模态轻量流：`[TODO: 最终勾选 3–4 个核心基准，建议 CIFAR-100 (10/20 tasks)、CORE50 (NC/NI)、Google Speech Commands v2 (KWS-CL)、UCI-HAR (Sensor-CL)]`，包含标准类增量（CIL）与不均衡模糊流（Si-Blurry / GCIL）。
- **4.3 Baselines & Evaluation Metrics**：
  - **算法与系统基线**：Full-Rank FP32 **GACL**（解析上界）、**RanPAC**、轻量化 **EWC**、轻量化 **LwF**、压缩回放 **LifeLearner**、稀疏微调 **TTE**（代表 MCU 端上反传基线）、静态冻结推理下界（Lower Bound）与联合训练上界（Joint Upper Bound）。
  - **评价指标**：Average Incremental Accuracy (AIA)、Last-Task Accuracy、Average Forgetting / Backward Transfer (BWT)、Peak SRAM (KB)、Flash Footprint (KB)、Update & Inference Latency (ms)、Energy per Inference / Update (µJ)、Bit-Deviation (PC vs. MCU)。

---

### Section 5: Results and Analysis（实验结果与深度分析）
- **核心写作逻辑**：所有结果严格按“先回答主声明 → 再拆解核心消融 → 再落板真机硬件指标 → 最后坦诚边界与失败案例”展开，对应 `experiment_matrix.md` 中的 `E1–E8`。
- **5.1 Main Continual Learning Performance（对应 E2）**：展示 TinyACL vs. EWC / LwF / LifeLearner / TTE / GACL 在各基准上的精度—遗忘—内存全景主表（Table 2）与随任务推进的准确率演化折线图（Figure 4）。
  - `[TODO: 填入 Table 2 主对比结果与核心提升倍数]`
- **5.2 Sensitivity to Low-Rank Dimension ($r$) and Projection Width ($M$)（对应 E3）**：展示秩 $r$ 与分块尺寸 $b$ 扫描曲线（Figure 5），揭示“极小拐点秩 $r^*$ 即可逼近全秩解析上界”的关键发现，绘制精度–SRAM 帕累托前沿。
  - `[TODO: 填入 Rank 消融曲线与拐点分析]`
- **5.3 Fixed-Point Quantization Impact & Numerical Stability Analysis（对应 E4）**：定量拆解 INT8 vs. INT4 骨干量化损失、以及 Q15/Q31 vs. FP16/FP32 递推更新的精度差异与条件数曲线（Figure 6），验证 Cholesky/UD 稳定化对防止长序列发散的决定性作用。
  - `[TODO: 填入定点量化掉点表 Table 3 与长序列条件数对比图]`
- **5.4 On-Device MCU Deployment: Memory, Latency, Energy & Flash Endurance（对应 E5–E8）**：
  - 展示物理 <256 KB MCU 与 NUCLEO-H7A3ZI-Q 上的实测 `.map` 内存剖面（证明 `<256 KB` / `<128 KB`）、DWT 实测推理与增量更新毫秒时延、INA219 实测 µJ 能耗与电池续航推算（Table 4 & Figure 7）。
  - 展示板端串口灌流闭环实测精度与 5070 Ti C 仿真器逐比特一致性误差，以及 NOR Flash 擦写寿命对比。
  - `[TODO: 填入板级实测表 Table 4 与能耗分解柱状图]`
- **5.5 Ablation Study & Failure-Mode / Limitations Analysis**：
  - 模块级消融（去 `SeedRP`、去 Cholesky 稳定化、去 Arena 复用）。
  - **坦诚局限性（F10 预防）**：定量刻画在极端远域迁移（特征底座失效）下的性能天花板，以及超高类别数下分类头线性增长的内存边界，指明未来结合轻量旁路微调的方向。

---

### Section 6: Conclusion（结论）
- **核心写作逻辑**：简练收束核心问题、回顾 TinyACL 的三大技术机制与关键实证结论（不引入新证据），并以“免反传低秩定点解析范式为超低功耗物联网赋予终身演化能力”收尾。
- `[TODO: 待全部实验定稿后填入 120–150 词精准总结段落]`

---

## 附录：骨架引用索引（供写作阶段展开）
- `[1]` Lin et al., *MCUNetV2: Memory-Efficient Patch-based Inference for Tiny Deep Learning*, NeurIPS 2021.
- `[2]` Lin et al., *On-Device Training Under 256KB Memory (TTE/QAS)*, NeurIPS 2022 / arXiv 2024.
- `[3]` McDonnell et al., *RanPAC: Random Projections and Pre-trained Models for Continual Learning*, NeurIPS 2023.
- `[4]` Zhuang et al., *GACL: Exemplar-Free Generalized Analytic Continual Learning*, NeurIPS 2024.
- `[5]` Kwon et al., *LifeLearner: Hardware-Aware Meta Continual Learning System for Embedded Computing Platforms*, ACM SenSys 2023.
