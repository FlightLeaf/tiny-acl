# TinyACL 论文逻辑骨架（Paper Skeleton — 基于 `tech-paper-template` 规范，v2.1 审稿定稿版）

> **课题名称**：TinyACL — 面向物理 ≤256 KB 裸机 MCU 的低内存解析式持续学习系统与实证研究
> **v2.1 关键修订**：
> 1. 全面吸收经独立一手核验的审稿意见：采用 **Iso-Byte（同解析字节预算 ~90–100 KB）** 实验架构；删去 Cortex-M4F/M7 硬件不存在的 `Compute = FP16`；将 NOR Flash 持久化修正为 **双扇区 A/B Ping-Pong** 并报告扇区擦除次数；补齐 **Paissan et al. (CVPRW 2024)** 与 **LoRanPAC / CORE-ACL / O-FSCIL / DS-AL / ACIL** 完整谱系；
> 2. 经一手核验保留正确硬件事实：**STM32F412ZG** 确为 `MCUNetV2-M4`（Lin et al., NeurIPS 2021, Sec. 4 & Table 2）实测平台，且 ST 官方手册确认 F412 **不含 CCM RAM、256 KB 为单一连续 SRAM1（`0x2000 0000`–`0x2003 FFFF`）**；多 bank 拆分报告适用于跨核对照板 **STM32H7A3**；
> 3. **逻辑与实证状态声明**：`Logic consistency: PASS. Empirical validation: PENDING (E0).`
>
> **目标顶会**：**MLSys（首选）/ ACM SenSys / IEEE DATE / DAC-ICCAD**

---

## 第一部分：`tech-paper-template` 顶层逻辑蓝图与一致性审计

### 1. Paper-Type Positioning（论文类型定位）
- **Type**：**Technique / Systems & Measurement Paper（嵌入式软硬协同系统与实证研究）**
- **Rationale**：由于服务器级低秩与方差恢复解析持续学习已被 LoRanPAC（ICLR 2025）与 CORE-ACL（arXiv:2611.23040）覆盖，本文的核心贡献定位于 **物理 ≤256 KB 裸机 MCU 尺度下的 Iso-Byte 宽度—秩帕累托实证、条件数触发自适应阻尼解耦 FPU 求解引擎，以及真实物理 ≤256 KB 单片机全栈部署与功耗/擦写寿命实测**。

### 2. Thinking Template（七格核心逻辑链）

| Stage | Content（核心逻辑内容） |
| :--- | :--- |
| **Research background** | 物理片上 SRAM ≤256 KB 的微控制器（MCU）广泛部署于工业检测、穿戴医疗与物联网终端，面临非平稳类别新增与域漂移挑战。近年来，MCUNetV2 [1] 与 TTE [2] 推进了 256 KB 内推理与单任务稀疏微调，O-FSCIL [3]（GAP9, 60 mW, 12 mJ/新类）与 Paissan et al. [4]（CVPRW 2024, RISC-V MCU 结构化稀疏反传 + 潜空间回放）迈出了 MCU 类增量学习的关键一步，而 ACIL [5]、RanPAC [6]、DS-AL [7]、GACL [8]、LoRanPAC [9] 与 CORE-ACL [10] 建立起免反传、零回放的解析式持续学习（ACL）理论体系。 |
| **Limitation 1** | 现有 MCU 端上学习方案存在明显三角短板：稀疏反传微调（TTE [2]）面向单任务静态图缺乏防遗忘机制；压缩/潜空间回放方案（LifeLearner [11]、Paissan et al. [4]）仍需存储历史样本/潜特征并执行迭代反传，带来隐私风险与较高更新能耗；已部署的单片机原型类增量方案（O-FSCIL [3]）不建模特征间二阶协方差，在密集混淆类中决策边界可分性受限。 |
| **Limitation 2** | 现有内存受限解析式持续学习（LoRanPAC [9]、CORE-ACL [10]）在服务器级 ViT（$D=768, M \ge 2000$）上验证了协方差压缩，却完全未覆盖 **<256 KB MCU 极窄预算区间（$B_{\text{analytic}} \approx 90\text{–}100$ KB，$M/D \in [1, 4]$）**——在此尺度下对称协方差 $\Sigma \in \mathbb{R}^{M\times M}$ 与类互相关 $\Gamma \in \mathbb{R}^{M\times C}$ 共同锁死了宽度 $M$，现有研究尚未揭示随机投影在该区间相对无投影直连精确 RLS（$M=D$）是否依然有效。 |
| **Limitation 3** | 现有解析式持续学习均假定浮点 GPU/CPU 环境，缺乏针对商用 Cortex-M4F/M7 硬件特征（无原生 FP16 算术指令、需在 INT8/INT16 压缩存储与硬件 FP32 FPU 计算间解耦、须防范低比特存储引发的矩阵病态、且内部 NOR Flash 仅支持扇区级擦除）的裸机运行时与板级功耗实测。 |
| **Key Idea / Our Goal** | **Key Idea**：在物理 ≤256 KB SRAM 裸机 MCU 的严格 Iso-Byte（~90–100 KB 解析预算）约束下，通过系统界定“$M=D$ 无投影精确 Gram vs. 分块/秩-$q$ 近似解析”的精度—字节帕累托边界，结合 **条件数触发自适应岭阻尼的 INT8/INT16 存储 + FPU FP32 计算解耦引擎** 与 **时分静态 Arena + 双扇区 Ping-Pong 固化运行时**，实现免反传、零回放且单次更新微焦级的单片机持续学习系统。 |
| **Challenge 1** | **Iso-Byte 约束下 $\Sigma$（$M\times M$）与 $\Gamma$（$M\times C$）对宽度 $M$ 的双重挤占**：在 100 类任务与 ~90 KB 解析预算下，一旦 $M > 2C$ 则 $\Sigma$ 占绝对主导且随机特征稀疏性无法使累加后的 $\Sigma$ 变稀疏；如何在严格同字节预算内分离“随机投影增益”与“协方差近似折损”，并判定 $M/D \in [1, 4]$ 下的最优架构尚未明确。 |
| **Challenge 2** | **压缩存储下的条件数恶化与近似残余遗忘控制**：低比特（INT8/INT16）持久化 $\Sigma/\Gamma$ 会放大递推病态风险，而近似 Gram 会破坏精确联合训练等价性并引入残余遗忘，亟需低开销、可消融的片上数值稳定化机制（而非盲目使用纯低比特算术）。 |
| **Challenge 3** | **无 `malloc` 裸机部署、扇区擦写放大与三方公平评测**：须在物理 ≤256 KB MCU 上协调前向 Arena 与解析工作区的时分复用，避免逐列写 Flash 导致的扇区擦写爆炸，并在“冻结解析/原型 vs. 稀疏反传 vs. 回放”的三方帕累托下客观呈现近/远域能力边界。 |
| **Methodology topic sentence** | We present **TinyACL**, a bare-metal analytic continual learning system that co-designs iso-byte feature/covariance selection, condition-number-triggered adaptive-damping FPU Cholesky updates, and ping-pong sector-safe runtime execution for physical sub-256 KB microcontrollers. |
| **Module A (addresses Challenge 1)** | **Iso-Byte Feature & Covariance Selector（`SeedRP` / `M=D` / `Block` / `CORE-ACL` 联合预算优化）**：在精确字节账本约束下统一支持零存储 Xorshift32 流式投影、$M=D$ 直连无近似对照、分块 Cholesky 与方差恢复秩-$q$ 分解，配合 INT8 $\Gamma$ 量化实现严格 Iso-Byte 寻优。 |
| **Module B (addresses Challenge 2)** | **Condition-Triggered Decoupled-FPU Analytic Updater（`CT-QRLS`）**：持久状态以 INT16/INT8 压缩驻留 SRAM、计算严格复用 Cortex-M4F/M7 硬件 FPU（FP32，剔除硬件不存在的 FP16 算术），并在求解期嵌入 **条件数上界触发的块级自适应岭阻尼（与可选 Kahan 累加补偿）** 抑制长序列数值发散与残余遗忘。 |
| **Module C (addresses Challenge 3)** | **BareMetal-ACLR Runtime & Dual-Sector Ping-Pong Consolidation**：编译期静态时分复用前向激活 Arena 与更新工作区（零 `malloc`），按列求解分类头入 1 列 SRAM 缓冲后整批写入 **双扇区 A/B Ping-Pong NOR Flash**，保证掉电安全并将扇区擦除次数压至每任务 1 次。 |
| **Contribution 1** | 在物理 ≤256 KB MCU 对应的极窄 Iso-Byte 区间（$M/D \in [1, 4]$）首次系统界定无投影精确 RLS（$M=D$）、分块近似与方差恢复秩-$q$（CORE-ACL / LoRanPAC）的投影收益与字节成本帕累托边界，并借助超预算精确参照臂分离“投影作用”与“近似折损”（Section 3.2 & Section 5.1）。 |
| **Contribution 2** | 提出面向商用 Cortex-M4F/M7 的 **条件数触发自适应岭阻尼 + 存储/FPU 计算解耦** 解析更新内核 `CT-QRLS`，在压缩存储下稳定控制 10–20 任务及 Si-Blurry 模糊流的条件数与残余近似遗忘（Section 3.3 & Section 5.2）。 |
| **Contribution 3** | 实现裸机静态复用与双扇区 Ping-Pong 运行时 `BareMetal-ACLR`，在物理 ≤256 KB 商用 MCU（STM32F412ZG，连续 256 KB SRAM1，对齐 MCUNetV2-M4）与跨核对照板（STM32H7A3）上完成 DWT 与功耗实测，建立与 O-FSCIL、Paissan et al.、LifeLearner、TTE 的三方帕累托基准（Section 3.4 & Section 5.3–5.4）。 |

### 3. Self-Consistency Checks（四项逻辑自洽性检查）
- **Check 1 (Limitations → Key Idea)**：**PASS**
- **Check 2 (Key Idea → Challenges)**：**PASS**
- **Check 3 (Challenges → Methodology)**：**PASS**
- **Check 4 (Methodology → Contributions)**：**PASS**
- **状态标注**：`Logic consistency: PASS. Empirical validation: PENDING (E0).`

---

## 第二部分：完整论文章节骨架与核心写作逻辑（带 Placeholders）

### Title（标题候选 — 按 E0 预注册门禁结果二选一）
- **分支 A（Iso-Byte 投影近似组显著胜出 `A0`）**：`TinyACL: Memory-Budgeted Analytic Continual Learning on Sub-256KB Bare-Metal Microcontrollers`
- **分支 B（`A0: M=D` 直连精确 RLS 胜出）**：`Less Is More Under 256KB SRAM: Rethinking Random Projections for Analytic Continual Learning on Microcontrollers`
- **最终定稿标题**：`[TODO: 依据 E0 实测 95% CI 结论确定]`

### Abstract（摘要）
- **写作逻辑**：物理 ≤256 KB MCU 持续学习内存/能耗墙 → 点出服务器级解析 CL（LoRanPAC/CORE-ACL）与现有 MCU 方案（O-FSCIL/Paissan et al./TTE）在 Iso-Byte 极窄区间与二阶协方差建模上的空白 → 提出 TinyACL 系统与三大模块 → 报告真实物理 ≤256 KB MCU 的峰值 SRAM、活跃更新能耗（µJ/update）、扇区擦除次数及相对基线的三方帕累托结果（不夸大端到端推理提速，不宣称近似解等价全协方差联合训练）。
- `[TODO: 待 E0–E8 实测完成后填入精确数据]`

### Section 1: Introduction（引言 — 6 段逻辑流）
- **P1**：物理 ≤256 KB MCU 场景与 Figure 1（同框展示 `O-FSCIL`、`Paissan et al.`、`LifeLearner`、`TTE`、`CORE-ACL`、`TinyACL` 的 Peak SRAM / µJ-per-Update vs. AIA 帕累托）。
- **P2**：精准对比三族现有路线局限（严格映射 Limitations 1–3）。
- **P3**：提出 Iso-Byte 视角下的 Key Idea。
- **P4**：引出三大核心技术挑战（Challenges 1–3）。
- **P5**：概述 TinyACL 与物理板级实测关键发现 `[TODO]`。
- **P6**：与 Thinking Template 严格一致的 3 条中性、可核验贡献清单。

### Section 2: Related Work（相关工作 — 规范化完整谱系）
- **2.1 TinyML Inference & On-Device Training**：MCUNetV2（Lin et al., NeurIPS 2021）、StreamNet++（Hsu et al., ACM TECS 2025）、AdaptQNet（Sun et al., ACM MobiCom 2025）、TTE（Lin et al., NeurIPS 2022）、PockEngine（Zhu et al., MICRO 2023）。
- **2.2 Continual Learning on Microcontrollers**：**O-FSCIL**（Wibowo et al., IEEE DATE 2024, 60 mW GAP9, 12 mJ/类量化原型）、**Paissan et al.**（CVPRW 2024, RISC-V MCU 结构化稀疏反传 + 潜空间回放）、LifeLearner（Kwon et al., ACM SenSys 2023, 压缩回放）、Rüb et al.（arXiv:2409.07114, 2024, 数据集蒸馏）、TinyTTA（Jia et al., NeurIPS 2024, STM32H747 无监督 TTA）、Hyb-Learn（Zhang et al., DAC 2024, RRAM/SRAM）。
- **2.3 Analytic & Backprop-Free Continual Learning**：**ACIL**（Zhuang et al., NeurIPS 2022）、RanPAC（McDonnell et al., NeurIPS 2023）、**DS-AL**（Zhuang et al., AAAI 2024）、GACL（Zhuang et al., NeurIPS 2024）、**LoRanPAC**（Peng et al., ICLR 2025）、**CORE-ACL**（arXiv:2611.23040, 2026）、FoRo（arXiv:2509.01533, 2025）与 Bio-FO（Huang & Aminifar, MLSys 2025 — 注明实测平台为 Jetson Nano，非 MCU）。

### Section 3: Methodology（核心方法）
- **3.1 Problem Formulation & Exact Iso-Byte Memory Anatomy**：明确列出 $\Sigma$（$M\times M$ 对称打包）与 $\Gamma$（$M\times C$）精确字节公式，阐明 $M > 2C$ 时 $\Sigma$ 主导且 Top-$k$ 稀疏特征无法使累加后的 $\Sigma$ 变稀疏，定义 $B_{\text{analytic}} = B_{\text{SRAM}} - \text{Arena}_{\text{peak}} - \text{Stack}$。
- **3.2 Module A: Iso-Byte Feature & Covariance Selection**：在统一字节预算下对比 $M=D$ 直连精确 Gram、零存储 Xorshift32 `SeedRP`、分块 Cholesky 与 `CORE-ACL` 秩-$q$ 分解，配合 INT8 $\Gamma$ 量化。
- **3.3 Module B: Condition-Triggered Decoupled-FPU Updater (`CT-QRLS`)**：明确利用 Cortex-M4F（FPv4-SP）/ M7（FPv5）硬件 FP32 FPU 执行求解，仅将状态以 INT16/INT8 压缩存储（绝不使用硬件不存在的 FP16 算术）；嵌入条件数上界触发的块级自适应岭阻尼（可消融验证），诚实区分精确 $M=D$、保序分块 Cholesky 与失序秩-$q$ 的残余近似遗忘特性。
- **3.4 Module C: BareMetal-ACLR & Dual-Sector Ping-Pong Consolidation**：编译期静态 Arena 复用（零 `malloc`）；按列求解入 1 列 SRAM 缓冲后整批写入 **双扇区 A/B Ping-Pong 掉电安全 Flash**，汇报每任务扇区擦除次数；若在多域芯片（如 H7A3）部署则显式按 SRAM bank 报告最大连续 span。

### Section 4: Experimental Setup（实验设置）
- **PC 仿真端**：NVIDIA RTX 5070 Ti（PyTorch + 纯 C99 Bit-Exact 仿真器）。
- **主目标 MCU（物理 ≤256 KB）**：`[TODO: 填写新购板确切型号，首选 NUCLEO-F412ZG (STM32F412ZG, Cortex-M4F @ 100 MHz, 256 KB 连续 SRAM1 无 CCM / 1 MB Flash, 对齐 MCUNetV2-M4) 或 NUCLEO-F446RE (128 KB SRAM / 512 KB Flash)]`。
- **跨核对照 MCU（现有）**：ST NUCLEO-H7A3ZI-Q（STM32H7A3ZIT6Q, Cortex-M7 @ 280 MHz, 1.4 MB 多 bank SRAM, 2 MB Flash, `PWR_DIRECT_SMPS_SUPPLY`），仅作跨内核/主频扩展对照，按 bank 拆报峰值。
- **测量协议**：DWT 周期计时；**INA219** 串联 `IDD` 跳线（断开 ST-Link 供电），通过连续重复 **$N = 500\text{–}1000$ 次更新窗口积分 $\div N$** 精确测活跃更新 µJ/update（诚实注明 INA219 ~100 µA 分辨率不测 µA 级睡眠电流，若后续加购 **Nordic PPK2** 则补充全周期续航）；`.map` + 栈水位线内存审计。
- **基准、基线与指标**：CIFAR-100（难/中/易 3 固定序 × 3 seeds + Si-Blurry）、CORE50（远域，支撑分支 C 判定）、Google Speech Commands v2、UCI-HAR；对比基线含 `O-FSCIL`、`Paissan et al.`（文献对比/复现）、`LifeLearner-Lite`、`TTE-SparseCL`、`CORE-ACL`、`LoRanPAC` 及我们复现的轻量化头版 EWC/LwF；报告 **AIA、Last Acc、New-Task Plasticity、Residual Forgetting、Bootstrap 95% CI、Peak SRAM、Flash Sector Erases、Active µJ/Update**。

### Section 5: Results and Analysis（实验结果）
- **5.1 E0 Iso-Byte 帕累托与 `A1` 上界拆解（分离投影与近似效应）** `[TODO]`
- **5.2 三方帕累托对比（冻结解析/原型 vs. 稀疏反传 vs. 回放，覆盖近域与远域）** `[TODO]`
- **5.3 条件数触发阻尼消融与解耦存储/FPU 计算长序列稳定性（含 M4 INT4 软件解包开销实测）** `[TODO]`
- **5.4 物理 ≤256 KB MCU 全栈实测（内存、DWT 时延、INA219 窗口能耗、Ping-Pong 扇区擦除、串口灌流闭环一致性）** `[TODO]`
- **5.5 Limitations & Failure Modes** `[TODO]`

### Section 6: Conclusion（结论）
- `[TODO: 待 E0–E8 实测完成后填入精准收束段落]`
