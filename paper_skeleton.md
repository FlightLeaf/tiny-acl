# TinyACL 论文逻辑骨架（Paper Skeleton — Phase P4 & Gate R56-A/B/C/D3 全闭环定稿版）

> **更新日期**：2026-12-21（100% 对齐 [`paper_assets/tables/tables_auto.md`](paper_assets/tables/tables_auto.md)、[`paper_assets/references_r56_verified.bib`](paper_assets/references_r56_verified.bib)、[`docs/phase4_stage_report.md`](docs/phase4_stage_report.md)、[`docs/phase3_stage_report.md`](docs/phase3_stage_report.md)、[`docs/board_f412_results.md`](docs/board_f412_results.md) 与 [`docs/board_h7a3_results.md`](docs/board_h7a3_results.md) 唯一事实真源）  
> **主选标题**：*Quantization-Aware Fixed-Point Streaming LDA for Continual Learning on Sub-256 KB Bare-Metal Microcontrollers*  
> **备选标题**：*TinyACL: Cumulative Quantization-Noise-Aware Streaming Second-Order Continual Learning on Sub-256 KB Microcontrollers*  
> **投稿定位**：**Algorithm–Numerical–Hardware Co-Design**（定点数值理论 + 裸机系统双核心并重）；首选 **ESWEEK 2027 (CODES+ISSS → ACM TECS)** 或 **ICCAD 2027**（后续扩投 **IEEE TCAD** [CCF-A]；若单发 CCF-A 期刊亦可直投 **IEEE TCAD**）。

---

## 第一部分：核心逻辑蓝图

### 1. Paper-Type Positioning & Core Thesis
- **Type**：**Numerical–Storage–Hardware Co-Design & Silicon Systems Study**（系统品牌名保留 `TinyACL`，方法范式显式定位为 **Fixed-Point Streaming Linear Discriminant Analysis [LDA]**，共享类内协方差 MLE $\hat{\Sigma}_b = \tilde{S}^{(b)}/N$ + 等类先验 $\pi_c = 1/K$）。
- **Core Thesis（一句话核心命题）**：在物理 SRAM ≤256 KB、零 `malloc`、无原生 FP16 算术的商用裸机 MCU 上，冻结极小 INT8 骨干上的二阶流式持续学习能否无调参稳定运行，关键在于收缩项是否准确刻画**顺序多步重量化累积的随机矩阵底噪**。本文推出仅增 `+4 B` 标量的**累积 Wigner 收缩（`QA-OAS-Cum`）**，在零自由参数 $c_q'=1.0$ 下实现全 10 轨 `0 / 1,056` 经验零初始失败与跨位宽免调参可移植性，并落地一套零 `malloc`、零 W-RAM 撕裂安全 Flash XIP 的纯 C99 裸机引擎，在 `STM32F412ZG`（256 KB SRAM1）与 `STM32H7A3ZI-Q` 上完成双平台硅验证。
- **E0 线性 RP 证伪的客观边界**：作为 **Section 3.1 设计空间动机**（严格限定在“冻结极小骨干 + 固定线性随机投影 + `<256 KB` 预算”区间内，不反驳 MiB 级如 `CORE-ACL` 或非线性如 `RanPAC`；远域 CORe50 Branch C 尚未执行）。核心同级二阶竞争对手为 **Deep SLDA**（Hayes & Kanan, CVPRW 2020，主表报原论文默认 $\epsilon=10^{-4}$，归因节补入无泄漏 Task-0 5 折 `Base-CV` 调优强基线）与 **FeCAM-Shared**（Goswami et al., NeurIPS 2023 的共享协方差受限复现），**O-FSCIL†**（Wibowo et al., IEEE DATE 2024，简化冻结特征余弦原型头）作为最低 SRAM（`56–95 KB`）一阶参照。

### 2. Thinking Template（七格核心逻辑链）

| Stage | Content（核心逻辑内容） |
| :--- | :--- |
| **Research background** | 物理片上 SRAM ≤256 KB 的微控制器（如 `ST NUCLEO-F412ZG`，`STM32F412ZGT6 @ 100 MHz`，256 KB 连续 SRAM1，1 MB 单 Bank Flash [ST DS11139 / RM0402]）广泛应用于端侧感知。既有文献（26 篇 2023–2026 综述见 [`literature_review_2023_2026_key_works.md`](docs/literature_review_2023_2026_key_works.md)）沿三条资源档位分叉：MCU 回放/稀疏梯度系统（LifeLearner、O-FSCIL、TinyTrain、Structured Sparse BP）、MiB–GB 级服务器端解析 CL（FeCAM、RanPAC、DS-AL、GACL、LoRanPAC、CORE-ACL、TESSAL）以及低比特线性代数数值分析（Zhang & Lyashev 2024、Scott & Tůma 2024、Osinsky et al. 2024），尚缺面向 ≤256 KB 裸机 MCU 的定点二阶流式 LDA 软硬件闭环。 |
| **Limitation 1（一阶原型在零重叠迁移与跨说话人音频上的表达瓶颈）** | 一阶余弦原型方案（如 `O-FSCIL†`）忽略类内协方差结构：在冻结极小骨干面对零重叠未知新类与跨说话人音频增量时，各向异性特征坍缩使一阶原型显著落后二阶 LDA（视觉零重叠 `20.74%` vs `36.75%`；音频 Zero-20 `58.51%` vs `75.69%`）。 |
| **Limitation 2（固定收缩系数无法跨数据集/跨位宽移植，且低位宽下纯统计收缩崩溃）** | 将二阶流式 LDA 直接压入 `<256 KB` 定点 MCU 会暴露尖锐的数值与调参矛盾：（a）原版稠密 FP32 布局直接 OOM（`Deep SLDA` `273.9–307.4 KB`、`FeCAM-Shared` `399.1–451.4 KB`、`FeCAM Per-Class` `24.5–28.2 MB`）；（b）纯统计收缩 `OAS-only (c_q=0)` 在 `Q12/Q10/Q7` 触发 `449/1,056` 次初始 Cholesky 失败（`Q7: 264/264`）；（c）固定小 $\epsilon$（如无泄漏 `Base-CV` 在 Q15 选出的 `1e-6–2e-5`）虽可在 Q15 逼近最优精度，但部署至 Q7 立刻大面积失败（`12/30` MV2、`30/30` DSCNN、`12/12` KWS），而 Q7 安全固定值 `3e-4` 在 Q15 又损失 `0.56–5.80 pp`；此外，在流式微批高频重量化（$T\in\{100, 500\}$）下，即使单步 Wigner 界乘 `2×` 也会因误差累积而失效。 |
| **Limitation 3（裸机运行时内存冗余与 Flash XIP/持久化工程约束）** | 即使量化至 `Q15/Q7`，稠密 $D\times D$ 协方差与 RAM 常驻分类头 $W$（`71.6–76.8 KB`）仍大幅挤占 `256 KB` SRAM；同时单 Bank NOR Flash 擦写阻塞、静态栈帧安全边界与 `INA219` 计量不确定度需端到端硅验证。 |
| **Key Idea / Our Goal** | 在原生维 $M=D$ 上协同设计 **打包下三角 Chan/Welford PSD 累加器**、**零自由参数累积 Wigner 底噪感知收缩 `QA-OAS-Cum`（+4 B 标量 `sum_delta2`, $c_q'=1.0$）** 与 **零 `malloc`/零 W-RAM 撕裂安全 Flash XIP 纯 C99 静态运行时**，实现跨位宽/跨微批频率免调参稳定求解，并将打包省出的 `31.1–35.8 KB` SRAM 回投升级为无损 `Q15` 原型。 |
| **Challenge 1 → Module A** | **避免单遍减法相消陷阱并压缩状态 SRAM** → 采用打包下三角（$T_D=D(D+1)/2$）`Q15` Chan/Welford PSD 累加器与按类独立缩放 `Q7/Q15` 原型（`40.2–74.9 KB` State，较稠密代码布局省 `31.1–35.8 KB`；规避教科书单遍减法重构 `60/90` 失败的反例陷阱，同时诚实注明 `Deep SLDA` 原文亦采用在线 Welford）。 |
| **Challenge 2 → Module B** | **跨位宽与高频微批流下的免调参稳定收缩** → $\alpha_{\text{eff}} = \alpha_{\text{OAS}}(\hat{\Sigma}_b, N) + c_q'\sqrt{\frac{D}{3}}\frac{\sqrt{\sum_{t=1}^{T}\Delta_{S,t}^2}}{N}$（其中 $\Delta_{S,t} = \|S_t\|_{\max}/(2^{b-1}-1)$，仅需 `+4 B` 标量 `sum_delta2`；在零自由参数 $c_q'=1.0$ 下达成全 10 轨 `0/1,056` 经验零初始失败，固件保留 8 步有界重试兜底）。 |
| **Challenge 3 → Module C** | **零 `malloc` 静态池、Arena 零开销复用与撕裂安全 Flash XIP** → 编译期 `.bss` 静态分配 + 硬件 `FP32` FPU 原地 Cholesky 与前向激活 Arena（`30.00 KB`）覆盖复用（`+0 B` 额外 `.bss`）+ 逐列流式写入双扇区 A/B NOR Flash 与 XIP 直接预测（`0 B` W-RAM）。 |
| **核心贡献 1（原 C3：系统架构与双平台硅验证）** | 实现零 `malloc`、零 W-RAM Flash XIP 纯 C99 定点流式 LDA 运行时，通过 GCC & Clang 双编译器回归、`NUCLEO-H7A3ZI-Q @ 280 MHz` 跨核验证与 **`NUCLEO-F412ZG @ 100 MHz`（256 KB SRAM1）+ `INA219` 完整硅验证（Table 8）**：静态 RAM `121.65–158.50 KB`（含 8 KB 栈；`Q7/Q7 <128 KB` 单扇区提交 `1.83 s / 95.9 mJ` [-47%] + 200 微批 `0/20 vs 20/20` WCET）、`+0 B` 额外 `.bss` 承载 `30.00 KB` INT8 `Tiny-DSCNN` Arena、全 8 KB 栈实测峰值 `2,328–2,384 B`（`.su ≤ 1,736 B`）、$n=3$ 冷复位重复能耗 CV `0.07–0.50%`、路线 B 真片上 KWS 3 未见新词注册 `90.86%`（`N=1,050`, `100%` 匹配 PyTorch）与 Zero-20 `66.10%`（`N=1,000`, `99.7%` 匹配）、以及板上稠密 `Deep SLDA` 全稠密 $L$ 链接 OOM（`+10,064 B`）与混合稠密 `194.20 KB` 实测对照。 |
| **核心贡献 2（原 C2：经 A8 闭环的累积 Wigner 底噪理论 `QA-OAS-Cum`）** | 通过全 1,056 步谱分解（**Fig. 7**）证明顺序 $T$ 步重量化方差累积 $\sqrt{\sum \Delta_{S,t}^2}$ 主导低位宽扰动幅度，推出仅需 `+4 B` 的零自由参数累积界 `QA-OAS-Cum (c_q'=1.0)`：实测/理论中位比回归 `0.985–1.006`，达成 `0/1,056` 经验零初始失败（单环境 CPU 重跑 `0` 例单调性违背，**Table 3**），在 $T=500$ 流式微批压测中全程稳定（单步 $c_q=2.0$ 失效），受控合成 $\sqrt{D}$ 缩放斜率 `0.49–0.52`（$R^2\ge 0.997$），免调参在 Q15 匹配调优固定 $\epsilon$、在 Q7 (simulation) KWS 达 `71.30%`（超过 `3e-4` oracle `+0.50 pp`）。 |
| **辅助贡献 3（原 C1：`<256 KB` 设计空间边界与诚实归因）** | 在双轨透明 SRAM 口径（Actual Code vs Packed Lower-Bound）、E0 预注册门控（固定线性 RP + `<256 KB`）与 E0c 单遍减法反例下，结合 **Fig. 5 / Fig. 6 / Table 6** 将精度收益透明拆解为“免调参避免 `1e-4` 过收缩”与“打包省出 SRAM 升级无损 Q15 原型”，以 Holm–Bonferroni 校正（Table 1/2/4）与多骨干种子（Table 7）提供严格跨模态实证。 |

---

## 第二部分：论文章节骨架与最新 SSOT 图表映射（Fig. 1–7 & Table 1–8）

- **Abstract**：明确采用 **Fixed-Point Streaming LDA** 定位，精准报出：① `127.8–162.5 KB < 256 KB` 实际峰值 SRAM（打包省 `31.1–35.8 KB`；`Q7/Q7` `121.65 KB < 128 KB` 实板落地）；② 累积 Wigner 界 `QA-OAS-Cum`（`+4 B`, $c_q'=1.0$）实现 `0/1,056` 经验零初始失败、$\sqrt{D}$ 缩放（$R^2\ge 0.997$）、$T=500$ 微批稳定与跨位宽免调参（Q15 匹配调优固定 $\epsilon$，Q7 避免 Q15-CV `54/72` 失败，且在 15 独立骨干 12 组评估中 `3/3` 领先默认 `1e-4` SLDA、`0/1,242` 失败）；③ 跨模态主表经 Holm 校正（零重叠视觉与音频显著优于默认 `1e-4` `Deep SLDA` 与 `FeCAM-Shared`，同域 `50%-Ov.` 与 `Std B50` All-100 统计持平）；④ `NUCLEO-F412ZG (256 KB)` + `H7A3/INA219` 全套硅验证（`121.65–158.50 KB` 含 8 KB 栈、`+0 B` CNN Arena 复用、全 8 KB 栈 `2,328–2,384 B`、单扇区 `Q7/Q7` 提交 `95.9 mJ` 与 `0/20 vs 20/20` WCET、$n=3$ 重复 CV `0.07–0.50%`、真片上 KWS 3 新词注册 `90.86%` 与 Zero-20 `66.10%`、板上稠密 `Deep SLDA` 全稠密 $L$ OOM `+10,064 B`）。
- **Section 1 (Introduction)**：动机 + **Figure 1**（[`fig1_motivated_example.pdf`](paper_assets/figures/fig1_motivated_example.pdf)：同精度 Q15/Q15 跨模态对比 + E0 同字节散点）+ 3 大局限 → Key Idea → 双核心（C3 + C2）+ 辅助边界（C1）。
- **Section 2 (Related Work)**：基于 [`docs/literature_review_2023_2026_key_works.md`](docs/literature_review_2023_2026_key_works.md) 与全网核验 BibTeX [`paper_assets/references_r56_verified.bib`](paper_assets/references_r56_verified.bib)（12 篇最小核心 + 4 篇同伴 + 6 篇基石）按资源档位与数值谱系组织：2.1 MCU/边缘 CL 系统（O-FSCIL、LifeLearner、TinyTrain、Structured Sparse BP、DE-KWS）；2.2 解析/二阶 CL（Deep SLDA、ACIL、FeCAM、RanPAC、DS-AL、GACL、LoRanPAC、CORE-ACL、TESSAL）；2.3 低比特 Cholesky 与量化协方差（Higham 2002、Zhang & Lyashev 2024、Scott & Tůma 2024、Osinsky et al. 2024、Kulkarni et al. 2026）。
- **Section 3 (Methodology)**：**Figure 2**（[`fig2_architecture_sram.pdf`](paper_assets/figures/fig2_architecture_sram.pdf)）+ 3.1 E0 `<256 KB` 固定线性 RP 边界 + 3.2 打包下三角 Chan/Welford PSD（含 E0c 单遍减法反例与 MLE/等先验声明）+ 3.3 累积重量化 Wigner 底噪理论 `QA-OAS-Cum`（记号 $\|S\|_{\max}$，+4 B 标量 `sum_delta2`）+ 3.4 零 `malloc` 静态运行时、Arena 覆盖复用与撕裂安全双扇区 Flash XIP。
- **Section 4 (Experimental Setup)**：双轨 SRAM 公式；视觉 2×2 + `Std B50-Inc50` + 音频 KWS（3 类序展示均值 vs seed-42 配对 McNemar/Bootstrap/Holm 校正；Table 4 严格绑定 `Novel-50` 实测终点并附 `All-100`）；双架构 3 种子/任务（9 `Tiny-DSCNN` + 6 `MV2-Tiny` = 15 独立骨干）；双硬件平台（`F412ZG` + `H7A3/INA219` $n=3$ 冷复位重复误差预算）与 `spectrogram-to-label` 边界声明。
- **Section 5 (Results & Analysis)**：
  - 5.1 跨模态主基准与双架构多骨干稳健性：**Table 1**、**Table 2**、**Table 4**（仅加粗实测 `Novel-50`）、**Figure 3**、**Table 7**（15 独立骨干：Part A `Tiny-DSCNN` + Part B `MV2-Tiny E-1` 含 `Base-CV` 对照）、附录 **Table 5**；
  - 5.2 诚实归因与免调参实证：**Figure 5**、**Figure 6**（9 点扩展扫描 $10^{-6}\text{–}3\times 10^{-2}$）、**Table 6**（`Base-CV Deep SLDA`、9 点 Oracle、`Wigner-only`、`QA-OAS-Cum`、打包 XIP、Q15 原型 + 实际 $\alpha$ 量级 + 小样本 $N\sim D$ 消融 E-2）；
  - 5.3 A8 理论检验、$\sqrt{D}$ 缩放与单环境确定性稳定性：**Figure 7**（1,056 步分解 + $T\in\{10,100,500\}$ 微批压测 + $D\in\{64..384\}$ $\sqrt{D}$ 缩放）、**Figure 4**、**Table 3**（单环境 0 违背单调性 + $\kappa_{\text{p50}}$ + `QA-OAS-Cum c_q'=1.0` 0/1,056）；
  - 5.4 STM32 双平台裸机与能耗硅验证：**Table 8**（Part A: 四配置含 `Q7/Q7 <128 KB` 单扇区与 200 微批 WCET + 板上稠密 `Deep SLDA` 与 OOM 证伪；Part B: $n=3$ 冷复位重复 Stage 2 + 全 8 KB 栈 `2,384 B`；Part C: 路线 B 真片上 KWS 3 新词注册 `90.86%` 与 Zero-20 `66.10%`）；
  - 5.5 Limitations & Failure Modes（诚实披露 7 项边界：同域与 Std B50 All-100 Holm 持平；共享协方差弱于 MB 级每类 FeCAM；冻结小骨干表达上限与 CORe50 未跑；大类数 $K$ 原型线性增长；无音频 STFT/Log-Mel 前端且骨干为标量 C99；单 Bank Flash 阻塞提交与 20k 寿命；未测物理擦写中途 MOSFET 断电且全量多类序视觉/音频 Q7 扫描以 Python 仿真为主，真硅验证覆盖 `D=192 Q7/Q7` 200 微批 KWS 流）。
- **Section 6 (Conclusion)**。
