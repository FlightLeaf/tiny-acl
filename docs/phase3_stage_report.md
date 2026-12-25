# TinyACL v3.0 第三阶段综合报告（Active SSOT — Gate R56-A/B/C + R3-C 理论与真板全闭环版）

> **报告日期**：2026-12-21（**`Gate R56-A`、`Gate R56-B`（含 `E-1/E-2/E-3`）、`Gate R56-C1~C4`、`Gate R3-C` 与 `Gate R56-D3`（历史归档 + 22 篇已核验 BibTeX + Tag `v3.1-r56-verified`）全部完整闭环**；第四阶段验收总报告见 [`docs/phase4_stage_report.md`](phase4_stage_report.md)）  
> **报告定位**：面向论文定稿与内部核验的现行唯一综合真源（Active SSOT）。历史六轮评审演化明细已拆至 [`docs/review_audit_ledger.md`](review_audit_ledger.md)，离线复现命令清单已拆至 [`docs/verification_runbook.md`](verification_runbook.md)，原始日志勘误隔离于 [`docs/logs/ERRATA.md`](logs/ERRATA.md)。  
> **编写原则**：(1) 每一项公式、字节、精度与能耗指标均严格溯源至 git 追踪的 `results_summary/*.csv`、`docs/logs/*` 与源码行号；(2) 采用中性、可证伪的学术工程表述，明确区分真板实测边界与多类序 Python 仿真边界。

---

## 0. 执行摘要与当前真实成熟度评估

截至 2026-12-21，TinyACL v3.0 已完成**面向 ≤256 KB 裸机 MCU 的定点流式线性判别分析（Fixed-Point Streaming LDA）**的**理论、统计、C99 引擎与物理硅验证全闭环**：包括全 10 轨 1,056 次量化求解的 **A8 误差分解与累积重量化经验缩放模型（`QA-OAS-Cum`，`+4 B` 标量 `sum_delta2`，保守固定 $c_q'=1.0$ 达成 `0/1,056` 经验零初始失败，已合入裸机 C99 引擎并上硅实测）**、受控合成 $\sqrt{D}$ 缩放验证（斜率 `0.49–0.52`, $R^2 \ge 0.997$）、单环境 CPU 确定性严格单调性与条件数审计、全 14 组场景×协议无泄漏 `Base-CV Deep SLDA` 归因与小样本 $N\sim D$ 双分离消融，以及主目标 256 KB 平台 **`ST NUCLEO-F412ZG` + `H7A3/INA219`** 的全部真板闭环验证（含 **`Q7/Q7 <128 KB SRAM` 单扇区 + 200 微批流式本流最大时延**、**路线 B 真片上低数据原始语谱图 Base-15 + 3 未见新词注册与 Zero-20 端到端准确率**、**$n=3$ 独立冷复位重复能耗**、**全 8 KB 栈 `2,328–2,384 B` 实测**与**板上稠密 `Deep SLDA` 对照及 OOM 证伪**，完整硬件细节见 [`docs/board_f412_results.md`](board_f412_results.md)）。

| 评估维度 | 当前状态 | 已证实的客观事实（全部可由 git 追踪文件复现） | 明确边界与后续项（`Gate R56-D3` / `E-1`） |
| :--- | :---: | :--- | :--- |
| **系统架构与双板硅验证（核心 C3）** | ✅ **`R56-C1~C4` + `R3-C` 全部 PASS** | GCC 16.2 / Clang 23.1 双编译器 **8 目标 + 3 负例** 0 warnings；`F412ZG` 静态 RAM `124.15–158.50 KB`（`Q15`）与 **`121.65 KB < 128 KB`（`Q7/Q7` 单扇区提交 `1.83 s / 95.9 mJ`）**；全 8 KB 栈实测峰值 **`2,328–2,384 B / 8,192 B`**（全部应用函数单帧 `≤1,736 B`）；**路线 B 真片上端到端 KWS 注册**（Base-15 `96.0%→95.0%` + `yes/stop/left` 均值 `85.33%`，终态 `N=1,050` **`90.86%`**, `100.00%` 匹配 PyTorch）与 **Zero-20**（`N=1,000` **`66.10%`**, `99.70%` 匹配）；**$n=3$ 冷复位重复 INA219**（CV `0.07–0.50%`）；板上稠密 `Deep SLDA` 全稠密 $L$ 链接 **OOM `+10,064 B`**，混合稠密占 `194.20 KB`（`+35.7–72.6 KB`） | Stage 2 为 `spectrogram-to-label`（不含 STFT/Log-Mel 前端），骨干为未启用 SIMD 的标量 C99 实现；A/B Flash 提交为撕裂写安全（物理擦写中途 MOSFET 断电属 P2 可选，不阻塞主线） |
| **理论与数值稳定机制（核心 C2）** | ✅ **模型 + C99 引擎 + F412 真硅全闭环** | A8 1,056 步分解证明顺序 $T$ 步重量化方差累积 $\sqrt{\sum_{t=1}^{T}\Delta_{S,t}^2}$ 主导典型谱扰动；**累积经验缩放模型 `QA-OAS-Cum`（+4 B, 保守固定 $c_q'=1.0$）** 达成 `0/1,056` 经验初始失败与 $T=500$ 微批压测全 PASS（1,056 步中位比 `0.985–1.006`、全量范围 `0.94–6.55×`、$T=500$ 达 `3.8–4.2×`），并在 **`F412ZG` 真硅 `Q7/Q7` 200 微批 KWS 流上实测 `0/20` 重试（本流最大 `281.8 ms`） vs `OAS-only` `20/20`（`87` 重试，最大 `341.5 ms`、同类别数最高 `+53.5%`）**；$\sqrt{D}$ 斜率 `0.49–0.52` ($R^2\ge 0.997$)；单环境确定性 `0` 例单调性违背 | 属经验缩放模型而非严格数学上界（跨模态 `v2a` 选 `0.75` 时有 `5/96` 失败），固件保留 8 步有界几何重试兜底；多类序 CIFAR-100 / 全量 KWS Q7 扫描为 Python 仿真，真硅验证覆盖 `D=192 Q7/Q7` 200 微批 KWS 流 |
| **精度归因与统计稳健性（支撑证据）** | ✅ **Gate R56-A5/B1 + E-1/E-2/E-3 全闭环** | 全 14 组 `Base-CV`（E-3）证实固定 $\epsilon$ 存在跨位宽崩溃（Q15→Q7 失败 `12/12–30/30`）与 Q15 内跨阶段漂移（`Std B50 -4.64/-1.98 pp`、`KWS 35w SiB -4.35 pp`）；小样本 $N\sim D$ 消融（E-2）证实去 OAS 跌 `-17.5 ~ -33.0 pp`、去 Wigner 在 Q7 失败 `40/50` 与 `15/20`；Table 4 严格绑定 `Novel-50` 加粗；**Table 7 双架构共 15 个独立骨干（9 `Tiny-DSCNN` + 6 `MV2-Tiny`，`E-1`）：全 12 组场景×协议上 `Q15/Q15` 均 `3/3` 种子领先默认 `1e-4` SLDA（`0/1,242` 失败），且 `MV2-Tiny` 3 种子复现 `Base-CV` 跨阶段崩溃（`50%-Ov. CIL -1.15 pp`, `Std B50 -4.60 pp`）** | 同域 `50%-Ov.` 与 `Std B50-Inc50`（All-100 与 DSCNN Novel-50）经 Holm 校正与量化二阶基线持平；视觉零重叠绝对精度受限于冻结极小骨干（`~20–36%`） |

---

## 1. 研究定位、数学理论与客观贡献重锚定

### 1.1 范式界定：面向 ≤256 KB 裸机 MCU 的定点流式 LDA（Fixed-Point Streaming LDA）

本工作面向**物理片上 SRAM ≤ 256 KB、零动态内存分配（`malloc = 0 B`）、无原生 FP16 算术指令的裸机 Cortex-M4F 级微控制器**（主目标：`STM32F412ZGT6 @ 100 MHz`，`256 KB` 连续 SRAM1，`1 MB` 单 Bank Flash [ST DS11139 / RM0402]），研究冻结 INT8 极小骨干提取的 L2 归一化特征 $z_i \in \mathbb{R}^D$（$D \in \{179, 192\}$）上的**定点流式二阶线性判别分析（Fixed-Point Streaming LDA）**。

**清晰统计设定与边界**：
- **协方差与先验口径**：类内协方差采用 MLE 归一化 $\hat{\Sigma}_b = \tilde{S}^{(b)} / N$（因 $N \in [48\text{k}, 50\text{k}] \gg K \in [20, 100]$，相对无偏分母 $N-K$ 的偏差小于 $0.2\%$）；分类头采用**等类先验** $\pi_c = 1/K$，从而精准导出共享协方差 LDA 判别函数 $w_c = (\hat{\Sigma}_b + \alpha_{\text{eff}} I)^{-1}\mu_c$、$b_c = -\frac{1}{2}\mu_c^\top w_c$ 与 $\hat{y}(z) = \arg\max_c(z^\top w_c + b_c)$。
- **统一对称峰值 SRAM 模型**（[`src/tinyacl/utils/sram_estimator.py#L1-L75,L188-L228`](../src/tinyacl/utils/sram_estimator.py#L1-L75)）：
  $$\text{Peak SRAM} = B_{\text{state}} + \max\!\left(B_{\text{fwd\_arena}},\ B_{\text{solver\_ws}}\right) + B_{\text{stack}}\ (8\text{ KB}) + B_{\text{HAL}}\ (5\text{ KB})$$
  全部方法统一假设分类头权重 $W \in \mathbb{R}^{D \times K}$ 存放于 Flash 并经 XIP 读取（`0 B` W-RAM），同时公开 **Actual Code Layout**（按实际代码结构实算）与 **Packed Lower-Bound**（假设基线手工改写为打包下三角无常驻逆布局的理论下界）两套口径。
- **存储与实现口径对账**：`Tiny-DSCNN` 逻辑权重估算 `79.7 KB`（`81,648` 纯参数），Stage 2 实际导出 C99 数组 [`tiny_dscnn_weights.h`](../firmware/stm32f412_tinyacl/Core/Inc/tiny_dscnn_weights.h) 含 BN 折叠偏置与逐通道 scale 表共 **`86.95 KB`**（`89,040 B`）；理论 Arena 预算 `36.0 KB`（留给 TFLM/CMSIS-NN 通用框架），Stage 2 改用零依赖纯 C99 Ping-Pong 标量后端后实测仅需 **`30.00 KB`**（`30,720 B`），且直接覆盖复用在 `ws->L_packed`（`74,112 B`）中实现 `+0 B` 额外 `.bss`。

---

### 1.2 核心算法与 A8 验证后的完整数学理论

#### 模块 A：打包下三角 Chan/Welford 在线半正定（PSD）`Q15` 散度累加器与独立缩放原型
- **设计空间陷阱澄清（R56-A3）**：在单遍充分统计量架构中，若采用朴素减法重构 $\hat{\Sigma}_{\text{sub}} = \frac{1}{N}\tilde{A}^{(Q15)} - \sum_c \frac{N_c}{N}\tilde{\mu}_c^{(Q7)}\tilde{\mu}_c^{(Q7)\top}$，在混合定点量化下会触发经典的单遍减法灾难性相消（Chan–Golub–LeVeque 1983；Higham 2002；E0c 跨 10 条协议轨记录 `60/90` 次初始 Cholesky 失败，见 [`results_summary/e0c_subtraction_vs_welford_summary.csv`](../results_summary/e0c_subtraction_vs_welford_summary.csv)）。**需明确归属**：`Deep SLDA`（Hayes & Kanan, CVPRW 2020）原生采用在线 Welford 更新而非减法重构，`ACIL / GACL` 采用未中心化 Gram 岭回归。本文的模块 A 并非声称竞争基线均采用减法，而是将经典的 Chan/Welford 批合并恒等式与 LAPACK 打包下三角布局（$T_D = D(D+1)/2$）引入定点增量状态：
  $$\Delta S_c = \sum_{i \in \mathcal{B}_c}(z_i - \bar{z}_c)(z_i - \bar{z}_c)^\top + \frac{n_{c,\text{old}} m_c}{n_{c,\text{old}} + m_c}(\bar{z}_c - \mu_{c,\text{old}})(\bar{z}_c - \mu_{c,\text{old}})^\top \succeq 0$$
  $$S_{\text{new}} = \mathcal{Q}_{b_S}\!\left(\tilde{S}_{\text{old}} + \sum_{c\in\mathcal{B}} \Delta S_c\right), \qquad C_{:,c,\text{new}} = \mathcal{Q}_{b_C}^{(c)}\!\left(\tilde{C}_{:,c,\text{old}} + \sum_{i\in\mathcal{B}_c} z_i\right)$$
  实现 `0/90` 减法相消失败并相对稠密 $D\times D$ 布局节省 `31.1–35.8 KB` 状态 SRAM（代码：[`tinyacl_v3.c#L107-L305`](../firmware/tinyacl_mcu/tinyacl_v3.c#L107-L305)）。

#### 模块 B：累积重量化 Wigner 量化底噪感知收缩（`QA-OAS-Cum`）
> **记号修正（R56-A6）**：全仓统一以 **entrywise max 范数** $\|S\|_{\max} \triangleq \max_{i,j}|S_{ij}|$ 表示对称均匀量化满量程，彻底消除易与算子行和范数混淆的 $\|S\|_\infty$。

1. **单步 Wigner 谱扰动界**：将精确散度 $S$ 一次量化至 $b$ 位有符号定点（$q_{\max} = 2^{b-1}-1$），量化步长为 $\Delta_S = \|S\|_{\max} / q_{\max}$，归一化到协方差尺度为 $\Delta_\Sigma = \Delta_S / N$。在经典高分辨率均匀独立舍入噪声近似 $E_{ij} \sim \mathcal{U}[-\Delta_\Sigma/2, \Delta_\Sigma/2]$（方差 $\sigma_e^2 = \Delta_\Sigma^2/12$）下，由 **Wigner 半圆律**，对称噪声矩阵 $E_b \in \mathbb{R}^{D\times D}$ 的渐近谱半径为：
   $$\|E_b^{\text{single}}\|_2 \approx 2\sigma_e\sqrt{D} = \sqrt{\frac{D}{3}}\,\Delta_\Sigma = \sqrt{\frac{D}{3}}\,\frac{\|S\|_{\max}}{N\,(2^{b-1}-1)}$$
   **A8 实证检验（`r56_a8_spectral_audit.csv`, 1,056 次求解）**：单次量化扰动 $\|E^{\text{single}}\|_2$ 与理论预测 $\Delta_\Sigma\sqrt{D/3}$ 的中位比值在 `{Q15, Q12, Q10, Q7}` 全位宽严格落在 **`0.984–0.987`**（最大 `1.032–1.040`），吻合至 `1.5%` 以内。
2. **多步顺序重量化误差累积机制（修正原 Tracy–Widom 解释，Gate R56-B2 核心突破）**：
   - 在 $D=192$ 下，Tracy–Widom 有限维谱边缘涨落仅约 `1.5–3%`（$O(D^{-2/3})$），**并非**单步界 $c_q=1.0$ 出现 `61/1,056` 次失败与需 $c_q\approx 1.5\text{–}2.0$ 的真正原因。
   - 在流式持续学习中，每经历一次增量任务/微批写入（$t = 1, \dots, T$），散度矩阵 $S_t$ 均执行一次重标定与定点重量化，步长 $\Delta_{S,t} = \|S_t\|_{\max}/q_{\max}$ 随 $\|S_t\|_{\max}$ 线性增长。各步近独立舍入误差叠加使总误差 $E_{\text{cum}} = \frac{1}{N}\sum_{t=1}^{T}\delta S_t$ 的元素方差累积为 $\sigma_{\text{cum}}^2 = \frac{1}{12 N^2}\sum_{t=1}^{T}\Delta_{S,t}^2$（当 $\Delta_{S,t}\propto t$ 时，等效放大因子约为 $\sqrt{\frac{1}{T^2}\sum_{t=1}^T t^2} \approx \sqrt{T/3}$，在 $T=10$ 视觉任务上恰好为 **`1.83×`**，实测中位比 `1.48–1.86×`！）。
   - **闭式累积 Wigner 底噪项（仅增 `+4 B` MCU 标量 `float sum_delta2`）**：在线每次重量化时顺手累加 $\text{sum\_delta2} \mathrel{+}= \Delta_{S,t}^2$，在巩固时计算：
     $$\alpha_{\text{quant}}^{\text{cum}}(b) = c_q' \sqrt{\frac{D}{3}}\,\frac{\sqrt{\sum_{t=1}^{T} \Delta_{S,t}^2}}{N}, \qquad \alpha_{\text{eff}} = \alpha_{\text{OAS}}(\hat{\Sigma}_b, N) + \alpha_{\text{quant}}^{\text{cum}}(b)$$
     - 在全部 1,056 次真实增量求解中，累积模型与实测扰动 $\|E_{\text{cum}}\|_2$ 的中位比值回归 **`0.985–1.006`**（全量 1,056 步范围为 **`0.94–6.55×`**，最大值出现在 `MV2 50%-Ov. Si-Blurry / Q15`）；
     - 在**保守固定 $c_q' = 1.0$** 下，`QA-OAS-Cum` 与 `Wigner-Cum_only` 均达成 **`0 / 1,056` 经验零初始失败**（而无累积项的单步 $c_q=1.0$ 失败 `61/1,056`，且在微批 $T=100/500$ 流式更新下连单步 $c_q=2.0$ 亦完全失效，见 §2.2(e)）；
     - 需诚实保留的理论边界：上述为基于均匀近独立舍入的随机矩阵经验缩放模型（非对抗最坏情况确定性严格上界），高相关连续低比特截断在极端 $T\gg 100$ 下存在低估（$T=500$ 时 `emp/cum` 达 `3.8–4.2×`，由 $\lambda_{\min}(\Sigma_{\text{FP32}}) > 0$ 与 OAS 缓冲共同维持 PASS），且跨模态 CV 中 `v2a` 选 `0.75` 有 `5/96` 失败；固件因此**保留 8 步有界几何重试回退兜底**（`tinyacl_v3.c#L430-L450`）。

#### 模块 C：存储–计算解耦零 `malloc` 纯 C99 静态运行时与撕裂安全双扇区 A/B Flash XIP
- 持久化态采用 `Q15` 打包下三角散度 + 按类独立缩放 `Q7/Q15` 原型，巩固时反量化至暂态工作区 `tinyacl_workspace_t`（`65.03–74.62 KB`）执行硬件 `FP32` 原地打包 Cholesky，并与前向激活 Arena（`30.00–64.0 KB`）时分复用；
- 巩固逐列流式写回非活跃 NOR Flash 槽位并经 XIP 直接预测（`0 B` W-RAM）；在单 Bank `STM32F412ZG` 上，擦写提交为 **CPU 阻塞操作（blocking commit）**，按 ST DS11139 标称 `10,000` 次/扇区擦写寿命与 A/B 交替策略，总持久化寿命约 **`20,000` 次完整提交**；掉电韧性精准定性为**“撕裂写安全（tear-safe）”**（已由 Host 严格 NOR 撕裂仿真 + H7A3/F412ZG 跨硬件复位恢复实证；物理擦写中途 MOSFET 拉拔断电为可选 `Gate R56-D2`）。

---

### 1.3 客观贡献重排序与定位（R56-A2 对齐）

结合 2023–2026 年 26 篇关键文献检索报告（[`docs/literature_review_2023_2026_key_works.md`](literature_review_2023_2026_key_works.md)）与六轮评审共识，本文确立为 **嵌入式系统与数值软硬件协同设计论文**（优先目标 **ESWEEK CODES+ISSS 2027 / ICCAD 2027 / IEEE TCAD / ACM TECS**），按评委视角的真实硬核分量排序：

1. **核心贡献 C3（系统与双板硅验证）**：在物理 `≤256 KB` 裸机 MCU（`STM32F412ZGT6 @ 100 MHz`）与跨核对照板（`H7A3ZI-Q @ 280 MHz`）上落地零 `malloc`、零 W-RAM Flash XIP、Arena 零开销复用的纯 C99 定点流式 LDA 运行时与撕裂安全 A/B 持久化，提供完整静态字节、DWT 时延、单次捕获 `INA219` 误差预算及 VCP 在线增量冷启动验证（`Gate R56-C` 将进一步补齐真流式新词端到端准确率、多轮能耗重复与板上稠密基线对照）。
2. **核心贡献 C2（累积重量化噪声模型 `QA-OAS-Cum`）**：针对定点流式二阶 CL，通过 1,056 步谱分解发现顺序 $T$ 步重量化方差累积机制，推出仅增 `+4 B` 的累积经验缩放收缩项 $\sqrt{D/3}\sqrt{\sum \Delta_{S,t}^2}/N$，经受控 $\sqrt{D}$ 缩放（$R^2\ge 0.997$）、微批 $T\in\{10,100,500\}$ 压测与细网格 CV 验证，在保守固定 $c_q'=1.0$ 下实现全 10 轨 `0/1,056` 经验初始失败与跨位宽免调参可移植性（并在 `F412ZG` `D=192 Q7/Q7` 200 微批真硅流上验证 `0/20` 重试；多类序主表 Q7 行为 Python 仿真）。
3. **辅助贡献 C1（`<256 KB` 设计空间边界与诚实归因）**：通过 E0 预注册门控（严格限定在固定线性 RP + `<256 KB` 预算，不反驳 MiB 级如 `CORE-ACL` 或非线性如 `RanPAC`）、双轨 SRAM 透明核算、以及区分“调小固定 $\epsilon$”与“免调参跨位宽稳定”的诚实归因框架（Fig. 5 / Table 6），界定 MCU 流式二阶学习的设计边界。

---

## 2. 实验矩阵与全量数据台账（Gate R56-A/B 实证数据）

### 2.1 实验体系总览与当前状态

| 编号 | 实验内容 | 核心执行脚本 | 核心 git 追踪真源 | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| **E1 / E0 / E0c** | 5 组极小骨干预训练与同权重 PTQ；固定线性 RP 门控（108 runs）；单遍减法重构 vs Welford 对比（10 轨） | `run_e1_pretrain.py`、`run_e0_kill_gate.py`、`run_r56_export_e0c_and_ina_budget.py` | [`e1_verified_final_ckpt.json`](../results_summary/e1_verified_final_ckpt.json)、[`e0_verdict.json`](../results_summary/e0_verdict.json)、[`e0c_subtraction_vs_welford_summary.csv`](../results_summary/e0c_subtraction_vs_welford_summary.csv) | ✅ |
| **E2 / R2-B / R3-A / R56-A5** | 视觉 2×2、标准 `B50-Inc50`、音频 KWS（3 类序）+ 112 组配对 McNemar/Holm + **`Std B50` 全 100 类 `Last` 与 `Novel-50` 双终点检验** | `run_p1_rectification.py`、`run_r3_rectification.py`、`run_r56_gate_b_suite.py` | [`r3_paired_significance.csv`](../results_summary/r3_paired_significance.csv)、[`r56_std_b50_last_paired_significance.csv`](../results_summary/r56_std_b50_last_paired_significance.csv)、`table1/2/4/5` | ✅ |
| **R3-D1 + E-1（双架构多骨干种子）** | `Tiny-DSCNN` 3 任务×3 种子（9 骨干）+ **`MV2-Tiny` 2 任务×3 种子（6 骨干，Colab T4）** = **15 个独立骨干** | `run_r3_multiseed_backbone.py`、`run_r56_e1_mv2_multiseed.py` | [`r3_multiseed_backbone_summary.csv`](../results_summary/r3_multiseed_backbone_summary.csv)、[`r56_e1_mv2_multiseed_summary.csv`](../results_summary/r56_e1_mv2_multiseed_summary.csv)、[`r56_e1_mv2_multiseed_raw.csv`](../results_summary/r56_e1_mv2_multiseed_raw.csv)、`table7` | ✅ **全部完成** |
| **R56-B1 + E-2 / E-3（诚实归因与小样本双分离实证）** | **9 点固定收缩扫描（$10^{-6}\text{–}3\times 10^{-2}$）+ 全 14 组场景×协议无泄漏 `Base-CV Deep SLDA` + 实际 $\alpha$ 量级 + 小样本 $N\sim D$ 早期流消融** | [`scripts/run_r56_gate_b_suite.py`](../scripts/run_r56_gate_b_suite.py)、[`scripts/run_r56_e2_e3_supplements.py`](../scripts/run_r56_e2_e3_supplements.py) | [`r56_fixed_shrink_extended_summary.csv`](../results_summary/r56_fixed_shrink_extended_summary.csv)、[`r56_slda_base_cv_summary.csv`](../results_summary/r56_slda_base_cv_summary.csv)、[`r56_e3_full_base_cv_summary.csv`](../results_summary/r56_e3_full_base_cv_summary.csv)、[`r56_e2_small_n_oas_ablation.csv`](../results_summary/r56_e2_small_n_oas_ablation.csv)、[`r56_alpha_magnitude_audit.csv`](../results_summary/r56_alpha_magnitude_audit.csv)、`fig5/6`、`table6` | ✅ |
| **R56-B2/B3/B4（A8 理论闭环）** | **1,056 步 A8 误差分解 + `QA-OAS-Cum` 累积界 + 微批 $T\in\{10,100,500\}$ 压测 + $\sqrt{D}$ 缩放 + 细网格 CV + 单环境 CPU 确定性单调性与 $\kappa$ 分布** | [`scripts/run_r56_gate_b_suite.py`](../scripts/run_r56_gate_b_suite.py) | [`r56_a8_spectral_audit.csv`](../results_summary/r56_a8_spectral_audit.csv)、[`r56_a8_microbatch_audit.csv`](../results_summary/r56_a8_microbatch_audit.csv)、[`r56_dim_scaling_audit.csv`](../results_summary/r56_dim_scaling_audit.csv)、[`r56_cq_fine_cv.csv`](../results_summary/r56_cq_fine_cv.csv)、[`r56_deterministic_ablation_cond.csv`](../results_summary/r56_deterministic_ablation_cond.csv)、`fig4/7`、`table3` | ✅ |
| **Host G4 / H7A3 / F412ZG Stage 1–2 + `Gate R56-C1~C4` + `Gate R3-C`** | 双编译器 8 目标 + 3 负例离线回归；H7A3 3 配置；**F412ZG 四配置（含 `Q7/Q7 <128 KB SRAM` 单扇区 + 200 微批本流最大时延）、路线 B 真片上低数据 KWS 注册 & Zero-20、3× 冷复位 INA219、全 8 KB 栈审计、板上稠密 `Deep SLDA` 与 OOM 证伪** | `run_host_gate_all.py`、`build_f412_firmware.py`、`run_f412_r3c_q7_wcet.py`、`run_f412_vcp_e2e_kws.py`、`run_f412_ina219_suite.py`、`summarize_f412_r56c_hardware.py` | [`host_gate_g4_all_raw.log`](logs/host_gate_g4_all_raw.log)、[`board_h7a3_results.md`](board_h7a3_results.md)、[`board_f412_results.md`](board_f412_results.md)、[`r56_f412_ina219_repeat_summary.csv`](../results_summary/r56_f412_ina219_repeat_summary.csv)、[`r56_f412_r3c_q7_wcet.csv`](../results_summary/r56_f412_r3c_q7_wcet.csv)、[`r56_f412_stage2_real_enroll_kws.csv`](../results_summary/r56_f412_stage2_real_enroll_kws.csv)、[`r56_f412_stage2_zero20_e2e_acc.csv`](../results_summary/r56_f412_stage2_zero20_e2e_acc.csv)、`table8` | ✅ **全部硅验证闭环** |
| **Gate R56-D2/D3（归档发版与可选）** | **`R56-D3` 全部完成**（Round 1–4 归档至 [`docs/archive/`](archive/README.md)、22 篇核验 BibTeX [`references_r56_verified.bib`](../paper_assets/references_r56_verified.bib)、Tag `v3.1-r56-verified`）；`R56-D2` MOSFET 断电可选不阻塞 | 投前发版 | [`archive/README.md`](archive/README.md)、[`references_r56_verified.bib`](../paper_assets/references_r56_verified.bib) | ✅ **`D3` 已闭环** |

---

### 2.2 核心实证数据汇总（全量溯源）

#### (a) E1 骨干 PTQ 与 E0 / E0c 设计空间边界
- **E1 同权重 PTQ**（[`e1_verified_final_ckpt.json`](../results_summary/e1_verified_final_ckpt.json)、[`e2_v3_kws_full_summary.json`](../results_summary/e2_v3_kws_full_summary.json)）：5 组冻结极小骨干（`MV2-Tiny`: 264,520 参数 ≈ `258.3 KB`, $D=179$；`Tiny-DSCNN`: 81,648 参数 ≈ `79.7 KB` 逻辑权重 / `86.95 KB` 折叠导出, $D=192$）在 INT8 PTQ 下变化均在 `-0.13 ~ +0.10 pp` 内（近似无损）；INT4 PTQ 在视觉掉点 `8.05–27.21 pp`、音频掉点 `0.61 pp`。
- **E0 预注册门控**（[`e0_verdict.json`](../results_summary/e0_verdict.json)）：在 `≤96 KB` 状态预算下，最佳线性随机投影臂 `A2`（`SeedRP512, r=32`, `85.06 KB`）Hard CIL AIA `55.13%` 低于原生维 `A0`（`49.64 KB`, `56.94%`）达 `-1.80 pp`（95% CI `[-1.94, -1.68]`），精确扩维 `A1` 条件数达 $4.48\times 10^{16}$。结论严格限定于“固定线性 RP + `<256 KB` 预算”（远域 CORe50 Branch C 未跑）。
- **E0c 单遍减法重构陷阱**（[`e0c_subtraction_vs_welford_summary.csv`](../results_summary/e0c_subtraction_vs_welford_summary.csv)）：在 5 组合成与 CIFAR-100 实验（共 10 条 CIL/Si-Blurry 轨、90 次巩固）中，`within_subtract` 在 $\alpha=10^{-4}$ 下触发 **`60/90`** 次初始 Cholesky 失败（多轨 `cond=INF`），而 Chan/Welford 直接累加 `within_direct_welford` 为 **`0/90`**。

#### (b) 双轨统一 Peak SRAM 台账（Actual Code Layout vs Packed Lower-Bound）
完整 14 行 × 4 形状台账见 [`paper_assets/tables/tables_auto.md`](../paper_assets/tables/tables_auto.md) §1。核心对比：
- **原版稠密 FP32 基线**：`Deep SLDA (Dense FP32)` `246.8–307.4 KB`（视觉与 KWS-35 超 256 KB OOM；Packed LB `175.2–236.2 KB`）、`FeCAM-Shared (Dense+Prec FP32)` `390.8–451.4 KB`（全 OOM）、`FeCAM (Per-Class)` `5.6–28.2 MB`（OOM）。
- **量化稠密基线**：`Deep SLDA / FeCAM-Shared Dense Q15/Q7` 为 `159.3–179.6 KB`、`Dense Q15/Q15` 为 `167.4–198.3 KB`（同样可装入 `256 KB`，绝不宣称“只有 TinyACL 装得下”）。
- **TinyACL v3.0 打包下三角布局**：`Q15/Q7` `127.8–143.8 KB`、`Q15/Q15` `131.6–162.5 KB`（相对稠密代码布局节省 **`31.1–35.8 KB`**，使 `Q15/Q15` 峰值低于稠密 `Q15/Q7`）；`Q7/Q7 (simulation)` `109.7–125.7 KB`（`<128 KB` 级状态减半）。

#### (c) 主基准精度、Table 4 双终点修正与 Table 7 多骨干种子（`R56-A5`）
- **配对统计口径声明**：Table 1、Table 2 与 Table 4 表格单元格报告 **3 随机类序均值 ± std**（微小 Last `±std` 为定点舍入路径噪声）；配对精确 McNemar、10,000 次 Bootstrap 95% CI 与 Holm–Bonferroni（FWER=0.05）并列加粗均基于 **seed-42 全测试集**（Table 1 $N=10{,}000$；Table 2 35w $N=11{,}005$、Zero-20 $N=5{,}504$；Table 4 `Novel-50` $N=5{,}000$）。全部 112 组检验经 Holm(112) 校正 `64/112` 显著，预设 28 组 `Q15/Q15` 主比较（`pre-specified`，非 pre-registered）`17/28` 显著。
- **Table 1/2 关键结论**（详见 [`table1_vision_2x2.tex`](../paper_assets/tables/table1_vision_2x2.tex)、[`table2_audio_kws.tex`](../paper_assets/tables/table2_audio_kws.tex)）：
  - 在**同域 50%-Ov. 视觉**（MV2 & DSCNN CIL/SiB）4 列上，TinyACL 与量化 `Deep SLDA` / `FeCAM-Shared` 经 Holm 校正全部统计持平（并列加粗），节省 `31.1–35.8 KB` SRAM；
  - 在**零重叠视觉**（4 列，DSCNN `36.75 / 36.71%`、MV2 `19.55 / 19.51%`）与**音频 KWS**（4 列，35w `79.09 / 76.58%`、Zero-20 `76.62 / 75.69%`）上，TinyACL `Q15/Q15`（及音频 4 列并列 `Q15/Q7`）显著优于默认 `1e-4` `Deep SLDA` 与 `FeCAM-Shared`（Holm 显著）。注意：在 `KWS 35w` / `Zero-20` 上，旧单步 `TinyACL Q7/Q7`（`70.38%`）略低于重试后的 `Deep SLDA Q7/Q7`（`70.77%`），而最终固件规则 `QA-OAS-Cum Q7/Q7` 在 Zero-20 提升至 **`71.30%`**（超 Deep SLDA `+0.53 pp`，且 `0/12` 初始失败；主表多类序 Q7 为 Python 仿真，真板 F412ZG Q7/Q7 验证见 Table 8）。
- **Table 4 双终点精确对齐（R56-A5）**（[`r56_std_b50_last_paired_significance.csv`](../results_summary/r56_std_b50_last_paired_significance.csv)）：
  - 此前 `std_b50_inc50` 的 `Last` 为 11 任务等权均值（1/11 Base-50 + 10/11 Novel-50），而 `r3_paired_significance.csv` 检验的是 `Novel-50`（$N=5{,}000$）。补跑全 100 类无权测试集配对检验（`All-100`, $N=10{,}000$）后证实：在 `All-100` 上，`TinyACL Q15/Q15` 相对 `Deep SLDA Q15/Q15` 与 `FeCAM-Shared Q15/Q15` 在 **MV2**（`+0.31 / -0.02 pp`, $p=0.060 / 0.973$）与 **DSCNN**（`+0.06 / +0.67 pp`, $p=0.716 / 0.038 \to \text{ns Holm}$）上**均统计持平**；
  - 在实测终点 **`Novel-50` ($N=5{,}000$)** 上，MV2 `TinyACL Q15/Q15`（`37.57%`）显著优于 `Deep SLDA`（`+1.20 pp`, $p=6.32\times 10^{-6}$）而与 `FeCAM-Shared`（`37.12%`, $p=0.337$）持平；DSCNN 上三者经 Holm 校正全部持平（`42.40 / 42.30 vs 41.86 / 41.11%`）。新 [`table4_std_b50inc50.tex`](../paper_assets/tables/table4_std_b50inc50.tex) 已严格改为**仅对 `Novel-50` 实测列执行 Holm 并列加粗**。
- **Table 7 双架构多骨干种子稳健性（R56-A5 + E-1）**（[`r3_multiseed_backbone_summary.csv`](../results_summary/r3_multiseed_backbone_summary.csv)、[`r56_e1_mv2_multiseed_summary.csv`](../results_summary/r56_e1_mv2_multiseed_summary.csv)、[`table7_multiseed_backbone.tex`](../paper_assets/tables/table7_multiseed_backbone.tex)）：共覆盖 **15 个独立骨干**（`Tiny-DSCNN`: 3 预训练任务×3 种子 = 9 骨干；`MV2-Tiny`: 2 预训练任务×3 种子 = 6 骨干，seeds `42/101/202`；不宣称 $n=3$ 符号检验显著性）。在全部 12 组场景×协议上，`TinyACL Q15/Q15`（及 `QA-OAS-Cum`）相对同精度默认 `1e-4 Deep SLDA` 均为 `3/3` 种子领先（合计 **`0/1,242`** 次初始 Cholesky 失败，含 Q7/Q7 仿真）；`MV2-Tiny` 3 种子同时印证了 `Base-CV Deep SLDA` 的分布偏移脆弱性（Zero-Ov. 持平 `QA-OAS-Cum` `-0.03/-0.11 pp`，但 `50%-Ov. CIL` 降 **`-1.15 pp`**、`Std B50-Inc50` 崩 **`-4.60 pp`**）。

#### (d) Gate R56-B1：9 点固定收缩扫描、无泄漏 `Base-CV Deep SLDA` 与诚实归因
数据源：[`r56_fixed_shrink_extended_summary.csv`](../results_summary/r56_fixed_shrink_extended_summary.csv)、[`r56_slda_base_cv_summary.csv`](../results_summary/r56_slda_base_cv_summary.csv)、[`r56_alpha_magnitude_audit.csv`](../results_summary/r56_alpha_magnitude_audit.csv)（同步见 **Fig. 5 / Fig. 6 / Table 6**）。

1. **实际 $\alpha$ 量级审计（最终增量阶段 Q15 vs Q7）**：
   - **Q15 终态**：`MV2` $\alpha_{\text{OAS}}=1.56\times 10^{-6}$、$\alpha_{\text{cum}}=1.04\times 10^{-6}$（$\alpha_{\text{eff}}=2.60\times 10^{-6}$）；`DSCNN Zero` $\alpha_{\text{OAS}}=4.22\times 10^{-7}$、$\alpha_{\text{cum}}=1.17\times 10^{-6}$（$\alpha_{\text{eff}}=1.60\times 10^{-6}$）；`KWS Zero` $\alpha_{\text{OAS}}=3.90\times 10^{-7}$、$\alpha_{\text{cum}}=9.88\times 10^{-7}$（$\alpha_{\text{eff}}=1.38\times 10^{-6}$）——**均比 `Deep SLDA` 默认 $\epsilon=10^{-4}$ 小约 `100×`**！
   - **Q7 终态**：$\alpha_{\text{OAS}}$ 仍为 `4e-7–1.6e-6`，而 $\alpha_{\text{cum}}$ 自动抬升 `~250×` 至 `2.55–3.03×10^{-4}`，精准匹配 Q7 量化底噪所需量级。
2. **无泄漏 `Base-CV Deep SLDA`（仅在 Task-0 训练集上做 5 折分层 CV，在 9 点网格 $\{10^{-6}..3\times 10^{-2}\}$ 选 $\epsilon$）**：

| 场景（W8 CIL, 3 类序均值） | 精度 | `SLDA 1e-4` (fail) | **`SLDA Base-CV`** (fail) | 9 点 `Oracle` ($\epsilon^*$) | `Wigner-only c_q=2` | **`QA-OAS-Cum c_q'=1`** | **Q15 Base-CV $\epsilon$ 直接部署到 Q7** (fail) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `MV2 50%-Ov.` | Q15/Q7 | `50.49` (0/30) | `50.45` (0/30) | `50.76` (`2e-5`) | `50.68` (0/30) | **`50.68`** (0/30) | `50.24` (**`12/30` 失败**) |
| `DSCNN Zero-Ov.` | Q15/Q7 | `34.12` (0/30) | `35.59` (0/30) | `35.97` (`5e-6`) | `35.92` (0/30) | **`35.90`** (0/30) | `31.23` (**`30/30` 失败**) |
| `KWS Zero-20` | Q15/Q7 | `72.51` (0/12) | `76.17` (0/12) | `76.38` (`1e-6`) | `76.32` (0/12) | **`76.31`** (0/12) | `68.68` (**`12/12` 失败**) |
| `MV2 / DSCNN / KWS` | Q15/Q15 | `50.44 / 34.15 / 72.75` | `50.24 / 36.62 / 76.62` | — | `50.69 / 36.76 / 76.65` | **`50.74 / 36.73 / 76.67`** *(c_q'=1.25)* | — |
| `MV2 / DSCNN / KWS` | Q7/Q7 *(sim)* | `48.21 / 32.58 / 70.80` (`48/72` fail) | `50.15 / 32.58 / 70.80` (`2/30` fail MV2) | `50.17 / 32.58 / 70.80` (`3e-4`) | `50.19 / 32.57 / 70.38` (`0/72`) | **`50.18 / 32.59 / 71.30`** (`0/72`) | — |

*核心归因结论（彻底解决 Round 6 C1 矛盾，并由补充实验 E-2 / E-3 形成双分离实证）*：
- **全 14 组场景×协议 `Base-CV` 扩展实证（E-3，[`r56_e3_full_base_cv_summary.csv`](../results_summary/r56_e3_full_base_cv_summary.csv)）**：在 Q15 零重叠 CIL 上，Task-0 5 折 `Base-CV Deep SLDA` 可将差距缩小至 `0.02–0.15 pp`，但固定 $\epsilon$ 存在**双重不可移植性**：(1) **跨位宽崩溃**——将 Q15 调优 $\epsilon$ 部署至 Q7 失败 `30/30`（MV2-Zero CIL/SiB、DSCNN-Zero CIL/SiB）、`21/21`（KWS 35w CIL）、`14/21`（KWS 35w SiB）、`12/12`（KWS Zero-20 CIL/SiB），即使 Q7 原生 Base-CV 在 MV2-50ov (`2/30`, `5/30`)、MV2-Zero (`2/30`, `1/30`) 与 KWS-35w (`5/21`, `8/21`) 上仍因后续任务尺度漂移失败；(2) **跨阶段分布偏移（即便在 Q15 内）**——在 `Std B50-Inc50`（首任务为预训练同域 50 类）与 `KWS 35w Si-Blurry` 上，Task-0 Base-CV 选出过大 $\epsilon$（`1e-3–1e-2`），反致后续新类大幅掉点（Q15/Q15 下相对 `QA-OAS-Cum` 落后 **`-4.64 pp`** [MV2 Std B50: `35.33 vs 39.97%`]、**`-1.98 pp`** [DSCNN Std B50: `41.84 vs 43.83%`] 与 **`-4.35 pp`** [KWS 35w SiB: `72.19 vs 76.54%`]）。而 **`QA-OAS-Cum (c_q'=1.0)` 在全部 14 组 × 3 档精度上达成 0 初始失败**。
- **小样本 $N\sim D$ 早期流双分离消融（E-2，[`r56_e2_small_n_oas_ablation.csv`](../results_summary/r56_e2_small_n_oas_ablation.csv)）**：实证为何 `QA-OAS-Cum` 中 **OAS 与累积 Wigner 两项缺一不可**：
  - **去掉 OAS（`Wigner-Cum_only`）在小样本 $N\sim D$ 区间严重崩溃**：20-shot（$N=200\approx D$）单任务下，Q15 精度相对 `QA-OAS-Cum` 下降 **`-19.36 pp`**（MV2: `67.20 vs 86.56%`, $\kappa=19{,}329$ vs `48`）与 **`-21.76 pp`**（DSCNN Zero: `38.78 vs 60.54%`, $\kappa=69{,}988$ vs `369`），FP32 跌 **`-33.02 pp`**（`53.60 vs 86.62%`）；在增量小样本流 `audio_kws_zero_inc4_10shot`（$N: 50\to 200$）Q15 上，无 OAS 导致 Last 下降 **`-17.52 pp`**（`45.21 vs 62.73%`, $\kappa=109{,}144$ vs `248`），`vision_dscnn_zero_inc10_5shot`（$N: 50\to 500$）AIA 掉 **`-7.32 pp`**（`18.18 vs 25.50%`）。
  - **去掉累积 Wigner（`OAS-only`）在低位宽崩溃**：同一批小样本增量流 Q7 上，`OAS-only` 分别失败 **`40/50`**（DSCNN）与 **`15/20`**（KWS），`Fixed 1e-4` 失败 `50/50` 与 `20/20`；而双项协同的 **`QA-OAS-Cum (c_q'=1.0)`** 横跨全部精度（FP32/Q15/Q10/Q7）与全部样本规模（$N\ll D, N\approx D, N\gg D$）均保持 **0 初始失败**与最优良态精度。

#### (e) Gate R56-B2/B3/B4：A8 谱分解、`QA-OAS-Cum`、微批压测、$\sqrt{D}$ 缩放与严格单调性
数据源：[`r56_a8_spectral_audit.csv`](../results_summary/r56_a8_spectral_audit.csv)、[`r56_a8_microbatch_audit.csv`](../results_summary/r56_a8_microbatch_audit.csv)、[`r56_dim_scaling_audit.csv`](../results_summary/r56_dim_scaling_audit.csv)、[`r56_cq_fine_cv.csv`](../results_summary/r56_cq_fine_cv.csv)、[`r56_deterministic_ablation_cond.csv`](../results_summary/r56_deterministic_ablation_cond.csv)（同步见 **Fig. 4 / Fig. 7 / Table 3**）。

1. **A8 全 1,056 步四路谱分解（10 轨 × 3 种子 × `{Q15, Q12, Q10, Q7}`）**：
   - **单步量化误差比 `single / Wigner1`**：中位数 `Q15=0.987`, `Q12=0.985`, `Q10=0.984`, `Q7=0.985`（全量最大值仅 `1.040`），精准印证单步 Wigner 律；`fp32_near_zero`（$\lambda_{\min}(\Sigma_{\text{FP32}})<10^{-8}$）为 `0/264`。
   - **顺序累积误差比 `cum / Wigner1`**：中位数 `Q15=1.49`, `Q12=1.48`, `Q10=1.49`, `Q7=1.86`（最大 `11.0`）——直接证明多步增量重量化方差累积是单步界不足的主因。
   - **累积模型比 `cum / WignerCum1`**：中位数回归 **`Q15=1.006`, `Q12=0.992`, `Q10=0.985`, `Q7=1.000`**（全量 1,056 步范围 `0.94–6.55×`）。
2. **流式微批压测（`vision_dscnn_zero W8 CIL`, `r56_a8_microbatch_audit.csv`）**：
   - `T=10 (mb=5000)`：单步 $c_q=2.0$ PASS，累积 `QA-OAS-Cum (c_q'=1.0)` PASS（`emp/cum = 0.98 / 1.00 / 1.43`）。
   - `T=100 (mb=500)`：**单步 $c_q=2.0$ 在 Q10 & Q7 均失效 (`ok=0`)**（`emp/single = 13.97× / 13.10×`），**`QA-OAS-Cum (c_q'=1.0)` 在 Q15/Q10/Q7 全部 PASS (`ok=1`)**。
   - `T=500 (mb=100)`：**单步 $c_q=2.0$ 在 Q10 & Q7 均失效 (`ok=0`)**（`emp/single = 54.80× / 49.59×`），**`QA-OAS-Cum (c_q'=1.0)` 在 Q15/Q10/Q7 全部 PASS (`ok=1`)**。
3. **受控合成 $\sqrt{D}$ 缩放（$D\in\{64, 128, 192, 256, 384\}$, 5 seeds, `r56_dim_scaling_audit.csv`）**：
   - `Q12`: single 斜率 `0.5175` ($R^2=0.99982$)，cum10 斜率 **`0.5029`** ($R^2=0.99968$)；
   - `Q10`: single 斜率 `0.5178` ($R^2=0.99974$)，cum10 斜率 **`0.5162`** ($R^2=0.99962$)；
   - `Q7`: single 斜率 `0.5082` ($R^2=0.99941$)，cum10 斜率 **`0.4900`** ($R^2=0.99686$) —— 全部紧贴理论 `0.5000`。
4. **细网格交叉验证（`r56_cq_fine_cv.csv`）**：
   - 单步 `QA-OAS`（网格 `{0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 4.0}`）：10/10 LOTO 选 `1.5` (`0` fail)；跨模态 `v2a` 选 `1.5` (`0/96`)，但 `a2v`（音频仅 $T=4$ 步 → 视觉 $T=10$ 步）选 `1.25` 并在视觉漏掉 `3/960`——从侧面印证单步 $c_q$ 对步数 $T$ 敏感！
   - 累积 `QA-OAS-Cum`（网格 `{0.75, 1.0, 1.25, 1.5, 2.0}`）：10/10 LOTO 全部选 **`1.0`** (`0` fail)；跨模态 `a2v` ($T=4\to 10$) 稳选 **`1.0`** (`0/960` fail)；而 `v2a` 试图降到低于理论下界 `1.0` 的 `0.75` 时漏掉 `5/96`——证实 $c_q'=1.0$ 应直接由随机矩阵理论固定（可选 $1.25$ 换取更大安全裕量），无需也不可拟合至 $<1.0$。
5. **单环境 CPU IEEE-754 确定性重跑与条件数审计（`r56_deterministic_ablation_cond.csv`）**：
   - **0 例单调性违背**：全 10 轨 × 4 位宽 × 全部 $c_q$ 均严格满足 `fail(QA-OAS) <= fail(Wigner-only)`。此前 `vision_dscnn_zero W4 CIL Q10` 的 `2/30 vs 3/30` 确认为跨机器浮点环境差异，同环境重跑结果为 `Wigner_only_cq1.0: 3/30`、`QA-OAS_cq1.0: 3/30`、`QA-OAS_cq1.5: 0/30`（$\kappa_{\text{p50}}=1067, \kappa_{\max}=1833$, `margin_min=+0.295`）、`QA-OAS-Cum_cq1.0: 0/30`（$\kappa_{\text{p50}}=1002, \kappa_{\max}=1280$, `margin_min=+0.455`）。
   - 全 10 轨（`1,056` 量化求解）失败汇总：`OAS_only=449`、`Wigner_only_cq1.0=65`、`QA-OAS_cq1.0=61`、`QA-OAS_cq1.25=3`、`QA-OAS_cq1.5/1.75/2.0/4.0=0`、`Wigner-Cum_only_cq1.0=0`、`QA-OAS-Cum_cq1.0/1.25/1.5/2.0=0`；无任何病态爆炸（Q10/Q7 $\kappa_{\text{p50}} \in [84, 1075]$，Q15 $\kappa_{\text{p50}} \in [292, 6822]$ 远低于 FP32 条件数极限 $10^7$）。

#### (f) Host Gate G4 与双平台硅验证摘要（`H7A3` + `F412ZG` + `INA219`，含 `Gate R3-C` 与 `Gate R56-C1~C4`）
完整逐配置硬件日志、18 份 R56-C/R3-C 原始记录与 4 份汇总 CSV 见 [`docs/board_f412_results.md`](board_f412_results.md) 与 [`docs/board_h7a3_results.md`](board_h7a3_results.md)，对应论文 **Table 8**（[`table8_f412_hardware_e2e.tex`](../paper_assets/tables/table8_f412_hardware_e2e.tex)）：
- **Host Gate G4 + R3-C**：GCC 16.2 & Clang 23.1 双编译器 **8 目标 + 3 负向编译期守卫** 0 warnings PASS（[`host_gate_g4_all_raw.log`](logs/host_gate_g4_all_raw.log)），包含 `D=192 Q7/Q7` 黄金对齐（`rel_err = 9.39e-7`）与 `T=200` 微批流式压测（`QA-OAS-Cum 0 ret` vs 旧单步 `c_q=2.0 2 ret` 与 `OAS-only 3 ret`）。
- **跨核对照 `NUCLEO-H7A3ZI-Q @ 280 MHz`**（三配置真 Bank-2 Flash XIP、`0 B` W-RAM、`864 B` 栈水印）：静态 RAM `120.26 / 135.85 / 154.60 KB`，XIP 分类头 `0.327–0.350 ms`，`E8-Val` `AIA 66.80% / Last 46.20%`（PyTorch 差 `0.014 / 0.000 pp`）。
- **主目标板 `NUCLEO-F412ZG @ 100 MHz`（256 KB 连续 SRAM1）+ `H7A3/INA219` 完整闭环（[`r56_f412_ina219_repeat_summary.csv`](../results_summary/r56_f412_ina219_repeat_summary.csv)）**：
  - **Stage 1（`D=179 Q15/Q7`, `D=192 Q15/Q7`, `D=192 Q15/Q15 [n=3]`）**：静态 RAM `124.15 / 139.75 / 158.50 KB`（含 8 KB 栈），`n=3` 独立冷复位重复能耗轮间 CV 仅 **`0.07–0.20%`**（`Q15/Q15`: `batch(48) 251±4 µJ/样`, `consolidate 28.0±0.4 mJ`, `predict_head 0.831 ms / 96.5±1.3 µJ`, 阻塞双扇区提交 `3.04 s / 182±4 mJ`）；VCP `E8-Val`（head-level）`AIA 66.71% / Last 45.50%` 冷启动 PASS。
  - **`Gate R3-C`（真板 `D=192 Q7/Q7 <128 KB SRAM` 单扇区 + 200 微批本流最大时延）**：静态 RAM **`121.65 KB < 128 KB`**（SRAM 级满足；全镜像 Flash `758.56 KB > 512 KB`）；单 128 KB 扇区 Flash A/B 提交 **`1.83 s / 95.9±2.1 mJ`**（能耗较双扇区降 **47.2%**、提速 **40%**）；同板 200 微批 KWS Zero-20 实测 **`QA-OAS-Cum` `0/20` 重试（本流最大 `281.8 ms`, `AIA 68.62%`）** vs **`OAS-only` `20/20` 重试（累计 `87` 次，最大 `341.5 ms`、同类别数最高 `+53.5%`）**。
  - **`Gate R56-C1/C2/C3`（Stage 2 栈瘦身 + $n=3$ 重复 + 路线 B 低数据真片上 KWS 端到端注册 & Zero-20）**：`build_d192_q15` 全部应用 `.su` 单帧压至 `≤1,736 B`（`+0 B .bss`），全系统 8 KB 栈实测峰值 **`2,328–2,384 B / 8,192 B`**（裕量 `>5.8 KB`）；$n=3$ 重复 Stage 2 推理 `295.5 ms / 22.18±0.33 mJ`（CV `0.15%`）、W5 `17.46 s / 1.26±0.02 J`（CV `0.31%`）；**低数据单轮部署演示（`32–48` 语段/词；与全量 Table 2 `76.62%` 不可直接混比）：真片上原始语谱图 Base-15 (`96.00%→95.00%`) + `yes/stop/left` 3 未见新词注册（`17.16–17.34 s`）冷启动后 `N=1,050` 达 `90.86%`（`100.00%` 匹配同协议 PyTorch），全 4 任务 Zero-20 `N=1,000` 达 `66.10%`（`AIA 67.19%`，`99.70%` 匹配同协议 PyTorch，`0` 重试）**。
  - **`Gate R56-C4`（板上稠密 `Deep SLDA Q15/Q15` 基线与 OOM 证伪）**：朴素全稠密 $S+L$ 在 ARM GCC 链接直接 **OOM `+10,064 B`**；借用打包 Cholesky 工作区的混合稠密占 **`194.20 KB`**（较 TinyACL `Q15/Q15` 多 `+35.71 KB`、较 `Q7/Q7` 多 `+72.55 KB`），$n=3$ 重复算子 `batch(48) 3.22 ms / 222±3 µJ/样`、`consolidate 345 ms / 23.9±0.3 mJ`（固定 $\epsilon=10^{-4}$ 不含 OAS 遍历）。

---

## 3. 论文图表资产总览（Fig. 1–7 & Table 1–8，全自动 SSOT）

全部 7 张插图（[`paper_assets/figures/fig1..fig7.{pdf,png}`](../paper_assets/figures/)）与 8 张 booktabs LaTeX 表格（[`paper_assets/tables/table1..table8_*.tex`](../paper_assets/tables/)）及 Markdown 汇总（[`paper_assets/tables/tables_auto.md`](../paper_assets/tables/tables_auto.md)）均由 [`scripts/generate_paper_assets.py`](../scripts/generate_paper_assets.py) 自动生成并通过视觉与脚本核验：

| 资产 | 文件 | 核心展示内容与 Gate R56-A/B 修复要点 |
| :--- | :--- | :--- |
| **Fig. 1** | [`fig1_motivated_example.png`](../paper_assets/figures/fig1_motivated_example.png) | 统一同精度 `Q15/Q15` 跨模态 CIL 柱状图（标注 `Std B50 Holm-tied (-35.8 KB)` 与 `vs SLDA(1e-4)`）+ E0 同字节散点图 |
| **Fig. 2** | [`fig2_architecture_sram.png`](../paper_assets/figures/fig2_architecture_sram.png) | 5 级裸机流式 LDA 流水线（含 `Cum. Wigner QA-OAS (+4 B)` 与撕裂安全 A/B XIP）+ Actual-Code SRAM 分解（含 `Q7/Q7 Sim. 125.7 KB` 与 `F412ZG` 实测） |
| **Fig. 3** | [`fig3_pareto_multimodal.png`](../paper_assets/figures/fig3_pareto_multimodal.png) | 3 面板跨模态精度–SRAM 帕累托前沿（已补入 `Dense Q15/Q15` 与 `TinyACL Q7/Q7 (<128 KB SRAM)`，标明 `Holm-tied` 与 `vs 1e-4`） |
| **Fig. 4** | [`fig4_wigner_bitwidth_cliff.png`](../paper_assets/figures/fig4_wigner_bitwidth_cliff.png) | FP32→Q7 重试后精度与初始失败计数（新增零参数 `QA-OAS-Cum c_q'=1.0 (0/1,056)` 蓝色实线，KWS Q7 达 `71.3%`） |
| **Fig. 5** | [`fig5_gain_decomposition.png`](../paper_assets/figures/fig5_gain_decomposition.png) | **R56-B1 重构 7 步诚实归因瀑布图**：将 `Dense Q15/7 BaseCV` 调参恢复与零调参 `Wigner-only` / `QA-OAS-Cum`、打包省 SRAM 清晰拆离 |
| **Fig. 6** | [`fig6_fixed_shrink_sweep.png`](../paper_assets/figures/fig6_fixed_shrink_sweep.png) | **R56-B1 扩展 9 点扫描（$10^{-6}\text{–}3\times 10^{-2}$）** × `{Q15, Q10, Q7}` 对照零参数 `QA-OAS-Cum (c_q'=1.0)` |
| **Fig. 7** | [`fig7_wigner_theory_vs_empirical.png`](../paper_assets/figures/fig7_wigner_theory_vs_empirical.png) | **新增 A8 理论–实测三联图**：(a) 1,056 步单步 vs 累积界散点；(b) 微批 $T\in\{10,100,500\}$ 累积放大与单步 $c_q=2$ 崩溃；(c) $D\in\{64..384\}$ $\sqrt{D}$ 缩放（斜率 `0.49–0.52`, $R^2\ge 0.997$） |
| **Table 1–2** | [`table1_vision_2x2.tex`](../paper_assets/tables/table1_vision_2x2.tex) / [`table2_audio_kws.tex`](../paper_assets/tables/table2_audio_kws.tex) | 视觉 2×2 & 音频 KWS 主表；标明 3 类序均值 vs seed-42 Holm(112) 并列加粗、`SLDA 1e-4` 说明，新增 **`QA-OAS-Cum` Q7/Q7 终版行**（KWS Zero-20 `71.30%` 对齐 Table 3）并标注真板 Q7 见 Table 8 |
| **Table 3** | [`table3_e4_bitwidth_and_g4.tex`](../paper_assets/tables/table3_e4_bitwidth_and_g4.tex) | 单环境 CPU 确定性消融表（含 $\kappa_{\text{p50}}$、`Wigner-only`、`QA-OAS c_q=1.0/1.5/2.0` 与经验缩放模型 **`QA-OAS-Cum c_q'=1.0`** `0/1,056`，表注完整披露中位/极值与 `v2a`） |
| **Table 4** | [`table4_std_b50inc50.tex`](../paper_assets/tables/table4_std_b50inc50.tex) | 标准 `B50-Inc50` 端点精确对齐表：**仅加粗实测 `Novel-50` 终点**，补入 `QA-OAS-Cum` Q7/Q7 行并披露 `All-100` Holm 持平 |
| **Table 5** | [`table5_mcu_baselines_appendix.tex`](../paper_assets/tables/table5_mcu_baselines_appendix.tex) | 附录表：5 种 MCU 头端梯度/回放基线与 `QA-Cond` 消融 |
| **Table 6** | [`table6_gain_decomposition.tex`](../paper_assets/tables/table6_gain_decomposition.tex) | **R56-B1 重构 8 行诚实归因表**（含 `Base-CV`、9 点 `Oracle`、`Wigner-only`、`QA-OAS-Cum`、打包 XIP、Q15 原型） |
| **Table 7** | [`table7_multiseed_backbone.tex`](../paper_assets/tables/table7_multiseed_backbone.tex) | 双架构多骨干种子稳健性两段表（Part A: `Tiny-DSCNN` 9 骨干；Part B: `MV2-Tiny` 6 骨干 `E-1`，含 `Base-CV` 对照，共 15 独立骨干、`0/1,242` 失败） |
| **Table 8** | [`table8_f412_hardware_e2e.tex`](../paper_assets/tables/table8_f412_hardware_e2e.tex) | `NUCLEO-F412ZG + INA219` 完整硅验证三段表（Part A: 四配置含 `Q7/Q7 <128 KB SRAM` 单扇区/本流最大时延 + 板上稠密 `Deep SLDA` [no-OAS] 与 OOM 证伪；Part B: $n=3$ 重复 Stage 2 + 全 8 KB 栈 `2,384 B`；Part C: 路线 B 低数据单轮真片上 KWS 注册 `90.86%` 与 Zero-20 `66.10%`） |

---

## 4. 终态收尾（`Gate R56-D3` 已闭环）

当前 **`Gate R56-A`、`Gate R56-B`（含 `E-1/E-2/E-3`）、`Gate R56-C1~C4`、`Gate R3-C` 与 `Gate R56-D3` 已全部闭环**：
1. **`Gate R56-D3` 已完成验收**：已独立核验 [`literature_review_2023_2026_key_works.md`](literature_review_2023_2026_key_works.md) 的 12 篇最小核心集（+ 4 篇同伴 + 6 篇基石）并导出 [`paper_assets/references_r56_verified.bib`](../paper_assets/references_r56_verified.bib)、将 14 份 Round 1–4 与 Phase 0–2 历史文档归档至 [`docs/archive/`](archive/README.md)、并打里程碑 Tag **`v3.1-r56-verified`**；仓库已冻结就绪，待用户指令即可启动英文成稿与双盲匿名打包。

> **关联导航**：
> - 六轮评审演进与逐项闭环台账：[`docs/review_audit_ledger.md`](review_audit_ledger.md)
> - Round 5 & 6 联合审阅回复：[`docs/review_response_round5_6_20261220.md`](review_response_round5_6_20261220.md)
> - Round 5 & 6 整改计划：[`docs/rectification_plan_round5_6_20261220.md`](rectification_plan_round5_6_20261220.md)
> - 离线 6 步复现手册：[`docs/verification_runbook.md`](verification_runbook.md)
> - 2023–2026 关键文献综述（26 篇）：[`docs/literature_review_2023_2026_key_works.md`](literature_review_2023_2026_key_works.md)
