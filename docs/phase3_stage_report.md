# TinyACL v3.0 第三阶段综合报告（研究理论、实验数据台账、图表剖析与四轮评审闭环核查）

> **报告日期**：2026-12-18（Phase P3 `NUCLEO-F412ZG + INA219` Stage 1 & Stage 2 真机端到端闭环更新版）  
> **报告定位**：面向作者内部核验与投稿定稿的阶段性唯一综合台账（SSOT 汇总）。覆盖 **Phase 0 → Phase P2 → Round 2 Gate A–D → Round 3 Gate R3-A/B/D → Round 4 独立复核与消融补齐 → Phase P3 `NUCLEO-F412ZG (256 KB SRAM1) + INA219` Stage 1 & Stage 2 完整真机端到端硅验证**。  
> **编写原则**：
> 1. **严格溯源**：文中每一项数学公式、内存字节、精度指标与板级时延，均标注对应的代码文件（及行号）、`results_summary/` 或 `docs/logs/` 原始归档文件；涉及本地 `results/`（未纳入 git 追踪）的早期记录均显式注明。  
> 2. **严格客观**：采用中性学术表述，如实列出统计持平（`ns`）、Holm 多重比较校正后不再显著的项、固定超参在特定位宽下的对照表现，以及尚未完成硬件实测的硬边界，不做超出当前证据的推断。

---

## 0. 执行摘要与当前真实成熟度评估

截至 2026-12-18，TinyACL v3.0 已完成全部核心算法仿真、多类序与 Holm–Bonferroni 校正配对统计检验、3 独立骨干训练种子稳健性验证（`Tiny-DSCNN`）、纯 C99 零 `malloc` 裸机引擎双编译器离线验证、跨核对照板 `NUCLEO-H7A3ZI-Q` 三配置硅验证，以及**主目标 256 KB 物理硬件平台 `ST NUCLEO-F412ZG`（`STM32F412ZGT6 @ 100 MHz`, 256 KB 连续 SRAM1）+ 外部 `INA219` 的 Stage 1（三配置 SRAM/DWT/真 Flash A-B XIP/VCP `E8-Val`/7 窗口能耗）与 Stage 2（片上真端到端 BN 折叠 INT8 `Tiny-DSCNN` + `TinyACL D=192 Q15/Q15`、`+0 B` 额外 `.bss` Arena 复用、5 窗口端到端能耗）全闭环实测**。

| 评估维度 | 当前状态 | 已证实的客观事实（有代码/日志支撑） | 尚未证实或存在明确限制的边界 |
| :--- | :---: | :--- | :--- |
| **理论与数值机制** | ✅ 主干已立，A7 补齐 | 识别定点二阶 CL 两类失效（减法相消与量化致不正定）；推出闭式 Wigner 量化底噪项（$c_q=2.0$），在 10 轨×5 精度（`1,320` 次求解）与 2 折跨模态 CV 上实现 `0` 初始 Cholesky 失败；已补齐 Round 4 `Wigner-only` 与 `c_q=1.5` 消融（见 §2.2(g)） | 均匀独立量化误差假设为近似；“理论谱边界 vs 实测最小特征值”散点对照图（A8）与定点 Cholesky 舍入界（Higham 等）系统文献综述仍可作为投稿前加分项补齐 |
| **精度与统计稳健性** | ✅ Holm 校正已同步入表 | 112 组配对 McNemar 检验经 Holm（FWER=0.05）校正后 `64/112` 仍显著；预注册 28 组 `Q15/Q15` 主比较 `17/28` 仍显著（涵盖全部零重叠视觉与音频场景）；Table 1/2/4 加粗已按 Holm 校正同步更新；`Tiny-DSCNN` 3 骨干种子 `21/21` 领先两类量化二阶基线 | 同域 `50%-Ov.` 与量化 `Deep SLDA / FeCAM-Shared` 统计持平；`Std B50-Inc50 DSCNN` 经 Holm 校正后不再显著（已取消独占加粗），且 3 骨干种子均值优势收敛至 `+0.20–0.21 pp`；`MV2-Tiny` 尚未做多骨干种子；视觉绝对精度受限于冻结极小骨干（零重叠约 `36%`） |
| **内存与 C99 运行时** | ✅ Host + H7A3 + F412ZG 三端全验证 | GCC 16.2 & Clang 23.1 零警告通过 5 目标 + 2 负例；`H7A3` 与 `F412ZG` 三配置真 Flash XIP 全 PASS；`F412ZG` 静态 RAM `124.15–158.50 KB`（含 8 KB 栈，`+97.50 KB` 裕量）、`888 B` 实测栈水印、`0 B` W-RAM、`+0 B` 额外 `.bss` 承载 `30.00 KB` INT8 CNN Arena | `Q7/Q7` 仅在仿真验证，C99 `TINYACL_COV_BITS=7` 尚未实现（Gate R3-C 为可选扩展）；`Deep SLDA Q7/Q7` 重试引发的 WCET 抖动尚未在实板测量（严禁使用未实测的“3–4×”表述） |
| **物理 ≤256 KB 端到端与能耗** | ✅ **Phase P3 Stage 1 & 2 全闭环** | **`NUCLEO-F412ZG`（256 KB SRAM1 @ 100 MHz）+ 外部 `INA219` 全实测 PASS**（[`board_f412_results.md`](board_f412_results.md)）：VCP 零 Flash 膨胀 10 任务 `E8-Val`（`66.71/45.50%`，冷启动 PASS）；片上 `Tiny-DSCNN INT8` 端到端推理 `295.94 ms / 22.39 mJ`（TinyACL 分类头占 `+0.26%` 时延 / `+0.56%` 能耗）；完整 48 样本新关键词注册 + 双扇区 A/B 提交 `17.48 s / 1.269 J`（TinyACL 占 `199.7 mJ = 15.7%`，与 Stage 1 交叉吻合 `0.25%`） | 标量 C99 骨干 `295 ms` 为保守未 SIMD 化上界（未接 CMSIS-NN `__SMLAD`）；擦写中途物理拉拔断电注入（100× MOSFET）仍为可选增强项（当前由严格 NOR 撕裂写仿真 + 两板跨复位恢复共同支撑） |

---

## 1. 研究内容：核心原理、实验原理、数学理论与客观创新点

### 1.1 研究问题与硬件硬约束边界

本课题面向**物理片上 SRAM ≤ 256 KB、无动态内存分配（`malloc = 0 B`）、无原生 FP16 算术指令的裸机 Cortex-M4F 级微控制器**（主目标芯片：`STM32F412ZGT6`，Cortex-M4F @ 100 MHz，`256 KB` 单一连续 SRAM1 无 CCM、`1 MB` Flash，见 ST 官方文档 DS11139 / RM0402），研究**冻结 INT8 极小骨干网络上的流式二阶解析持续学习（Streaming Second-Order Analytic Continual Learning）**。

**必须明确的研究范式边界**：
- **冻结骨干（Head-Level CL）**：在线阶段仅增量更新线性判别分类头所需的二阶统计量与每类原型，不反向传播更新卷积骨干权重。因此，特征表达上限完全受限于出厂预训练的极小 INT8 骨干（`Tiny-DSCNN` 81,648 参数 ≈ `79.7 KB` INT8 Flash，`MobileNetV2-Tiny` 264,520 参数 ≈ `258.3 KB` INT8 Flash），不适用于需大幅重塑底层视觉表征的极端远域漂移任务。
- **统一对称峰值 SRAM 模型**（代码实现见 [`src/tinyacl/utils/sram_estimator.py#L1-L75`](../src/tinyacl/utils/sram_estimator.py#L1-L75) 与 [`sram_estimator.py#L188-L228`](../src/tinyacl/utils/sram_estimator.py#L188-L228)）：

$$\text{Peak SRAM} = B_{\text{state}} + \max\!\left(B_{\text{fwd\_arena}},\ B_{\text{solver\_ws}}\right) + B_{\text{stack}}\ (8\text{ KB}) + B_{\text{HAL}}\ (5\text{ KB})$$

其中所有对比方法与 TinyACL 均统一假设分类器权重矩阵 $W \in \mathbb{R}^{D \times K}$ 存放于 Flash 并通过 XIP 读取（`0 B` W-RAM），以确保公平对齐；同时在报告中并列公开 **Actual Code Layout**（按 `baselines.py` 与 C99 `sizeof` 实算）与 **Packed Lower-Bound**（假设将基线改写为打包下三角无常驻逆布局后的理论下界）两套口径。

---

### 1.2 核心算法与完整数学理论

TinyACL v3.0 在冻结 INT8 骨干提取的 L2 归一化原生特征 $z_i \in \mathbb{R}^D$（$D \in \{179, 192\}$，不进行固定线性随机投影扩维）上，由三个协同模块构成。

#### 模块 A：原生维 Chan/Welford 在线半正定（PSD）`Q15` 打包下三角散度累加与每类独立缩放原型

**问题背景（混合精度减法相消）**：经典二阶解析方法常维护总二阶矩 $A = \sum_i z_i z_i^\top$ 与每类特征和 $C_{:,c} = \sum_{i \in \mathcal{C}_c} z_i$，再于巩固阶段通过减法重构类内协方差：

$$\hat{\Sigma}_{\text{sub}} = \frac{1}{N} \tilde{A}^{(Q15)} - \sum_{c=1}^{K} \frac{N_c}{N} \tilde{\mu}_c^{(Q7)} \tilde{\mu}_c^{(Q7)\top}$$

当 $A$ 与 $C$ 分别以 `Q15` 与 `Q7` 存储时，两项独立量化误差的差值会破坏矩阵半正定性，在特征谱病态或正则系数较小时直接注入负特征值，引发 Cholesky 分解失败（参见 §2.2(b) E0c 实测：在合成与真实 CIFAR-100 共 5 组 runs / 10 条协议轨中，减法重构在小正则下共触发 `60/90` 次初始 Cholesky 失败，而直接累加为 `0/90`）。

**数学公式（Chan/Welford 批合并恒等式）**：对于新到达的微批 $\mathcal{B}$，按类别 $c$ 分组（批内样本数 $m_c$、批内均值 $\bar{z}_c = \frac{1}{m_c}\sum_{i \in \mathcal{B}_c} z_i$），结合历史累计样本数 $n_{c,\text{old}}$ 与历史均值 $\mu_{c,\text{old}} = \tilde{C}_{:,c} / n_{c,\text{old}}$，直接累加类内散度矩阵 $S_{\text{within}} \in \mathbb{R}^{D \times D}$：

$$\Delta S_c = \underbrace{\sum_{i \in \mathcal{B}_c} (z_i - \bar{z}_c)(z_i - \bar{z}_c)^\top}_{\succeq 0} + \underbrace{\frac{n_{c,\text{old}}\, m_c}{n_{c,\text{old}} + m_c}(\bar{z}_c - \mu_{c,\text{old}})(\bar{z}_c - \mu_{c,\text{old}})^\top}_{\succeq 0}$$

$$S_{\text{new}} = \mathcal{Q}_{b_S}\!\left(\tilde{S}_{\text{old}} + \sum_{c \in \mathcal{B}} \Delta S_c\right), \qquad C_{:,c,\text{new}} = \mathcal{Q}_{b_C}^{(c)}\!\left(\tilde{C}_{:,c,\text{old}} + \sum_{i \in \mathcal{B}_c} z_i\right)$$

- **半正定性保证**：由于 $\Delta S_c$ 是若干外积的正系数和，在精确算术下 $S_{\text{within}}$ 单调半正定递增，无减法相消，且不增加任何持久状态字节。
- **对称打包存储**：仅存储下三角 $T_D = D(D+1)/2$ 个元素（索引 $\text{idx}(i, j) = i(i+1)/2 + j,\ i \ge j$），相对稠密 $D \times D$ 矩阵节省近 $50\%$ 协方差状态 SRAM。原型矩阵 $C$ 采用按列（每类）独立对称缩放的 `Q7`（`int8_t`）或 `Q15`（`int16_t`），避免全局缩放下的类别间动态范围挤压。
- **代码溯源**：
  - Python 仿真：[`scripts/run_e0c_adaptive_shrinkage.py#L138-L162`](../scripts/run_e0c_adaptive_shrinkage.py#L138-L162)、[`scripts/run_p1_rectification.py#L239-L260`](../scripts/run_p1_rectification.py#L239-L260)。
  - C99 固件：[`firmware/tinyacl_mcu/tinyacl_v3.h#L55-L70`](../firmware/tinyacl_mcu/tinyacl_v3.h#L55-L70)（`tinyacl_state_t`）、[`firmware/tinyacl_mcu/tinyacl_v3.c#L107-L200`](../firmware/tinyacl_mcu/tinyacl_v3.c#L107-L200)（`tinyacl_update_batch`）与 [`tinyacl_v3.c#L210-L305`](../firmware/tinyacl_mcu/tinyacl_v3.c#L210-L305)（`tinyacl_update_batch_i8`，零 float 批缓冲）。
- **学术归属说明**：批式在线方差合并恒等式源自 Welford (1962) 与 Chan et al. (1979)，打包下三角存储为 LAPACK 标准格式；本文工作属于将其引入定点增量二阶 CL 内存布局以消除混合精度减法相消的工程–数值协同设计。

---

#### 模块 B：Wigner 量化底噪感知闭式收缩（`QA-OAS`）

即使采用 PSD 直接累加，当打包散度矩阵 $S$ 被量化至 $b$ 位有符号定点（`Q15`: $b=16, q_{\max}=2^{15}-1=32767$；`Q10`: $q_{\max}=511$；`Q7`: $q_{\max}=127$）后再反量化时，舍入扰动仍会使反量化协方差出现负特征值：

$$\hat{\Sigma}_b = \frac{\tilde{S}^{(b)}}{N} = \Sigma_{\text{true}} + E_b, \qquad E_b = E_b^\top$$

其中对称均匀量化步长为 $\Delta_S = \frac{\|S\|_\infty}{2^{b-1}-1}$，归一化到协方差尺度上的步长为：

$$\Delta_\Sigma = \frac{\Delta_S}{N} = \frac{\|S\|_\infty}{N\,(2^{b-1}-1)}$$

**Wigner 半圆律谱扰动推导**：
1. 在经典高分辨率均匀量化噪声近似下，假设误差矩阵 $E_b$ 的独立上/下三角元素近似服从零均值均匀分布 $E_{ij} \sim \mathcal{U}[-\Delta_\Sigma / 2,\ \Delta_\Sigma / 2]$，其方差为：
   $$\sigma_e^2 = \operatorname{Var}(E_{ij}) = \frac{\Delta_\Sigma^2}{12}$$
2. 由随机矩阵理论的 **Wigner 半圆律（Wigner Semicircle Law）**，对称随机噪声矩阵 $E_b \in \mathbb{R}^{D \times D}$ 的渐近特征值支集为 $[-2\sigma_e\sqrt{D},\ +2\sigma_e\sqrt{D}]$。代入 $\sigma_e = \Delta_\Sigma / \sqrt{12}$，可得负向谱边界幅度：
   $$\|E_b\|_2 \approx 2\sigma_e\sqrt{D} = 2 \cdot \frac{\Delta_\Sigma}{\sqrt{12}}\sqrt{D} = \sqrt{\frac{D}{3}}\,\Delta_\Sigma = \sqrt{\frac{D}{3}}\,\frac{\|S\|_\infty}{N\,(2^{b-1}-1)}$$
3. 由 Weyl 不等式，$\lambda_{\min}(\hat{\Sigma}_b) \ge \lambda_{\min}(\Sigma_{\text{true}}) - \|E_b\|_2 \ge -\|E_b\|_2$。在有限维度 $D \in \{179, 192\}$ 下，受限于 **Tracy–Widom 有限维谱边缘外溢**以及实际定点舍入误差在低位宽下并非严格独立同分布，仅取渐近边界 $c_q = 1.0$ 在全 10 轨评测中仍有 `61/1,320` 次初始 Cholesky 失败（`Q10: 3/264`, `Q7: 58/264`）。引入 $2\times$ 解析安全裕量 $c_q = 2.0$，并与 **Oracle Approximating Shrinkage（OAS，Chen et al., IEEE TSP 2010）** 的统计收缩项相加，构成闭式 **QA-OAS** 正则：

$$\rho = \operatorname{clip}_{[0,\, 0.999]}\!\left(\frac{(1 - 2/D)\operatorname{tr}(\hat{\Sigma}_b^2) + (\operatorname{tr}\hat{\Sigma}_b)^2}{(N + 1 - 2/D)\left(\operatorname{tr}(\hat{\Sigma}_b^2) - (\operatorname{tr}\hat{\Sigma}_b)^2 / D\right)}\right)$$

$$\alpha_{\text{OAS}} = \frac{\rho}{1 - \rho}\frac{\operatorname{tr}\hat{\Sigma}_b}{D}, \qquad \alpha_{\text{quant}}(b) = c_q \sqrt{\frac{D}{3}}\,\frac{\|S\|_\infty}{N\,(2^{b-1}-1)}, \qquad \alpha_{\text{eff}} = \alpha_{\text{OAS}} + \alpha_{\text{quant}}(b)$$

最终求解缩减类内协方差线性系统与精确 LDA / Mahalanobis 偏置：

$$(\hat{\Sigma}_b + \alpha_{\text{eff}} I)\, w_c = \mu_c, \qquad b_c = -\frac{1}{2}\mu_c^\top w_c, \qquad \hat{y}(z) = \arg\max_{c \in \mathcal{C}_{\text{seen}}}\left(z^\top w_c + b_c\right)$$

- **零额外 SRAM 计算**：$\operatorname{tr}(\hat{\Sigma}_b)$ 与 $\operatorname{tr}(\hat{\Sigma}_b^2) = \sum_i \hat{\Sigma}_{ii}^2 + 2\sum_{i>j} \hat{\Sigma}_{ij}^2$ 仅通过对打包下三角数组做一次顺序扫描并在标量 `double` 寄存器中累加即可求得（`0 B` 额外数组内存）。
- **代码溯源**：
  - Python：[`scripts/run_e0c_adaptive_shrinkage.py#L66-L85`](../scripts/run_e0c_adaptive_shrinkage.py#L66-L85)（`compute_quant_noise_floor`, `compute_oas_alpha`）。
  - C99：[`firmware/tinyacl_mcu/tinyacl_v3.c#L360-L471`](../firmware/tinyacl_mcu/tinyacl_v3.c#L360-L471)（`tinyacl_consolidate`）。
- **必须诚实指出的理论边界与局限**：
  1. 均匀 i.i.d. 量化噪声与 Wigner 半圆律是渐近随机矩阵近似，并非对任意确定性数据矩阵成立的绝对最坏情况确定性界（最坏情况确定性 Frobenius 界为 $O(D)\Delta_\Sigma$，会过度收缩）；
  2. 在 `Q15`（主部署位宽）下，$\alpha_{\text{quant}}(16)$ 仅为 $10^{-6}$ 量级（如 Host 日志中 `alpha_oas = 6.96e-5` vs `alpha_quant = 9.90e-7`），因此 **在 Q15 位宽下 `OAS-only (c_q=0)` 本身已是 `0/264` 失败**，Wigner 项的核心价值体现在 **低位宽（`Q12/Q10/Q7`）免调参稳定性** 与 **128 KB 级 `Q7/Q7` 位宽可移植性**；
  3. 2026-12-18 已补齐 `Wigner-only (无 OAS)` 与 `c_q = 1.5` 全 10 轨消融（见 §2.2(g) 第 4 条）；“理论边界 $-\Delta_\Sigma\sqrt{D/3}$ vs 实测最小特征值 $\lambda_{\min}(\hat{\Sigma}_b)$”散点对照图（A8）留作投稿前理论加分项。

---

#### 模块 C：存储–计算精度解耦的零 `malloc` C99 静态运行时与双扇区 A/B NOR Flash XIP

1. **存储–计算精度解耦**：ARM Cortex-M4F（FPv4-SP）与 M7（FPv5-D16）具有硬件单精度 `FP32` FPU，但无原生 `FP16` 算术指令。TinyACL 持久化态采用 `Q15` 打包散度 + `Q7/Q15` 原型，仅在批更新/巩固时反量化至暂态工作区 `tinyacl_workspace_t`（`float L_packed[T_D] + 3*float[D]`，`D=179` 为 `65.03 KB`，`D=192` 为 `74.62 KB`）执行原地打包下三角 Cholesky 分解与前向/后向三角回代（[`tinyacl_v3.c#L307-L346`](../firmware/tinyacl_mcu/tinyacl_v3.c#L307-L346)）。
2. **时分复用（Arena Overlay）**：因推理前向激活 Arena（`MV2-Tiny: 64 KB`, `Tiny-DSCNN: 36 KB`）与巩固阶段 Cholesky 工作区（`65.03–74.62 KB`）不在同一时刻活跃，二者在静态 SRAM 中共享内存池，峰值仅取 $\max(B_{\text{fwd\_arena}}, B_{\text{solver\_ws}})$。注：在端到端 F412ZG 部署时，需实测 TFLM/CMSIS-NN 实际 Arena 与原始输入缓冲（约 3 KB）是否仍满足叠加约束（见 §2.4）。
3. **零 W-RAM 流式提交与双扇区 A/B NOR Flash XIP**：巩固阶段按类别 $c = 0, \dots, K-1$ 逐列求解 $w_c \in \mathbb{R}^D$，立即经回调 [`flash_emit_w_col_cb`](../firmware/tinyacl_mcu/tinyacl_v3.c#L716-L727) 流式编程写入非活跃 Flash 槽位（Bank A/B 交替），全部分类头权重与持久化状态写完并计算双 CRC32 后，最后原子写入 32 字节对齐头部 `tinyacl_flash_header_t`（含 `commit_magic = 0x434F4D54` 与 `proto_bits` 跨位宽防混检字段，见 [`tinyacl_v3.h#L94-L103`](../firmware/tinyacl_mcu/tinyacl_v3.h#L94-L103)、[`tinyacl_v3.c#L575-L828`](../firmware/tinyacl_mcu/tinyacl_v3.c#L575-L828)）。推理时直接经 Flash XIP 内存映射读取 $W$，将原本 `71.6–76.8 KB` 的 RAM 分类头缓冲降至 **`0 B`**。

---

### 1.3 实验设计与验证原理

1. **为什么先做 E0 预注册门控（Kill-Gate）**：早期构想借鉴服务器端 ACL（如 RanPAC / ACIL）引入固定随机投影（`SeedRP`, $M \in \{512, 1024\}$）叠加低秩/分块近似。E0 在投入裸机固件前以等字节预算实测，发现线性投影 $\operatorname{rank}(ZP) \le D$ 在 $M > D$ 时制造 $M-D$ 个零特征值（条件数达 $4.48\times 10^{16}$），叠加低秩/分块压缩后在精度与 SRAM 上双输于原生维 $M=D$，因此自动触发 `BRANCH_B_LESS_IS_MORE_NATIVE_D_WINS`（[`results_summary/e0_verdict.json`](../results_summary/e0_verdict.json)）。需注意该负结果严格限定于**固定线性 RP + `<256 KB` 预算**，不否定含强非线性映射或大内存下的服务器端 RP 扩维。
2. **为什么构建视觉 2×2（重叠率 × 骨干）+ 音频 KWS 双模态评测**：
   - 在 **50% 基类预训练重叠（同域）** 场景下，交叉熵预训练已将基类特征压至近似正交的 Simplex ETF 几何，此时一阶原型与多种二阶收缩方法差距极小；
   - 在 **零重叠纯迁移（Zero-Overlap）**（如 CIFAR-10 预训练 → CIFAR-100 全 100 未知类，或 KWS 15 基词 → 20 全未知新词）下，冻结极小骨干特征呈现强各向异性谱坍缩，二阶类内协方差白化及自适应收缩的必要性才充分显现。
3. **为什么同时使用“配对 McNemar + Bootstrap + Holm 校正”和“3 独立骨干训练种子”**：
   - 对于闭式解析学习器，最终解 $W$ 理论上与类别到达顺序无关（`FP32` 方法在 3 个随机类序下的 `Last std = ±0.00%`，量化方法的 `±0.01–0.07%` 仅是舍入路径噪声），故类序方差不能充当统计显著性证据；
   - 全测试集配对精确 McNemar 与 10,000 次配对 Bootstrap 95% CI 衡量的是**给定固定骨干上的测试集抽样不确定性**（需辅以 Holm 校正控制多重比较假阳性）；
   - **R3-D1（3 独立骨干训练种子 `42/101/202`）** 则直接衡量**真实骨干预训练随机性方差**与跨种子排名一致性。

---

### 1.4 客观创新点重锚定（基于 Round 3–4 审稿反馈与增益拆解）

结合 [`docs/review_report_round3_20261215.md`](review_report_round3_20261215.md)、[`docs/review_report_round4_20261216.md`](review_report_round4_20261216.md) 与 [`docs/contribution_positioning_20261216.md`](contribution_positioning_20261216.md) 的客观评估，本工作不应包装为“颠覆性 ML 精度算法”，而应诚实定位为**面向极受限 MCU 的定点二阶解析持续学习数值–存储–硬件协同设计**：

| 贡献维度 | 客观内容界定 | 新颖性与说服力自评（实事求是） |
| :--- | :--- | :--- |
| **C1. 定点二阶 CL 失效机制刻画** | 系统识别并定量证明两类定点数值失效：（1）混合精度减法重构的灾难性相消；（2）低位宽协方差量化噪声致矩阵不正定；并经 7 点扫描证明不存在单一固定 $\epsilon$ 可同时保证 `Q7` 零失败与 `Q15` 高精度 | **中高**：提供了清晰的问题建模与反例实证；但需补齐与既有定点数值分析文献（Higham 等）的界限说明 |
| **C2. 量化底噪感知闭式收缩（`QA-OAS`）** | 基于 Wigner 半圆律推出随位宽 $b$ 和维度 $D$ 自适应缩放的闭式量化底噪项 $c_q\sqrt{D/3}\,\|S\|_\infty / (N(2^{b-1}-1))$，跨模态 2 折 CV 零调参保持 `0/1,320` 初始 Cholesky 失败，使协方差可压缩至 `Q7`（状态 SRAM 减半） | **最高（全文唯一具备解析推导的贡献点）**：但仍需补齐 `Wigner-only` 消融、`c_q=1.5` 及理论–实测最小特征值对照图以形成闭环命题 |
| **C3. 零 `malloc` / 零 W-RAM Flash XIP 静态运行时与硅验证** | 打包下三角 Chan/Welford + FP32 原地 Cholesky 与 Arena 时分复用 + 双扇区 A/B NOR Flash 原子持久化（`0 B` W-RAM）；省下的 `31.1–35.8 KB` SRAM 可回投升级原型至 `Q15`（在 `<=` 稠密 `Q15/Q7` 内存下达到近 FP32 精度） | **高（系统工程完整性，前提是完成 F412ZG P3）**：各单项存储/累加技巧属于成熟技术，价值在于面向 `<256 KB` MCU 的端到端协同集成与双编译器/多板硅验证 |
| **关于精度领先的诚实界定** | 相对 `Deep SLDA` 的同精度精度提升（零重叠视觉 `+1.77 pp`、音频 `+2.54–3.74 pp`）**主要由现成 OAS（Chen et al., 2010）替换固定 $\epsilon=10^{-4}$ 贡献**，再由打包节省的 SRAM 升级 `Q15` 原型贡献额外 `+0.11–0.86 pp`；同域 `50%-Ov.` 与量化二阶基线**持平** | **中（仅作为支撑证据，不单列为 ML 算法创新）** |

---

## 2. 实验矩阵与全量数据台账

### 2.1 实验体系整体安排与状态总览

| 编号 | 实验内容 | 核心执行脚本 | 核心落盘数据 / 日志 | 当前状态 |
| :--- | :--- | :--- | :--- | :---: |
| **E1** | 视觉 4 组 + 音频 1 组极小骨干预训练与同 checkpoint PTQ（FP32/INT8/INT4） | `scripts/run_e1_pretrain.py`、`scripts/run_kws_v3.py` | [`results_summary/e1_verified_final_ckpt.json`](../results_summary/e1_verified_final_ckpt.json)、[`results_summary/e2_v3_kws_full_summary.json`](../results_summary/e2_v3_kws_full_summary.json) | ✅ 已完成 |
| **E0** | 固定线性 RP 扩维（`SeedRP`）vs 原生维 $M=D$ 等字节 Kill-Gate（CIFAR-100, 108 runs） | `scripts/run_e0_kill_gate.py` | [`results_summary/e0_verdict.json`](../results_summary/e0_verdict.json)、[`results_summary/e0_kill_gate_v21.csv`](../results_summary/e0_kill_gate_v21.csv) | ✅ 已完成 |
| **E0b/E0c** | Raw Ridge 机理诊断 + 混合精度减法相消 vs Chan/Welford 对比 | [`scripts/run_e0c_adaptive_shrinkage.py`](../scripts/run_e0c_adaptive_shrinkage.py) | 本地 `results/e0b_cosine_lambda/`、`results/e0c_adaptive_shrinkage/` *(注：未入 git 追踪)* | ✅ 已完成 |
| **E2 / P1-2 / R2-B / R3-A** | 视觉 2×2（3 随机类序）、标准 `B50-Inc50`、音频 KWS（35 词 & Zero-20）全量基线（含 `Deep SLDA` / `FeCAM-Shared` 3 精度、5 种 MCU 头端梯度/回放基线、`QA-Cond`、Clean `Raw Ridge`） | `scripts/run_p1_rectification.py`、`scripts/run_r2_gate_b_patch.py`、`scripts/run_r3_rectification.py` | [`results_summary/p1_2_*.csv`](../results_summary/p1_2_vision_multiorder_summary.csv)、[`r2_*_patch_summary.csv`](../results_summary/r2_vision_multiorder_patch_summary.csv)、[`r3_*_patch_summary.csv`](../results_summary/r3_vision_multiorder_patch_summary.csv)、[`p1_3_kws_ridge_diag_summary.csv`](../results_summary/p1_3_kws_ridge_diag_summary.csv) | ✅ 已完成 |
| **R3-A2** | 全测试集配对精确 McNemar + 10,000 次 Bootstrap 95% CI（112 组）+ Holm FWER=0.05 核验并同步入表 | `scripts/run_r3_rectification.py`、`scripts/generate_paper_assets.py` | [`results_summary/r3_paired_significance.csv`](../results_summary/r3_paired_significance.csv)、[`paper_assets/tables/tables_auto.md`](../paper_assets/tables/tables_auto.md) | ✅ 已完成 |
| **R3-D1** | 3 独立骨干训练种子稳健性（`Tiny-DSCNN` seeds `42/101/202`，覆盖 7 组场景×协议） | `scripts/run_r3_multiseed_backbone.py` | [`results_summary/r3_multiseed_backbone_summary.csv`](../results_summary/r3_multiseed_backbone_summary.csv)、[`docs/logs/r3_multiseed.log`](logs/r3_multiseed.log) | ✅ `Tiny-DSCNN` 已完成 *(`MV2` 未跑)* |
| **E4 / P1-1 / R3-B / R4-A7** | 位宽稳定性悬崖（`FP32→Q7`, 10 轨 = 1,320 solves）、`OAS-only`、10 折 LOTO & 2 折跨模态 CV、7 点固定收缩扫描、**R4 `Wigner-only` & `c_q=1.5` 消融** | `scripts/run_p1_rectification.py`、`scripts/run_r3_cq_loto_cv.py`、`scripts/run_r4_wigner_ablation.py` | [`results_summary/p1_1_oas_ablation_summary.csv`](../results_summary/p1_1_oas_ablation_summary.csv)、[`r3_cq_loto_cv.csv`](../results_summary/r3_cq_loto_cv.csv)、[`r3_fixed_shrink_sweep_summary.csv`](../results_summary/r3_fixed_shrink_sweep_summary.csv)、[`r4_wigner_only_and_cq15_summary.csv`](../results_summary/r4_wigner_only_and_cq15_summary.csv) | ✅ 已完成 |
| **Host Gate G4** | 纯 C99 零 `malloc` 引擎双编译器（GCC 16.2 / Clang 23.1）5 目标 + 2 编译期负例 + 严格 NOR 撕裂写仿真 | `scripts/run_host_gate_all.py`、`firmware/tinyacl_mcu/Makefile` | [`docs/logs/host_gate_g4_all_raw.log`](logs/host_gate_g4_all_raw.log) | ✅ 已完成 |
| **H7A3 P2 / R2-D** | 跨核对照板 `NUCLEO-H7A3ZI-Q` @ 280 MHz 三配置真 Bank-2 Flash XIP + `0xA5` 栈水印 + `E8-Val`（2k/1k, seed-42） | `firmware/stm32h7a3_tinyacl/` | [`docs/board_h7a3_results.md`](board_h7a3_results.md)、[`docs/logs/h7a3_*_raw_20261215.log`](logs/h7a3_p2_serial_raw_20261215.log) | ✅ 已完成 |
| **Phase P3 (F412ZG Stage 1 & 2)** | **主目标板 `NUCLEO-F412ZG`（256 KB SRAM1 @ 100 MHz）+ 外部 `INA219`**：三配置 `.ld`/`.map`、真 F4 Flash A/B XIP、VCP 零 Flash 膨胀 10 任务 `E8-Val`、7 窗口能耗 + **Stage 2 片上真端到端 INT8 `Tiny-DSCNN`（`+0 B` Arena 复用）+ 5 窗口端到端能耗** | [`firmware/stm32f412_tinyacl/`](../firmware/stm32f412_tinyacl/)、[`scripts/run_f412_vcp_e8.py`](../scripts/run_f412_vcp_e8.py)、[`scripts/export_tiny_dscnn_int8_c.py`](../scripts/export_tiny_dscnn_int8_c.py) | [`docs/board_f412_results.md`](board_f412_results.md)、[`docs/logs/f412_*`](logs/f412_stage2_e2e_d192_q15_raw_20261218.log)、[`paper_assets/tables/table8_f412_hardware_e2e.tex`](../paper_assets/tables/table8_f412_hardware_e2e.tex) | ✅ **Stage 1 & 2 全部完成** |
| **Gate R3-C（可选）** | C99 `TINYACL_COV_BITS=7`（`Q7/Q7` 固件实现）+ 实板 `Deep SLDA Q7/Q7` 重试 WCET 分布 | 待编写（`tinyacl_v3.{h,c}` 扩展） | — | ⏳ 可选扩展 |

---

### 2.2 已测数据全量汇总（全部附原始出处）

#### (a) E1：跨模态极小骨干预训练与同权重 PTQ 量化核验
数据源：视觉 4 组来自 [`results_summary/e1_verified_final_ckpt.json`](../results_summary/e1_verified_final_ckpt.json)（严格同最终 `.pt` checkpoint 核验）；音频 1 组来自 [`results_summary/e2_v3_kws_full_summary.json`](../results_summary/e2_v3_kws_full_summary.json)（`run_kws_v3.py` 最终权重）。

| 模态 | 骨干网络 | 预训练任务 | 参数量 | INT8 Flash 估算 | 特征维 $D$ | FP32 Final | INT8 PTQ（掉点） | INT4 PTQ（掉点） |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 视觉 | `MobileNetV2-Tiny` (`w=0.35`) | CIFAR-100 Base-50 | 264,520 | ~258.3 KB | 179 | `75.82%` | `75.72%` (`+0.10 pp`) | `67.12%` (`+8.70 pp`) |
| 视觉 | `Tiny-DSCNN` (`w=1.0`) | CIFAR-100 Base-50 | 81,648 | ~79.7 KB | 192 | `71.36%` | `71.48%` (`-0.12 pp`) | `52.76%` (`+18.60 pp`) |
| 视觉 | `MobileNetV2-Tiny` (`w=0.35`) | CIFAR-10 全 10 类 | 264,520 | ~258.3 KB | 179 | `91.81%` | `91.76%` (`+0.05 pp`) | `83.76%` (`+8.05 pp`) |
| 视觉 | `Tiny-DSCNN` (`w=1.0`) | CIFAR-10 全 10 类 | 81,648 | ~79.7 KB | 192 | `88.13%` | `88.26%` (`-0.13 pp`) | `60.92%` (`+27.21 pp`) |
| 音频 | `Tiny-DSCNN` (`w=1.0`) | Speech Commands v2 Base-15 | 81,648 | ~79.7 KB | 192 | `96.56%` | `96.51%` (`+0.05 pp`) | `95.95%` (`+0.61 pp`) |

*客观结论*：INT8 PTQ 精度变化在 `-0.13` 至 `+0.10 pp` 之间（近似无损），可作为可靠冻结端侧特征提取器；INT4 PTQ 在视觉任务上损失 `8.05–27.21 pp`，仅适合作病态谱压力测试对照。

#### (b) E0 预注册门控与 E0c 减法相消实测
- **E0 Kill-Gate**（[`results_summary/e0_verdict.json`](../results_summary/e0_verdict.json)、[`results_summary/e0_kill_gate_v21.csv`](../results_summary/e0_kill_gate_v21.csv)）：在 ≤96 KB 解析状态预算下，最优扩维臂 `A2`（`SeedRP512, r=32`, 状态 `85.06 KB` = `1.71× A0`）在 Hard CIL AIA 上为 `55.13%`，低于原生维 `A0`（`49.64 KB`, `56.94%`）达 **`-1.80 pp`**（95% CI `[-1.94, -1.68]`）；超预算精确扩维 `A1`（`M=512`, `308.50 KB`）条件数高达 $4.48\times 10^{16}$。自动裁决 `BRANCH_B_LESS_IS_MORE_NATIVE_D_WINS`。同时该 JSON 明确标注 `Far-domain CORE50 Branch C check not yet executed`。
- **E0c 减法重构 vs Chan/Welford**（本地 `results/e0c_adaptive_shrinkage/*/e0c_adaptive_shrinkage.csv`，*未入 git 追踪*；对应脚本 [`scripts/run_e0c_adaptive_shrinkage.py`](../scripts/run_e0c_adaptive_shrinkage.py)）：在固定 `Q15` 散度 / `Q7` 原型与小正则 $\alpha=10^{-4}$ 下：
  - 合成 5 任务（`20261214_212214_synthetic_tiny_dscnn`）：减法重构 `chol_fail = 5/5`（CIL/SiB 均 `cond=INF`, Last `20.67% / 20.33%`），Chan/Welford `0/5`（`cond=63.7 / 64.0`, Last `28.00% / 28.33%`）。
  - 真实 CIFAR-100 `MV2` B50 W8（`20261214_213840`）：减法重构 `chol_fail = 3/10`（CIL）与 `9/10`（SiB, `cond=INF`, Last `45.07%`），Chan/Welford `0/10`（Last `50.09% / 50.29%`）。
  - 真实 CIFAR-100 `DSCNN` Zero-Ov. W8（`20261214_213939`）：减法重构 `chol_fail = 2/10`（CIL）与 `1/10`（SiB, Last `20.46%`），Chan/Welford `0/10`（Last `23.00% / 22.70%`）。
  - 真实 CIFAR-100 W4（`20261214_221423` MV2 & `20261214_221520` DSCNN）：减法重构 `5/10`–`10/10`（`cond=INF`），Chan/Welford 均 `0/10`。

#### (c) 双轨统一 Peak SRAM 台账（Actual Code Layout vs Packed Lower-Bound）
数据源：[`src/tinyacl/utils/sram_estimator.py`](../src/tinyacl/utils/sram_estimator.py) 与 [`paper_assets/tables/tables_auto.md#L6-L24`](../paper_assets/tables/tables_auto.md#L6-L24)（全行统一假设 Flash-XIP `W`，`Peak = State + max(Arena, Workspace) + 8 KB Stack + 5 KB HAL`）。

| 方法 | 实际代码布局（`baselines.py` / C99 `sizeof`） | MV2 `D=179 K=100`<br>(Actual / Packed LB) | DSCNN `D=192 K=100`<br>(Actual / Packed LB) | KWS 35w `D=192 K=35`<br>(Actual / Packed LB) | KWS Zero-20 `D=192 K=20`<br>(Actual / Packed LB) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `O-FSCIL (INT8 Proto)†` | 仅 Q7 原型 | `17.9 / 94.9` | `19.1 / 68.1` | `6.7 / 55.7` | `3.8 / 52.8` |
| `CORE-ACL (SeedRP512, r=32)` | Q15 低秩 + Q7 C | `85.1 / 162.1` | `85.1 / 134.1` | `52.6 / 101.6` | `45.1 / 94.1` |
| `Raw Ridge (Clean Q15)` | Packed Q15 + Q7 C | `49.6 / 127.7` | `55.7 / 143.3` | `43.5 / 131.1` | `40.7 / 128.3` |
| `Deep SLDA (Dense FP32)` | 稠密 $D\times D$ FP32 `sigma` + `mu` | `195.9 / 273.9*` *(LB 134.0/212.1)* | `219.8 / 307.4*` *(LB 148.6/236.2)* | `170.5 / 258.1*` *(LB 99.0/186.7)* | `159.2 / 246.8` *(LB 87.6/175.2)* |
| `Deep SLDA / FeCAM (Dense Q15/Q7)` | 稠密 $D\times D$ Q15 + Q7 `mu` | `81.2 / 159.3` *(LB 50.1/128.2)* | `91.9 / 179.6` *(LB 56.1/143.8)* | `79.0 / 166.6` *(LB 43.2/130.8)* | `76.0 / 163.6` *(LB 40.2/127.8)* |
| `Deep SLDA / FeCAM (Dense Q15/Q15)` | 稠密 $D\times D$ Q15 + Q15 `mu` | `98.7 / 176.7` *(LB 67.6/145.6)* | `110.7 / 198.3` *(LB 74.9/162.5)* | `85.5 / 173.2` *(LB 49.7/137.4)* | `79.7 / 167.4` *(LB 43.9/131.6)* |
| `Deep SLDA / FeCAM (Dense Q7/Q7)` | 稠密 $D\times D$ Q7 + Q7 `mu` | `49.9 / 128.0` *(LB 34.4/112.4)* | `55.9 / 143.6` *(LB 38.0/125.7)* | `43.0 / 130.6` *(LB 25.1/112.7)* | `40.0 / 127.6` *(LB 22.1/109.7)* |
| `FeCAM-Shared (Dense+Prec FP32)` | 稠密 `shared_S` + `shared_prec` | `321.0 / 399.1*` *(LB 134.0/212.1)* | `363.8 / 451.4*` *(LB 148.6/236.2)* | `314.5 / 402.1*` *(LB 99.0/186.7)* | `303.2 / 390.8*` *(LB 87.6/175.2)* |
| `FeCAM (Per-Class, Dense+Prec)` | $2K$ 个稠密 $D\times D$ FP32 | `24.5 MB*` *(LB 6.2 MB)* | `28.2 MB*` *(LB 7.1 MB)* | `9.9 MB*` *(LB 2.5 MB)* | `5.6 MB*` *(LB 1.4 MB)* |
| **`TinyACL v3.0 (Q7/Q7)`** *(仿真)* | 打包下三角 Q7 + Q7 C | `34.4 / 112.4` | `38.0 / 125.7` | `25.1 / 112.7` | `22.1 / 109.7` |
| **`TinyACL v3.0 (Q15/Q7)`** *(硅验证)* | 打包下三角 Q15 + Q7 C | `50.1 / 128.2` | `56.1 / 143.8` | `43.2 / 130.8` | `40.2 / 127.8` |
| **`TinyACL v3.0 (Q15/Q15)`** *(硅验证)* | 打包下三角 Q15 + Q15 C | `67.6 / 145.6` | `74.9 / 162.5` | `49.7 / 137.4` | `43.9 / 131.6` |
| `TinyACL FP32 Reference` | 打包下三角 FP32 + FP32 C | `134.0 / 212.1` | `148.6 / 236.2` | `99.0 / 186.7` | `87.6 / 175.2` |

*注：`*` 表示超出 `256 KB` SRAM 上限。需客观指出：在 `256 KB` 档位下，量化后的稠密 `Deep SLDA / FeCAM-Shared`（`159.3–198.3 KB`）同样可装入 `256 KB`；TinyACL 的打包存储优势是相对稠密代码节省 `31.1–35.8 KB` SRAM（若基线亦手工改写为打包下三角，则两者静态存储一致，见 Packed LB 列）。*

#### (d) E2 跨模态主基准汇总与 (e) 配对显著性 + Holm–Bonferroni 校正核验
数据源：主表均值来自 [`results_summary/p1_2_*.csv`](../results_summary/p1_2_vision_multiorder_summary.csv)、[`r2_*_patch_summary.csv`](../results_summary/r2_vision_multiorder_patch_summary.csv)、[`r3_*_patch_summary.csv`](../results_summary/r3_vision_multiorder_patch_summary.csv)；配对检验来自 [`results_summary/r3_paired_significance.csv`](../results_summary/r3_paired_significance.csv)（seed-42 全测试集配对精确 McNemar + 10,000 次 Bootstrap 95% CI；其中标准 `B50-Inc50` 检验对象为 `Novel-50`, $N=5{,}000$，其余视觉为全 100 类 $N=10{,}000$，音频 35 词为 $N=11{,}005$，音频 Zero-20 为 $N=5{,}504$）。

> **Holm–Bonferroni 多重比较独立核验（FWER = 0.05）**：
> - 全部 **112 组**检验：未校正 $p < 0.05$ 为 `76/112`；经全量 Holm(112) 校正后为 **`64/112`**（有效阈值 $p \le 1.042\times 10^{-3}$，最大通过 $p = 2.957\times 10^{-4}$），共 **12 组**原标 `*`/`**` 项转为 `ns`。
> - 仅针对预注册的 **28 组同精度 `Q15/Q15` 主比较**（`TinyACL Q15/Q15` vs `Deep SLDA Q15/Q15` 与 `FeCAM-Shared Q15/Q15`）：未校正 $p < 0.05$ 为 `22/28`；经 Holm(28) 校正与 Holm(112) 校正结果一致，均为 **`17/28`** 仍显著，以下 5 组转为 `ns`：`mv2_50ov SiB` vs SLDA（`+0.33 pp`, $p=0.044$）、`dscnn_50ov CIL/SiB` vs FeCAM（`+0.70 / +0.68 pp`, $p=0.030/0.036$）、`dscnn_50ov Std B50` vs SLDA/FeCAM（`+0.46 / +1.18 pp`, $p=0.038/0.017$）。
> - 下表统一呈现**同精度 `Q15/Q15` 主比较**（因 `TinyACL Q15/Q15` 峰值 `131.6–162.5 KB` 仍严格低于稠密 `Q15/Q15` 基线 `167.4–198.3 KB` 且低于稠密 `Q15/Q7` 基线 `159.3–179.6 KB`），同时如实标注 `Q15/Q7` 与 `Q7/Q7` 表现及 Holm 校正结果。

| 场景与协议（3 随机类序，Last Acc %） | `O-FSCIL†` | `Deep SLDA Q15/Q15` | `FeCAM-Sh. Q15/Q15` | `TinyACL Q7/Q7` | `TinyACL Q15/Q7` | **`TinyACL Q15/Q15`** | 同精 `Q15/Q15` 效应量 [95% CI] vs SLDA / FeCAM（Holm-28 判定） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **MV2 50%-Ov. CIL** | `48.73` | `50.44` | `50.76` | `50.19` | `50.68` | `50.74` | vs SLDA `+0.27 [-0.04,+0.58]` (**ns**) ｜ vs FeCAM `-0.06 [-0.64,+0.52]` (**ns**) |
| **MV2 50%-Ov. SiB** | `48.73` | `50.43` | `50.76` | `50.15` | `50.55` | `50.74` | vs SLDA `+0.33 [+0.02,+0.64]` (**ns** Holm) ｜ vs FeCAM `+0.00 [-0.59,+0.57]` (**ns**) |
| **DSCNN 50%-Ov. CIL** | `47.25` | `50.60` | `49.98` | `50.43` | `50.60` | `50.65` | vs SLDA `+0.08 [-0.19,+0.35]` (**ns**) ｜ vs FeCAM `+0.70 [+0.07,+1.34]` (**ns** Holm) |
| **DSCNN 50%-Ov. SiB** | `47.25` | `50.59` | `49.99` | `50.19` | `50.35` | `50.67` | vs SLDA `+0.07 [-0.20,+0.34]` (**ns**) ｜ vs FeCAM `+0.68 [+0.05,+1.31]` (**ns** Holm) |
| **MV2 Std B50-Inc50** *(Last / Novel-50)* | `34.22 / 31.00` | `38.94 / 36.38` | `39.60 / 37.12` | `38.16 / 35.51` | `39.92 / 37.53` | `39.96 / 37.57` | Novel-50: vs SLDA `+1.20 [+0.68,+1.72]` (**Sig**) ｜ vs FeCAM `+0.48 [-0.44,+1.40]` (**ns**) |
| **DSCNN Std B50-Inc50** *(Last / Novel-50)* | `37.85 / 35.76` | `43.45 / 41.86` | `42.72 / 41.11` | `42.94 / 41.25` | `43.89 / 42.40` | `43.82 / 42.30` | Novel-50: vs SLDA `+0.46 [+0.06,+0.88]` (**ns** Holm) ｜ vs FeCAM `+1.18 [+0.24,+2.12]` (**ns** Holm) |
| **MV2 Zero-Ov. CIL** | `15.12` | `18.65` | `17.72` | `18.23` | `18.79` | **`19.55`** | vs SLDA `+0.88 [+0.47,+1.29]` (**Sig**) ｜ vs FeCAM `+1.81 [+1.21,+2.39]` (**Sig**) |
| **MV2 Zero-Ov. SiB** | `15.12` | `18.65` | `17.72` | `18.11` | `17.84`* | **`19.51`** | vs SLDA `+0.90 [+0.49,+1.31]` (**Sig**) ｜ vs FeCAM `+1.81 [+1.20,+2.40]` (**Sig**) |
| **DSCNN Zero-Ov. CIL** | `20.74` | `34.14` | `31.11` | `32.56` | `35.89` | **`36.75`** | vs SLDA `+2.60 [+2.08,+3.12]` (**Sig**) ｜ vs FeCAM `+5.63 [+4.92,+6.36]` (**Sig**) |
| **DSCNN Zero-Ov. SiB** | `20.74` | `34.16` | `31.11` | `32.22` | `34.65` | **`36.71`** | vs SLDA `+2.52 [+2.00,+3.04]` (**Sig**) ｜ vs FeCAM `+5.57 [+4.86,+6.29]` (**Sig**) |
| **KWS 35w CIL** | `68.77` | `76.47` | `74.55` | `75.56` | `78.98` | **`79.09`** | vs SLDA `+2.28 [+1.86,+2.70]` (**Sig**) ｜ vs FeCAM `+4.16 [+3.62,+4.72]` (**Sig**) |
| **KWS 35w SiB** | `63.24` | `73.10` | `71.03` | `72.01` | `76.58` | **`76.52`** | vs SLDA `+2.35 [+1.94,+2.77]` (**Sig**) ｜ vs FeCAM `+4.22 [+3.66,+4.77]` (**Sig**) |
| **KWS Zero-20 CIL** | `60.44` | `72.75` | `68.57` | `70.38` | `76.24` | **`76.62`** | vs SLDA `+3.85 [+3.14,+4.60]` (**Sig**) ｜ vs FeCAM `+8.03 [+7.09,+8.99]` (**Sig**) |
| **KWS Zero-20 SiB** | `58.51` | `71.53` | `67.18` | `69.32` | `75.41` | **`75.69`** | vs SLDA `+3.83 [+3.12,+4.58]` (**Sig**) ｜ vs FeCAM `+7.98 [+7.03,+8.94]` (**Sig**) |

*补充透明披露*：
1. `*` 在 `MV2 Zero-Ov. Si-Blurry` 上，同精度 `Q15/Q7` 对照中 `TinyACL Q15/Q7`（`17.84%`）低于 `Deep SLDA Q15/Q7`（`18.78%`；seed-42 配对差 `-0.72 pp [-1.30, -0.14]`, raw $p=0.018$, Holm-112 后转为 `ns`），原因在于零重叠模糊流下 `Q7` 原型经强各向异性逆协方差放大误差；升至 `Q15/Q15` 后逆转为 `+0.90 pp`（Holm 显著）。
2. 在 `KWS 35w` 和 `Zero-20` 上，`TinyACL Q7/Q7`（`75.56 / 72.01 / 70.38 / 69.32%`）略低于**经重试后**的 `Deep SLDA Q7/Q7`（`76.22 / 72.89 / 70.77 / 69.68%`，差 `-0.36` 至 `-0.88 pp`），说明 `Q7/Q7` 的价值不在精度，而在确定性零重试与 `<128 KB` 内存边界。
3. 其他头端 MCU 梯度/回放基线在 [`paper_assets/tables/table5_mcu_baselines_appendix.tex`](../paper_assets/tables/table5_mcu_baselines_appendix.tex) 全部落后明显（`Finetune` `5.6–21.5%`、`Light-EWC` `5.6–22.6%`、`Light-LwF` `5.6–21.5%`、`LifeLearner-64KB` `5.6–21.6%`、`TTE-SparseCL` `3.0–10.9%`）；但如实而言，这些基线均为冻结特征头端线性微调，梯度灾难性遗忘是预期现象，真正可比的强基线是同为二阶解析的 `Deep SLDA` 与 `FeCAM-Shared`。
4. 音频 `Raw Ridge` 早期掉至 `40.80%` 的原因已在 [`results_summary/p1_3_kws_ridge_diag_summary.csv`](../results_summary/p1_3_kws_ridge_diag_summary.csv) 中归因为旧 `LowRankQRLS` 对 $C$ 使用全局 `Q7` 缩放并重复 740 次 mini-batch 重定量导致下溢；修复为 Clean `Q15/Q7` 后恢复至 `71.49%`（35w CIL）/`71.73%`（Zero-20 CIL），仍低于 `TinyACL Q15/Q7` `4.5–7.5 pp`。

#### (f) R3-D1：3 独立骨干训练种子稳健性（`Tiny-DSCNN` seeds `42 / 101 / 202`）
数据源：[`results_summary/r3_multiseed_backbone_summary.csv`](../results_summary/r3_multiseed_backbone_summary.csv) 与 [`docs/logs/r3_multiseed.log`](logs/r3_multiseed.log)（固定标准类序，3 次独立从零预训练 `Tiny-DSCNN`：CIFAR-10 测试精度 `88.13 / 88.30 / 88.07%`；CIFAR-100 B50 `71.36 / 71.28 / 72.08%`；KWS B15 `96.56 / 96.00 / 96.46%`）。

| 场景 × 协议（`Tiny-DSCNN`, 3 骨干种子 Last ± std %） | `Deep SLDA Q15/Q7` | `Deep SLDA Q15/Q15` | `FeCAM-Sh. Q15/Q7` | `TinyACL Q7/Q7` | `TinyACL Q15/Q7` | `TinyACL Q15/Q15` | `Q15/Q15` 相对 `SLDA Q15/Q7` 均值（最小值，胜率） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dscnn_zero` CIL | `33.79±0.29` | `33.73±0.36` | `30.56±0.48` | `31.92±0.45` | `35.38±0.49` | **`36.29±0.41`** | `+2.50` (`min +2.40`, `3/3`) |
| `dscnn_zero` Si-Blurry | `33.40±0.49` | `33.73±0.37` | `30.46±0.51` | `31.80±0.52` | `34.34±0.62` | **`36.26±0.40`** | `+2.87` (`min +2.76`, `3/3`) |
| `dscnn_50ov` Std B50-Inc50 | `43.06±0.33` | `43.05±0.33` | `42.68±0.16` | `42.43±0.30` | **`43.27±0.56`** | `43.26±0.51` | `+0.20` (`min +0.06`, `3/3`) |
| `kws_all35` CIL | `75.11±0.38` | `75.16±0.43` | `73.47±0.13` | `74.23±0.19` | `77.31±0.82` | **`77.56±0.77`** | `+2.46` (`min +2.12`, `3/3`) |
| `kws_all35` Si-Blurry | `68.87±0.31` | `68.95±0.37` | `66.90±0.14` | `67.54±0.25` | `72.79±0.91` | **`72.87±0.76`** | `+4.00` (`min +3.71`, `3/3`) |
| `kws_zero20` CIL | `72.33±0.34` | `72.34±0.48` | `68.94±0.48` | `70.44±0.23` | `75.21±0.92` | **`75.69±0.87`** | `+3.36` (`min +2.29`, `3/3`) |
| `kws_zero20` Si-Blurry | `71.30±0.60` | `71.32±0.63` | `68.09±0.25` | `69.39±0.50` | `74.17±1.00` | **`74.69±0.72`** | `+3.39` (`min +2.16`, `3/3`) |

*客观解读*：
- 真实骨干训练标准差为 `±0.29–1.00 pp`（远大于单骨干多类序的 `±0.01–0.07 pp`）。
- 在全部 7 组 × 3 种子 = `21` 次成对评估中，`TinyACL Q15/Q7` 与 `Q15/Q15` 对 `Deep SLDA` 与 `FeCAM-Shared` 均实现 **`21/21`** 排名领先，且三档位宽共 `0/477` 次初始 Cholesky 失败。
- **须坦诚指出**：在 `Std B50-Inc50` 上，3 骨干种子下的领先幅度由单种子 `seed-42` 的 `+0.48 pp` 收敛至仅 **`+0.20–0.21 pp`**（最小种子仅 `+0.03 / +0.06 pp`），与 Holm 校正将该项判为 `ns` 的结论相互印证；此外，`MobileNetV2-Tiny` 尚未执行多骨干种子训练。

#### (g) E4 / Gate C / R3-B1 / R3-B2：位宽稳定性与自适应收缩消融数据
数据源：[`results_summary/p1_1_oas_ablation_summary.csv`](../results_summary/p1_1_oas_ablation_summary.csv)（全 10 轨 × 5 精度 = `1,320` 次求解，每精度 `264` 次；W8 CIL 3 轨子集为 `72` 次/精度）、[`results_summary/r3_cq_loto_cv.csv`](../results_summary/r3_cq_loto_cv.csv)、[`results_summary/r3_fixed_shrink_sweep_summary.csv`](../results_summary/r3_fixed_shrink_sweep_summary.csv)。

1. **全 10 轨（`1,320` 次求解）初始 Cholesky 失败计数**：
   - `OAS-only (c_q=0)`：总计 **`450/1,320`**（`FP32: 0/264`, `Q15: 0/264`, `Q12: 42/264`, `Q10: 144/264` [W8 CIL 子集 `42/72`：MV2 `0/30`、DSCNN `30/30`、Audio `12/12`], `Q7: 264/264` [W8 CIL `72/72`]）。
   - `Fixed-Shrinkage SLDA (1e-4, online cov)`：总计 **`197/1,320`**（`FP32/Q15/Q12/Q10: 0/264`, `Q7: 197/264` [W8 CIL `48/72`]），且在 `Q15` 较 `QA-OAS` 损失 `0.19–3.74 pp`。
   - `QA-OAS (c_q=0.5 / 1.0 / 2.0 / 4.0)`：总失败分别为 **`314/1,320`**、**`61/1,320`**（`Q10: 3/264`, `Q7: 58/264`）、**`0/1,320`**、**`0/1,320`**。其中 `c_q=2.0` 在 `Q15` 相对 `OAS-only` 代价仅 `0.01–0.20 pp`（MV2 较 Naive `50.76%` 低 `-0.08 pp`）；`c_q=4.0` 在 `Q15` 与 `c_q=2.0` 基本持平，但在 `Q10/Q7` 掉点 `0.17–1.87 pp`。
2. **交叉验证（`r3_cq_loto_cv.csv`）**：在 10 折 LOTO 与 **2 折跨模态 CV** 中，最小零失败准则均确定性选中 `c_q = 2.0`；更具独立说服力的 2 折跨模态结果为：`vision_to_audio`（仅用 8 条视觉轨选参，验证 2 条音频轨）失败 **`0/120`**；`audio_to_vision`（仅用 2 条音频轨选参，验证 8 条视觉轨）失败 **`0/1,200`**。
3. **7 点固定收缩扫描（`r3_fixed_shrink_sweep_summary.csv`, $\epsilon \in [2\times 10^{-5}, 3\times 10^{-2}]$）**：
   - 使三轨道在 `Q7` 全部 `0/72` 失败的最小固定阈值为 $\epsilon^* = 3\times 10^{-4}$（`1e-4` 仍失败 `48/72`）。
   - 若部署固定 $\epsilon^* = 3\times 10^{-4}$，在 `Q15` 上相对 `QA-OAS (c_q=2.0)` 分别损失 **`-0.56 pp`**（MV2: `50.12 vs 50.68%`）、**`-3.59 pp`**（DSCNN Zero-Ov.: `32.31 vs 35.90%`）与 **`-5.80 pp`**（KWS Zero-20: `70.45 vs 76.25%`）。
   - *客观对照*：若仅看 `Q7` 单一位宽，事后选出的 oracle 固定值 `3e-4` 在视觉上与 `QA-OAS (c_q=2.0)` 持平（`50.17 vs 50.19%`、`32.58 vs 32.56%`），在音频上略高 `+0.42 pp`（`70.80 vs 70.38%`）。
4. **Round 4 §2.3 补测：`Wigner-only (无 OAS)` 反向消融与 `c_q = 1.5` 细粒度扫描（[`results_summary/r4_wigner_only_and_cq15_summary.csv`](../results_summary/r4_wigner_only_and_cq15_summary.csv)，全 10 轨 × 4 量化位宽 = `1,056` 次求解）**：
   - **全 10 轨初始 Cholesky 失败数**：`Wigner_only_cq1.0` 仍失败 **`61/1,056`**（`Q10: 2/264`, `Q7: 59/264`）；而 **`Wigner_only_cq1.5`、`Wigner_only_cq2.0`、`QA-OAS_cq1.5`、`QA-OAS_cq2.0` 全部实现 `0/1,056` 零失败**。
   - **如实发现 1（`c_q = 1.5` 边界分辨率）**：在细化网格 `{1.0, 1.5, 2.0}` 上，`c_q = 1.5` 已足以覆盖全部 10 轨有限维谱外溢达成 `0/1,056` 零失败，且在 `Q7` 上相比保守的 2 的幂次倍 `c_q = 2.0` 额外回升 `+0.53 pp`（DSCNN: `33.09% vs 32.56%`）与 `+0.86 pp`（KWS: `71.24% vs 70.38%`，甚至超过固定 `3e-4` oracle 的 `70.80%`）。故 `c_q = 2.0` 应严谨表述为“保守的 2× 整数/幂次安全系数”，而非唯一临界阈值。
   - **如实发现 2（`Wigner-only` 与 `OAS` 的互补边界）**：在 $N \gg D$ 的量化流（`Q15/Q10/Q7`）上，`Wigner_only (c_q=2.0)` 本身既达成 `0/1,056` 零失败，又在 `Q15` 上与 `QA-OAS` 精度完全持平或微高 `+0.02–0.07 pp`（`50.68 / 35.92 / 76.32%` vs `50.68 / 35.90 / 76.25%`）；保留 `OAS` 项的不可替代价值在于保证 **小样本早期任务（$N \sim D$）及无量化噪声极限（`FP32` 下 $\alpha_{\text{quant}}=0$）** 的统计正则化安全。

#### (h) Host Gate G4 与 NUCLEO-H7A3ZI-Q 三配置真机硅验证
数据源：[`docs/logs/host_gate_g4_all_raw.log`](logs/host_gate_g4_all_raw.log)、[`docs/board_h7a3_results.md`](board_h7a3_results.md) 及 4 份原始串口日志 [`docs/logs/h7a3_*_raw_20261215.log`](logs/h7a3_p2_serial_raw_20261215.log)。

- **Host Gate G4（GCC 16.2.0 & Clang 23.1.3，`-std=c99 -O3 -Wall -Wextra -Werror -pedantic`）**：5 目标（`test_d179`, `test_d192`, `test_d192_q15`, `test_bench_nowram`, `test_e8_val`）× 双编译器 + 2 项编译期维度/位宽失配 `#error` 负例全部 PASS；`max_rel_logit_err` 分别为 `8.05e-6` / `4.79e-5` / `1.51e-5`，`top1 = 32/32`，严格 NOR 撕裂写回滚（禁止 0→1 翻转 + 未提交截断回退）PASS。
- **NUCLEO-H7A3ZI-Q 真机矩阵（Cortex-M7 @ 280 MHz, Release `-O3`, `PWR_DIRECT_SMPS_SUPPLY`, Bank-2 192 KB 槽位真 Flash XIP, `0 B` W-RAM）**：

| 实测指标（`K=100`） | `D=179, Q15/Q7` (`MV2`) | `D=192, Q15/Q7` (`DSCNN`) | `D=192, Q15/Q15` (`DSCNN`) |
| :--- | :---: | :---: | :---: |
| **Static RAM (`data + bss`, Zero W-RAM)** | `123,148 B` (`120.26 KB`) | `139,112 B` (`135.85 KB`) | `158,312 B` (`154.60 KB`) |
| ↳ `state` / `workspace` (`sizeof`) | `50.13 / 65.03 KB` | `56.12 / 74.62 KB` | `74.88 / 74.62 KB` |
| **实测 `0xA5` 调用栈峰值 / 含 8 KB 保守栈总 RAM** | `864 B` / `128.26 KB` | `864 B` / `143.85 KB` | `864 B` / `162.60 KB` |
| **`sample_update` / `batch_update(48)`** | `5.896 ms` / `36.003 ms` | `6.698 ms` / `41.220 ms` | `6.695 ms` / `41.228 ms` |
| **`consolidate` / Flash XIP `predict_head`** | `80.580 ms` / `0.3266 ms` | `95.00 ms` / `0.3497 ms` | `95.00 ms` / `0.3497 ms` |
| **Bank-2 编程字节 / 擦除 / 编程耗时 (`err=0`)** | `122,976 B` / `55.3` / `167.9 ms` | `134,304 B` / `55.5` / `183.6 ms` | `153,504 B` / `55.4` / `209.5 ms` |
| **Gate G7a (`max_rel_err` / `top1` / `retries`)** | `8.17e-6` / `32/32` / `0` | `4.80e-5` / `32/32` / `0` | `1.50e-5` / `32/32` / `0` |
| **`E8-Val`（2k/1k, seed-42, Head-Only）** | `AIA 66.80%` (PT `66.79%`, `0.014 pp`)<br>`Last 46.20%` (PT `46.20%`, `0.000 pp`)<br>`Gen 13→36` 跨复位恢复 PASS | — *(未烧录 `D=192` E8 流)* | — *(未烧录 `D=192` E8 流)* |

*重要边界提示*：H7A3 片上 SRAM 为 `1.4 MB`，且上述 `predict_head`（`0.33–0.35 ms`）仅包含 100 类线性分类头，不包含卷积骨干推理时延；主目标 256 KB 物理硬件的真端到端与能耗实测见下方 **§2.2(i)**。

#### (i) Phase P3 主目标板 `NUCLEO-F412ZG`（物理 256 KB SRAM1）+ `INA219` Stage 1 & Stage 2 全实测
数据源：[`docs/board_f412_results.md`](board_f412_results.md)、11 份逐字原始日志 [`docs/logs/f412_*`](logs/f412_stage2_e2e_d192_q15_raw_20261218.log) 与自动生成的 [`paper_assets/tables/table8_f412_hardware_e2e.tex`](../paper_assets/tables/table8_f412_hardware_e2e.tex)。

1. **Stage 1（三配置物理 `<256 KB` SRAM1、真 F4 Flash A/B XIP、VCP 零 Flash 膨胀 `E8-Val`、7 窗口 `INA219` 能耗）**：
   - **静态内存（`STM32F412ZGT6 @ 100 MHz`, `STM32F412ZGTX_FLASH.ld`, 含 8 KB 保守栈, `0 B` 堆, `0 B` W-RAM）**：
     - `D=179, Q15/Q7`：`127,132 B`（**`124.15 KB`**，`+131.85 KB` 裕量，实测 HAL 仅 `~1.00 KB`，`0xA5` 栈水印 `888 B`）
     - `D=192, Q15/Q7`：`143,100 B`（**`139.75 KB`**，`+116.25 KB` 裕量，`888 B` 栈水印）
     - `D=192, Q15/Q15`：`162,300 B`（**`158.50 KB`**，`+97.50 KB` 裕量，`888 B` 栈水印）
   - **DWT 时延与 DWT 校钟 `INA219` 能耗**（全 LED 关闭，$V \approx 3.31\text{ V}$，$P_{\text{wfi}} = 22.81\text{–}23.76\text{ mW}$）：
     - `sample_update`：`23.83 / 27.40 / 27.40 ms` ｜ `1.687 / 1.966 / 2.207 mJ`（扣 WFI 动态 `1.144 / 1.315 / 1.568 mJ`）
     - `batch_update(48)` 每样本：`2.90 / 3.50 / 3.32 ms` ｜ **`204.8 / 252.8 / 247.4 µJ`**（动态 `138.8 / 169.8 / 170.0 µJ`，较单样本降能耗 `7.8–8.9×`）
     - `consolidate`（纯求解）：`355.2 / 392.1 / 387.5 ms` ｜ `24.28 / 27.37 / 26.61 mJ`（动态 `16.17 / 18.06 / 17.57 mJ`）
     - `predict_head`（100 类内部 Flash XIP）：**`0.776 / 0.830 / 0.831 ms`** ｜ **`81.4 / 94.1 / 85.6 µJ`**（动态 `63.7 / 74.4 / 66.2 µJ`）
     - 完整 A/B Flash 提交（擦除+巩固+编程+CRC32，`err=0x0`）：`1.88 s (99.0 mJ)`（1×128 KB 槽）/ `2.99 s (187.1 mJ)` / `3.05 s (187.3 mJ)`（2×128 KB 槽）
   - **零 Flash 膨胀 VCP 真实 10 任务 `E8-Val`（`D=179 Q15/Q7`, 8 样本微批在线流）**：`AIA = 66.71%`、`Last = 45.50%`（PyTorch 整批 `66.79% / 46.20%`）、`0` 次 Cholesky 重试、10× A/B Ping-Pong PASS、擦空 RAM 冷启动恢复 `Slot A Gen 15 = 45.50% PASS`。
2. **Stage 2（片上真端到端 BN 折叠 INT8 `Tiny-DSCNN` + `TinyACL D=192 Q15/Q15`）**：
   - **零依赖纯 C99 骨干与 `+0 B` 额外 SRAM 复用实证**：[`scripts/export_tiny_dscnn_int8_c.py`](../scripts/export_tiny_dscnn_int8_c.py) 导出 13 层折叠 INT8 权重（`89,040 B = 86.95 KB` Flash，全部 `N=3,914` KWS 测试样本特征余弦相似度 `0.999125`、精度 `-0.10 pp`）；`30,720 B`（`30.00 KB`）Ping-Pong 激活 Arena 直接覆盖复用在 `ws->L_packed`（`74,112 B`）中，链接器实测 `data + bss = 162,300 B`（与 Stage 1 配置 3 **逐字节一致 `+0 B`**），App Flash `501.46 KB < 512 KB`。
   - **片上 Gate G7b**：2 条真实 `32×32×3` KWS 语谱图在芯片上输出的特征与 PyTorch INT8 参考误差 **`4.470e-08`**（`cos_sim = 0.9999996 / 1.0000001`），`PASS`。
   - **端到端 5 窗口 `INA219` 实测**：
     - `BACKBONE_ONLY`（`Tiny-DSCNN INT8`, $N=30$）：`295.17 ms` ｜ `22.270 mJ`（动态 `15.525 mJ`）
     - `E2E_PREDICT`（骨干 + 100 类 Flash-XIP 分类头, $N=30$）：`295.94 ms` ｜ `22.394 mJ`（TinyACL 头仅增加 **`+0.77 ms / +0.26%`**、**`+0.125 mJ / +0.56%`**）
     - `E2E_SAMPLE_UPDATE`（骨干 + 单样本更新, $N=20$）：`322.56 ms` ｜ `24.206 mJ`（TinyACL 增加 `+27.39 ms / +8.49%`、`+1.936 mJ / +8.00%`）
     - `E2E_ENROLL_48`（**完整 48 样本新关键词注册 + 双扇区 A/B Flash 提交**）：**`17.479 s`** ｜ **`1,268.67 mJ`（`1.269 J` 总能耗，`869.27 mJ` 动态）**；其中 `48×` 骨干占 `1,068.94 mJ`（`84.3%`），整个 TinyACL 持续学习+巩固+A/B 持久化占 **`199.73 mJ`（`15.7%`）**，与 Stage 1 孤立算子加和 `199.22 mJ` 交叉一致至 **`0.25%`**。
   - *客观注记*：标量 C99 骨干（`295 ms`）未启用 CMSIS-NN `__SMLAD` SIMD，属于严格保守的端到端上界。

---

### 2.3 消融实验设计汇总（已有 6 组 + 待补 2 组）

| 消融编号 | 消融自变量与对照组 | 目的与当前结论 | 数据来源 / 状态 |
| :---: | :--- | :--- | :--- |
| **A1 (E0)** | 固定线性 `SeedRP`（$M=512/1024$ + 低秩/分块）vs 原生维 $M=D$ | 检验小预算下扩维有效性；结果：扩维多占 `1.7×` 内存且低 `-1.80 pp` | [`e0_verdict.json`](../results_summary/e0_verdict.json)（✅） |
| **A2 (E0c)** | 减法重构 `within_subtract` vs Chan/Welford `within_direct` | 验证混合精度减法相消消除效果；失败由 `60/90` 降至 `0/90` | 本地 `results/e0c_adaptive_shrinkage/`（✅） |
| **A3 (P1-1)** | `Naive(2e-5)` / `Fixed(1e-4)` / `OAS-only(c_q=0)` / `QA-OAS(c_q∈{0.5,1,2,4})` × 5 位宽 | 剥离 Wigner 底噪项相对纯 OAS 的独立稳定性作用；`OAS-only` 在 Q12/Q10/Q7 失败 `450/1,320`，`c_q=2.0` 为 `0/1,320` | [`p1_1_oas_ablation_summary.csv`](../results_summary/p1_1_oas_ablation_summary.csv)（✅） |
| **A4 (R2-B)** | 收缩估计器替换：`QA-Cond`（幂迭代条件数裁剪）vs `QA-OAS` | 检验 OAS 相对简单谱截断的收益；`QA-OAS` 在零重叠视觉与音频领先 `+2.2–4.3 pp` | [`table5_mcu_baselines_appendix.tex`](../paper_assets/tables/table5_mcu_baselines_appendix.tex)（✅） |
| **A5 (R3-B2)** | 7 点固定收缩 $\epsilon \in [2\times 10^{-5}, 3\times 10^{-2}]$ × `{Q15, Q10, Q7}` | 检验是否存在单一固定 $\epsilon$ 跨位宽通用；Q7 安全值 `3e-4` 在 Q15 掉点 `0.56–5.80 pp` | [`r3_fixed_shrink_sweep_summary.csv`](../results_summary/r3_fixed_shrink_sweep_summary.csv)（✅） |
| **A6 (R3-B4)** | 6 步增量归因：`Deep SLDA FP32 → Dense Q15/Q7 → +OAS → +Wigner → +Packed/XIP → +Q15 Proto` | 透明拆分精度增益与 SRAM 节省来源（OAS 贡献同精精度，打包贡献 `31–36 KB` 内存） | [`table6_gain_decomposition.tex`](../paper_assets/tables/table6_gain_decomposition.tex)（✅） |
| **A7 (R4-§2.3)** | **反向分支：`Wigner-only (无 OAS)` + `c_q = 1.5` 细粒度扫描（全 10 轨 = `1,056` 次求解）** | 实证 `Wigner-only (c_q≥1.5)` 与 `QA-OAS (c_q=1.5)` 均达成 `0/1,056` 零失败；`c_q=1.5` 在 Q7 较 `c_q=2.0` 回升 `+0.53–0.86 pp`（KWS `71.24%` 超过 `3e-4` oracle），而 OAS 负责小样本/$N\sim D$/FP32 统计正则极限 | [`r4_wigner_only_and_cq15_summary.csv`](../results_summary/r4_wigner_only_and_cq15_summary.csv)（✅） |
| **A8 (理论对照)** | **理论 Wigner 谱边界 $-\Delta_\Sigma\sqrt{D/3}$ vs 实测最小特征值 $\lambda_{\min}(\hat{\Sigma}_b)$** | 直接检验随机矩阵预测线是否将成功/失败配置清晰分离，提升论文理论深度 | ⏳ 待补（CPU 半天，无需硬件，见 [`contribution_positioning_20261216.md`](contribution_positioning_20261216.md#L39-L47)） |

---

### 2.4 剩余待测与可选扩展清单（Phase P3 主目标已闭环）

1. **✅ Phase P3 主目标（`NUCLEO-F412ZG` + `INA219` Stage 1 & Stage 2）已全部完成闭环**（见 §2.2(i) 与 [`docs/board_f412_results.md`](board_f412_results.md)）。
2. **可选硬件增强项（投稿前视周期决定）**：
   - **物理擦写中途掉电注入测试**：使用 GPIO 驱动 MOSFET 在 NOR Flash 擦除/编程中途随机切断供电 `100` 次，统计物理回滚成功率（当前由 Host 严格 NOR 撕裂写仿真 + H7A3/F412ZG 双板跨复位冷启动恢复 PASS 共同支撑）。
   - **Gate R3-C — `Q7/Q7` C99 固件与实测重试 WCET 分布**：在 `tinyacl_v3.{h,c}` 中增加 `TINYACL_COV_BITS=7` 分支并实测 `Deep SLDA Q7/Q7` 抖动重试时延分布。**在测得实板周期之前，严禁在任何正文或摘要中出现“3–4× WCET 抖动”表述。**
3. **投稿前轻量化理论与写作打磨项（纯 CPU / 文献）**：
   - 消融 **A8**（理论 Wigner 谱边界 $-\Delta_\Sigma\sqrt{D/3}$ vs 实测最小特征值 $\lambda_{\min}(\hat{\Sigma}_b)$ 散点图）；
   - 完成定点 Cholesky 稳定性、量化协方差估计与 Higham 舍入界相关文献的系统检索；
   - 按 6–8 页会议篇幅裁剪正文图表，完成双盲匿名化与历史过程文档归档。

---

### 2.5 可扩展实验方向（性价比与风险客观评估）

| 扩展方向 | 核心价值 | 预估成本 | 客观风险与建议 |
| :--- | :--- | :--- | :--- |
| **1. `NUCLEO-F411RE`（128 KB SRAM / 512 KB Flash）实板跑 `Q7/Q7`** | 给 `Q7/Q7` 与 Wigner 底噪项提供物理 128 KB 级落地场景（仅 `Tiny-DSCNN` 80 KB 音频/视觉轨，单 128 KB 扇区/槽）；主打**128 KB 级零重试确定性 WCET** | 硬件约百元；移植 1 周 | **SRAM 极紧**：按 8 KB 栈估算已达 `125.7 KB`，加上 TFLM 元数据与 3 KB 输入缓冲会超 128 KB，必须缩减栈预留至实测加余量（如 2 KB）并做缓冲复用；且按同等实测栈口径，部分基线也可能挤进 128 KB，**切勿宣称“唯一能装下”**，详见 [`iccad_submission_plan_20261216.md#L24-L44`](iccad_submission_plan_20261216.md#L24-L44) |
| **2. 理论边界维度缩放验证（$D \in \{64, 128, 192, 256\}$）** | 通过对特征做确定性截断/补维，验证最小特征值偏移是否严格按 $\sqrt{D}$ 缩放，大幅增强 C2 理论说服力 | CPU 0.5 天 | 风险极低、理论收益高，建议与 A8 合并完成 |
| **3. `MobileNetV2-Tiny` 3 独立骨干种子** | 补齐 R3-D1 仅覆盖 `Tiny-DSCNN` 的缺口，使双视觉骨干均具真实训练方差 | 云 GPU 约 2 小时 | 成本可控；若目标为期刊扩展版（TCAD/TECS）强烈建议补齐 |
| **4. 远域漂移基准（如 CORe50 / Branch C 检验）** | 检验冻结极小骨干在光照/背景/视角真实域偏移下的失效边界 | GPU 1–2 天 | 冻结极小骨干在极端远域下可能整体偏低，应客观定位为“边界探索”而非追求刷榜 |
| **5. 关键词新增应用端到端指标（`mJ/enroll`）** | 相比 CIFAR-100 36% 绝对精度，音频 KWS 新增 20 词达 `~75%` 更贴近真实 MCU 应用叙事 | 随 P3/F411 硬件同步测 | 高性价比，建议作为论文主打应用场景 |
| **6. Artifact Evaluation（AE）双盲复现包** | ESWEEK / ICCAD 均设 AE 徽章；本项目固件、Golden、CSV、脚本已高度齐备 | 1–2 天整理匿名化 | 强烈建议在投稿后准备 |

---

## 3. 实验数据图表逐项客观分析（Fig. 1–6 & Table 1–8）

本仓库全部 6 张矢量/位图（[`paper_assets/figures/`](../paper_assets/figures/)）与 **8 张 LaTeX 表格**（[`paper_assets/tables/`](../paper_assets/tables/)）及汇总 Markdown（[`paper_assets/tables/tables_auto.md`](../paper_assets/tables/tables_auto.md)）均由 [`scripts/generate_paper_assets.py`](../scripts/generate_paper_assets.py) 从 `results_summary/` 与实测硅日志自动生成，避免了手工抄录误差。以下逐张进行客观剖析（已于 2026-12-18 同步修复 Fig. 2 文字与 F412ZG 标注、Table 1/2/4 Holm 校正加粗、Table 3 R4 消融、Table 7 动态列最大加粗，并新增 Table 8 F412ZG 端到端硬件表）。

### 3.1 六张核心插图剖析（Fig. 1–6）

| 图号与文件 | 生成函数与数据源 | 展示内容与客观结论 | 统计/范围边界与当前已发现的待修瑕疵 |
| :--- | :--- | :--- | :--- |
| **Fig. 1** [`fig1_motivated_example.png`](../paper_assets/figures/fig1_motivated_example.png) | `build_fig1` ([`L114-L253`](../scripts/generate_paper_assets.py#L114-L253))；源：`r2/r3_*_patch_summary.csv`, `p1_2_*.csv`, `p1_1_oas_ablation_summary.csv` | 双栏动机图：(a) 对比 4 种代表场景下 `O-FSCIL†`、`Deep SLDA Q15/Q7`、`FeCAM-Shared Q15/Q7` 与 `TinyACL` 精度，呈现一阶原型在零重叠场景精度大幅下降而二阶方法保持高位的差异；(b) 展示 `OAS-only` 在 `Q10`/`Q7` 下触发 `42/72` 与 `72/72` 初始失败，而 `QA-OAS (c_q=2)` 为 `0/72` | **瑕疵 1**：Panel (a) 中 `TinyACL` 柱形在 Zero-Ov. 取 `Q15/Q15`、在 Std B50 与 KWS 取 `Q15/Q7`，而对比标注针对 `Deep SLDA Q15/Q7`（`+2.6`, `+4.1`），未在图面显式区分 iso-SRAM 与同精度口径；**瑕疵 2**：Std B50 标注的 `+0.5` 来自单骨干 `seed-42`，经 Holm 校正不显著且 3 骨干种子已收敛至 `+0.21 pp`，建议后续同步更新为同精度 `Q15/Q15` 对照并弱化 Std B50 差值标注 |
| **Fig. 2** [`fig2_architecture_sram.png`](../paper_assets/figures/fig2_architecture_sram.png) | `build_fig2` ([`L256-L338`](../scripts/generate_paper_assets.py#L256-L338))；源：`sram_estimator.py` 与 `board_f412_results.md` | (a) 五阶段裸机流水线框图 + `F412ZG (100 MHz, 256 KB SRAM1)` 实测摘要条（`124.2–158.5 KB`, `+0 B` E2E CNN Arena 复用, XIP `0.78–0.83 ms`, Enroll `1.27 J`）；(b) 实际代码布局堆叠柱状图，直观对比稠密 FP32 基线（OOM）、稠密 `Q15/Q7`（`179.6 KB`）与打包 `TinyACL`（`128.2–162.5 KB` 模型 / `124.2–158.5 KB` 实测） | **2026-12-18 已修复**：统一横轴 `FeCAM-PerClass = 24.5–28.2 MB OOM`（与 `tables_auto.md` 严格一致）、修正 `179.6 KB` 舍入、同步 F412ZG 真机数据；可选后续绘入 `Q7/Q7` (`125.7 KB`) 条形 |
| **Fig. 3** [`fig3_pareto_multimodal.png`](../paper_assets/figures/fig3_pareto_multimodal.png) | `build_fig3` ([`L344-L418`](../scripts/generate_paper_assets.py#L344-L418))；源：`p1_2_*.csv`, `r2/r3_*_patch_summary.csv` | 三面板多模态精度–SRAM 帕累托前沿：(a) Vision Std B50、(b) Vision Zero-Ov.、(c) Audio KWS Zero-20 SiB，标出 `256 KB` OOM 红线 | **瑕疵 1**：未绘入 Round 3 新增的 `Dense Q15/Q15` 基线点与 `TinyACL Q7/Q7` 点；**瑕疵 2**：Panel (a) 标注 `+0.5 vs SLDA` 属于单种子未校正差值，建议更新为更客观的效应量/多骨干种子说明；此外 6–8 页会议版篇幅紧张时可考虑将 Fig. 3 移入附录 |
| **Fig. 4** [`fig4_wigner_bitwidth_cliff.png`](../paper_assets/figures/fig4_wigner_bitwidth_cliff.png) | `build_fig4` ([`L423-L515`](../scripts/generate_paper_assets.py#L423-L515))；源：`p1_1_oas_ablation_summary.csv` | 三面板位宽稳定性曲线（`FP32 → Q15 → Q12 → Q10 → Q7`），清晰展示 `OAS-only` 在 `Q10/Q7` 的失败计数与 `Fixed 1e-4` 在 MV2 `Q7` 上的高方差波动（`±3.46%`），以及 `QA-OAS (c_q=2)` 全程零失败 | **客观提示**：该图仅展示 W8 CIL 3 轨子集（72 步/精度），且纵轴展示的是**重试回退后的最终精度**，因此在视觉上 `OAS-only` 与 `QA-OAS` 的 Q7 精度曲线差距相对温和（`0.09–1.70 pp`），需在图注中强调“红框标示的是触发不确定性重试的初始 Cholesky 失败率” |
| **Fig. 5** [`fig5_gain_decomposition.png`](../paper_assets/figures/fig5_gain_decomposition.png) | `build_fig5_gain_decomposition` ([`L518-L609`](../scripts/generate_paper_assets.py#L518-L609))；源：`p1_1`, `p1_2`, `r2/r3_*_patch_summary.csv` | 双轴 6 步增益与峰值 SRAM 拆解瀑布图，直接回应 Round 3 M7 质疑：将 `Deep SLDA FP32` 到 `TinyACL Q15/Q15` 逐步分解，直观揭示同精度精度跃升发生在 Step 3（`+OAS`），而 SRAM 下降 `31–36 KB` 发生在 Step 5（`+Packed & XIP`） | 视觉整洁、无标签重叠；**边界说明**：当前未包含 Round 4 建议的 `Wigner-only (无 OAS)` 对照分支，待消融 A7 完成后可在图注或附表中补充 |
| **Fig. 6** [`fig6_fixed_shrink_sweep.png`](../paper_assets/figures/fig6_fixed_shrink_sweep.png) | `build_fig6_fixed_shrink_sweep` ([`L611-L666`](../scripts/generate_paper_assets.py#L611-L666))；源：`r3_fixed_shrink_sweep_summary.csv` | 三面板 7 点固定收缩系数扫描（$\epsilon \in [2\times 10^{-5}, 3\times 10^{-2}]$）× `{Q15, Q10, Q7}`，以黑色空心圆圈标记所有含初始 Cholesky 失败的点，并用水平虚线标出 `QA-OAS (c_q=2)` 在各精度下的位置 | 非常直观地证明了“任何单一固定 $\epsilon$ 无法同时兼顾 `Q7` 零失败与 `Q15` 精度”；同时诚实保留了 `Q7` 单一位宽下固定 oracle `3e-4` 与 `QA-OAS` 持平或在音频上略高 `+0.42 pp` 的客观事实 |

---

### 3.2 八张核心数据表剖析（Table 1–8）

| 表号与文件 | 核心内容与数据来源 | 客观结论与状态 |
| :--- | :--- | :--- |
| **Table 1** [`table1_vision_2x2.tex`](../paper_assets/tables/table1_vision_2x2.tex) | 视觉 2×2 全因子（3 随机类序，17 行方法，含 `Q7/Q7`、`Dense Q15/Q15` 与 `Per-Class FeCAM` 上界对照） | **已按 Holm–Bonferroni FWER=0.05 更新加粗**：同域 50%-Ov. 准确多方法并列加粗；零重叠 4 列由 `TinyACL Q15/Q15` 独占领先且全部通过 Holm 校正（6–8 页会议正文可裁剪为同精度 `Q15/Q15` 精简主表，其余行移至附录） |
| **Table 2** [`table2_audio_kws.tex`](../paper_assets/tables/table2_audio_kws.tex) | 音频 KWS 35 词与 Zero-20（3 随机类序，17 行，含 Clean `Raw Ridge` 与全部 `Q7/Q7`、`Q15/Q15` 对照） | 全部 4 列由 `TinyACL Q15/Q7` 与 `Q15/Q15` 稳健领先（全部通过 Holm 校正）；同时透明呈现 `TinyACL Q7/Q7` 略低于重试后 `Deep SLDA Q7/Q7` |
| **Table 3** [`table3_e4_bitwidth_and_g4.tex`](../paper_assets/tables/table3_e4_bitwidth_and_g4.tex) | Gate C + Round 4 精确位宽稳定性消融（W8 CIL 3 轨 = 72 步/精度，含 `OAS-only`、`Wigner-only (c_q=2)` 与 `QA-OAS (c_q=1.5/2.0)`） | 精确呈现 OAS 与 Wigner 各自作用与全 10 轨 1,320 步失败总数 |
| **Table 4** [`table4_std_b50inc50.tex`](../paper_assets/tables/table4_std_b50inc50.tex) | 标准 CIFAR-100 `B50-Inc50`（`T0=50 + 10×5`，报告 AIA、Last、Novel-50） | **2026-12-18 已按 Round 4 §2.1 修复**：`Tiny-DSCNN` 与 `MV2-Tiny` 均采用 Holm–Bonferroni FWER=0.05 校正判定并列加粗，取消 `DSCNN` 独占加粗 |
| **Table 5** [`table5_mcu_baselines_appendix.tex`](../paper_assets/tables/table5_mcu_baselines_appendix.tex) | 附录表：5 种 MCU 头端梯度/回放基线（`Finetune`, `Light-EWC`, `Light-LwF`, `LifeLearner-64KB`, `TTE-SparseCL`）及 `QA-Cond` 消融 | 统一 3 类序评测，证明冻结头端梯度微调的严重遗忘问题与 `QA-OAS` 相对 `QA-Cond` 的收益；定位为附录对照表 |
| **Table 6** [`table6_gain_decomposition.tex`](../paper_assets/tables/table6_gain_decomposition.tex) | 6 步增量增益与 Peak SRAM 拆解表（与 Fig. 5 数值逐一对应） | 高度透明地拆解了精度与内存各自来源，避免将 OAS 或打包效果混为一谈 |
| **Table 7** [`table7_multiseed_backbone.tex`](../paper_assets/tables/table7_multiseed_backbone.tex) | `Tiny-DSCNN` 3 独立骨干训练种子稳健性表（7 列，含 `0/477` 初始失败动态统计） | **2026-12-18 已修复加粗逻辑**：改为动态按列最大值（`±0.05 pp` 内并列）加粗，`Std B50-Inc50` 列正确并列加粗 `Q15/Q7` (`43.27±0.56`) 与 `Q15/Q15` (`43.26±0.51`) |
| **Table 8** [`table8_f412_hardware_e2e.tex`](../paper_assets/tables/table8_f412_hardware_e2e.tex) | **新增（Phase P3 硅验证主表）**：`NUCLEO-F412ZG`（256 KB SRAM1 @ 100 MHz）+ 外部 `INA219` Stage 1（三配置内存/时延/能耗）与 Stage 2（真端到端 `Tiny-DSCNN INT8 + TinyACL` `+0 B` 复用、推理 `22.39 mJ`、48 样注册 `1.269 J`） | 完整回应 Round 1–4 对 `<256 KB` 物理硬件、真端到端骨干与实测 `INA219` 能耗的全部核心诉求，且 Stage 1/2 交叉一致性达 `0.25%` |

---

## 4. 四轮独立评审发现的主要问题与整改闭环台账（Round 1 → Round 4）

本项目在推进过程中共经历了四轮独立严格评审（2026-12-15 至 2026-12-16），逐轮推动了内存口径统一、缺失强基线补全、离线可复现性修复、三配置真机硅验证、配对统计检验与多骨干种子验证。以下基于全部四轮评审原件与回复文档做客观闭环审计。

### 4.1 四轮评审演进总览

| 轮次与文档 | 评审聚焦点 | 论文就绪度评估（EDA 会议 / 系统会议） | 本轮核心推进 |
| :--- | :--- | :---: | :--- |
| **Round 1** ([`review_report_20261215.md`](review_report_20261215.md)) | 峰值 SRAM 漏算 Cholesky 工作区、“`<128 KB`”不成立、无真 Flash/XIP、缺 `Deep SLDA` 与 `OAS-only` 消融、旧数据不一致 | `B` (DATE/DAC/ICCAD)<br>`C+` (MLSys/SenSys) | 执行 Phase P0–P2：统一对称峰值 SRAM 公式、撤回 `<128 KB`、补齐 `Deep SLDA`/`FeCAM`/`OAS-only`/多类序/标准 B50、实现真实 H7A3 Bank-2 Flash XIP 与 `E8-Val`；纠正了评审方对 F412 SRAM 非连续的误判（第二轮撤回） |
| **Round 2** ([`review_report_round2_20261215.md`](review_report_round2_20261215.md)) | 3 项 CRITICAL：Host Gate 5 目标离线不可复现（`test_d192_q15` FAIL）、基线内存与实现不符、OAS 消融计数夸大；“12/12 全胜”残留、F412 1 MB Flash 扇区映射、仅验证 `D=179` | `B−` (DATE/DAC/ICCAD)<br>`C+` (MLSys/SenSys) | 执行 Gate A–D：提交 3 份独立 Golden + `#error` 守卫 + 双编译器日志 PASS；建立 Actual Code / Packed LB 双轨 SRAM；修正 `42/72` / `72/72` / `0/1,320` 精确计数；补齐量化 `FeCAM-Shared` 与 5 种 MCU 基线；完成 H7A3 三配置全硅验证与 DS11139 勘误 |
| **Round 3** ([`review_report_round3_20261215.md`](review_report_round3_20261215.md)) | 叙事与统计深度：跨精度比 Δ（M1）、“8/8 全胜”反弹（M2）、事实小差（M3）、Wigner 项未用于部署位宽（M4）、`c_q=2` 选择泄露（M5）、固定收缩仅测 `1e-4`（M6）、相对 Deep SLDA 增益来源（M7）、`O-FSCIL†` 说明（M8）、3 类序无统计方差（M9） | `B+` (DATE/DAC/ICCAD)<br>`C+ → B−` (MLSys/SenSys) | 执行 Gate R3-A/B/D：补齐 `Dense Q15/Q15` 基线与 `Q7/Q7` 行、112 组配对 McNemar+Bootstrap、10 折 LOTO & 2 折跨模态 CV、7 点固定收缩扫描、6 步增益拆解（Fig. 5 / Table 6）、`Tiny-DSCNN` 3 独立骨干种子（Table 7） |
| **Round 4** ([`review_report_round4_20261216.md`](review_report_round4_20261216.md)) | 复核 Round 3 产物并直指剩余硬缺口：112 组未做 Holm 校正（§2.1）、缺 `Wigner-only` 与 `c_q=1.5`（§2.3）、`Q7/Q7` 定位与未测 WCET 警示（§2.4）、主比较统一与文献补检（§2.6–2.8）、2027 投稿窗口现实评估（§1） | 明确建议 **ICCAD 2027 / ESWEEK CODES+ISSS 2027**（需先完成 F412 P3）或 **IEEE TCAD / ACM TECS** | 已完成独立 Holm 重算与本报告全面核查；`Wigner-only`、理论–实测最小特征值图、Gate R3-C 与 Phase P3 列入下一阶段待办 |

---

### 4.2 关键问题逐项闭环审计台账

| 轮次 & 严重度 | 问题摘要 | 当前状态 | 整改结果与可验证证据 |
| :---: | :--- | :---: | :--- |
| R1 CRITICAL | 峰值 SRAM 漏算 Cholesky 工作区，“`<128 KB`”主张不成立 | ✅ **已闭环** | [`sram_estimator.py#L188-L228`](../src/tinyacl/utils/sram_estimator.py#L188-L228) 统一公式对齐 C99 `sizeof`；全仓收回 `<128 KB` 并锚定 `<256 KB`（`127.8–162.5 KB`） |
| R1 CRITICAL | 无真实 NOR Flash 擦写/XIP 路径，`NO_W_RAM` 回退 Golden，C99 缺 `Q15` 原型 | ✅ **已闭环** | [`tinyacl_v3.c#L575-L828`](../firmware/tinyacl_mcu/tinyacl_v3.c#L575-L828) 实现真实双扇区 A/B 驱动 + 流式写 `W` + XIP 读取；`TINYACL_PROTO_BITS=15` 已在 Host 与 H7A3 三配置通过（[`board_h7a3_results.md`](board_h7a3_results.md)） |
| R1 CRITICAL | 主目标 `STM32F412ZG` 端到端与 `INA219` 能耗未实测 | ✅ **已闭环（Stage 1 & 2）** | 已在物理 `NUCLEO-F412ZG` (256 KB SRAM1 @ 100 MHz) + 外部 `INA219` 上完成三配置 SRAM/DWT/真 Flash A-B/VCP `E8-Val` + 片上 INT8 `Tiny-DSCNN` 端到端（`+0 B` 复用、`22.39 mJ` 推理、`1.269 J` 48 样注册），见 [`board_f412_results.md`](board_f412_results.md) 与 Table 8 |
| R1 MAJOR | 缺失 `Deep SLDA`、`FeCAM` 基线与 `OAS-only (c_q=0)` 消融；E1 旧 4 类子集错误 | ✅ **已闭环** | 已补齐全部对照（[`p1_1_oas_ablation_summary.csv`](../results_summary/p1_1_oas_ablation_summary.csv)、[`p1_2_*.csv`](../results_summary/p1_2_vision_multiorder_summary.csv)）及同 checkpoint E1 重评（[`e1_verified_final_ckpt.json`](../results_summary/e1_verified_final_ckpt.json)） |
| R2 CRITICAL | Host Gate 5 目标离线不可复现（Golden 被覆盖致 `test_d192_q15` FAIL） | ✅ **已闭环** | 3 份独立 Golden + `#error` 编译期防错断言 + GCC/Clang 双编译器 5 目标 & 2 负例全部 PASS（[`host_gate_g4_all_raw.log`](logs/host_gate_g4_all_raw.log)） |
| R2 CRITICAL | 基线主表 SRAM 与实际代码实现不符 | ✅ **已闭环** | [`tables_auto.md#L6-L24`](../paper_assets/tables/tables_auto.md#L6-L24) 全表公开 Actual Code Layout 与 Packed Lower-Bound 双轨数据 |
| R2 CRITICAL | OAS 消融 `42/72` 误写为 `72/72`、任务数与命名混淆 | ✅ **已闭环** | Table 3 与 `tables_auto.md` 精确区分 W8 CIL `42/72`（Q10）/ `72/72`（Q7）与全 10 轨 `0/1,320`，命名消歧为 `Fixed-Shrinkage SLDA (1e-4, online cov)` |
| R2 MAJOR | H7A3 仅测 `D=179 Q15/Q7`；“12/12 全胜”与 `E8-Full` 范围夸大 | ✅ **已闭环** | 完成 H7A3 全部三配置实板验证（[`h7a3_d192_q7_*`](logs/h7a3_d192_q7_serial_raw_20261215.log)、[`h7a3_d192_q15_*`](logs/h7a3_d192_q15_serial_raw_20261215.log)）；降级命名为 `E8-Val`；历史文档加 `SUPERSEDED` 横幅 |
| R3 M1–M3, M8 | 跨精度比 Δ、“8/8 全胜”反弹、文档小矛盾、`O-FSCIL†` 说明不足 | ✅ **已闭环** | 补全 `Dense Q15/Q15` 基线，主表按同精度对齐；清零残留全胜表述；补齐 `KWS Zero-20` (`127.8 KB`) 与 `E8-Val` `0.014/0.000 pp` 精确标注；`O-FSCIL†` 明确定位为简化头端一阶参考 |
| R3 M5–M7 | `c_q=2` 选择泄露、固定收缩仅测 `1e-4`、相对 Deep SLDA 增益归因不明 | ✅ **已闭环** | 10 折 LOTO & 2 折跨模态 CV（[`r3_cq_loto_cv.csv`](../results_summary/r3_cq_loto_cv.csv)）、7 点固定收缩扫描（[`r3_fixed_shrink_sweep_summary.csv`](../results_summary/r3_fixed_shrink_sweep_summary.csv)、Fig. 6）、6 步增益拆解（Fig. 5 / Table 6） |
| R3 M9 | 3 类序不产生真实训练方差，缺显著性检验与多骨干种子 | ✅ **已闭环（DSCNN）** | 已完成 112 组 McNemar+Bootstrap+Holm 同步改表与 `Tiny-DSCNN` 3 独立骨干种子（[`r3_multiseed_backbone_summary.csv`](../results_summary/r3_multiseed_backbone_summary.csv)）；`MV2-Tiny` 多骨干种子列为期刊版可选扩展 |
| R3 M4 / R4 §2.4 | Wigner 项未用于实板部署位宽、`Q7/Q7` 价值定位不清、WCET “3–4×” 未实测 | 🟡 **定位收束，R3-C 可选** | 已严禁引用未实测“3–4×”表述；`Q7/Q7` 定位为位宽可移植性/附录方案（不再夸大为“唯一 <128 KB”）；Gate R3-C 作为可选扩展 |
| R4 §2.1 | 112 组配对检验未做多重比较校正 | ✅ **已闭环** | 已将 Holm(112) 与 Holm(28) 写入 `generate_paper_assets.py` 并重生成 Table 1/2/4 与 `tables_auto.md`（取消 5 项非显著独占加粗） |
| R4 §2.3 | 缺失 `Wigner-only (无 OAS)` 反向消融与 `c_q=1.5` 补点 | ✅ **已闭环** | 由 [`scripts/run_r4_wigner_ablation.py`](../scripts/run_r4_wigner_ablation.py) 在全 10 轨运行并落盘至 `results_summary/r4_wigner_only_and_cq15_summary.csv` 并合入 Table 3 |
| R4 §2.7–2.8 | 定点 Cholesky / Higham 舍入界相关文献未系统补检；历史文档未归档 | ⏳ **投稿前打磨** | 计划在撰写英文正文期间完成相关文献检索与历史文档归档，正文严格保持中性学术措辞 |

---

### 4.3 投稿窗口与核心风险客观评估

综合 [`docs/review_report_round4_20261216.md#L22-L56`](review_report_round4_20261216.md#L22-L56) 与 [`docs/iccad_submission_plan_20261216.md`](iccad_submission_plan_20261216.md)（注：会议截稿日期与 CCF 分级均按往年惯例及 CCF 2022 版目录估算，**请务必以官网最新 CFP 与现行目录为准**）：

1. **核心前提已全部兑现**：主目标物理 256 KB 平台 **`NUCLEO-F412ZG` + `INA219` Stage 1 & Stage 2 端到端硅验证已完整闭环**（[`board_f412_results.md`](board_f412_results.md) / Table 8），论文已具备直接撰写并向顶级嵌入式/EDA 会议或期刊投稿的实证基础。
2. **现实投稿目标**：
   - `DATE 2027`（约 2026-09）与 `DAC 2027`（约 2026-11）截稿大概率已过；`MLSys / SenSys` 对大规模端到端部署与应用生态要求较高，当前系统形态匹配度偏低；`NeurIPS / ICML` 偏重算法范式与大模型基准，不占优势。
   - **优先会议目标**：**`ESWEEK 2027 · CODES+ISSS`**（往年约 3 月底/4 月初截稿，期刊轨发 ACM TECS，契合软硬件/数值协同设计）或 **`ICCAD 2027`**（往年约 4 月中截稿，8 页，CCF-B；后续可扩充 ≥30% 内容投 **`IEEE TCAD`** [CCF-A] 期刊扩展版）。
   - **稳妥期刊备选**：可直接投 **`IEEE TCAD`** 或 **`ACM TECS`** 常规长文，不受会议截稿窗口和 6–8 页篇幅压缩限制。
3. **投稿前仅剩的轻量化加分项**：理论–实测最小特征值散点图（A8）、定点 Cholesky / Higham 舍入界相关文献综述，以及按目标会议页数裁剪正文表格与双盲匿名化。

---

## 5. 等待硬件期间的离线自验操作清单（Verification Runbook）

在 `NUCLEO-F412ZG` 与 `INA219` 到货前，作者可在本地工作区（`d:\Desktop\L-model\tiny-acl`）按以下 5 步逐一独立核验本报告中的每一项代码、数据与图表声明（全部无需云 GPU 与硬件）：

### 步骤 1：核验纯 C99 裸机引擎双编译器回归与内存字节（Gate G4）
```powershell
cd d:\Desktop\L-model\tiny-acl
make -C firmware/tinyacl_mcu test_all
D:\miniconda3\envs\torch_env\python.exe scripts/run_host_gate_all.py
```
*预期核验点*：GCC 与 Clang 均 0 warnings；`sizeof(tinyacl_state_t)` 为 `51,336 B / 57,472 B / 76,672 B`，`sizeof(tinyacl_workspace_t)` 为 `66,588 B / 76,416 B`；`max_rel_logit_err` 分别为 `8.05e-6 / 4.79e-5 / 1.51e-5`；2 项编译期 `#error` 负例均被正确拦截；`test_e8_val` 与 PyTorch 差 `0.000 pp`。

### 步骤 2：核验统一双轨 SRAM 公式
```powershell
D:\miniconda3\envs\torch_env\python.exe -c "
import sys; sys.path.insert(0, 'src')
from tinyacl.utils.sram_estimator import unified_method_sram_kb
for m in ['TinyACL_v3_QA-OAS_Q7Q7','TinyACL_v3_QA-OAS_Q15Q7','TinyACL_v3_QA-OAS_Q15Q15','DeepSLDA_Plastic_Q15Q7','DeepSLDA_Plastic_Q15Q15','DeepSLDA_Plastic_FP32']:
    for name, D, K, ar in [('MV2',179,100,64.0),('DSCNN',192,100,36.0),('KWS35',192,35,36.0),('KWS20',192,20,36.0)]:
        print(f'{m:28s} {name:6s} impl={unified_method_sram_kb(m,D,K,ar,\"impl\")} lb={unified_method_sram_kb(m,D,K,ar,\"packed_lb\")}')
"
```
*预期核验点*：与 [`paper_assets/tables/tables_auto.md#L8-L24`](../paper_assets/tables/tables_auto.md#L8-L24) 逐行一致。

### 步骤 3：核验 112 组配对 McNemar 检验与 Holm–Bonferroni 校正
```powershell
D:\miniconda3\envs\torch_env\python.exe -c "
import csv
rows = list(csv.DictReader(open('results_summary/r3_paired_significance.csv', encoding='utf-8')))
p = [float(r['mcnemar_p']) for r in rows]
def holm_count(idxs):
    m = len(idxs); order = sorted(idxs, key=lambda i: p[i]); ok = 0
    for r, idx in enumerate(order):
        if p[idx] <= 0.05 / (m - r): ok += 1
        else: break
    return ok
q15 = [i for i, r in enumerate(rows) if r['comparison_type'] == 'same_prec_Q15Q15']
print('All 112: raw=', sum(x<0.05 for x in p), 'holm112=', holm_count(range(len(rows))))
print('Primary Q15/Q15 (28): raw=', sum(p[i]<0.05 for i in q15), 'holm28=', holm_count(q15))
"
```
*预期核验点*：输出 `All 112: raw= 76 holm112= 64` 与 `Primary Q15/Q15 (28): raw= 22 holm28= 17`。

### 步骤 4：复现 10 折 LOTO & 2 折跨模态 CV 及全自动图表生成
```powershell
D:\miniconda3\envs\torch_env\python.exe scripts/run_r3_cq_loto_cv.py
D:\miniconda3\envs\torch_env\python.exe scripts/generate_paper_assets.py
```
*预期核验点*：`r3_cq_loto_cv.csv` 全部 12 折选中 `c_q=2.0` 且 held-out 失败为 `0`；`paper_assets/figures/fig1–fig6` 与 `paper_assets/tables/table1–table7` 零报错生成。

### 步骤 5：检查本地未提交改动与硬件前待办同步
```powershell
git status -s
```
*提示*：当前工作区包含 Round 3–4 期间新增与更新的多份评估报告、多骨干种子 CSV (`r3_multiseed_backbone_summary.csv`) 与 `table7_multiseed_backbone.tex`，建议在完成本轮自验及 Round 4 P0/P1 补测后统一整理提交并同步至远端仓库。
