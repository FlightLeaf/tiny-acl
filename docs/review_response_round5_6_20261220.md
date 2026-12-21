# TinyACL v3.0 第五、六轮独立评审综合逐条回复（Author Response — Rounds 5 & 6）

> **回复日期**：2026-12-20 ｜ **执行闭环更新**：2026-12-21（**Gate R56-A & Gate R56-B 已全部实证闭环**；作者已确认 **D1–D6** 全部按严谨路线执行，并将 **`QA-OAS-Cum (+4 B)` 合入固件** 与 **`R3-C` (`Q7/Q7` 固件 + WCET)** 升格为必做 P1 硬件闭环；当前正推进补充实验 E-1/E-2/E-3 与硬件 `Gate R56-C + R3-C`）
> **针对报告**：
> - 第五轮独立评审：[review_report_round5_20261218.md](review_report_round5_20261218.md)（Phase P3 源码、日志、`.su`/`.map`、表格与统计全面审计）
> - 第六轮独立评审：[review_report_round6_20261218.md](review_report_round6_20261218.md)（理论推导、归因一致性、数值单调性与硬件测量严谨性审计）
> **配套执行计划**：[rectification_plan_round5_6_20261220.md](rectification_plan_round5_6_20261220.md)  
> **回复与核查原则**：
> 1. **逐项源码实核、不辩护、不提前销号**：两份报告系基于同一 2026-12-18 Phase P3 快照（提交 `fe1f005`）开展的并行独立审计，所指出的全部核心缺陷经逐行对照源码、构建产物（`.su`）、CSV 真源及原始串口日志核验后**基本全部成立，我们完全接受**。
> 2. **清晰区分状态**：本回复仅对**已通过只读代码/日志核查确认的事实**给出准确答复；所有尚待重跑脚本、重绘图表或补充板测的条目均明确标注为**待执行工单**（对应整改计划 `Gate R56-A ~ R56-D`），待新产物入库后再行销号。
> 3. **保持中性学术口径**：同意前期与本轮评审意见，全文采用客观中性措辞，并接受“在完成 `P0` 口径/归因/统计/理论修复前不进入投稿定稿”的裁定。

---

## 零、双轮评审意见交叉去重与统一索引表

第五轮与第六轮评审在 7 个核心议题上高度收敛，同时各自捕获了关键互补盲区（Round 5 独有：Stage 2 W5 代码重复 2 样本、8 KB 栈帧超 4 KB 水印、Table 4 加粗与检验端点错配；Round 6 独有：Q10 非单调与临界病态精度、161 mW 边际功率物理异常与 `predict_head` 105 mW 机理、F412 板上稠密基线对照、数学记号规范）。下表建立 100% 映射，确保零遗漏：

| 统一编号 | 严重度 | 对应 Round 5 | 对应 Round 6 | 核心议题摘要 | 当前核查状态 | 整改 Gate |
| :---: | :---: | :---: | :---: | :--- | :---: | :---: |
| **`U-CRIT-1`** | **CRITICAL** | `CRIT-1`, `M1` | `M7(1)` | Stage 2 W5 实为 2 条 KWS 测试样本交替重复 24 次且初始头为 G7a 合成头；F412 缺片上端到端持续学习准确率 | ✅ 源码核实成立 | `R56-A1`（先止血）+ `R56-C1`（补闭环） |
| **`U-CRIT-2`** | **CRITICAL** | `M2` | `C1` | Q15 下 `Wigner-only` 与 `QA-OAS` 持平、固定 `2e-5` 已收回 71–100%+ 增益；原“OAS 贡献主要精度增益”归因不成立且缺同调参基线 | ✅ CSV 核实成立 | `R56-B1` + `R56-A2` |
| **`U-CRIT-3`** | **CRITICAL** | `M7` | `C2`, `M2` | `c_q ≈ 1.5–2` 不能由量级约 1.5–3% 的 Tracy–Widom 解释（主因为多步重量化累积）；A8 须升格为 P0 并补 D 缩放与细网格 CV | ✅ 数学与源码核实成立 | `R56-B2` + `R56-B3` |
| **`U-MAJ-1`** | **MAJOR** | — | `M1`, `§5 Q2–3` | Q10 下 `Wigner_only_cq1.0` (`2/30`) 低于 `QA-OAS_cq1.0` (`3/30`) 的非单调异常；临界未失败求解病态拉低精度（缺条件数/余量分布） | 🟡 已定位跨批次/后端线索，待同批复验 | `R56-B4` |
| **`U-MAJ-2`** | **MAJOR** | `M3` | `M5` | 本仓 `Deep SLDA` / `FeCAM` 均直接 Welford 累加而非减法重构；Module A 算法新颖性边界与“定点流式 LDA”定位需澄清 | ✅ 源码核实成立 | `R56-A3` |
| **`U-MAJ-3`** | **MAJOR** | `M4`, `m8` | `M3` | INA219 单次捕获无 run-to-run SD；`+0.125 mJ / 0.777 ms` 折合 ~161 mW 低于测量分辨；`exact` 与 `0.25%` 口径过强；缺误差预算与电源拓扑 | ✅ 源码与日志核实成立 | `R56-A4` + `R56-C2` |
| **`U-MAJ-4`** | **MAJOR** | `M5` | — | `0xA5` 栈探针仅 4 KB 且不覆盖 Stage 2；`.su` 显示单函数栈帧达 `5,968 B`，8 KB 栈安全性待验证与优化 | ✅ `.su` 与源码核实成立 | `R56-A4` + `R56-C3` |
| **`U-MAJ-5`** | **MAJOR** | `M6` | — | Table 4 加粗落在 `Last` 列但检验端点是 `Novel-50`（接口错配）；3 类序展示均值与 seed-42 配对检验口径需表注显式分离 | ✅ 生成器代码核实成立 | `R56-A5` |
| **`U-MAJ-6`** | **MAJOR** | `m14` | `M4` | Table 7 “21/21”仅源自 9 个独立预训练骨干；最后一列仍为 `Q15/Q15` vs `SLDA Q15/Q7` 跨精度比较 | ✅ CSV 与 `.tex` 核实成立 | `R56-A5` |
| **`U-MAJ-7`** | **MAJOR** | `m10` | `M6` | F412 仅测 TinyACL，缺板上稠密 `Deep SLDA` 时延与能耗对照，无法量化打包下三角的实际速度/能耗权衡 | ✅ 事实核实成立 | `R56-C4`（或限口径） |
| **`U-MAJ-8`** | **MAJOR** | `M7`, `m12` | `M8` | Wigner 项在主部署 Q15 档几乎不活跃（`~1e-6`）；Q7 尚未上硅；“确定性零重试”实为经验结论而非绝对保证 | ✅ 事实核实成立 | `R56-A2` + `R56-D1`（可选/P1） |
| **`U-MIN-1~18`** | **MINOR** | `m1–m17` | `M7(2–4)`, `Minor 1–6` | 掉电安全限定、删 CMSIS-NN 预测、SSOT 过时同步与拆分、预指定措辞、原始日志勘误隔离、记号规范、e0c CSV 入库、git 同步等 18 项 | ✅ 逐项核实成立 | `R56-A6` + `R56-D2/D3` |

---

## 一、对两份评审报告“需要作者确认 / 澄清问题”的逐条答复

为提高决策效率，下文将两份报告共 12 个问题（Round 5 §7 Q1–Q7、Round 6 §5 Q1–Q5）分为**“A. 源码与日志直接查明的客观事实（6 题）”**与**“B. 需作者最终拍板的路线决策及建议（6 题）”**逐一作答。

### A. 可直接依据源码与日志准确澄清的 6 个事实性问题

#### 1. 【Round 6 §5 Q1】重量化频率、量化尺度更新方式与舍入模式
经逐行核查 Python 仿真与 C99 固件源码，精确机制如下：
- **重量化频率**：
  - **Python 仿真**（[`scripts/run_p1_rectification.py#L253`](../scripts/run_p1_rectification.py#L253)、[`scripts/run_r4_wigner_ablation.py#L91`](../scripts/run_r4_wigner_ablation.py#L91)）：**每个任务（Task）结束时**对 `S_acc + delta_S` 执行一次重量化。因此 CIFAR-100（CIL 与 Si-Blurry）全流程重量化次数为 **`T = 10`** 次，KWS Zero-20 为 **`T = 4`** 次。
  - **C99 裸机固件**（[`firmware/tinyacl_mcu/tinyacl_v3.c#L197,L303`](../firmware/tinyacl_mcu/tinyacl_v3.c#L197)）：**每次调用 `tinyacl_update_batch` / `tinyacl_update_batch_i8` / `tinyacl_update_sample` 结束时**均对打包散度 `ws->L_packed` 执行一次重量化。这意味着固件端流式微批的重量化次数 $T_{\text{fw}}$ 远高于任务级仿真（例如 F412 VCP `E8-Val` 每任务分 25 次 8 样本微批，10 任务累计 `250` 次重量化，这也是 [`board_f412_results.md#L58`](board_f412_results.md#L58) 中 F412 VCP Last 相对整任务批产生 `0.70 pp` 细微差异的直接物理根源）。
- **量化尺度更新**：**每次重量化均重新计算动态全局最大幅值尺度**（Python：[`src/tinyacl/models/quant_sim.py#L117-L130`](../src/tinyacl/models/quant_sim.py#L117-L130) `scale = abs(x).max() / qmax`；C99：[`tinyacl_v3.c#L67-L80`](../firmware/tinyacl_mcu/tinyacl_v3.c#L67-L80) `scale = max_abs / 32767.0f`），非固定尺度。由于散度矩阵元素随总样本数近似线性增长，$\|S_t\|_{\max} \propto t$，步长 $\Delta_t$ 随更新步线性放大。
- **舍入模式**：Python（`torch.round`）与 C99（[`tinyacl_v3.c#L28,L40`](../firmware/tinyacl_mcu/tinyacl_v3.c#L28) `nearbyintf(val / scale)`）均采用 **IEEE-754 就近舍入到偶数（round-to-nearest-even）**，**不是**有偏截断或算术右移。因此导致 $c_q \approx 1.5\text{–}2$ 的主导机制是**多步重量化误差累积**（加特征秩亏与非独立相关性），而非截断偏置（详析见 `U-CRIT-3`）。

#### 2. 【Round 6 §5 Q2】Cholesky 失败后的重试策略、状态安全性与 F412 固件回退路径
经核查源码：
- **Python 仿真**（[`scripts/run_p1_rectification.py#L285-L299`](../scripts/run_p1_rectification.py#L285-L299)、[`scripts/run_r4_wigner_ablation.py#L106-L119`](../scripts/run_r4_wigner_ablation.py#L106-L119)）：初始 Cholesky 失败后，在局部矩阵 `reg_mat` 上叠加 `jitter * I`，初值 `jitter = max(1e-5, alpha_eff * 0.5)`，最多重试 8 次，每次失败将 `jitter *= 4.0`（若 8 次均失败则退回 `pinv`）。**重试全程不修改任何持久状态（`S_acc / C / counts`）**。
- **C99 / F412 固件**（[`firmware/tinyacl_mcu/tinyacl_v3.c#L417-L433`](../firmware/tinyacl_mcu/tinyacl_v3.c#L417-L433)）：**已完整保留与仿真完全一致的 8 次指数回退路径**。每次尝试通过 `load_shrunk_cov(st, ws->L_packed, alpha_eff + jitter)` 从只读 `st->S_q15` 重载到暂态工作区 `ws->L_packed` 后原地分解，失败则 `jitter = (jitter == 0.0f) ? fmaxf(1e-5f, alpha_eff * 0.5f) : (jitter * 4.0f)`，绝不修改 `tinyacl_state_t`；8 次仍失败则返回错误码 `-2` 且不触发 Flash 提交。

#### 3. 【Round 6 §5 Q3】Q10 非单调（`2/30` vs `3/30`）的代码版本与种子核查
经核查 [`scripts/run_p1_rectification.py#L500-L533`](../scripts/run_p1_rectification.py#L500-L533) 与 [`scripts/run_r4_wigner_ablation.py#L154-L183`](../scripts/run_r4_wigner_ablation.py#L154-L183)：
- 两脚本使用完全相同的 `seeds = [42, 43, 44]`、相同的 `_extract_full_cifar100_features`、相同的 `_build_tensor_splits_multiorder` 与相同的 `eval_welford` 数学流程；
- **关键差异在于两数来自不同批次/不同硬件环境**：`run_r4_wigner_ablation.py`（2026-12-18 本地运行）仅运行了 `Wigner_only (1.0/1.5/2.0)` 与 `QA-OAS (1.5/2.0)`，**未在同批次重跑 `QA-OAS_cq1.0`**，评审对比的 `3/30` 取自 2026-12-15 在 AutoDL 云端 GPU 上生成的 `p1_1_oas_ablation_summary.csv`。直接旁证是：完全相同的 `QA-OAS_cq2.0` 在两份 CSV 中亦存在 `0.01–0.04 pp` 的微小浮点归约差异（如 `vision_dscnn_zero W4 CIL Q15`：`30.86%` vs `30.88%`；`audio_kws_zero W8 SiB Q15`：`75.41%` vs `75.37%`）。在 `c_q = 1.0` 的零特征值临界边上，不同 GPU/BLAS（含 TF32 或并行归约顺序）引入的 `1e-7` 级舍入足以翻转 1/30 次临界 Cholesky 判定。
- **处置**：已在工单 `R56-B4` 中安排于同一确定性环境（关闭 TF32、固定单环境）同批重跑全部 `OAS-only / Wigner-only / QA-OAS` 曲线并核验严格单调性。

#### 4. 【Round 6 §5 Q4】KWS `32×32×3` 语谱图生成方式与音频前端范围
经核查 [`scripts/run_kws_v3.py#L71-L118`](../scripts/run_kws_v3.py#L71-L118)：
- **3 通道精确定义**：对 `16 kHz`、1 秒单声道 WAV 波形（16,000 点，不足补零）执行 `n_fft = 512, hop_length = 512, Hann window` 的 STFT 得功率谱 `[257, 32]`，经 32 通道三角 Mel 滤波器组（`20–7,600 Hz`）并取 $\log(\max(\cdot, 10^{-6}))$ 得到通道 0 **`Log-Mel`**（`32×32`）；沿时间轴做一阶中心差分得到通道 1 **`Delta`**，再做一阶中心差分得到通道 2 **`Delta-Delta`**；随后对每条语音逐通道做零均值单位方差标准化，在导出脚本中对称量化为 `int8`。
- **端到端范围界定**：当前 Stage 2 测量从已量化 `32×32×3` `int8` 语谱图张量进入骨干开始，**不包含麦克风 ADC 采样与 STFT/Log-Mel 前端**。正文将严格限定表述为 **`spectrogram-to-label (backbone + head)`**，不声称 `microphone-to-label`（如需在讨论中给出前端开销参照，可后续在附录补充 CMSIS-DSP 32 帧 512 点实数 FFT 的独立测量，而非混入当前数据）。

#### 5. 【Round 6 §5 Q5】轮次编号（Round 5 与 Round 6 的关系）
仓库此前归档至 Round 4（2026-12-16）；在 2026-12-18 Phase P3 Stage 1 & 2 完成后，我们委托两位独立审稿视角**并行**审计了同一份 `phase3_stage_report.md` 快照，分别命名为 [`review_report_round5_20261218.md`](review_report_round5_20261218.md)（20:20 落盘）与 [`review_report_round6_20261218.md`](review_report_round6_20261218.md)（20:13 落盘），二者此前均尚未提交至 git。本回复与配套整改计划将两份报告统一合并编号、一并闭环。

#### 6. 【Round 5 §7 Q2】现有 KWS Base-15 真实分类头能否加载至 F412ZG 开展路线 B？
**技术上完全可行**，但不能将 48 条样本直接编译进 App Flash（当前 App Flash 已用 `501.46 KB / 512 KB`，仅余 `10.5 KB`）：
- 现有固件已具备二进制 VCP 流式接收框架（[`tinyacl_f4_p3_suite.c#L286`](../firmware/stm32f412_tinyacl/Core/Src/tinyacl_f4_p3_suite.c#L286)）与 `Tiny-DSCNN INT8` 骨干权重（本就导出自 `kws_tiny_dscnn_b15.pt`）；
- 只需在 VCP 服务器中新增“接收原始 `32×32×3` `int8` 语谱图 → 片上 `tiny_dscnn_forward_i8` → `update/predict`”命令（或先用 VCP 灌入真实 Base-15 训练集建立初始头并提交至 Flash 槽位，再分批经 VCP 灌入新关键词训练语段与不相交官方测试语段），即可在不增加任何 `.rodata` Flash 占用的前提下完成真实端到端注册与准确率闭环（详见 `R56-C1`）。

---

### B. 需作者最终拍板的 6 项战略/范围决策与推荐方案

| 编号 | 对应原问 | 核心决策分歧 | 推荐方案（Recommended Default） | 若选备选方案的代价/后果 |
| :---: | :---: | :--- | :--- | :--- |
| **D1** | R5 Q1 | **W5 定位**：走路线 A（立即降格为计算微基准）还是路线 B（补做真实 3+ 新词端到端注册+冷启动恢复+held-out 准确率）？ | **两步并行（先 A 止血，再 B 闭环）**：P0 立即按路线 A 清除全仓不实表述；随后用 2–3 天执行 `R56-C1`（VCP 流式原始语谱图跑真实 KWS Base-15 + ≥3 新词注册 & KWS Zero-20 片上准确率），达标后再升级主张。 | 若仅停在路线 A，Stage 2 只能证明运行时能耗流水线可行性，无法支撑“片上端到端持续学习精度”，会削弱 ICCAD/TCAD 录用把握。 |
| **D2** | R5 Q3 | **Q15 精度归因**：是否加入 `Deep SLDA (base-CV-tuned ε)` 与 oracle 上界，并将叙事从“精度超越基线”转向“跨数据集/跨位宽免调参”？ | **强烈建议完全接受（`R56-B1`）**：现有数据已证明 `Fixed 2e-5` 收回 71–100%+ 增益且 `Wigner-only` 与 `QA-OAS` 持平；提前主动转向“**免逐场景/逐位宽调参**”可将致命弱点转化为高可信度卖点。 | 若坚持原“OAS 带来 Q15 精度领先”叙事，审稿人直接引用本文自身 A5/A7 数据即可驳倒归因，属于高概率拒稿风险。 |
| **D3** | R5 Q4 | **减法重构动机与 C1 / 定位**：若未检出主流 CL 方法采用减法重构，是否将 E0c 降格为设计空间反例，并明确标定为“定点流式 LDA”？ | **建议降格 C1 并澄清命名（`R56-A3`）**：先花 0.5 天定向补检文献；若无主流二阶 CL 代表实现采用减法重构，即正式降格为“充分统计量设计空间反例”，正文保留品牌名 `TinyACL` 但在标题/摘要/Method 明确标定为 **Fixed-Point Streaming LDA / Second-Order Analytic CL**。 | 保留“经典二阶方法普遍受减法相消困扰”将被审稿人直接判定为稻草人论证（`Deep SLDA` 原文即 Welford）。 |
| **D4** | R5 Q5 | **A8/D 缩放与贡献排序**：是否立即把 A8 + 累积重量化界 + D 缩放升格为 P0？贡献 C2 与 C3 如何排序？ | **必须将 A8 升格为 P0（`R56-B2/B3`）**：纯 CPU 1–1.5 天即可产出高价值理论证据；贡献主线建议改为 **双核心并重（或 C3 系统闭环第一、经 A8 闭环的 C2 量化底噪理论第二，C1 降为问题分析与设计边界）**。 | 若不做 A8，C2 的 Tracy–Widom 解释存在硬伤且无法回应 R6 C2，C2 无法作为论文主理论贡献成立。 |
| **D5** | R5 Q6 | **“掉电安全”表述**：补做 100 次 MOSFET 物理写中途断电注入，还是全文收紧为“撕裂写仿真 + 跨复位恢复”？ | **P0 立即收紧措辞，P2 视排期补 MOSFET**：先全部改为“撕裂写可恢复的 A/B 持久化协议（经主机严格 NOR 撕裂写仿真与双板跨复位恢复验证）”；若有 1 天硬件时间再补 100 次 MOSFET 实测后升级措辞。 | 未实测物理拉拔断电前使用“掉电安全 (power-fail safe)”存在措辞过强风险，易被嵌入式审稿人扣分。 |
| **D6** | R5 Q7 | **目标投稿周期与 R3-C (`Q7/Q7` 固件) 取舍**：先冲 **ICCAD 2027 / ESWEEK CODES+ISSS 2027** 会议版，还是直接投 **IEEE TCAD / ACM TECS** 期刊长文？是否把 `R3-C`（Q7 固件 + WCET）纳入本轮？ | **建议主冲 ICCAD 2027（或 CODES+ISSS 2027）→ 扩展至 IEEE TCAD**：会议版优先完成 **P0（算法/理论/统计/口径）+ P1（路线 B 真注册准确率、INA219 重复与不确定度、Stage 2 栈实测优化、F412 稠密基线对照）**；`R3-C (Q7 固件 + WCET)` 若在 1 月底前尚有余力则补齐（显著强化 C2 硅落地），否则会议版明确标注 Q7 为仿真可移植性并留作 TCAD 扩展版。 | 若在未修 `U-CRIT-1~3` 的情况下强投会议，风险极高；若时间充裕直接按 P0+P1+R3-C 完备后投 TCAD/TECS 亦可，但审稿周期较长。 |

---

## 二、三项核心 CRITICAL 问题的逐条回复

### `U-CRIT-1`（Round 5 `CRIT-1` + `M1`｜Round 6 `M7(1)`）：Stage 2“完整 48 样本新关键词注册”语义失实 & 缺片上端到端持续学习准确率

1. **源码核实与态度**：**完全属实，全面接受。**
   - 经复核 [`tinyacl_f4_p3_suite.c#L655-L674`](../firmware/stm32f412_tinyacl/Core/Src/tinyacl_f4_p3_suite.c#L655-L674)，W5 循环使用 `uint32_t idx = (b * 8u + i) & 1u`，仅交替复用 [`export_tiny_dscnn_int8_c.py#L221-L227`](../scripts/export_tiny_dscnn_int8_c.py#L221-L227) 导出的 2 条 KWS 官方测试样本（标签 `0` 和 `20`），每条重复 24 次；
   - 初始状态为开机 `G7a` 合成头（已包含类 `0..39`），且 `G7b`（`L535`）和 `W4`（`L645`）在 W5 前已反复对类 20 写入持久状态；
   - Stage 2 未产出任何端到端持续学习准确率；唯一 10 任务实板准确率 `E8-Val` 是宿主机经 VCP 传入 `D=179` 特征的 Head-Level 验证。
2. **两阶段整改措施**：
   - **第一阶段（P0 立即止血，工单 `R56-A1`）**：同步修订 [`phase3_stage_report.md`](phase3_stage_report.md)、[`board_f412_results.md`](board_f412_results.md)、[`table8_f412_hardware_e2e.tex`](../paper_assets/tables/table8_f412_hardware_e2e.tex)、[`README.md`](../README.md)、[`paper_skeleton.md`](../paper_skeleton.md) 及 [`generate_paper_assets.py`](../scripts/generate_paper_assets.py)，全面撤除 `complete 48-sample new keyword enrollment` / `48 raw utterances` / `完整新关键词注册` 等表述，将现有 W5 数据严谨界定为 **`48× backbone forward + 6× batch_i8(8) + consolidate + A/B Flash commit` 计算与能耗微基准（2 条测试样本各重复 24 次，G7a 合成初始头）**；将 `E8-Val` 明确标注为 `head-level, host-streamed features`。
   - **第二阶段（P1 补齐真闭环，工单 `R56-C1`）**：
     1. 修复 `G7b` 状态副作用（验证前操作副本或设为只读模式，确保每个能耗/注册实验均从同一干净已提交状态启动）；
     2. 扩展 F412ZG VCP 协议支持流式接收原始 `32×32×3` `int8` 语谱图（避免触碰剩余 10.5 KB App Flash 上限）；
     3. 在 F412ZG 片上真实运行：① 用 **KWS Base-15 训练集**构建真实初始分类头并提交 Flash；② 选取 **≥3 个未见新关键词**（每个新词 **48 条互不相同且严格来自训练集**的语段，记录样本 ID）以及 **完整 KWS Zero-20 4 任务流**，经片上 `Tiny-DSCNN INT8 → batch_i8(8) → consolidate → A/B commit → 擦空 RAM 冷启动恢复`，最后在**不相交官方测试集（≥1,000 样本）**上经片上骨干 + XIP 头评估注册前后旧类保持率、新类 recall、seen-class 平均准确率、时延、能耗与 Cholesky retries。

---

### `U-CRIT-2`（Round 6 `C1`｜Round 5 `M2`）：Q15 精度归因自相矛盾 & 缺少“同调参固定 $\epsilon$”强基线

1. **真源数据核实与态度**：**完全属实，全面接受。**
   从现有真源 [`r3_fixed_shrink_sweep_summary.csv`](../results_summary/r3_fixed_shrink_sweep_summary.csv) 与 [`r4_wigner_only_and_cq15_summary.csv`](../results_summary/r4_wigner_only_and_cq15_summary.csv) 直接提取的 Q15（W8, CIL）三轨对比如下：

| 轨道（Q15, W8 CIL, Last Acc %） | `Fixed 1e-4` (SLDA 默认) | `Fixed 2e-5` (A5 最小点) | `Wigner-only (c_q=2)` (无 OAS) | `QA-OAS (c_q=2)` | 仅降固定 $\epsilon$ 至 `2e-5` 收回比例 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **MV2 50%-Ov.** | `50.49` | **`50.76`** | `50.68` | `50.68` | `142%`（反超 `+0.08 pp`） |
| **DSCNN Zero-Ov.** | `34.12` | `35.39` | **`35.92`** | `35.90` | `71.3%`（`+1.27 / +1.78 pp`） |
| **KWS Zero-20** | `72.51` | `75.25` | **`76.32`** | `76.25` | `73.3%`（`+2.74 / +3.74 pp`） |

   - **核心反思**：在 $N \gg D$ 的 Q15 场景中，$\alpha_{\text{OAS}}$ 与 $\alpha_{\text{quant}}(16) \approx 10^{-6}$ 均显著小于 Deep SLDA 默认值 `1e-4`。精度跃升的主要机理是 **`ε = 1e-4` 对零重叠强各向异性特征谱过收缩**，而非 OAS 在 Q15 上具有高于极小正则的特殊统计增益；原 §1.4 及 Table 6 / Fig. 5 Step 3 把该增益笼统归给 `+OAS` 确实存在基线未调参和归因混杂问题。
2. **整改措施（P0，工单 `R56-B1` & `R56-A2`）**：
   - **扩展固定 $\epsilon$ 扫描与补齐公平强基线**：将 7 点扫描向小端延伸至 `{1e-6, 5e-6, 2e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2}`（确认 Q15 真正最优固定点），并在全场景补入 **`Deep SLDA (base-CV-tuned ε)`**（仅在基类或首任务训练集内部交叉验证选参，无测试集泄漏）与 **`Fixed-ε Oracle (per-track/per-bitwidth best)`** 对照；
   - **公开实际收缩量级表**：报告各轨道各任务的实测 $\alpha_{\text{OAS}}$、$\alpha_{\text{quant}}$ 与 $\alpha_{\text{eff}}$ 数值，与固定 $\epsilon$ 网格直接对照；
   - **重构 Table 6 与 Fig. 5**：将原 Step 3 明确拆解为“放松固定收缩（`1e-4 → tuned ε`）”与“免调参自适应正则（并列 `Wigner-only` 与 `QA-OAS` 分支）”；
   - **叙事重锚定**：将精度/正则化主张客观修订为 **“无需按数据集或量化位宽手工调参（no per-dataset / per-bitwidth tuning），单套闭式公式自动在 Q15 匹配甚至逼近逐场景调优后的固定 $\epsilon$ 精度，同时在 Q10/Q7 避免固定小 $\epsilon$ 的系统性 Cholesky 崩溃（且 OAS 负责小样本 $N\sim D$ 与 FP32 极限保护）”**；若调优固定 $\epsilon$ 在 MV2 上略高亦如实报告。

---

### `U-CRIT-3`（Round 6 `C2` + `M2`｜Round 5 `M7`）：Tracy–Widom 解释量级失当；A8 升级为 P0（累积重量化修正界 + D 缩放 + 细网格 CV）

1. **数学与源码核实及态度**：**完全属实，全面接受。**
   - 在 $D \in \{179, 192\}$ 下，Wigner 谱边缘的 Tracy–Widom 涨落相对幅度约为 $D^{-2/3} \approx 3\%$（实测典型外溢 `~1.5%`），确实不足以解释 `1.5×–2.0×` 的系数。原 §1.2 第 3 步将 `c_q = 2` 归因给 Tracy–Widom 存在量级错误；
   - 结合本回复 §一.A.1 的源码核查，真正的物理主因是 **动态递增尺度下的多步重量化误差累积**：在 $T$ 次顺序更新中，每次重量化步长 $\Delta_t = \frac{\|S_t\|_{\max}}{q_{\max}} \approx \frac{t}{T}\Delta_T$，若步间近似独立，总误差方差约为单步的 $\sum_{t=1}^{T}(t/T)^2$ 倍：
     - **CIFAR-100（$T = 10$ 任务）**：放大因子 $\sqrt{\sum_{t=1}^{10}(t/10)^2} = \sqrt{3.85} \approx \mathbf{1.96}$（与观测所需的 $c_q \in [1.5, 2.0]$ 高度吻合！）；
     - **KWS Zero-20（$T = 4$ 任务）**：放大因子 $\sqrt{\sum_{t=1}^{4}(t/4)^2} = \sqrt{1.875} \approx \mathbf{1.37}$（与观测中 KWS 在 $c_q=1.0$ 时失败率远低于 CIFAR-100 的现象一致！）；
   - 同时接受以下三点批评：① `literature_review_2023_2026_key_works.md#L158` 已将 A8 列为必要条件，此前将其降级为“加分项”属于自相矛盾；② $D \in \{179, 192\}$ 两点几乎重合，不能支撑 $\sqrt{D}$ 缩放；③ 旧网格 `{0.5, 1, 2, 4}` 未包含 `1.5`，新增 `1.5` 后原“CV 确定性选中 2.0”的叙述已过时。
2. **整改措施（P0，工单 `R56-B2` & `R56-B3`）**：
   - **升级 A8 为 P0 必做（实测分解 + 累积界推导）**：在全 10 轨 × `{Q15, Q12, Q10, Q7}` 上直接计算量化误差矩阵 $E_b = \hat{\Sigma}_b - \Sigma_{\text{FP32}}$，分别量化：① 单次量化误差谱范数 vs $T$ 步累积重量化实测 $\|E_b\|_2$ 与 $\lambda_{\min}(E_b)$；② 真实协方差自身最小特征值 $\lambda_{\min}(\Sigma_{\text{FP32}})$（量化 ReLU 死通道/秩亏贡献）；③ FP32 Cholesky 自身舍入贡献；
   - **检验累积重量化修正界**：测试修正公式 $\alpha_{\text{quant}}^{\text{cum}} = c_q^{\prime}\sqrt{\frac{D}{3}}\,\frac{\sqrt{\sum_{t=1}^{T}\Delta_{S,t}^2}}{N}$（MCU 端仅需在 `tinyacl_state_t` 中增加 1 个 `float sum_delta2` 标量 **`+4 B` RAM**，即可自动适应任意任务级或微批级更新次数 $T_{\text{fw}}$！），绘制 **“理论预测 $\|E_b\|_2$ vs 实测 $\|\hat{\Sigma}_b - \Sigma_{\text{FP32}}\|_2$”** 散点图与 **“理论谱边界 vs 实测 $\lambda_{\min}(\hat{\Sigma}_b)$”** 成功/失败分离图，验证修正后 $c_q^{\prime} \approx 1.0\text{–}1.25$ 是否达成零失败；
   - **补齐维度 $\sqrt{D}$ 缩放验证**：在受控合成协方差（与真实特征严格分列报告）上扫描 $D \in \{64, 128, 192, 256, 384\}$，拟合 $\log |\lambda_{\min}(E_b)|$ 对 $\log D$ 斜率（预期接近 `0.5`）；
   - **细网格重跑 CV 并统一 `c_q` 叙事**：在 `{0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 4.0}` 上重跑 10 折 LOTO 与 2 折跨模态 CV；同时在累积修正界下评估；明确二选一落地：要么采用新 CV 选出的最优安全系数（或累积界下的 $c_q^{\prime}$），要么将 $c_q = 2.0$ 明确定义为“预指定工程安全裕量”而不再称其由最小零失败 CV 选出。

---

## 三、八项 MAJOR 问题的逐条回复

### `U-MAJ-1`（Round 6 `M1`）：Q10 非单调异常与临界病态求解精度
- **核查与接受**：完全接受。非单调（`Wigner_only_cq1.0` `2/30` vs `QA-OAS_cq1.0` `3/30`）已初步定位于 `p1_1`（2026-12-15 云端 GPU）与 `r4`（2026-12-18 本地）的跨批次浮点归约差异（详见 §一.A.3）；同时完全认同“临界未失败但严重病态的 Cholesky 解（`QA-OAS_cq1.0`: `25.36 ± 6.65%`）会显著拉低精度，不能只看失败次数”。
- **整改（P0，工单 `R56-B4`）**：在同一确定性环境中单脚本重跑完整消融曲线验证失败数随正则化单调非增，并同步输出全部求解的 **条件数 $\kappa(\hat{\Sigma}_b + \alpha_{\text{eff}} I)$** 与 **谱安全裕量 $\lambda_{\min}(\hat{\Sigma}_b + \alpha_{\text{eff}} I)/\alpha_{\text{eff}}$** 分位数分布（P50/P95/Max），证明推荐配置不仅零失败，而且处于良态解区。

### `U-MAJ-2`（Round 5 `M3`｜Round 6 `M5`）：减法重构动机与 Deep SLDA 关系澄清
- **核查与接受**：经复核 [`src/tinyacl/algorithms/baselines.py#L357-L378`](../src/tinyacl/algorithms/baselines.py#L357-L378) 与 [`#L508-L525`](../src/tinyacl/algorithms/baselines.py#L508-L525)，`DeepSLDACL` 与 `FeCAMCL` 均采用 Chan/Welford 直接累加，不存在减法重构；ACIL/RanPAC 亦不重构类内协方差。
- **整改（P0，工单 `R56-A3`）**：
  1. 定向文献核查是否存在采用充分统计量减法重构的已发表流式 LDA / 嵌入式协方差实现；若无主流二阶 CL 代表方法采用，则将 `E0c` 减法相消明确降格为 **“定点充分统计量设计空间中的直观反例（a natural but fragile one-pass construction）”**，删除“经典方法普遍存在减法重构”泛指；
  2. 明确承认 `Deep SLDA` 原文即用在线秩一更新，Module A 的贡献定位为“面向裸机 MCU 的打包下三角 Q15 定点存储与零 float 批缓冲协同实现”，而非发明 Welford；
  3. 明确区分本方法（**共享协方差定点流式 LDA**）与 ACIL/GACL（**one-hot ridge regression**），消除读者对“ACL”术语的混淆。

### `U-MAJ-3`（Round 5 `M4`, `m8`｜Round 6 `M3`）：INA219 能耗不确定度、重复测量与物理合理性
- **核查与接受**：完全接受。
  - 核查 [`ina219_meter_h7.c#L273-L318`](../firmware/stm32h7a3_tinyacl/Core/Src/ina219_meter_h7.c#L273-L318) 确认 `std_i` 仅为单次窗口内采样离散度，非 run-to-run 重复误差；
  - 复核 `0.125 mJ / 0.777 ms ≈ 161 mW` 确实超出 MCU 整片满载功率（~75–105 mW），表明两个独立大窗口相减的差值已落入单次采样噪声与仪表不确定度（0.1 mA LSB + 0.5% 增益 + 分流电阻容差 + WFI 基线 `±15%` 波动）包络之内；同理 `0.25%` 交叉吻合属于约 `±3%`（`±6 mJ`）残差不确定度范围内的内部算术自洽，不能证明绝对测量精度达 0.25%。
  - 针对 Round 6 M3 提出的 Stage 1 `predict_head`（`103–113 mW`）显著高于 `consolidate`（`68–70 mW`）：经核查 [`board_f412_results.md#L69-L73`](board_f412_results.md#L69-L73)，`IDLE_SPIN`（连续 Flash 取指）为 `106.5–109.2 mW`，与 `predict_head` 高度吻合，原因是 `predict_head` 为紧凑连续的 Flash-XIP 权重流读 + FPU MAC 循环，总线/Flash/FPU 持续高翻转率；而 `consolidate` 包含大量 SRAM 打包索引运算、浮点除法与 `sqrtf` 多周期流水线停顿，平均电流显著更低。该机理将在正文与硬件报告中明确说明。
- **整改（P0 文案与误差传播 + P1 重复硬件复测，工单 `R56-A4` & `R56-C2`）**：
  1. 全文删除 `exact energy` 措辞，改为 `estimated energy from mean power over DWT-calibrated window`；
  2. 基于样本数 $N$、标准误 SE、INA219 0.1 mA LSB、0.5% 增益误差与分流电阻容差建立**完整不确定度传播预算**，为所有能耗值加注 95% CI（保留 2–3 位有效数字）；
  3. 端到端推理中分类头能耗改引 Stage 1 孤立测量值（`85.6 µJ`, 约 `0.38%`），Stage 2 端到端增幅表述为 **`< measurement uncertainty (≤ 0.6%)`**；`0.25%` 移至附录作为内部一致性校验，表述为“在测量不确定度内一致”；
  4. 在硬件侧补做 **≥3–5 次独立上电/交叉乱序窗口采集**（报 run-level 均值 ± SD），补充万用表/已知负载两点校准（或完整未校准误差预算），并详细披露 JP5/IDD 断接、ST-LINK/VCP/SWD 接线与是否回灌等完整测量拓扑。

### `U-MAJ-4`（Round 5 `M5`）：`0xA5` 栈水印未覆盖 Stage 2 & 8 KB 栈安全性
- **核查与接受**：完全属实。经复核 [`tinyacl_stm32_bench.c#L67`](../firmware/tinyacl_mcu/tinyacl_stm32_bench.c#L67)（探针仅 `4,096 B`）与 [`tinyacl_f4_p3_suite.su`](../firmware/stm32f412_tinyacl/Release/Core/Src/tinyacl_f4_p3_suite.su)（`tinyacl_f4_run_stage2_e2e_energy = 5,968 B`、`tinyacl_f4_run_stage2_e2e_verify = 4,392 B`、`p3_log = 276 B`），`888 B` 仅覆盖 Stage 1 头端算子栈，绝不能代表 Stage 2 系统峰值。
- **整改（P0 先限定口径 + P1 固件实测与优化，工单 `R56-A4` & `R56-C3`）**：
  1. 立即在所有报告与 Table 8 中将 `888 B` 严格限定为 `Stage 1 head-only call-stack peak`；
  2. 在 `main` 启动早期实现覆盖**完整 8 KB 栈区**的 `0xA5` 涂色探针，分别实测 `Stage 1`、`Stage 2 Verify`、`Stage 2 Energy` 与 `VCP E2E` 的全系统栈高水位，并对照 `-fstack-usage` 静态调用图（含 `printf` 与中断余量）；
  3. **零 `.bss` 增量栈帧瘦身**：将 `raw_in[3072]` 与 `mb_feats[1536]` 从栈帧移至前向阶段 `ws->L_packed`（`74,112 B`）扣除 `30,720 B` CNN Arena 后剩余的 **`43,392 B` 空闲尾部区域**，使 Stage 2 单函数栈帧由 `5,968 B` 降至 `<1.5 KB`，同时保持静态 RAM `162,300 B (+0 B)` 不变并开启 `-Wstack-usage` 编译守卫。

### `U-MAJ-5`（Round 5 `M6`）：Table 4 加粗终点与检验终点错配 & seed-42 表注透明化
- **核查与接受**：完全属实。复核 [`generate_paper_assets.py#L681-L727`](../scripts/generate_paper_assets.py#L681-L727) 与 [`r3_paired_significance.csv#L98-L113`](../results_summary/r3_paired_significance.csv#L98-L113) 确认：`table4_std_b50inc50.tex` 对 `Last` 列加粗，但查表使用的是 `Novel-50`（$N=5,000$）的 Holm 判定；且 Table 1/2/4 均值（3 类序）与检验均值（seed-42）的口径差异未在表注中明示。
- **整改（P0，工单 `R56-A5`）**：
  1. 在 `run_r3_rectification.py` 中为 `std_b50_inc50` 补齐 **全 100 类 `Last`（$N=10,000$）** 的配对 McNemar + Bootstrap + Holm 检验（与现有 `Novel-50` 并列）；
  2. 重构 `generate_paper_assets.py` 的 `_best_feasible_keys` 接口，强制要求加粗指标键与 `sig_lookup` 检验终点键严格绑定同一指标（`Last` 用 `Last` 的 Holm、`Novel-50` 用 `Novel-50` 的 Holm）；
  3. 在 Table 1 / 2 / 4 表注中显式写明：“展示均值为 3 随机类序平均；配对 McNemar $p$ 值、95% CI 及 Holm 显著性加粗基于 seed-42 完整测试集配对检验”。

### `U-MAJ-6`（Round 6 `M4`｜Round 5 `m14`）：Table 7 “21/21” 独立性夸大与最后一列跨精度比较
- **核查与接受**：完全属实。7 个场景×协议共享 3 个预训练任务（CIFAR-10 / CIFAR-100 B50 / KWS B15）× 3 种子 = **9 个独立骨干**；且报告 §2.2(f) 最后一列将 `TinyACL Q15/Q15` 对标了 `SLDA Q15/Q7`（跨精度）。
- **整改（P0，工单 `R56-A5`）**：全仓取消“21/21 独立胜出”，改为 **“每个场景×协议均达成 3/3 骨干训练种子领先（基于 3 预训练任务 × 3 种子 = 9 个独立骨干）”**；Table 7 与报告 §2.2(f) 改用 `r3_multiseed_backbone_summary.csv` 中已有的同精度 `DeepSLDA_Plastic_Q15Q15` 与 `FeCAM_Shared_Q15Q15` 计算同精度差值（报均值差、最小种子差与效应量，不宣称 $n=3$ 的符号检验显著性）。

### `U-MAJ-7`（Round 6 `M6`｜Round 5 `m10`）：缺 F412ZG 板上稠密 `Deep SLDA` 基线时延与能耗对照
- **核查与接受**：完全属实。稠密 `Deep SLDA Q15/Q7`（`179.6 KB`）与 `Q15/Q15`（`198.3 KB`）均装得进 F412ZG 256 KB SRAM1；缺少板上对照会导致 C3 的实测硬件收益难以量化（也无法验证打包下三角索引是否带来时延/能耗惩罚）。
- **整改（P1，工单 `R56-C4`）**：在 F412ZG 固件中以编译开关实现稠密 $D \times D$ 布局的 `Deep SLDA Q15/Q15` 对照算子（`sample_update`、`batch_update(48)`、稠密 Cholesky `consolidate`），在相同 `-O3`、DWT 与 INA219 条件下实测对比 RAM、时延与能耗。在完成实测前，所有文档均严格声明 Stage 2 能耗为“可行性与成本拆解”，不宣称相对基线的能效优势。

### `U-MAJ-8`（Round 6 `M8`｜Round 5 `M7`, `m12`）：Wigner 项在主部署 Q15 不活跃与 R3-C (`Q7/Q7`) 决策边界
- **核查与接受**：完全属实。Q15 档位上 $\alpha_{\text{quant}} \sim 10^{-6}$；“确定性零重试”是 `1,320` 次测试上的经验零失败，而非数学绝对保证（且固件实际保留 8 次回退重试）。
- **整改（P0 收紧措辞 + P1/P2 `R56-D1` 视周期决策）**：
  1. **P0 立即收紧**：全文将“确定性零重试保证”改为 **“在全部 10 轨 × 5 位宽（1,320 次求解）上实现经验零初始失败；固件保留有界回退重试兜底”**；在摘要与贡献段坦诚说明 Q15 档位中 Wigner 项处于静默量级，凡提及 Q7 均紧邻标注 **`(simulation)`**（直至硅验证完成）；
  2. **P1/P2 推进 `Gate R3-C`（工单 `R56-D1`）**：若冲刺高分且周期允许，实现 C99 `TINYACL_COV_BITS=7` 并在 F412ZG（及规划的 F411RE 128 KB）上实测 `TinyACL Q7/Q7` 恒定时延 vs `Deep SLDA Q7/Q7` / `OAS-only Q7` 触发重试后的真实 WCET 时延分布；若受会议截稿时间限制暂缓，则将 Q7 上硅留作 IEEE TCAD 扩展版，并按 §五 理性调整贡献排序。

---

## 四、全部 MINOR 问题逐条处置总表（R5 `m1–m17` + R6 `M7(2–4)` + R6 `Minor 1–6`）

| 统一编号 | 原评审编号 | 涉及文件 / 位置 | 拟执行整改措施 | 所属 Gate |
| :---: | :---: | :--- | :--- | :---: |
| `U-MIN-1` | R5 `m1` | `board_f412_results.md#L79-L112`, `phase3_stage_report.md` | 删除未实测物理断电的“掉电安全”措辞，改为“撕裂写可恢复的 A/B 提交协议（经主机 NOR 撕裂写仿真 + 双板跨复位恢复验证）”；如保留则执行 `R56-D2` 100× MOSFET 物理断电测试 | `R56-A4` / `R56-D2` |
| `U-MIN-2` | R5 `m2` | `board_f412_results.md#L115` | 立即删除未实测的 CMSIS-NN “加速约 3×–4×”预测数字（除非后续实测 CMSIS-NN） | `R56-A4` |
| `U-MIN-3` | R5 `m3, m17`; R6 `Minor #2` | `phase3_stage_report.md` (§0, §1.2-C, §1.4, §2.3, §2.4, §2.5-1, §3.1 Fig.5, §4.1, §5) | 全面同步全部 9 处过时状态：引用已完成初稿的 `literature_review_2023_2026_key_works.md`；更新 §1.4 C2/C3、§2.3 为 `7+1`、Fig. 5 为已完成 A7、§4.1 R4 为已执行、§5 标题及 `table1–8`；清除与纯 C99 骨干冲突的 TFLM 元数据残留描述 | `R56-A6` |
| `U-MIN-4` | R5 `m4` | `phase3_stage_report.md`, `tables_auto.md`, `README.md` | 将“预注册的 28 组主比较”改为“设计时预先指定的 28 组主比较（pre-specified primary comparisons）” | `R56-A5` |
| `U-MIN-5` | R5 `m5` | `docs/logs/f412_stage2_e2e_d192_q15_raw_20261218.log#L73-L74` | 移除原始捕获日志中事后插入的 `# Note`，还原为逐字原始日志；将 `prog=0.13 ms` 打印勘误移入独立 `docs/logs/ERRATA.md`（且路线 B 重跑将使用已修复 `total_program_cycles` 的固件） | `R56-A6` |
| `U-MIN-6` | R5 `m6`; R6 `Minor #3` | `board_f412_results.md#L94`, `phase3_stage_report.md#L303`, `README.md#L19` | `cos_sim = 1.0000001` 统一在正文/表内写作 `1.000000`（附注 FP32 归一化内积舍入至 `1.0000001`），固件打印增加 `[-1, 1]` clip 或标注归一化内积 | `R56-A4` |
| `U-MIN-7` | R5 `m7` | `board_f412_results.md#L115`, `phase3_stage_report.md#L309`, `paper_skeleton.md#L50` | 将“严格保守的端到端上界”改为“未启用 SIMD 的可移植标量 C99 参考实现实测值（unoptimized scalar reference latency）” | `R56-A4` |
| `U-MIN-8` | R5 `m8` | 全仓硬件摘要与表格 | 硬件时延与能耗统一保留 2–3 位有效数字并附 95% CI/不确定度；`0.25%` 移至附录内部一致性核对 | `R56-A4` |
| `U-MIN-9` | R5 `m9` | Git 仓库 (`main` ahead 2 + 未追踪评审报告) | 在完成 `Gate R56-A` 与 `R56-B` 后统一 commit、push 至 `origin/main` 并打里程碑 tag，锁定论文版本与代码/日志哈希对应 | `R56-D3` |
| `U-MIN-10` | R5 `m10` | `board_f412_results.md`, `phase3_stage_report.md` | 未完成板上稠密基线对照前，严禁将“head 占 15.7%”解读为相对基线的能效优势；定位为单系统成本拆解（见 `U-MAJ-7`） | `R56-A4` / `R56-C4` |
| `U-MIN-11` | R5 `m11` | `phase3_stage_report.md#L106`, `paper_skeleton.md` | 明确交代 Stage 2 采用零依赖自研纯 C99 INT8 骨干是对早期 TFLM/CMSIS-NN 路线的有意工程替换（原因：零依赖、确定性静态内存、透明位级核验），统一全文措辞 | `R56-A6` |
| `U-MIN-12` | R5 `m12` | `README.md`, `paper_skeleton.md`, `phase3_stage_report.md` | 摘要与贡献段提及 Q7 收益时紧邻标注 `(simulation)`，主贡献叙事以 Q15 硅验证配置为核心 | `R56-A2` |
| `U-MIN-13` | R5 `m13`; R6 `M7(2)` | `board_f412_results.md`, `phase3_stage_report.md`, `table8` | 明确将 Stage 2 “端到端”限定为 **`spectrogram-to-label (backbone + head)`**，显式披露麦克风/ADC/STFT/Log-Mel 前端不在当前测量范围内 | `R56-A1` |
| *（已升级）* | R5 `m14` | `phase3_stage_report.md#L232-L248`, `table7_multiseed_backbone.tex` | 已合并升级至 **`U-MAJ-6`**（与 R6 `M4` 一并修正“21/21”表述及 Table 7 同精度列） | `R56-A5` |
| `U-MIN-14` | R5 `m15`; R6 `M7(3)` | `board_f412_results.md`, `phase3_stage_report.md`, `table8` | 明确 F412 为单 Bank Flash，约 `1.88–3.05 s` A/B 提交期间为 **blocking commit**（停顿推理，除非关键 ISR/代码驻留 RAM）；补充 Flash 寿命估算：`10,000` 次擦写/扇区（ST DS11139）× A/B 双槽 = **`20,000` 次巩固提交** | `R56-A4` |
| `U-MIN-15` | R5 `m16`; R6 `M7(4)` | `phase3_stage_report.md#L162-L168,L183`, `board_f412_results.md` | 统一并注明两处保守估算差：骨干权重 `79.7 KB` 为纯参数（`81,648 B`），导出实测 `86.95 KB`（`89,040 B`）含 per-channel scale/bias；SRAM 模型 `36 KB` Arena 偏保守，C99 实测为 `30.00 KB` 且完全复用 `ws->L_packed` | `R56-A6` |
| `U-MIN-16` | R6 `Minor #1` | 全仓数学公式（`phase3_stage_report.md`, `paper_skeleton.md` 等） | ① 将矩阵最大绝对值记号 $\|S\|_\infty$ 全部改为 **$\|S\|_{\max} = \max_{i,j}|S_{ij}|$**；② 说明 $\hat{\Sigma}=S/N$ 采用 MLE 归一化而非 $N-K$（$N\gg K$ 差异 `<0.2%` 且防早期除零）；③ 显式声明 LDA 偏置 $b_c=-\frac{1}{2}\mu_c^\top w_c$ 采用**等先验 $\pi_c = 1/K$ 假设**（适配不均衡 Si-Blurry） | `R56-A6` |
| `U-MIN-17` | R6 `Minor #4` | `phase3_stage_report.md#L222` | `KWS 35w SiB` 行将 `Q15/Q7 (76.58%)` 与 `Q15/Q15 (76.52%)` 按 Holm 持平规则**共同加粗** | `R56-A5` |
| `U-MIN-18` | R6 `Minor #5, #6` | `results/e0c_adaptive_shrinkage/`, `docs/phase3_stage_report.md` | ① 将 `e0c` 减法相消 vs Chan/Welford 汇总导出为 `results_summary/e0c_subtraction_vs_welford_summary.csv` 并纳入 git；② 将 `81 KB` 的 `phase3_stage_report.md` 拆分为精简有效 SSOT 主报告 + `docs/review_audit_ledger.md` + `docs/verification_runbook.md`，并将 Round 1–4 历史过程文档归档至 `docs/archive/` | `R56-A6` / `R56-D3` |

---

## 五、论文贡献主线重排与就绪度现实判断

我们完全认同两份评审报告的综合裁定（当前为 **`B+（条件性）`**，尚不宜直接进入投稿定稿），并将按以下修订后的逻辑主线收敛全部后续整改与英文正文写作：

1. **贡献重排（严格按可辩护证据强度排序）**：
   - **主贡献 C3（证据最扎实）**：**面向物理 ≤256 KB 裸机 MCU 的零 `malloc` / 零 W-RAM Flash-XIP 定点二阶流式判别运行时与双平台硅验证**——在完成 `R56-C1`（真实 KWS 端到端注册与片上准确率）、`R56-C2`（INA219 重复测量与误差预算）、`R56-C3`（全 8 KB 栈实测与瘦身）与 `R56-C4`（F412 板上稠密基线对照）后，形成无懈可击的系统证据链；
   - **理论与数值核心贡献 C2（经 `R56-B1~B4` 升级闭环后立住）**：**面向多步重量化的闭式量化底噪感知收缩（累积修正 Wigner 底噪 + OAS）**——以“**跨数据集、跨位宽免调参**”为核心主张，经 A8 实测误差分解、$\sqrt{D}$ 维度缩放与细网格跨模态 CV 形成自洽命题（并与 `literature_review_2023_2026_key_works.md` 中的 Zhang & Lyashev 2024 / Scott & Tûma 2024 / Kulkarni et al. 2026 明确划界）；
   - **辅助问题刻画 C1（降格为设计空间与失效边界分析）**：系统界定 `<256 KB` 下固定线性 RP（E0）、一阶原型、充分统计量减法重构反例（E0c）及固定单一 $\epsilon$（A5）的失效边界，不将 Welford 累加或打包存储本身夸大为算法首创。
2. **投稿门控门槛**：
   - 完成 **Gate R56-A + R56-B（全部 P0，纯文档与 CPU，约 2.5–3.5 天）** 后，消除所有逻辑自相矛盾、归因缺陷与统计端点错配；
   - 完成 **Gate R56-C（全部 P1，F412ZG 硬件补测，约 4–6 天）** 后，论文整体就绪度预计由当前 `B+（条件性）` 实质性跃升至 **`A−`**，具备冲刺 **ICCAD 2027 / ESWEEK 2027 (CODES+ISSS)** 以及后续扩展至 **IEEE TCAD / ACM TECS** 的坚实基础。
