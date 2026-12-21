# TinyACL v3.0 独立评审意见逐条回复文档

> **回复日期**：2026-12-15  
> **对应评审**：[review_report_20261215.md](review_report_20261215.md)  
> **配套执行计划**：[rectification_plan_20261215.md](rectification_plan_20261215.md)  
> **核验说明**：本回复基于对仓库源码、原始 CSV/JSON、本地 C99 固件与 ST 官方芯片手册（DS11581 / RM0402）的逐行复核撰写；对评审指出的真实缺陷全部坦诚认领并落入整改排期，仅就 1 项芯片硬件事实（STM32F412ZG SRAM 架构）提供官方手册勘误说明。

---

## 1. 总体回应与受理概览

非常感谢这份独立评审。评审团队不仅审读了全部文档，还实操复现了 C99 Host Gate、核验了 `-DTINYACL_MAX_D=192` 的结构体大小并逐项交叉核对了 `results/` 原始 CSV，精准抓出了多处**足以导致顶会直接拒稿的硬伤**（特别是 `max(arena, workspace)` 遗漏导致的峰值 SRAM 低估、`NO_W_RAM` 预测回退至 golden W 的功能缺陷、`Deep SLDA` 与 `OAS-only (c_q=0)` 决定性对照缺失、以及 `phase1_stage_report.md` §2.4 手抄数字错误）。

经逐项源码与数据核验，我们对评审全部意见的受理情况汇总如下：

| 类别 | 评审项 | 核验结果 | 受理判定 | 对应整改任务 |
| :--- | :--- | :--- | :---: | :---: |
| **§3.1 CRITICAL** | 峰值 SRAM 漏算 `max(arena, workspace)`，“<128 KB”不成立 | `run_e2_v3_main_table.py:217` 确有缺陷 | **完全接受** | `R-P0-1`, `R-P0-2` |
| **§3.2 CRITICAL (1–6, 8)** | Flash 仅做 RAM CRC、`NO_W_RAM` 回退 golden W、C99 缺 `Q15Q15`、E8 为合成冒烟、E7 未测、文件未入库 | 源码与现状 100% 属实 | **完全接受** | `R-P0-5`, `R-P2-1~4`, `R-P3-1` |
| **§3.2 CRITICAL (7)** | STM32F412ZG 内存结构与“MCUNetV2-M4”命名 | ST 手册 DS11581/RM0402 证实 F412ZG 为 256 KB 连续 SRAM1 无 CCM；命名确不规范 | **部分接受 + 硬件事实澄清** | `R-P0-3` |
| **§3.3 MAJOR (1–6)** | 缺 `Deep SLDA` 与 `OAS-only (c_q=0)`、`c_q=2` 口径、“Cholesky 崩溃”用词、音频 E4 单 seed、“定理”措辞 | 全部属实，直击核心立论 | **完全接受** | `R-P1-1~4`, `R-P0-3` |
| **§3.4 MAJOR (1–8)** | 3 seeds 未改类序、`B50-Inc50` 协议名不标准、基线 head-only 标注、E1 `best_acc` 口径、`QA-Cond` 展示、`FP32 Upper` 与 Pareto 措辞 | 全部属实 | **完全接受** | `R-P1-5~8`, `R-P0-3` |
| **§4.1–§4.4 一致性** | §2.4 E4 手抄错误、Phase 0 E1 4 类误写、骨架/矩阵过期、Makefile 与 README 冲突、E0 缺自动裁决落盘 | 全部核实属实 | **完全接受** | `R-P0-2`, `R-P0-4`, `R-P0-5` |
| **§6 定位与叙事** | 降格 RP 证伪为动机/消融；主叙事聚焦 Quantization-Aware Second-Order CL；优先冲刺 DATE/DAC/ICCAD 再视完整证据冲 MLSys/SenSys | 高度认同 | **完全接受** | `R-P0-3`, `R-P3-2` |

---

## 2. 逐条核验与正式回复

### 2.1 对 §3.1 【CRITICAL】峰值 SRAM 系统性低估的回复

- **核验确认**：经检查 `scripts/run_e2_v3_main_table.py:217`，脚本当前使用 `peak_sram_kb = round(arena_kb + state_kb + 16.0, 2)`，确实遗漏了 Cholesky 求解工作区 `tinyacl_workspace_t`（`D=179` 时 `65.03 KB`，`D=192` 时 `74.62 KB`），且对基线与 TinyACL 采用了不统一的固定开销（`8 KB` vs `16 KB`）。对 `Tiny-DSCNN`（前向 Arena 仅 `36 KB` < 工作区 `74.62 KB`），该公式系统性低估了约 `22–38 KB` 的峰值 SRAM。
- **正式回应（完全接受）**：
  1. **立即撤回全部“严格 `<128 KB`”表述**（含 README、阶段报告、图 2/图 3 及图注），将全篇内存边界诚实且严格地锚定在 **“`<256 KB` SRAM”**（所有配置统一口径下处于 `128–163 KB`，仍留有 `93–128 KB` 充足裕量）。
  2. **统一所有方法的内存统计口径**：全部基线与 TinyACL 严格采用同一公式
     $$\text{Peak SRAM} = B_{\text{state}} + \max(B_{\text{fwd\_arena}}, B_{\text{solver\_ws}}) + B_{\text{stack}}(8\text{ KB}) + B_{\text{HAL}}(5\text{ KB})$$
     其中 `B_state` 与 `B_solver_ws` 直接对齐 C99 `sizeof(...)` 与 `arm-none-eabi-size` / `.map` 实测值，并补充 `0xA5A5A5A5` 栈涂色水位线（stack watermark）实测。
  3. **同步重算与重绘**：修复 `scripts/run_e2_v3_main_table.py`、`src/tinyacl/utils/memory.py` 与 `scripts/generate_paper_assets.py`，重新生成 Table 1/2 与 Fig. 2/3。

---

### 2.2 对 §3.2 【CRITICAL】Flash 持久化、无 W 路径与硬件证据的回复

- **第 1–3 条（真 NOR Flash 驱动、`NO_W_RAM` 回退 golden W、RAM CRC 命名）— 完全接受**：
  - 经核查 `firmware/tinyacl_mcu/tinyacl_v3.c:414-436` 与 `tinyacl_stm32_bench.c:151-176`，评审意见完全准确：当前仅有内存态 CRC32 校验，且 `TINYACL_BENCH_NO_W_RAM` 下 `predict_one` 回退读取了 `TINYACL_GOLDEN_W_COLS`，并未验证本次学到的 `W`。
  - **整改承诺**：
    1. 立即修正文档，将当前已完成项准确降级表述为“协议头与内存态 CRC32 校验已就绪，真实 Flash 驱动待实现”；
    2. 在 `firmware/tinyacl_mcu/` 新增可移植 Flash HAL 接口（Host 端对接虚拟 NOR Flash 扇区数组模拟擦除/写入/掉电重启，STM32 端对接 `HAL_FLASHEx_Erase` / `HAL_FLASH_Program`）；
    3. 修复 `NO_W_RAM` 路径：`bench_emit_col` 将本次求解出的每一列 `w_c` 直接写入 Flash W 扇区，`predict_one` 从 Flash XIP 映射地址（Host 从模拟 Flash 缓冲）读取本次学到的 `W` 完成推理，彻底移除预测阶段对 `TINYACL_GOLDEN_W_COLS` 的回退引用，并在 H7A3 真机实测完整 `擦除 → 编程 → 掉电/复位读回 → CRC32 校验 → XIP 推理`。
- **第 4 条（C99 仅支持 `Q15Q7`，未实现 `Q15Q15`）— 完全接受**：
  - 在 `tinyacl_v3.h/.c` 中通过编译期宏 `TINYACL_PROTO_BITS`（支持 `7` 与 `15`）正式实现 `Q15` 原型存储分支，并在 Host Gate G4 与 STM32 工程中同时验收 `D=179 Q15Q7`、`D=192 Q15Q7`、`D=192 Q15Q15` 三组配置，消除“仿真与固件配置脱节”问题。
- **第 5–6 条（E8 为合成冒烟、E7 能耗未测、`predict_one` 仅为分类头）— 完全接受**：
  - 将当前 H7A3 测试明确更名为 **Gate G7a（合成特征 Bit-Exact 冒烟测试，4 任务/192 训练/32 测试）**；
  - 将 `0.203 ms` 明确更名为 **`predict_head`（100 类线性分类头时延，不含骨干前向与特征提取）**；
  - 规划 **E8-Full（真实冻结 INT8 骨干提取的 CIFAR-100 / KWS 10 任务测试流板端灌流评测）**，并在 `NUCLEO-F412ZG + INA219` 到货后补齐端到端延迟与能耗（E7）。
- **第 7 条（STM32F412ZG 硬件 SRAM 结构与命名）— 硬件事实礼貌澄清 + 接受命名建议**：
  - **硬件事实澄清**：经复核 STMicroelectronics 官方数据手册 **DS11581**（*STM32F412xE / STM32F412xG*, Section 3.5 *Embedded SRAM*）与参考手册 **RM0402**（Section 2.3 *Memory map*），**STM32F412ZG 确实集成一整块连续的 256 KB 系统 SRAM（`SRAM1`，地址范围 `0x2000 0000 – 0x2003 FFFF`，0 等待周期，全 DMA 可访问），并且物理上不包含 CCM RAM**（`0x1000 0000` 区域无内存映射；GNU 链接脚本即为单一 `RAM (xrw) : ORIGIN = 0x20000000, LENGTH = 256K`）。评审报告所提及的“192 KB SRAM1/2/3 + 64 KB CCM”实际对应 **STM32F429 / STM32F439**（STM32F407 则为 128 KB SRAM + 64 KB CCM = 192 KB）。这正是本项目特意避开 F407/F429、采购 `NUCLEO-F412ZG` 的根本原因。
  - **接受命名建议**：完全接受关于“MCUNetV2-M4 不是正式型号”的批评，所有文档将统一改写为 **“ST NUCLEO-F412ZG（`STM32F412ZGT6`，Cortex-M4F @ 100 MHz，256 KB 连续 SRAM1 / 1 MB Flash，MCUNetV2 评测平台之一）”**，并在硬件到货后直接随库公开实际 `.ld`、`.map` 与 `arm-none-eabi-size` 原始输出。
- **第 8 条（未跟踪文件与原始日志入库）— 完全接受**：
  - 将 `firmware/stm32h7a3_tinyacl/`、`docs/board_h7a3_results.md`、原始串口完整抓取日志以及轻量级 `results_summary/`（关键 CSV/JSON，不含大 `.pt` 权重）直接提交至 GitHub，确保任何评审人克隆仓库即可独立复核全部主表与日志。

---

### 2.3 对 §3.3 【MAJOR】决定性消融与方法口径的回复

- **第 1 条（补齐 Deep SLDA 与强二阶基线）— 完全接受**：
  - 这是最具价值的学术建议。我们将以**完全相同的冻结 INT8 特征、同等状态内存预算与相同多类序 3-seed 协议**补齐：
    1. **Deep SLDA**（Hayes & Kanan, CVPRW 2020）：包含标准在线协方差更新（`plastic` 模式）与固定基准协方差（`fixed` 模式）两个版本，并考察其在 `FP32` 与 `Q15/Q7` 下的精度与稳定性；
    2. **FeCAM**（Goswami et al., NeurIPS 2023）：代表现代原型+马氏距离/余弦变换强二阶基线。
- **第 2 条（补齐 `OAS-only (c_q=0)` 决定性消融）— 完全接受**：
  - 立刻在 E4 全位宽（`FP32 / Q15 / Q12 / Q10 / Q7`）× 双模态（视觉 + 音频）× 3 seeds 上补跑 **`OAS-only (c_q=0)`**，与 `Naive_a2e-5` 及 `QA-OAS (c_q=0.5, 1, 2, 4)` 同台对比。
  - **坚持科学诚实原则**：我们承诺依据 `OAS-only` 的真实实验结果决定论文立论——若 `OAS-only` 在 `Q10/Q7` 仍触发显著初始分解失败而 Wigner 项彻底清零，则 Wigner 项作为核心数学贡献；若 `OAS-only` 本身已基本无失败，则诚实将 Wigner 项定位为极端低位宽安全兜底（safety floor），绝不夸大。
- **第 3–6 条（措辞严谨化与音频 E4 扩至 3 seeds）— 完全接受**：
  - 全文将“零超参 / zero-tuning”改为 **“no per-dataset hyperparameter tuning (fixed theoretical factor $c_q=2$)”**，并附 $c_q$ 敏感性消融；
  - 将“Cholesky 崩溃”改为 **“initial Cholesky factorization failure / jitter-fallback rate（初始分解失败率 / 抖动回退率）”**，同时报告重试次数与精度损失；
  - 将音频 KWS E4 补齐至 **3 seeds (`42, 43, 44`)**；
  - 将“Wigner 位宽悬崖定理”改称为 **“quantization noise-floor stability analysis / empirical bit-width cliff”**（如在论文正文提供严格 Weyl 谱扰动推导，则规范标注为 Proposition 1）。

---

### 2.4 对 §3.4 【MAJOR】实验协议与统计规范的回复

1. **视觉主表 3 seeds 改变真实类序（完全接受）**：重构 `run_e2_v3_main_table.py`，使每个 seed 绑定独立的随机任务类别排列（3 distinct class orderings × 3 seeds），同步重跑视觉主表并报告反映任务序波动的均值 ± 标准差。
2. **协议规范命名与标准 `B50-Inc50` 补测（完全接受）**：将现有 `base_classes=0` 的 10 任务协议明确更名为 **`50%-Overlap 10-Task CIL`**；同时新增标准 **`Standard B50-Inc50`（Task 0 = 50 类 Base Session，随后 10 任务 × 5 类增量）** 对照实验，确保与 O-FSCIL / Deep SLDA 文献直接可比。
3. **基线标注与音频 `Raw Ridge` 归因核查（完全接受）**：所有主表将重实现基线显式标注为 `(head-only)`；同时对音频 KWS 的 `Raw Ridge` 补跑 $\lambda\in\{10^{-2}, 10^{-1}, 1, 10, 100\}$ 网格扫描，明确区分“类别不平衡导致”与“固定正则尺度失配导致”的真实贡献比例。
4. **E1 `best_acc` 与最终权重口径修复（完全接受）**：修复 `scripts/run_e1_pretrain.py`，统一对**最终保存的同一个 `.pt` checkpoint**（或在独立验证集上选出的最优 checkpoint）评测 `FP32 / INT8 / INT4`，并重新对现有 5 个已训练权重计算严格同口径的 FP32 精度，修正负值 `int8_drop_pp` 口径。
5. **消融透明度与严谨命名（完全接受）**：在附录公开含 `QA-Cond` 在内的完整方法变体表；全文将 `FP32 Upper` 改称 **`FP32 Reference`**；将“strictly dominates the Pareto frontier”改写为 **“extends the accuracy–SRAM Pareto frontier in the 128–160 KB operating regime”**；收敛“全面碾压”表述，实事求是突出零重叠迁移与不平衡音频场景下的核心增益。

---

### 2.5 对 §4 文档与数据一致性的回复

- **§4.1 `phase1_stage_report.md` §2.4 手抄数字错误（完全接受）**：确认 §2.4 误引用了早期 `E0c` 单 seed 诊断表数字，与 §4.4 及 `table3_e4_bitwidth_and_g4.tex` 矛盾。整改后**彻底废除手工抄表**，改由 `scripts/generate_paper_assets.py` 一键同步导出全部 LaTeX 表与 Markdown 表。
- **§4.2 `phase0_stage_report.md` E1 4 类子集误标（完全接受）**：在 `phase0_stage_report.md` §2.1 显式标注该旧 run 为 `CIFAR-10 4-class subset (base_classes=4 bug)` 并撤回 `INT4 2.95 pp` 结论，指向全 10 类修正结果（`88.13% / 60.92%`）。
- **§4.3 过期骨架/矩阵与唯一真源（完全接受）**：同步更新 `paper_skeleton.md` 与 `experiment_matrix.md`，建立 `results_summary/ → generate_paper_assets.py → figures/tables/docs` 单一事实来源（Single Source of Truth）。
- **§4.4 `Makefile`、方法数与 E0 自动裁决（完全接受）**：
  - `firmware/tinyacl_mcu/Makefile` 新增 `test_d179`、`test_d192`、`test_d192_q15` 显式目标并与 README 严格一致；
  - `scripts/run_e0_kill_gate.py` 补写基于 YAML 预注册阈值的自动 Branch A/B/C 裁决函数并落盘 `e0_verdict.json`；
  - 统一主表方法分组（Baselines / Proposed / Ablations）。

---

### 2.6 对 §6 投稿定位与叙事重构的回复

完全赞同评审的战略建议：
- **论文主叙事**：正式确立为 ***Quantization-Aware Streaming Second-Order Analytic Continual Learning on Sub-256 KB Bare-Metal Microcontrollers***，以 `Deep SLDA` 与 `O-FSCIL` 为第一对标基线；
- **E0 RP 证伪定位**：由“推翻全部 RP 方法”降格为 **Section 3.1 实证动机与同预算设计边界分析**（严格限定在固定线性 RP + `<256 KB` 裸机预算条件下）；
- **投稿节奏**：优先完成本轮 `P0 + P1 + P2` 整改（预计 1–2 周内全部闭环），确保论文在 **IEEE DATE / DAC / ICCAD** 达到扎实可投水准；待 `NUCLEO-F412ZG + INA219` 端到端闭环数据补全后，再评估冲刺 **MLSys / ACM SenSys**。
