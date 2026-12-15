# TinyACL v3.0 阶段报告与实验数据独立评审

> **评审日期**：2026-12-15  
> **评审对象**：`tiny-acl` 仓库当前工作区（README、阶段报告、实验矩阵、论文骨架、图表资产、`results/` 原始 CSV/JSON、C99 固件与 H7A3 工程）  
> **评审性质**：独立技术评审（文档审读 + 代码审读 + 原始数据抽查 + Host C99 复现）  
> **总体判断**：**阶段报告质量 A−；论文就绪度尚未达到 MLSys/SenSys 投稿标准。** 工程执行力与实验组织是明显强项，但“<128 KB 峰值”“双扇区 Flash”“MCU 全栈”等多处完成时表述领先于现有证据。
>
> **勘误（2026-12-15，第二轮复核后补注）**：本报告 §3.2(7) 关于 STM32F412ZG SRAM 架构的判断有误。F412ZG 是 **256 KB 连续 SRAM1、无 CCM**（F429/F439 才是 192 KB SRAM + 64 KB CCM）；项目在 [review_response_20261215.md](review_response_20261215.md#L56-L58) 中的纠正成立。另：F412 数据手册为 DS11139，DS11581 对应 F413xG/H。其余评审意见不受影响；第二轮复核见 [review_report_round2_20261215.md](review_report_round2_20261215.md)。

---

## 1. 结论摘要

| 维度 | 评价 | 说明 |
| :--- | :---: | :--- |
| 工程执行力与复现性 | **A−** | C99 引擎、Host Gate、双模态实验、图表资产组织完整；Host Gate 可独立复现 |
| E0 预注册与路线转向 | **A−** | 能依据原始数据主动证伪原 SeedRP 路线并改道，科研诚实度高 |
| 实验数据一致性 | **B** | 主表主要数字可由 CSV 对上，但 E4 报告表、Phase 0 E1 表存在明显错误/过期 |
| 论文新颖性与定位 | **B−** | 核心方法接近“定点化 streaming LDA / Deep SLDA”，最关键的 Deep SLDA 基线与 OAS-only 消融缺失 |
| 系统证据完整性 | **C+** | 主目标 F412 未测；真实 Flash 持久化未实现；能耗未测；板端 E8 仍是合成特征冒烟测试 |
| 论文就绪度（MLSys/SenSys） | **C+ / Major Revision** | 当前不建议直接投稿；补完关键证据后有竞争力 |
| 论文就绪度（DATE/DAC/ICCAD） | **B** | 在修正内存统计方式、补齐 Flash/F412 与基线后，是更现实的目标 |

**一句话结论**：这是一份优秀的阶段进展报告，但还不是一篇完成态的系统论文。当前最需要修的不是“故事”，而是三处证据缺口：**（1）峰值 SRAM 统计方式低估了 D=192 配置的真实占用；（2）Flash/无 W 路径与 F412 主目标尚未落地；（3）Deep SLDA 与 OAS-only 这两个决定性对照缺失。**

---

## 2. 评审范围与核验方法

### 2.1 评审范围

- 顶层文档：`README.md`、`paper_skeleton.md`、`experiment_matrix.md`
- 阶段报告：`docs/phase0_stage_report.md`、`docs/phase1_stage_report.md`、`docs/board_h7a3_results.md`
- 论文资产：`paper_assets/figures/`、`paper_assets/tables/`、`paper_assets/README_ASSETS.md`
- 实验脚本与原始数据：`scripts/`、`results/e0_*`、`results/e1_*`、`results/e2_*`、`results/e4_*`
- 固件与板级工程：`firmware/tinyacl_mcu/`、`firmware/stm32h7a3_tinyacl/`

### 2.2 实际核验

| 项目 | 核验方式 | 结果 |
| :--- | :--- | :--- |
| Host Gate G4 | 用 GCC 16.2.0 与 Clang 23.1.3 按 README 命令重新编译并运行 | ✅ 复现 `state 51,336 B`、`workspace 66,588 B`、`max_rel_logit_err 8.05e-6`、`top1 32/32`、CRC PASS |
| D=192 静态内存 | 用 `-DTINYACL_MAX_D=192` 重新编译 | ⚠️ `state 57,472 B`、`workspace 76,416 B`，与主表 D=192 配置的峰值计算不一致 |
| 主表数字 | 抽查 `b50_mv2`、`b50_dscnn_w1`、`zero_overlap_dscnn_c10all`、KWS 的 summary CSV/JSON | ✅ 主要数字（如 61.66/50.21、46.85/35.50、88.41/79.09）能对上 |
| E4 报告表 | 与 E4 原始 per-seed / summary CSV 对照 | ❌ `phase1_stage_report.md` §2.4 多处数字与当前 CSV 不一致 |
| H7A3 真机 | 仅见 `board_h7a3_results.md` 汇总，未见原始串口日志 | ⚠️ 无法独立复核 |
| F412、INA219、E8 全流程 | 无数据 | ❌ 未完成 |

### 2.3 限制

本机未安装 PyTorch，未重新训练主表模型；对 GPU 实验的核验限于**原始 CSV/JSON 抽查 + 代码审读**。C99 Host Gate 为独立重编复现。H7A3 的周期、内存数据来自报告本身，没有原始串口日志可复核。F412 与 INA219 尚无数据。

---

## 3. 主要问题（按严重度）

### 3.1 【CRITICAL】峰值 SRAM 被系统性低估，“<128 KB”主张不成立

这是目前最严重的问题。`tinyacl_state_t` 之外还有一个独立的 FP32 Cholesky 工作区 `tinyacl_workspace_t`（见 [tinyacl_v3.h](../firmware/tinyacl_mcu/tinyacl_v3.h#L52-L58)）：

- D=179：`sizeof(tinyacl_workspace_t) = 66,588 B = 65.03 KB`
- D=192：`sizeof(tinyacl_workspace_t) = 76,416 B = 74.62 KB`

但主表中 TinyACL 的 peak 是按 `state + 骨干前向 arena + 16 KB` 估算的（见 [run_e2_v3_main_table.py](../scripts/run_e2_v3_main_table.py#L202-L218)），没有取 `max(arena, workspace)`。对于 D=192 的 Tiny-DSCNN，前向 arena 仅 36 KB，而 Cholesky workspace 为 74.62 KB，实际峰值必须以更大的 workspace 为准。

| 配置（D=192） | 报告 peak | C99 state + workspace 最低值（不含栈/HAL） | 结论 |
| :--- | ---: | ---: | :--- |
| K=100，Q15Q7 | 108.1 KB | 56.1 + 74.6 = **130.7 KB** | 已超 128 KB |
| K=100，Q15Q15 | 126.9 KB | 74.9 + 74.6 = **149.5 KB** | 已超 128 KB（Q15Q15 未在 C99 中实现，为推导值） |
| K=35，Q15Q7（音频） | 95.2 KB | 43.2 + 74.6 = **117.8 KB** | 不是报告的 95 KB |

由此产生的影响：

1. **“Tiny-DSCNN 80 KB Flash，峰值 108–127 KB < 128 KB”不成立**（见 [README.md](../README.md#L27)、[phase1_stage_report.md](phase1_stage_report.md#L195)）。
2. **“音频 KWS 峰值 95–102 KB”不成立**，实际 state+workspace 约 118–124 KB。
3. **“<256 KB”主标题仍然成立**：130.7/149.5 KB 都低于 256 KB。需要收回的是 **“sub-128 KB”** 这一档，而不是整个课题。
4. 对于 D=179 的 F412 模式，报告 `120.16 KB` 也未含栈（见 [board_h7a3_results.md](board_h7a3_results.md#L21)）；加 8 KB 栈后为 `128.16 KB`。在没有栈水位线的情况下，“严格 <128 KB”不能写成“已证实”。
5. 基线（O-FSCIL/CORE-ACL/Raw Ridge）按 8 KB stack 估算，而 TinyACL 在 E2 中按 16 KB overhead 估算；图 3 的内存帕累托前沿在开销上也不统一。

**修法**：统一为 `state + max(forward_arena, workspace) + stack + HAL`；对 D=192 做实际编译并读取 `.map`；重新生成 Table 1/2、Fig 2/3 和 README 中所有 peak 数字。在此前不要再用“严格 <128 KB”。

---

### 3.2 【CRITICAL】Flash 与无 W 路径未实现，F412 还未做物理验证

这一部分与“完成状态”的表述差距最大。

1. **没有真实 NOR Flash 擦除/写入/读回代码。**  
   [tinyacl_v3.c](../firmware/tinyacl_mcu/tinyacl_v3.c#L414-L436) 中只有 `tinyacl_make_flash_header` 与 `tinyacl_verify_flash_record`，它们对 RAM 中的 `tinyacl_state_t` 计算 CRC，不是双扇区 A/B Flash 往返。README、图 2、[STM32_INTEGRATION_GUIDE.md](../firmware/tinyacl_mcu/STM32_INTEGRATION_GUIDE.md#L28) 中的“双扇区 Ping-Pong Flash”“按列写入 Flash”目前是设计意图，不是已实现功能。
2. **`TINYACL_BENCH_NO_W_RAM` 模式下预测会回退到 golden W。**  
   [tinyacl_stm32_bench.c](../firmware/tinyacl_mcu/tinyacl_stm32_bench.c#L151-L176) 中 `w_target=NULL` 时 `bench_emit_col` 收到 NULL 直接返回；随后 `predict_one` 使用 `TINYACL_GOLDEN_W_COLS`，而不是本次学到的 `W`。因此计划中的 F412 “无 W 模式”在预测时不会使用本次学习结果。
3. **Host Gate 的 `flash_crc32_check=PASS` 和 H7A3 的 `crc32=PASS` 都是上述 RAM CRC**，不是 Flash 持久化测试。
4. **C99 引擎只支持 Q15 S + Q7 C。**  
   `tinyacl_state_t` 只有 `C_q7`（见 [tinyacl_v3.h](../firmware/tinyacl_mcu/tinyacl_v3.h#L39-L50)），没有 Q15 原型存储。论文中最显眼的 zero-overlap DSCNN `46.85/35.50` 及部分 B50/音频数字来自 **Q15Q15**，但固件只验证了 Q15Q7；Q15Q15 目前是仿真配置，不是可部署配置。
5. **H7A3 的 E8 是合成特征冒烟测试，不是完整 E8。**  
   [export_v3_golden.py](../scripts/export_v3_golden.py#L59-L96) 生成的是 4 个任务、192 个训练样本、32 个测试样本的合成特征；它证明“C99 数值与 PyTorch 一致”，但不是实验矩阵中 E8 的“10 任务灌流 + 全历史 AIA/Last 评测”（见 [experiment_matrix.md](../experiment_matrix.md#L46)）。
6. **E7 能耗完全未测。**  
   `predict_one` 0.203 ms 只是 **100 类分类头**的时延，不含骨干前向、特征提取、IO；不能当作端到端推理时延（[experiment_matrix.md](../experiment_matrix.md#L45)）。
7. **F412 的硬件事实仍是错的。**  
   文档反复写“256 KB 单一连续 SRAM1 无 CCM”（例如 [README.md](../README.md#L122)），但 STM32F412 的 256 KB 由 SRAM1/2/3（共 192 KB）+ 64 KB CCM 组成，并非一块连续 256 KB SRAM1。该点早在前一轮评审 [tiny-acl 评价.md](<../../literature/papers/tiny-acl 评价.md>) 中已指出，v3 文档仍未修。F412 确实是 [MCUNetV2](https://arxiv.org/html/2110.15352v2) 的实测平台之一（该文同时使用 STM32F746、STM32H743），但“MCUNetV2-M4”不是正式型号；且“256 KB 连续 SRAM1”表述必须更正。
8. **入库状态**：`docs/board_h7a3_results.md` 与 `firmware/stm32h7a3_tinyacl/` 当前是 untracked；`results/` 与 `*.pt` 被 `.gitignore` 忽略。阶段报告中的“已同步至 GitHub”表述（[phase1_stage_report.md](phase1_stage_report.md#L12)）会让审稿人以为可复核，但实际看不到这些原始证据。

> **需要公平区分**：H7A3 的 `194,644 B / 190.08 KB` 是 D=179、Q15Q7、带 `s_W_buf` 的实测 `.data + .bss`，这个数字本身可信；它证明了 C99 引擎在真实 M7 上的基本内存、时延与数值一致性。问题在于文档把“这个配置已验证”扩展成了“全栈/全模态/<128 KB 已证明”。H7A3 有 1.4 MB SRAM，也不能替代 F412 的 ≤256 KB 约束。

**建议**：

1. 真正实现 Flash 驱动（擦除/编程/读回/CRC、A/B 扇区选择），让 `predict` 从 Flash 读回本次学到的 W；然后把 `NO_W_RAM` 的预测路径改成读取本次学到的 W，再重跑 Host Gate。
2. F412 到货后测 `.map` 分 bank 放置、栈水位、D=192/音频配置，并记录 `arm-none-eabi-size`。
3. 把 E8 的“bit-exact 冒烟测试”和“完整 10 任务板端评测”分开命名，避免把前者写成后者。
4. 如果 F412 延误，可先用 STM32F746（320 KB）或其它 ≤256 KB 级别 MCU 做真实目标板；H7A3 只能作为跨核对照。

---

### 3.3 【MAJOR】方法核心贡献的决定性消融缺失：Deep SLDA 与 OAS-only

1. **Deep SLDA 是最大缺失。**  
   TinyACL 的核心是冻结特征上的在线类内协方差 LDA + 收缩 + 原型分类；Deep SLDA（Hayes & Kanan, CVPRW 2020）是最直接的同源方法。论文骨架自己把它列在 Related Work（[paper_skeleton.md](../paper_skeleton.md#L71)），却没有在实验中出现。没有它，“零调参量化二阶解析 CL”的新颖性会被审稿人质疑为“Deep SLDA 的定点化部署”。主表至少应增加 Deep SLDA（同样的冻结特征、同样的状态字节预算、3 seeds），并最好补充 FeCAM/RanPAC/Paissan et al. 中至少一个强二阶或 MCU 方案。
2. **Wigner 项的贡献没有被隔离。**  
   E4 中的 QA-OAS = OAS + `c_q · qfloor`，而 Naive 是固定小 α；若只看现有 E4，无法判断真正消除 Q7/Q10 失败的是 OAS 项还是新增的 Wigner 项。必须补 `c_q=0` 的 **OAS-only** 实验：如果 OAS-only 也 0 失败，则 Wigner 项的贡献不成立；如果 OAS-only 仍失败而 qfloor 修复，则这是本文的独立贡献。代码改动很小，但决定论文核心立论。当前 E4 只跑了 `Naive_a2e-5` 与 `QA-OAS_cq2`（见 [run_e2_v3_main_table.py](../scripts/run_e2_v3_main_table.py#L380-L390)）。
3. **`c_q=2` 是超参数。**  
   E0c 中实际扫过 cq=1/2/4，最后选了 2（[run_e0c_adaptive_shrinkage.py](../scripts/run_e0c_adaptive_shrinkage.py#L392-L401)），但没有验证集/预注册选择依据。论文应把“zero-tuning”改成“no per-dataset tuning, with a fixed c_q=2”，或报告 cq 敏感性；否则“零超参”是过度宣传。
4. **“Cholesky 崩溃”用词不准确。**  
   E4 的 `chol_fail` 是**初始** Cholesky 失败次数；代码随后用 jitter 重试（[run_e0c_adaptive_shrinkage.py](../scripts/run_e0c_adaptive_shrinkage.py#L205-L222)），仍能出解。Naive 在 B50 MV2 Q7 虽然 10/10 初始失败，但 Last 仍有约 50%。这是“需要回退”而不是“系统崩溃”。应报告“初始失败率 / 回退率 / 最终求解成功率 / 回退带来的精度损失”。
5. **音频 E4 只有 1 个 seed（seed=42，4 个 task）**，不是 3 seeds。视觉 E4 的 30 次是 3 seeds × 10 tasks。若论文写“跨模态 3-seed 验证”，需要区分（[run_kws_v3.py](../scripts/run_kws_v3.py#L569-L583)）。
6. **“Wigner 位宽悬崖定理”目前只是经验规律，不是定理。** 建议改成“empirical noise-floor law”或“stability analysis”。

---

### 3.4 【MAJOR】实验协议与统计问题

1. **视觉主表的 3 个 seed 没有改变类序。**  
   `run_e2_v3_main_table.py` 对 CIL 固定使用 `hard` 序号（CIFAR-100 为连续类号），Si-Blurry 固定使用 `medium` 序号（[run_e2_v3_main_table.py](../scripts/run_e2_v3_main_table.py#L255-L267)）；B50 的 base/novel 划分也绑定在 E1 checkpoint 的 seed 42 上。3 个 seed 实际主要改变训练特征增强（以及 Si-Blurry 的 blurry 样本散射）。因此当前标准差偏小，不能代表任务顺序变化带来的 variance。至少应使用 3 个类序 × 3 seeds，或明确说明并报告任务序敏感性。
2. **B50-Inc50 不是标准协议。**  
   当前是 `base_classes=0`，10 个任务覆盖全部 100 类，其中 50 类在预训练中见过（[run_e2_v3_main_table.py](../scripts/run_e2_v3_main_table.py#L258-L268)）；这不是“前 50 类 base session，后 50 类 incremental”的标准 B50-Inc50。论文必须改称“50%-overlap CIL”或改用标准协议，否则与 O-FSCIL 等文献数字不可比。
3. **基线是 head-only 的重实现。**  
   `SparseLastKCL` 只训练 25% 稀疏的线性头；`CompressedReplayCL` 是特征回放 + 线性头；`OFSCILPrototypeCL` 是冻结特征 + 原型，没有 [O-FSCIL](https://arxiv.org/abs/2403.07851) 的预训练/元学习特征提取器（见 [baselines.py](../src/tinyacl/algorithms/baselines.py#L168-L301)）。表里写“TTE-SparseCL / O-FSCIL / LifeLearner”容易让审稿人以为复现了原系统。至少要在表中标注 “head-only re-implementation”，最好补一个更强的 O-FSCIL 特征训练版本。`Raw Ridge` 在音频上崩到 40.8%，也不能仅归因于“类别不平衡”，需要固定尺度/正则的对照来排除实现问题。
4. **“12/12 全胜”是方法家族/改写基线范围内的结果。**  
   B50 MV2 CIL 的 Last 增益只有 +1.32 pp，audio B15 CIL 的 +10.32 pp 和 zero-overlap 的 +14–17 pp 才是真正的强结果。论文叙事不要用“全面碾压”覆盖所有场景。
5. **E1 的 FP32 精度是训练过程中测试集最佳值，不是最终 checkpoint 的精度。**  
   `train_backbone` 返回 `best_acc`，而保存的是最后一轮模型（[run_e1_pretrain.py](../scripts/run_e1_pretrain.py#L48-L62)）；INT8/INT4 又是在最终模型上评估，二者口径不一致，INT8 drop 甚至出现负值。应改为“最终精度”或在验证集上选 checkpoint。
6. **主表中 QA-Cond 消融被隐藏了。**  
   在 `b50_dscnn_w1` 的 CIL 中，`QA-Cond_Q15Q7` 为 61.66/49.89，高于主表展示的 QA-OAS Q15Q15 61.59/49.77；`b50_mv2` CIL 中 QA-Cond Q15Q15（61.84/50.29）也高于 QA-OAS Q15Q7（61.66/50.21）。如果仅报 QA-OAS，需要说明这是预注册的主方法选择，否则会被质疑事后挑选。建议在附录给出完整 variant 表。
7. **“FP32 Upper”不是上界。**  
   在 `b50_dscnn_w1` CIL、Si-Blurry 等格子中 TinyACL Q15Q15 的 AIA/Last 已略高于 FP32。应改名为 “FP32 reference”。
8. **“strictly dominates the Pareto frontier”不成立。**  
   O-FSCIL 在更低的 SRAM/峰值上是一个帕累托点（例如 DSCNN zero-overlap 约 63 KB vs TinyACL 约 131–150 KB）；TinyACL 是“在 128 KB 档内精度最高/推进了前沿”，不是严格支配所有点。图注和正文需改（当前图注见 [paper_assets/README_ASSETS.md](../paper_assets/README_ASSETS.md#L10)）。

---

## 4. 文档与数据一致性（必须修）

### 4.1 `phase1_stage_report.md` §2.4 的 E4 表与当前 CSV 不一致

`phase1_stage_report.md` §2.4（[phase1_stage_report.md](phase1_stage_report.md#L90-L94)）存在多处与当前 E4 原始数据不符的数字。例如：

- B50 MV2 Si-Blurry Q15：报告 `50.46/50.32`；当前 `b50_mv2` summary 是 `50.16/50.08`；
- B50 MV2 Q7：报告 `50.07/49.93`；当前是 `50.00/49.99`；
- zero-overlap DSCNN Q7：报告 `18.97 → 20.99`（+2.02）；当前 CIL W8 是 `15.17 → 21.16`（+5.99）。

报告 §4.4 与 [table3_e4_bitwidth_and_g4.tex](../paper_assets/tables/table3_e4_bitwidth_and_g4.tex) 用的是当前正确值，因此 §2.4 是自相矛盾的。建议完全由脚本从 CSV 重新生成，不再手抄。原始数据见：

- [b50_mv2 summary](../results/e4_v3_bitwidth_ablation/20261214_225959_b50_mv2_mobilenetv2_tiny/summary_mean_std.csv)
- [zero_overlap_dscnn summary](../results/e4_v3_bitwidth_ablation/20261214_230706_zero_overlap_dscnn_tiny_dscnn/summary_mean_std.csv)

### 4.2 Phase 0 的 E1 表把 4 类子集测试写成“CIFAR-10 全 10 类”

旧 E1 run 使用 [configs/e1_pretrain_cifar10.yaml](../configs/e1_pretrain_cifar10.yaml#L12) 默认 `base_classes: 4`，测试集只含 4 个 base 类，所以 `94.18% / 91.23%` 是“4 类精度”（[phase0_stage_report.md](phase0_stage_report.md#L45)）。全 10 类的正确结果是 `88.13 / 60.92`（[phase1_stage_report.md](phase1_stage_report.md#L50-L51)）。Phase 0 表中的“INT4 掉点 2.95 pp”因此不成立。这是一个需要尽快更正的 factual error。

### 4.3 论文骨架与实验矩阵明显过期

- [paper_skeleton.md](../paper_skeleton.md#L58) 仍写零重叠 `35.52% AIA / 24.76% Last`、O-FSCIL 的 `3.1×`；
- [experiment_matrix.md](../experiment_matrix.md#L30) 仍写 `2/4 格补测中`；
- 当前 README/phase1 已给出 2×2 全完成结果：`46.85/35.50`，相对 O-FSCIL 约 `1.7×`。

README/phase1 比它们新，导致同一仓库有多个“版本真源”。建议指定唯一真源，所有表由图脚本生成。

### 4.4 其他一致性问题

- **Makefile 与 README 不一致**：README 的复现命令用 `-DTINYACL_MAX_D=179`（[README.md](../README.md#L113)），但 [Makefile](../firmware/tinyacl_mcu/Makefile#L11) 默认 `-DTINYACL_MAX_D=192`。直接 `make` 得到的是 56.12/74.62 KB，不是汇报的 50.13/65.03 KB。
- **代码/结果入库状态**：`docs/board_h7a3_results.md` 与 `firmware/stm32h7a3_tinyacl/` 目前是 untracked；`results/` 和 `*.pt` 被 [.gitignore](../.gitignore) 忽略。建议把原始日志/关键 CSV 放入 release 或 Zenodo，并在 README 给出可访问链接。
- **E0 的“预注册门控 PASS”缺少自动判定结果**：YAML 中有阈值，但 [run_e0_kill_gate.py](../scripts/run_e0_kill_gate.py#L282-L309) 只输出汇总表，没有计算/落盘 Branch A/B/C 的裁决；Branch C 的 CORE50 远域实验也仍未补。作为论文卖点时，建议把判定逻辑与结果文件固化。
- **主表方法数不一致**：脚本说明写“12 methods”，但 raw CSV 中部分配置有 13 个方法（含两个 QA-Cond 变体）；论文表又只展示其中一部分。需要统一“主方法/消融/基线”的命名与列示规则。

---

## 5. 做得好的地方

- **E0 的自我证伪是加分项**：证据确实支持“在本预算/线性 RP 设定下，扩维 + 压缩二阶统计量不如原生维精确解”，团队据此换路线，而不是强行圆原故事。这种科研诚实度值得肯定。
- **E0 的 A1–A4 对照设计得比较扎实**：有精确 Gram、分块、低秩、超扩维，且做了 95% CI；A0/A1 的条件数对比有说服力。
- **C99 Host Gate 的实际结果可信**：独立重编两次都复现了 `8.05e-6`、`51,336/66,588 B`；`-std=c99 -Wall -Wextra -Werror -pedantic` 零警告；0 malloc 是静态 `.bss`，这点属实。
- **H7A3 首测数据有工程价值**：`batch_update(48)` 相对 `sample_update` 的 7.85× 加速是很好的系统洞见；DWT 计时和两次重复性也合理。但要把它正确命名为“head-only、合成特征、D=179/Q15Q7”的验证。
- **双模态 + 3 seeds + 原始 CSV**：KWS 的加入明显增强了故事，零重叠和天然类别顺序的结果确实有冲击力。
- **文档/图表组织水平高**：Fig 1–4、Table 1–3、图注、资产说明都很完整，已经接近可投稿的呈现标准；问题主要在证据链，不在排版。

---

## 6. 投稿定位与建议优先级

### 6.1 投稿定位

- **MLSys / ACM SenSys**：当前不建议直接投。所需补齐项包括：真实目标板（≤256 KB）、端到端延迟与能耗、真实 Flash 持久化、完整板端 E8、Deep SLDA 等强基线、更多数据/域。
- **DATE / DAC / ICCAD**：在修正内存统计方式、补齐 Flash/F412 与关键消融后，更现实，也更能突出“算法—数值—硬件协同”的贡献。
- **论文主叙事**：建议把“Less Is More / RP 证伪”降为设计动机与消融，而不是第一贡献。主叙事应是 **“Quantization-aware streaming second-order (LDA) learning on bare-metal MCUs”**，主对手是 Deep SLDA/O-FSCIL。E0 证明的是“本设定下线性 RP 扩维 + 压缩没有收益”，不要写成“证伪所有 RP 方法”。

### 6.2 建议优先级

1. **先修内存统计方式**：统一 `state + max(arena, workspace) + stack + HAL`；对 D=192 做 `.map` / 栈水位；重生成所有 peak 数字，撤回“严格 <128 KB”的表述。
2. **补硬件证据**：真正实现 Flash 持久化与读回；补 F412/INA219；把 E8 做成真实特征流 + 完整 10 任务 AIA/Last；把 Q15Q15 或 D=192 配置纳入固件验证（至少选一个）。
3. **补基线与消融**：Deep SLDA（必须）、OAS-only(cq=0)、TTE/O-FSCIL/LifeLearner 的 full 版本或明确 “head-only reimplementation” 标签；固定随机种子的类序变化，报告置信区间。
4. **清理文档**：以“一条命令从 results 生成全部表/图”为唯一事实来源；修 Phase 0 的 E1 4 类错误、§2.4 E4 表、F412 内存事实、Makefile、过期骨架；提交板级工程和日志。
5. **重新定位论文**：把 RP 证伪降为动机/消融；把 Deep SLDA 作为主基线；将“Wigner 项是否必要”用 OAS-only 消融说清楚。

---

## 7. 一句话总评

**工程与实验组织是强项，E0 的转向和 C99 引擎是实打实的亮点；但当前“<128 KB + 双扇区 Flash + MCU 全栈”的表述领先于证据。先把内存统计、Flash/F412、Deep SLDA 与 OAS-only 这四件事补实，这篇工作才有机会从优秀的阶段报告变成有竞争力的系统论文。**

---

## 附录：关键证据索引

| 论点 | 关键文件/位置 |
| :--- | :--- |
| 工作区与 Cholesky 大小 | [tinyacl_v3.h](../firmware/tinyacl_mcu/tinyacl_v3.h#L52-L58)、[run_e2_v3_main_table.py](../scripts/run_e2_v3_main_table.py#L202-L218) |
| Host Gate 复现 | [test_host_bitexact.c](../firmware/tinyacl_mcu/test_host_bitexact.c)、[Makefile](../firmware/tinyacl_mcu/Makefile#L11) |
| Flash/CRC 现状 | [tinyacl_v3.c](../firmware/tinyacl_mcu/tinyacl_v3.c#L414-L436)、[tinyacl_stm32_bench.c](../firmware/tinyacl_mcu/tinyacl_stm32_bench.c#L151-L176) |
| 板级结果 | [board_h7a3_results.md](board_h7a3_results.md#L21)、[STM32_INTEGRATION_GUIDE.md](../firmware/tinyacl_mcu/STM32_INTEGRATION_GUIDE.md#L28) |
| E8 合成 golden 向量 | [export_v3_golden.py](../scripts/export_v3_golden.py#L59-L96) |
| E4 报告表错误 | [phase1_stage_report.md](phase1_stage_report.md#L90-L94)、[b50_mv2 summary](../results/e4_v3_bitwidth_ablation/20261214_225959_b50_mv2_mobilenetv2_tiny/summary_mean_std.csv)、[zero_overlap summary](../results/e4_v3_bitwidth_ablation/20261214_230706_zero_overlap_dscnn_tiny_dscnn/summary_mean_std.csv) |
| Phase 0 E1 4 类问题 | [phase0_stage_report.md](phase0_stage_report.md#L45)、[e1_pretrain_cifar10.yaml](../configs/e1_pretrain_cifar10.yaml#L12)、[phase1_stage_report.md](phase1_stage_report.md#L50-L51) |
| 过期骨架/矩阵 | [paper_skeleton.md](../paper_skeleton.md#L58)、[experiment_matrix.md](../experiment_matrix.md#L30) |
| 基线实现 | [baselines.py](../src/tinyacl/algorithms/baselines.py#L168-L301) |
| QA-OAS / OAS-only 相关 | [run_e0c_adaptive_shrinkage.py](../scripts/run_e0c_adaptive_shrinkage.py#L392-L401)、[run_e2_v3_main_table.py](../scripts/run_e2_v3_main_table.py#L380-L390) |
| E0 判定逻辑 | [run_e0_kill_gate.py](../scripts/run_e0_kill_gate.py#L282-L309) |
| 前一轮评审 | [tiny-acl 评价.md](<../../literature/papers/tiny-acl 评价.md>) |
