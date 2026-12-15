# TinyACL v3.0 第二轮评审逐条回复（Author Response — Round 2）

> **回复日期**：2026-12-15  
> **针对报告**：[review_report_round2_20261215.md](review_report_round2_20261215.md)  
> **配套执行计划**：[rectification_plan_round2_20261215.md](rectification_plan_round2_20261215.md)  
> **总基调**：诚挚感谢第二轮评审人在实际重编 `Makefile`、逐行审计 `baselines.py`、逐项核验 `p1_1_oas_ablation_summary.csv` 全部 350 行以及精确核算 STM32F412ZG 1 MB Flash 扇区布局上付出的深度工作，也感谢评审人坦诚撤回第一轮关于 F412 CCM RAM 的误判并准确指出我们的数据手册号笔误（`DS11139` vs `DS11581`）。**本轮评审指出的 3 项 CRITICAL 与 5 项 MAJOR 问题经我们逐条对照源码与原始 CSV 复核后全部成立，我们完全接受，不作任何辩解，并已制定可立即落地的 Gate A–D + Phase P3 整改闭环计划。**

---

## 一、对 §13“需要作者确认的 6 个关键问题”的直接明确答复

### Q1：Host Gate `D=192` 的 golden 是否还在？为何当前仓库 `test_d192_q15` FAIL？
- **事实核实（完全接受）**：Phase P2 的 `2.06e-5`（`D=192 Q15/Q7`）与 `1.51e-5`（`D=192 Q15/Q15`）确实是在本地通过自动化测试脚本依次调用 `export_v3_golden.py` 覆写同一路径 `tinyacl_v3_golden.h` 跑出的；测试末尾脚本为同步 `stm32h7a3_tinyacl` 又将 `tinyacl_v3_golden.h` 覆写回了 `D=179 / Q7`，而 `Makefile` 未绑定分配置 golden、`test_host_bitexact.c` 亦缺少 `#if TINYACL_GOLDEN_D != TINYACL_MAX_D || TINYACL_GOLDEN_PROTO_BITS != TINYACL_PROTO_BITS` 编译期断言，导致当前仓库直接执行 `make test_d192_q15` 必然因 golden 不匹配而 `FAIL (1.238e-2)`。
- **立即修法（Gate A）**：拆分为 3 份独立 golden 头文件（`tinyacl_v3_golden_d179_q7.h`、`tinyacl_v3_golden_d192_q7.h`、`tinyacl_v3_golden_d192_q15.h`），通过 `-DTINYACL_GOLDEN_HEADER` 与 `Makefile` 显式绑定，并加上编译期 `#error` 硬断言；保证任何人在无 Python 环境下执行 `make test_all` 均可离线 100% 复现全部配置，并将 GCC + Clang 原始终端输出存档至 `docs/logs/host_gate_g4_all_raw.log`。

### Q2：Deep SLDA / FeCAM 主表内存是“打包理论值”还是代码实测值？如何修复公平性？
- **事实核实（完全接受）**：经逐行核对 [baselines.py](../src/tinyacl/algorithms/baselines.py#L333-L525)，评审人附录 B 的字节重算完全正确：当前 Python 实现中 `DeepSLDACL` 保存完整 `D×D` FP32 `sigma`（且持有 RAM `_W`），`FeCAMCL` 同时保存完整 `D×D` `shared_S` 与 `shared_prec`（Per-Class 版同时保存两套完整 `cls_S` 与 `cls_prec`，共 `25.7–29.6 MB`）。此前我们在 `sram_estimator.py` 中沿用 `estimate_welford_tinyacl_sram(..., "fp32", "fp32")` 的初衷是“给基线最宽松的工程优待（假设把它们按 TinyACL 同等技巧重构为打包下三角 + 无常驻逆矩阵 + Flash XIP W）”，**但未在主表显式标注这是“假设打包下三角重构后的理论下界”而非当前代码实际内存，且未提供 `FeCAM-Shared` 的 `Q15/Q7` 同预算版本**，确实构成严重口径不透明。
- **立即修法（Gate B）**：
  1. 在 `sram_estimator.py` 与论文主表中**严格以代码实际数据结构核算基线内存**（`Deep SLDA Original Dense FP32`: `195.5 / 273.5 KiB (OOM)`；`FeCAM-Shared Original Dense+Prec FP32`: `320.6 / 398.7 KiB (OOM)`；`FeCAM-PerClass`: `25.7–29.6 MB (100–115× OOM)`；`Deep SLDA Dense Q15/Q7`: `80.5 / 158.5 KiB`），并**增设对照行或脚注明确区分“原版完整矩阵实测内存”与“套用本文打包下三角+XIP 优化后的理论下界（134.0 / 212.1 KiB）”**，彻底杜绝混用 `2.6× / 3.9× / 60× / 240×`；
  2. 在 `baselines.py` 中新增 **`FeCAM-Shared (Q15/Q7)`**（以及 `Q7/Q7`）定点数版本并在本地 CUDA GPU 补跑视觉 + 音频全套 3 类序评测，实现真正意义上的同预算对标；
  3. 明确标注所有基线的 `W` 部署假设（Flash XIP vs RAM 常驻）。

### Q3：`E8-Full` 的定位是什么？
- **直接答复（完全接受降级与更名）**：`E8` 严格定位为 **C99 裸机片上数值与持久化一致性验证（Component / Head-Level Validation）**，**绝不**作为替代主表 50k/10k 3 类序的精度主结果，更不用其 `66.80%` AIA 与主表 `64.56%` 比较。
- **立即修法（Gate D）**：全仓将 `E8-Full` 更名为 **`E8-Val (Real-Feature 10-Task Head Validation: 2k/1k, seed-42 order, MV2)`**；同时在所有文档中把“掉电自动回滚”精确限定为**“原子提交协议设计 + Host 严格 NOR Flash 撕裂写注入验证 PASS + H7A3 跨硬件复位非易失恢复（`Gen 12→36`）PASS；物理写中途拉拔断电尚未在硅片实测”**。

### Q4：“12/12 全胜”是否彻底退役？
- **直接答复（完全接受，彻底退役）**：**彻底删除全仓所有“12/12 全胜”“全第一”的旧叙事！** P1 原始数据明确表明：
  - **显著领先区间**：音频 KWS 全 4 组（超 FP32 Deep SLDA `+2.51 ~ +4.15 pp`、超 FeCAM-Shared `+4.43 ~ +8.51 pp`、且反超非受限 `FeCAM-PerClass OOM`）、视觉零重叠 C10→C100 `Tiny-DSCNN`（超 FP32 Deep SLDA `+2.60 pp`、超 FeCAM-Shared `+5.64 pp`、超 O-FSCIL† `+16.01 pp`）、标准 `B50-Inc50` 相对 O-FSCIL†（`+5.70 ~ +6.04 pp`）与 Deep SLDA（`+0.44 ~ +1.01 pp`）；
  - **持平 / 略劣区间（如实陈述）**：同域 `50%-Overlap MV2` CIL 上 `FeCAM-Shared FP32`（`64.81 / 50.76`）略高于 `TinyACL Q15/Q15`（`64.56 / 50.74`），`Deep SLDA Q15/Q7` 的 AIA（`64.57`）略高于 `64.56`，且在 `aia_std ≈ 4.3 pp` 下属统计不可区分；标准 `B50-Inc50 MV2` 上与 `FeCAM-Shared` 的 AIA 仅差 `0.01–0.07 pp`（Last 高 `0.34–0.38 pp`），不称“显著领先 FeCAM”；同域 `50%-Overlap DSCNN` 上 `TinyACL Q15/Q7`（`50.60`）高于 `FeCAM-Shared`（`49.98`, `+0.62 pp`）而与 `Deep SLDA Plastic`（`50.61`）持平。核心优势在于**更低真实 SRAM 占用 + 低位宽零 Cholesky 失败确定性**。

### Q5：STM32F412ZG 的 1 MB Flash 与 `D=192 / Q15Q15 / E8` 冲突如何解决？
- **事实核实（极其宝贵的提前排雷，完全接受）**：经核对 STM32F412ZG（**DS11139 / RM0402**）Flash 扇区结构（`4×16 KB + 1×64 KB + 7×128 KB = 1024 KB`）与实际 slot 字节数：
  - `D=179 Q15/Q7` slot = `122,976 B (120.1 KB) < 128 KB` → 可装入**单 128 KB 扇区/槽**（Sector 10/11 共 256 KB，余 768 KB 给固件）；
  - `D=192 Q15/Q7` slot = `134,304 B (131.2 KB) > 128 KB` 与 `D=192 Q15/Q15` slot = `153,504 B (149.9 KB) > 128 KB` → **单 128 KB 扇区绝对放不下**，必须每槽 **2×128 KB = 256 KB**（Sectors 8–9 与 10–11 共 512 KB），此时剩余 Bank 空间仅 **512 KB**，与 `539 KB` 内嵌 E8 `.rodata` 物理互斥！
- **修正后的 P2 补测 + P3 落地架构（Gate D & Phase P3）**：
  1. **立刻在手头现有的 NUCLEO-H7A3ZI-Q（2 MB Flash, 192 KB Bank-2 槽位天然容纳 `153.5 KB`！）上补测 `D=192 Q15/Q7` 与 `D=192 Q15/Q15` 硅片烧录日志**，真正补全 `R-P2-3` 的三配置真机 DoD；
  2. **F412ZG（1 MB Flash）彻底弃用 539 KB 内嵌 `.rodata` 方案，改为 PC 经 VCP UART 流式灌入真实特征（`0 B` 特征占 Flash！）**：
     - `D=179 Q15/Q7`：Sector 10 / 11（各 128 KB，共 256 KB），余 **768 KB** 放固件 + INT8 CNN 骨干（`Tiny-DSCNN` 80 KB / `MV2-Tiny` 258 KB）；
     - `D=192 Q15/Q7` 与 `D=192 Q15/Q15`：Sectors 8–9 / 10–11（各 256 KB，共 512 KB），余 **512 KB** 仍充裕容纳固件（~40 KB）+ `Tiny-DSCNN` INT8 骨干（80 KB）！且流式灌入后还可直接在 F412ZG 上验证更大规模特征流，一举两得；
  3. 同步说明 F412 Flash 编程粒度：依据 `RM0402`，STM32F412 在 2.7–3.6 V 下支持 32-bit（4 字节）`FLASH_TYPEPROGRAM_WORD` 编程，天然兼容我们的 16 字节对齐流式写入块（4 次 32-bit word 写入）。

### Q6：文档版本冲突、MCU 系统基线回归、`QA-Cond` 与 CORe50 如何处理？
- **统一文档真源（Gate D）**：
  - 将历史阶段报告 [phase0_stage_report.md](phase0_stage_report.md) 与 [phase1_stage_report.md](phase1_stage_report.md) 在顶部显著加注 **`[HISTORICAL SNAPSHOT — SUPERSEDED BY docs/phase2_stage_report.md & results_summary/]`**，并修正其内部冲突；
  - 将 [README.md](../README.md)、[phase2_stage_report.md](phase2_stage_report.md)、[paper_skeleton.md](../paper_skeleton.md)、[experiment_matrix.md](../experiment_matrix.md)、[rectification_plan_20261215.md](rectification_plan_20261215.md) 全部同步至唯一现行版本，彻底消除 `46.85/35.50` vs `49.24/36.75`、`memory.py`、旧 H7A3 地址 `0x081C0000/0x081E0000`、`DS11581`、`MCUNetV2-M4` 等所有残留不一致；
- **补齐缺失基线（Gate B）**：在本地 CUDA GPU 上用完全相同的 P1 3 类序协议补跑 **`Light-EWC`、`Light-LwF`、`LifeLearner-Lite (64 KB)`、`TTE-SparseCL (25%)`、`QA-Cond` 与 `FeCAM-Shared (Q15/Q7)`**，将 MCU 系统基线与 `QA-Cond` 正式纳入主表/附录统一 CSV，并将 `p1_2_kws_slda_fecam_summary.csv` 中旧 bug 行 `Raw_Ridge_M=D_Q15 (42.93/40.80)` 显式标注为 `Raw_Ridge_LegacyBug_Deprecated` 并由 `p1_3` Clean 版本替代；
- **远域 CORe50 Branch C**：诚实保持“尚未评估（not evaluated）”，不在论文中宣称已通过全套 Branch C，仅报告基于 CIFAR-100 联合微调上界的 Branch C 检查与 Branch B 自动裁决。

---

## 二、逐项问题验收与处理对照表（覆盖 §3–§11 全部条目）

| 评审编号 | 核心问题 | 核实判断 | 具体整改动作与归属 Gate |
| :--- | :--- | :---: | :--- |
| **CRITICAL-1** (§3) | `tinyacl_v3_golden.h` 被覆写为 `D=179/Q7`，`test_d192_q15` 当前实测 FAIL | ✅ **完全接受** | **Gate A**：拆分 3 份独立 golden + Makefile 绑定 + `#error` 编译期断言 + 重跑 GCC/Clang 全部配置并留存原始日志 |
| **CRITICAL-2** (§4) | `Deep SLDA` / `FeCAM` 主表内存为假设打包理论值，与 `baselines.py` 完整矩阵/常驻逆矩阵不符；缺 `FeCAM Q15` | ✅ **完全接受** | **Gate B**：`sram_estimator.py` 拆分为“代码实际内存”与“打包理论下界”两口径；重算全部倍数；实现并评测 `FeCAM-Shared Q15/Q7` |
| **CRITICAL-3** (§5) | `OAS-only` Q10 为 `42/72` 非 `72/72`；全集为 `0/1,320` 非 `0/72`；Table 3 视觉为 60 tasks 非 30；`c_q=4` 亦安全；Q15 Naive 50.76 > QA 50.68；`Fixed_SLDA_1e-4` 命名冲突 | ✅ **完全接受** | **Gate C**：全面修正 Table 3 / Fig.4 / README / 报告措辞与数学口径；改名为 `Fixed-Shrinkage SLDA (1e-4, online cov)`；正文如实交代 Q15 代价 `0.01–0.20 pp` 与 Q10 track-dependent 边界 |
| **MAJOR-1** (§6) | 旧“12/12 全胜”与 P1 冲突；标准 B50 对 FeCAM 仅 +0.01/+0.34；MCU 系统基线（LifeLearner/TTE/EWC/LwF）从新表消失 | ✅ **完全接受** | **Gate B + D**：彻底删除“12/12”；主表/附录补齐 MCU 系统基线与 `QA-Cond`；区分统计持平与显著领先场景 |
| **MAJOR-2** (§7) | P2“100%”与 D=192/Q15Q15 未上板及 Host 不可复现冲突；`E8-Full` 实为 2k/1k 单类序 head-level；掉电回滚仅 Host 仿真 | ✅ **完全接受** | **Gate A + D**：立即降级 P2 进度表述；在 H7A3 上补烧 `D=192 Q15/Q7` 与 `D=192 Q15/Q15`；更名为 `E8-Val`；严格限定掉电回滚证据边界 |
| **MAJOR-3** (§8) | F412 1 MB Flash 下 `D=192` slot (>128 KB) 需 2 扇区/槽（共 512 KB），与 539 KB E8 `.rodata` 互斥 | ✅ **完全接受** | **Gate D + P3**：修订 F412 P3 架构，改用 VCP UART 流式特征灌入（0 B Flash 特征占用），明确 `D=179`（1×128 KB/槽）与 `D=192`（2×128 KB/槽）布局 |
| **MAJOR-4** (§9) | 多份文档存在新旧数字、旧文件名 `memory.py`、旧 H7A3 地址、`DS11581`、`MCUNetV2-M4`、E1 符号、E0 旧 peak、旧 Raw Ridge 冲突 | ✅ **完全接受** | **Gate D**：历史报告标 `SUPERSEDED`；全仓同步至统一 SSOT；修复全部 8 处细节不一致（含 `DS11139`） |
| **MAJOR-5** (§10) | 主表缺 `mean ± std`；加粗规则不明确；3 个随机类序（deterministic features）易被误读为 3×3 训练 seed | ✅ **完全接受** | **Gate B**：Tables 1/2/4 全部增加 `± std`（保留完整表于附录/Markdown），明示“按 `<256 KB` 量化法 Last Acc 加粗”及“3 random class orderings on deterministic INT8 features” |
| **§2.1 勘误** | 第一轮 F412 CCM 批评撤回；但应修正 F412 手册号 `DS11581 → DS11139` | ✅ **完全接受** | **Gate D**：全仓 `DS11581` 替换为 `DS11139`（RM0402 保留）；撤除残留 `MCUNetV2-M4` 写法 |

---

## 三、对投稿节奏的务实共识

我们完全认同评审人在 §14 末尾的判断：**当前阶段“P3 完成 ≠ 论文就绪”，必须先把 Gate A–D（代码—数据—表格—文字 100% 离线可复现且口径完全自洽）彻底打穿，再结合 Phase P3（F412ZG 端到端骨干 + INA219 能耗）冲刺 IEEE DATE / DAC / ICCAD，并视完整多域/端到端证据进一步评估 MLSys / ACM SenSys。**
