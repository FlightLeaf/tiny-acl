# TinyACL v3.0 第二轮独立评审报告（P0–P2 实证复核）

> **评审日期**：2026-12-15  
> **评审对象**：当前 `tiny-acl` 工作区（`docs/`、顶层文档、`results_summary/`、`results/`、`scripts/`、`src/`、`firmware/`、`paper_assets/`）  
> **关联文档**：[第一轮评审](review_report_20261215.md)、[逐条回复](review_response_20261215.md)、[整改方案](rectification_plan_20261215.md)、[Phase P0–P2 报告](phase2_stage_report.md)  
> **评审性质**：第二轮独立复核（文档/代码审读 + 原始 CSV/JSON 检查 + C99 Host Gate 重编复现；未重跑 GPU 训练，未重跑 STM32 板级）  
> **总体判断**：**工程推进真实且幅度很大；但当前证据链仍有若干关键不自洽，尚不足以支撑论文的“已完全闭环”表述。** 本轮发现的最严重问题不是算法本身，而是**证据/口径/可复现性**：Host Gate 的 5 套配置在当前离线仓库无法全部复现；Deep SLDA/FeCAM 的主表内存不是当前实现的真实内存；OAS 消融的汇总口径放大了 Q10/Q15 结论；“12/12 全胜”“P2 100%”“E8-Full”的表述超出了当前证据范围。

---

## 0. 结论摘要

### 0.1 评审结论

| 维度 | 评价 | 说明 |
| :--- | :---: | :--- |
| 工程推进与实验组织 | **A−** | P0/P1/P2 有大量真实产物：统一了 TinyACL 的 C99 内存核算、补了 OAS-only/Deep SLDA/FeCAM/多类序/标准 B50、实现了真实 Flash/XIP 与 H7A3 E8 特征流 |
| 证据可复现性 | **C+** | 当前 Host Gate 的 D=192 数值测试依赖已被覆盖的 golden 头文件；`test_d192_q15` 实测 FAIL；P1 原始数据可读，但论文表未带误差、部分汇总口径与原始表不一致 |
| 数据/口径准确性 | **B−** | TinyACL 自身内存与 P1 原始 CSV 基本一致；但 Deep SLDA/FeCAM 的内存模型与实现不符；OAS 消融的 Q10/Q15/任务数汇总有误；“12/12”与 FeCAM/Deep SLDA 结果冲突 |
| 方法/基线公平性 | **B−** | Deep SLDA/FeCAM 仅以 FP32 共享协方差形式进入主表，且内存按“打包理论值”计算；FeCAM 没有 Q15/均摊内存版本；EWC/LifeLearner/TTE 等 MCU 系统基线从新主表消失；统计上只有 3 个类序、主表未报 std/CI |
| 论文就绪度（MLSys/SenSys） | **C+ / Major Revision** | 不建议现在投稿；P3 的 F412 端到端/能耗、基线真实内存、统计显著性和文档统一都还没有完成 |
| 论文就绪度（DATE/DAC/ICCAD） | **B−** | 修复本报告第 3–8 节的关键问题、完成 P3 后有机会；但“Less Is More/12/12”旧叙事必须彻底退役 |

### 0.2 本轮最关键的 6 个问题

1. **Host Gate 的 5 套配置在当前离线仓库不能全部复现**：当前 `tinyacl_v3_golden.h` 是 `D=179 / Q7`；`test_d192` 实际 active D=179；`test_d192_q15` 实测 **FAIL**（`max_rel=1.238e-2`），而报告/README 声称 D=192/Q15Q15 通过 `1.51e-5`。详见 §3。
2. **Deep SLDA/FeCAM 主表内存不是实现内存**：代码存的是完整 D×D FP32 矩阵（DeepSLDA 还有 full `_W`，FeCAM Shared 还存 inverse，PerClass 存两套 per-class 矩阵）；主表把二者映射成 TinyACL 的“打包下三角 + 无 inverse”模型。按当前代码，D=179 的 DeepSLDA FP32 约 195.5 KiB（峰值约 273.5 KiB）、FeCAM Shared FP32 约 320.6 KiB（峰值约 398.7 KiB），都超过 256 KiB；表中写的 134.0/212.1 并非真实值。详见 §4。
3. **OAS-only 的“Q10/Q7 72/72 全崩、0/72 全位宽安全”汇总不准确**：原始表显示 OAS-only 在 Q10 是 **42/72**（不是 72/72；MV2 50%-Overlap Q10 是 0/30），Q7 才是 72/72；QA-OAS 全位宽全任务是 **0/1,320**，0/72 只是 Q7 子集。Table 3 还写“Vision 30 tasks”，实际是两条视觉轨道共 60 tasks；Q15 上 Naive 50.76 > QA-OAS 50.68，“最高 Q15”不成立；固定收缩的 `Fixed_SLDA_1e-4` 与主表的 Fixed-Covariance DeepSLDA 不是同一方法却用了同一名称。详见 §5。
4. **“12/12 全胜”与新的 P1 结果冲突**：P1 的 50%-Overlap MV2 CIL 中，FeCAM Shared FP32 为 64.81/50.76，TinyACL Q15Q15 为 64.56/50.74；DeepSLDA Q15Q7 的 AIA 为 64.57，也略高于 64.56。[phase1_stage_report.md](phase1_stage_report.md#L26) 仍写“12 组全部第一”，而更当前的 [phase2_stage_report.md](phase2_stage_report.md#L67) 已承认“精度基本持平”；两份文档必须统一，当前 P1 原始表支持 Phase 2 的“ties”结论。详见 §6。
5. **P2 的“100%”与 E8-Full 的范围需要降级**：P2 的 H7A3 真机只覆盖 D=179/Q15Q7；D=192/Q15Q15 没有在 STM32 上跑，缺少的 Host golden 还导致当前 Q15Q15 测试失败。`E8-Full` 实际是 2,000 训 / 1,000 测、单个类序（seed 42）、MV2-only、PC 提特征的 head-level 验证，不是 50k/10k 的 3 类序主结果，也不是端到端骨干。详见 §7。
6. **F412 的 P3 计划受 1 MB Flash 约束**：H7A3 的 192 KB slot 能容纳 D=192；F412 的 128 KB Flash sector 放不下 D=192 的 state+W（Q15Q7 约 134.3 KB，Q15Q15 约 153.5 KB），要 2 个 sector/slot；H7A3 当前 768 KB 文本已包含 539 KB E8 特征，若保留该文本 + 2×128 KB slot 则 D=179/Q15Q7 尚可，D=192 需 4 个 slot，1 MB Flash 放不下。Phase 2 报告建议的“单 128 KB Sector 10/11”只能覆盖 D=179/Q15Q7。详见 §8。

### 0.3 本轮确认的改进（应公平记录）

- TinyACL 的 C99 `state + workspace` 与统一峰值口径已经对齐：D=179/Q15Q7、D=192/Q15Q7、D=192/Q15Q15 的 `sizeof` 分别复现为 `51,336 + 66,588`、`57,472 + 76,416`、`76,672 + 76,416` B；`D=179` Host Gate 以 GCC 重编通过，`max_rel=8.05e-6`。
- H7A3 的 Flash 已从“内存态 CRC 模拟”升级为真实 Bank-2 Flash 擦写/读回/XIP：日志有 2 轮、Gen 13→36、A/B 交替、CRC、MPU Non-Cacheable、栈水位；代码与日志在流程上自洽（本轮未重烧板子）。
- P1 的 OAS-only、Deep SLDA、FeCAM、真实多类序、标准 B50-Inc50、Raw Ridge 归因都有真实 CSV/日志/代码链路；P1 原始结果本身并未被本轮否定，问题集中在**汇总口径、内存模型和表述**。
- Raw Ridge 的音频崩盘根因（旧 `LowRankQRLS` 对 C 全局 Q7 缩放 + 740 次 mini-batch 重定量导致下溢）是真实有价值的发现，clean Q15/Q7 后结果与 Table 2 一致。
- E1 最终 checkpoint 同口径复验是真实修复：旧 4 类子集的 94.18%/2.95 pp 错误已在 Phase 0 加勘误，全 10 类为 88.13%/60.92%。
- 第一轮关于 F412 “192 KB SRAM + 64 KB CCM”的判断是**错误**的；本项目在答复中引用芯片资料纠正为 **256 KB 连续 SRAM1、无 CCM**，本轮接受并撤回该条。见 §2。

---

## 1. 评审范围、方法与限制

本轮阅读了：

- `docs/` 下全部文档：`review_report_20261215.md`、`review_response_20261215.md`、`rectification_plan_20261215.md`、`phase0_stage_report.md`、`phase1_stage_report.md`、`phase2_stage_report.md`、`board_h7a3_results.md`、`phase0_e0_guide.md`、`logs/h7a3*_raw_20261215.log`；
- 顶层 `README.md`、`paper_skeleton.md`、`experiment_matrix.md`、`paper_assets/README_ASSETS.md`、`paper_assets/tables/`；
- `results_summary/*` 与 `results/p1_rectification_20261215_191339/*` 的原始 CSV/JSON/log；
- `scripts/run_p1_rectification.py`、`run_p1_cloud.sh`、`export_e8_real_stream.py`、`export_v3_golden.py`、`generate_paper_assets.py`；
- `src/tinyacl/utils/sram_estimator.py`、`src/tinyacl/algorithms/baselines.py`、`firmware/tinyacl_mcu/*`、`firmware/stm32h7a3_tinyacl/Core/*`。

本轮实际重编复现了 C99 Host Gate：

- GCC 16.2.0（MinGW），`-std=c99 -O3 -Wall -Wextra -Werror -pedantic`；分别编译 `test_d179`、`test_d192`、`test_d192_q15`。
- 结果见 §3 与附录 A。

**限制**：本机没有 PyTorch/CUDA，未重跑 P1；没有 H7A3 板，未重烧/重测 P2；H7A3 与 P1 的结果依赖仓库中已归档的 CSV/log。因此本报告区分“**数据内部一致**”与“**实验已被独立复现**”：P1 的数据链路看起来真实，H7A3 日志与代码流程自洽，但本报告不能替代独立重烧/重跑。

---

## 2. 第一轮评审勘误与已确认整改

### 2.1 F412 硬件事实（撤回第一轮意见）

第一轮报告曾写“F412 的 256 KB SRAM 是 192 KB + 64 KB CCM，非单一连续 SRAM1”。本轮确认**该判断错误**：

- STM32F412ZG 的 256 KB 是 **SRAM1 单 bank，地址 0x20000000–0x2003FFFF，无 CCM**；F429/F439 才是 192 KB + 64 KB CCM，F407 是 128 KB + 64 KB CCM。
- 这与项目在 [review_response_20261215.md](review_response_20261215.md#L56-L58) 中的说明一致；NuttX/PX4 的 F412 支持提交也明确写有 `STM32F412 family has 256KiB of System SRAM in one bank and no CCM`、`SRAM1_END 0x20040000`。因此第一轮的 §3.2(7) 中“F412 非连续”的批评**撤回**。
- 仍需更正的**引用编号**：F412 数据手册编号是 **DS11139**，**DS11581** 对应 STM32F413xG/H。但当前 `README.md#L14`、`README.md#L104`、`phase1_stage_report.md#L11`、`paper_skeleton.md#L44`、`experiment_matrix.md#L19` 仍写 `DS11581/RM0402`；请把 F412 的数据手册号改为 DS11139（RM0402 正确）。
- “MCUNetV2-M4”不是正式型号；`phase0_stage_report.md#L155` 仍在使用该写法，虽然 F412 确是 MCUNetV2 的评测平台之一（该文同时使用 STM32F746、STM32H743），建议改成“STM32F412ZG（MCUNetV2 评测平台之一）”。

> 本轮对 F412 的 256 KB 连续 SRAM1、1 MB Flash、可承载 `state + workspace + stack/HAL ≤ 256 KB` 的结论**认可**。F412 的真正问题不是 SRAM，而是 **1 MB Flash 与 E8 特征/双区 slot 的容量冲突**（见 §8）。

### 2.2 已确认的 P0/P1/P2 进展

- **P0 内存口径**：`src/tinyacl/utils/sram_estimator.py` 的 `estimate_welford_tinyacl_sram` 与 C99 精确对齐；TinyACL 三个配置的 state/workspace 与 Host 实测一致；撤回“严格 <128 KB”是正确方向。
- **P1 关键实验**：`p1_1_oas_ablation_summary.csv`、`p1_2_vision_multiorder_summary.csv`、`p1_2_kws_slda_fecam_summary.csv`、`p1_2_vision_std_b50inc50_summary.csv`、`p1_3_kws_ridge_diag_summary.csv` 均为真实结构化数据；P1 日志显示 AutoDL T4 运行。`run_p1_rectification.py` 实现了 DeepSLDA/FeCAM/OAS-only/多类序/标准 B50；`Raw Ridge` 的旧实现问题有明确根因和修复。
- **P2 真实 Flash**：`tinyacl_flash_h7.c` 使用 Bank 2 的 24×8 KB=192 KB slot，H7A3 日志有真实的 A/B erase/program/readback/CRC、MPU、栈水位、E8 特征流；`tinyacl_flash_sim.c` 也实现了严格 NOR 语义（不能 0→1、掉电回滚）。
- **E8-Full**：`tinyacl_e8_real_data.h` 的 2,000/1,000 真实 MV2 C100 B50 特征流 + H7A3 2 轮日志，C99 与 PyTorch 的逐任务精度/alpha 对照是真实、可追溯的；**但其范围是子集/单类序/head-level，见 §7**。
- **E1 复验**：`e1_verified_final_ckpt.json` 的 4 个视觉 checkpoint 为最终权重评估；旧 Phase 0 的 4 类 94.18% 问题已加勘误。
- **文档/日志入库**：H7A3 原始日志、`results_summary/`、P1 raw 已提交，显著优于第一轮。

---

## 3. CRITICAL-1：Host Gate 的“5 套配置”不能从当前仓库复现

### 3.1 当前仓库事实

当前 [firmware/tinyacl_mcu/tinyacl_v3_golden.h](../firmware/tinyacl_mcu/tinyacl_v3_golden.h#L7-L9) 为：

```c
#define TINYACL_GOLDEN_D          (179u)
#define TINYACL_GOLDEN_K          (100u)
#define TINYACL_GOLDEN_PROTO_BITS (7u)
```

`test_host_bitexact.c` 的 `D` 直接取 `TINYACL_GOLDEN_D`（[test_host_bitexact.c](../firmware/tinyacl_mcu/test_host_bitexact.c#L28-L44)），`Makefile` 的三个目标都使用同一个 `tinyacl_v3_golden.h`（[Makefile](../firmware/tinyacl_mcu/Makefile#L5-L22)）。因此：

- `test_d179`：MAX_D=179，PROTO=7，active D=179；有效。
- `test_d192`：MAX_D=192，PROTO=7，但 active **D=179**；数值误差仍是 D=179 的 `8.052569e-6`，并不是 D=192 的数值测试。
- `test_d192_q15`：MAX_D=192，PROTO=15，但 active D=179、golden 为 Q7；这是**不匹配的测试**，实测：

| 目标 | 当前 active D / golden proto | 结果 |
| :--- | :---: | :--- |
| `test_d179` | 179 / Q7 | PASS，`max_rel=8.052569e-6`，state/ws `51,336 / 66,588` |
| `test_d192` | 179 / Q7（MAX_D=192） | PASS，`max_rel=8.052569e-6`，state/ws `57,472 / 76,416`；**不是 D=192 numerical** |
| `test_d192_q15` | 179 / Q7（PROTO_BITS=15） | **FAIL**，`max_rel=1.238328e-2`，`top1=32/32`，state/ws `76,672 / 76,416` |

`test_d192_q15` 的失败不是 Q15 数值路径的必然问题，而是 **golden 原型精度/维度不匹配**（`TINYACL_GOLDEN_PROTO_BITS=7` 对 `TINYACL_PROTO_BITS=15`）。当前 `test_host_bitexact.c` 没有 `TINYACL_GOLDEN_PROTO_BITS != TINYACL_PROTO_BITS` 的编译期/运行期断言，所以这个无效测试会静默跑到 Gate：`top1=32/32` 但 `max_rel` 远超阈值，最终 `FAIL`。

### 3.2 与报告的冲突

- [phase2_stage_report.md](phase2_stage_report.md#L15) 与 [README.md](../README.md#L12) 声称“5 套 Host Gate G4/G7a 全过”，包括 D=192 Q15Q7 (`2.06e-5`) 与 D=192 Q15Q15 (`1.51e-5`)；[phase2_stage_report.md](phase2_stage_report.md#L89-L92) 的 Host Gate 表列了 `2.06e-5` / `1.51e-5`。
- 但当前仓库没有能复现这两个数值的 D=192 golden 头文件；`test_d192_q15` 当前直接 FAIL，`test_d192` 输出的 `max_rel` 也不是 `2.06e-5`。
- 这可能是团队在 Host Gate 时生成过 D=192/Q15Q15（或 D=192/Q7）golden，随后为了 H7A3 板级烧录把 `tinyacl_v3_golden.h` 覆盖成 D=179/Q7，且这些 golden 没有被提交；但无论原因如何，**当前仓库的“5 套配置 PASS”不可复现**。这不是“造假”指控，而是一个直接的证据完整性问题。

### 3.3 最小修法

1. 用 `export_v3_golden.py --feat-dim 192 --proto-bits 7/15` 生成独立的 golden 头文件（或由 Makefile 生成），不要覆盖 D=179 的头文件；把生成命令和产物纳入仓库或 release 资产。
2. 每个 Makefile target 显式依赖对应 golden；在 `test_host_bitexact.c` 加：
   ```c
   #if TINYACL_GOLDEN_PROTO_BITS != TINYACL_PROTO_BITS
   #error "golden prototype precision mismatches TINYACL_PROTO_BITS"
   #endif
   ```
3. 重新跑 GCC/Clang 的 D=179 Q7、D=192 Q7、D=192 Q15Q15（以及 NO_W_RAM 变体）；在 Host Gate 表中记录 `active D`、`golden proto`、`max_rel`、`state/ws`，不再用“MAX_D=192”冒充 active D=192。
4. 在修完之前，[phase2_stage_report.md](phase2_stage_report.md#L15)、[README.md](../README.md#L12) 的“5 套全过”应降级为“当前仓库仅 D=179/Q7 可复现；D=192 数值测试待补 golden”。

> **这一条是当前最有“直接可证伪”性质的问题**：不需要 GPU、不需要板子，只要在当前目录跑一次就能看到 `test_d192_q15` FAIL。它必须最先修。

---

## 4. CRITICAL-2：Deep SLDA / FeCAM 的内存表不是当前实现的内存

### 4.1 事实

主表（[table1_vision_2x2.tex](../paper_assets/tables/table1_vision_2x2.tex#L15-L20)、[table2_audio_kws.tex](../paper_assets/tables/table2_audio_kws.tex#L15-L20)、[table4_std_b50inc50.tex](../paper_assets/tables/table4_std_b50inc50.tex#L15-L20)、[tables_auto.md](../paper_assets/tables/tables_auto.md#L12-L18)）给出的内存，由 [sram_estimator.py](../src/tinyacl/utils/sram_estimator.py#L275-L290) 生成：DeepSLDA、FeCAM Shared 都调用 `estimate_welford_tinyacl_sram(..., "fp32", "fp32")`，即按 **TinyACL 的打包下三角 FP32 协方差 + FP32 原型** 计算；DeepSLDA Q15/Q7 也按 TinyACL 的 Q15 打包 + Q7 原型计算。

但当前实现在 [baselines.py](../src/tinyacl/algorithms/baselines.py) 中：

- `DeepSLDACL` 的 `sigma` 是 **完整 D×D FP32**（`#L335`）、`mu_k` 是 FP32（`#L333`）、`_W` 是 FP32（`#L340`、`#L417`）；没有打包下三角。
- `FeCAMCL` 的 `shared_S` 是**完整 D×D FP32**（`#L455`），`shared_prec` 是另一套完整 D×D FP32 inverse（`#L459`、`#L524`）；per-class 版 `cls_S`/`cls_prec` 每个类各存完整 D×D FP32（`#L457-L458`、`#L520`）。

也就是说，主表的“State/Peak”是**一种尚未在代码中实现的存储优化模型**，不是当前 baseline 的实际内存。这会影响三件事：

1. “Deep SLDA/FeCAM 的 FP32 版本是 MCU-feasible（<256 KB）”的结论；
2. “TinyACL 节省 2.6× state / FeCAM 60× larger / PerClass 29× OOM”等数字；
3. 主表/图 3 的 accuracy–SRAM Pareto 位置。

### 4.2 按当前代码重算的 D=179 / K=100 内存

假设把 `W` 放在 Flash（与 TinyACL 一样不占 SRAM；实际 `DeepSLDACL` 当前 `_W` 是 RAM 属性，若算 RAM 会更大），并保留当前实现的完整矩阵/ inverse：

| 方法 | 主表 State / Peak（KiB） | 按当前代码 State / Peak（KiB） | 差异说明 |
| :--- | :---: | :---: | :--- |
| Deep SLDA (Plastic, FP32) | 134.0 / 212.1 | **195.5 / 273.5** | `sigma` full 128 KB + `mu` 71.6 KB + counts；Peak 加 `max(64, 65.03)` + 13 KB |
| Deep SLDA (Plastic, Q15/Q7) | 50.1 / 128.2 | **80.5 / 158.5** | `sigma` full Q15 64.1 KB + Q7 mu 17.9 KB |
| Deep SLDA (Plastic, Q7/Q7) | 34.4 / 112.4 | **49.2 / 127.2** | `sigma` full Q7 32.0 KB + Q7 mu 17.9 KB |
| FeCAM (Shared, FP32) | 134.0 / 212.1 | **320.6 / 398.7** | `shared_S` 128.2 + `shared_prec` 128.2 + `mu` 71.6 + counts |
| FeCAM (Per-Class, OOM) | 6.4 MB | **25.7 MB** | 当前代码每个类存完整 `cls_S` 与 `cls_prec` 两套 FP32，100 类 |
| TinyACL v3.0 (Q15/Q7) | 50.1 / 128.2 | **50.13 / 128.16**（C99 实测） | 一致 |

D=192 的情况只会更大（例如 DeepSLDA FP32 约 219.4 KiB state / 307.0 KiB peak；FeCAM Shared 约 363.4 KiB state / >400 KiB peak；FeCAM PerClass 约 29.6 MB）。因此：

- **Deep SLDA FP32 和 FeCAM Shared FP32 在当前实现下都超过 256 KB SRAM**；表中把它们标在 212–236 KB，实际不在同一可行域。
- **Deep SLDA Q15/Q7 的当前实现**也在 158.5–178.7 KiB 峰值，而不是表中与 TinyACL 相同的 128.2–143.8 KiB；TinyACL 的内存优势是真实的，但主表把它抹平了。
- **FeCAM PerClass 的“6.4–7.4 MB / ~29× OOM”是按一个打包协方差估的**；当前代码实际约 25.7–29.6 MB，约 **100–115× OOM**。Table 2 caption 的“60× larger”也是按 2.6 MB 估的，当前 KWS 实际约 10.35 MB（约 240×）。
- “TinyACL 相对 FP32 Deep SLDA 节省 2.6× state”中，2.6 用的是“134.0 / 50.1”；按当前实现是 **195.5 / 50.1 ≈ 3.9×**；相对 DeepSLDA Q15Q7 则是 **80.5 / 50.1 ≈ 1.6×**。这些数字需要统一，不能用“2.6×”同时描述不同基线。

### 4.3 这不是“精度数据错了”，而是“公平性/可行性模型错了”

- P1 的 DeepSLDA/FeCAM **准确率**（例如 50%-Overlap MV2 CIL 的 FeCAM 64.81/50.76、DeepSLDA Q15Q7 64.57/50.49）来自真实 Python 实现，本身可以作为精度对照。
- 但论文若用这些表来声称“在 <256 KB 内击败 FP32 DeepSLDA/FeCAM”或“Pareto domination”，则需要：
  1. **实现**打包下三角存储、去掉常驻 inverse（或用一次性求解后不保留 `shared_prec`）的基线版本，并重新测内存；或
  2. 保留当前完整矩阵实现，但将 FP32 baselines 明确标为 **unconstrained reference / OOM**，不作为 `<256 KB` 可行基线；同时用 **DeepSLDA Q15/Q7（按实际 80.5/158.5 KiB）** 和 **一个 Q15/Shared FeCAM** 做同预算比较。
- 当前主表的“Unified SRAM Ledger”没有说明 DeepSLDA/FeCAM 是“理论打包值”；这会被审稿人直接质疑。FeCAM 目前没有 Q15/共享协方差的内存受限版本，只有 FP32；而“同等状态内存预算”是项目在答复中的承诺，不能只写在回复里。

**建议**：先修 [sram_estimator.py](../src/tinyacl/utils/sram_estimator.py) 的 baseline 分支，做到“内存模型 = 被 benchmark 的代码”；或者在该表的每一行增加“实现/打包假设”列。否则主表的准确率–SRAM Pareto 和“2.6×/60×/29×”都不能使用。

---

## 5. CRITICAL-3：OAS-only / Wigner 项的汇总口径被放大

### 5.1 原始数据事实

`results_summary/p1_1_oas_ablation_summary.csv` 共 350 行，覆盖 10 条轨道 × 5 个位宽 × 7 个规则，每条 3 seeds（即 3 个类序）。按原始 `init_fail_total` 统计：

| 规则 | Q7 初始失败 | Q10 初始失败（W8 CIL 三轨道） | 备注 |
| :--- | ---: | ---: | :--- |
| OAS-only（c_q=0） | **264/264** | **42/72**：MV2 50%-Ov. 0/30、DSCNN Zero-Ov. 30/30、音频 12/12 | Q10 并非全部失败 |
| QA-OAS（c_q=2.0） | **0/264** | **0/72** | 全 5 个位宽 × 264 任务 = **0/1,320** |
| Naive（2e-5） | 261/264 | 0/30、20/30、11/12 | Q15 上 Last 50.76，高于 QA-OAS 的 50.68 |
| Fixed_SLDA（1e-4） | 197/264 | 0/30、0/30、0/12 | 主表 DeepSLDA Fixed（固定协方差）是另一方法，见 §5.3 |

因此：

- “OAS-only 在 Q10/Q7 100% 失败、72/72”是**不准确的**：Q10 是 42/72，Q7 才是 72/72；`72/72` 是 W8 CIL 三轨道 Q7 子集。
- “QA-OAS 全位宽全模态 0/72”应为 **0/1,320**；`0/72` 仅是 Q7。Table 3 的 caption 说“0/72 across all precisions”，把子集当成了全精度全集。
- Table 3 caption 的“Vision (30 tasks)”应为**两条视觉轨道共 60 tasks**（30+30），再加音频 12 才等于 72；现在 caption 把 72 归因于 30+12=42，数学上不成立。

### 5.2 汇总文字/图表的具体错误

1. **“Q10 30/30 visual”不完整**：Table 3 的 Q10 列中，MV2 50%-Ov. 是 `0/30`，DSCNN Zero-Ov. 是 `30/30`，音频是 `12/12`。任何写成“视觉 30/30”而不注明“Zero-Overlap 轨道”的表述都会误导（README/Phase1 的摘要存在这个问题）。
2. **“QA-OAS 是最小整数安全边界”是对的，但“唯一 0/72”不对**：`QA-OAS c_q=4.0` 在 Q7 也是 0/72；c_q=2 是**最小**的安全 c_q，不是唯一安全配置。应写“最小安全 c_q（在测试的 0.5/1/2/4 中）；c_q=4 也安全但精度更低”。
3. **“QA-OAS 不损 Q15 精度 / 最高 Q15”不对**：在 W8 CIL 三轨道 Q15，Naive 50.76 > OAS-only 50.69 > QA-OAS 50.68（MV2 50%-Ov）；DSCNN Zero-Ov. 是 Naive 35.38 / OAS 35.96 / QA 35.89；音频 Naive 75.24 / OAS 76.44 / QA 76.24。QA-OAS 相对 Naive 在 MV2 是 **-0.08 pp**，相对 OAS-only 是 -0.01 pp；Phase 2 报告第 56 行已承认 Wigner 项有“0.01–0.20 pp”的代价，但 README/Phase1 仍写“最高/不损”。必须二选一。
4. **“固定 DeepSLDA 在 Q15 掉 1.8–3.7 pp”漏了 MV2**：Table 3 的 QA-OAS vs Fixed 差值是 50.68−50.49=**0.19**（MV2）、35.89−34.12=1.77（DSCNN）、76.24−72.50=3.74（音频）；OAS-only vs Fixed 是 0.20/1.84/3.94。文字写“1.8–3.7”相当于把 MV2 排除，或把 QA 与 OAS 混用。应写全“0.2–3.7（按轨道）”。
5. **命名冲突**：Table 3 的 `Fixed_SLDA_1e-4` 是**固定收缩（fixed shrinkage）+ 在线 Welford 协方差**；主表 `Deep SLDA (Fixed, FP32)`（`DeepSLDACL(plastic=False)`）是**固定协方差**。两者不是同一方法，但都被叫“Deep SLDA Fixed”。Table 3 caption/Phase 2 第 56 行应改名为“Fixed-shrinkage SLDA (1e-4, online covariance)”；主表保留“Fixed-covariance DeepSLDA”。
6. **“QA-OAS c_q=1 泄漏 19/72”scope**：`19/72` 是 W8 CIL 三轨道 Q7（0+16+3）；全 10 轨道 Q7 c_q1 是 58/264。可以引用 19/72，但需注明 W8 CIL 三轨道。同理 `48/72`（DeepSLDA Fixed Q7）和 `72/72`（OAS-only Q7）也是 W8 CIL 三轨道，不是全 10 轨道。

### 5.3 对论文立论的影响

原始数据**支持**“Wigner 项在 Q7 是必要的”：OAS-only Q7 264/264 失败，QA-OAS c_q2 0/264；这是实打实的贡献。  
但原始数据**不支持**“Q10/Q7 所有轨道 100% 失败”或“QA-OAS 在所有精度上唯一安全且最高 Q15”的说法。建议把论文的 Wigner 贡献限定为：

- **Q7 低位宽**：OAS-only 必败，QA-OAS c_q2 0/264，Wigner 项是决定性；
- **Q10**：OAS-only 只在 DSCNN Zero-Ov./音频等部分轨道必败，MV2 50%-Ov. 在 Q10 OAS-only 仍 0/30；Q10 是 track-dependent；
- **Q15**：Naive/fixed 的 Q15 精度略高，QA-OAS 的 Q15 代价约 0.08 pp（MV2）；换取 Q7/Q10 稳定；
- **c_q**：c_q=2 是测试范围内的最小整数安全因子；c_q=4 也安全但精度更低；c_q=1 仍有 Q7 泄漏。

这样的写法既保留贡献，也经得起原始数据检查。

---

## 6. MAJOR-1：“12/12 全胜”与新的 P1 结果冲突

### 6.1 直接冲突

[phase1_stage_report.md](phase1_stage_report.md#L26) 仍写“跨模态 12 组基准在冻结 INT8 特征与当前重实现基线范围内全部第一”；更当前的 [phase2_stage_report.md](phase2_stage_report.md#L67) 已写“同域 50%-Overlap 上 TinyACL 与 Deep SLDA/FeCAM 精度基本持平，净优势是 2× 状态与低位宽稳定性，不是精度”。P1 原始表（[p1_2_vision_multiorder_summary.csv](../results_summary/p1_2_vision_multiorder_summary.csv)）支持后者，不支持旧的“12/12”；两份文档必须只保留一个结论。P1 原始表显示：

| 场景/协议 | FeCAM Shared FP32 | TinyACL Q15Q15 | TinyACL Q15Q7 |
| :--- | :---: | :---: | :---: |
| MV2 50%-Overlap CIL | **64.81 / 50.76** | 64.56 / 50.74 | 64.56 / 50.68 |
| MV2 50%-Overlap Si-Blurry | 54.73 / **50.76** | **55.68** / 50.74 | 55.61 / 50.55 |
| DSCNN 50%-Overlap CIL | 63.15 / 49.98 | 63.64 / 50.65 | 63.66 / 50.60 |
| MV2 50%-Overlap CIL DeepSLDA Q15Q7 | — | — | AIA 64.57（>64.56） |

- MV2 50%-Overlap CIL：FeCAM AIA/Last 都高于 TinyACL Q15Q15；DeepSLDA Q15Q7 的 AIA 64.57 也略高于 TinyACL 的 64.56。至少不是“全胜”。
- MV2 Si-Blurry：FeCAM Last 50.76 高于 TinyACL 50.74，AIA 低于 TinyACL；不是“全胜”。
- Table 1 的加粗是 TinyACL Q15Q15（64.56/50.74），但caption“Best MCU-feasible quantized result in bold”中，DeepSLDA Q15Q7 的 AIA 64.57 更高；若“best”指 Last，应写明；若指“综合”，应给出规则。
- Table 1 在 MV2 50%-Overlap CIL 的 3 个类序上 TinyACL Q15Q15 的 AIA 标准差约 4.3 pp（`p1_2_vision_multiorder_summary.csv` 有 `aia_std`），0.01–0.25 pp 的差距统计上无意义。
- Phase 2 第 67 行的“±0.2 pp 内”也不精确：TinyACL Q15Q7 在 MV2 50%-Overlap 的 Last 为 50.68、FeCAM 50.76（-0.08）；在 DSCNN 50%-Overlap 为 50.60、FeCAM 49.98（**+0.62**）。真实范围约 -0.08～+0.62 pp，且 DSCNN 上 TinyACL 是明显更高；应逐场景列值，不要用一个“±0.2”概括。
- [phase1_stage_report.md](phase1_stage_report.md#L26) 仍保留旧的“12/12”与旧 3 个固定 hard-order 数字；[paper_skeleton.md](../paper_skeleton.md#L37) 的 Abstract 仍用旧 `46.85/35.50`（当前 3 类序 P1 为 49.24/36.75）。其中音频 `88.41/79.09` 是 Q15Q15 的结果、当前仍成立，不属于过期数字；过期的是视觉零重叠数值、旧 `12/12` 与“P1 将对比”的表述。

**结论**：请删除/替换所有“12/12 全第一”的旧表述；改为：
- 零重叠视觉、音频 KWS、标准 B50 上“显著领先 O-FSCIL/Deep SLDA”；
- 50%-Overlap 上“与 FP32 DeepSLDA/FeCAM 精度相当或略优/略劣，主要优势是更低状态内存与低位宽安全性”；
- Table 1 的 bold 需写明“按 Last Acc”或加“best per column”并保留 std。

### 6.2 标准 B50 的“TinyACL 第一”也很薄

Table 4 中 MV2 标准 B50：TinyACL Q15Q7 49.75/39.92，FeCAM Shared FP32 49.74/39.58；AIA 只差 **0.01 pp**，Last +0.34 pp；TinyACL Q15Q15 49.81/39.96。`aia_std` 约 0.49–0.55 pp（TinyACL；FeCAM 0.40 pp，见 `p1_2_vision_std_b50inc50_summary.csv`）。这不应写成“显著领先 FeCAM”；应写“与 FeCAM 相当（AIA 差 0.01–0.07 pp），Last 略高 0.34–0.38 pp”。与 DeepSLDA Q15Q7 的 AIA/Last +0.74/+0.88，以及 O-FSCIL 的 Last +5.70/+6.04（AIA +4.66/+4.91）才是可报告的优势。

### 6.3 MCU 系统基线从新主表消失

新的 Table 1/2 只有 O-FSCIL†、CORE-ACL、Raw Ridge、DeepSLDA、FeCAM、TinyACL、FP32 Reference；Phase 1 旧表中的 **Light-EWC、Light-LwF、LifeLearner-Lite、TTE-SparseCL** 不再出现在 P1 主表。对一个“MCU 持续学习”系统论文，LifeLearner / TTE 是原故事中的重要系统基线；即便它们是 head-only/简化复现，也应至少放在附录并标注，而不是从主表消失。当前 Phase 1 旧表仍保留它们，新 P1 表没有，导致“SSOT”不成立；论文评审会追问“你为什么不再和 LifeLearner/TTE 比”。

---

## 7. MAJOR-2：P2 “100%”与 E8-Full 的实际覆盖范围

### 7.1 P2 真机覆盖

- Phase 2 报告/README 的 P2 结论是“5 套 Host + H7A3 真机 2 轮全闭环 PASS”。但 H7A3 实际只跑了 **D=179 / Q15Q7** 的 G7a 与 E8；[phase2_stage_report.md](phase2_stage_report.md#L122) 自己也承认 **D=192 与 Q15Q15 尚未在 STM32 上单独烧录**。Host 的 D=192/Q15Q15 当前又因 golden 不匹配而 FAIL（§3）。
- 因而 P2 的准确状态应是：
  - Host：D=179/Q7 可复现；D=192/Q7 与 Q15Q15 缺匹配 golden；
  - H7A3：D=179/Q15Q7 Flash+XIP、G7a、E8 已测；
  - H7A3 的 D=192/Q15Q15、音频 D=192、DSCNN D=192、端到端骨干均未测；
  - 因此 **P2 不是 100%**，而 [rectification_plan_20261215.md](rectification_plan_20261215.md#L63) 的 P2-3 DoD 要求 H7A3 覆盖 `D=179 Q15Q7`、`D=192 Q15Q7`、`D=192 Q15Q15` 三组，当前未满足。建议把 [phase2_stage_report.md](phase2_stage_report.md#L15)、[README.md](../README.md#L11)、[phase1_stage_report.md](phase1_stage_report.md#L209) 的 P2 100% 改为“Host/单配置 H7A3 已完成，D=192/Q15Q15 与多模态板级待 P3”。
- [phase2_stage_report.md](phase2_stage_report.md#L132) 的“仅缺 P3 即可完整投稿”过于乐观：除 F412/INA219/端到端外，本报告 §3 的 Host Gate 复现性、§4 的基线真实内存、§5 的 OAS 汇总口径、§9 的文档统一与 §10 的统计显著性问题都需要在投稿前闭环。**P3 完成 ≠ 论文就绪**。

### 7.2 E8-Full 的真实范围

[export_e8_real_stream.py](../scripts/export_e8_real_stream.py#L80-L115) 与 [tinyacl_e8_real_data.h](../firmware/tinyacl_mcu/tinyacl_e8_real_data.h#L13-L16) 显示：

- 每类 **20 训练 / 10 测试**，共 **2,000 训 / 1,000 测**；
- **单个类序**：`cls_order` 由 `rng = np.random.default_rng(seed=42)` shuffle，10 个任务 ×10 类；不是 3 个类序 42/43/44 的均值；
- **MobileNetV2-Tiny C100 B50** 一条模型、D=179/Q15Q7；
- 特征是 PC 上从冻结 INT8 骨干提取的 **head-level 输入**；板子不做骨干前向，也不做图像/音频输入。

因此：

- 它证明了“C99 更新→consolidate→Flash A/B→XIP→预测”的数值链路与 PyTorch 一致（AIA 66.80 vs 66.79，Last 46.20 vs 46.20，T6 1 样本差 0.14 pp），这是有价值的 **component validation**；
- 但它**不是** 50k/10k 全量、3 类序的主结果；它的 AIA 66.80 不能与主表 3 类序 Q15Q7 的 64.56 比较，Last 46.20 与全量 50.68 的差异也有部分是 2,000/1,000 子集与单类序造成的；
- “E8-Full”这个名称容易被读成“全量/全结果”，建议改为 **E8-Validation (2,000/1,000, single class order, head-level)**；README 的主结果处不应把它当成新的主表数字。

### 7.3 端到端仍缺

- H7A3 的 `predict_head` 0.3266 ms 是 Flash XIP 的 **head-only**；`E8-Full` 也没有骨干前向、预处理、传感器/IO；[phase2_stage_report.md](phase2_stage_report.md#L120) 自己列为 limitation。
- **“掉电自动回滚”目前只有 Host 仿真证据**：H7A3 硅片实测的是**跨硬件复位恢复**（Gen 12→13 等）与已提交 slot 的读回；写入中途物理断电/撕裂回滚是在 Host `tinyacl_flash_sim` 中做的。`board_h7a3_results.md`/README 的“掉电原子 commit”应限定为“协议设计 + Host 仿真 + 跨复位验证”，不要把 H7A3 写成已做物理写入中途断电测试；[phase2_stage_report.md](phase2_stage_report.md#L123) 已承认这一点，README/board 文档也应同步。
- 论文若写“bare-metal MCU system”，至少需要一个真实骨干（Tiny-DSCNN/MV2）在 MCU 上的前向延迟与内存，以及 INA219 的活跃能量；这两项目前都在 P3，不能以 H7A3 head-only 代替。

---

## 8. MAJOR-3：F412 的 P3 计划与 1 MB Flash 的容量冲突

### 8.1 已确认的硬件事实

- F412ZG：**256 KB 连续 SRAM1、无 CCM、1 MB Flash**；F412 SRAM 足够（TinyACL Q15Q7 约 128.2 KiB、Q15Q15 约 162.5 KiB，含 stack/HAL）。
- 但 F412 是 **1 MB Flash**，H7A3 是 **2 MB**；当前 H7A3 的 `text` 已含 **539.1 KB** E8 特征（`tinyacl_e8_real_data.h` 552,000 B），H7A3 的 `text` 768,080 B；F412 需要放代码 + 特征 + A/B Flash slots。

### 8.2 容量计算

- H7A3 的 Flash HAL 使用 **192 KB slot**（`TINYACL_H7_SLOT_BYTES`，24×8 KB，见 [tinyacl_flash_h7.h](../firmware/stm32h7a3_tinyacl/Core/Inc/tinyacl_flash_h7.h#L21-L27)），因此 D=192/Q15Q7、D=192/Q15Q15 都能放下。
- F412 的 1 MB Flash 是 128 KB sectors（F412: 4×16 KB + 1×64 KB + 7×128 KB）。当前 D=179/Q15Q7 slot = 122,976 B（32 B header + state 51,336 + W 71,600，按 16 B 对齐），刚好 < 128 KB；D=192/Q15Q7 slot = 134,304 B；D=192/Q15Q15 slot = 153,504 B；D=179/Q15Q15 约 140.9 KB。后三者都 > 128 KB，**一个 128 KB sector 放不下**，需要 2 个 sector/slot（或更大 region）。
- F412 只有 1 MB；若保留 H7A3 同一份 768 KB 文本（已含 539 KB E8 特征）+ 2×128 KB slots，总 1.024 MB，D=179/Q15Q7 刚好；D=192/Q15Q7/Q15Q15 的 slot 需要 4 个 128 KB sector（512 KB），768 KB + 512 KB = 1.28 MB，超过 1 MB；Q15Q15 更不可能。
- [phase2_stage_report.md](phase2_stage_report.md#L134) 的“F412 专用单 Bank 128 KB Sector 10/11”只能覆盖 **D=179/Q15Q7**；[rectification_plan_20261215.md](rectification_plan_20261215.md#L72) 的“F412 覆盖 D=192/Q15Q7/Q15Q15”与当前 1 MB Flash + 768 KB 文本（含 539 KB 特征）不兼容。
- H7A3 的 192 KB slot 本来可以测 D=192/Q15Q15（153.5 KB < 192 KB）；既然 H7A3 已在手，建议先在 H7A3 上补跑 D=192/Q15Q7/Q15Q15，再决定 F412 的最终配置。

### 8.3 建议的 P3 边界

1. **F412 主配置**：优先 D=179/Q15Q7（122,976 B slot <128 KB）与 D=192/Q15Q7（134,304 B slot，需 2 个 sector/slot；若 1 MB Flash 放不下 768 KB 文本（含 539 KB 特征），则把 E8 特征改为外部流式/子集）。
2. **D=192/Q15Q15**：在 H7A3 上完成；F412 若要测，必须去掉/减小 E8 特征（流式）或使用 2 个 sector/slot + 去掉特征，不能同时保留完整 E8 数据。
3. 在 [phase2_stage_report.md](phase2_stage_report.md#L134) 与 [rectification_plan_20261215.md](rectification_plan_20261215.md#L72) 写明“F412 配置/Flash 预算/是否流式”；不要把“F412 + 全配置 + E8-Full”写成无条件计划。
4. 注意 F412 Flash 编程是 16 B/32 B 对齐；当前 Host/H7A3 的 16 B 流式写入和 header 32 B 兼容；F412 HAL 需要单独验证（这是 P3 的工程风险）。

> **结论**：F412 的 SRAM 选择是对的；但 1 MB Flash + 768 KB 文本（含 539 KB 特征）+ 双区 slot 不是“直接烧录即可”。P3 需要缩小特征/流式化或限定配置；当前计划的“F412 D=192/Q15Q7/Q15Q15 + E8-Full”不可同时成立。

---

## 9. MAJOR-4：文档版本与“单一事实真源”未达成

### 9.1 当前存在两套互相矛盾的结果/状态

| 文档 | 现状 |
| :--- | :--- |
| [phase1_stage_report.md](phase1_stage_report.md) | 标题“P0 整改同步版”；`#L7`/`#L40` 说 P1 下一步；`#L209` 又说 P2 100% PASS；`#L26` 仍 12/12；`#L28` 旧 46.85/35.50；`#L130` Host D=192 仍 8.05e-6；`#L202` 仍“0/72/Q15 无损” |
| [phase2_stage_report.md](phase2_stage_report.md) | 说 P1/P2 100%；`#L67` 已写“精度基本持平/不是精度大涨”（与 P1 原始表一致）；但 `#L122` 承认 D=192/Q15Q15 未上板，`#L15` 仍写 P2 100%；本条中 P2 状态与 limitation 仍冲突 |
| [experiment_matrix.md](../experiment_matrix.md) | `#L6-L7` P1 即将启动、P2 排期；`#L32` 旧 46.85/35.50；`#L33` 音频 88.41/79.09 属当前 Q15Q15 值但状态仍写“P1 扩展中”；`#L44` P2 排期 |
| [paper_skeleton.md](../paper_skeleton.md) | `#L37` 抽象仍用旧 46.85/35.50（音频 88.41/79.09 属当前 Q15Q15 值）；`#L30` 说 P1 将对比 DeepSLDA/OAS；`#L44` 仍 DS11581 |
| [phase0_stage_report.md](phase0_stage_report.md) | E1 4 类勘误已补；但 `#L60-L61` E0 peak 仍 121.64/380.5（未套统一公式）；`#L155` 仍“MCUNetV2-M4” |
| [README.md](../README.md) | 当前版本、P1/P2 100%、E8-Full、`#L14`/`#L104` 仍 DS11581；与 phase1/experiment_matrix 冲突 |

**“100% 以 `results_summary/` 与 `generate_paper_assets.py` 为单一事实真源”目前不成立**：Phase 1 报告、实验矩阵、论文骨架仍是 P0/旧 E2 的数字；P1 新结果用的是 `p1_2_*`，旧 E2 用 `e2_v3_*`；`phase1` 仍使用旧表，`phase2` 用新表；`paper_assets` 新表、`phase1` 旧表。读者在同一仓库能看到 `46.85/35.50` 和 `49.24/36.75` 两套零重叠结果，且都声称是当前结果。

### 9.2 其他具体不一致

- **Plan 文件仍引用不存在的 `src/tinyacl/utils/memory.py`**（实际是 `sram_estimator.py`，`rectification_plan_20261215.md#L34`）；`R-P2-1` 仍写 H7A3 0x081C0000/0x081E0000 两 128 KB sector（实际代码 0x08180000/0x081C0000，192 KB slot，`#L61`）；`P2 100%`（`#L16`）与 current Host failure 不符。
- **DS11581 vs DS11139**：F412 数据手册编号错误；`MCUNetV2-M4` 命名仍在 phase0。
- **QA-Cond**：旧 `e2_v3` 有 QA-Cond 行，P1 `p1_2` 没有；Phase1 `#L78`/response 仍说“附录公开 QA-Cond”，实际新 P1 表没有；主方法“QA-OAS”的选择在新 P1 里没有 QA-Cond 对照。
- **旧 Raw Ridge**：`results_summary/p1_2_kws_slda_fecam_summary.csv` 仍含旧的 `Raw_Ridge_M=D_Q15` 42.93/40.80（bug 值）；`p1_3` 的 clean 是 71.49；Table2 用 clean，但旧行仍在 `results_summary`/旧 Phase1 中，容易被误用。建议给旧行加 deprecated 标记或从 SSOT 移除。
- **P2 的 `.bss` 119.80 vs 120.26**：plan `#L16` 用 `.bss`（122,672 B =119.80）而 phase2/README 用 data+bss（123,148 B=120.26）；不是错，但要在同一张表注明“data+bss / bss”。
- **E1 的 drop 符号**：phase2 `#L31` 写“INT8 掉点 ≤0.10”，但 DSCNN C100 是 71.36→71.48（-0.12），DSCNN C10 是 -0.13；`int8_drop_pp` 为负。应写“绝对差 ≤0.13 pp/变化 -0.13~+0.10 pp”；“INT4 -8.05~-27.21”也应按 `e1_verified` 的正 drop 值或说明方向。
- **E0 peak**：`phase0_stage_report` 的 A0 121.64/A1 380.5 仍是旧 `state+72` 口径，未加 stack/HAL 或 max(workspace)；与 P0 统一公式不一致。E0 的精度/verdict 数据没问题，但 peak 应重算或标注“旧口径”。
- **P1 的 3 个类序 vs 3 seeds**：`p1_2` 是 3 个 seed（42/43/44）各生成一个类序，共 3 个类序；不是“3 个类序 × 3 个 seed = 9”。Phase 2 `#L25` 写“3 independent random class orders / 3 seeds”，README 表头“3 independent class orderings / 3 Seeds”，容易读成 9 次；实际只有 3 次。`p1_2` 的 `aia_std` 4.27 是这 3 个类序间的标准差（这是正确的，但应明确）。
- **“3×3”承诺未实现**：第一轮 response/plan 承诺“3 distinct class orderings × 3 seeds”，实际只有 3 个类序（各 1 次）。这仍是统计上的主要残余。

---

## 10. MAJOR-5：统计显著性与主表呈现

1. **主表没有 std/CI**：`p1_2_vision_multiorder_summary.csv` 有 `aia_std`/`last_acc_std`，但 Table 1/4 只给均值。50%-Overlap MV2 的 `aia_std=4.27 pp`，TinyACL 与 DeepSLDA/FeCAM 的 AIA 差 0.01–0.25 pp，在此方差下不可区分。Table 1 的加粗应改为“按 Last 的最佳”或给出每列 std/CI。
2. **3 个类序不是 3 个独立训练 seed**：P1 的 `seeds` 只改变类序；特征提取是确定性的（无随机增强输出），因此 `aia_std` 只反映类序，不反映训练随机性。需要明确；若想声称“3-seed”，应做 3 类序 × 3 个独立预训练/训练 seed（至少 9 次）或明确“3 orderings, deterministic features”。
3. **标准 B50 的 3 个 novel orderings**：`p1_2_vision_std_b50inc50` 的 3 seeds 也是 3 个 novel 类序；base 50 固定。表 4 的 AIA/Last 差异 0.46/??；TinyACL vs FeCAM AIA 0.01 pp，Last 0.34 pp；不能称显著。与 O-FSCIL/DeepSLDA 的优势更大；应分层写。
4. **E8 单类序**：E8 的 AIA 66.80 与主表 3 类序 Q15Q7 64.56 不是同一协议的同一统计量；不能用它替代主表或宣称“E8 更高”。若只作 C99 数值验证，应明确。
5. **P1 的 3 类序与旧的 hard 类序**：旧 E2 的 AIA 61.66/50.21（hard）与新 P1 64.56/50.68（3 random）不可直接比较；新旧文档混用会带来 cherry-pick 印象。统一用 P1 的 3 类序，或同时报告 hard/random 两种，不要混用。

---

## 11. 其他方法/基线/数据问题（次一级但应修）

1. **Deep SLDA/FeCAM 的实际内存**（§4）导致“TinyACL 的 2.6×/60×/29×”不可用；修复方式见 §4。
2. **FeCAM 只有 FP32 Shared**：没有 Q15/内存受限版本；“同等状态内存预算”承诺未实现。FeCAM Full (PerClass) 只作 OOM 参考；FeCAM Shared 当前实际也 >256 KB，不能当“MCU-feasible”。
3. **`Fixed_SLDA_1e-4` 命名**：Table 3 的“Deep SLDA Fixed”是固定收缩 + 在线协方差；主表“Deep SLDA Fixed (FP32)”是固定协方差。两者不同，必须改名。
4. **Naive 2e-5 Q15 更高**：Table 3 Q15 Naive 50.76 vs QA 50.68；README/Phase1 的“QA-OAS 不损 Q15/最高 Q15”不成立；应以“换取 Q7/Q10 稳定性的 0.01–0.20 pp 代价”表述。
5. **QA-OAS 0/72 vs 0/1,320**：Table 3 caption 的“all precisions 0/72”错误；全量是 0/1,320；0/72 是 Q7。
6. **“Vision 30 tasks”**：Table 3 有两列视觉，各 30 tasks（2×30=60）+ 音频 12=72；caption 的“Vision (30 tasks)”错误。
7. **OAS-only Q10**：Q10 42/72 不是 72/72；Wigner 项在 Q10 的贡献是 track-dependent；论文应限定 Q7 为主结论。
8. **E1 符号/“≤0.10”**：见 §9.2；`e1_verified` 的 drop 负值/正值需统一。
9. **E0 Branch C**：`e0_verdict` 明确 CORE50 Branch C 未执行；[phase2_stage_report.md](phase2_stage_report.md#L29) 也写“CORe50 尚未执行”。论文若说“E0 预注册 PASS”，必须同步写“Branch B selected; Branch C CORE50 not evaluated”。`e0_verdict` 的 `branch_c_triggered=false` 是基于 CIFAR-100 的 U0 条件，不是 CORe50；不要省略。
10. **E0 peak 旧口径**：A0 121.64/A1 380.5 未按 P0 统一公式；与 `paper_assets` 的 E0 图可能不一致。E0 的精度结论（A2 -1.80 等）不受影响。
11. **QA-Cond**：新 P1 表没有；旧 E2 有；新主方法选择未展示 QA-Cond。若主方法 QA-OAS 是预注册选择，要说明；否则附录应给 QA-Cond 新 P1 版本。
12. **LifeLearner/TTE/EWC/LwF**：新主表没有；旧 Phase1 有。若继续作为 MCU 系统论文，至少附录保留并标注 head-only/reimplementation；否则审稿人会问“为什么只和 DeepSLDA/FeCAM 比，不和 LifeLearner/TTE 比”。
13. **Head-only 标签**：Table 1/2 只有 O-FSCIL†；DeepSLDA/FeCAM/CORE/Raw Ridge 也都是在冻结特征上的 head-level 实现；要么给所有 baseline 加“†”，要么在图注中统一说明“all methods use frozen features; O-FSCIL additionally simplified”。
14. **旧 Raw Ridge**（§9.2）：`p1_2` 旧 42.93 与 `p1_3` clean 71.49 并存；旧 Phase1 仍展示旧值；建议 deprecated 标记/清除旧行。
15. **`phase1` 仍写 Host D=192 8.05e-6**：当前 D=192/Q15Q15 FAIL；Phase1 应更新或标注 superseded。
16. **`phase1` 仍写 `P2 100%`**：与 `phase1` 自己 `#L7` 的 P1 下一步、`phase2` `#L122` 的 D=192/Q15Q15 未上板冲突；建议把 phase1 标记为“P0 snapshot, superseded by phase2”。
17. **`DS11581`/`MCUNetV2-M4`**：见 §2.1；`phase0`/`paper_skeleton`/`experiment_matrix`/`phase1`/`README` 多处仍错。
18. **Plan  vs 实施**：`memory.py`、H7A3 slot 地址、`P2 100%`、`F412 单 128KB sector` 等仍是计划旧值；建议用“已执行/未执行”标注。
19. **F412 1 MB Flash + E8 特征**：见 §8；P3 不能同时全配置 + E8-Full。
20. **E8 名称/范围**：见 §7；`E8-Full` 应改名或加“2k/1k, single order, head-level”。

---

## 12. 哪些结论目前仍然可信

为了避免“一棍子打死”，以下结论在本轮审计后仍然成立（在所述范围内）：

1. **TinyACL 的 C99 内存与 D=179/Q7 数值路径**：`state 51,336 B`、`workspace 66,588 B`、`max_rel 8.05e-6`、`top1 32/32`、Flash A/B/torn-write rollback PASS 均可由当前仓库复现（D=179 Q7）。
2. **H7A3 的真 Flash/XIP 与 E8 链路**：192 KB slot、Bank 2、MPU、Gen 13→36、A/B 轮换、CRC、栈水位、E8 2 轮日志与代码流程一致；这是真实的系统工作量。它的范围是 D=179/Q7、MV2、2k/1k、单类序、head-level；不要把这些限定词丢掉。
3. **OAS-only Q7 生死消融**：OAS-only Q7 264/264 失败、QA-OAS c_q2 0/264 是真实的；Wigner 项在 Q7 是必要的。Q10 的结论要收敛为 track-dependent；Q15 的差值约 0.08 pp；不要再用“Q10/Q7 全部 100%”。
4. **DeepSLDA/FeCAM 的准确率结果**：作为同一冻结特征的 head-level 对照，P1 的 accuracy 看起来真实；但内存/公平性模型需要修（§4），FeCAM 需要 Q15/受限版本。
5. **标准 B50 / 多类序 / Raw Ridge**：P1 的 3 类序、标准 B50、Raw Ridge 根因审计都是真实推进；Raw Ridge 的 bug 修复是加分项。
6. **E1 最终 checkpoint 复验**：最终权重评估是对的；旧 4 类 94.18% 的错误已加勘误；INT8 掉点符号要改。
7. **F412 256 KB 连续 SRAM1、无 CCM**：F412 选型在 SRAM 上是正确的；本轮撤回第一轮的 F412 错误。问题是 1 MB Flash 与 E8 数据/slot（§8），不是 SRAM。
8. **项目执行力**：P1/P2 在 1 天内从计划推进到真实 CSV/日志/固件，工程质量高；但“进度快”不能替代“证据自洽”。本报告的批评主要是**证据链**，不是否认工作量。

---

## 13. 需要作者确认的关键问题

1. **Host Gate D=192 的 golden 是否还在？** 当前 `tinyacl_v3_golden.h` 是 D=179/Q7；`test_d192_q15` 当前 FAIL。Phase 2 的 2.06e-5/1.51e-5 是否来自另一个 D=192/Q7、D=192/Q15Q15 golden？能否把生成命令/产物提交，或让 Makefile 每次按配置生成？这决定“5 套 Host Gate PASS”能否成立。
2. **Deep SLDA/FeCAM 的内存模型**：主表的 134.0/148.6/212.1/236.2 是“打包下三角理论值”，还是当前代码的实测值？如果是理论值，是否会实现 packed storage/no-inverse 并重测？如果保留完整矩阵，是否把 FP32 DeepSLDA/FeCAM 标为“unconstrained reference / OOM”，并用 DeepSLDA Q15Q7（实际 80.5/158.5）与一个 Q15 FeCAM 做同预算比较？
3. **E8-Full 的定位**：它是 C99 数值验证（2k/1k、单类序、head-level）还是主结果？如果是主结果，需要 50k/10k、3 类序和端到端骨干；如果是验证，README/Phase 2 的“E8-Full”标题和 AIA 对比应改为“E8-Validation”，不能与主表 3 类序均值比较。
4. **“12/12 全胜”是否仍是论文主张？** 新 P1 中 FeCAM Shared FP32 在 50%-Overlap MV2 CIL 上高于 TinyACL，DeepSLDA Q15Q7 AIA 也略高；是否改为“零重叠/音频/标准 B50 显著领先，同域 50%-Overlap 持平或略劣，优势是内存/低位宽安全”？
5. **F412 的 P3 配置**：在 1 MB Flash（其中 539 KB 为 E8 特征）下，D=192/Q15Q7/Q15Q15 放不下（D=179/Q15Q7 才 fit）。是否将 F412 限制为 D=179/Q15Q7，或改为流式/更小 E8 子集？D=192/Q15Q15 是否先在 H7A3 上补测？
6. **文档版本**：`phase1_stage_report.md`、`experiment_matrix.md`、`paper_skeleton.md` 是作为历史快照保留，还是更新到 P1/P2？“100% SSOT”的声明如何与这些文档的旧数字统一？QA-Cond、LifeLearner/TTE/EWC/LwF 是否回归附录？E0 Branch C 的 CORE50 是否补跑？

---

## 14. 建议的下一步（按优先级）

### Gate A：先恢复可复现性（最高优先级，0 算力/硬件成本）

1. 生成并提交 D=192/Q7、D=192/Q15Q15 的 golden（或 Makefile 生成）；修 [Makefile](../firmware/tinyacl_mcu/Makefile)；给 `test_host_bitexact.c` 加 golden/`TINYACL_PROTO_BITS` 一致性断言。
2. 重新跑 GCC/Clang 的 D=179 Q7、D=192 Q7、D=192 Q15Q15 + NO_W_RAM；把 `active D`/golden proto 写入报告。
3. 改 [phase2_stage_report.md](phase2_stage_report.md#L15)、[README.md](../README.md#L12) 的“5 套 PASS”为实际状态；把 P2 从“100%”降为完成/未完成清单。

### Gate B：修内存/基线与统计

4. 修 `unified_method_sram_kb`/`estimate_tinyacl_memory` 对 DeepSLDA/FeCAM 的内存分支：要么实现 packed/no-inverse（并重测），要么按 §4 写实际内存并标“FP32 reference/OOM”；给 FeCAM Shared 加 Q15/受限版本。
5. 所有主表加 mean±std/CI；不再用 0.01–0.25 pp 的差做“全胜/最佳”加粗；明确 3 个类序（不是 3×3）；标准 B50 的 3 个 novel order 与 50%-Overlap 的 3 个类序分开描述；E8 单类序只作 validation。
6. 把“12/12”彻底删掉，改为按场景/协议的诚实结论；把主表 caption 从“best MCU-feasible quantized”改为“按 Last/按列最佳，附 std”。
7. 补 QA-Cond、EWC/LifeLearner/TTE（或明确附录/退役说明）、FeCAM Q15；旧 Raw Ridge 行加 deprecated。

### Gate C：OAS/Wigner 论文口径

8. 把 Wigner 贡献定为“Q7 必要；Q10 track-dependent；Q15 代价约 0.08 pp；c_q=2 是最小安全整数”；改 Table 3 caption/README/Phase 1 的“0/72 全精度”“Q10/Q7 72/72”“最高 Q15”“不损 Q15”等。
9. 把 `Fixed_SLDA_1e-4` 改名为“Fixed-shrinkage SLDA (online covariance)”，与主表 Fixed-covariance DeepSLDA 区分；把 Q15 的 Naive 结果纳入正文（不要只放在 3 轨道表里让别人发现）。

### Gate D：F412/P3 与文档统一

10. 先做 H7A3 的 D=192/Q15Q7/Q15Q15（192 KB slot 能放），补全 P2 的板级覆盖；F412 的配置/Flash 预算按 §8 决定（D=179 Q15Q7 / 流式 / 去掉 539 KB 特征 / 2 sector per slot）。
11. 把 `phase1`、`experiment_matrix`、`paper_skeleton` 标记为 `SUPERSEDED` 或更新到 P1/P2；统一 `DS11139`/`MCUNetV2`；修 plan 的 `memory.py`/H7A3 slot 地址/P2 100%；在 README 给出唯一当前文档索引。
12. 补 E0 的 CORE50 Branch C（或明确 not evaluated）；修 E0 peak 旧口径；修 E1 drop 符号；修 P3 的 F412 计划。

### 论文定位

在当前状态，**不建议投 MLSys/SenSys**：还缺真实目标板、能耗、端到端骨干、基线内存真实化、统计显著性、文档统一。完成 Gate A–C + P3 后，**DATE/DAC/ICCAD** 是现实目标；MLSys/SenSys 需要把 P3 的端到端/能耗/多域证据和基线公平性都补上。论文的核心故事应保持为“**量化感知的流式二阶解析 CL 在 <256 KB 裸机上的实现**”，RP 证伪作为设计动机；不要再以“12/12”或“Q10/Q7 全崩”作为标题性结论。

---

## 附录 A：本轮 Host Gate 重编结果（当前仓库）

环境：GCC 16.2.0 (MinGW-W64)，`-std=c99 -O3 -Wall -Wextra -Werror -pedantic`；`tinyacl_v3.c tinyacl_flash_sim.c test_host_bitexact.c`。当前 `tinyacl_v3_golden.h` 为 `D=179, K=100, proto=7`。

```text
# test_d179 (MAX_D=179, PROTO=7)
Config: MAX_D=179, MAX_K=100, PROTO_BITS=7 | Active: D=179, K=100
state=51336 B (50.13 KB), workspace=66588 B (65.03 KB)
State + Workspace + 13 KB = 128.16 KB
max_rel_logit_err=8.052569e-06, top1=32/32
Gate G4 Result: PASS

# test_d192 (MAX_D=192, PROTO=7)
Config: MAX_D=192, MAX_K=100, PROTO_BITS=7 | Active: D=179, K=100
state=57472 B (56.12 KB), workspace=76416 B (74.62 KB)
State + Workspace + 13 KB = 143.75 KB
max_rel_logit_err=8.052569e-06, top1=32/32
Gate G4 Result: PASS

# test_d192_q15 (MAX_D=192, PROTO=15)
Config: MAX_D=192, MAX_K=100, PROTO_BITS=15 | Active: D=179, K=100
state=76672 B (74.88 KB), workspace=76416 B (74.62 KB)
State + Workspace + 13 KB = 162.50 KB
max_rel_logit_err=1.238328e-02, top1=32/32
Gate G4 Result: FAIL
```

> 注：D=192 的两个目标都使用 D=179/Q7 golden；`test_d192_q15` 的失败是 golden 不匹配的必然结果，不是 Q15 路径的证明。要验证 D=192/Q15Q15，需先生成匹配的 D=192/Q15 golden。

---

## 附录 B：DeepSLDA/FeCAM 内存重算（D=179, K=100）

假设 `W` 放 Flash（与 TinyACL 一致，不计 SRAM）；`sigma`/`shared_S` 为完整 D×D FP32；`shared_prec`/`cls_prec` 也保留在 RAM（当前代码如此）；peak = state + max(arena 64, workspace 65.03) + 8 stack + 5 HAL = state + 78.03 KiB（D=179；若使用 D=192 则 workspace 74.62）。

| 方法 | 当前代码 state | 当前代码 peak | 主表 state/peak | 结论 |
| :--- | ---: | ---: | ---: | :--- |
| Deep SLDA FP32 | 195.5 KiB | 273.5 KiB | 134.0 / 212.1 | 实际 >256；FP32 不可作 MCU 可行基线 |
| Deep SLDA Q15Q7 | 80.5 KiB | 158.5 KiB | 50.1 / 128.2 | 实际 <256；内存仍比 TinyACL 多约 30 KiB |
| Deep SLDA Q7Q7 | 49.2 KiB | 127.2 KiB | 34.4 / 112.4 | 实际 <256；与 TinyACL 接近 |
| FeCAM Shared FP32 | 320.6 KiB | 398.7 KiB | 134.0 / 212.1 | 实际 >256；FP32 不可作 MCU 可行基线 |
| FeCAM PerClass | 25.7 MB | OOM | 6.4 MB | 实际约 4× 表中；OOM 结论仍成立 |
| TinyACL Q15Q7 | 50.13 KiB | 128.16 KiB | 50.1 / 128.2 | C99 实测一致 |

> 说明：上表 state 不含 `W`；`DeepSLDA` 当前 `_W` 在 Python 对象中占 71,600 B，若算 RAM 会更大。若将 `_W` 放 Flash，需额外的 XIP 推理路径（当前 Python 实现没有）；论文要明确采用哪种部署假设。

---

## 附录 C：证据索引

| 论点 | 关键文件 |
| :--- | :--- |
| Host golden 维度/proto | [tinyacl_v3_golden.h](../firmware/tinyacl_mcu/tinyacl_v3_golden.h#L7-L9)、[test_host_bitexact.c](../firmware/tinyacl_mcu/test_host_bitexact.c#L28-L44)、[Makefile](../firmware/tinyacl_mcu/Makefile#L5-L22)、[export_v3_golden.py](../scripts/export_v3_golden.py#L201-L224) |
| Host Gate 声明 | [phase2_stage_report.md](phase2_stage_report.md#L15)、[phase2_stage_report.md](phase2_stage_report.md#L85-L92)、[README.md](../README.md#L12)、[phase1_stage_report.md](phase1_stage_report.md#L130)、[phase1_stage_report.md](phase1_stage_report.md#L202-L211) |
| DeepSLDA 代码内存 | [baselines.py](../src/tinyacl/algorithms/baselines.py#L333-L341)、[baselines.py](../src/tinyacl/algorithms/baselines.py#L417-L423) |
| FeCAM 代码内存 | [baselines.py](../src/tinyacl/algorithms/baselines.py#L455-L459)、[baselines.py](../src/tinyacl/algorithms/baselines.py#L516-L524) |
| 主表内存模型 | [sram_estimator.py](../src/tinyacl/utils/sram_estimator.py#L275-L290)、[table1_vision_2x2.tex](../paper_assets/tables/table1_vision_2x2.tex#L15-L20)、[table2_audio_kws.tex](../paper_assets/tables/table2_audio_kws.tex#L15-L20)、[tables_auto.md](../paper_assets/tables/tables_auto.md#L7-L18) |
| OAS 原始数据 | [p1_1_oas_ablation_summary.csv](../results_summary/p1_1_oas_ablation_summary.csv)、[p1_1_oas.log](../results/p1_rectification_20261215_191339/p1_1_oas.log)、[table3_e4_bitwidth_and_g4.tex](../paper_assets/tables/table3_e4_bitwidth_and_g4.tex#L4-L31) |
| P1 多类序 | [p1_2_vision_multiorder_summary.csv](../results_summary/p1_2_vision_multiorder_summary.csv)、[table1_vision_2x2.tex](../paper_assets/tables/table1_vision_2x2.tex#L12-L24) |
| P1 标准 B50 | [p1_2_vision_std_b50inc50_summary.csv](../results_summary/p1_2_vision_std_b50inc50_summary.csv)、[table4_std_b50inc50.tex](../paper_assets/tables/table4_std_b50inc50.tex#L4-L24) |
| P1 KWS | [p1_2_kws_slda_fecam_summary.csv](../results_summary/p1_2_kws_slda_fecam_summary.csv)、[table2_audio_kws.tex](../paper_assets/tables/table2_audio_kws.tex#L4-L24)、[p1_3_kws_ridge_diag_summary.csv](../results_summary/p1_3_kws_ridge_diag_summary.csv) |
| E8 子集/类序 | [export_e8_real_stream.py](../scripts/export_e8_real_stream.py#L74-L115)、[tinyacl_e8_real_data.h](../firmware/tinyacl_mcu/tinyacl_e8_real_data.h#L13-L16) |
| H7A3 日志 | [h7a3_p2_serial_raw_20261215.log](logs/h7a3_p2_serial_raw_20261215.log#L53-L68)、[board_h7a3_results.md](board_h7a3_results.md#L54-L68) |
| P2 状态/限制 | [phase2_stage_report.md](phase2_stage_report.md#L15)、[phase2_stage_report.md](phase2_stage_report.md#L122-L123)、[phase1_stage_report.md](phase1_stage_report.md#L209) |
| F412 闪存/计划 | [phase2_stage_report.md](phase2_stage_report.md#L134)、[rectification_plan_20261215.md](rectification_plan_20261215.md#L72)、[tinyacl_flash_h7.h](../firmware/stm32h7a3_tinyacl/Core/Inc/tinyacl_flash_h7.h#L21-L27)、[README.md](../README.md#L14) |
| 文档版本冲突 | [phase1_stage_report.md](phase1_stage_report.md#L7)、[phase1_stage_report.md](phase1_stage_report.md#L26-L29)、[experiment_matrix.md](../experiment_matrix.md#L6-L7)、[paper_skeleton.md](../paper_skeleton.md#L30-L37)、[phase0_stage_report.md](phase0_stage_report.md#L60-L61) |
| 第一轮 F412 勘误 | [review_response_20261215.md](review_response_20261215.md#L56-L58)；F412 数据手册 DS11139，F413xG/H 为 DS11581 |

---

## 附录 D：一句话总结

**这一轮的真实进展值得肯定：TinyACL 的内存口径、H7A3 真 Flash/XIP、E8 数值闭环、OAS-only Q7 消融、DeepSLDA/FeCAM 与多类序/标准 B50 都已经从“计划”变成了“产物”。但作为论文证据，当前还有三个“会被审稿人直接问穿”的地方：Host Gate 的 D=192 配置不可复现；DeepSLDA/FeCAM 的主表内存不是实现内存；OAS/12/12/P2 的汇总口径超出了原始数据。先把这三件事修到“代码—数据—表—文字”一致，再谈 P3 和投稿。**
