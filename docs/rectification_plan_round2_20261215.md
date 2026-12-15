# TinyACL v3.0 第二轮整改执行计划（Rectification Plan — Round 2: Gate A–D → Phase P3）

> **制定日期**：2026-12-15  
> **闭环状态（2026-12-15 22:05 更新）**：**Gate A ✅ / Gate B ✅ / Gate C ✅ / Gate D ✅ 已 100% 闭环销号**；仅余 Phase P3（待 `NUCLEO-F412ZG + INA219` 硬件到货）。  
> **问题来源**：[review_report_round2_20261215.md](review_report_round2_20261215.md)  
> **逐条回复**：[review_response_round2_20261215.md](review_response_round2_20261215.md)  

## 0. 实时销号总览（Gate A–D 全部闭环）

| Gate | 对应工单 | 完成状态 | 关键验收证据 |
| :---: | :--- | :---: | :--- |
| **Gate A** | `R2-A1 ~ R2-A3` | ✅ **100% PASS** | 3 份独立 Golden 入库 + `#error` 断言 + GCC 16.2 & Clang 双编译器 5 目标 + 2 负例 0-warning 全过（[`docs/logs/host_gate_g4_all_raw.log`](logs/host_gate_g4_all_raw.log)） |
| **Gate B** | `R2-B1 ~ R2-B3` | ✅ **100% PASS** | 双轨 SRAM 模型（`sram_estimator.py`）+ AutoDL T4 跑完 3 随机类序 `FeCAM_Shared_Q15Q7/Q7Q7`、`QA-Cond` 及 5 个 MCU 头端基线（[`results_summary/SUMMARY_R2_GATE_B.txt`](../results_summary/SUMMARY_R2_GATE_B.txt)）+ Table 1/2/4/5 动态 `mean ± std` 与明确加粗准则 |
| **Gate C** | `R2-C1 ~ R2-C2` | ✅ **100% PASS** | Table 3 / Fig. 4 / 全文 OAS 计数精确对齐（Q10 `42/72`, Q7 `72/72` / `264/264`, `0/1,320`, `c_q=2.0` 最小安全整数因子）+ `Fixed-Shrinkage SLDA (1e-4, online cov)` 彻底消歧 |
| **Gate D** | `R2-D1 ~ R2-D4` | ✅ **100% PASS** | NUCLEO-H7A3ZI-Q 实板跑通 `D=192 Q15/Q7`（`135.85 KB`, `4.80e-5`, `864 B` 栈）与 `D=192 Q15/Q15`（`154.60 KB`, `1.50e-5`, `864 B` 栈）原始日志入库；`E8-Val` 更名 + 掉电表述降级 + 全仓 SSOT 统一（`DS11139` / F412ZG VCP 流式 1 MB Flash 规划） |
| **Phase P3** | `R2-P3-1 ~ R2-P3-3` | ⏳ **待硬件到货** | `NUCLEO-F412ZG (DS11139)` + `INA219` 终测与英文定稿 |

```mermaid
flowchart LR
    GA["Gate A (立即, ~30 min)<br/>拆分 3 份独立 Host Golden<br/>加 #error 断言 + 修 Makefile<br/>GCC/Clang 离线全复现归档"] --> GB["Gate B (~1–2 h, 本地 CUDA)<br/>修 DeepSLDA/FeCAM 真实内存<br/>补 FeCAM-Q15 + MCU 系统基线 + QA-Cond<br/>主表加 mean±std 与明确加粗规则"]
    GB --> GC["Gate C (~30 min)<br/>修正 Table 3 / Fig.4 / 全文<br/>OAS Q10(42/72) / Q7(264/264) / 0/1320<br/>区分 Fixed-Shrinkage vs Fixed-Cov"]
    GC --> GD["Gate D (~1–2 h, 含 H7A3)<br/>H7A3 补烧 D=192 Q15Q7 & Q15Q15<br/>E8-Full 更名 E8-Val + 掉电表述降级<br/>全仓 SSOT 统一 + DS11139 + F412 流式方案"]
    GD --> P3["Phase P3 (待 F412ZG + INA219)<br/>F412ZG 256KB SRAM1 实板链接<br/>VCP 流式特征 + Tiny-DSCNN 端到端骨干<br/>INA219 活跃窗口能耗 + 英文定稿"]
```

---

## 1. Gate A：立即恢复 100% 离线 Host 可复现性（优先级：最高，0 GPU / 0 硬件成本）

| 编号 | 整改任务 | 涉及文件 | 具体改动 | 验收标准（DoD） |
| :---: | :--- | :--- | :--- | :--- |
| **`R2-A1`** | **拆分 3 份独立 Golden 头文件** | `scripts/export_v3_golden.py`<br>`firmware/tinyacl_mcu/tinyacl_v3_golden_d179_q7.h`<br>`firmware/tinyacl_mcu/tinyacl_v3_golden_d192_q7.h`<br>`firmware/tinyacl_mcu/tinyacl_v3_golden_d192_q15.h` | 1. 保留 `tinyacl_v3_golden.h` 为 `D=179/Q7` 默认文件（兼容 STM32CubeIDE）；<br>2. 生成并入库 3 份显式命名 golden 头文件（`d179_q7`、`d192_q7`、`d192_q15`），永不互相覆盖；<br>3. `test_host_bitexact.c` 通过 `#ifndef TINYACL_GOLDEN_HEADER` 支持 `-DTINYACL_GOLDEN_HEADER=\"...\"` 切换。 | 3 份 golden 与生成脚本命令同步入库，互不覆盖。 |
| **`R2-A2`** | **增加编译期维度与精度硬断言** | `firmware/tinyacl_mcu/test_host_bitexact.c`<br>`firmware/tinyacl_mcu/tinyacl_stm32_bench.c` | 加入强制 `#if` 校验：<br>`#if TINYACL_GOLDEN_D != TINYACL_MAX_D`（Host 测试）及 `#if TINYACL_GOLDEN_PROTO_BITS != TINYACL_PROTO_BITS` → `#error "..."`，彻底杜绝静默不匹配测试。 | 若任意配置传错 golden，编译期直接报错退出，绝不允许运行出假 PASS 或误导性 FAIL。 |
| **`R2-A3`** | **修复 `Makefile` 并归档全量离线复现日志** | `firmware/tinyacl_mcu/Makefile`<br>`docs/logs/host_gate_g4_all_raw.log` | 1. `test_d179`、`test_d192`、`test_d192_q15`、`test_bench_nowram`、`test_e8_val`、`test_all` 各自绑定精确 golden；<br>2. 在纯净环境下用 GCC 与 Clang 执行 `make test_all`（无需 Python）并将完整终端输出（含 `active D`、`golden proto`、`max_rel`、`state/ws`）归档至 `docs/logs/host_gate_g4_all_raw.log`。 | 审稿人 `git clone` 后直接运行 `make -C firmware/tinyacl_mcu test_all`，全部 5+ 目标 0 warnings 100% PASS。 |

---

## 2. Gate B：基线真实内存模型、同预算 `FeCAM-Q15`、MCU 系统基线回归与统计规范（本地 CUDA GPU ~15 分钟）

| 编号 | 整改任务 | 涉及文件 | 具体改动 | 验收标准（DoD） |
| :---: | :--- | :--- | :--- | :--- |
| **`R2-B1`** | **修复 `Deep SLDA` / `FeCAM` 内存模型（代码真实内存 vs 理论打包下界双轨透明）** | `src/tinyacl/utils/sram_estimator.py`<br>`paper_assets/tables/tables_auto.md`<br>`scripts/generate_paper_assets.py` | 1. 在 `sram_estimator.py` 中新增精确核算函数：`estimate_baseline_impl_sram()`，严格按 [baselines.py](../src/tinyacl/algorithms/baselines.py) 实际数据结构计算：<br>   - `Deep SLDA (Dense FP32)`: `195.5 / 273.5 KiB`（`D=179`, **OOM**；`D=192`: `219.4 / 307.0 KiB`）；<br>   - `Deep SLDA (Dense Q15/Q7)`: `80.5 / 158.5 KiB`（`D=179`）；<br>   - `FeCAM-Shared (Dense+Prec FP32)`: `320.6 / 398.7 KiB`（`D=179`, **OOM**）；<br>   - `FeCAM-PerClass (Dense+Prec FP32)`: `25.7–29.6 MB`（**100–115× OOM**，KWS 35w `10.35 MB`）；<br>2. 同时在表注与 `tables_auto.md` 附注列出“若套用本文打包下三角 + 无常驻逆矩阵 + Flash XIP W 后的理论下界（`134.0 / 212.1 KiB`）”，明确区分**实际代码内存**与**优化移植下界**；重算所有倍数（`3.9×` vs 原版 FP32 SLDA、`2.6×` vs 打包 FP32 SLDA、`1.6×` vs Dense Q15/Q7 SLDA）。 | 表格每一行均有清晰“存储形态 / W 部署假设”说明，与 `baselines.py` 代码 100% 对齐，Pareto 图（Fig.3）横坐标严格采用真实内存。 |
| **`R2-B2`** | **新增 `FeCAM-Shared (Q15/Q7)` 并统一补跑 MCU 系统基线与 `QA-Cond`** | `src/tinyacl/algorithms/baselines.py`<br>`scripts/run_p1_round2_patch.py`<br>`results_summary/p1_2_*.csv` | 1. 在 `FeCAMCL` 中新增 `cov_precision` / `proto_precision` 支持，在本地 CUDA GPU 上按与 P1 完全一致的 **3 随机类序（seeds 42/43/44）** 跑完：`FeCAM-Shared (Q15/Q7)`、`QA-Cond (Q15/Q7)`、`Light-EWC`、`Light-LwF`、`LifeLearner-Lite (64 KB)`、`TTE-SparseCL (25%)`（覆盖视觉 2×2、标准 `B50-Inc50`、音频 KWS）；<br>2. 在 `p1_2_kws_slda_fecam_summary.csv` 中将旧 bug 行 `Raw_Ridge_M=D_Q15 (42.93/40.80)` 显式标注为 `Raw_Ridge_LegacyBug_Deprecated`，主表统一读取 `p1_3` Clean 版本。 | FeCAM 拥有真正的 `<256 KB` 同预算量化臂；LifeLearner / TTE / EWC / LwF 与 QA-Cond 全部在统一 3 类序下可核查并纳入主表/附录。 |
| **`R2-B3`** | **主表全面补齐 `mean ± std` 与明确统计/加粗口径** | `scripts/generate_paper_assets.py`<br>`paper_assets/tables/table1/2/4.tex`<br>`paper_assets/tables/tables_auto.md` | 1. Tables 1 / 2 / 4 与 `tables_auto.md` 全面展示 `mean ± std`（LaTeX 双栏紧凑排版如 `64.56±4.3 / 50.74±0.0` 或将完整 `mean ± std` 与 95% CI 同步写入 `tables_auto.md` 与附录表）；<br>2. 表注明确写清：**① 仅在真实 `<256 KB` 可行量化方法中按 `Last Acc` 加粗最佳（并说明与次优差 `<1 std` 时属统计持平）；② “3 random class orderings on deterministic INT8 features”（非 3×3 训练 seed）；③ 统一标注全部方法基于冻结 INT8 特征（head-level），O-FSCIL† 另作简化说明。** | 彻底消除“0.01 pp 差值强行加粗”“3 类序冒充 3×3”与“只给 O-FSCIL 加 †”的争议。 |

---

## 3. Gate C：修正 OAS-only / Wigner 消融口径与命名冲突（~30 分钟）

| 编号 | 整改任务 | 涉及文件 | 具体改动 | 验收标准（DoD） |
| :---: | :--- | :--- | :--- | :--- |
| **`R2-C1`** | **精确修正 Table 3 / Fig.4 / 正文全部数学计数** | `scripts/generate_paper_assets.py`<br>`paper_assets/tables/table3_e4_bitwidth_and_g4.tex`<br>`paper_assets/figures/fig4_wigner_bitwidth_cliff.*`<br>`README.md`, `docs/phase2_stage_report.md` | 1. Table 3 caption 修正为：**two Vision tracks (30 + 30 = 60 tasks) + one Audio track (12 tasks) = 72 task solves per precision**；全 10 轨道 × 5 位宽总计为 **`0 / 1,320`**（全 10 轨道 `Q7` 为 `0 / 264` vs `OAS-only 264 / 264`）；<br>2. 严格区分 **Q7（普适必败：`264/264` 全 10 轨、`72/72` W8 CIL 三轨）** 与 **Q10（轨道依赖：`42/72` W8 CIL，其中 MV2 50%-Ov. 为 `0/30`，DSCNN Zero-Ov. `30/30`，Audio `12/12`）**；<br>3. 明确 `c_q=2.0` 是测试集合 `{0.5, 1, 2, 4}` 中的**最小安全整数因子**（`c_q=4.0` 亦 `0` 失败但过收缩掉点更多）；<br>4. 彻底删除“最高 Q15 / 不损 Q15”，正文与表格如实呈现 `Q15` 下 `Naive (50.76%)` 略高于 `QA-OAS (50.68%, -0.08 pp)`，以及 `QA-OAS` 相对 `Fixed-Shrinkage (1e-4)` 在三轨上的完整优势范围 **`+0.19 ~ +3.74 pp`**（含 MV2 `+0.19 pp`）。 | 表格、图注、正文与 `p1_1_oas_ablation_summary.csv` 全部 350 行逐字逐数 100% 吻合。 |
| **`R2-C2`** | **消除 `Fixed_SLDA_1e-4` 命名冲突** | `scripts/generate_paper_assets.py`<br>`paper_assets/tables/table3_*.tex`<br>`paper_assets/figures/fig4_*`<br>`docs/phase2_stage_report.md` | 将消融表与 Fig.4 中的 `Fixed_SLDA_1e-4` 统一更名为 **`Fixed-Shrinkage SLDA (1e-4, online cov)`**，与主表中的 **`Deep SLDA (Fixed-Cov, FP32)`** 彻底区分。 | 全仓不存在同名异义的 `Deep SLDA Fixed`。 |

---

## 4. Gate D：补齐 H7A3 `D=192 / Q15Q15` 真机覆盖、全仓 SSOT 统一与 F412 方案修订（~1–2 小时）

| 编号 | 整改任务 | 涉及文件 | 具体改动 | 验收标准（DoD） |
| :---: | :--- | :--- | :--- | :--- |
| **`R2-D1`** | **在现有 H7A3 上补测 `D=192 Q15/Q7` 与 `D=192 Q15/Q15`（闭环 `R-P2-3` DoD）** | `firmware/stm32h7a3_tinyacl/`<br>`docs/logs/h7a3_p2_d192_raw_20261215.log`<br>`docs/board_h7a3_results.md` | 利用 H7A3 Bank 2 现有的 **192 KB 槽位**（天然容纳 `134.3 KB` 与 `153.5 KB`），切换宏分别烧录 `D=192 Q15/Q7` 与 `D=192 Q15/Q15`（配 Gate A 独立 golden），记录真实 `arm-none-eabi-size`、`0xA5` 栈水位、DWT 时延、Bank-2 擦写耗时与 Gate G7a 误差（`<1e-4`），原始日志入库。 | H7A3 真机完整覆盖全部 3 组配置（`D=179 Q15/Q7`, `D=192 Q15/Q7`, `D=192 Q15/Q15`），此时 `R-P2-3` 才算真正 100% 销号！ |
| **`R2-D2`** | **`E8-Full` 更名为 `E8-Val` & 掉电表述精确降级** | `README.md`<br>`docs/board_h7a3_results.md`<br>`docs/phase2_stage_report.md`<br>`firmware/stm32h7a3_tinyacl/README.md` | 1. 统一更名为 **`E8-Val (Real-Feature 10-Task Head Validation: 2k/1k, seed-42 order, MV2)`**，显式声明仅作数值与持久化链路验证，不与主表 3 类序均值对比；<br>2. 统一将“掉电原子回滚”限定为“协议设计 + Host 撕裂写注入仿真 PASS + H7A3 跨硬件复位非易失恢复 PASS（物理写中途拉拔断电未测）”。 | 无任何文档将 2k/1k 单类序 head-level 包装成全量结果或宣称已完成硅片写中途物理断电测试。 |
| **`R2-D3`** | **全仓文档 SSOT 彻底统一与 8 处细节修错** | `README.md`, `paper_skeleton.md`, `experiment_matrix.md`, `docs/phase0_stage_report.md`, `docs/phase1_stage_report.md`, `docs/phase2_stage_report.md`, `docs/rectification_plan_20261215.md` | 1. 在 `phase0_stage_report.md` 与 `phase1_stage_report.md` 顶部加注 **`[HISTORICAL SNAPSHOT — SUPERSEDED BY docs/phase2_stage_report.md]`**，并删除/修正 `12/12` 与旧 `46.85/35.50` 矛盾表述；<br>2. 同步更新 `paper_skeleton.md` 与 `experiment_matrix.md` 至最新 P1+P2 真源；<br>3. 全仓修正 8 处具体细节：① `DS11581 → DS11139`（RM0402 保留）；② `MCUNetV2-M4 → STM32F412ZG（MCUNetV2 评测平台之一）`；③ 修正旧 plan 的 `memory.py → sram_estimator.py` 与 H7A3 地址 `0x08180000/0x081C0000 (192 KB)`；④ 统一 `.bss` vs `data+bss` 口径；⑤ 修正 E1 `INT8` 变化表述为 `-0.13 ~ +0.10 pp`（`|Δ| ≤ 0.13 pp`）；⑥ 修正 E0 旧 peak 口径标注；⑦ 明确 E0 Branch C CORe50 未执行；⑧ 在 `README.md` 给出**唯一现行文档导航表**。 | 全仓 `grep` 核验零残留 `DS11581`、`MCUNetV2-M4`、`12/12`、`memory.py`、旧 `46.85/35.50` 冲突。 |
| **`R2-D4`** | **修订 Phase P3 STM32F412ZG 1 MB Flash 架构（VCP 流式方案）** | `docs/phase2_stage_report.md`<br>`docs/rectification_plan_20261215.md`<br>`experiment_matrix.md` | 明确写入 F412ZG（1 MB Flash: `4×16 KB + 1×64 KB + 7×128 KB`, 32-bit `FLASH_TYPEPROGRAM_WORD`）的物理可行方案：<br>- **不再内置 539 KB `.rodata` 特征**，改为 PC 经 VCP UART 二进制帧流式灌入特征（`0 B` 特征占 Flash）；<br>- **`D=179 Q15/Q7`**（`120.1 KB` 槽）：单 128 KB 扇区/槽（Sectors 10/11 = 256 KB），余 `768 KB` 放固件 + 骨干；<br>- **`D=192 Q15/Q7` & `Q15/Q15`**（`131.2 / 149.9 KB` 槽）：双 128 KB 扇区/槽（Sectors 8–9 / 10–11 = 512 KB），余 `512 KB` 放固件 + `Tiny-DSCNN` INT8 骨干（80 KB）。 | F412ZG 1 MB Flash 预算精确到每个扇区且 100% 物理可装入，无任何超容假设。 |

---

## 5. Phase P3：主目标硬件终测与投稿冲刺（待 `NUCLEO-F412ZG` + `INA219` 到货）

仅在 **Gate A–D 全部 100% 闭环通过** 后进入 Phase P3：
1. **`R2-P3-1`（F412ZG 256 KB SRAM1 物理链接与三配置实测）**：移植 `tinyacl_flash_f4.{h,c}` + VCP 流式特征协议，在 `STM32F412ZGT6`（100 MHz M4F, `ORIGIN=0x20000000, LENGTH=256K`）实测 `D=179 Q15/Q7`、`D=192 Q15/Q7`、`D=192 Q15/Q15` 的 `.ld/.map`、`0xA5` 栈水位、100 MHz DWT 周期与真 Flash 擦写时间。
2. **`R2-P3-2`（端到端 CNN 骨干 + INA219 活跃能耗）**：集成 `Tiny-DSCNN` INT8 骨干（CMSIS-NN / TFLM，80 KB Flash），实测 **骨干特征提取 + TinyACL 更新/分类头推理** 端到端时延与内存叠加；断开 ST-Link 串接 `INA219` 测 $N=500\text{–}1000$ 活跃窗口能耗（`µJ/update`, `mJ/consolidate`, `µJ/infer`）。
3. **`R2-P3-3`（最终 SSOT 重生成与投稿定稿）**：运行 `generate_paper_assets.py` 填入 F412ZG + INA219 最终列，以 **“Quantization-Aware Streaming Second-Order Analytic Continual Learning on Sub-256 KB Bare-Metal Microcontrollers”** 为核心叙事，优先冲刺 **IEEE DATE / DAC / ICCAD**，完整端到端与能耗闭环后同步评估 **MLSys / ACM SenSys**。

---

## 6. 建议立即执行的顺序

1. **先立刻执行 Gate A（~15 分钟）**：彻底解决 `test_d192_q15` 当前离线 FAIL 的最高优先级红线；
2. **紧接着在本地 CUDA GPU 执行 Gate B + Gate C（~30 分钟）**：补齐真实基线内存模型、`FeCAM-Shared Q15/Q7`、MCU 系统基线、`QA-Cond`、Tables 1–4 的 `± std` 与 OAS 精确口径，并重新生成全套 Fig.1–4 与 Table 1–4；
3. **最后执行 Gate D（~30 分钟）**：在现有 H7A3 上补烧 `D=192 Q15/Q7` 与 `D=192 Q15/Q15` 并将全仓文档一次性对齐到唯一真源！
