# TinyACL v3.0 第一轮评审整改执行方案（Rectification Plan — Round 1, Archived）

> **[ARCHIVED / SUPERSEDED BY ROUND 2]** 本文件为第一轮评审整改方案留档；最新第二轮闭环台账与精确技术口径（含双轨 SRAM、OAS `0/1,320`、H7A3 三配置硅验证、`E8-Val` 及 STM32F412ZG `DS11139` 1 MB Flash 方案）请一律以 [`rectification_plan_round2_20261215.md`](rectification_plan_round2_20261215.md) 为准。

> **制定日期**：2026-12-15  
> **问题来源**：[review_report_20261215.md](review_report_20261215.md)  
> **逐条回复**：[review_response_20261215.md](review_response_20261215.md)  
> **整改目标**：按 **P0（止血与统一口径）→ P1（决定性消融与统计合规）→ P2（C99 固件与真实 Flash/E8 闭环）→ P3（F412ZG + INA219 终测与投稿）** 四个阶段逐项销号，建立“代码 → 原始数据 → 自动生成图表/文档”单一事实真源，使论文具备硬核软硬协同顶会（DATE / DAC / ICCAD / MLSys / SenSys）投稿就绪度。

---

## 0. 阶段依赖总览与实时销号台账

| 阶段 | 工单覆盖 | 当前状态（2026-12-15 更新） | 关键验收证据 |
| :---: | :--- | :---: | :--- |
| **Phase P0** | `R-P0-1 ~ R-P0-5` | ✅ **100% 完成** | 统一 Peak SRAM 公式、`e0_verdict.json`、E1 同 ckpt 复验、H7A3 原始日志与 `results_summary/` 入库（commit `5b8502b`） |
| **Phase P1** | `R-P1-1 ~ R-P1-4` | ✅ **100% 完成** | `OAS-only (c_q=0)` Q7 **72/72 失败 vs `QA-OAS (c_q=2)` 0/72**；补齐 `Deep SLDA` + `FeCAM` + 视觉多类序 3-Seed + 标准 `B50-Inc50` + 音频 KWS 3-Seed + `Raw Ridge` 归因审计；Fig.1–4 & Table 1–4 一键重生成 |
| **Phase P2** | `R-P2-1 ~ R-P2-4` | ✅ **100% 完成（含 H7A3 真机 2 轮实测闭环）** | `.bss` 降至 **`119.80 KB`**（`0 B` W-RAM）、`0xA5` 栈水位 **`864 B`**、Bank-2 真 Flash（`erase 55.3 ms / prog 167.9 ms / err=0`）、10 任务真实 CIFAR-100 `E8-Full` **`AIA 66.80% vs 66.79%`, `Last 46.20% vs 46.20%`**（原始日志：`docs/logs/h7a3_p2_serial_raw_20261215.log`） |
| **Phase P3** | `R-P3-1 ~ R-P3-3` | ⏳ **待硬件到货** | `NUCLEO-F412ZG (256 KB SRAM1) + INA219` 终测与英文投稿定稿 |

```mermaid
flowchart LR
    P0["Phase P0 (1 天，本地立即可做)<br/>统一 Peak SRAM 口径<br/>撤回 <128KB / 修复文档矛盾<br/>H7A3 工程与原始日志入库"] --> P1["Phase P1 (1–2 天，本地/GPU)<br/>生死消融 OAS-only (cq=0)<br/>补 Deep SLDA & FeCAM 基线<br/>多类序 3-seed + 标准 B50-Inc50"]
    P1 --> P2["Phase P2 (2–3 天，C99 + H7A3)<br/>真实双扇区 Flash 驱动<br/>修 NO_W_RAM 预测路径<br/>C99 新增 Q15Q15 + D=192<br/>H7A3 真实特征流 E8-Full"]
    P2 --> P3["Phase P3 (待硬件到货)<br/>NUCLEO-F412ZG .map + 栈水位<br/>INA219 活跃窗口能耗 E7<br/>一键重生成全部图表 + 英文成稿"]
```

---

## 1. Phase P0：红线止血、内存口径统一与单一真源清理（优先级：最高，立即可执行）

> **本阶段原则**：在跑任何新实验前，先 100% 消除文档中的过度声明、内部数据矛盾与代码统计 Bug，确保仓库里每一行对外可见的数据都诚实、自洽、可复核。

| 编号 | 整改项 | 涉及文件 | 具体改动内容 | 验收标准（DoD） |
| :--- | :--- | :--- | :--- | :--- |
| **`R-P0-1`** | **修复 Peak SRAM 统计公式（核心 CRITICAL）** | `scripts/run_e2_v3_main_table.py`<br>`scripts/run_kws_v3.py`<br>`src/tinyacl/utils/sram_estimator.py`<br>`scripts/generate_paper_assets.py` | 1. 统一所有方法（含 TinyACL 与全部基线）峰值内存公式：<br>`peak_kb = state_kb + max(forward_arena_kb, solver_workspace_kb) + 8.0(stack) + 5.0(HAL)`；<br>2. 明确写入各配置精确 `solver_workspace_kb`：`D=179` 为 `65.03 KB`，`D=192` 为 `74.62 KB`；<br>3. 对现有 `results/` CSV 同步产出统一口径重算结果并重新渲染 Fig. 2、Fig. 3、Table 1、Table 2。 | `D=192, K=100` 正确显示 `~143.7 KB (Q15Q7)` / `~162.5 KB (Q15Q15)`；`D=192, K=35` 正确显示 `~130.8 KB`；全部基线与 TinyACL 开销口径 100% 对称。 |
| **`R-P0-2`** | **一键化图表与 Markdown 表格同步，消除手抄错误** | `scripts/generate_paper_assets.py`<br>`docs/phase1_stage_report.md`<br>`docs/phase0_stage_report.md` | 1. 扩充 `generate_paper_assets.py`，自动生成 `paper_assets/tables/*.md` 与 `*.tex`，彻底取代手抄；<br>2. 修复 `phase1_stage_report.md` §2.4 E4 表与当前 3-seed CSV 的全部不一致数字（`50.16/50.08`, `50.00/49.99`, `15.17→21.16`）；<br>3. 在 `phase0_stage_report.md` §2.1 明确标注旧 `tiny_dscnn` 94.18% 为 `base_classes=4` 4 类子集测试，撤回 `INT4 2.95 pp` 结论并指向全 10 类 `88.13% / 60.92%`。 | 脚本输出与 `phase1_stage_report.md`、LaTeX 主表、原始 CSV 逐位一致，零手抄差异。 |
| **`R-P0-3`** | **全仓口径降噪与精确措辞统一** | `README.md`<br>`paper_skeleton.md`<br>`experiment_matrix.md`<br>`paper_assets/README_ASSETS.md`<br>`docs/board_h7a3_results.md` | 1. **撤回全部“严格 `<128 KB`”表述**，统一为 **`<256 KB` SRAM**；<br>2. “双扇区 Flash 已验证”降级为“协议头与内存态 CRC32 已验证，真 Flash 驱动开发中”；<br>3. `predict_one` 0.203 ms 明确标为 **head-only 分类头推理**；H7A3 E8 标为 **Gate G7a（合成特征 Bit-Exact 冒烟测试）**；<br>4. 统一修正 6 处学术措辞：`zero-tuning` → `no per-dataset tuning (fixed c_q=2)`；`Cholesky 崩溃` → `initial Cholesky failure / jitter-fallback`；`Wigner 定理` → `quantization noise-floor stability analysis`；`FP32 Upper` → `FP32 Reference`；`strictly dominates Pareto` → `extends the Pareto frontier`；`MCUNetV2-M4` → `STM32F412ZG (256 KB contiguous SRAM1, no CCM, DS11139/RM0402)`；<br>5. 同步更新过期骨架与实验矩阵至当前最新数字，将 E0 定位收敛为“固定线性 RP + `<256 KB` 预算下的实证动机”。 | 全仓 `grep` 检查无残留 `<128 KB`（作为主结论）、`zero-tuning`、`FP32 Upper`、`MCUNetV2-M4` 或过期 `3.1× / 24.76%` 数字。 |
| **`R-P0-4`** | **修复 `Makefile`、E1 评估口径与 E0 自动裁决** | `firmware/tinyacl_mcu/Makefile`<br>`scripts/run_e1_pretrain.py`<br>`scripts/run_e0_kill_gate.py` | 1. `Makefile` 显式拆分 `test_d179`、`test_d192`、`test_d192_q15` 目标并与 README 命令 100% 对齐；<br>2. `run_e1_pretrain.py` 改为保存验证集最佳或对**最终落盘的同一个 checkpoint**统一评估 FP32 / INT8 / INT4，并写个 30 行小脚本重评本地 5 个已有 `.pt` 的严格同口径 FP32 精度；<br>3. `run_e0_kill_gate.py` 增加基于 `e0_kill_gate.yaml` 阈值的自动裁决函数并输出 `e0_verdict.json`。 | `make test_d179` 与 `make test_d192` 均零警告 PASS；5 个 `.pt` 同口径 FP32/INT8/INT4 落盘；`e0_verdict.json` 可复现生成。 |
| **`R-P0-5`** | **证据入库与原始日志可复核** | `.gitignore`<br>`docs/logs/h7a3_serial_raw_20261215.log`<br>`results_summary/` | 1. 将 H7A3 真机完整构建 `arm-none-eabi-size` + ST-LINK + 两次 VCP 原始串口输出固化保存至 `docs/logs/h7a3_serial_raw_20261215.log`；<br>2. 将各实验精简版 `summary_mean_std.csv` / `*.json`（体积 `<200 KB`，不含大 `.pt`）同步复制至 `results_summary/` 并纳入 Git 追踪；<br>3. 将 `firmware/stm32h7a3_tinyacl/`（忽略 `Release/` 与可重生成的 `tinyacl_v3_golden.h` 或附生成命令）与整改文档推送 GitHub。 | 外部评审人 `git clone` 后无需重新训练即可直接比对全部主表 CSV、H7A3 串口原始日志与 C99 源码。 |

---

## 2. Phase P1：决定性算法消融、核心基线补齐与协议合规（优先级：高，决定论文立论）

> **本阶段原则**：在本地 PyTorch 环境（或短时 GPU）优先跑出最关键的 **`OAS-only (c_q=0)` 生死消融** 与 **`Deep SLDA` 主基线**，用客观数据一锤定音。

| 编号 | 整改项 | 涉及文件 | 具体实验设计 | 验收标准（DoD） |
| :--- | :--- | :--- | :--- | :--- |
| **`R-P1-1`** | **【生死消融】`OAS-only (c_q=0)` 与 $c_q$ 敏感性扫描** | `scripts/run_e2_v3_main_table.py`<br>`scripts/run_kws_v3.py`<br>（新增 `scripts/run_p1_oas_ablation.py`） | 在视觉（`MV2 B50` + `DSCNN Zero-Overlap`，W8 & W4，3 seeds）与音频（`KWS Zero-Overlap`，**补齐 3 seeds `42/43/44`**）上，全位宽（`FP32/Q15/Q12/Q10/Q7`）同台对比：<br>① `Naive_a2e-5`<br>② **`OAS-only (c_q=0)`**<br>③ `QA-OAS (c_q=0.5, 1, 2, 4)`<br>记录 **初始 Cholesky 失败次数 / 重试次数 / 最终 Last Acc ± std**。 | 产出完整对比表；依据客观结果明确 Wigner 项的真实贡献边界（若 `OAS-only` 在 Q10/Q7 仍失败则坐实核心贡献；若无失败则诚实调整立论）。 |
| **`R-P1-2`** | **【决定性基线】实现并评测 `Deep SLDA` 与 `FeCAM`** | `src/tinyacl/algorithms/baselines.py`<br>`scripts/run_e2_v3_main_table.py`<br>`scripts/run_kws_v3.py` | 1. 严格复现 **Deep SLDA（Hayes & Kanan, CVPRW 2020）**：`plastic` 在线流式协方差更新 + `fixed` 协方差对照，同时评测其 `FP32` 原版与 `Q15/Q7` 定点化版本（记录初始分解失败率与精度）；<br>2. 复现 **FeCAM（Goswami et al., NeurIPS 2023）**（类内协方差收缩 + 余弦相似度 + Tukey 幂变换），统一在冻结 INT8 骨干与同等状态字节下跑完视觉 2×2 + 音频 KWS。 | 主表纳入 `Deep SLDA (FP32 & Q15)` 与 `FeCAM`，清晰量化 TinyACL 在定点稳定性（无相消/低位宽防失败）、零调参与内存占用上的净优势。 |
| **`R-P1-3`** | **音频 `Raw Ridge` 崩盘归因诊断** | `scripts/run_p1_kws_ridge_diag.py` | 在 Speech Commands v2（B15-Inc20 & Zero-Overlap）上对 `Raw Ridge` 扫 $\lambda \in \{10^{-2}, 10^{-1}, 1, 10, 100, 500\}$ 并对比有无 L2 特征归一化 / 类别均衡加权。 | 明确回答 `40.80%` 崩盘中有多少来自类别不平衡、多少来自 $\lambda$ 尺度失配，杜绝草率归因。 |
| **`R-P1-4`** | **视觉多类序 3-Seed 重跑与标准 `B50-Inc50` 协议补测** | `src/tinyacl/data/continual_streams.py`<br>`scripts/run_e2_v3_main_table.py` | 1. 修改任务流构造，使 `seeds=[42, 43, 44]`（建议扩至 5 seeds）生成**互不相同的随机类别排列顺序**，重跑视觉 2×2 主表并报告真实类序均值 ± 标准差；<br>2. 将原 `base_classes=0` 设定更名为 `50%-Overlap 10-Task CIL`，并新增 **标准 `B50-Inc50`（Task 0 一次性学习 50 个 Base 类，后续 10×5 增量）** 对照表；<br>3. 所有主表重实现基线统一加注 `(head-only)`，附录公开含 `QA-Cond` 在内的全部方法变体。 | 产出真实反映任务序方差的新版 Table 1 与标准 B50-Inc50 对照表；审稿人不再质疑类序固定或协议名不符。 |

---

## 3. Phase P2：C99 裸机引擎补完与 H7A3 真实 Flash + E8-Full 闭环（优先级：高，本地硬件即可执行）

> **本阶段原则**：无需等待 F412ZG 到货，直接在现有 **NUCLEO-H7A3ZI-Q** + Host GCC/Clang 上先把全部软件工程短板补齐，做到“F412ZG 一到货仅换 BSP 即可 1 天出终版数据”。

| 编号 | 整改项 | 涉及文件 | 具体工程实现 | 验收标准（DoD） |
| :--- | :--- | :--- | :--- | :--- |
| **`R-P2-1`** | **实现真实双扇区 A/B Ping-Pong Flash 驱动** | `firmware/tinyacl_mcu/tinyacl_flash_hal.h`<br>`firmware/tinyacl_mcu/tinyacl_v3.{h,c}`<br>`firmware/stm32h7a3_tinyacl/Core/Src/tinyacl_flash_h7.c` | 1. 定义极简 3 函数 Flash HAL 抽象：`flash_erase_sector(bank)`、`flash_program(addr, data, len)`、`flash_read_ptr(addr)`；<br>2. Host 端提供 `tinyacl_flash_sim.c`（模拟 0xFF 擦除、编程与掉电恢复检测）；<br>3. H7A3 端使用 Flash Bank 2 两个 192 KB 槽位（实际落地 `0x08180000` / `0x081C0000`，各 `24×8 KB`）调用 `HAL_FLASHEx_Erase` / `HAL_FLASH_Program` 完成真实 `State + W` 双扇区写入、复位后读回与 CRC32 校验，并计时 Flash 擦写开销。 | H7A3 真机串口输出 `Flash Bank A/B erase+program+readback+CRC32 PASS` 及真实擦写 ms 时延；模拟断电切换上一有效扇区回滚通过。 |
| **`R-P2-2`** | **彻底修复 `TINYACL_BENCH_NO_W_RAM` 预测路径** | `firmware/tinyacl_mcu/tinyacl_stm32_bench.c`<br>`firmware/tinyacl_mcu/test_host_bitexact.c` | 1. 删除 `w_target != NULL ? w_target : TINYACL_GOLDEN_W_COLS` 的假回退；<br>2. `NO_W_RAM` 模式下，`bench_emit_col` 将每列 `w_c` 真实写入 Flash W 槽位（Host 写入模拟 Flash 缓冲，STM32 写入真实 Flash 地址）；<br>3. `tinyacl_predict_one` 直接传入 Flash XIP 基址，使用**本次片上刚刚学到的 `W`** 与 golden logits 比对。 | Host 与 H7A3 在 `-DTINYACL_BENCH_NO_W_RAM` 下均通过 `max_rel_err < 1e-4`、`top1 = 32/32`，且零引用 `TINYACL_GOLDEN_W_COLS` 参与预测；H7A3 `.bss` 实测下降 `71,600 B`（降至 `~123 KB`）。 |
| **`R-P2-3`** | **C99 引擎新增 `Q15Q15` 模式与 `D=192` 全覆盖** | `firmware/tinyacl_mcu/tinyacl_v3.{h,c}`<br>`scripts/export_v3_golden.py`<br>`firmware/tinyacl_mcu/Makefile` | 1. 新增编译宏 `#ifndef TINYACL_PROTO_BITS`（默认 `7`，支持 `15`），实现 `C_q15[K][D]` 打包存取与解量化；<br>2. 扩展 `export_v3_golden.py` 支持导出 `--proto-bits 7|15` 与 `--feat-dim 179|192`；<br>3. Host Gate G4 与 H7A3 实测覆盖 3 组配置：`D=179 Q15Q7`、`D=192 Q15Q7`、`D=192 Q15Q15`，并实测 `0xA5A5A5A5` 栈涂色水位线（Peak Stack Bytes）。 | 三组配置在 GCC/Clang 与 H7A3 均 `0 warnings` 通过 Bit-Exact 验收，输出精确 `.map` + 栈水位线表。 |
| **`R-P2-4`** | **落地真实特征流 `E8-Full`（非合成特征）** | `scripts/export_real_stream_e8.py`<br>`firmware/stm32h7a3_tinyacl/`（串口二进制帧协议） | 1. 从真实 INT8 冻结骨干（`Tiny-DSCNN` CIFAR-100 / KWS）提取完整 10 任务训练/测试特征，通过 PC Python 脚本经 VCP 串口分块流式灌入 H7A3（或选子集打包入 H7A3 2 MB Flash 剩余空间直接脱机跑）；<br>2. MCU 端顺序执行全部 10 个任务的 `update_batch → consolidate → Flash 写入 → 全历史测试集预测`，串口回传每任务真实 `Acc_t`、`AIA`、`Last Acc` 与 PyTorch 逐任务对比差。 | H7A3 真机跑通真实数据 10 任务闭环，板端 `AIA / Last Acc` 与 PyTorch 仿真差 `< 0.1 pp`，彻底取代合成冒烟作为 E8 正式证据。 |

---

## 4. Phase P3：主目标板终测（F412ZG + INA219）与投稿定稿（待硬件到货）

| 编号 | 整改项 | 交付内容 | 验收标准（DoD） |
| :--- | :--- | :--- | :--- |
| **`R-P3-1`** | **NUCLEO-F412ZG（256 KB 连续 SRAM1）真机 E5/E6/E8** | 将 Phase P2 已验证完毕的 `firmware/tinyacl_mcu/` 移植至 `NUCLEO-F412ZG`（Cortex-M4F @ 100 MHz，`ORIGIN=0x20000000, LENGTH=256K`），开启 `-DTINYACL_BENCH_NO_W_RAM` 编译烧录 `D=179 Q15Q7` 与 `D=192 Q15Q7/Q15Q15`。 | 输出完整 `.ld`、`.map`、`arm-none-eabi-size`、栈水位线（严格 `<256 KB`）、100 MHz DWT 周期、真实 Flash 擦写时间与 E8-Full 一致性。 |
| **`R-P3-2`** | **端到端骨干延迟 + INA219 活跃窗口能耗（E7）** | 1. 集成 `Tiny-DSCNN` INT8 骨干（CMSIS-NN / TFLM）测得**骨干前向 + 分类头推理**端到端延迟；<br>2. 断开 ST-Link 跳帽，串接 INA219 于 `IDD` 测量 $N=500\text{–}1000$ 次活跃窗口平均能耗（`µJ / sample_update`、`mJ / consolidate`、`µJ / inference`），诚实标注仅测活跃动态能耗而非 µA 休眠电流。 | 完整填充论文 Sec. 5.4（F412ZG 主目标列 + H7A3 跨核对照列）。 |
| **`R-P3-3`** | **单一真源一键重生成全套资产 + 英文成稿预审** | 运行 `generate_paper_assets.py` 重生成最终版 Fig. 1–4 & Table 1–4；按 `intro-drafter` → `paper-writer` → `pre-submission-reviewer` 完成英文论文与投稿自检。 | 零手抄误差、全部实验结论与证据 1:1 严格对齐，就绪投稿（首选 **IEEE DATE / DAC / ICCAD**，完整数据到位后同步评估 **MLSys / ACM SenSys**）。 |

---

## 5. 推荐立即启动顺序（无需等待硬件）

1. **今天先完成 Phase P0（`R-P0-1 ~ R-P0-5`）**：立刻修正峰值 SRAM 公式与文档矛盾，提交 H7A3 工程、原始串口日志和汇总 CSV 至 GitHub（**0 算力成本，立即可销号 50%+ 评审问题**）；
2. **紧接着在本地跑 `R-P1-1`（`OAS-only (c_q=0)` 生死消融）与 `R-P1-2`（`Deep SLDA` 基准）**：利用本地已同步的 5 个 `.pt` 权重与 PyTorch 环境提取一次特征缓存后，数分钟内即可跑出决定论文立论的消融真相；
3. **随后在现有 H7A3 上执行 Phase P2（`R-P2-1 ~ R-P2-4`）**：把真 Flash 驱动、`NO_W_RAM` 修复、`Q15Q15` 固件和真实特征流 `E8-Full` 一次性在硅片上打穿。
