# TinyACL v3.0 独立评审闭环台账（Review Audit Ledger — Rounds 1 → 6）

> **更新日期**：2026-12-21（`Gate R56-A/B/C/D3` + `Gate R3-C` 全部闭环；Round 1–4 原始文档已归档至 [`docs/archive/`](archive/README.md)）  
> **现行 SSOT 主报告**：[phase4_stage_report.md](phase4_stage_report.md) ｜ [phase3_stage_report.md](phase3_stage_report.md) ｜ **现行硬件报告**：[board_f412_results.md](board_f412_results.md)

---

## 1. 六轮独立评审演进总览

| 轮次与文档 | 评审聚焦点 | 阶段就绪度判断 | 核心整改推进 |
| :--- | :--- | :---: | :--- |
| **Round 1** ([`archive/review_report_20261215.md`](archive/review_report_20261215.md)) | 峰值 SRAM 漏算 Cholesky 工作区、“`<128 KB`”不成立、无真 Flash/XIP、缺 `Deep SLDA` 与 `OAS-only` 消融、旧数据不一致 | `B` (EDA) / `C+` (Sys) | 执行 Phase P0–P2：统一对称峰值 SRAM 公式、撤回 `<128 KB`、补齐 `Deep SLDA`/`FeCAM`/`OAS-only`/多类序/标准 B50、实现真实 H7A3 Bank-2 Flash XIP 与 `E8-Val`；纠正评审方对 F412 SRAM 非连续的误判 |
| **Round 2** ([`archive/review_report_round2_20261215.md`](archive/review_report_round2_20261215.md)) | 3 项 CRITICAL：Host Gate 5 目标离线不可复现（`test_d192_q15` FAIL）、基线内存与实现不符、OAS 消融计数夸大；“12/12 全胜”残留、F412 1 MB Flash 扇区映射、仅验证 `D=179` | `B−` (EDA) / `C+` (Sys) | 执行 Gate A–D：提交 3 份独立 Golden + `#error` 守卫 + 双编译器日志 PASS；建立 Actual Code / Packed LB 双轨 SRAM；修正 `42/72` / `72/72` / `0/1,320` 精确计数；补齐量化 `FeCAM-Shared` 与 5 种 MCU 基线；完成 H7A3 三配置硅验证 |
| **Round 3** ([`archive/review_report_round3_20261215.md`](archive/review_report_round3_20261215.md)) | 叙事与统计深度：跨精度比 Δ（M1）、“8/8 全胜”反弹（M2）、细节矛盾（M3）、Wigner 项未用于部署位宽（M4）、`c_q=2` 选择泄露（M5）、固定收缩仅测 `1e-4`（M6）、相对 Deep SLDA 增益来源（M7）、`O-FSCIL†` 说明（M8）、3 类序无统计方差（M9） | `B+` (EDA) / `B−` (Sys) | 执行 Gate R3-A/B/D：补齐 `Dense Q15/Q15` 基线与 `Q7/Q7` 行、112 组配对 McNemar+Bootstrap、10 折 LOTO & 2 折跨模态 CV、7 点固定收缩扫描、6 步增益拆解（Fig. 5 / Table 6）、`Tiny-DSCNN` 3 独立骨干种子（Table 7） |
| **Round 4** ([`archive/review_report_round4_20261216.md`](archive/review_report_round4_20261216.md)) | 复核 Round 3 产物并指出硬缺口：112 组未做 Holm 校正（§2.1）、缺 `Wigner-only` 与 `c_q=1.5`（§2.3）、`Q7/Q7` 定位与未测 WCET 警示（§2.4）、主比较统一与文献补检（§2.6–2.8）、2027 投稿窗口现实评估（§1） | 建议 **ESWEEK CODES+ISSS / ICCAD 2027** 或 **TCAD / TECS** | 完成 Holm 校正入表（Table 1/2/4）、补齐 `Wigner-only` 与 `c_q=1.5` 消融、完成 26 篇 2023–2026 文献综述初稿，并落地 Phase P3 `NUCLEO-F412ZG + INA219` Stage 1 & 2 |
| **Round 5 & Round 6（并行）** ([R5](review_report_round5_20261218.md) / [R6](review_report_round6_20261218.md)) | 审计 Phase P3 闭环快照，指出 3 项核心 CRITICAL 与 8 项 MAJOR 阻塞项 | **`A`（全部 P0+P1+D3 闭环，原审前为 `B+`）** | 制定 [review_response_round5_6_20261220.md](review_response_round5_6_20261220.md) 与 [rectification_plan_round5_6_20261220.md](rectification_plan_round5_6_20261220.md)；全部完成 **`Gate R56-A/B`（含 `E-1/E-2/E-3`）**、**`Plan B` C99 引擎**、**`Gate R3-C`（真板 `Q7/Q7 <128 KB` + WCET）**、**`Gate R56-C1~C4`（真注册/3×能耗/8KB栈/稠密对照）** 与 **`Gate R56-D3`**（总览见 [`phase4_stage_report.md`](phase4_stage_report.md)） |

---

## 2. 关键问题逐项闭环台账（Round 1 → Round 6）

| 轮次 & 严重度 | 问题摘要 | 当前状态 | 整改结果与可验证证据 |
| :---: | :--- | :---: | :--- |
| R1 CRITICAL | 峰值 SRAM 漏算 Cholesky 工作区、“`<128 KB`”主张不成立 | ✅ **已闭环** | [`sram_estimator.py#L188-L228`](../src/tinyacl/utils/sram_estimator.py#L188-L228) 对齐 C99 `sizeof`；全仓收回 `<128 KB` 并锚定 `<256 KB`（`127.8–162.5 KB`） |
| R1 CRITICAL | 无真实 NOR Flash 擦写/XIP 路径，`NO_W_RAM` 回退 Golden，缺 `Q15` 原型 | ✅ **已闭环** | [`tinyacl_v3.c#L575-L828`](../firmware/tinyacl_mcu/tinyacl_v3.c#L575-L828) 实现真双扇区 A/B 驱动 + 流式写 `W` + XIP 读取；三配置在 Host/H7A3/F412ZG 全 PASS |
| R1 CRITICAL | 主目标 `STM32F412ZG` 与 `INA219` 未实测 | ✅ **已闭环（Stage 1 & 2 微基准）** | [`board_f412_results.md`](board_f412_results.md) 与 `table8_f412_hardware_e2e.tex`（真实新词准确率与重复能耗在 `R56-C1/C2` 深化） |
| R2 CRITICAL | Host Gate 5 目标离线不可复现；基线 SRAM 口径与实现不符；OAS 消融计数夸大 | ✅ **已闭环** | 3 份独立 Golden + `#error` 守卫 + GCC/Clang 双编译器 PASS；Actual/Packed 双轨 SRAM；精确 `42/72`、`72/72`、`0/1,320` 计数 |
| R3 M1–M9 | 跨精度 Δ、“8/8 全胜”、`c_q` 选择、固定收缩扫描、增益拆解、3 骨干种子、配对检验 | ✅ **已闭环** | `r3_*_summary.csv`、`r3_paired_significance.csv`、`r3_multiseed_backbone_summary.csv` |
| R4 §2.1, §2.3 | 112 组 Holm 校正、`Wigner-only` 与 `c_q=1.5` 消融、2023–2026 文献综述初稿 | ✅ **已闭环** | `r4_wigner_only_and_cq15_summary.csv`、[`literature_review_2023_2026_key_works.md`](literature_review_2023_2026_key_works.md) |
| **R5 CRIT-1 / R5 M1 / R6 M7(1)** | Stage 2 W5 实为 2 样重复×24 并非 48 样本新关键词注册；缺片上端到端 CL 准确率 | ✅ **已闭环（`R56-A1 + R56-C1` 路线 B）** | 全仓止血后已于 F412ZG 跑通真片上原始语谱图 Base-15 + `yes/stop/left` 3 未见新词注册（`90.86%`, `N=1,050`, `100%` 匹配 PyTorch）与 Zero-20（`66.10%`, `N=1,000`, `99.7%` 匹配），详见 [`r56_f412_stage2_real_enroll_kws.csv`](../results_summary/r56_f412_stage2_real_enroll_kws.csv) |
| **R6 C1 / R5 M2** | Q15 精度归因自相矛盾；缺同调参固定 $\epsilon$ 强基线 | ✅ **已闭环（`R56-B1 + E-2 + E-3`）** | 9 点扫描 + 全 14 组 `Base-CV`（`r56_e3_full_base_cv_summary.csv`）+ 小样本 $N\sim D$ 双分离（`r56_e2_small_n_oas_ablation.csv`）+ 重构 Table 6 & Fig. 5，叙事转向跨位宽/跨阶段免调参 |
| **R6 C2, M2 / R5 M7** | Tracy–Widom 量级失当；A8 升级 P0 + 累积重量化界 + $\sqrt{D}$ 缩放 + 细网格 CV | ✅ **已闭环（`R56-B2/B3 + Plan B + R3-C`）** | `r56_a8_spectral_audit.csv`、`r56_a8_microbatch_audit.csv`、`r56_dim_scaling_audit.csv`、`r56_cq_fine_cv.csv`、`fig7` 与真板 `Q7/Q7` 200 微批实测（`0/20 vs 20/20`） |
| **R6 M1** | Q10 非单调异常与临界病态条件数分布 | ✅ **已闭环（`R56-B4`）** | `r56_deterministic_ablation_cond.csv`（单环境 CPU IEEE-754 重跑确认 0 例单调违背，并附完整条件数与谱余量分位数） |
| **R5 M3 / R6 M5** | 减法重构动机与 Deep SLDA 关系澄清 & 流式 LDA 定位 | ✅ **已闭环（`R56-A3`）** | 降格 `E0c` 为教科书单遍充分统计量反例（`e0c_subtraction_vs_welford_summary.csv` 入库），明确承认 Deep SLDA 用 Welford 并标定为定点流式 LDA |
| **R5 M4 / R6 M3** | INA219 单次捕获不确定度、`161 mW` 异常、`exact` 与 `0.25%` 过强 | ✅ **已闭环（`R56-A4 + R56-C2`）** | `r56_ina219_uncertainty_budget.csv` + `r56_f412_ina219_repeat_summary.csv`（$n=3$ 独立冷复位重复，轮间 CV `0.07–0.50%`，合成 Type-A+B U95 入表） |
| **R5 M5** | `888 B` 栈水印仅覆 Stage 1，Stage 2 单帧 `5,968 B` | ✅ **已闭环（`R56-A4 + R56-C3`）** | 零 `.bss` 栈帧瘦身将全部应用 `.su` 压至 `≤1,736 B`（精确维持 `158.50 KB`），入口全 8 KB 栈 `0xA5` 实测峰值 **`2,328–2,384 B`**（裕量 `>5.8 KB`） |
| **R5 M6 / R6 M4** | Table 4 加粗与检验端点错配；Table 7 “21/21”与跨精度列 | ✅ **已闭环（`R56-A5 + E-1`）** | 补跑 `All-100` 配对检验使 Table 4 严绑 `Novel-50`；Table 7 扩充为双架构 **15 独立骨干**（9 `Tiny-DSCNN` + 6 `MV2-Tiny` `E-1`），同精度差值列 + `0/1,242` 失败 |
| **R6 M6 / R5 m10** | 缺 F412ZG 板上稠密 `Deep SLDA` 时延与能耗对照 | ✅ **已闭环（`R56-C4`）** | 全稠密 $L$ 链接器 OOM (`+10,064 B`)；借用打包工作区的混合稠密 `194.20 KB`（`+35.7–72.6 KB`）+ $n=3$ DWT/INA219 对照入表 Table 8 |
| **R6 M8 / R5 m12** | Q15 下 Wigner 项不活跃与 `R3-C` (`Q7/Q7` 固件) 边界 | ✅ **已闭环（`Plan B + Gate R3-C`）** | `TINYACL_COV_BITS=7` 与 `QA-OAS-Cum (+4 B)` 合入 C99 固件并上 `F412ZG` 硅实测（`121.65 KB < 128 KB`，单扇区 `95.9 mJ`，200 微批 `0/20 vs 20/20` WCET） |
| **R5 m1–m17 / R6 Minor 1–6** | 记号 $\|S\|_{\max}$、删 CMSIS-NN 预测、原始日志勘误隔离、SSOT 拆分、e0c 入库、文献核验与归档 | ✅ **已闭环（`R56-A6 + R56-D3`）** | [`docs/logs/ERRATA.md`](logs/ERRATA.md)、`e0c_subtraction_vs_welford_summary.csv`、`docs/archive/` 归档、[`paper_assets/references_r56_verified.bib`](../paper_assets/references_r56_verified.bib)（12 篇最小核心 + 10 篇基石/同伴全网核验）与 Tag `v3.1-r56-verified` |
