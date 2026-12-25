# TinyACL v3.0 第四阶段综合报告（Phase P4：Rounds 5–6 全整改、`E-1/E-2/E-3` 补测与 `NUCLEO-F412ZG` 终版硅验证全闭环）

> **报告日期**：2026-12-21（**第四阶段 `Phase P4` 全部技术与投前工单闭环完成**：`Gate R56-A`、`Gate R56-B`、补充实验 `E-1 / E-2 / E-3`、`Plan B` C99 引擎升级、`Gate R3-C`、`Gate R56-C1~C4` 真板硅验证与 **`Gate R56-D3`（历史归档 + 12 篇最小核心文献全网核验 BibTeX + Tag `v3.1-r56-verified`）** 均 100% 验收通过）  
> **报告定位**：汇总并验收第四阶段（2026-12-20 至 2026-12-21）围绕第五、六轮审阅报告（[`review_report_round5_20261218.md`](review_report_round5_20261218.md)、[`review_report_round6_20261218.md`](review_report_round6_20261218.md)）完成的全部理论、统计、固件与物理硬件闭环工作，并给出 Colab `E-1`（`MV2-Tiny` 3 独立骨干种子）数据的完整程序化核验审计。  
> **数据与审计原则**：每一项精度、方差、字节数、周期数、功耗与失败计数均严格溯源至 git 追踪的 `results_summary/*.csv`、`docs/logs/*` 与 C99/Python 源码；全篇通过 [`scripts/run_r56_doc_audit.py`](../scripts/run_r56_doc_audit.py) 红线措辞与相对链接自动化核验。

---

## 0. 执行摘要与第四阶段总闭环判定

第四阶段（Phase P4）以“彻底清零第五、六轮评审全部 `3` 项 Critical 与 `8` 项 Major 阻塞项，打通理论、C99 固件、跨架构多骨干种子与 256 KB 物理 MCU 端到端硅验证闭环”为核心目标。通过 7 个连续可追溯的里程碑提交（`1933022` → `c47b55c` → `569e3e5` → `901620f` → `2fdd126` → `de64c10` → `0f04a54`，并经 Round 7 声明一致性终审修补 `R7-1 ~ R7-6`），累计新增 **19 份** Phase 4 统计/硬件汇总 CSV（`results_summary/r56_*.csv` 与 `e0c_*.csv`）、**18 份** `NUCLEO-F412ZG + H7A3/INA219` 逐字串口与功耗日志（`docs/logs/f412_*`），并全部同步至论文 **Fig. 1–7** 与 **Table 1–8**。

| Phase 4 里程碑 / Gate | 对应核心提交 | 核心产出与验收数据 | 闭环状态 |
| :--- | :---: | :--- | :---: |
| **`Gate R56-A`（止血与统计修复）** | `1933022` | 路线 A 文案止血、Table 4 双终点对齐（`r56_std_b50_last_paired_significance.csv`）、Table 7 同精度重排、`e0c` 入库（`60/90 → 0/90`）、`INA219` 误差预算、原始日志勘误隔离（[`ERRATA.md`](logs/ERRATA.md)）、自动化红线/断链审计脚本 | ✅ **PASS** |
| **`Gate R56-B`（A8 误差分解与归因闭环）** | `1933022` | A8 全 1,056 步四路谱分解（单步中位比 `0.984–0.987×`、累积中位比 `1.48–1.86×`）、推出累积重量化经验缩放模型 **`QA-OAS-Cum (+4 B, 保守固定 c_q'=1.0)`**（1,056 步中位比 `0.985–1.006×`、范围 `0.94–6.55×`；$T=500$ 微批 `emp/cum 3.8–4.2×` 仍 PASS；跨模态 `a2v 0/960` vs `v2a 5/96 @ 0.75`）达成 `0/1,056` 经验初始失败、$\sqrt{D}$ 缩放斜率 `0.49–0.52` ($R^2\ge 0.997$)、单环境确定性 `0` 例单调性违背、重构 Fig. 4–7 & Table 3/6 | ✅ **PASS** |
| **补测 `E-2` & `E-3`（双分离与全量 Base-CV）** | `c47b55c` | `E-2` 小样本 $N\sim D$ 消融证实去 OAS 暴跌 `-17.52 ~ -33.02 pp`、去 Wigner 在 Q7 失败 `15/20–40/50`；`E-3` 全 14 组 `Base-CV` 证实跨位宽崩溃（`12/12–30/30` 失败）与 Q15 跨阶段漂移（`-1.98 ~ -4.64 pp`） | ✅ **PASS** |
| **补测 `E-1`（Colab T4 `MV2-Tiny` 3 种子）** | `de64c10` | 6 个独立 `MV2-Tiny` 骨干（`seeds {42, 101, 202}`）经程序化核验 `0` 重算误差、`seed-42` 跨机误差 `0.00–0.05 pp`；合入两段式 **Table 7**（与 9 个 `Tiny-DSCNN` 合计 **15 独立骨干**，全 12 组 `3/3` 领先默认 `1e-4` SLDA，合计 **`0/1,242`** 次初始失败） | ✅ **PASS（本文 §1 详审）** |
| **`Plan B`（裸机 C99 引擎与双板镜像）** | `569e3e5` | `tinyacl_v3.{h,c}` 原生合入 `TINYACL_COV_BITS={7,15}` 与 `QA-OAS-Cum (+4 B sum_delta2)`；4 份累积 Golden（含 `d192_q7q7`）；新增 `test_q7_cum_stress.c`；GCC 16.2 + Clang 23.1 **8 目标 + 3 负例 0 warnings**；STM32 F412/H7A3 32 对象构建 + 8 扇区守卫 0 warnings | ✅ **PASS** |
| **`Gate R3-C`（真板 `Q7/Q7 <128 KB SRAM` + 本流最大时延）** | `2fdd126` | `F412ZG` `D=192 Q7/Q7` 静态 RAM **`121.65 KB < 128 KB`**（SRAM 级满足；全镜像 Flash `758.56 KB > 512 KB`）、单 128 KB 扇区提交 **`1.83 s / 95.9±2.1 mJ`（-47.2% 能耗）**；200 微批 KWS Zero-20 实测 `QA-OAS-Cum` **`0/20`** 重试（本流最大 `281.8 ms`, `AIA 68.62%`）vs `OAS-only` `20/20`（`87` 重试，最大 `341.5 ms`，同类别数最高 `+53.5%`） | ✅ **PASS** |
| **`Gate R56-C1~C4`（低数据真注册/3×能耗/8KB栈/稠密对照）** | `2fdd126` | **C1 路线 B（低数据单轮部署演示，`32–48` 语段/词；修订 DoD 为 1 轮 3 新词 + 20 词 Zero-20）**：Base-15 (`96.0%→95.0%`) + `yes/stop/left` 3 未见新词注册（`17.16–17.34 s`/词），冷启动后分层子集 `N=1,050` 达 **`90.86%`**（新词均值 `85.33%`，**`100.00%` 匹配同协议 PyTorch**）；Zero-20 `N=1,000` 达 **`66.10%`**（与全量主表 `76.62%` 约 `10.5 pp` 差值源于训练量差异；`99.70%` 匹配同协议 PyTorch，`0` 重试）。**C2**：`n=3` 冷复位 INA219 轮间 CV `0.07–0.50%`。**C3**：`build_d192_q15` 全部应用 `.su ≤ 1,736 B`，全 8 KB 栈实测峰值 **`2,328–2,384 B`**（`+0 B .bss`）。**C4**：全稠密 `Deep SLDA` 链接 **OOM `+10,064 B`**，混合稠密 `194.20 KB`（`+35.7–72.6 KB`，固定 $\epsilon$ 不含 OAS 遍历） | ✅ **PASS** |
| **`Gate R56-D3`（投前归档、文献核验与发版）** | `v3.1-r56-verified` | 14 份 Round 1–4 与 Phase 0–2 历史文档归档至 [`docs/archive/`](archive/README.md)；独立全网核验 12 篇最小核心 + 4 篇同伴 + 6 篇基石文献（修正 `Scott & Tůma` 与 `Chan 1983` 著录），导出 [`paper_assets/references_r56_verified.bib`](../paper_assets/references_r56_verified.bib)；推送远端并打里程碑 Tag `v3.1-r56-verified` | ✅ **PASS** |

**整体成熟度判定**：经第四阶段全套补测、真板硅验证及 Round 7 声明与资产一致性终审（`R7-1 ~ R7-6` 全部口径对齐），TinyACL v3.0 达到 **`A−` 级审稿就绪状态**，可进入 **ESWEEK 2027 (CODES+ISSS) / ICCAD 2027 / IEEE TCAD** 英文成稿阶段（可选增量：F412 C1 `3×3` 多词序重复、或针对 F411RE 512 KB Flash 的裁剪 head-only Q7 扩展）。

---

## 1. Colab `E-1`（`MV2-Tiny` 3 独立骨干种子）程序化核验报告

### 1.1 实验协议与复现元数据

- **执行脚本与目标**：[`scripts/run_r56_e1_mv2_multiseed.py`](../scripts/run_r56_e1_mv2_multiseed.py) 在 Google Colab T4 GPU 上补齐 `MobileNetV2-Tiny`（`w=0.35`, `264,520` 参数, `D=179`）的 **3 个独立骨干预训练随机种子 `{42, 101, 202}`**，覆盖 2 组预训练任务（`CIFAR-10` 全 10 类预训练与 `CIFAR-100` Base-50 预训练，共 **6 个独立骨干**：`seed-42` 复用既有已验证权重，`seeds 101 & 202` 全新训练 4 个 120-epoch 骨干，`lr=0.05`, `weight_decay=5e-4`, `batch_size=128`）。
- **严格隔离与确定性约束**：`Base-50` 类划分锁定 `split_seed=42`（仅改变网络初始化与 SGD 轨迹）；增量流使用标准规范类序 `order_seed=42`；所有二阶线性代数求解（含 Cholesky、OAS、Wigner、`Base-CV`）严格禁用 TF32 并在确定性 CPU IEEE-754 FP32 上完成。
- **入库真源文件**：[`results_summary/r56_e1_mv2_multiseed_raw.csv`](../results_summary/r56_e1_mv2_multiseed_raw.csv)（165 行，12.7 KB）与 [`results_summary/r56_e1_mv2_multiseed_summary.csv`](../results_summary/r56_e1_mv2_multiseed_summary.csv)（55 行，6.3 KB）。

### 1.2 四项自动化程序化审计结果（100% PASS）

对下载并入库的 `raw.csv` 与 `summary.csv` 执行 4 项独立脚本核验，全部通过：

| 核验维度 | 核验内容与方法 | 实测结果 | 判定 |
| :--- | :--- | :--- | :---: |
| **1. 结构与完整性** | 检查场景×协议、种子、方法笛卡尔积覆盖率、重复键、NaN/Inf 与任务步数 | `5` 场景×协议 × `3` 种子 `{42, 101, 202}` × `11` 方法 = 精确 **`165`** 条原始记录、**`55`** 条汇总记录；`0` 重复、`0` NaN/Inf；任务数精确匹配（CIL/Si-Blurry = `10`、`std_b50_inc50` = `11`）；`Novel-50` 指标完整填充 | ✅ **PASS** |
| **2. 原始→汇总精确重算** | 由 `raw.csv` 独立重算 `aia_mean/std`、`last_acc_mean/std`、三组 `delta_mean/min`、`wins_vs_slda/fecam` 与 `init_fail_total`，逐格比对 `summary.csv` | **`mismatches = 0`**，全部 8 个聚合数值列 **`max_rounding_err = 0.0000`**，全部胜场比与失败计数完全一致 | ✅ **PASS** |
| **3. 跨机一致率核验（Colab T4 `seed-42` vs 本地 Windows E-3 SSOT）** | 将 Colab `seed-42` 原始输出与本地 Windows 运行的 [`r56_e3_full_base_cv_summary.csv`](../results_summary/r56_e3_full_base_cv_summary.csv)（同 `seed-42` 权重、3 类序均值）逐格交叉比对（共 25 对） | 1. 全部 **20 对非 `Base-CV` 方法**（`DeepSLDA Q15/Q15`、`QA-OAS Q15/Q15`、`QA-OAS-Cum Q15/Q15`、`QA-OAS-Cum Q7/Q7`）偏差均在 **`0.00–0.05 pp`**（`max \|diff\| = 0.05 pp`），证实 Colab T4 与本地 Windows 权重/特征/量化 100% 一致；<br>2. 固定首任务的 `Base-CV`（`mv2_zero`、 `std_b50_inc50`）偏差仅 **`0.00–0.04 pp`**；<br>3. `mv2_50ov CIL`（`-0.67 pp`: `49.57 vs 50.24`）与 `Si-Blurry`（`-0.38 pp`: `50.17 vs 50.55`）的 `Base-CV` 差值经溯源完全源于 **`Base-CV` 对 Task-0 类划分的 50× 敏感性**（本地 E-3 三类序分别选出 `eps_cv = 1e-3 / 2e-5 / 1e-4` 与 `3e-4 / 5e-6 / 5e-6`，而 Colab 固定 `order_seed=42` 正对应 `1e-3` 与 `3e-4`） | ✅ **PASS** |
| **4. 零初始失败与跨架构汇总核验** | 统计全部 TinyACL 变体（含 Q7/Q7 仿真）在 `MV2-Tiny`（6 骨干）与 `Tiny-DSCNN`（9 骨干，[`r3_multiseed_backbone_summary.csv`](../results_summary/r3_multiseed_backbone_summary.csv)）上的初始 Cholesky 失败总数 | `MV2-Tiny` TinyACL：`0 / 765`（全 11 方法 `0 / 1,683`）；`Tiny-DSCNN` TinyACL：`0 / 477`；**双架构 15 个独立骨干合计 `0 / 1,242` 初始失败** | ✅ **PASS** |

### 1.3 `MV2-Tiny` 逐种子完整明细表（`seeds 42 / 101 / 202`）

下表直接提取自 [`r56_e1_mv2_multiseed_raw.csv`](../results_summary/r56_e1_mv2_multiseed_raw.csv) 与 [`r56_e1_mv2_multiseed_summary.csv`](../results_summary/r56_e1_mv2_multiseed_summary.csv)，展示 5 组 `MV2-Tiny` 场景×协议在 3 个独立骨干种子上的逐种子 `Last Acc (%)`、3 种子均值±标准差、平均遗忘率（`Fgt`）及与同精度基线的配对差值：

| 场景 × 协议（`MV2-Tiny`, $D=179$） | 方法 | `seed 42` | `seed 101` | `seed 202` | **3 种子 `Last ± std`** | `AIA ± std` | 均值 `Fgt` | `Δ vs SLDA` (`wins`) | `Δ vs FeCAM` (`wins`) | `Δ vs Base-CV` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`mv2_zero` · CIL**<br>*(CIFAR-10 → 100, 零重叠)* | `DeepSLDA Q15/Q15 (1e-4)` | `18.65` | `18.89` | `18.12` | `18.55 ± 0.39` | `28.99 ± 0.85` | `11.96` | `0.00` | `+1.14` (`3/3`) | `-0.99` |
| | `DeepSLDA Base-CV Q15/Q15` | `19.62` | `19.99` | `19.02` | `19.54 ± 0.49` | `30.17 ± 1.23` | `12.33` | `+0.99` (`3/3`) | `+2.13` (`3/3`) | `0.00` |
| | `FeCAM-Shared Q15/Q15` | `17.72` | `17.42` | `17.09` | `17.41 ± 0.32` | `27.79 ± 0.54` | `12.01` | `-1.14` (`0/3`) | `0.00` | `-2.13` |
| | `TinyACL QA-OAS-Cum Q7/Q7` *(sim)* | `18.18` | `18.51` | `17.55` | `18.08 ± 0.49` | `28.44 ± 0.90` | `12.03` | `-0.47` (`0/3`) | `+0.67` (`3/3`) | `-1.46` |
| | **`TinyACL QA-OAS-Cum Q15/Q15`** | **`19.54`** | **`19.89`** | **`19.11`** | **`19.51 ± 0.39`** | **`30.10 ± 1.10`** | `12.35` | **`+0.96` (`3/3`)** | **`+2.10` (`3/3`)** | `-0.03` |
| **`mv2_zero` · Si-Blurry**<br>*(模糊边界增量, 零重叠)* | `DeepSLDA Q15/Q15 (1e-4)` | `18.65` | `18.90` | `18.12` | `18.56 ± 0.40` | `18.85 ± 0.61` | `0.64` | `0.00` | `+1.14` (`3/3`) | `-1.05` |
| | `DeepSLDA Base-CV Q15/Q15` | `19.62` | `20.00` | `19.21` | `19.61 ± 0.40` | `20.82 ± 0.82` | `1.70` | `+1.05` (`3/3`) | `+2.20` (`3/3`) | `0.00` |
| | `FeCAM-Shared Q15/Q15` | `17.73` | `17.42` | `17.09` | `17.41 ± 0.32` | `17.32 ± 0.38` | `0.42` | `-1.14` (`0/3`) | `0.00` | `-2.20` |
| | `TinyACL QA-OAS-Cum Q7/Q7` *(sim)* | `18.17` | `18.14` | `17.39` | `17.90 ± 0.44` | `18.31 ± 0.73` | `0.95` | `-0.66` (`0/3`) | `+0.49` (`3/3`) | `-1.71` |
| | **`TinyACL QA-OAS-Cum Q15/Q15`** | **`19.54`** | **`19.86`** | **`19.09`** | **`19.50 ± 0.39`** | **`20.43 ± 0.88`** | `1.39` | **`+0.94` (`3/3`)** | **`+2.08` (`3/3`)** | `-0.11` |
| **`mv2_50ov` · CIL**<br>*(CIFAR-100 B50 → 100, 同域)* | `DeepSLDA Q15/Q15 (1e-4)` | `50.44` | `50.46` | `50.33` | `50.41 ± 0.07` | `69.64 ± 0.19` | `12.58` | `0.00` | `-0.11` (`1/3`) | `+0.94` |
| | `DeepSLDA Base-CV Q15/Q15` | `49.57` | `49.62` | `49.23` | `49.47 ± 0.21` | `69.43 ± 0.16` | `11.63` | `-0.94` (`0/3`) | `-1.05` (`0/3`) | `0.00` |
| | `FeCAM-Shared Q15/Q15` | `50.77` | `50.22` | `50.57` | `50.52 ± 0.28` | `69.55 ± 0.39` | `12.37` | `+0.11` (`2/3`) | `0.00` | `+1.05` |
| | `TinyACL QA-OAS-Cum Q7/Q7` *(sim)* | `50.23` | `50.42` | `50.15` | `50.27 ± 0.14` | `69.63 ± 0.28` | `12.29` | `-0.14` (`0/3`) | `-0.25` (`1/3`) | `+0.79` |
| | **`TinyACL QA-OAS-Cum Q15/Q15`** | **`50.72`** | **`50.75`** | **`50.39`** | **`50.62 ± 0.20`** | **`69.58 ± 0.20`** | `12.81` | **`+0.21` (`3/3`)** | `+0.10` (`1/3`) | **`+1.15`** |
| **`mv2_50ov` · Si-Blurry**<br>*(模糊边界增量, 同域)* | `DeepSLDA Q15/Q15 (1e-4)` | `50.43` | `50.45` | `50.33` | `50.40 ± 0.06` | `60.85 ± 0.13` | `2.06` | `0.00` | `-0.11` (`1/3`) | `+0.15` |
| | `DeepSLDA Base-CV Q15/Q15` | `50.17` | `50.34` | `50.24` | `50.25 ± 0.09` | `60.85 ± 0.16` | `1.65` | `-0.15` (`0/3`) | `-0.27` (`1/3`) | `0.00` |
| | `FeCAM-Shared Q15/Q15` | `50.76` | `50.22` | `50.57` | `50.52 ± 0.27` | `59.91 ± 0.19` | `1.08` | `+0.11` (`2/3`) | `0.00` | `+0.27` |
| | `TinyACL QA-OAS-Cum Q7/Q7` *(sim)* | `50.18` | `50.05` | `50.05` | `50.09 ± 0.08` | `60.77 ± 0.09` | `2.03` | `-0.31` (`0/3`) | `-0.42` (`0/3`) | `-0.16` |
| | **`TinyACL QA-OAS-Cum Q15/Q15`** | **`50.76`** | **`50.75`** | **`50.41`** | **`50.64 ± 0.20`** | **`60.81 ± 0.13`** | `2.23` | **`+0.24` (`3/3`)** | `+0.12` (`1/3`) | **`+0.39`** |
| **`mv2_50ov` · `Std B50-Inc50`**<br>*(Last / **Novel-50**)* | `DeepSLDA Q15/Q15 (1e-4)` | `38.95` | `39.13` | `39.46` | `39.18 ± 0.26` | `48.80 ± 0.34` | `7.51` | `0.00` | `-0.31` (`0/3`) | `+3.68` |
| | `DeepSLDA Base-CV Q15/Q15` | `35.33` | `35.52` | `35.66` | `35.50 ± 0.17` (`N50: 32.47±0.21`) | `45.86 ± 0.19` | `6.96` | `-3.68` (`0/3`) | `-3.99` (`0/3`) | `0.00` |
| | `FeCAM-Shared Q15/Q15` | `39.60` | `39.04` | `39.83` | `39.49 ± 0.41` | `49.28 ± 0.50` | `7.67` | `+0.31` (`2/3`) | `0.00` | `+3.99` |
| | `TinyACL QA-OAS-Cum Q7/Q7` *(sim)* | `38.08` | `38.21` | `38.65` | `38.31 ± 0.30` (`N50: 35.67±0.36`) | `48.24 ± 0.29` | `7.64` | `-0.87` (`0/3`) | `-1.18` (`0/3`) | `+2.81` |
| | **`TinyACL QA-OAS-Cum Q15/Q15`** | **`39.99`** | **`40.04`** | **`40.26`** | **`40.10 ± 0.14` (`N50: 37.75±0.22`)** | **`49.56 ± 0.29`** | `7.61` | **`+0.92` (`3/3`)** | **`+0.61` (`3/3`)** | **`+4.60`** |

### 1.4 核验发现与双架构 15 骨干总汇（Table 7）

1. **全 15 独立骨干稳健性成立**：将 `E-1`（6 个 `MV2-Tiny` 骨干，5 组评估）与既有 `R3-D1`（9 个 `Tiny-DSCNN` 骨干，7 组评估）合并写入两段式 [`table7_multiseed_backbone.tex`](../paper_assets/tables/table7_multiseed_backbone.tex) 后，在 **全部 12 组场景×协议评估**上，`TinyACL Q15/Q15`（及 `QA-OAS-Cum`）相对同精度默认 `1e-4 Deep SLDA` 均达到 **`3/3` 种子全领先**（每组最小差值均严格为正），合计 **`0 / 1,242`** 次初始 Cholesky 失败（注意：单组 $n=3$ 不宣称非参数符号检验显著性，仅作跨初始化一致性报告）。
2. **`Base-CV` 分布偏移坍塌在 3 种子上 100% 复现**：在零重叠 `mv2_zero` 上，`Base-CV` 与免调参 `QA-OAS-Cum` 基本持平（差 `-0.03 / -0.11 pp`）；但在含预训练基类到新类偏移的场景中，`Base-CV` 在全部 3 个独立骨干上系统性退化——`mv2_50ov CIL` 落后 **`-1.15 pp`**（`3/3` 种子）、`mv2_50ov Si-Blurry` 落后 **`-0.39 pp`**（`3/3` 种子）、`Std B50-Inc50` `Last` 暴跌 **`-4.60 pp`**（`Novel-50`: `32.47±0.21 vs 37.75±0.22`，暴跌 **`-5.28 pp`**，`3/3` 种子），且 `E-3` 交叉核验进一步揭示 `Base-CV` 对 Task-0 10 类随机划分存在 50× 参数波动。
3. **诚实保留同域 `FeCAM-Shared` 持平边界**：在同域 `mv2_50ov CIL / Si-Blurry` 上，`QA-OAS-Cum Q15/Q15` 均值为 `+0.10 / +0.12 pp`，逐种子仅 `1/3` 领先（`seed-101` 胜 `+0.53 pp`，`seed-42` `-0.05 / 0.00 pp`，`seed-202` `-0.18 / -0.16 pp`），与主表 Table 1 的 **Holm 统计持平**结论高度自洽；而在零重叠 `mv2_zero`（`+2.10 / +2.08 pp`, `3/3`）与 `Std B50-Inc50`（`+0.61 pp`, `3/3`）上保持全种子领先，且始终相对稠密布局节省 `31.1–35.8 KB` SRAM。

---

## 2. 理论闭环、归因重构与补充消融总览（`Gate R56-A/B` + `E-2` + `E-3`）

第四阶段在纯确定性 CPU IEEE-754 环境下彻底闭合了 Round 6 提出的全部核心理论与归因质疑（完整数据支撑见 [`phase3_stage_report.md`](phase3_stage_report.md) §1–§2 及以下真源 CSV）：

| 理论 / 消融子项 | 核心脚本与真源 CSV | 关键实证指标 | 解决的评审核心关切 |
| :--- | :--- | :--- | :--- |
| **A8 1,056 步四路谱分解与 `QA-OAS-Cum`** | [`run_r56_gate_b_suite.py`](../scripts/run_r56_gate_b_suite.py)<br>[`r56_a8_spectral_audit.csv`](../results_summary/r56_a8_spectral_audit.csv) | 单步误差中位比 `0.984–0.987×`（最大 `1.040×`）；顺序 $T$ 步累积放大中位比 `1.48–1.86×`（最大 `11.0×`）；在线标量 `sum_delta2`（**+4 B**）构成累积重量化经验缩放模型（非严格数学上界），1,056 步中位比回归 **`0.985–1.006×`**（全量范围 **`0.94–6.55×`**），在保守固定 $c_q'=1.0$ 下达成 **`0 / 1,056`** 经验初始失败 | 闭合 `R6 C2` / `R5 M7` / `R7-2`：用完整谱分解与中位/极值透明口径取代旧 Tracy–Widom 解释 |
| **微批压测 $T \in \{10, 100, 500\}$** | [`r56_a8_microbatch_audit.csv`](../results_summary/r56_a8_microbatch_audit.csv) | `T=100/500` 时旧单步界 $c_q=2.0$ 在 Q10 & Q7 全部失效（实测扰动达单步界 `13.1–54.8×`），而 **`QA-OAS-Cum (c_q'=1.0)` 在 Q15/Q10/Q7 全部 PASS**（诚实披露 $T=500$ 下 `emp/cum` 达 `3.8–4.2×`，由真实协方差正性与 OAS 缓冲保持零失败） | 证明累积模型在高频微批流式场景的必要性并诚实披露低估边界 |
| **受控合成 $\sqrt{D}$ 缩放与细网格 CV** | [`r56_dim_scaling_audit.csv`](../results_summary/r56_dim_scaling_audit.csv)<br>[`r56_cq_fine_cv.csv`](../results_summary/r56_cq_fine_cv.csv) | $D\in\{64,128,192,256,384\}$ 双对数拟合斜率 **`0.4900–0.5178`**（$R^2\ge 0.997$，紧贴理论 `0.50`）；`QA-OAS-Cum` 在 10/10 LOTO 与跨模态 `a2v` ($T=4\to 10$) 全选 **`1.0`** (`0/960` 失败)，而跨模态 `v2a` 选 `0.75` 时有 **`5/96`** 失败（支持直接固定保守值 $c_q'=1.0$） | 闭合 `R6 M2` / `R7-2`：验证 $\sqrt{D}$ 标度律并双向透明报告 CV 结果 |
| **单环境确定性单调性与 $\kappa$ 分布** | [`r56_deterministic_ablation_cond.csv`](../results_summary/r56_deterministic_ablation_cond.csv) | 全 10 轨 × 4 位宽严格满足 `fail(QA-OAS) <= fail(Wigner-only)`（**`0` 例单调性违背**）；解释 `c_q=1.0` 病态解导致精度坍塌；选定 `QA-OAS-Cum` 将全部求解维持在良态区间（Q10/Q7 $\kappa_{\text{p50}}\in[84,1075]$，Q15 $\in[292,6822]$） | 闭合 `R6 M1`：彻底消除跨环境导致的 `2/30 vs 3/30` 异常 |
| **`E-3` 全 14 组无泄漏 `Base-CV` 归因** | [`run_r56_e2_e3_supplements.py`](../scripts/run_r56_e2_e3_supplements.py)<br>[`r56_e3_full_base_cv_summary.csv`](../results_summary/r56_e3_full_base_cv_summary.csv) | 实证固定 $\epsilon$ 双重不可移植性：(1) Q15→Q7 迁移失败 `12/12–30/30`；(2) Q15 内跨阶段漂移掉点 **`-4.64 pp`**（MV2 Std B50）、**`-1.98 pp`**（DSCNN Std B50）、**`-4.35 pp`**（KWS 35w SiB）；`QA-OAS-Cum` 在全 14 组 × 3 精度 **0 初始失败** | 闭合 `R6 C1` / `R5 M2`：将叙事诚实转向“跨数据集/跨位宽/跨阶段免调参” |
| **`E-2` 小样本 $N\sim D$ 双分离消融** | [`r56_e2_small_n_oas_ablation.csv`](../results_summary/r56_e2_small_n_oas_ablation.csv) | 去 OAS（`Wigner-Cum_only`）在小样本 $N\sim D$ 暴跌 **`-17.52 ~ -33.02 pp`**（$\kappa$ 升至 `19,329–109,144`）；去 Wigner（`OAS-only`）在 Q7 失败 **`40/50`**（DSCNN）与 **`15/20`**（KWS）；双项协同 `QA-OAS-Cum` 全区间 0 失败 | 证明 OAS（小样本统计正则）与累积 Wigner（定点底噪正则）两项缺一不可 |
| **Table 4 双终点 & E0c 减法反例** | [`r56_std_b50_last_paired_significance.csv`](../results_summary/r56_std_b50_last_paired_significance.csv)<br>[`e0c_subtraction_vs_welford_summary.csv`](../results_summary/e0c_subtraction_vs_welford_summary.csv) | Table 4 仅对实测 `Novel-50` 终点加粗并如实披露 `All-100` Holm 持平；E0c 降格为定点设计空间反例（`60/90 → 0/90`），明确与 `Deep SLDA` 原生 Welford 区分 | 闭合 `R5 M5/m5` 与 `R6 M3/M4` |

---

## 3. 裸机 C99 引擎升级与双编译器回归（Plan B + STM32 双板镜像）

为将理论突破 `QA-OAS-Cum` 与半 SRAM `Q7/Q7` 落地至真实嵌入式二进制（提交 `569e3e5`），完成以下纯 C99 底层重构与双编译器门控：

1. **统一零 `malloc` 定点核心（[`firmware/tinyacl_mcu/tinyacl_v3.h`](../firmware/tinyacl_mcu/tinyacl_v3.h)、[`tinyacl_v3.c`](../firmware/tinyacl_mcu/tinyacl_v3.c)）**：
   - 新增编译期宏 `TINYACL_COV_BITS`（支持 `15` 与 `7`，对应 `int16_t` / `int8_t` 打包下三角散度存储）与 `TINYACL_USE_CUM_WIGNER`（默认 `1`，在 `tinyacl_state_t` 仅追加 **`+4 B`** `float sum_delta2` 标量，每次重量化累加 $\Delta_{S,t}^2$，零自由参数 $c_q'=1.0$）；
   - 保留 8 步有界几何重试回退兜底（不宣称对抗最坏情况绝对零失败），并同步更新 [`src/tinyacl/utils/sram_estimator.py`](../src/tinyacl/utils/sram_estimator.py) 对齐 `+4 B` 状态结构。
2. **双编译器离线回归与累积压测（[`docs/logs/host_gate_g4_all_raw.log`](logs/host_gate_g4_all_raw.log)）**：
   - 重新生成 4 份独立累积 Golden 头文件（`d179_q7`, `d192_q7`, `d192_q15`, 新增 **`d192_q7q7`** `rel_err = 9.39e-7`），全部含编译期 `#error` 维度/位宽守卫；
   - 新增 [`firmware/tinyacl_mcu/test_q7_cum_stress.c`](../firmware/tinyacl_mcu/test_q7_cum_stress.c)（精确 $D=192$ `3×64` Walsh–Hadamard + `3×3` Householder 正交混合微批流 `T=200×8`），在纯 C99 宿主机直接复现 `OAS-only` `3` 重试、`Single-Shot c_q=2.0` `2` 重试、**`QA-OAS-Cum (c_q'=1.0)` `0` 重试**；
   - **GCC 16.2 + Clang 23.1 双编译器**：全部 **8 个测试目标 + 3 个负向编译期拦截守卫** `0 errors, 0 warnings` 100% PASS。
3. **STM32 双板镜像同步**：同步更新 [`firmware/stm32f412_tinyacl/`](../firmware/stm32f412_tinyacl) 与 [`firmware/stm32h7a3_tinyacl/`](../firmware/stm32h7a3_tinyacl) 工程镜像，执行 **32 个 ARM GCC 目标对象构建 + 8 项 F412 Flash 扇区守卫**，全部 `0 warnings` 通过。

---

## 4. `NUCLEO-F412ZG + H7A3/INA219` 终版真板硅验证闭环（`Gate R3-C` & `Gate R56-C1~C4`）

第四阶段在主目标 256 KB 连续 SRAM 平台 `NUCLEO-F412ZG`（`STM32F412ZGT6 @ 100 MHz`, SN `066BFF485671664867144117`）与独立外置电流表 `NUCLEO-H7A3ZI-Q + INA219`（`0.100 Ω`, `0.10 mA/LSB`, 8× 平均，串接 `JP5 IDD`，`PD14` 硬件触发）上完成全部 5 项硬件门控（提交 `2fdd126`，逐配置完整日志与分析见 [`docs/board_f412_results.md`](board_f412_results.md)，对应论文 [`table8_f412_hardware_e2e.tex`](../paper_assets/tables/table8_f412_hardware_e2e.tex)）：

### 4.1 跨配置真板实测总览（静态 RAM、算子耗时、$n=3$ 重复能耗与 Flash 提交）

| 实测配置（`F412ZG @ 100 MHz`, Release `-O3`, `0 B` 堆, `0 B` W-RAM XIP） | 静态 RAM（含 8 KB 栈） | 全 8 KB 栈峰值 | `batch(48)` 每样耗时 / 能耗 | `consolidate` 耗时 / 能耗 | 100 类 XIP 预测 / 能耗 | Blocking Flash A/B 提交 | 对应真源 CSV / 日志 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`D=179, Q15/Q7`** (`MV2-Tiny`) | **`124.15 KB`** | `888 B` *(S1)* | `2.90 ms` / `205±3 µJ` | `355 ms` / `24.3±0.3 mJ` | `0.776 ms` / `81.4±2.1 µJ` | `1×128 KB`: `1.88 s / 99.0±2.1 mJ` | [`board_f412_results.md`](board_f412_results.md) |
| **`D=192, Q15/Q7`** (`Tiny-DSCNN`) | **`139.75 KB`** | `888 B` *(S1)* | `3.50 ms` / `253±3 µJ` | `392 ms` / `27.4±0.4 mJ` | `0.830 ms` / `94.1±1.3 µJ` | `2×128 KB`: `2.99 s / 187±4 mJ` | [`board_f412_results.md`](board_f412_results.md) |
| **`D=192, Q15/Q15`**（旗舰 + Stage 2, $n=3$） | **`158.50 KB`** *(CNN `+0 B`)* | **`2,384 B`** *(裕量 `5,808 B`)* | `3.45 ms` / `251±4 µJ` | `408 ms` / `28.0±0.4 mJ` | `0.831 ms` / `96.5±1.3 µJ` | `2×128 KB`: `3.04 s / 182±4 mJ` | [`r56_f412_ina219_repeat_summary.csv`](../results_summary/r56_f412_ina219_repeat_summary.csv) |
| **`D=192, Q7/Q7`**（**`Gate R3-C <128 KB`**） | **`121.65 KB` (`<128 KB`)** | **`2,336 B`** *(裕量 `5,856 B`)* | `3.32 ms` / `249±3 µJ` | `360 ms` / `24.3±0.3 mJ` | `0.757 ms` / `82.2±1.1 µJ` | **`1×128 KB`: `1.83 s / 95.9±2.1 mJ` (-47%)** | [`r56_f412_r3c_q7_wcet.csv`](../results_summary/r56_f412_r3c_q7_wcet.csv) |
| **`Dense Deep SLDA Q15/Q15`**（**`Gate R56-C4`**, $n=3$） | **`194.20 KB`** *(全稠密 $L$: **OOM `+10,064 B`**)* | — | `3.22 ms` / `222±3 µJ` | `345 ms` / `23.9±0.3 mJ` | 同 Flash-XIP 头 | — | [`f412_dense_slda_full_oom_linker.txt`](logs/f412_dense_slda_full_oom_linker.txt) |

### 4.2 五项硅验证门控核心结论

1. **`Gate R3-C`（真板 `Q7/Q7 <128 KB SRAM` 单扇区 + 200 微批本流最大时延实测，[`r56_f412_r3c_q7_wcet.csv`](../results_summary/r56_f412_r3c_q7_wcet.csv)）**：
   - 将状态体积压缩至 `38.04 KB`，整机静态 RAM **`121.65 KB < 128 KB`**（满足 128 KB SRAM 级预算；注：完整镜像含 `Tiny-DSCNN` 与 A/B 双槽共占 `758.56 KB` Flash，超出 `F411RE` `512 KB` Flash，不宣称全镜像直接运行于 F411RE），持久化压缩为单 128 KB Flash 扇区，提交耗时从 `3.04 s` 降至 **`1.83 s`**（`-40%`）、能耗从 `182 mJ` 降至 **`95.9±2.1 mJ`**（**`-47.2%`**）；
   - 在 `F412ZG` 真片上以 200 个 8 样本微批运行 KWS Zero-20 流：保守固定 **`QA-OAS-Cum (c_q'=1.0)`** 实现 **`0 / 20`** 次重试（P50 `245.8 ms`, 本流最大 `281.8 ms`, `AIA 68.62%`），同板对照 **`OAS-only`** 触发 **`20 / 20`** 次重试（累计 `87` 次、单步最多 `5` 次，本流最大增至 `341.5 ms`，同类别数下最高增加 **`+112.2 ms / +53.5%`**，`AIA 68.03%`）。至此 **C2 已拥有真机硅验证闭环**。
2. **`Gate R56-C1`（路线 B：低数据真片上原始语谱图 KWS 注册与 Zero-20 端到端准确率，[`r56_f412_stage2_real_enroll_kws.csv`](../results_summary/r56_f412_stage2_real_enroll_kws.csv)、[`r56_f412_stage2_zero20_e2e_acc.csv`](../results_summary/r56_f412_stage2_zero20_e2e_acc.csv)）**：
   - 经 VCP 传入原始 `32×32×3` `int8` 语谱图，全链路在 `F412ZG` 片上完成 `Tiny-DSCNN INT8` 前向 + `TinyACL Q15/Q15 QA-OAS-Cum` 更新 + A/B 提交 + **RAM 擦空冷启动恢复** + 不相交官方测试子集片上推理（**零测试样本参与任何更新**；注：采用低数据协议 `32–48` 语段/词与单轮固定顺序，与全训练集主表 Table 2 的 `76.62%` 不可直接等同，`100%/99.7%` 匹配率是相对同一低数据协议下的 PyTorch 参考）；
   - **Base-15 + 3 未见新词注册（1 轮固定顺序）**：Base-15 初始头 `96.00%` → 依次以每词 `48` 条独立官方训练语段顺序注册 `yes`（`17.16 s`）、`stop`（`17.34 s`）、`left`（`17.16 s`）→ 冷启动后分层测试子集 `N=1,050`（`600 Base-15 + 450 Novel`）取得 **`90.86%`**（Base-15 保持 `95.00%`，3 新词均值 **`85.33%`**：`yes 89.3%`, `stop 84.0%`, `left 82.7%`，**`1,050/1,050 = 100.00%` 精确匹配同协议 PyTorch**，`0` 重试）；
   - **全 4 任务 KWS Zero-20 端到端（低数据 32 条/词）**：20 个骨干未见词增量流冷启动后 `N=1,000` 独立测试子集达 **`AIA 67.19% / Last 66.10%`**（同协议 PyTorch `66.10%`，**`997/1,000 = 99.70%` 逐条匹配**，`0` 重试；与 Table 2 `76.62%` 的 `~10.5 pp` 差距来自训练量而非 C99 数值误差）。
3. **`Gate R56-C2`（$n=3$ 独立冷复位重复能耗与合成不确定度，[`r56_f412_ina219_repeat_summary.csv`](../results_summary/r56_f412_ina219_repeat_summary.csv)）**：
   - Stage 1 (`Q15/Q15`)、Stage 2 (`W1–W5`) 与 `Dense SLDA` 全部完成 `n=3` 独立冷复位重复采集，跨轮次实测 CV 仅 **`0.07%–0.50%`**；Stage 2 单次标量端到端推理 `295.5 ms / 22.18±0.33 mJ`（CV `0.15%`），W5 48 样本微基准 `17.46 s / 1.26±0.02 J`（CV `0.31%`），并合成 Type-A + Type-B 95% 不确定度。
4. **`Gate R56-C3`（零 `.bss` 栈帧瘦身与全 8 KB 栈 `0xA5` 水印实测）**：
   - 将 `raw_in[3,072]` 迁入 `ws->L_packed + 32768` 闲置尾部并消除栈上大数组，`+0 B .bss`（精确保持 `158.50 KB`），`build_d192_q15` 的 `arm-none-eabi-gcc -fstack-usage` 确认全部应用单帧 **`≤1,736 B`**（`verify: 4,392→920 B`、`energy: 5,968→<276 B`）；入口对全 8 KB 栈涂色 `0xA5` 实测全系统峰值 **`2,384 B`**（Stage 2）/ **`2,328 B`**（VCP E2E）/ **`2,336 B`**（Q7/Q7），剩余裕量 **`>5.8 KB`**，并彻底清零 G7b 状态副作用。
5. **`Gate R56-C4`（板上稠密 `Deep SLDA Q15/Q15` 对照与 OOM 证伪）**：
   - 朴素全稠密 `S_dense + L_dense` 在 ARM GCC 链接直接触发 **`region 'RAM' overflowed by 10064 bytes`**（[`f412_dense_slda_full_oom_linker.txt`](logs/f412_dense_slda_full_oom_linker.txt)）；借用打包 Cholesky 工作区的混合稠密仍占 **`194.20 KB`**（较 TinyACL `Q15/Q15` 多 `+35.71 KB`、较 `Q7/Q7` 多 `+72.55 KB`），而算子耗时（`batch48 3.22 ms`、`consolidate 345 ms`，注：固定 $\epsilon=10^{-4}$ 且**不含 OAS 统计遍历**）较 TinyACL 略快 `6–15%`——以完全诚实的硬件实测数据量化了布局 + 正则化的综合存储–算力权衡。

---

## 5. Round 5 & 6 关键阻塞项（U-CRIT-1..3 / U-MAJ-1..8）终态核查矩阵

| 统一编号 | 原始评审核心缺陷 | 第四阶段闭环举措与证据锚点 | 终态 |
| :---: | :--- | :--- | :---: |
| **`U-CRIT-1`** | Stage 2 W5 用 2 条测试样本重复 24 次却宣称注册、缺真实学习准确率 | `R56-A1` 立即止血 + **`R56-C1` 路线 B 真片上原始语谱图 KWS Base-15 + 3 未见新词注册（`90.86%`, `N=1,050`, `100%` 匹配 PT）与 Zero-20（`66.10%`, `N=1,000`）** | ✅ **CLOSED** |
| **`U-CRIT-2`** | `Q15` 精度增益主要来自 $\epsilon$ 量级差异而非自适应机制本身 | `R56-B1` 9 点扫描 + **`E-3` 全 14 组 `Base-CV`** + **`E-2` 小样本 $N\sim D$ 双分离** + **`E-1` MV2 3 种子复现 `Base-CV` 偏移崩溃（`-4.60 pp`）** + 重构 Fig. 5 / Table 6 | ✅ **CLOSED** |
| **`U-CRIT-3`** | 单步 Wigner 界 $c_q=1.0$ 失败 `61` 次却错归因于 Tracy–Widom | **`R56-B2/B3` A8 1,056 步分解 + `QA-OAS-Cum (+4 B, c_q'=1.0)` `0/1,056` 失败 + $T=500$ 压测 + $\sqrt{D}$ 斜率 `0.49–0.52` + `R3-C` 真板 Q7 `0/20` 重试** | ✅ **CLOSED** |
| **`U-MAJ-1`** | `Q10` `QA-OAS` vs `Wigner-only` 非单调异常（`3/30 vs 2/30`）与 $\kappa$ 缺失 | **`R56-B4` 单环境确定性重跑 `0` 例违背** + 全量 $\kappa_{\text{p50/p95/max}}$ 与谱余量入表（Table 3） | ✅ **CLOSED** |
| **`U-MAJ-2`** | `Table 4` 加粗终点（`Last` vs `Novel-50`）与统计接口错配 | **`R56-A5` 补跑 `All-100` 配对检验**，Table 4 严格绑定 `Novel-50` 加粗并披露 `All-100` Holm 持平 | ✅ **CLOSED** |
| **`U-MAJ-3`** | 单次 INA219 无重复误差、缺不确定度预算、过度宣称 `exact` | **`R56-A4` 去 `exact` + 误差预算表** + **`R56-C2` $n=3$ 独立冷复位重复（CV `0.07–0.50%`）** | ✅ **CLOSED** |
| **`U-MAJ-4`** | Stage 2 `5,968 B` 栈帧隐患与 `888 B` 越界标注 | **`R56-C3` 零 `.bss` 栈瘦身（`.su ≤ 1,736 B`）+ 全 8 KB 栈实测峰值 `2,328–2,384 B`（裕量 `>5.8 KB`）** | ✅ **CLOSED** |
| **`U-MAJ-5`** | 减法重构稻草人表述与 Fixed-Point Streaming LDA 命名定位 | **`R56-A3` 降格 E0c 为设计空间反例**、承认 `Deep SLDA` 原生 Welford、明确界定 Fixed-Point Streaming LDA | ✅ **CLOSED** |
| **`U-MAJ-6`** | `Table 7` 仅单架构、`21/21` 夸大与跨精度差值列 | **`R56-A5` 撤除夸大与改同精度差值** + **`E-1` 补齐 `MV2-Tiny` 6 骨干（合计 15 独立骨干、`0/1,242` 失败）** | ✅ **CLOSED** |
| **`U-MAJ-7`** | 缺少 `F412ZG` 板上稠密基线对照 | **`R56-C4` 板上 `Dense Deep SLDA` 全稠密链接 OOM（`+10,064 B`）+ 混合稠密 `194.20 KB` & 3× DWT/INA219 对照** | ✅ **CLOSED** |
| **`U-MAJ-8`** | `Q7` 仅限仿真、缺乏真实 128 KB 级硅验证与时延数据 | **`Plan B + Gate R3-C` 真板 `D=192 Q7/Q7` (`121.65 KB < 128 KB SRAM`) 单扇区 `95.9 mJ` + 200 微批真硅实测最大时延（`281.8 vs 341.5 ms`）** | ✅ **CLOSED** |

---

## 6. 论文资产总表、客观技术边界与 `Gate R56-D3` 投前清单

### 6.1 现行全自动论文资产索引（经 Round 7 `R7-1 ~ R7-6` 口径对齐）

全部插图与表格由 [`scripts/generate_paper_assets.py`](../scripts/generate_paper_assets.py) 一键驱动生成，完整渲染预览见 [`paper_assets/tables/tables_auto.md`](../paper_assets/tables/tables_auto.md) 与 [`paper_assets/README_ASSETS.md`](../paper_assets/README_ASSETS.md)：
- **插图（7 幅）**：[`fig1_motivated_example.pdf`](../paper_assets/figures/fig1_motivated_example.pdf)、[`fig2_architecture_sram.pdf`](../paper_assets/figures/fig2_architecture_sram.pdf)、[`fig3_pareto_multimodal.pdf`](../paper_assets/figures/fig3_pareto_multimodal.pdf)、[`fig4_wigner_bitwidth_cliff.pdf`](../paper_assets/figures/fig4_wigner_bitwidth_cliff.pdf)、[`fig5_gain_decomposition.pdf`](../paper_assets/figures/fig5_gain_decomposition.pdf)、[`fig6_fixed_shrink_sweep.pdf`](../paper_assets/figures/fig6_fixed_shrink_sweep.pdf)、[`fig7_wigner_theory_vs_empirical.pdf`](../paper_assets/figures/fig7_wigner_theory_vs_empirical.pdf)。
- **LaTeX 表格（8 张）**：[`table1_vision_2x2.tex`](../paper_assets/tables/table1_vision_2x2.tex)、[`table2_audio_kws.tex`](../paper_assets/tables/table2_audio_kws.tex)、[`table3_e4_bitwidth_and_g4.tex`](../paper_assets/tables/table3_e4_bitwidth_and_g4.tex)、[`table4_std_b50inc50.tex`](../paper_assets/tables/table4_std_b50inc50.tex)、[`table5_mcu_baselines_appendix.tex`](../paper_assets/tables/table5_mcu_baselines_appendix.tex)、[`table6_gain_decomposition.tex`](../paper_assets/tables/table6_gain_decomposition.tex)（含 `E-3` Base-CV）、[`table7_multiseed_backbone.tex`](../paper_assets/tables/table7_multiseed_backbone.tex)（双架构 15 骨干两段表）、[`table8_f412_hardware_e2e.tex`](../paper_assets/tables/table8_f412_hardware_e2e.tex)（`R3-C` + `R56-C1~C4` 三段硅验证表）。

### 6.2 必须一贯坚守的客观技术边界（Limitations 诚实声明）

1. **音频前端与标量骨干范围**：Stage 2 硬件端到端范围为 `spectrogram-to-label`（不含片上 STFT / Log-Mel 音频前端）；片上 `Tiny-DSCNN INT8` 为零依赖标量 C99 参考实现（未启用 Cortex-M4F CMSIS-NN SIMD，正文严禁引用任何未实测加速倍数）。
2. **持久化韧性与阻塞特性**：F412 单 Bank Flash 擦写提交为阻塞操作（`1.83–3.04 s`，按 ST DS11139 标称 `10,000` 次/扇区 × A/B 双槽 = `20,000` 次寿命）；协议精准定性为**撕裂写安全（tear-safe）**（主机 NOR 撕裂仿真 + 双板跨复位/RAM 擦空恢复实证；物理擦写中途 MOSFET 断电属 P2 可选增强 `Gate R56-D2`）。
3. **理论模型边界与重试兜底（R7-2）**：`QA-OAS-Cum` 是基于近独立均匀舍入近似的累积重量化经验缩放模型（非对抗最坏情况严格数学上界：1,056 步实测/预测中位比 `0.985–1.006`，全量范围 `0.94–6.55×`，$T=500$ 微批达 `3.8–4.2×`，跨模态 `v2a` 选 `0.75` 有 `5/96` 失败）；在保守固定 $c_q'=1.0$ 下达成 `0/1,056` 与真板 `0/20` 经验初始零失败，固件显式保留 8 步有界几何重试兜底机制。
4. **精度统计、协议与 128 KB 边界（R7-3 / R7-4）**：在同域 `50%-Ov.`（4 列）与 `Std B50-Inc50`（`All-100` 及 DSCNN `Novel-50`）上，TinyACL 与量化二阶基线经 Holm 校正统计持平（主优势为节省 `31.1–35.8 KB` SRAM、免链接 OOM 与跨位宽免调参）；视觉零重叠绝对精度受限于冻结极小骨干表征上限（`~20–36%`）；C1 片上 KWS 为低数据单轮部署演示（`32–48` 语段/词），与全量 Table 2 不可直接混比；`Q7/Q7` 的 `<128 KB` 仅指 SRAM（完整镜像 Flash `758.56 KB > 512 KB`，不直接适配未裁剪 `F411RE`）。

### 6.3 `Gate R56-D3` 投前收尾完成核查与后续成稿入口

- [x] **历史文档归档（`docs/archive/`）**：已将 Round 1–4 评审/回复/整改与 `phase0/1/2_stage_report.md` 共 14 份历史快照归档至 [`docs/archive/`](archive/README.md) 并更新全仓链接，自动化断链审计 `0` 断链。
- [x] **12 篇最小核心文献全网核验与 BibTeX 入库**：已逐篇核验 12 篇最小核心文献 + 4 篇高相关同伴 + 6 篇经典基石（共 22 条），修正 `Scott & Tůma`（`ACM TOMS 50(2):Art. 9`）与 `Chan et al. (1983)` 精确著录，导出至 [`paper_assets/references_r56_verified.bib`](../paper_assets/references_r56_verified.bib) 并同步至 [`docs/literature_review_2023_2026_key_works.md`](literature_review_2023_2026_key_works.md) §13 与 [`paper_skeleton.md`](../paper_skeleton.md)。
- [x] **Git 远端同步与里程碑冻结**：推送全部 Phase 4 + `Gate R56-D3` 产物至 `origin/main` 并打里程碑 Tag **`v3.1-r56-verified`**。
- [ ] **后续英文论文撰写与双盲打包（待用户启动）**：基于 [`paper_skeleton.md`](../paper_skeleton.md)、[`paper_assets/references_r56_verified.bib`](../paper_assets/references_r56_verified.bib) 与 Fig. 1–7 / Table 1–8 撰写 6–8 页会议稿（**ESWEEK 2027 CODES+ISSS / ICCAD 2027**，可扩展至 **IEEE TCAD**），制作 `anonymous.4open.science` 双盲包并执行 `pre-submission-reviewer` 五维终审。
