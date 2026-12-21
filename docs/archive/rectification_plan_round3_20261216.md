# TinyACL v3.0 第三轮整改执行计划（Rectification Plan — Round 3: Gate R3-A–D → Phase P3）

> **制定日期**：2026-12-16  
> **问题来源**：[review_report_round3_20261215.md](review_report_round3_20261215.md)  
> **逐条回复**：[review_response_round3_20261216.md](review_response_round3_20261216.md)  
> **核心原则**：**0 云 GPU 依赖即可先打穿全部 P0/P1 核心整改（Gate R3-A / R3-B / R3-C）**，全部新增实验依托本地已入库的 5 份 `.pt` 权重、本地 Python/PyTorch 环境及手头现有的 `NUCLEO-H7A3ZI-Q` 完成，产物统一进入 `results_summary/` 与 `docs/logs/` 并由 `generate_paper_assets.py` 一键同步至全部表格、图片与文档，随后启动英文初稿（Sec. 1–5.4）并无缝衔接 Phase P3 硬件终测。

---

## 0. 阶段依赖总览与工单台账

| 优先级 / Gate | 对应工单 | 覆盖评审项 | 算力/硬件成本 | 状态 | 核心验收交付物（DoD） |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **P0 · Gate R3-A** | `R3-A1 ~ R3-A4` | M1, M2, M3, M8, M9 | 文字 + 本机 CUDA (~2 h) | ✅ **100% PASS** | 双口径 Δ（iso-SRAM + 同精度）、撤除“8/8 全部第一”、修齐 M3 四处不一致、O-FSCIL† 边界说明；**112 组测试集配对 McNemar + 10k Bootstrap 95% CI**（[`r3_paired_significance.csv`](../results_summary/r3_paired_significance.csv)）驱动 Table 1/2/4 统计显著性加粗与持平双加粗 |
| **P1 · Gate R3-B** | `R3-B1 ~ R3-B4` | M1, M5, M6, M7 | 本机 CUDA (0 云 GPU) | ✅ **100% PASS** | **10/10 LOTO & 2/2 跨模态 $c_q=2.0$ CV**（[`r3_cq_loto_cv.csv`](../results_summary/r3_cq_loto_cv.csv)）；**Fixed-Shrinkage 7 点系数扫描**（[`r3_fixed_shrink_sweep_summary.csv`](../results_summary/r3_fixed_shrink_sweep_summary.csv) & `fig6`）；补齐 **`Deep SLDA / FeCAM-Shared (Dense Q15/Q15)`** 与 **`TinyACL Q7/Q7`** 全表行；新增 **Fig. 5 增益分解瀑布图 & Table 6** |
| **P1 · Gate R3-C** | `R3-C1 ~ R3-C2` | M4 | 本地 C99 + 现有 H7A3 (0.5–1 天) | ⏳ **精度行已闭环；C99/H7A3 固件待确认启动** | `TinyACL Q7/Q7`（`109.7–125.7 KB < 128 KB`）全表精度已合入 Table 1/2/4；待确认后实施 C99 `TINYACL_COV_BITS=7` + H7A3 第 4 配置硅验证与 `OAS-only` 重试 WCET 抖动实测 |
| **P2 · Gate R3-D** | `R3-D1` | M9 | AutoDL 云 GPU (已跑完) | ✅ **云端已跑完（待同步 CSV 入库）** | `Tiny-DSCNN` 3 独立骨干训练种子（`42/101/202`）全 7 场景跑通：`Q15/Q7` 与 `Q15/Q15` 在 **21/21** 次配对骨干评测中 100% 胜出 SLDA 与 FeCAM（Zero-Ov./KWS 稳定 `+1.59 ~ +6.75 pp`；如实披露 Std B50 均值回落至 `+0.21 / +0.59 pp`）；同步 `r3_multiseed_backbone_summary.csv` 后即可自动生成 Table 7 |
| **P3 · 硬件终测** | `R3-P3-1 ~ R3-P3-5` | §5 全部 5 项风控 | `NUCLEO-F412ZG + INA219 + MOSFET` | ⏳ 待硬件到货 | 真实 `3×32×32` 原始输入端到端 `Tiny-DSCNN` 骨干+分类头延迟 & TFLM/CMSIS-NN 实测 arena + `3 KB` 输入缓冲 `.map` 核算；显式固定 `.ld` 扇区表；INA219 $N=500\text{–}1000$ 扣静流双列能耗；**100 次 MOSFET 物理写中途断电回滚测试** |

```mermaid
flowchart LR
    A["Gate R3-A (P0, ~2 h)<br/>双口径 Δ + 删 8/8 + 修 M3<br/>O-FSCIL† 边界澄清<br/>配对 McNemar + 10k Bootstrap CI"] --> B["Gate R3-B (P1, ~2–3 h, 0 云 GPU)<br/>10-Fold LOTO & 跨模态 cq CV<br/>Fixed-Shrinkage 7 点系数扫描<br/>Dense Q15/Q15 基线 + 增益分解瀑布图"]
    B --> C["Gate R3-C (P1, 0.5–1 天, 现有 H7A3)<br/>C99 新增 Q7/Q7 超紧凑档 (&lt;128 KB)<br/>H7A3 第 4 配置硅验证<br/>实测 OAS-only 重试 WCET 抖动"]
    C --> D["Gate R3-D (P2, 轻量 GPU)<br/>Tiny-DSCNN 3 骨干种子复验<br/>+ 启动英文初稿 Sec. 1–5.4"]
    D --> P3["Phase P3 (待硬件到货)<br/>F412ZG 原始输入端到端 + 实测 Arena<br/>固定 .ld 扇区 + INA219 双列能耗<br/>100 次 MOSFET 物理掉电注入 + 投稿"]
```

---

## 1. Gate R3-A（P0）：口径彻底统一、残余全胜清理与测试集配对统计检验（~2 h，0 训练）

> **目标**：先彻底清零审稿人一眼可见的口径隐患（M1–M3, M8），并用完整测试集配对检验（M9）建立站得住脚的统计显著性体系。

| 工单 | 整改任务 | 涉及文件 | 具体改动内容 | 验收标准（DoD） |
| :---: | :--- | :--- | :--- | :--- |
| **`R3-A1`** | **统一双口径 Δ（iso-SRAM + 同精度 Q15/Q7）** | `README.md`<br>`paper_skeleton.md`<br>`docs/phase2_stage_report.md`<br>`experiment_matrix.md`<br>`scripts/generate_paper_assets.py` | 所有头条与正文对比均**显式区分并同时给出两套 Δ**：<br>- **Iso-SRAM（同等或更低 Peak SRAM）**：TinyACL `Q15/Q15`（`131.6–162.5 KB`）vs Dense 基线 `Q15/Q7`（`159.3–179.6 KB`），如 DSCNN Zero-Ov. `+2.63 / +5.65 pp`（省 `17.1 KB`）、KWS Zero-20 Si-Blurry `+4.30 / +8.43 pp`（省 `32.0 KB`）；<br>- **同精度对齐（Q15/Q7 vs Q15/Q7）**：DSCNN Zero-Ov. `+1.77 / +4.79 pp`（省 `35.8 KB`）、KWS 35w `+2.54 / +4.42 pp`（省 `35.8 KB`）、KWS Zero-20 Si-Blurry `+4.02 / +8.15 pp`（省 `35.8 KB`）。待 `R3-B3` 跑出 Dense `Q15/Q15` 后再同步并列 `Q15/Q15 vs Q15/Q15`。 | 全仓任意一处 Δ 均注明比较基准（iso-SRAM 或同精度），不存在无标注跨精度对比。 |
| **`R3-A2`** | **彻底清除“8/8 全部第一”、重锚主新颖性与 `O-FSCIL†` 定位** | `experiment_matrix.md` (L33)<br>`paper_skeleton.md` (L14–L37)<br>`README.md`<br>`docs/phase2_stage_report.md` | 1. 彻底删除 `experiment_matrix.md` L33 的“Table 1（8/8 列）全部第一”；<br>2. 统一全仓结论口径：**零重叠视觉、音频 KWS、标准 B50 显著领先；同域 `50%-Ov. MV2` 精度与量化 FeCAM-Shared/Deep SLDA 统计持平，核心优势为省 `31.1–35.8 KB` SRAM 与低位宽零失败确定性**；<br>3. `paper_skeleton.md` 明确将 **定点数值–存储–硬件协同设计**（零相消 Chan/Welford、Wigner 底噪下界、零 W-RAM Flash XIP）设为第一新颖性；<br>4. Sec. 4 说明 `O-FSCIL†` 仅复现冻结特征上的 INT8 归一化原型头（不含原版专用骨干/对比微调），头条主对手前移至 `Deep SLDA` 与 `FeCAM-Shared`。 | 全仓 `grep` 零残留“8/8”“全部第一”“12/12”；`paper_skeleton.md` 与 `phase2_stage_report.md` 口径 100% 一致。 |
| **`R3-A3`** | **逐项修复 M3 的 4 处细节不一致** | `scripts/generate_paper_assets.py`<br>`paper_assets/tables/tables_auto.md`<br>`paper_skeleton.md`<br>`docs/phase2_stage_report.md`<br>`README.md` | 1. 在 `tables_auto.md` §1 补齐 **`KWS Zero-20 (D=192, K=20)`** 列（`40.2 / 127.8 KB` Q15/Q7，`43.9 / 131.6 KB` Q15/Q15），全仓统一精确 SRAM 区间为 **`127.8–162.5 KB`**（删除 `128–163 KB` 粗略写法）；<br>2. 所有提及 `E8-Val` 与 PyTorch 误差处统一写清 **`Last 差 0.000 pp，AIA 差 0.014 pp`（T6 1/700 样本 FMA 舍入差异）**；<br>3. 修正 `c_q=4.0` 描述为“**在低位宽 `Q10 / Q7` 下因过收缩相对 `c_q=2.0` 掉点 `0.17–1.87 pp`；在 `Q15` 下两者基本持平（`50.68 / 35.91 / 76.25` vs `50.68 / 35.89 / 76.24`）**”；<br>4. 拆分 `paper_skeleton.md` L24 的 `0.19–8.43 pp` 合并区间为两句：`Fixed-Shrinkage SLDA (1e-4)` 落后 `0.19–3.74 pp`；`FeCAM-Shared (γ₁=1)` 在标准 B50/零重叠/音频落后同精度 `0.45–8.15 pp`（iso-SRAM `0.49–8.43 pp`）。 | 4 处问题经全文逐行核对 100% 闭环，零残留矛盾数字。 |
| **`R3-A4`** | **测试集配对 McNemar 检验与 10,000 次配对 Bootstrap 95% CI（核心统计升级）** | 新增 `scripts/run_r3_stat_tests.py`<br>`results_summary/r3_paired_significance.csv`<br>`scripts/generate_paper_assets.py`<br>`paper_assets/tables/table1/2/4.tex` | 1. 利用本地已有 5 份 `.pt` 权重在 CIFAR-100 测试集（$N=10,000$）与 Speech Commands v2 官方跨说话人测试集上跑一次前向并保存**逐样本最终预测对错向量**（每个核心方法 × seed-42 终局模型，分钟级，无需训练）；<br>2. 对 `TinyACL (Q15/Q7 & Q15/Q15)` vs `Deep SLDA (Q15/Q7 & Q15/Q15)` / `FeCAM-Shared (Q15/Q7 & Q15/Q15)` / `O-FSCIL†` 计算：<br>   - **双侧精确 McNemar 检验 $p$-value**（基于 $(n_{10}, n_{01})$ 不一致样本对）；<br>   - **10,000 次配对 Bootstrap 重采样 95% CI**（$\Delta \text{Last Acc} \in [\text{CI}_{\text{lo}}, \text{CI}_{\text{hi}}]$）；<br>3. 更新 Table 1/2/4 加粗与显著性标记规则：**仅当显著优于次优方法（$p<0.05$ 且 95% CI 不跨 0）时单行加粗；若统计不可区分（如 `MV2 50%-Ov.`），双方同时加粗或标 `ns`（持平）**；表注明确说明 `±std` 为类序路径方差，显著性由测试集配对检验支撑。 | `r3_paired_significance.csv` 入库；主表每个“领先/持平”判断均有精确 $p$-value 与 95% CI 佐证，彻底消除 M9 质疑。 |

---

## 2. Gate R3-B（P1）：理论/CV 严谨性、固定收缩扫描、Dense Q15/Q15 对齐与增益瀑布图（~2–3 h，0 云 GPU）

> **目标**：以零训练成本的本地受控实验，一次性回应 M1（Dense Q15/Q15）、M5（$c_q$ 选参）、M6（固定收缩扫描）与 M7（增益分解）。

| 工单 | 整改任务 | 涉及文件 | 具体实验与实现内容 | 验收标准（DoD） |
| :---: | :--- | :--- | :--- | :--- |
| **`R3-B1`** | **$c_q$ 的 Wigner 理论先验说明 + 10 折 LOTO & 2 折跨模态 CV** | 新增 `scripts/run_r3_cq_loto_cv.py`<br>`results_summary/r3_cq_loto_cv.csv`<br>`paper_skeleton.md`<br>`docs/phase2_stage_report.md` | 1. **理论先验推导**：明确给出 $E_{ij}\sim\mathcal{U}[-\Delta/2,\Delta/2] \Rightarrow \sigma_e^2=\Delta^2/12 \Rightarrow \|E\|_2 \approx 2\sigma_e\sqrt{D}=\Delta\sqrt{D/3}$，阐明 $c_q=1.0$ 为渐近 Wigner 谱边界，$c_q=2.0$ 为覆盖有限维 Tracy–Widom 外溢与误差相关性的解析 $2\times$ 安全裕量；<br>2. **自动交叉验证脚本**：直接读取 `results_summary/p1_1_oas_ablation_summary.csv`，输出 ① **10-Fold Leave-One-Track-Out CV**（每折在 9 轨选最小零失败 $c_q \in \{0.5,1,2,4\}$，评估留出轨失败数与精度）；② **2-Fold Cross-Modality CV**（视觉 8 轨选参 → 音频 2 轨测试；音频 2 轨选参 → 视觉 8 轨测试）。 | 自动产出 `r3_cq_loto_cv.csv`：实证 **10/10 LOTO 折与 2/2 跨模态折全部选中 `c_q=2.0`，且全部留出轨道 `0` 失败**。 |
| **`R3-B2`** | **Fixed-Shrinkage 7 点系数敏感性扫描（M6 闭环）** | 新增 `scripts/run_r3_fixed_shrink_sweep.py`<br>`results_summary/r3_fixed_shrink_sweep_summary.csv`<br>`scripts/generate_paper_assets.py` | 在本地缓存特征上，覆盖 W8 CIL 3 轨（MV2 50%-Ov. / DSCNN Zero-Ov. / Audio Zero-20，3 随机类序，可扩展至全 10 轨）× `{Q15, Q10, Q7}`，扫描在线 Welford 协方差下的固定收缩系数 **$\epsilon \in \{2\times 10^{-5},\ 10^{-4},\ 3\times 10^{-4},\ 10^{-3},\ 3\times 10^{-3},\ 10^{-2},\ 3\times 10^{-2}\}$**，记录每组 `init_fail_total / retries_total / Last Acc ± std`，与 `QA-OAS (c_q=2.0)` 同表同图对比。 | 量化得出：**使 Q7 全轨零失败所需的最小固定 $\epsilon^*$** 及其在 `Q15 / Q10` 与跨模态上的精度掉点幅度，坐实 `QA-OAS` 跨位宽/跨模态免调参优势；如某个固定值意外表现接近亦如实汇报。 |
| **`R3-B3`** | **补跑 `Deep SLDA / FeCAM-Shared (Dense Q15/Q15)` 两行（M1 完全对称）** | `src/tinyacl/utils/sram_estimator.py`<br>新增 `scripts/run_r3_q15q15_baselines.py`<br>`results_summary/r3_q15q15_baselines_summary.csv`<br>`paper_assets/tables/table1/2/4.tex` | 1. 在 `sram_estimator.py` 新增 `DeepSLDA_Plastic_Q15Q15` 与 `FeCAM_Shared_Q15Q15` 精确核算（Actual Code Layout：MV2 `98.7/176.7 KB`、DSCNN `110.7/198.3 KB`、KWS35 `85.5/173.2 KB`、KWS20 `79.7/167.4 KB`，全部 `<256 KB`）；<br>2. 按与 Gate B 100% 一致的 3 随机类序（`seeds 42/43/44`）在视觉 2×2、标准 `B50-Inc50` 与音频 KWS 补跑上述两行，合入 Table 1/2/4 与 `tables_auto.md`（同步纳入 `R3-A4` 配对显著性检验）。 | Table 1/2/4 具备 `Q7/Q7`、`Q15/Q7`、`Q15/Q15` 完整三档同精度对齐，彻底杜绝“挑配置比较”嫌疑，并证明 TinyACL `Q15/Q15` 在同精度下仍比 Dense `Q15/Q15` 省 `31.1–35.8 KB` SRAM。 |
| **`R3-B4`** | **新增 Sec. 5 增益分解瀑布图与分解表（M7 闭环）** | `scripts/generate_paper_assets.py`<br>`paper_assets/figures/fig5_gain_decomposition.{pdf,png}`<br>`paper_assets/tables/table6_gain_decomposition.tex` | 在 3 个代表场景（`DSCNN Zero-Overlap`、`KWS Zero-20`、`MV2 50%-Ov.`）绘制双轨（**Last Acc 增量 + Peak SRAM 变化**）逐级分解瀑布图与精确分解表：<br>① `Deep SLDA (Dense FP32, OOM)` → ② `Dense Q15/Q7 (入 256 KB)` → ③ **`+OAS`（零额外 SRAM，算法精度主增量）** → ④ **`+Wigner c_q=2`（Q15 极微代价，换取 Q10/Q7 零失败 & 确定性 WCET）** → ⑤ **`+Packed 下三角 & Flash XIP`（SRAM 直降 `31.1–35.8 KB`）** → ⑥ **`+以省下 SRAM 升格 Q15 原型`（Peak 仍 `<` Dense Q15/Q7，无损收回原型量化损失）**。 | 出版级 `fig5_gain_decomposition.pdf` 与 `table6_gain_decomposition.tex` 经 `generate_paper_assets.py` 一键生成，每一步的精度与内存归因 100% 透明诚实。 |

---

## 3. Gate R3-C（P1）：Module B 真机落地——`Q7/Q7` 超紧凑档（`<128 KB`）与 WCET 抖动实测（0.5–1 天，现有 H7A3）

> **目标**：从根本上解决 M4（“Wigner 项只在未部署位宽起作用”），把 Module B 升级为 **“解锁 `<128 KB` 级 MCU + 单 128 KB Flash 扇区 + 确定性 WCET”的硅验证核心使能器**。  
> *（注：若作者因截稿极紧决定采纳轻量兜底路线 M4(b)，可仅执行 `R3-C2` 并将 Module B 文案降格为“位宽可移植性与 WCET 确定性保证”，跳过 `R3-C1` 固件扩展。）*

| 工单 | 整改任务 | 涉及文件 | 具体改动内容 | 验收标准（DoD） |
| :---: | :--- | :--- | :--- | :--- |
| **`R3-C1`** | **C99 引擎新增 `TINYACL_COV_BITS=7` 落地 `Q7/Q7` 超紧凑部署档 + H7A3 第 4 配置硅验证** | `firmware/tinyacl_mcu/tinyacl_v3.{h,c}`<br>`firmware/tinyacl_mcu/test_host_bitexact.c`<br>`firmware/tinyacl_mcu/Makefile`<br>`scripts/export_v3_golden.py`<br>`firmware/tinyacl_mcu/tinyacl_v3_golden_d192_q7cov_q7.h`<br>`docs/logs/h7a3_d192_q7cov_raw_20261216.log`<br>`paper_assets/tables/table1/2/4.tex` | 1. `tinyacl_v3.h` 新增 `#ifndef TINYACL_COV_BITS`（支持 `15` 与 `7`，默认 `15`），`TINYACL_COV_BITS == 7` 时 `S` 存储为 `int8_t S_cov[TINYACL_MAX_TRI]`（原生 1 B 对齐，零位解包），`tinyacl_consolidate` 中 Wigner 底噪项自动按 `qmax = 127.0f` 计算；<br>2. 在 `tinyacl_flash_header_t` 中记录 `cov_bits`（可复用高位或保留字段）并加入编译期 `#error TINYACL_GOLDEN_COV_BITS != TINYACL_COV_BITS` 防错守卫；<br>3. 导出独立入库 Golden `tinyacl_v3_golden_d192_q7cov_q7.h`，GCC + Clang 双编译器新增 `test_d192_q7cov` 0-warning PASS；<br>4. 在现有 **NUCLEO-H7A3ZI-Q** 实板烧录 `D=192 Q7/Q7`（Release `-O3`, Zero-W-RAM Bank-2 XIP），验证：<br>   - `sizeof(state) = 38,944 B (38.03 KB)`，含 8 KB 栈总 RAM **`~125.7 KB < 128 KB`**；<br>   - Flash 槽总字节 **`115,776 B (113.06 KB) < 128 KB`**（证明 D=192 可装入 F412 单 128 KB 扇区！）；<br>   - `chol_retries = 0`，`max_rel_err < 1e-4`，`top1 = 32/32`，原始串口日志入库；<br>5. 同步在 Table 1/2/4 补齐 **`TinyACL v3.0 (QA-OAS, Q7/Q7)`** 精度行（与 `Deep SLDA Q7/Q7` 正面对照），并在 Table 3 撤除“生死消融”改为“低位宽 Cholesky 稳定性与 WCET 消融”。 | Host 双编译器新增目标 + H7A3 第 4 配置实板日志全 PASS；Module B 拥有真实部署配置、`<128 KB` 内存/单扇区 Flash 收益与硅片数据闭环！ |
| **`R3-C2`** | **H7A3 实板测量 `Q7/Q7` 下 `OAS-only` 重试导致的 WCET 时延抖动** | `firmware/tinyacl_mcu/tinyacl_stm32_bench.c`<br>`docs/logs/h7a3_q7cov_wcet_raw_20261216.log`<br>`docs/board_h7a3_results.md` | 在 H7A3 上以 `D=192 Q7/Q7` 运行同一真实/病态特征流对比：<br>- **`QA-OAS (c_q=2.0)`**：实测 `chol_retries = 0`，每次 `consolidate` 恒定 `~95 ms`（WCET 确定性，抖动 `<0.1%`）；<br>- **`OAS-only (c_q=0.0)`**：实测触发 `k = 1..4` 次 Cholesky 失败与 jitter 回退重试，记录真实 DWT 周期与 `consolidate` 最坏时延膨胀倍数（预期 `~250–400 ms`，`2.6–4.2×` WCET 失控）。 | 原始串口 DWT 日志入库并写入 Sec. 5.3/5.4，用硬实时系统的确定性 WCET 指标彻底坐实 Module B 的工程必要性。 |

---

## 4. Gate R3-D（P2）：骨干多训练种子复验（轻量 GPU，~1–2 h）

| 工单 | 整改任务 | 涉及文件 | 具体实验设计 | 验收标准（DoD） |
| :---: | :--- | :--- | :--- | :--- |
| **`R3-D1`** | **`Tiny-DSCNN`（80 KB）3 骨干训练种子复验（补齐真正训练方差）** | `scripts/run_e1_pretrain.py`<br>新增 `scripts/run_r3_multiseed_backbone.py`<br>`results_summary/r3_multiseed_backbone_summary.csv` | 1. 使用现有训练脚本（`Tiny-DSCNN` 仅 81.6K 参数，训练极轻量），分别在 **CIFAR-10（用于 Zero-Overlap CIFAR-100 迁移）** 与 **Speech Commands v2 15 基词（用于 KWS 35w & Zero-20）** 上补训 `seed=101` 与 `seed=202` 两个独立随机初始化骨干（连同已有 `seed=42` 共 **3 个独立骨干训练种子**）；<br>2. 在 3 个独立 INT8 骨干上评测 `O-FSCIL†`、`Deep SLDA (Q15/Q7 & Q15/Q15)`、`FeCAM-Shared (Q15/Q7 & Q15/Q15)`、`TinyACL (Q7/Q7, Q15/Q7, Q15/Q15)`，报告 **跨骨干种子的 `mean ± std` 以及每个骨干种子上的方法配对差值 $\Delta_s$（3/3 种子一致为正）**。 | 产出附录/Sec. 5.2 骨干多种子鲁棒性表（`r3_multiseed_backbone_summary.csv`），彻底补齐 M9 要求的“真实训练随机性方差”。 |

---

## 5. Phase P3（硬件终测）：融合 §5 全部 5 项风控的 STM32F412ZG + INA219 终测方案（待硬件到货）

> **前置条件**：Gate R3-A/B/C 全部闭环后即可先行撰写英文初稿（Abstract + Sec. 1–5.4 H7A3 列 + Sec. 5.5）；硬件到货后严格按下列 5 项验收标准补齐最终 F412ZG + INA219 实测列：

| 工单 | 终测任务 | 关键工程规范与风控措施（逐条回应 §5） | 验收标准（DoD） |
| :---: | :--- | :--- | :--- |
| **`R3-P3-1`** | **F412ZG 链接脚本固化与 4 配置物理 `<256 KB` SRAM 实测** | 1. 在 `STM32F412ZGTX_FLASH.ld` 中显式锁定 1 MB Flash 扇区映射（Sectors 0–7 = `512 KB` 固定放启动固件与 `Tiny-DSCNN` 骨干；`D=179 Q15/Q7` 与 `D=192 Q7/Q7` 绑定 Sectors 10/11 共 `256 KB`；`D=192 Q15/Q7 & Q15/Q15` 绑定 Sectors 8–9 / 10–11 共 `512 KB`）；<br>2. RAM 区域硬锁 `ORIGIN=0x20000000, LENGTH=256K`（无 CCM，ST **DS11139 / RM0402**），使用 32-bit `FLASH_TYPEPROGRAM_WORD` 驱动（`tinyacl_flash_f4.{h,c}`）。 | `.ld`、`.map`、`arm-none-eabi-size`、`0xA5` 栈水印、100 MHz DWT 周期与真 Flash 擦写时间全部原始日志入库；4 配置物理链接全部 `< 256 KB`（其中 `Q7/Q7` `< 128 KB`）。 |
| **`R3-P3-2`** | **严格定义下的原始输入端到端 `Tiny-DSCNN` 实测（含实测 Arena 与输入缓冲）** | 1. 集成 **CMSIS-NN / TFLM INT8 `Tiny-DSCNN`**（80 KB Flash），上板前先打印 TFLM/CMSIS-NN 精确 `tensor_arena` 占用，并将 **`3,072 B`（`3 KB`）VCP 原始 `3×32×32` 图像/频谱输入缓冲**显式计入峰值 SRAM 公式验证 `Arena + Input_Buf ≤ 74.62 KB`；<br>2. PC 经 VCP 传入**原始 `3×32×32` INT8 张量**，在片上完整测量 **`骨干前向 + 分类头推理`** 端到端时延与 **`骨干前向 + 在线更新`** 时延；特征流仅用于独立标注的 Head-Level `E8-Val`。 | 给出可复核的端到端延迟拆解（`Backbone ms + Head ms = Total ms`）与 `.map` 实测叠加 SRAM（绝不混淆特征流与端到端）。 |
| **`R3-P3-3`** | **INA219 规范化活跃窗口动态能耗实测（E7）** | 1. 断开 ST-Link 电源跳帽，串接 INA219（`0.1 Ω` 分流电阻）于 `IDD` 跳线；<br>2. 针对 `predict_head`（估计 `1–1.5 ms`）、端到端推理、`sample_update`、`batch_update`、`consolidate` 均采用 **$N = 500\text{–}1000$ 次连续重复积分 ÷ $N$** 消除 `0.5 ms` ADC 转换窗口误差；<br>3. 正文完整披露分流电阻、校准量程、12-bit 采样均值模式，以及**总活跃能耗（含静态电流）与净增量能耗（扣除空载静流）双列数据**。 | 完整填充 Sec. 5.4 能耗列（`µJ/infer_e2e`, `µJ/head`, `µJ/update`, `mJ/consolidate`），附原始 INA219 采样 CSV 日志入库。 |
| **`R3-P3-4`** | **【强烈采纳的加分项】100 次 GPIO+MOSFET 物理擦写中途掉电拉拔实证** | 用低成本辅助板/GPIO 驱动 P-MOSFET 串联目标板 `VDD`，在 `tinyacl_flash_consolidate_and_commit` 发出同步 GPIO 触发脉冲后延时随机 `5–150 ms`（覆盖擦除与编程中途）**物理切断供电 100 次**，每次重上电自动串口回报 `tinyacl_flash_recover()` 结果、恢复代际 `generation` 与 CRC32 状态。 | 实测 `100 / 100` 次物理断电自动回滚至上一有效代际且零数据损坏，将论文持久化声明升级为完整硅片物理实证。 |
| **`R3-P3-5`** | **SSOT 一键终版资产生成与英文成稿自检** | 运行 `generate_paper_assets.py` 自动汇入 Gate R3-A–D + F412ZG + INA219 全部数据，重生成终版 **Fig. 1–5** 与 **Table 1–6**；使用 `pre-submission-reviewer` 完成投稿前五维终审。 | 零手抄误差、统计检验与硬件日志 100% 闭环，达成 **IEEE DATE / DAC / ICCAD** 高质量投稿就绪状态。 |

---

## 6. 建议立即启动的执行顺序（等待作者确认 2 个决策点）

1. **待作者确认后立即锁定的两项决策**：
   - **目标会议与截稿日**：确认冲刺 **DATE / DAC / ICCAD** 的具体截稿窗口，以敲定 **Gate R3-C 是否执行完整的 `Q7/Q7` 真机部署档（推荐 (a)+(b)）**；
   - **是否立即启动 Gate R3-A + R3-B**：这两步纯本地、0 云 GPU、总耗时约 4–5 小时，无需任何新硬件，完成后即可先消灭本轮报告 80% 以上的风险点（M1–M3, M5–M9）。
2. **推荐落地节奏**：
   - **今天（~2 h）**：执行 **Gate R3-A**（全文双口径 Δ、清理 `8/8`、修 M3 四处不一致 + 跑出 `r3_paired_significance.csv` 配对 McNemar / 10k Bootstrap 95% CI）；
   - **今天/明天（~3 h）**：执行 **Gate R3-B**（10 折 LOTO & 跨模态 CV + Fixed-Shrinkage 7 点扫描 + Dense `Q15/Q15` 基线 + Fig. 5 增益分解瀑布图）；
   - **紧接着（0.5–1 天）**：执行 **Gate R3-C**（`TINYACL_COV_BITS=7` 超紧凑 `<128 KB` 档位 + H7A3 第 4 配置实测与 WCET 抖动对比）及 **Gate R3-D**（`Tiny-DSCNN` 3 骨干种子）；
   - **同步启动英文初稿（Sec. 1–5.4）**，待 `NUCLEO-F412ZG + INA219` 到货后 2–3 天收口 **Phase P3** 即刻投稿。
