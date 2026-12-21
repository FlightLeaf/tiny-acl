# TinyACL v3.0 第五、六轮联合整改执行计划（Rectification Plan — Rounds 5 & 6: Gate R56-A ~ R56-D）

> **制定日期**：2026-12-20 ｜ **执行状态更新**：2026-12-21（**`Gate R56-A`、`Gate R56-B`（含 `E-1/E-2/E-3` 全部补测）、`Gate R56-C1~C4`、`Gate R3-C` 与 `Gate R56-D3`（Round 1–4 归档 + 22 篇核验 BibTeX + Tag `v3.1-r56-verified`）已 100% 闭环验收**！详见 [`docs/phase4_stage_report.md`](phase4_stage_report.md)）
> **问题来源**：[review_report_round5_20261218.md](review_report_round5_20261218.md) & [review_report_round6_20261218.md](review_report_round6_20261218.md)  
> **逐条回复**：[review_response_round5_6_20261220.md](review_response_round5_6_20261220.md)  
> **执行总纲**：严格遵循 **“先止血纠偏（`R56-A`, 0.5–1 天）→ 再打穿纯 CPU 理论/归因/单调性核心闭环（`R56-B`, 2–2.5 天）→ 再补齐 F412ZG 真注册准确率/重复能耗/8 KB 栈/稠密基线硬件闭环（`R56-C`, 4–6 天）→ 最后按截稿窗口决策可选扩展与发版归档（`R56-D`）”** 的顺序推进。全程坚持 **0 云 GPU 依赖**，所有新数据必须落盘至 `results_summary/` 与 `docs/logs/` 并由 `generate_paper_assets.py` 一键驱动表格与插图，杜绝手抄误差。

---

## 0. 阶段依赖总览与工单台账

| 优先级 / Gate | 对应工单 | 覆盖统一问题（含 R5 / R6 编号） | 资源与预估耗时 | 依赖前提 | 阶段达成后就绪度跃升 |
| :---: | :--- | :--- | :---: | :---: | :--- |
| **P0 · Gate R56-A** | `R56-A1 ~ A6` | `U-CRIT-1(路线A)`, `U-CRIT-2(叙事)`, `U-MAJ-2/3/4/5/6/8(口径)`, `U-MIN-1~18` | ✅ **已完成** | 无 | 已清零文案失实、Table 4/7 统计错配、记号与 SSOT 矛盾 |
| **P0 · Gate R56-B** | `R56-B1 ~ B4` + 补测 `E-1/E-2/E-3` | `U-CRIT-2` (R5 M2 / R6 C1), `U-CRIT-3` (R5 M7 / R6 C2,M2), `U-MAJ-1` (R6 M1) | ✅ **`R56-B1~B4` + `E-1/E-2/E-3` 全部完成** | 本地 `.pt` + Colab T4 (`E-1`) | `QA-OAS-Cum (+4 B, c_q'=1.0)` 达成 `0/1,056` 经验零失败、$T=500$ 全 PASS、$\sqrt{D}$ 斜率 `0.49–0.52`、单调性 `0` 违背、全 14 组 Base-CV、小样本双分离与 15 独立骨干（`0/1,242` 失败）闭环 |
| **P1 · Gate R56-C + R3-C** | `R56-C1 ~ C4` + `R3-C` + 固件 `QA-OAS-Cum` | `U-CRIT-1(路线B)`, `U-MAJ-3/4/7/8` | ✅ **已全部真板硅验证完成**（2026-12-21） | `R56-A/B` 完成 | **全部达成**：固件落地 `QA-OAS-Cum (+4 B)` + `Q7/Q7 (<128 KB, 121.65 KB, 单扇区 95.9 mJ, 0/20 vs 20/20 WCET)`；真片上 KWS 注册（`Base-15 95.0%` / `Novel-3 85.33%` / `All 90.86%`, `N=1,050`, `100%` 匹配 PT）与 Zero-20（`66.10%`, `N=1,000`）；$n=3$ 重复 INA219（CV `0.07–0.50%`）；全 8 KB 栈 `2,328–2,384 B`；板上稠密 `Deep SLDA` OOM (`+10,064 B`) 与 `194.20 KB` 对照 → **达 `A` 级完整无短板闭环** |
| **P2 · Gate R56-D** | `R56-D2 ~ D3` | `U-MIN-1/2/9/18` (归档 / 文献核验 / Tag；可选 MOSFET) | ✅ **`R56-D3` 已完成**（`R56-D2` 可选不阻塞） | `R56-C` 已完成 | 已完成 14 份 Round 1–4 归档（[`docs/archive/`](archive/README.md)）、22 篇已核验 BibTeX（[`paper_assets/references_r56_verified.bib`](../paper_assets/references_r56_verified.bib)）与里程碑 Tag `v3.1-r56-verified` |

```mermaid
flowchart LR
    A["Gate R56-A (P0, 0.5-1d)<br/>路线A止血 + Table4/7修复<br/>能耗/栈/记号纠偏 + SSOT瘦身"] --> B["Gate R56-B (P0, 2-2.5d, CPU)<br/>调参SLDA基线 + Fig5/Tab6重构<br/>A8累积界/D缩放 + 细网格CV<br/>Q10同批重跑 + 条件数审计"]
    B --> C["Gate R56-C (P1, 4-6d, F412ZG)<br/>路线B真注册+片上KWS准确率<br/>INA219重复+误差预算+拓扑<br/>8KB栈瘦身 + 板上稠密SLDA对照"]
    C --> D["Gate R56-D (P2, 视周期)<br/>D3必做: 文献并入+归档+Tag<br/>D1/D2可选: R3-C Q7 / MOSFET"]
```

---

## 1. Gate R56-A（P0）：立即止血、统计端点修复与文档卫生清理（0.5–1 天，0 硬件）

> **阶段目标**：不等待任何长实验，在 24 小时内彻底清零所有“审稿人读代码/表格即可直接证伪”的硬伤，为后续实验和正文写作建立干净基线。

| 工单 | 整改任务 | 涉及文件 | 具体改动内容 | 验收标准（DoD） |
| :---: | :--- | :--- | :--- | :--- |
| **`R56-A1`** | **CRIT-1 路线 A 立即止血 + 端到端范围限定** | `docs/phase3_stage_report.md`<br>`docs/board_f412_results.md`<br>`paper_assets/tables/table8_f412_hardware_e2e.tex`<br>`scripts/generate_paper_assets.py`<br>`README.md`<br>`paper_skeleton.md` | 1. 全仓撤除 `complete 48-sample new keyword enrollment`、`48 raw utterances`、`完整新关键词注册` 等不实表述；<br>2. 将当前 Stage 2 W5 严谨标注为 **`48× backbone forward + 6× batch_i8(8) + consolidate + A/B Flash commit` 计算与能耗微基准**，并显式写明输入为 2 条 KWS 测试样本交替重复 24 次、初始头为 G7a 合成头、无注册准确率；<br>3. 将 Stage 2 端到端范围统一限定为 **`spectrogram-to-label (backbone + head)`**，披露 STFT/Log-Mel 前端未计入；<br>4. 将 `E8-Val` 统一标注为 **`head-level, host-streamed features`**。 | 全仓 `grep` 零残留 `new keyword enroll`、`48-sample enrollment`、`complete enrollment`、`48 raw utterances`；所有表格与报告对 Stage 2 的语义描述 100% 与源码一致。 |
| **`R56-A2`** | **贡献排序重锚定与 Q7/零重试措辞收紧** | `docs/phase3_stage_report.md`<br>`docs/contribution_positioning_20261216.md`<br>`paper_skeleton.md`<br>`README.md` | 1. 贡献排序调整为：**C3 系统与硅验证主线** + **C2 经 A8 闭环的跨位宽免调参量化底噪收缩** + **C1 问题剖析与设计边界（辅助）**；<br>2. 全文将“确定性零失败保证”收紧为“**在全部测试轨与位宽上实现经验零初始失败（0/1,320）；固件保留有界回退重试兜底**”；<br>3. 在摘要与正文坦诚说明主部署 Q15 档位中 $\alpha_{\text{quant}} \sim 10^{-6}$ 不主导；凡提 Q7 均紧邻加注 `(simulation)`。 | 摘要、贡献表、正文与局限段口径完全自洽，无“Q7 已上板”或“绝对最坏情况保证”误导。 |
| **`R56-A3`** | **减法重构文献核查与 Module A / 流式 LDA 定位澄清** | `docs/literature_review_2023_2026_key_works.md`<br>`docs/phase3_stage_report.md`<br>`paper_skeleton.md` | 1. 定向检索 0.5 天：核实是否存在主流已发表二阶 CL 方法采用 $A - \sum \frac{N_c}{N}\mu_c\mu_c^\top$ 减法重构；<br>2. 若未检出主流代表实现，将 `E0c` 减法相消正式降格为“定点充分统计量设计空间中的自然反例（a natural but fragile one-pass construction）”，删除“经典方法普遍采用减法重构”表述；<br>3. 显式承认 `Deep SLDA` 原文即采用在线 Welford 秩一更新，将 Module A 定位为打包下三角定点存储与 `batch_i8` 工程协同；<br>4. 在标题副标与 Related Work 中明确界定本方法为 **共享协方差定点流式 LDA（Fixed-Point Streaming LDA）**，与 ACIL/GACL ridge 系列严格区分。 | 全文不存在“本文避免了 Deep SLDA 减法相消”类稻草人暗示；与 ACIL/GACL 和 Deep SLDA 的谱系边界清晰准确。 |
| **`R56-A4`** | **硬件、能耗与栈表述紧急纠偏（纯分析与文案）** | `docs/board_f412_results.md`<br>`docs/phase3_stage_report.md`<br>`paper_assets/tables/table8_f412_hardware_e2e.tex`<br>`scripts/generate_paper_assets.py` | 1. 全文删除 `exact energy`、`掉电安全`（改“撕裂写可恢复的 A/B 提交协议，经主机 NOR 撕裂写仿真 + 双板跨复位恢复验证”）、未实测的 CMSIS-NN `3×–4×`、“严格保守上界”（改“未启用 SIMD 的标量 C99 参考实现实测值”）；<br>2. 建立 INA219 不确定度传播预算（基于样本数 $N$、样本 SE、0.1 mA LSB、0.5% 增益、分流电阻容差、WFI 基线波动），为现有能耗附注不确定度估计，保留 2–3 位有效数字；<br>3. 端到端推理中分类头能耗改引 Stage 1 孤立测量 `85.6 µJ (~0.38%)`，Stage 2 增幅写作 **`< measurement uncertainty (≤ 0.6%)`**；`0.25%` 移至附录作为“在不确定度内的内部算术一致性核对”；补充 `predict_head`（`~105 mW` Flash XIP 连续取指+MAC）高于 `consolidate`（`~69 mW`）的物理机理；<br>4. 将 `888 B` 严格限定标注为 `Stage 1 head-only call-stack peak`，删除其代表全系统/Stage 2 栈峰值的表述；<br>5. 显式标注 F412 单 Bank Flash A/B 提交（`1.88–3.05 s`）为 **blocking commit**，并补入 Flash 寿命核算（`10,000` 次/扇区 × 2 槽 = `20,000` 次提交）；<br>6. 修正 `cos_sim = 1.0000001` 为 `1.000000`（附注 FP32 舍入内积）；在完成 `R56-C4` 前声明硬件能耗仅为单系统成本拆解而非相对基线优势。 | `table8_f412_hardware_e2e.tex` 与 `board_f412_results.md` 零 `exact`、零未测 `3×–4×`、零 `161 mW` 物理矛盾、零 `888 B` 越界标注；所有百分比带有效数字与不确定度说明。 |
| **`R56-A5`** | **Table 4 统计端点修复 + Table 7 同精度列 + 图表瑕疵同步** | `scripts/run_r3_rectification.py`<br>`results_summary/r3_paired_significance.csv`<br>`scripts/generate_paper_assets.py`<br>`paper_assets/tables/table1,2,4,7.tex`<br>`paper_assets/figures/fig1,fig3` | 1. 在 `run_r3_rectification.py` 中为 `std_b50_inc50` 补跑 **全 100 类 `Last`（$N=10,000$）** 的配对精确 McNemar + 10,000 次 Bootstrap + Holm 检验（与现有 `Novel-50` $N=5,000$ 分列存储，新增 `endpoint` 字段）；<br>2. 修改 `generate_paper_assets.py` 中 `_best_feasible_keys`，强制加粗列与 `sig_lookup` 绑定**同一检验终点**（Table 4 的 `Last` 与 `Novel-50` 各自按自身终点 Holm 判定加粗，消除接口错配）；<br>3. Table 1 / 2 / 4 表注全部显式写明：“展示均值为 3 随机类序平均；配对 $p$ 值、95% CI 与 Holm 加粗基于 seed-42 完整测试集”；将“预注册的 28 组”改为“设计时预先指定的 28 组（pre-specified）”；<br>4. Table 7 与报告 §2.2(f) 撤除“21/21 独立胜出”，改为 **“7 组场景×协议均达 3/3 种子领先（基于 3 任务 × 3 种子 = 9 个独立骨干）”**，并将差值列改为同精度 `Q15/Q15 vs Deep SLDA Q15/Q15 & FeCAM-Shared Q15/Q15`（附均值差与效应量，不宣称 $n=3$ 显著性）；<br>5. 修复 `phase3_stage_report.md#L222` `KWS 35w SiB` 行将 `Q15/Q7 (76.58%)` 与 `Q15/Q15 (76.52%)` 共同加粗；同步清理 `Fig. 1` / `Fig. 3` 已知瑕疵（同精度对齐、`Q7/Q7` 与 `Dense Q15/Q15` 补点、取消单种子 `Std B50 +0.5` 强标注）。 | `generate_paper_assets.py` 零报错重跑；Table 4 每列加粗与 `r3_paired_significance.csv` 同终点逐行匹配；Table 7 无跨精度差值列与“21/21”夸大。 |
| **`R56-A6`** | **记号规范、e0c 入库、日志勘误隔离与 SSOT 瘦身拆分** | `docs/phase3_stage_report.md`<br>新增 `docs/review_audit_ledger.md`<br>新增 `docs/verification_runbook.md`<br>新增 `docs/logs/ERRATA.md`<br>新增 `results_summary/e0c_subtraction_vs_welford_summary.csv`<br>`docs/logs/f412_stage2_e2e_d192_q15_raw_20261218.log` | 1. 数学记号全仓统一：$\|S\|_\infty \to \|S\|_{\max} = \max_{i,j}|S_{ij}|$；在 Method 明确说明 $\hat{\Sigma}=S/N$（MLE，避免早期除零）与 LDA 偏置采用**等先验 $\pi_c = 1/K$ 假设**；<br>2. 将本地 `results/e0c_adaptive_shrinkage/` 下 6 份原始 CSV 汇总为 `results_summary/e0c_subtraction_vs_welford_summary.csv` 并纳入 git；<br>3. 还原 `f412_stage2_e2e_d192_q15_raw_20261218.log` 删除第 73–74 行事后插入注释，将其迁入独立 `docs/logs/ERRATA.md`；<br>4. 清理 `phase3_stage_report.md` 全部 9 处历史过时状态（文献综述初稿状态、纯 C99 替换 TFLM 说明、`79.7 vs 86.95 KB` 与 `36 vs 30 KB` 保守估算说明、§1.4/§2.3/§3.1/§4.1/§5 更新），并将原 81 KB 报告拆分为精简有效 SSOT 主报告 + 独立历史评审台账（`review_audit_ledger.md`）+ 独立本地核验手册（`verification_runbook.md`）。 | SSOT 主报告体积精简至 `<35 KB` 且零内部状态矛盾；所有支撑论文主张的 CSV 全部位于 `results_summary/` 并纳入版本控制；原始串口日志逐字未篡改。 |

---

## 2. Gate R56-B（P0）：理论自洽、归因重构与数值单调性闭环（纯 CPU 2–2.5 天，0 云 GPU）

> **阶段目标**：彻底修复 Round 6 C1/C2/M1/M2 与 Round 5 M2/M7 指出的理论与归因裂缝，使 C2 从“经验调参常数”升级为“有实证误差分解、有累积修正界、有 $\sqrt{D}$ 缩放验证、有条件数分布”的硬核理论贡献。

| 工单 | 实验与整改任务 | 涉及脚本与产物 | 具体技术设计与执行细节 | 验收标准（DoD） |
| :---: | :--- | :--- | :--- | :--- |
| **`R56-B1`** | **Q15 扩展固定 $\epsilon$ 扫描 + `Deep SLDA (base-CV-tuned ε)` 强基线 + 重构 Table 6 & Fig. 5** | 新增 `scripts/run_r56_tuned_slda_and_attribution.py`<br>`results_summary/r56_fixed_shrink_extended_summary.csv`<br>`results_summary/r56_slda_base_cv_summary.csv`<br>`results_summary/r56_alpha_magnitude_audit.csv`<br>`paper_assets/figures/fig5_gain_decomposition.{pdf,png}`<br>`paper_assets/tables/table6_gain_decomposition.tex` | 1. **向小端扩展固定 $\epsilon$ 网格**：在 W8 CIL 3 轨（可扩展至全部主表场景）× `{Q15, Q10, Q7}` 上扫描 $\epsilon \in \{10^{-6}, 5\times 10^{-6}, 2\times 10^{-5}, 10^{-4}, 3\times 10^{-4}, 10^{-3}, 3\times 10^{-3}, 10^{-2}, 3\times 10^{-2}\}$，找出 Q15 真正最优 oracle 固定值；<br>2. **构建无泄漏 `Deep SLDA (base-CV-tuned ε)` 基线**：仅在基类或 Task 0 训练集内部做 5 折交叉验证选取每条轨的最优固定 $\epsilon_{\text{cv}}$（分别在 Q15 与 Q7 下评测），并与 `Deep SLDA (default 1e-4)`、`Fixed-ε Oracle`、`Wigner-only` 与 `QA-OAS` 并排对比；<br>3. **导出真实收缩量级表**：记录各轨终态与首任务的 `alpha_oas`、`alpha_quant`、`alpha_eff` 与 `eps_cv` / `eps_oracle` 数值对照；<br>4. **重构 Table 6 与 Fig. 5**：将原 Step 3 拆分为 **`Step 3a: 调优固定收缩 (1e-4 → tuned ε)`** 与 **`Step 3b: 免调参闭式自适应 (Wigner-only vs QA-OAS)`**，如实呈现各自精度增量与低位宽零失败收益。 | 全部 3 份新 CSV 入库；Table 6 & Fig. 5 重绘完成；明确量化“免调参 `QA-OAS` 对比调优固定 $\epsilon$ `Deep SLDA` 的真实精度差（含 MV2 可能微劣的诚实边界）”以及“跨位宽单套参数免调优的净优势”。 |
| **`R56-B2`** | **A8 升级为 P0：实测误差矩阵分解 + 多步重量化累积界推导与验证** | 新增 `scripts/run_r56_a8_wigner_theory_audit.py`<br>`results_summary/r56_a8_spectral_audit.csv`<br>`paper_assets/figures/fig7_wigner_theory_vs_empirical.{pdf,png}`<br>`firmware/tinyacl_mcu/tinyacl_v3.{h,c}` *(若验证通过则同步可选累积标量)* | 1. **误差来源四路分解**（覆盖全 10 轨 × `{Q15, Q12, Q10, Q7}` × 3 种子 = `1,056` 次求解）：<br>   - 在每步同步保留精确 FP32 参照 $\Sigma_{\text{FP32}}$，计算真实量化误差矩阵 $E_b = \hat{\Sigma}_b - \Sigma_{\text{FP32}}$；<br>   - 分别测量并对比：① **单步量化误差** $\|E_b^{(1)}\|_2$ vs **$T$ 步顺序重量化累积实测** $\|E_b^{(T)}\|_2$ 与 $-\lambda_{\min}(E_b^{(T)})$；② 真实特征协方差秩亏/死通道项 $\lambda_{\min}(\Sigma_{\text{FP32}})$；③ $\lambda_{\min}(\hat{\Sigma}_b)$；④ FP32 Cholesky 自身舍入余量；<br>2. **验证累积重量化修正界**：对比原始单步界 $\alpha_{\text{single}} = \sqrt{D/3}\,\Delta_T / N$ 与多步累积修正界：<br>$$\alpha_{\text{quant}}^{\text{cum}} = c_q^{\prime}\sqrt{\frac{D}{3}}\,\frac{\sqrt{\sum_{t=1}^{T} \Delta_{S,t}^2}}{N}$$<br>   检验实测 $\|E_b\|_2 / \alpha_{\text{quant}}^{\text{cum}}(c_q^{\prime}=1)$ 的比值分布，以及在微批流式场景（模拟 $T_{\text{fw}} \in \{10, 50, 250\}$）下累积界相比固定 $c_q=2$ 的自洽优势（注：MCU 端追踪 $\sum \Delta_{S,t}^2$ 仅需 **+4 B** 静态标量！）；<br>3. **产出出版级 Fig. 7**：双联图 — (a) **预测 $\|E_b\|_2$（单步界 vs 累积修正界）对实测 $\|\hat{\Sigma}_b - \Sigma_{\text{FP32}}\|_2$ 散点对照**（含 $y=x$ 参考线与 $R^2$/比值统计）；(b) **归一化实测 $\lambda_{\min}(\hat{\Sigma}_b)$ 随位宽分布 + 理论谱边界叠加 + Cholesky 成功/失败分离标记**。 | `r56_a8_spectral_audit.csv` 与 `fig7_wigner_theory_vs_empirical.pdf` 入库；彻底用定量数据替代旧版错误的 Tracy–Widom 解释，明确回答修正后 $c_q^{\prime}$ 能否收敛至接近 `1.0–1.25` 达成全轨零失败。 |
| **`R56-B3`** | **维度 $\sqrt{D}$ 缩放验证 + 细网格 LOTO/跨模态 CV 重跑** | `scripts/run_r56_a8_wigner_theory_audit.py`（合入）<br>更新 `scripts/run_r3_cq_loto_cv.py`<br>`results_summary/r56_dim_scaling_audit.csv`<br>`results_summary/r56_cq_fine_cv.csv` | 1. **受控维度缩放（严格区分合成与真实特征）**：构造各向异性协方差合成数据（模拟 ReLU 特征谱衰减），扫描 $D \in \{64, 128, 192, 256, 384\}$ × `{Q12, Q10, Q7}` × 5 种子，在双对数坐标下拟合 $\|E_b\|_2 / \Delta_\Sigma$ 与 $|\lambda_{\min}(E_b)| / \Delta_\Sigma$ 对 $D$ 的经验斜率（检验是否紧贴 `0.50`）与 $R^2$；补充说明真实特征截断仅作辅助参照以免改变原始分布；<br>2. **细网格 CV 重跑**：在网格 **`{0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 4.0}`** 上同时对原始单步界与累积修正界重跑 10 折 LOTO 与 2 折跨模态 CV；<br>3. **统一部署常数决策**：依据新 CV 与 A8 实测二选一锁定正文方案 — (a) 采用累积修正界（含其新选出的接近 `1` 的安全因子），或 (b) 保留原始单步形式但明确按细网格 CV 选用 `1.5` 或将 `2.0` 声明为“预指定 $2\times$ 工程安全因子（非细网格最小零失败阈值）”。 | `r56_dim_scaling_audit.csv` 显示受控合成斜率 $\approx 0.50 \pm 0.05$；`r56_cq_fine_cv.csv` 消除旧网格（无 1.5）与新数据之间的全部矛盾。 |
| **`R56-B4`** | **单环境确定性重跑排查 Q10 非单调 + 条件数与谱余量分布审计** | 新增 `scripts/run_r56_monotonicity_and_cond.py`<br>`results_summary/r56_deterministic_ablation_cond.csv` | 1. 在同一本地确定性环境（`torch.backends.cuda.matmul.allow_tf32 = False` / `torch.use_deterministic_algorithms(True)` 或纯 CPU IEEE-754 FP32）下，单脚本同批重跑全 10 轨 × `{Q15, Q12, Q10, Q7}` 的 `OAS-only`、`Wigner-only (cq ∈ {1.0, 1.25, 1.5, 2.0})` 与 `QA-OAS (cq ∈ {0.5, 1.0, 1.25, 1.5, 2.0, 4.0})`；<br>2. 核验每一格均严格满足 $\text{fail}(\text{QA-OAS}) \le \text{fail}(\text{Wigner-only})$ 且随 $c_q$ 单调非增，定位并记录此前 `2/30 vs 3/30` 的跨环境具体差异任务与最小特征值；<br>3. 同步记录全部求解的 **条件数 $\kappa(\hat{\Sigma}_b + \alpha_{\text{eff}} I)$**（中位数 / P95 / Max）与 **相对谱余量 $\lambda_{\min}(\hat{\Sigma}_b + \alpha_{\text{eff}} I)/\alpha_{\text{eff}}$**，定量解释 `c_q = 1.0` 未失败但病态解（$\kappa \gg 10^6$）拉低精度（`25.36%`）的机理，并证明选定安全系数将所有求解维持在良态区间。 | 单一真源 CSV 零非单调异常；提供完整的条件数与谱余量分布表，同步更新 Table 3 彻底消除 R6 M1 质疑。 |

---

## 3. Gate R56-C（P1）：F412ZG 物理硬件真闭环与测量严谨性升级（4–6 天，现有板卡）

> **阶段目标**：补齐 Stage 2 真实端到端学习准确率闭环（路线 B）、建立符合顶级嵌入式会议标准的 INA219 重复测量与误差预算、彻底解决 Stage 2 8 KB 栈安全隐患，并补充板上稠密 `Deep SLDA` 对照以量化 C3 的真实系统收益。

| 工单 | 硬件整改任务 | 涉及固件/脚本与日志产物 | 具体工程实施步骤 | 验收标准（DoD） |
| :---: | :--- | :--- | :--- | :--- |
| **`R56-C1`** | **CRIT-1 路线 B：F412ZG 真实片上端到端 KWS 注册 + 冷启动恢复 + Held-Out 准确率闭环** | `firmware/stm32f412_tinyacl/Core/Src/tinyacl_f4_p3_suite.c`<br>新增 `scripts/run_f412_vcp_e2e_kws.py`<br>`docs/logs/f412_stage2_real_enroll_kws_raw.log`<br>`docs/logs/f412_stage2_zero20_e2e_acc_raw.log`<br>`docs/board_f412_results.md`<br>`paper_assets/tables/table8_f412_hardware_e2e.tex` | 1. **彻底消除 G7b 状态副作用**：将 `tinyacl_f4_run_stage2_e2e_verify` 改为只读特征对齐校验（如需测 `sample_update` 时延则先恢复初始快照或移至独立窗口），保证每次实验均从干净的已提交状态起步；<br>2. **扩展 VCP 协议支持原始 `32×32×3` `int8` 张量流式传输**（零 App Flash `.rodata` 膨胀，规避当前 501.46/512 KB 限制）：新增命令帧 `CMD_E2E_UPDATE_RAW`、`CMD_E2E_PREDICT_RAW`、`CMD_COMMIT_AND_REBOOT_VERIFY`，芯片收到 `3,072 B` 原始语谱图后在片上运行 `tiny_dscnn_forward_i8`（30 KB Arena 复用 `ws->L_packed`）并串联 TinyACL 更新或 Flash-XIP 推理；<br>3. **真实 KWS 端到端注册闭环（≥3 个新词 × 3 轮）**：<br>   - 用真实 **KWS Base-15 训练集**流式建立初始分类头并提交 Flash，记录注册前 Base-15 官方测试集片上端到端准确率；<br>   - 从剩余 20 词的 **官方训练集（严格排除 `testing_list.txt`）** 选取至少 **3 个全新关键词**（每个新词 **48 条互不相同**的训练语段，日志记录精确样本索引/词名）；<br>   - 每新增 1 词执行：`48× 片上骨干前向 + 6× batch_i8(8) + consolidate + A/B 提交` → **擦空 RAM 复位并调用 `tinyacl_flash_recover()`** → 在 **不相交官方测试集** 上经片上骨干 + XIP 头评估：**旧类保持率、新类 Recall、Seen-Class 平均准确率、Cholesky retries、提交代际、DWT 时延与 INA219 能耗**；<br>4. **全量 KWS Zero-20 片上端到端准确率（回应 R6 M7-1）**：在 F412ZG 上经 VCP 原始语谱图完整跑通 KWS Zero-20（4 任务增量流），并在 **≥1,000 条（或全部 5,504 条）独立测试语谱图**上报告片上真实端到端准确率并与 PyTorch INT8 参考逐任务核对。 | 原始逐字串口与 INA219 日志入库；**零测试样本参与更新**；完整报告注册前/后旧类保持率、新类 recall、seen-class 准确率及 ≥1,000 样本片上端到端 KWS 精度（与 PyTorch 参考吻合）；完成后方可恢复“片上端到端新关键词注册与学习准确率”主张。 |
| **`R56-C2`** | **INA219 多轮独立重复测量、两点校准/误差预算与电源拓扑文档** | `firmware/stm32h7a3_tinyacl/Core/Src/ina219_meter_h7.c`<br>`docs/logs/f412_e7_repeat_runs_raw.log`<br>`docs/board_f412_results.md`<br>`paper_assets/tables/table8_f412_hardware_e2e.tex` | 1. **≥3–5 次独立上电 & 交叉乱序重复采集**：对 Stage 1 关键算子与 Stage 2 真实端到端窗口执行 3–5 次独立冷启动重复实验（打乱窗口顺序排查热漂移），计算真正的 **run-level 均值 ± SD 与 95% CI**；<br>2. **两点校准或完整误差预算**：使用万用表串表或已知精密负载电阻（如 100 Ω / 470 Ω 1% 金属膜电阻）对 INA219 电流读数做两点校准，或将 INA219 数据手册误差（0.1 mA LSB、0.5% 增益、偏置）、分流电阻标称容差与 WFI 静流波动合成完整系统不确定度预算表；<br>3. **完整电源与测量拓扑披露**：在 `board_f412_results.md` 与论文附录写清 JP5/IDD 断接方式、外部稳压供电来源、ST-LINK/SWD/USART3 在测量期间的连接状态及回灌电流核查结果（例如对比断开 vs 接通 VCP 时的 WFI 基线电流）。 | Table 8 与 `board_f412_results.md` 全部能耗数据带有 run-level `mean ± SD` 与合成 95% CI；电源拓扑与校准误差可独立复核。 |
| **`R56-C3`** | **Stage 2 全 8 KB 栈高水位实测与零 `.bss` 栈帧瘦身** | `firmware/stm32f412_tinyacl/Core/Src/main.c`<br>`firmware/stm32f412_tinyacl/Core/Src/tinyacl_f4_p3_suite.c`<br>`firmware/stm32f412_tinyacl/Release/Core/Src/tinyacl_f4_p3_suite.su`<br>`docs/logs/f412_stack_audit_raw.log` | 1. **零 `.bss` 增量栈帧瘦身**：在 Stage 2 前向/微批阶段，利用 `ws->L_packed`（`74,112 B`）扣除 `30,720 B` CNN Arena 后的 **`43,392 B` 闲置尾部空间** 暂存 `raw_in[3,072]` 与 `mb_feats[1,536]`（或静态复用），将 `tinyacl_f4_run_stage2_e2e_energy` 单函数栈帧从 `5,968 B` 降至 **`<1,500 B`**（`verify` 同理瘦身），确保链接总静态 RAM 仍严格维持 `162,300 B (+0 B)`；<br>2. **全 8 KB 栈区水印实测**：在 `main()` 入口早期（或启动汇编）对 `_estack - 8192` 至当前 `SP` 的全栈区涂色 `0xA5`，分别在 `Stage 1 G7a`、`Stage 2 G7b`、`Stage 2 Energy` 与 `VCP E2E Enroll` 执行完毕后扫描真实全系统栈高水位；<br>3. **静态最坏路径核验 + 编译守卫**：汇总 `.su` 静态调用图（计入 `p3_log`、`newlib printf` 与 SysTick/UART 中断栈帧），在编译选项增加 `-Wstack-usage=2048` 防止后续回归。 | `.su` 单函数峰值 `<2,048 B`；全 8 KB 栈实测高水位与剩余裕量（目标峰值 `<4 KB`、裕量 `>4 KB`）完整记录至日志并更新 Table 8（分列报告 Stage 1 与 Stage 2 栈高水位）。 |
| **`R56-C4`** | **F412ZG 板上稠密 `Deep SLDA Q15/Q15` 基线时延与能耗对照** | `firmware/stm32f412_tinyacl/Core/Src/tinyacl_f4_dense_baseline.c`（新增）<br>`docs/logs/f412_dense_slda_baseline_raw.log`<br>`docs/board_f412_results.md`<br>`paper_assets/tables/table8_f412_hardware_e2e.tex` | 1. 在相同 F412ZG 工程（Release `-O3`, 100 MHz, 相同 Flash XIP `W`, 相同 INA219 拓扑）下新增独立编译配置，实现稠密 $D\times D$ 布局的 `Deep SLDA (Dense Q15/Q15)`（`state` 含稠密 `int16_t S[192×192]`，`workspace` 含稠密 `float L[192×192]`）；<br>2. 实测并归档其 `.map` 静态 RAM（预期约 `194–198 KB` vs TinyACL `158.50 KB`）、`sample_update`、`batch_update(48)` 与稠密 Cholesky `consolidate` 的 DWT 时延与 INA219 重复能耗；<br>3. 客观对比打包下三角索引开销与稠密布局访存代价，用实测数据量化 C3 的真实硬件权衡（无论打包更快还是略慢均如实呈现）。 | F412ZG 稠密 `Deep SLDA` 原始 `.map`、DWT 与 INA219 日志入库；Table 8 增加板上基线对照行，彻底闭环 R6 M6 与 R5 m10。 |

---

## 4. Gate R56-D（P2 / 视周期决策）：扩展增强项、文献并入与仓库发版

| 工单 | 任务 | 优先级 / 触发条件 | 具体内容 | 验收标准（DoD） |
| :---: | :--- | :---: | :--- | :--- |
| **`R56-D1`** | **Gate R3-C：`Q7/Q7` C99 固件（`TINYACL_COV_BITS=7`）+ 实板重试 WCET 分布** | **条件性 P1/P2**（若在 2027-01 底前完成 `R56-A~C` 则执行；否则留作 TCAD 扩展版） | 在 `tinyacl_v3.{h,c}` 实现 `TINYACL_COV_BITS=7`（`int8_t S_cov[]`，状态减半至 `38.03 KB`），通过 GCC/Clang 双编译器回归，并在 F412ZG（及规划的 128 KB `NUCLEO-F411RE`）上实测 `TinyACL Q7/Q7` 恒定 `consolidate` 时延 vs `Deep SLDA Q7/Q7` / `OAS-only Q7` 触发 jitter 重试后的真实 P50/P95/WCET 时延分布。 | 原始实板 WCET 分布日志入库（彻底使 C2 拥有真机落地配置）；若暂缓，会议版保持 Q7 仿真定位且严禁出现未测 WCET 倍数。 |
| **`R56-D2`** | **可选物理增强：100× MOSFET 断电注入 / CMSIS-NN `__SMLAD` 实测** | **P2 可选** | ① 如论文坚持保留“power-fail safe”表述，则在 F412ZG `VDD` 串接 MOSFET 在擦写中途随机物理断电 100 次并记录回滚成功率；否则维持 `R56-A4` 的“撕裂写仿真 + 跨复位恢复”精准措辞。<br>② 如需展示 SIMD 加速后的真实端到端占比，再接入 CMSIS-NN 实测；否则永久不放未测倍数。 | 有原始日志则升级措辞，无日志则严格遵守 P0 收紧边界。 |
| **`R56-D3`** | **文献综述并入、历史归档、Git Push/Tag 与双盲 Artifact 准备** | **P1 投前必做**（`~0.5–1 天`） | 1. 逐篇核验 [`literature_review_2023_2026_key_works.md`](literature_review_2023_2026_key_works.md) 的 12 篇最小引用集（含 Zhang & Lyashev 2024、Scott & Tûma 2024、Osinsky 2024、Kulkarni et al. 2026、CORE-ACL 2026、LoRanPAC 2025、DE-KWS 2025 等）并正式融入 Related Work 与 Method 边界讨论；<br>2. 将 Round 1–4 的历史 `review_*` / `rectification_*` 与 `phase0/1/2_stage_report.md` 移至 `docs/archive/`；<br>3. 全仓执行 `git status` 检查、提交全部 R56 整改产物、`git push origin main` 并打里程碑 tag（如 `v3.1-r56-verified`）；<br>4. 准备双盲匿名仓库（`anonymous.4open.science`）与 8 页会议版图表裁剪清单。 | `git status` 洁净、`main` 与 `origin/main` 同步、版本 tag 与正文日志一一对应；双盲检查零作者/路径泄露。 |

---

## 5. 与 ICCAD 2027 / ESWEEK 2027 路线图衔接的建议排期

结合 [`iccad_submission_plan_20261216.md`](iccad_submission_plan_20261216.md)（假设 2027-03 底 / 04 中截稿，春节在 2027-02 初），建议以 **2 周密集攻坚**完成全部 P0 + P1 整改，随后从容进入英文写作与内审：

| 时间窗口 | 推进阶段 | 核心产出与里程碑校验 |
| :--- | :--- | :--- |
| **Day 1（12/20–12/21）** | **`Gate R56-A` 全部完成** | 路线 A 止血全仓生效；Table 4/7 统计修复与 `generate_paper_assets.py` 重跑通过；SSOT 拆分瘦身；`e0c` CSV 入库；原始日志勘误隔离。 |
| **Day 2–4（12/22–12/24）** | **`Gate R56-B` 全部完成** | `Deep SLDA (base-CV-tuned ε)` 强基线与新 Fig. 5 / Table 6 完成；**A8 误差分解 + 累积重量化界 + Fig. 7 + D 缩放**完成；细网格 CV 与 Q10 单环境确定性重跑 + 条件数分布完成。**（至此论文理论与统计链 100% 闭环）** |
| **Day 5–9（12/25–12/29）** | **`Gate R56-C` 全部完成** | F412ZG 全 8 KB 栈瘦身实测（`<1.5 KB` 帧）；**路线 B 真实 KWS Base-15 + ≥3 新词注册 & Zero-20 片上端到端准确率**日志入库；INA219 3–5 轮重复测量与不确定度传播表完成；F412 板上稠密 `Deep SLDA` 对照日志入库；更新终版 Table 8。**（至此达到 `A−` 投前硬件与实验门槛）** |
| **Day 10（12/30）** | **`R56-D3` 里程碑冻结** | 同步全部资产、文献综述引用核验、历史文档归档、`git push` + tag `v3.1-r56-verified`。 |
| **2027-01（弹性 2 周）** | **`R56-D1 / D2`（可选冲刺）** | 若目标在 ICCAD/CODES+ISSS 进一步拔高 C2 含金量，利用 1 月窗口补齐 `Gate R3-C (Q7/Q7 固件 + WCET)` 及 `100× MOSFET` 物理断电测试；若时间紧张则直接冻结实验进入英文成稿。 |
| **2027-02 ~ 03** | **英文论文撰写 + 预投稿审查** | 按 6–8 页篇幅完成英文初稿、双盲匿名化与 `pre-submission-reviewer` 五维终审，按时投出 **ESWEEK 2027 (CODES+ISSS)** 或 **ICCAD 2027**（后续扩充 30%+ 冲 **IEEE TCAD**）。 |

---

## 6. 降级预案矩阵（确保任何阻塞都不破坏论文诚实底线）

| 阻塞情形 | 自动触发的降级动作 | 必须同步守住的诚实红线 |
| :--- | :--- | :--- |
| **`R56-C1`（路线 B 原始语谱图 VCP 注册）调试超时** | 退守 `R56-A1` 路线 A：正文明确将 Stage 2 定位为“片上骨干+头端计算与能耗微基准（2 条样本重复）”，实板精度仅引用 `E8-Val`（明标 `head-level, host-streamed features`） | 全文、摘要、Table 8 永久禁用 `new keyword`、`48-sample enrollment`、`on-device CL accuracy` |
| **`R56-B2`（累积重量化修正界）在实测中仍需 $c_q^{\prime} > 1.5$** | 如实汇报四路分解结果（量化累积 + 步间相关性 + 死通道秩亏 + Cholesky 舍入），说明实测 $\|E_b\|_2$ 与理论预测的精确比值，将安全系数定位为“经实测标定与跨模态 CV 验证的经验安全因子” | 严禁继续用 Tracy–Widom 解释 1.5–2× 系数 |
| **`R56-B1`（base-CV 调优 `Deep SLDA`）在全部 Q15 轨道上逼近或持平 `QA-OAS`** | 全面切换论文主叙事为“**跨位宽、跨数据集免调参（zero per-dataset / per-bitwidth tuning）** + 低位宽稳定性 + 省 31–36 KB SRAM”，不再将 Q15 精度领先作为主要卖点 | 如实并列报告 `default 1e-4`、`base-CV-tuned` 与 `oracle` 三行，绝不隐藏反超轨道 |
| **`R56-C4`（F412 板上稠密基线）未及完成** | 仅保留 SRAM 理论/实测对比，Stage 2 能耗仅作单系统成本拆解 | 严禁宣称相对基线的端到端能效或速度优势 |
| **`R56-D1`（R3-C Q7 固件）未实施** | 会议版以 **C3（256 KB 硅验证系统）** 为第一贡献、**C2（经 A8 验证的量化底噪正则化）** 为方法/理论贡献；Q7 仅作仿真可移植性，留作 TCAD 扩展版 | 摘要/正文所有 Q7 数据紧邻标注 `(simulation)`，严禁出现未测 WCET 倍数 |

---

## 7. 整改闭环自动核验清单（执行完毕后必须全 PASS）

每完成一个 Gate，在本地工作区 `d:\Desktop\L-model\tiny-acl` 依次运行以下核验项并记录结果：

1. **全仓高危措辞红线扫描（`Gate R56-A` 必过）**：
   - 扫描 `docs/`、`README.md`、`paper_skeleton.md`、`paper_assets/tables/` 中是否残留：`exact energy`、`48-sample` / `48 raw utterances`（仅允许在 `ERRATA`/原始历史归档中出现）、`完整 48 样本新关键词`、`加速约 3×`、`21/21`（独立重复含义）、`掉电安全`（若未做 MOSFET 实测）、`\|S\|_\infty`、`1.0000001`。
2. **数据资产与表格一致性自动重生成（`Gate R56-A/B` 必过）**：
   - 运行 `python scripts/generate_paper_assets.py`，确认 `Fig. 1–7`、`Table 1–8` 与 `tables_auto.md` 零报错生成；
   - 核查 `Table 4` 的 `Last` 与 `Novel-50` 加粗均严格匹配 `r3_paired_significance.csv` 中对应 `endpoint` 的 Holm 判定。
3. **纯 C99 双编译器离线回归 + 编译期栈上限检查（`Gate R56-C` 必过）**：
   - 运行 `make -C firmware/tinyacl_mcu test_all` 与 `python scripts/run_host_gate_all.py`（GCC + Clang 0 warnings PASS）；
   - 检查 F412ZG 构建产物 `Release/Core/Src/*.su` 中任意函数单帧 `< 2,048 B`，且全 8 KB 栈 `0xA5` 水印实测裕量 `> 4 KB`。
4. **版本可追溯性核验（`Gate R56-D3` 必过）**：
   - `git status` 干净，所有 `results_summary/*.csv`（含 `e0c` 与 `r56_*`）和 `docs/logs/f412_*` 已提交并推送至 `origin/main`，打里程碑 tag。
