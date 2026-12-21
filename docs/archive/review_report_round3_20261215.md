# TinyACL v3.0 第三轮独立评估报告（Round 2 Gate A–D 闭环后复核）

> **评估日期**：2026-12-15
> **评估范围**：[paper_skeleton.md](../paper_skeleton.md)、[experiment_matrix.md](../experiment_matrix.md)、[phase2_stage_report.md](phase2_stage_report.md)（现行 SSOT）、[rectification_plan_round2_20261215.md](rectification_plan_round2_20261215.md)、[review_report_round2_20261215.md](review_report_round2_20261215.md)，并抽查了 [tables_auto.md](../paper_assets/tables/tables_auto.md)、`table1/2_*.tex`、`docs/logs/host_gate_g4_all_raw.log`、`docs/logs/h7a3_*_raw_20261215.log`（只看文件是否存在和关键行）。
> **方法与限制**：只读文档和数据，没有重跑 GPU 实验、Host Gate 或烧录板子。所有数字都取自上述入库文件。

---

## 0. 结论摘要

| 维度 | Round 2 评级 | **本轮评级** | 说明 |
| :--- | :---: | :---: | :--- |
| 工程推进与实验组织 | A− | **A** | Gate A–D 有真实产物：3 份 golden、双编译器日志、H7A3 三配置原始日志都已入库 |
| 证据可复现性 | C+ | **B+** | Host Gate 5 目标日志 PASS；H7A3 有 4 份原始串口日志。本轮没有独立重编 |
| 数据/口径准确性 | B− | **B** | OAS 计数、双轨 SRAM 已修正；但**主表 Δ 用的配置精度不一致**，“8/8 全部第一”的旧叙事又出现了（§2） |
| 方法/基线公平性 | B− | **B** | 补了 Plastic/Fixed-Cov Deep SLDA、量化 FeCAM、MCU 基线；还缺：固定收缩系数扫描、按精度对齐的对比、增益分解（§3） |
| 统计严谨性 | — | **C+** | “3 随机类序”对解析解来说几乎不产生方差，所以 ±std 不能当作显著性证据（§4） |
| 论文就绪度（DATE/DAC/ICCAD） | B− | **B+** | 修完 §2–§4 的文字和小规模补测（0 GPU 训练）后，可以开始写英文初稿；P3 完成后可以投 |
| 论文就绪度（MLSys/SenSys） | C+ | **C+ → B−** | 仍缺目标板端到端、能耗和真实部署场景，不建议投 |

**一句话结论**：Round 2 的三项 CRITICAL（Host 可复现、基线内存模型、OAS 计数）**已经实质闭环**。现在的主要风险不再是数据造假或不可复现，而是**审稿人会追问的叙事与统计口径**：(1) 头条 Δ 拿 Q15/Q15 和基线的 Q15/Q7 比；(2) Module B（Wigner 项）只在**没有部署的**低位宽协方差下起作用；(3) 3 类序 std 不构成统计证据；(4) 相对 Deep SLDA 的算法增量本质上来自“换成 OAS 收缩”。

---

## 1. 已确认闭环的事项（公平记录）

- **Gate A**：`host_gate_g4_all_raw.log` 中 D=179/D=192 Q7/D=192 Q15 三个 `[Gate G4 Result: PASS]` 都在，峰值 128.16 / 143.75 / 162.50 KB，与 tables_auto 一致。
- **Gate B**：Table 1/2 已有 `Deep SLDA (Fixed-Cov / Plastic)` × `FP32 / Q15Q7 / Q7Q7`、`FeCAM-Shared` × 三种精度、`QA-Cond`、FP32 Reference。内存改为 Actual Code Layout 加 Packed LB 双轨，回应了 Round 2 CRITICAL-2。
- **Gate C**：tables_auto §2 的计数逐项核对无误，包括 Q10 `42/72`（MV2 0/30, DSCNN 30/30, Audio 12/12）、Q7 `72/72`、`c_q=2` 下 `0/72`，以及 Q15 Naive 50.76 > QA-OAS 50.68。phase2 报告已如实写明。
- **Gate D**：`docs/logs/` 下有 `h7a3_d192_q7_*`、`h7a3_d192_q15_*` 原始日志；phase1 报告已加 `[HISTORICAL SNAPSHOT — SUPERSEDED]` 横幅。
- **量化无损**：TinyACL Q15/Q15（36.75%）≈ FP32 Packed Reference（36.72%）；音频 79.09% vs 79.15%。定点化本身没有损失，这一点有说服力。

---

## 2. MAJOR：叙事与数字口径问题（需改文字，0 算力）

### M1. 头条 Δ 拿 TinyACL Q15/Q15 和基线 Q15/Q7 比
来源：Table 1/2 原始行。

| 场景 | 文档宣称 | TinyACL 用的行 | **同精度 Q15/Q7 对齐后** |
| :--- | :---: | :---: | :---: |
| 视觉 Zero-Ov. vs Deep SLDA Q15/Q7 (34.12) | **+2.63** | Q15/Q15 36.75 | **+1.77**（35.89） |
| 视觉 Zero-Ov. vs FeCAM Q15/Q7 (31.10) | **+5.65** | Q15/Q15 | **+4.79** |
| 音频 35w vs Deep SLDA Q15/Q7 (76.44) | **+2.65** | Q15/Q15 79.09 | **+2.54** |
| 音频 Zero-20 Si-Blurry vs FeCAM Q15/Q7 (67.26) | **+8.43** | Q15/Q15 75.69 | **+8.15** |

- **可辩护之处**：D=192 时 TinyACL Q15/Q15 的峰值是 162.5 KB，**低于** Dense Q15/Q7 基线的 179.6 KB。所以这是“同等或更少 SRAM 下”的比较，本身成立。
- **要改的**：论文必须**明说比较基准是 iso-SRAM**，同时给出同精度 Δ。另外建议补 `Deep SLDA / FeCAM (Dense Q15/Q15)` 两行（D=192 约 110 KB state，仍然 < 256 KB），否则审稿人会认为挑了配置。

### M2. “8/8 列全部第一”违背了 Round 2 回复里“彻底退役全胜叙事”的承诺
- [experiment_matrix.md](../experiment_matrix.md#L33) 写着“Table 1（8/8 列）与 Table 4（2/2 骨干）所有 <256 KB 量化方法中 TinyACL 全部第一”。
- 实际情况：MV2 50%-Ov. 的 Si-Blurry 列是 TinyACL Q15/Q15 **50.74** vs FeCAM Q15/Q7 **50.73**（相差 0.01 pp）；同精度 Q15/Q7 则是 50.55 < 50.73。CIL 列 50.74 vs 50.68 也在量化舍入噪声以内。
- [paper_skeleton.md](../paper_skeleton.md#L30) Contribution 2 的“领先量化 FeCAM-Shared +0.5–8.4 pp”没有算进持平场景。
- **建议**：统一改为“零重叠视觉、音频、标准 B50 领先；同域 50%-Ov. 持平，优势是省 31 KB SRAM 和低位宽零失败”，与 phase2 §3.2 第 2 条保持一致。

### M3. 小的事实不一致
| 位置 | 问题 | 建议 |
| :--- | :--- | :--- |
| skeleton L14/L37 vs L25 | SRAM 区间一处写 `127.8–162.5 KB`，一处写 `128–163 KB`；tables_auto 最小值是 128.2（Host 是 128.16） | 核对 127.8 的来源（是否是 KWS Zero-20？），全文统一 |
| skeleton L31/L37 | “E8-Val 与 PyTorch 差 `0.000 pp`” | 实际是 Last 0.000 pp，AIA 0.014 pp，应如实写出 |
| phase2 L42 | “`c_q=4.0` 过收缩掉点更大” | 只在 Q10/Q7 成立；Q15 下 c_q=4 与 c_q=2 持平甚至略高（35.91 vs 35.89） |
| skeleton L24 | “固定过收缩损失 `0.19–8.43 pp`”把 Fixed-Shrinkage SLDA 和 FeCAM γ₁=1 两种方法的区间合成了一个 | 拆成两句分别给数 |

---

## 3. MAJOR：方法贡献与公平性（审稿人最可能追问）

### M4. Module B（Wigner 项）只在没有部署的位宽上有用
- 三个部署配置的**协方差都是 Q15**（Q15/Q7、Q15/Q15 中前一个 Q15 指协方差）。在 Q15 下 `OAS-only` 已经是 `0/72` 失败，Wigner 项只带来 `−0.01 ~ −0.20 pp` 的代价。
- Wigner 项真正起作用的 Q10/Q7 协方差，**没有任何一个 TinyACL 部署配置在用**，也没有上板。
- 另外，“失败”指的是**初始** Cholesky 失败，重试后仍然能出结果：Q7 下 OAS-only 与 QA-OAS 的最终精度只差 0.09 / 1.29 / 1.70 pp。因此“生死消融”的说法偏强。
- **两种出路（选一个）**：
  - (a) **加一个 Q10 或 Q7 协方差的部署配置**（state 约减半，例如 D=192 约 40 KB），给出完整精度、SRAM 和 H7A3 实测，让 Module B 变成“换取额外内存压缩的使能器”。
  - (b) 把 Module B 定位降为“**位宽可移植性 / 确定性时延保证**”（0 retries 意味着 WCET 可预测），并补上 retry 带来的时延抖动数据。

### M5. 收缩系数 `c_q=2.0` 是在评测轨道上选的
- `{0.5,1,2,4}` 的扫描和最终报告用的是同一批 10 条轨道。说“无逐数据集调参”属实，但它是**全局按测试集选定**的。
- **建议（只需 CPU，跑缓存特征即可）**：
  - 做留一轨交叉验证：在 9 条轨道上选 c_q，再在剩下 1 条上验证；
  - 或在正文说明 c_q=1 对应 Wigner 半圆律谱边界 $\Delta\sqrt{D/3}$，c_q=2 是 2 倍安全裕量，即有理论先验，不是拟合出来的。

### M6. Fixed-Shrinkage 只测了 `1e-4` 一个值
- 在 Q10 下，`Fixed-Shrinkage SLDA 1e-4` 本身就是 `0/72` 失败，与 QA-OAS 相差 0.04–0.33 pp。
- 审稿人会问：调大一点的固定收缩（`1e-3`、`1e-2`）在 Q7 是否也能 0 失败，精度损失又有多少？
- **建议**：补一组 `{1e-3, 3e-3, 1e-2}` × Q7/Q10 的扫描（CPU，分钟级）。如果固定收缩必须逐位宽、逐数据集调才安全，QA-OAS “自适应、免调参”的卖点就立住了。

### M7. 相对 Deep SLDA 的增益分解与新颖性
- Table 1 中 `Deep SLDA (Plastic, Dense Q15/Q7)` 的 34.12%，与消融里 `Fixed-Shrinkage SLDA (1e-4, online cov) Q15` 的 34.12% **完全相同**。这说明二者是同一算法，TinyACL 相对 Deep SLDA 的同精度增益（+1.77 pp）**完全来自把收缩换成 OAS**。
- OAS（Chen et al., 2010）是现成方法，审稿人可能把论文看成“Deep SLDA + OAS + 打包定点”的增量工程。
- **建议**：在 Sec. 5 加一张**增益分解瀑布图**：Deep SLDA → +OAS → +Wigner → +Packed（省 SRAM）→ +Q15 原型（用省下的 SRAM 换精度），并把**定点数值协同设计**（Chan/Welford 零相消、Wigner 底噪界、零 W-RAM XIP）明确定为主新颖性，而不是精度。
- 另外请核对：主表 Deep SLDA 使用的收缩系数是否就是原论文的默认值 `1e-4`。

### M8. O-FSCIL† 是简化重实现
它在所有场景都落后 10–17 pp，容易被看作稻草人基线。正文需要说明：简化了哪些部分、为什么无法复现原版（例如原版依赖的骨干/显式记忆），并把头条对比的重点放在 Deep SLDA/FeCAM 上。

---

## 4. MAJOR：统计口径

### M9. “3 随机类序”几乎不产生方差
- 解析或闭式持续学习的**最终解与类序无关**：Table 1 中所有 FP32 方法的 Last std 都是 `±0.00`。量化方法的 `±0.01–0.07` 只是舍入路径不同造成的噪声。
- 所以 std 很小**不代表结论稳健**；+0.45 pp 这类差距没有统计检验支撑。只有 AIA 和 Si-Blurry 才对类序敏感。
- **建议（按成本从低到高）**：
  1. 对测试集做**配对 bootstrap 或 McNemar 检验**（CPU，零训练）：主表每个“领先/持平”判断都给出 95% CI 或 p 值；
  2. 正文明说 std 来自类序，并说明 Last 对精确解法与类序无关；
  3. 条件允许时，补 2–3 个**骨干训练种子**（E1 已有脚本，Tiny-DSCNN 80 KB 训练成本低），这才是真正的方差来源。

---

## 5. Phase P3 风险提示（按计划执行即可，提前留意）

| 风险 | 说明 | 建议 |
| :--- | :--- | :--- |
| 端到端 SRAM | 公式 `max(Forward_Arena, Workspace)` 假设骨干激活 Arena ≤ Cholesky 工作区（D=192 约 74.6 KB），而且 VCP 流式输入还要一个原始图像/MFCC 缓冲区 | 上板前先用 TFLM/CMSIS-NN 的 arena 报告确认，并把输入缓冲区计入 |
| “端到端”的定义 | 如果 F412 收的是 VCP 传来的**特征**，就不算端到端；必须传**原始输入**、在板上跑骨干 | 实验协议里写清楚，避免审稿误会 |
| INA219 分辨率 | 转换时间约 0.5 ms 起；F412 上 predict_head 估计约 1–1.5 ms，单次窗口测不准 | 已规划 N=500–1000 次重复积分，正确；另外要报告分流电阻、量程、静态电流扣除方法 |
| Flash 布局 | D=192 每槽需要 2×128 KB 扇区，A/B 两槽共 512 KB；固件必须从 Sector 0 启动。剩余 4×16+64+3×128 = 512 KB，计算无误 | 链接脚本里显式固定扇区映射，并入库 `.map` |
| 掉电拉拔 | 目前只有仿真加跨复位验证 | 可用 GPIO 控制 MOSFET 在擦写中途切电 100 次，成本很低，能明显增强持久化声明 |

---

## 6. 建议的执行清单（按优先级）

| 优先级 | 项目 | 成本 | 对应 |
| :---: | :--- | :--- | :--- |
| **P0** | 全文统一 Δ 口径（iso-SRAM 说明加同精度 Δ）；删掉“8/8 全部第一”；修 M3 的四处不一致 | 文字，约 1 h | M1–M3 |
| **P0** | 测试集配对 bootstrap/McNemar，主表加 CI 或显著性标记 | CPU，约 1 h | M9 |
| **P1** | Fixed-Shrinkage 系数扫描；c_q 留一轨交叉验证 | CPU，约 1 h | M5, M6 |
| **P1** | 增益分解瀑布图；补 Dense Q15/Q15 基线两行 | CPU，约 1–2 h | M1, M7 |
| **P1** | 决定 Module B 的定位：加 Q10/Q7 协方差部署配置（推荐，需 H7A3 补测）或降格 | 0.5–1 天 | M4 |
| **P2** | 骨干多种子（2–3 个） | GPU 少量 | M9 |
| **P3** | 按 §5 执行 F412ZG + INA219 | 硬件 | — |

> [!IMPORTANT]
> P0 和 P1 都不需要云 GPU。完成后就可以直接开始英文初稿（Sec. 1–5.4），不必等 P3。

---

## 7. 需要作者确认的问题

1. **目标会议和截稿时间**：DATE 还是 DAC/ICCAD？这决定是否值得为 M4(a) 补低位宽协方差部署配置。
2. **主表 Deep SLDA 的收缩系数**：是否与 Hayes & Kanan 原文默认值一致（`1e-4`）？是否试过原文的其他设置？
3. **SRAM 区间里 `127.8 KB` 的来源**（KWS Zero-20？），以便统一全文。
4. **P3 的 F412 实验**是否打算从 PC 流式传入**原始输入**（真正的端到端），还是只传特征？
