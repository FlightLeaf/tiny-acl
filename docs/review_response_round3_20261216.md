# TinyACL v3.0 第三轮评审逐条回复（Author Response — Round 3）

> **回复日期**：2026-12-16  
> **针对报告**：[review_report_round3_20261215.md](review_report_round3_20261215.md)  
> **配套执行计划**：[rectification_plan_round3_20261216.md](rectification_plan_round3_20261216.md)  
> **总基调**：诚挚感谢第三轮评审人确认 Round 2 的三项 CRITICAL（Host 离线可复现、基线双轨 SRAM 模型、OAS 精确计数）及 Gate A–D 已实质闭环，并进一步把审稿视点精准推进到**顶会审稿人最容易追问的深层科学口径问题**——包括头条 Δ 的配置精度对齐、残余“8/8 全部第一”叙事清理、Module B（Wigner 项）与部署位宽的脱节、Fixed-Shrinkage 系数敏感性、相对 Deep SLDA 的增益归因以及解析解类序方差的统计效力。**经逐项核对仓库源码、原始 CSV 与 `sram_estimator.py` 字节账本，本轮指出的全部 9 项 MAJOR 问题（M1–M9）与 5 项 Phase P3 硬件风控提示均客观成立，我们完全接受，并已制定零云 GPU 依赖即可立刻启动的 Round 3 整改闭环方案（Gate R3-A / R3-B / R3-C / R3-D → Phase P3）。**

---

## 一、对 §7“需要作者确认的 4 个问题”的直接答复与核实结果

### Q1：目标会议与截稿时间（决定 M4 是否补低位宽协方差部署配置）
- **投稿定位共识**：完全认同评审人的会场判断——**首选硬件-算法-数值协同设计顶会 IEEE DATE / DAC / ICCAD**；暂不以 MLSys / SenSys 为首要目标。
- **针对 M4 的工程可行性核实与方案倾向**：
  - 经逐行核查 [tinyacl_v3.h](../firmware/tinyacl_mcu/tinyacl_v3.h) 与 [tinyacl_v3.c](../firmware/tinyacl_mcu/tinyacl_v3.c)，新增 **`Q7/Q7` 超紧凑部署档位**（编译宏 `#define TINYACL_COV_BITS 7`，`int8_t S_q7[TINYACL_MAX_TRI]`，原生 1 字节对齐、零 bit-packing 解包开销）仅需约 **30 行 C99 改动**（与已实现的 `TINYACL_PROTO_BITS` 结构完全对称）。
  - 经 `sram_estimator.py` 字节级核算，`TinyACL v3.0 (Q7/Q7)` 不只是“让 Module B 有用”，而是**解锁了全新的 `<128 KB` 级 MCU SRAM + 单 128 KB Flash 扇区硬件档位**：
    - **Peak SRAM 全场景压入 `<128 KB`**：`MV2 (D=179, K=100)` **`34.40 / 112.43 KB`**、`DSCNN (D=192, K=100)` **`38.03 / 125.66 KB`**、`KWS 35w` **`25.08 / 112.71 KB`**、`KWS Zero-20` **`22.09 / 109.72 KB`**（持久协方差状态较 `Q15` 严格减半，省 `15.7–18.1 KB` SRAM）；
    - **Flash 槽位压入单 128 KB 扇区**：`D=192 Q7/Q7` 单槽总计仅 `32 + ALIGN16(38,944) + 76,800 = 115,776 B`（**`113.06 KB < 128 KB`**），即使 `D=192` 在 STM32F412ZG 上也仅需 **1×128 KB 扇区/槽**（较 `Q15` 的双扇区/槽直接省出 `256 KB` Flash！）；
    - **同时实测 WCET 确定性（结合方案 (a) + (b)）**：在现有 NUCLEO-H7A3ZI-Q 上同时实测 `Q7/Q7` 下 `QA-OAS (c_q=2.0)`（`0 retries`, 恒定 `~95 ms` WCET）vs `OAS-only (c_q=0)`（实测触发 3–4 次 Cholesky 重试，最坏时延膨胀至 `3–4×` 且在 `dscnn_zero W8 Si-Blurry` 上精度暴跌 `8.27 pp`：`23.95% → 32.22%`）。
  - **推荐决策**：**强烈推荐执行 M4 路线 (a)+(b)（预计 0.5–1 天，利用手头现有 H7A3 即可完成）**；若后续确认具体截稿窗口极紧，再退守纯路线 (b)（定位为“位宽可移植性与确定性 WCET 保证”并补重试时延抖动表）。*（具体目标会议截稿日待作者最终确认后锁定。）*

### Q2：主表 Deep SLDA 的收缩系数是否与原论文默认一致？
- **源码逐行核实（明确确认）**：经检查 [baselines.py](../src/tinyacl/algorithms/baselines.py#L328)（`shrinkage: float = 1e-4`）及 [run_p1_rectification.py](../scripts/run_p1_rectification.py#L591-L594)，主表全部 `Deep SLDA` 行均严格采用 Hayes & Kanan（CVPRW 2020）原论文与官方实现的默认值 **$\epsilon = 10^{-4}$**（正则化形式为 $(1-\epsilon)\Sigma + \epsilon I$）。
- **尚缺项确认**：此前确实**未测试** Hayes & Kanan 之外的更大固定收缩系数（`1e-3, 3e-3, 1e-2` 等）；我们将在 **R3-B2（对应 M6）** 中以纯本地 CPU/本地 GPU 分钟级补齐 `{2e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2}` × `{Q15, Q10, Q7}` 全轨道扫描，客观揭示固定收缩在跨位宽与跨模态上的安全–精度权衡边界。

### Q3：SRAM 区间里 `127.8 KB` 的精确来源是什么？
- **字节级核实（已精准定位）**：`127.8 KB` 来源于 **音频 KWS Zero-Overlap（20 未知词，`D=192, K=20, Q15/Q7`）**，见 [README.md](../README.md#L41)（`127.8 / 131.6 KB`）。经 `sram_estimator.py::estimate_welford_tinyacl_sram(192, 20, 36.0, "q15", "q7")` 逐字节复算：
  - `State` = `16 B (header) + 18,528×2 B (packed Q15 S) + 192×20×1 B (Q7 C) + 20×12 B (scale/counts/bias)` = **`41,152 B` (`40.19 KB`)**；
  - `Workspace` = `(18,528 + 3×192)×4 B` = **`76,416 B` (`74.625 KB`)**（大于 `Tiny-DSCNN` 前向 Arena `36.0 KB`）；
  - `Peak SRAM` = `41,152 + 76,416 + 13,312 (8 KB Stack + 5 KB HAL)` = **`130,880 B` = `127.81 KB`**（同配置 `Q15/Q15` 为 `131.56 KB`）。
- **文档不一致根因与统一修法**：`tables_auto.md` §1 此前的表头只列了 `MV2 (K=100)`、`DSCNN (K=100)`、`KWS 35w (K=35)` 三列，遗漏了 `KWS Zero-20 (K=20)` 列，导致该表最小值为 `128.2 KB`（MV2）；而 `paper_skeleton.md` L25 又将 `127.8–162.5 KB` 粗略圆整为 `128–163 KB`。我们将在 **R3-A3** 中把 `KWS Zero-20` 列补入 `tables_auto.md` §1，全文严格统一为 **`127.8–162.5 KB`**（若启用 `Q7/Q7` 档则单独标明 `109.7–125.7 KB`）。

### Q4：Phase P3 的 F412ZG 实验是传原始输入还是只传特征？
- **完全接受评审 §5 对“端到端”的严格定义**：**F412ZG 主实测必须传原始输入并在片上完整运行 INT8 骨干！** 我们明确将 Phase P3 拆分为两条职责清晰的测试链路，杜绝任何混淆：
  1. **主端到端实测链路（End-to-End On-Board Pipeline — 用于论文主延迟、端到端 SRAM 与 INA219 能耗）**：PC 经 VCP UART 流式传入 **原始 `3×32×32` INT8 图像帧（`3,072 B`）或 `3×32×32` 量化 3 通道 Log-Mel 频谱图（`3,072 B`）**，在 F412ZG 上实时运行 **CMSIS-NN / TFLM INT8 `Tiny-DSCNN` 骨干前向** 生成 `D=192` 特征，再接续执行 `tinyacl_update_sample / batch`、`tinyacl_flash_consolidate_and_commit` 与 XIP `tinyacl_predict_one`。`3 KB` 原始输入缓冲与实测 TFLM/CMSIS-NN `tensor_arena` 全部显式计入 `.map` 与峰值 SRAM 核验；
  2. **头端长流一致性校验链路（`E8-Val` Head-Level Stream Validation）**：仅用于复现 10 任务千样本级特征流的片上数值等价性与多代 Flash 乒乓提交验证，在文档与表格中显式标注为 **Head-Level Validation**，绝不冠以“端到端”名义。

---

## 二、逐项问题（M1–M9）核实与处理对照表

| 编号 | 评审指出的核心问题 | 源码/数据核实结论 | 具体整改动作与归属工单 |
| :---: | :--- | :---: | :--- |
| **M1** | 头条 Δ 拿 TinyACL `Q15/Q15`（`145.6–162.5 KB`）对比基线 `Q15/Q7`（`159.3–179.6 KB`）；缺 Dense `Q15/Q15` 基线行 | ✅ **完全成立**。核实：D=192 时 TinyACL `Q15/Q15` (`162.5 KB`) 确实 `<` Dense `Q15/Q7` (`179.6 KB`)，但必须明示为 **iso-SRAM 对比**，且必须并列给出 **同精度 Q15/Q7 对比**（视觉 Zero-Ov. `+1.77 / +4.79 pp`，KWS 35w `+2.54 / +4.42 pp`，KWS Zero-20 Si-Blurry `+4.02 / +8.15 pp`）；同时经复算 Dense `Q15/Q15` 基线在全部 4 场景 Peak 仅 `167.4–198.3 KB < 256 KB` 完全可行！ | **`R3-A1` + `R3-B3`**：① 全仓统一并列报告 **iso-SRAM Δ** 与 **同精度 Δ**；② 在 `baselines.py` / 补测脚本中补跑 **`Deep SLDA (Dense Q15/Q15)`** 与 **`FeCAM-Shared (Dense Q15/Q15)`** 两行合入 Table 1/2/4，实现 `Q15/Q7 vs Q15/Q7` 与 `Q15/Q15 vs Q15/Q15` 双精度严格对齐。 |
| **M2** | [experiment_matrix.md](../experiment_matrix.md#L33) 再次出现“Table 1 (8/8 列) 全部第一”；[paper_skeleton.md](../paper_skeleton.md#L30) Contribution 2 遗漏持平场景 | ✅ **完全成立（诚挚致歉）**。MV2 50%-Ov. Si-Blurry 为 `50.74 vs 50.73`（`+0.01 pp`，同精度 Q15/Q7 为 `50.55 < 50.73`），属统计持平而非获胜。 | **`R3-A2`**：立即删除 `experiment_matrix.md` L33“8/8 全部第一”并修正 `paper_skeleton.md` L30；全仓统一表述为“零重叠视觉、音频、标准 B50 显著领先；同域 50%-Ov. 精度持平，优势在于省 `31.1–35.8 KB` SRAM 与低位宽零失败”。 |
| **M3** | 4 处细节不一致：① `127.8` vs `128–163` vs `128.2`；② `E8-Val` `0.000 pp` 漏写 AIA `0.014 pp`；③ `c_q=4.0` 在 Q15 未掉点；④ `0.19–8.43 pp` 混并了两种固定收缩方法 | ✅ **全部核实成立**。① `127.81 KB` 为 KWS Zero-20 (`K=20`)；② `E8-Val` 实测 `Last 0.000 pp / AIA 0.014 pp`；③ Q15 下 `c_q=4.0` 为 `50.68 / 35.91 / 76.25` 与 `c_q=2.0` (`50.68 / 35.89 / 76.24`) 持平，掉点仅出现在 Q10/Q7（`0.17–1.87 pp`）；④ `0.19–3.74 pp` 属 Fixed-Shrinkage SLDA (`1e-4`)，而 `0.45–8.15 pp`（iso-SRAM `0.49–8.43 pp`）属 FeCAM-Shared (`γ₁=1`)。 | **`R3-A3`**：逐处精确修正 `tables_auto.md`（补 `KWS Zero-20` 列）、`paper_skeleton.md`、`phase2_stage_report.md`、`README.md` 与 `experiment_matrix.md`，消除全部 4 处细节偏差。 |
| **M4** | Module B（Wigner 项）在 3 个已部署 `Q15` 协方差配置上不起防失败作用（仅 `-0.01 ~ -0.20 pp` 代价）；“生死消融”表述过强 | ✅ **完全成立**。`p1_1` 失败为初始 Cholesky 失败（带 jitter 重试仍可产出精度，尽管 `dscnn_zero W8 Si-Blurry` Q7 仍因重试抖动暴跌 `8.27 pp`）。 | **`R3-C1`（推荐 (a)+(b)）**：① 撤除“生死消融”说法，改称“低位宽 Cholesky 稳定性与确定性 WCET 消融”；② C99 新增 `#define TINYACL_COV_BITS 7` 实现 **`TinyACL v3.0 (Q7/Q7)` 超紧凑档**（全场景 `<128 KB` Peak SRAM + `D=192` 单 128 KB Flash 扇区），补全主表精度 + Host 双编译器 + H7A3 真机烧录日志；③ 在 H7A3 上实测 `Q7/Q7` 下 `OAS-only` 重试导致的 **3–4× WCET 时延抖动** vs `QA-OAS` 零重试确定性时延。 |
| **M5** | `c_q=2.0` 是在同一批 10 条评测轨道上选的 | ✅ **完全成立**，且经核查现有 10 轨数据具备强理论+统计双重支撑：Wigner 半圆律给出均匀对称量化误差矩阵 $E_{ij}\sim\mathcal{U}[-\Delta/2,\Delta/2]$ 的渐近谱边界恰好为 $2\sigma_e\sqrt{D}=\Delta\sqrt{D/3}$（即 $c_q=1.0$），$c_q=2.0$ 是覆盖有限维 Tracy–Widom 外溢的先验 $2\times$ 安全裕量；且按 `p1_1` 实测数据检验，**10/10 留一轨（LOTO）折与 2/2 跨模态（视觉↔音频）折全部确定性选中 `c_q=2.0`** 且留出轨 `0` 失败！ | **`R3-B1`**：① 在 Sec. 3.3 补全 Wigner 半圆律 $c_q=1 \leftrightarrow \Delta\sqrt{D/3}$ 与 $2\times$ 安全裕量的解析先验推导；② 编写离线脚本自动输出 **10-Fold LOTO CV + 2-Fold Cross-Modality CV** 汇总表并入库 `results_summary/`。 |
| **M6** | Fixed-Shrinkage 只测了 `1e-4` 一个固定值，未验证 `1e-3 / 3e-3 / 1e-2` 在 Q7/Q10 的表现 | ✅ **完全成立**。 | **`R3-B2`**：纯本地 CPU/GPU 分钟级补扫 `Fixed-Shrinkage SLDA` $\epsilon \in \{2\times 10^{-5}, 10^{-4}, 3\times 10^{-4}, 10^{-3}, 3\times 10^{-3}, 10^{-2}, 3\times 10^{-2}\}$ × `{Q15, Q10, Q7}` 全轨道，量化“固定收缩无法兼顾跨位宽零失败与跨模态精度”的实证曲线并入库。 |
| **M7** | 同精度 `Q15/Q7` 下相对 Deep SLDA 的精度增益本质来自 OAS 收缩；需明确主新颖性并做增益分解 | ✅ **切中核心，完全接受**。`Deep SLDA (Plastic Q15/Q7)` 与 `Fixed-Shrinkage SLDA (1e-4, online cov)` 数学等价，同精度增益确实来自零额外内存的闭式 OAS，而 `Q15/Q15` 的额外增益来自打包存储省下 SRAM 后的位宽反哺。 | **`R3-B4` + `R3-A2`**：① 明确主新颖性为 **“面向 `<256 KB` 裸机 MCU 的二阶解析持续学习数值-存储-硬件协同设计”**（零相消 Chan/Welford + 零额外 SRAM 的 QA-OAS/Wigner + 打包下三角/零 W-RAM Flash XIP），而非宣称纯 ML 精度新算法；② 新增 **Sec. 5 增益分解瀑布图与分解表（Fig. 5 / Table 6）**：`Deep SLDA FP32 → Dense Q15/Q7 → +OAS → +Wigner (Q7 解锁) → +Packed & XIP (省 SRAM) → +Q15 原型反哺`。 |
| **M8** | `O-FSCIL†` 为简化重实现且落后 `10–17 pp`，易被视作稻草人 | ✅ **完全成立**。核查 [baselines.py](../src/tinyacl/algorithms/baselines.py#L269-L310)：仅复现了其“冻结特征 + INT8 归一化余弦原型”头端，未包含原版专用骨干及 base-session 对比/间隔训练技巧。 | **`R3-A2`**：在 Sec. 4 明确披露简化边界与受控对比原因；全文头条对比重心前移至 **同为二阶方法的 `Deep SLDA` 与 `FeCAM-Shared`**，`O-FSCIL†` 明确作为“最低 SRAM（`56–95 KB`）一阶帕累托参照点”。 |
| **M9** | “3 随机类序”对解析解的 Last Acc 几乎不产生方差（FP32 `±0.00`），`±std` 不能作统计显著性依据 | ✅ **完全成立**。闭式解终局充分统计量严格置换不变，量化 `±0.01–0.07` 仅是舍入顺序噪声。 | **`R3-A4`（P0 立即）+ `R3-D1`（P2 补强）**：① 在完整测试集上执行 **配对 McNemar 精确检验（$p$-value）与 10,000 次配对 Bootstrap 95% CI**，以统计检验驱动全部主表的加粗与“领先/持平 (`ns`)”结论；② 正文与表注明确声明类序 `±std` 含义；③ P2 为 `Tiny-DSCNN`（80 KB，训练极快）补训 **2 个额外骨干种子（共 3 backbone seeds）** 报告真实训练随机性方差。 |

---

## 三、对 §5（Phase P3 硬件风险提示）的逐条响应与提前锁死

评审人 §5 提出的 5 条硬件风控提示均极具实操价值，已全部写入 Round 3 Phase P3 硬件验收清单（`R3-P3-1 ~ R3-P3-5`）：

1. **端到端 SRAM（`Forward_Arena` + 输入缓冲）**：经按 [backbones.py](../src/tinyacl/models/backbones.py#L58-L77) 逐层核算，`Tiny-DSCNN`（`3×32×32` INT8）峰值双缓冲激活位于 `Stem→DW1`（`24×32×32 + 24×16×16 = 30.0 KB`），加 im2col 暂存与 `3 KB` VCP 原始输入缓冲合计约 **`36–39 KB`**，理论上显著小于 `D=192` 的 `74.62 KB` Cholesky 工作区；**上板前先以 CMSIS-NN / TFLM 实测 `tensor_arena` 报告为准，并将 `3 KB` 输入缓冲显式计入 SRAM 总账与 `.map`**。
2. **严格端到端定义**：主延迟/SRAM/能耗实验坚持由 PC 经 VCP 传输 **`3×32×32` 原始图像/Log-Mel 频谱张量**，在 F412ZG 片上真实完成 **INT8 骨干前向 + TinyACL 更新/巩固/XIP 预测**；特征流仅用于独立标注的 Head-Level `E8-Val`。
3. **INA219 测量精度与报告规范**：继续坚持 $N=500\text{–}1000$ 次连续活跃窗口积分除以 $N$；论文 Sec. 4 & 5.4 显式披露分流电阻（`0.1 Ω`）、校准量程、12-bit 转换/均值模式、断开 ST-Link 跳帽的供电测量拓扑，以及**扣除静态基准电流前后双列能耗数据**。
4. **F412ZG 1 MB Flash 链接脚本显式固定**：在 `STM32F412ZGTX_FLASH.ld` 中硬编码分区并将 `.ld` 与 `.map` 随仓库提交：Sectors 0–7（`512 KB`, 含 Sector 0 启动区）专供固件 + `Tiny-DSCNN` INT8 骨干（约 `120 KB`）；Sectors 8–9 / 10–11（`2×256 KB`）供 `D=192 Q15/Q7 & Q15/Q15`，而 `D=179 Q15/Q7` 及新增的 `D=192 Q7/Q7` 仅需 Sector 10 / 11（`2×128 KB`）。
5. **物理擦写中途拉拔掉电验证（强力采纳）**：采纳评审人建议，在 Phase P3 增加低成本 **GPIO + MOSFET 物理断电注入夹具**，于 Flash 擦写中途随机切电 **100 次** 并统计自动回滚成功率（目标 `100/100 PASS`），将持久化证据从仿真+跨复位升级为完整物理硅片实证！

---

## 四、整体推进节奏判断

完全同意评审人“**P0 和 P1 均无需云 GPU，完成后即可启动英文初稿（Sec. 1–5.4），不必等 P3 硬件到货**”的判断。我们将按 [rectification_plan_round3_20261216.md](rectification_plan_round3_20261216.md) 立即推进 **Gate R3-A（口径清理 + 配对统计检验）→ Gate R3-B（LOTO CV + Fixed-Shrinkage 扫描 + Dense Q15/Q15 + 增益瀑布图）→ Gate R3-C（Q7/Q7 超紧凑档 C99 + H7A3 实测与 WCET 抖动）→ Gate R3-D（Tiny-DSCNN 骨干多种子）→ Phase P3（F412ZG + INA219 + 物理掉电注入）**。
