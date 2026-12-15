# TinyACL v3.0 — Quantization-Aware Second-Order Analytic Continual Learning Under 256 KB SRAM

**Bare-Metal Fixed-Point Streaming Second-Order Continual Learning on Sub-256 KB Microcontrollers**

> **项目当前状态（100% 以 `results_summary/` 与 `scripts/generate_paper_assets.py` 为单一事实真源）**：
> - ✅ **Phase P0（红线止血与统一口径）**：统一对称峰值 SRAM 公式（`State + max(Arena, Workspace) + 8 KB Stack + 5 KB HAL`），自动输出 E0 预注册裁决 [`e0_verdict.json`](results_summary/e0_verdict.json)（`BRANCH_B_LESS_IS_MORE_NATIVE_D_WINS`），E1 全部 `.pt` 权重完成同 checkpoint FP32/INT8/INT4 复验，H7A3 首测日志与精简 CSV 全部纳入 Git 追踪。
> - ✅ **Phase P1（决定性消融 + 核心基线补齐 + 协议合规，已全部跑完并入库 `results_summary/`）**：
>   - **`R-P1-1` 生死消融（3-Seed 视觉 & 音频）**：纯 **`OAS-only (c_q=0)`** 在 `Q10` 与 `Q7` 下发生 **100% 初始 Cholesky 失败**（`Q7` 跨三场景 **`72/72` 失败 / 228 次抖动重试**）；固定 **`Deep SLDA (1e-4)`** 在 `Q15` 过正则掉点 `-1.8~-3.7 pp` 且在 `Q7` 仍大面积失败（`48/72`）；**`QA-OAS (c_q=2.0)`** 是唯一实现 **全精度、全模态 `0/72` 初始失败（0 重试）** 同时维持最高 `Q15` 精度的最小整数安全边界。
>   - **`R-P1-2 & R-P1-4` 核心基线与多类序/标准协议**：补齐 **`Deep SLDA`（Hayes & Kanan, CVPRW 2020）** 与 **`FeCAM`（Goswami et al., NeurIPS 2023）**，完成 **真多类序 3-Seed 视觉 2×2**、**标准 `B50-Inc50`（`T0=50 + 10×5`）** 及 **3-Seed 音频 KWS** 评测。
>   - **`R-P1-3` 音频 `Raw Ridge` 崩盘归因审计**：定位旧实现 `LowRankQRLS` 对 `C` 全局 Q7 缩放叠加 740 次 mini-batch 重定量导致的下溢 Bug；修复为按类独立缩放的 Clean `raw_q15`（`71.49%`）及最优调参 `raw_fp32`/`cos_head`（`74.17–76.78%`）后，TinyACL（`78.98–79.09%`）仍稳定领先 **`+2.20 ~ +7.49 pp`**。
> - ✅ **Phase P2（C99 裸机引擎补完 + STM32H7A3 真 Bank-2 NOR Flash + 真实 10 任务 CIFAR-100 `E8-Full`，100% 真机闭环 PASS）**：
>   - **5 套 Host Gate G4/G7a 全过（0 warnings）**：`D=179 Q15/Q7` (`8.05e-6`)、`D=192 Q15/Q7` (`2.06e-5`)、`D=192 Q15/Q15` GCC & Clang (`1.51e-5`)、以及 `-DTINYACL_BENCH_NO_W_RAM` 严格 NOR Flash 掉电回滚仿真。
>   - **NUCLEO-H7A3ZI-Q @ 280 MHz 真机 2 轮全闭环实测**（Release `-O3`, `0 errors, 0 warnings`，完整原始日志见 [`docs/logs/h7a3_p2_serial_raw_20261215.log`](docs/logs/h7a3_p2_serial_raw_20261215.log)）：静态 RAM（`data+bss`）降至 **`120.26 KB`**（`0 B` W-RAM），`0xA5` 调用栈实测峰值仅 **`864 B (0.84 KB)`**；真 Bank-2 双扇区 Flash 连续执行 **`Gen 13→36`（24 次擦写切换，`avg_erase=55.3 ms`、`avg_prog=167.9 ms`、`err=0`）** + XIP 推理 **`0.3266 ms`**；**真实 10 任务 CIFAR-100 `E8-Full`** 达成 **`AIA=66.80%`（PyTorch `66.79%`, `d=0.014 pp`）**、**`Last=46.20%`（PyTorch `46.20%`, `d=0.000 pp`）**、擦空 RAM 冷启动恢复 **`46.20% PASS`**、`0` 次 Cholesky 重试！
> - 🔄 **Phase P3（待硬件到货）**：在 **ST NUCLEO-F412ZG（`STM32F412ZGT6`，256 KB 连续 SRAM1 无 CCM，DS11581/RM0402）+ INA219** 上完成物理 `<256 KB` 端到端骨干延迟与活跃窗口能耗终测。

---

## 核心方法与 Phase P1 统一口径实测摘要

**TinyACL v3.0** 针对物理 SRAM ≤256 KB 的裸机 MCU（无原生 FP16 算术，零动态堆分配），直接在冻结 INT8 极小骨干的原生特征维度（$M=D\in\{179, 192\}$）构建三项算法-数值-硬件协同模块：
1. **Chan/Welford 在线半正定（PSD）`Q15/Q7|Q15` 累加器**：零额外状态字节（`40–75 KB`），彻底消除 $\frac{1}{N}A^{(Q15)}-\Sigma_{\text{between}}^{(Q7)}$ 导致的混合精度灾难性相消；
2. **Wigner 量化底噪感知收缩（`QA-OAS`，固定理论安全系数 $c_q=2$，无逐数据集调参）**：$\alpha = \alpha_{\text{OAS}}(\Sigma_{\text{within}}, N) + c_q\sqrt{D/3}\,\frac{\|S\|_\infty}{N(2^{b-1}-1)}$；
3. **存储-计算解耦的零 `malloc` 纯 C99 运行时 + 真双扇区 A/B NOR Flash XIP**：打包下三角 `Q15` 散度 + 按类独立缩放 `Q7` 或 `Q15` 原型（`TINYACL_PROTO_BITS=7|15`）+ 硬件 `FP32` FPU 原地打包 Cholesky（与前向激活 Arena 时分复用）+ 零 W-RAM 流式写入双扇区 NOR Flash（`commit_magic` 原子提交 + CRC32 掉电自动回滚 + Flash XIP 零 RAM 分类头推理）。

### 关键结果一览（Phase P1 SSOT：3 个独立随机类序 / 3 Seeds 均值，格式：`AIA / Last Acc %`）

> **统一对称峰值 SRAM 口径**：所有方法（含全部基线与 TinyACL）均按
> $$\text{Peak SRAM} = \text{State} + \max(\text{Forward\_Arena},\ \text{Solver\_Workspace}) + 8\text{ KB (Stack)} + 5\text{ KB (HAL)}$$
> 计算（`D=179` Cholesky 工作区 `65.03 KB`，`D=192` 为 `74.62 KB`）。标 `†` 为基于相同冻结 INT8 特征的 head-only 复现基线。完整 4 张 LaTeX 主表见 [`paper_assets/tables/`](paper_assets/tables/) 与 [`tables_auto.md`](paper_assets/tables/tables_auto.md)。

| 模态与场景（INT8 冻结骨干，3 独立类序 / 3 Seeds） | TinyACL 统一峰值 SRAM (`Q15Q7 / Q15Q15`) | O-FSCIL† (1st-Order) | Deep SLDA (Plastic FP32) | FeCAM-Shared (FP32) | **TinyACL v3.0 (`Q15Q7 / Q15Q15`)** | FP32 Reference |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **视觉标准 `B50-Inc50`** (`MV2-Tiny`, `T0=50 + 10×5`) | **`128.2 / 145.6 KB`** | `45.09 / 34.22` | `48.90 / 38.95` | `49.74 / 39.58` | **`49.75 / 39.92`** (`+5.70 vs O-FSCIL`)<br>**`49.81 / 39.96`** (`+1.01 vs SLDA`) | `49.81 / 39.89` |
| **视觉标准 `B50-Inc50`** (`Tiny-DSCNN` 80 KB Flash) | **`143.8 / 162.5 KB`** | `45.98 / 37.85` | `50.54 / 43.45` | `49.94 / 42.71` | **`50.89 / 43.89`** (`+6.04 vs O-FSCIL`)<br>`50.96 / 43.82` | `50.95 / 43.82` |
| **视觉 50%-Ov. 多类序** (`MV2-Tiny`, CIL / Si-Blurry) | **`128.2 / 145.6 KB`** | `63.52 / 48.73`<br>`53.18 / 48.73` | `64.56 / 50.44`<br>`55.40 / 50.44` | `64.81 / 50.76`<br>`54.73 / 50.76` | **`64.56 / 50.74`**<br>**`55.68 / 50.74`** | `64.56 / 50.66`<br>`55.67 / 50.66` |
| **视觉零重叠 C10→C100** (`Tiny-DSCNN`, 全 100 未知类) | **`143.8 / 162.5 KB`** | `31.19 / 20.74`<br>`20.81 / 20.74` | `46.63 / 34.15`<br>`36.64 / 34.15` | `43.31 / 31.11`<br>`32.56 / 31.11` | **`49.24 / 36.75`** (`+16.01 vs O-FSCIL`, **`+2.60 vs SLDA`**)<br>**`39.81 / 36.71`** | `49.29 / 36.72`<br>`39.82 / 36.72` |
| **音频 KWS 35 词（B15 预训练）** (Speech Commands v2) | **`130.8 / 137.4 KB`** | `82.38 / 68.77`<br>`72.88 / 63.24` | `86.93 / 76.47`<br>`80.65 / 73.11` | `85.68 / 74.55`<br>`78.90 / 71.03` | **`88.41 / 79.09`** (**`+2.62 vs SLDA`**, 超过 60× 大 FeCAM OOM `78.35`)<br>**`83.12 / 76.52`** (**`+3.41 vs SLDA`**) | `88.44 / 79.15`<br>`83.19 / 76.62` |
| **音频 KWS 零重叠** (20 全未知新词, 官方跨说话人划分) | **`127.8 / 131.6 KB`** | `72.03 / 60.44`<br>`64.85 / 58.51` | `81.39 / 72.74`<br>`76.09 / 71.54` | `78.14 / 68.57`<br>`72.50 / 67.18` | **`84.46 / 76.62`** (**`+3.88 vs SLDA`**, `+16.18 vs O-FSCIL`)<br>**`79.60 / 75.69`** (**`+4.15 vs SLDA`**, 超过 FeCAM OOM `72.11`) | `84.54 / 76.69`<br>`79.74 / 75.71` |

- **R-P1-1 生死消融一锤定音**：在 3-Seed 视觉与 3-Seed 音频上，纯 **`OAS-only (c_q=0)`** 在 `Q10` 触发 `30/30`（视觉）与 `12/12`（音频）初始失败，在 `Q7` 触发 **`72/72`（100% 失败，228 次重试）**；固定 `Deep SLDA (1e-4)` 在 `Q15` 掉点 `-1.8~-3.7 pp` 且在 `Q7` 仍失败 `48/72`；只有 **`QA-OAS (c_q=2.0)`** 实现全位宽、全模态 **`0/72` 初始失败（0 重试）**！

### STM32 裸机真机实测摘要（NUCLEO-H7A3ZI-Q @ 280 MHz，Phase P2 100% 实测闭环）

| 验证维度（`D=179, K=100, Q15/Q7`, Release `-O3`） | 首测实测值（RAM `s_W_buf`） | **Phase P2 真机实测值（零 W-RAM + 真 Bank-2 Flash + `E8-Full`）** |
| :--- | :---: | :--- |
| **E5 静态 RAM (`data + bss`) & `0xA5` 栈水位** | `194,644 B (190.08 KB)` | **`123,148 B (120.26 KB)`**（`-69.82 KB`）+ 实测 TinyACL 调用栈 **`864 B (0.84 KB)`**（总实测 `121.10 KB << 256 KB`） |
| **双扇区 A/B Bank-2 NOR Flash 持久化与 XIP** | 内存态 CRC32 | 跨复位 **`Gen 13→36` 连续 24 次硬件擦写提交**（`avg_erase=55.3 ms`、`avg_prog=167.9 ms`、`err=0x00000000`），`XIP=PASS`, `PingPong=PASS` |
| **E6 算子延迟（280 MHz DWT）** | `predict_head 0.203 ms` / `batch(48) 0.751 ms/样` / `consolidate 81.75 ms` | **`predict_head (Flash XIP) 0.3266 ms`**（仅 `+0.124 ms` 换省 `71.6 KB` RAM）/ `update_i8(200) 0.616 ms/样` / **`consolidate 80.58 ms`** |
| **Gate G7a + `E8-Full`（真实 10 任务 CIFAR-100）** | 合成 `max_rel_err=8.17e-6`, `top1=32/32` | **Gate G7a PASS** (`8.17e-6`, `32/32`) + **真实 10 任务 `E8-Full` 2 轮真机 PASS**：**`AIA=66.80%` (PT `66.79%`, `d=0.014 pp`)**, **`Last=46.20%` (PT `46.20%`, `d=0.000 pp`)**, 擦空 RAM 冷启动恢复 **`46.20% PASS`**, `0` 重试 |

---

## 仓库目录结构

```text
tiny-acl/
├── README.md                                  # 项目总览与复现入口（当前文件）
├── paper_skeleton.md                          # 论文逻辑骨架（v3.0 整改同步版）
├── experiment_matrix.md                       # 全阶段实验验证矩阵（E0–E8 + P1/P2/P3）
├── docs/
│   ├── phase0_e0_guide.md                     # 阶段零环境搭建与 E0 操作指南
│   ├── phase0_stage_report.md                 # 阶段零报告（含 E1 4 类子集勘误）
│   ├── phase1_stage_report.md                 # 阶段一多模态主结果与图表解读
│   ├── phase2_stage_report.md                 # ★ Phase P0–P2 实事求是阶段总结报告（含全部局限与边界审计）
│   ├── board_h7a3_results.md                  # ★ NUCLEO-H7A3ZI-Q @ 280 MHz 真机实测记录（P0 + P2）
│   ├── review_report_20261215.md              # 独立技术评审报告
│   ├── review_response_20261215.md            # ★ 评审意见逐条回复文档
│   ├── rectification_plan_20261215.md         # ★ P0–P3 整改执行方案（实时销号台账）
│   └── logs/                                  # ★ H7A3 首测与 Phase P2 真机完整串口原始日志
├── results_summary/                           # ★ 全部核心实测 CSV/JSON 真源（含 Phase P1 全量汇总，纳入 Git）
├── paper_assets/                              # ★ 论文出版级图表（Fig.1–4 PDF+PNG）与自动化 LaTeX 表格（Table 1–4）
├── firmware/
│   ├── tinyacl_mcu/                           # ★ 零 malloc 纯 C99 裸机引擎（Q15/Q7 & Q15/Q15 + 双扇区 Flash HAL + E8-Full）
│   │   ├── tinyacl_v3.h / tinyacl_v3.c        # Chan/Welford PSD + Wigner QA-OAS + 原地 Cholesky + 双扇区 A/B Flash + INT8 零 RAM 批更
│   │   ├── tinyacl_flash_sim.h / .c           # Host 严格 NOR Flash 仿真器（0xFF 擦除 / 1→0 物理约束 / 掉电撕裂注入）
│   │   ├── tinyacl_stm32_bench.h / .c         # Gate G7a + 0xA5 栈水位线 + E8-Full 真实 10 任务 CIFAR-100 套件
│   │   ├── tinyacl_e8_real_data.h / .c        # 真实冻结 INT8 MobileNetV2-Tiny CIFAR-100 特征流（539 KB .rodata）
│   │   └── test_host_bitexact.c / Makefile    # Host Gate G4（test_d179 / test_d192 / test_d192_q15）
│   └── stm32h7a3_tinyacl/                     # ★ NUCLEO-H7A3ZI-Q STM32CubeIDE 独立工程（含 Bank-2 真 Flash 驱动与 E8-Full）
├── src/tinyacl/                               # 核心 PyTorch 仿真库（含 DeepSLDA / FeCAM / 统一 sram_estimator.py）
├── scripts/                                   # 一键复现脚本（含 run_p1_rectification.py / export_e8_real_stream.py / generate_paper_assets.py）
└── configs/                                   # YAML 实验配置（含预注册阈值）
```

---

## 快速复现指南

### 1. 一键由 `results_summary/` 重生成全部论文图表（Fig.1–4）与 LaTeX 表格（Table 1–4）
```bash
python scripts/generate_paper_assets.py
```

### 2. 编译并运行 3 组规格的纯 C99 Host Gate G4（含双扇区 NOR Flash 掉电回滚仿真）
```bash
make -C firmware/tinyacl_mcu test_d179       # D=179 Q15/Q7:  state=50.13 KB, ws=65.03 KB (8.05e-6)
make -C firmware/tinyacl_mcu test_d192       # D=192 Q15/Q7:  state=56.12 KB, ws=74.62 KB (2.06e-5)
make -C firmware/tinyacl_mcu test_d192_q15   # D=192 Q15/Q15: state=74.88 KB, ws=74.62 KB (1.51e-5)
```

### 3. STM32 物理板级部署（Phase P2 H7A3 & Phase P3 F412ZG）
- **跨核对照板（`ST NUCLEO-H7A3ZI-Q` @ 280 MHz，Bank-2 真 Flash + 10 任务真实 CIFAR-100 `E8-Full`）**：
  在 STM32CubeIDE 中刷新 `firmware/stm32h7a3_tinyacl` → **Project → Clean** → 选择 **Release (`-O3`)** 编译烧录（已自动配置 `-DTINYACL_BENCH_NO_W_RAM -DTINYACL_ENABLE_E8_REAL_STREAM`；**严禁修改 `PWR_DIRECT_SMPS_SUPPLY`**），通过 ST-LINK VCP (`115200 8N1`) 读取 Gate G7a + Bank-2 Flash 擦写计时 + 10 任务 E8-Full 完整串口报告；
- **主目标板（物理 ≤256 KB，待到货终测）**：`ST NUCLEO-F412ZG`（`STM32F412ZGT6`，Cortex-M4F @ 100 MHz，**256 KB 连续 SRAM1 无 CCM** [ST DS11581 / RM0402]，1 MB Flash）+ `INA219`。
