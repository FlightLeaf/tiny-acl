# TinyACL v3.0 — Quantization-Aware Second-Order Analytic Continual Learning Under 256 KB SRAM

**Bare-Metal Fixed-Point Streaming Second-Order Continual Learning on Sub-256 KB Microcontrollers**

> **项目当前状态（以 `results_summary/` 与 `scripts/generate_paper_assets.py` 为单一事实真源）**：
> - ✅ **Phase 0（E0 预注册门控 & 机理诊断）**：自动化裁决 `BRANCH_B_LESS_IS_MORE_NATIVE_D_WINS`（见 `results_summary/e0_verdict.json`），在固定线性 RP + `<256 KB` 预算下证伪扩维路线，并发现混合精度减法重构的灾难性相消。
> - ✅ **Phase 1（视觉 2×2 全因子 + 音频 KWS 3-Seed 仿真）**：在视觉 CIFAR-100（8 组）与音频 Speech Commands v2（4 组）的冻结 INT8 特征评测中，均在 `<256 KB` 统一峰值 SRAM 内取得最佳量化精度；**Phase P1 计划补齐 `Deep SLDA`、`FeCAM`、`OAS-only (c_q=0)` 消融与视觉多类序重跑**（见 [docs/rectification_plan_20261215.md](docs/rectification_plan_20261215.md)）。
> - ✅ **Host Gate G4（纯 C99 零 `malloc` 裸机引擎）**：GCC 16.2 & Clang `-std=c99 -O3 -Wall -Wextra -Werror -pedantic` 零警告通过（`D=179`: `state=50.13 KB`, `ws=65.03 KB`；`D=192`: `state=56.12 KB`, `ws=74.62 KB`；相对 Logit 误差 **`8.05e-6`**）。
> - ✅ **STM32 真机首测（跨核对照，NUCLEO-H7A3ZI-Q @ 280 MHz，Gate G7a 合成特征冒烟）**：Release `-O3` 零警告通过（`D=179, Q15/Q7`；`predict_head` **`0.203 ms`**、`batch_update(48)` **`0.751 ms/样本`**、`consolidate` **`81.75 ms`**、`max_rel_err=8.17e-6`、`top1=32/32`、内存态 `CRC32=PASS`；完整串口原始日志见 [docs/logs/h7a3_serial_raw_20261215.log](docs/logs/h7a3_serial_raw_20261215.log)）。
> - ✅ **论文图表与 LaTeX/Markdown 表格资产**：4 张高清矢量图（PDF + 300 DPI PNG）+ 3 张 Booktabs LaTeX 主表 + 自动同步 Markdown 表（全部基于统一 Peak SRAM 口径生成）。
> - 🔄 **Phase P1 / P2 / P3（进行中）**：补齐 `OAS-only` / `Deep SLDA`、实现真实双扇区 NOR Flash 驱动与 `Q15/Q15` C99 分支、修复 `NO_W_RAM` XIP 预测路径、并在到货后的 **ST NUCLEO-F412ZG（`STM32F412ZGT6`，256 KB 连续 SRAM1 无 CCM，DS11581/RM0402）+ INA219** 上完成物理 `<256 KB` 端到端与能耗终测。

---

## 核心方法与统一口径实测摘要

**TinyACL v3.0** 针对物理 SRAM ≤256 KB 的裸机 MCU（无原生 FP16 算术，零动态堆分配），直接在冻结 INT8 极小骨干的原生特征维度（$M=D\in\{179, 192\}$）构建三项算法-数值-硬件协同模块：
1. **Chan/Welford 在线半正定（PSD）`Q15/Q7` 累加器**：零额外状态字节（`40–56 KB`），彻底消除 $\frac{1}{N}A^{(Q15)}-\Sigma_{\text{between}}^{(Q7)}$ 导致的混合精度灾难性相消；
2. **Wigner 量化底噪感知收缩（`QA-OAS`，固定理论安全系数 $c_q=2$，无逐数据集调参）**：$\alpha = \alpha_{\text{OAS}}(\Sigma_{\text{within}}, N) + c_q\sqrt{D/3}\,\frac{\|S\|_\infty}{N(2^{b-1}-1)}$；
3. **存储-计算解耦的零 `malloc` 纯 C99 运行时**：打包下三角 `Q15` 散度 + 每类独立缩放 `Q7` 原型（`Q15` 原型 C99 分支在 Phase P2 实现）+ 硬件 `FP32` FPU 原地打包 Cholesky（与前向激活 Arena 时分复用）+ CRC32 校验头（真 HAL NOR Flash 驱动在 Phase P2 落地）。

### 关键结果一览（3 Seeds `42/43/44` 均值，格式：`AIA / Last Acc %`）

> **统一对称峰值 SRAM 口径**：所有方法（含全部基线与 TinyACL）均按
> $$\text{Peak SRAM} = \text{State} + \max(\text{Forward\_Arena},\ \text{Solver\_Workspace}) + 8\text{ KB (Stack)} + 5\text{ KB (HAL)}$$
> 计算（`D=179` Cholesky 工作区 `65.03 KB`，`D=192` 为 `74.62 KB`）。标 `†` 为基于相同冻结 INT8 特征的 head-only 复现基线；标 `*` 的 `Q15/Q15` 原型模式当前为仿真验证（C99 固件支持在 Phase P2 补齐）。

| 模态与场景（INT8 冻结骨干） | TinyACL 统一峰值 SRAM (`Q15Q7 / Q15Q15*`) | O-FSCIL† (1st-Order) | CORE-ACL (SeedRP512) | Raw Ridge ($M=D$) | **TinyACL v3.0 (`QA-OAS`)** | FP32 Reference |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **视觉 50%-Overlap** (`MV2-Tiny`, CIL / Si-Blurry) | **`128.2 KB`** / —<br>(`<256 KB`) | `60.67 / 48.89`<br>`46.90 / 48.97` | `55.18 / 38.69`<br>`51.46 / 38.68` | `56.92 / 41.87`<br>`53.63 / 41.85` | **`61.66 / 50.21`**<br>**`50.29 / 50.13`** | `61.84 / 50.32`<br>`49.96 / 50.12` |
| **视觉 50%-Overlap** (`Tiny-DSCNN` 80 KB Flash) | **`143.8 / 162.5 KB`**<br>(`<256 KB`) | `58.41 / 47.03`<br>`46.03 / 47.13` | `53.98 / 39.64`<br>`51.49 / 39.76` | `57.15 / 43.22`<br>`54.36 / 43.18` | **`61.59 / 49.77`**`*`<br>**`50.67 / 49.88`**`*` | `61.58 / 49.76`<br>`50.65 / 49.86` |
| **视觉零重叠 C10→C100** (`Tiny-DSCNN`, 全 100 未知类) | **`143.8 / 162.5 KB`**<br>(`<256 KB`) | `29.80 / 20.63`<br>`19.78 / 20.54` | `37.63 / 25.88`<br>`37.08 / 25.80` | `42.59 / 30.27`<br>`40.71 / 29.09` | **`46.85 / 35.50`**`*` (`+14.9 pp`)<br>**`37.02 / 35.57`**`*` (`+15.0 pp`) | `46.85 / 35.55`<br>`37.07 / 35.58` |
| **音频 KWS 35 词（B15 预训练）** (Speech Commands v2) | **`130.8 / 137.4 KB`**<br>(`<256 KB`) | `82.38 / 68.77`<br>`72.88 / 63.24` | `83.72 / 69.65`<br>`73.85 / 63.29` | `42.93 / 40.80`<br>`35.88 / 37.51` | **`88.41 / 79.09`**`*` (`+10.3 pp`)<br>**`83.12 / 76.52`**`*` (`+13.3 pp`) | `88.44 / 79.15`<br>`83.19 / 76.62` |
| **音频 KWS 零重叠** (20 全未知新词, 官方跨说话人划分) | **`127.8 / 131.6 KB`**<br>(`<256 KB`) | `72.03 / 60.44`<br>`64.85 / 58.51` | `76.99 / 66.05`<br>`65.89 / 63.66` | `58.27 / 42.39`<br>`52.12 / 44.49` | **`84.46 / 76.62`**`*` (`+16.2 pp`)<br>**`79.60 / 75.69`**`*` (`+17.2 pp`) | `84.54 / 76.69`<br>`79.74 / 75.71` |

- **E4 跨模态位宽稳定性悬崖**：在 `Q10 / Q7` 下，朴素固定小正则（`α=2e-5`）触发 **`60%–100%` 初始 Cholesky 分解失败（需抖动回退）**，视觉零重叠 3-seed `Q7` 跌至 `15.17 ± 4.10%`；`QA-OAS (c_q=2)` 跨视觉（`0/30`, 3 seeds）与音频（`0/4`, seed=42）保持 **全位宽 0% 初始失败**，视觉 `Q7` 挽回 **`+5.99 pp`**（`21.16 ± 0.16%`，方差缩小 **25.6×**）。（Phase P1 将补齐 `OAS-only (c_q=0)` 对照与音频 3-seed E4。）

### STM32 真机首测摘要（NUCLEO-H7A3ZI-Q @ 280 MHz，Release `-O3`，Gate G7a 合成特征冒烟）

> 详表见 [docs/board_h7a3_results.md](docs/board_h7a3_results.md)，完整串口抓包见 [docs/logs/h7a3_serial_raw_20261215.log](docs/logs/h7a3_serial_raw_20261215.log)。本测试验证的是 **head-only、`D=179`、`Q15/Q7`、带 `s_W_buf` RAM 缓冲** 配置。

| 验收维度（`D=179, K=100`，`Q15_S + Q7_C + FP32_FPU`） | 真机实测值（连续 2 次独立运行） | 工程解读 / 范围限定 |
| :--- | :---: | :--- |
| **E5 静态 RAM (`data + bss`)** | `194,644 B (190.08 KB)` (`state 50.13` + `ws 65.03` + `s_W_buf 69.92` + `HAL 5.00 KB`) | 零 `malloc`；去掉 `s_W_buf` 并计入 8 KB 栈后理论值 `~128.16 KB << 256 KB`（真 Flash-W 与栈水位线将在 Phase P2/P3 实测） |
| **E6 `predict_head`**（100 类线性分类头，`DWT->CYCCNT`） | `56,819 cyc` / **`0.2029 ms`** | **仅分类头推理**（不含骨干前向与特征提取） |
| **E6 `batch_update(48)` vs `sample_update`** | `36.040 ms`（**`0.751 ms/样本`**） vs `5.894 ms` | 微批分摊 `Q15` 解包/重压缩带来 **7.85× 实测加速** |
| **E6 `consolidate`**（QA-OAS + 原地 Cholesky + 100 类求解） | `22,889,044 cyc` / **`81.75 ms`** | 单次任务巩固 `< 82 ms`，`chol_retries = 0` |
| **Gate G7a 片上 Bit-Exact（合成特征冒烟）** | `max_rel_err = 8.17e-6` / **`top1 = 32/32`** / 内存态 `CRC32 = PASS` | ✅ 合成特征冒烟 **PASS**（真实 10 任务特征流 `E8-Full` 与真 Flash 驱动见 Phase P2） |

---

## 仓库目录结构

```text
tiny-acl/
├── README.md                                  # 项目总览与复现入口（当前文件）
├── paper_skeleton.md                          # 论文逻辑骨架（v3.0 整改同步版）
├── experiment_matrix.md                       # 全阶段实验验证矩阵（E0–E8 + P1/P2/P3 计划）
├── docs/
│   ├── phase0_e0_guide.md                     # 阶段零环境搭建与 E0 操作指南
│   ├── phase0_stage_report.md                 # 阶段零报告（已附 E1 4 类子集勘误）
│   ├── phase1_stage_report.md                 # ★ 阶段一多模态主结果 + Fig.1–4 & Table 1–3 + H7A3 首测报告
│   ├── board_h7a3_results.md                  # ★ NUCLEO-H7A3ZI-Q @ 280 MHz 真机首测记录
│   ├── review_report_20261215.md              # 独立技术评审报告
│   ├── review_response_20261215.md            # ★ 评审意见逐条回复文档
│   ├── rectification_plan_20261215.md         # ★ P0–P3 整改执行方案
│   └── logs/h7a3_serial_raw_20261215.log      # ★ H7A3 构建输出 + ST-LINK + 两次 VCP 原始串口日志
├── results_summary/                           # ★ 轻量化核心实测 CSV/JSON 真源（纳入 Git 便于直接复核）
├── paper_assets/                              # ★ 论文出版级图表与自动化 LaTeX/Markdown 表格
│   ├── README_ASSETS.md                       # 自包含英文图注库
│   ├── figures/                               # fig1–fig4 矢量 PDF（fonttype=42）+ 300 DPI PNG
│   └── tables/                                # table1–3 .tex + tables_auto.md
├── firmware/
│   ├── tinyacl_mcu/                           # ★ 零 malloc 纯 C99 裸机引擎与通用 STM32 测试套件
│   │   ├── tinyacl_v3.h / tinyacl_v3.c        # Chan/Welford PSD Q15/Q7 + Wigner QA-OAS + 原地打包 Cholesky + CRC32
│   │   ├── tinyacl_stm32_bench.h / .c         # E5 SRAM / E6 DWT->CYCCNT / E7 窗口触发 / Gate G7a 套件
│   │   ├── test_host_bitexact.c / Makefile    # Host Gate G4（make test_d179 / make test_d192）
│   │   └── STM32_INTEGRATION_GUIDE.md         # STM32CubeIDE 通用接入指南
│   └── stm32h7a3_tinyacl/                     # ★ NUCLEO-H7A3ZI-Q STM32CubeIDE 独立工程（首测 PASS）
├── src/tinyacl/                               # 核心 PyTorch 仿真库（含统一 sram_estimator.py）
├── scripts/                                   # 一键复现与 SSOT 资产生成脚本
├── configs/                                   # YAML 实验配置（含预注册阈值）
└── results/                                   # 完整原始运行输出与大 .pt 权重（默认 .gitignore 忽略）
```

---

## 快速复现指南

### 1. 一键由本地 `results/` 重生成全部论文图表与表格（SSOT）
```bash
python scripts/generate_paper_assets.py
```

### 2. 自动复核 E0 预注册门控裁决（输出 `e0_verdict.json`）
```bash
python scripts/run_e0_kill_gate.py --verdict-only results/e0_kill_gate/20261214_203303_cifar100/e0_kill_gate_v21.csv
```

### 3. 编译并运行裸机纯 C99 Host Gate G4（`D=179` 与 `D=192` 双规格）
```bash
python scripts/export_v3_golden.py --feat-dim 179 --num-classes 100
make -C firmware/tinyacl_mcu test_d179   # state=50.13 KB, workspace=65.03 KB
make -C firmware/tinyacl_mcu test_d192   # state=56.12 KB, workspace=74.62 KB
```

### 4. STM32 物理板级部署（E5–E8）
详见 **[STM32_INTEGRATION_GUIDE.md](firmware/tinyacl_mcu/STM32_INTEGRATION_GUIDE.md)** 与 **[board_h7a3_results.md](docs/board_h7a3_results.md)**：
- **跨核对照板（✅ Gate G7a 冒烟已通过）**：导入 `firmware/stm32h7a3_tinyacl` 至 STM32CubeIDE，选择 **Release (`-O3`)** 烧录至 `ST NUCLEO-H7A3ZI-Q`（Cortex-M7 @ 280 MHz，USART3 `PD8/PD9` VCP；**严禁修改 `PWR_DIRECT_SMPS_SUPPLY`**）；
- **主目标板（物理 ≤256 KB，待到货终测）**：`ST NUCLEO-F412ZG`（`STM32F412ZGT6`，Cortex-M4F @ 100 MHz，**256 KB 连续 SRAM1 无 CCM** [ST DS11581 / RM0402]，1 MB Flash）+ `INA219`（断 ST-Link 串接 `IDD`，连续 $N=500\text{–}1000$ 次活跃窗口积分）。
