# TinyACL v3.0 — Less Is More Under 256 KB SRAM

**Quantization-Aware Second-Order Analytic Continual Learning on Bare-Metal Microcontrollers**

> **项目状态**：
> - ✅ **Phase 0（E0 Iso-Byte 门控 & 机理诊断）**：PASS（证伪 MCU 端 Random Projection 扩维，发现混合精度灾难性相消）
> - ✅ **Phase 1（视觉 2×2 全因子 + 音频 KWS 3-Seed 全量仿真）**：**12 / 12 跨模态基准全胜**（视觉 CIFAR-100 + 音频 Speech Commands v2）
> - ✅ **Host Gate G4（纯 C99 零 `malloc` 裸机引擎）**：GCC 16.2 & Clang `-std=c99 -O3 -Wall -Wextra -Werror -pedantic` 零警告通过，相对 Logit 误差 **`8.05e-6`**，持久状态仅 **`50.13 KB`**
> - ✅ **论文核心图表与表格资产**：4 张高清矢量图（PDF + 300 DPI PNG）+ 3 张自动化 Booktabs LaTeX 主表已生成
> - 🔄 **Phase 2（STM32 物理板级实测 E5–E8）**：板级套件就绪，推进 **NUCLEO-H7A3ZI-Q**（跨核对照）与 **NUCLEO-F412ZG（256 KB 单一连续 SRAM1）+ INA219** 实测

---

## 核心方法与主要实测战绩

**TinyACL v3.0** 彻底抛弃服务器端 ACL 依赖的高维随机投影扩维（`SeedRP`），直接在冻结 INT8 极小骨干的原生特征维度（$M=D\in\{179, 192\}$）构建三项软硬协同模块：
1. **Chan/Welford 在线半正定（PSD）`Q15/Q7` 累加器**：零额外 SRAM 字节（`40–56 KB`），彻底消除 $\frac{1}{N}A^{(Q15)}-\Sigma_{\text{between}}^{(Q7)}$ 导致的混合精度灾难性相消；
2. **Wigner 量化底噪感知零超参收缩（`QA-OAS`）**：$\alpha = \alpha_{\text{OAS}}(\Sigma_{\text{within}}, N) + c_q\sqrt{D/3}\,\frac{\|S\|_\infty}{N(2^{b-1}-1)}$，一套公式免调参通吃同域、零重叠迁移、天然类别不平衡与 `FP32 → Q7` 全位宽；
3. **存储-计算解耦的零 `malloc` 纯 C99 运行时**：打包下三角 `Q15` 散度 + 每类独立缩放 `Q7/Q15` 原型 + 硬件 `FP32` FPU 原地打包 Cholesky（复用前向推理 Arena）+ CRC32 保护的双扇区 A/B Ping-Pong NOR Flash 持久化。

### 关键结果一览（3 Seeds `42/43/44` 均值，格式：`AIA / Last Acc %`）

| 模态与场景（INT8 冻结骨干） | 峰值 SRAM | O-FSCIL (1st-Order) | CORE-ACL (SeedRP512) | Raw Ridge ($M=D$) | **TinyACL v3.0 (`QA-OAS`)** | FP32 上限 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **视觉 B50-Inc50** (`MV2-Tiny`, CIL / Si-Blurry) | `130.1 KB` | `60.67 / 48.89`<br>`46.90 / 48.97` | `55.18 / 38.69`<br>`51.46 / 38.68` | `56.92 / 41.87`<br>`53.63 / 41.85` | **`61.66 / 50.21`**<br>**`50.29 / 50.13`** | `61.84 / 50.32`<br>`49.96 / 50.12` |
| **视觉 B50-Inc50** (`Tiny-DSCNN` **80 KB Flash**, CIL / Si-Blurry) | **`108–127 KB`**<br>(`<128 KB`) | `58.41 / 47.03`<br>`46.03 / 47.13` | `53.98 / 39.64`<br>`51.49 / 39.76` | `57.15 / 43.22`<br>`54.36 / 43.18` | **`61.59 / 49.77`**<br>**`50.67 / 49.88`** | `61.58 / 49.76`<br>`50.65 / 49.86` |
| **视觉零重叠 C10→C100** (`Tiny-DSCNN`, 全 100 未知类) | **`108–127 KB`**<br>(`<128 KB`) | `29.80 / 20.63`<br>`19.78 / 20.54` | `37.63 / 25.88`<br>`37.08 / 25.80` | `42.59 / 30.27`<br>`40.71 / 29.09` | **`46.85 / 35.50`** (`+14.9 pp`)<br>**`37.02 / 35.57`** (`+15.0 pp`) | `46.85 / 35.55`<br>`37.07 / 35.58` |
| **音频 KWS B15-Inc20** (Speech Commands v2, 35 词天然不平衡) | **`95–102 KB`**<br>(`<128 KB`) | `82.38 / 68.77`<br>`72.88 / 63.24` | `83.72 / 69.65`<br>`73.85 / 63.29` | `42.93 / 40.80`<br>`35.88 / 37.51` | **`88.41 / 79.09`** (`+10.3 pp`)<br>**`83.12 / 76.52`** (`+13.3 pp`) | `88.44 / 79.15`<br>`83.19 / 76.62` |
| **音频 KWS 零重叠** (20 全未知新词, 官方跨说话人划分) | **`92–96 KB`**<br>(`<128 KB`) | `72.03 / 60.44`<br>`64.85 / 58.51` | `76.99 / 66.05`<br>`65.89 / 63.66` | `58.27 / 42.39`<br>`52.12 / 44.49` | **`84.46 / 76.62`** (`+16.2 pp`)<br>**`79.60 / 75.69`** (`+17.2 pp`) | `84.54 / 76.69`<br>`79.74 / 75.71` |

- **E4 跨模态位宽稳定性悬崖**：在 `Q10 / Q7` 下，朴素固定正则（`α=2e-5`）发生 **`60%–100%` Cholesky 崩溃**（视觉零重叠 `Q7` 跌至 `15.17 ± 4.10%`）；`QA-OAS` 跨视觉（`0/30`）与音频（`0/4`）实现 **全位宽 0% 崩溃**，视觉 `Q7` 挽回 **`+5.99 pp`**（`21.16 ± 0.16%`，方差缩小 **25.6×**）。

---

## 仓库目录结构

```text
tiny-acl/
├── README.md                                  # 项目总览与复现入口（当前文件）
├── paper_skeleton.md                          # 论文逻辑骨架（v3.0 实证定稿版）
├── experiment_matrix.md                       # 全阶段实验验证矩阵（v3.0：E0–E8）
├── docs/
│   ├── phase0_e0_guide.md                     # 阶段零环境搭建与 E0 操作指南（5070 Ti / T4）
│   ├── phase0_stage_report.md                 # 阶段零（E0/E0b 门控与机理）总结报告
│   └── phase1_stage_report.md                 # ★ 阶段一全模态主结果 + Fig.1–4 & Table 1–3 深度解读报告
├── paper_assets/                              # ★ 论文出版级图表与自动化 LaTeX 表格
│   ├── README_ASSETS.md                       # 自包含英文图注库与视觉审计说明
│   ├── figures/                               # fig1–fig4 矢量 PDF（fonttype=42）+ 300 DPI PNG
│   └── tables/                                # table1_vision_2x2.tex / table2_audio_kws.tex / table3_e4_bitwidth_and_g4.tex
├── firmware/tinyacl_mcu/                      # ★ 零 malloc 纯 C99 裸机引擎与 STM32 板级测试套件
│   ├── tinyacl_v3.h / tinyacl_v3.c            # Chan/Welford PSD Q15/Q7 + Wigner QA-OAS + 原地打包 Cholesky + CRC32
│   ├── tinyacl_stm32_bench.h / .c             # E5 SRAM / E6 DWT->CYCCNT / E7 INA219 窗口触发 / E8 Bit-Exact 套件
│   ├── test_host_bitexact.c / Makefile        # Host Gate G4 宿主机自动对齐验收
│   └── STM32_INTEGRATION_GUIDE.md             # STM32CubeIDE 拖入指南（NUCLEO-H7A3ZI-Q & NUCLEO-F412ZG）
├── src/tinyacl/                               # 核心 PyTorch 仿真库
│   ├── data/continual_streams.py              # CIFAR-10 / CIFAR-100 / Synthetic（CIL + Si-Blurry）
│   ├── models/backbones.py                    # Tiny-DSCNN (81.6K, 79.7 KB INT8) & MobileNetV2-Tiny (264.5K)
│   ├── models/quant_sim.py                    # INT8/INT4 PTQ + FP32/Q31/Q15/Q12/Q10/Q7/BFP16 仿真
│   ├── algorithms/                            # SeedRP / LowRankQRLS / O-FSCIL / EWC / LwF / LifeLearner / TTE
│   └── utils/                                 # 持续学习指标、字节级 MCU SRAM 估算器、随机种子管理
├── scripts/                                   # 一键复现脚本
│   ├── run_e0_kill_gate.py                    # E0 预注册 Iso-Byte 门控（108 组 + 95% CI）
│   ├── run_e0b_cosine_lambda.py               # E0b Base50 vs Novel50 机理诊断
│   ├── run_e0c_adaptive_shrinkage.py          # E0c Chan/Welford PSD + QA-OAS + 位宽悬崖诊断
│   ├── run_e1_pretrain.py                     # E1 轻骨干预训练与 INT8/INT4 PTQ（支持 --width-mult / --base-classes）
│   ├── run_e2_v3_main_table.py                # ★ E2 v3.0 12 方法 3-Seed 主表 & E4 v3.0 跨位宽稳定性矩阵
│   ├── run_kws_v3.py / run_kws_v3.sh          # ★ 嵌入式第二模态 Speech Commands v2（35 类音频 KWS）全流程
│   ├── run_overnight_v3.sh / run_patch_2x2_v3.sh  # AutoDL 无人值守全量批处理脚本
│   ├── export_v3_golden.py                    # 导出 PyTorch -> C99 黄金验证头文件（tinyacl_v3_golden.h）
│   └── generate_paper_assets.py               # ★ 一键由真实 results/ CSV/JSON 生成 Fig.1–4 与 Table 1–3
├── configs/                                   # YAML 实验配置（含预注册阈值）
└── results/                                   # 只增不覆的实测结果目录（默认由 .gitignore 忽略）
```

---

## 快速复现指南

### 1. 复现视觉 2×2 全因子主表与 E4 位宽悬崖（GPU）
```bash
bash scripts/run_overnight_v3.sh     # E0c + 2x2 主表 + E4 位宽矩阵
bash scripts/run_patch_2x2_v3.sh     # 全 10 类 C10 迁移 & width_mult=1.0 DSCNN 完整 4 表汇总
```

### 2. 复现嵌入式音频 KWS 第二模态（Google Speech Commands v2，35 类）
```bash
# 若网络较慢，可将 speech_commands_v0.02.tar.gz（无需解压）放入 base-session/dataset/speech_commands_v2/
bash scripts/run_kws_v3.sh
```

### 3. 一键重生成全部论文高清矢量图与 LaTeX 主表（基于本地 `results/`）
```bash
python scripts/generate_paper_assets.py
```

### 4. 编译并运行裸机纯 C99 Host Gate G4 Bit-Exact 验收（无需硬件）
```bash
python scripts/export_v3_golden.py --feat-dim 179 --num-classes 100
gcc -std=c99 -O3 -Wall -Wextra -Werror -pedantic -DTINYACL_MAX_D=179 -DTINYACL_MAX_K=100 \
    firmware/tinyacl_mcu/tinyacl_v3.c firmware/tinyacl_mcu/test_host_bitexact.c \
    -o firmware/tinyacl_mcu/test_host_bitexact -lm
./firmware/tinyacl_mcu/test_host_bitexact
```

### 5. STM32 物理板级部署（E5–E8）
详见 **[STM32_INTEGRATION_GUIDE.md](firmware/tinyacl_mcu/STM32_INTEGRATION_GUIDE.md)**：
- **主目标板（物理 ≤256 KB）**：`ST NUCLEO-F412ZG`（Cortex-M4F @ 100 MHz，256 KB 单一连续 SRAM1 无 CCM）+ `INA219`（断 ST-Link 串接 `IDD`，连续 $N=500\text{–}1000$ 次活跃窗口积分）；编译开启 `-DTINYACL_BENCH_NO_W_RAM`；
- **跨核对照板**：`ST NUCLEO-H7A3ZI-Q`（Cortex-M7 @ 280 MHz，USART3 `PD8/PD9` VCP；**严禁修改 `PWR_DIRECT_SMPS_SUPPLY`**）。
