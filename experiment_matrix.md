# TinyACL 实验验证矩阵（Experiment Matrix — Round 2 Gate A–D 终版同步）

> **更新日期**：2026-12-15（100% 对齐 `results_summary/`、`paper_assets/tables/tables_auto.md` 与 `docs/board_h7a3_results.md` 唯一事实真源）  
> **状态总览**：
> - **Phase 0 & P0（E1 同权重复验 / E0 自动裁决 / 统一口径）**：✅ **100% 完成**
> - **Phase 1 + P1 + Round 2 Gate B & C（多模态 3 随机类序 + `OAS-only` 消融 + `Deep SLDA` / 量化 `FeCAM-Shared` / MCU 系统基线 / 双轨 SRAM / Table 1–5 & Fig. 1–4）**：✅ **100% 完成**（无剩余云 GPU 算力需求）
> - **Phase 2 + Round 2 Gate A & D（GCC/Clang 离线 5 目标全复现 + H7A3 三配置真机硅矩阵 + Bank-2 真 Flash XIP + `E8-Val` + 全仓文档 SSOT 统一）**：✅ **100% 完成**
> - **Phase P3（主目标板 `NUCLEO-F412ZG [DS11139]` + 端到端 `Tiny-DSCNN` 骨干 + `INA219` 物理能耗 + 英文成稿）**：⏳ **待硬件到货启动**

---

## 1. 硬件平台分工与双轨 SRAM 核算红线

> **双轨透明 SRAM 核算（Round 2 R2-B1）**：
> `Peak SRAM = Persistent_State + max(Forward_Arena, FP32_Cholesky_Workspace) + Stack (8 KB) + HAL (5 KB)`（所有方法均统一假设 Flash-XIP `W`、`0 B` W-RAM）。主表与 Fig. 2/3 报告 **Actual Code Layout**（与 `baselines.py` / C99 `sizeof` 严格一致）；[`tables_auto.md`](paper_assets/tables/tables_auto.md) 同步给出 **Packed Lower-Bound**（若将基线手工重写为打包下三角无常驻逆布局后的理论下界）。

| 角色 | 硬件规格 | 核心职责 | 硬件红线 / Flash 方案 |
| :--- | :--- | :--- | :--- |
| **GPU 仿真与训练端** | 本地 CUDA GPU / AutoDL Tesla T4 / PC RTX 5070 Ti | E0–E4 预训练、多类序基线、消融实验与黄金向量导出（✅ **已全部跑完，云 GPU 可释放**） | 全部精简汇总入 `results_summary/`，Git 可直接复现全套图表 |
| **跨核对照 MCU（已有，已实测 3 配置）** | **ST NUCLEO-H7A3ZI-Q**（`STM32H7A3ZIT6Q`, Rev Z, Cortex-M7 @ 280 MHz, 1.4 MB 多 bank SRAM, 2 MB 双 Bank Flash, SMPS） | ✅ 已完成 `D=179 Q15/Q7`、`D=192 Q15/Q7`、`D=192 Q15/Q15` 全三配置真机硅验证、Bank-2 真 Flash XIP（192 KB 槽位）与 `E8-Val` 真实 10 任务头端校验 | 强制保留 `PWR_DIRECT_SMPS_SUPPLY`；MPU Region 1 覆盖 Bank 2 Non-Cacheable |
| **主目标 MCU（物理 ≤256 KB，Phase P3 待到货）** | **ST NUCLEO-F412ZG**（`STM32F412ZGT6`, Cortex-M4F @ 100 MHz, FPv4-SP, **256 KB 连续 SRAM1 无 CCM**, 1 MB Flash [ST **DS11139** / RM0402] — MCUNetV2 评测平台之一） | 论文主结果的 `<256 KB` 物理裸机实证：`.ld`/`.map`、实测 `0xA5` 栈水位、100 MHz DWT 端到端骨干+分类头延迟、真 Flash 擦写与 INA219 活跃能耗 | 1 MB Flash（`4×16 + 1×64 + 7×128 KB`, 32-bit Word 编程）：**VCP UART 流式灌入特征（`0 B` 特征 `.rodata`）**；`D=179` 用单 128 KB/槽（余 768 KB），`D=192` 用双 128 KB/槽（余 512 KB 装固件 + 80 KB `Tiny-DSCNN` 骨干） |
| **功耗测量模块（Phase P3 待到货）** | **INA219**（0.1 Ω 分流电阻，断开 ST-Link 串接 `IDD` 跳线） | $N = 500\text{–}1000$ 次活跃窗口积分 ÷ $N$ 实测动态能耗（`µJ/update`, `mJ/consolidate`, `µJ/infer`） | 明确不测 µA 深度休眠电流；同步报扣静流前后两列 |

---

## 2. 仿真与算法消融矩阵（E0–E4 + P1 + Gate B/C，100% 完成）

| 实验 ID | 脚本与数据真源 | 覆盖范围 | 状态 | 核心实测结论（Round 2 SSOT） |
| :---: | :--- | :--- | :---: | :--- |
| **E1** | `scripts/run_e1_pretrain.py`<br>`results_summary/e1_verified_final_ckpt.json` | 5 组极小骨干（`MV2-Tiny` 258 KB & `Tiny-DSCNN` 80 KB）+ 最终保存权重同 checkpoint FP32/INT8/INT4 核验 | ✅ **已完成** | INT8 变化 `-0.13 ~ +0.10 pp`（`|Δ| ≤ 0.13 pp`）；INT4 在视觉掉点 `8.05–27.21 pp`，在音频掉点 `0.61 pp` |
| **E0 v2.1** | `scripts/run_e0_kill_gate.py`<br>`results_summary/e0_verdict.json` | 9 臂 × CIFAR-100（108 组）+ 自动化预注册 Branch A/B/C 裁决 | ✅ **已完成** | 自动裁决 **`BRANCH_B_LESS_IS_MORE_NATIVE_D_WINS`**：最佳 `≤96 KB` 投影臂 `A2` 较 `A0` 低 `-1.80 pp`（95% CI `[-1.94, -1.68]`）且状态大 `1.71×`（注：远域 CORe50 Branch C 尚未执行） |
| **E0b / E0c** | `scripts/run_e0b_*.py`, `run_e0c_*.py` | Base/Novel 拆解；减法重构 vs Chan/Welford PSD；`QA-OAS / QA-Trace / QA-Cond` 对比 | ✅ **已完成** | 捕获混合精度减法重构灾难性相消（`5/5 → 0/5` 负特征值）；确立 Chan/Welford + `QA-OAS` |
| **E2 视觉 (2×2 & Std B50)** | `run_p1_rectification.py` + `run_r2_gate_b_patch.py`<br>`paper_assets/tables/table1_*.tex`, `table4_*.tex`, `table5_*.tex` | 3 随机类序（`seeds 42/43/44`）× 2×2 全因子 & 标准 `B50-Inc50`；全覆盖 `O-FSCIL†`（简化一阶原型）、`CORE-ACL`、`Raw Ridge`、`Deep SLDA (FP32/Q15/Q7)`、`FeCAM-Shared (FP32/Q15/Q7)`、`FeCAM PerClass (OOM)`、`QA-Cond` 与 5 个头端梯度/回放 MCU 基线 | ✅ **已完成** | **零重叠视觉与标准 `B50-Inc50` 显著领先，同域 `50%-Ov.` 持平且省 `31.1–35.8 KB` SRAM**：视觉零重叠 `DSCNN` 达 `49.24 / 36.75±0.03%`（**iso-SRAM** 领先 `Deep SLDA Q15/Q7` `+2.63 pp`、量化 `FeCAM-Shared Q15/Q7` `+5.65 pp` 且省 `17.1 KB`；**同精度 `Q15/Q7`** `35.89%` 领先 `+1.77 / +4.79 pp` 且省 `35.8 KB`；领先 `O-FSCIL†` `+16.01 pp`）；`Std B50` 同精度 `Q15/Q7` 领先量化 FeCAM `+0.45–1.03 pp`、领先 SLDA `+0.48–0.88 pp`；同域 `50%-Ov. MV2` 上与量化 FeCAM-Shared 统计持平（`50.74 vs 50.73%` / 同精度 `50.68 vs 50.68%`） |
| **E2 音频 (KWS)** | `run_kws_v3.py` + `run_p1_rectification.py` + `run_r2_gate_b_patch.py`<br>`paper_assets/tables/table2_*.tex`, `p1_3_kws_ridge_diag_summary.csv` | Speech Commands v2 官方跨说话人（35 词 B15 & 20 未见词 Zero-Overlap），3 随机类序 + `Raw Ridge` 归因修复（旧行已标 `Deprecated`） | ✅ **已完成** | 35 词 CIL 达 `88.41 / 79.09±0.75%`（**iso-SRAM** `+2.65` vs SLDA Q15/Q7、`+4.53` vs FeCAM Q15/Q7，省 `29.2 KB`；**同精度 `Q15/Q7`** `78.98%` 领先 `+2.54 / +4.42 pp` 且省 `35.8 KB`；`+10.32` vs O-FSCIL†）；20 未见词 Si-Blurry 达 `79.60 / 75.69±0.51%`（**iso-SRAM** `+4.30 / +8.43 pp`，**同精度 `Q15/Q7`** `75.41%` 领先 `+4.02 / +8.15 pp`，反超 9.9 MB `FeCAM PerClass` `+3.58 pp`） |
| **E4 / R-P1-1 低位宽稳定性消融** | `run_p1_rectification.py --stage p1_1_oas`<br>`paper_assets/tables/table3_*.tex`, `fig4_*.pdf` | 10 轨 × 5 精度 = **1,320 次求解**（W8 CIL 3 轨 = 72 次/精度）；`Naive` / `Fixed-Shrinkage SLDA (1e-4, online cov)` / `OAS-only (c_q=0)` / `QA-OAS (c_q ∈ {0.5,1,2,4})` | ✅ **已完成** | `OAS-only (c_q=0)` 在 Q10 失效 `42/72`（MV2 `0/30`、DSCNN `30/30`、Audio `12/12`），在 Q7 失效 **`72/72`**（全 10 轨 **`264/264`**）；`QA-OAS (c_q=2.0)` 为 Wigner 谱边界 $\Delta\sqrt{D/3}$ 的 $2\times$ 安全裕量（且 10/10 LOTO & 2/2 跨模态 CV 全选 `c_q=2.0`），达成 **`0 / 1,320`** 初始失败（Q15 代价 `0.01–0.20 pp`） |

---

## 3. 纯 C99 引擎与 STM32 物理板级实测矩阵（Gate A / Gate D / Phase P3）

| 实验 ID | 对应代码与日志 | 实测内容与验收标准 | 当前状态 |
| :---: | :--- | :--- | :---: |
| **Host Gate G4（全目标）** | `firmware/tinyacl_mcu/` (`make test_all`)<br>`docs/logs/host_gate_g4_all_raw.log` | 3 份独立入库 Golden + `#error` 编译期防错；**GCC 16.2 & Clang** 双编译器 5 目标 + 2 项负例校验（`-std=c99 -O3 -Wall -Wextra -Werror -pedantic`） | ✅ **PASS（0 warnings）**：`D=179 Q7` (`8.05e-6`)、`D=192 Q7` (`4.79e-5`)、`D=192 Q15` (`1.51e-5`)、`bench_nowram` & `e8_val` (`0.000 pp`) |
| **H7A3 跨核硅验证（3 配置）** | `firmware/stm32h7a3_tinyacl`<br>`docs/board_h7a3_results.md`<br>`docs/logs/h7a3_*_raw_20261215.log` | NUCLEO-H7A3ZI-Q @ 280 MHz (`Release -O3`, `0 errors, 0 warnings`)：全部 3 配置（`D=179 Q15/Q7`, `D=192 Q15/Q7`, `D=192 Q15/Q15`）零 W-RAM Bank-2 Flash XIP、`0xA5` 栈水印、DWT 时延、真 Flash 擦写 + `E8-Val`（真实 10 任务 CIFAR-100 2k/1k 头端校验） | ✅ **全部 PASS**：静态 RAM `120.3 / 135.9 / 154.6 KB`、`864 B` 栈水印、XIP `0.3266 / 0.3497 / 0.3497 ms`、`max_rel_err` `8.17e-6 / 4.80e-5 / 1.50e-5`、`err=0`；`E8-Val` `66.80/46.20%`（PT 差 Last `0.000 pp` / AIA `0.014 pp`）、跨复位冷启动 PASS |
| **Phase P3（F412ZG + INA219 终测）** | `NUCLEO-F412ZG (DS11139)` + `INA219` + `tinyacl_flash_f4.{h,c}` | 100 MHz Cortex-M4F 物理 `256 KB` SRAM1 链接与固化 `.ld/.map`；**原始 `3×32×32` 输入**经 VCP 灌入片上实测 `Tiny-DSCNN` INT8 骨干 + TinyACL 端到端延迟与实测 Arena+输入缓冲；INA219 $N=500\text{–}1000$ 活跃窗口双列能耗；可选 100 次 MOSFET 物理写中途掉电拉拔 | ⏳ **待硬件到货执行** |
