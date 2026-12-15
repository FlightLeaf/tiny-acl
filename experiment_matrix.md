# TinyACL 实验验证矩阵（Experiment Matrix — v3.0 P0 整改同步版）

> **更新日期**：2026-12-15（已对齐 [rectification_plan_20261215.md](docs/rectification_plan_20261215.md) 与统一 Peak SRAM 口径）  
> **状态总览**：
> - **Phase 0 & P0（E1 / E0 自动裁决 / 统一 SRAM 口径 / SSOT 资产）**：✅ **已完成**
> - **Phase 1（视觉 2×2 + 音频 KWS + E4 仿真基线）**：✅ 已落盘；**Phase P1（`OAS-only` / `Deep SLDA` / `FeCAM` / 多类序重跑 / 标准 `B50-Inc50`）** 即将启动
> - **Phase 2（C99 引擎 + STM32 真机实测）**：✅ Host Gate G4 (`D=179/192`) & H7A3 Gate G7a（合成冒烟）**PASS**；🔄 Phase P2 补真 Flash 驱动 / `NO_W_RAM` XIP / `Q15Q15` / 真实特征流 `E8-Full`；⏳ Phase P3 待 **NUCLEO-F412ZG + INA219** 到货终测

---

## 1. 硬件平台分工与统一内存核算红线

> **统一 Peak SRAM 口径（全方法强制一致）**：
> `Peak SRAM = Persistent_State + max(Forward_Arena, FP32_Cholesky_Workspace) + Stack (8 KB) + HAL (5 KB)`

| 角色 | 硬件规格 | 核心职责 | 硬件红线 |
| :--- | :--- | :--- | :--- |
| **GPU 仿真与训练端** | 本地 CUDA GPU / AutoDL Tesla T4 / PC RTX 5070 Ti | E0–E4 预训练、多类序基线、消融实验与黄金向量导出 | 关键汇总入 `results_summary/`，完整产物落 `results/` |
| **主目标 MCU（物理 ≤256 KB）** | **ST NUCLEO-F412ZG**（`STM32F412ZGT6`, Cortex-M4F @ 100 MHz, FPv4-SP, **256 KB 连续 SRAM1 无 CCM** [ST DS11581 / RM0402], 1 MB Flash — MCUNetV2 评测平台之一） | 论文主结果的 `<256 KB` 物理裸机实证：`.ld`/`.map`、栈涂色水位线、DWT 时延、INA219 活跃能耗、真 Flash 与 `E8-Full` | 无原生 FP16 ALU；零 `malloc`；双扇区 A/B NOR Flash 持久化 |
| **跨核对照 MCU（已有）** | **ST NUCLEO-H7A3ZI-Q**（`STM32H7A3ZIT6Q`, Cortex-M7 @ 280 MHz, 1.4 MB 多 bank SRAM, 2 MB Flash） | 已完成首版 Gate G7a 硅片验证；Phase P2 用于真 Flash 驱动与 `E8-Full` 闭环验证；论文中仅作跨核对照 | 强制保留 `PWR_DIRECT_SMPS_SUPPLY`，禁止切 LDO |
| **功耗测量模块** | **INA219**（0.1 Ω 分流电阻，断开 ST-Link 串接 `IDD` 跳线） | 以 **$N = 500\text{–}1000$ 次活跃窗口积分 ÷ $N$** 实测动态能耗（µJ/update, mJ/consolidate） | 明确注明不测 µA 深度休眠电流；同步报扣静流前后两列 |

---

## 2. 仿真实验矩阵（Phase 0 / Phase 1 / Phase P1 整改项）

| 实验 ID | 脚本与数据真源 | 覆盖范围 | 状态 | 核心实测结论 / 整改目标 |
| :---: | :--- | :--- | :---: | :--- |
| **E1** | `scripts/run_e1_pretrain.py`<br>`results_summary/e1_verified_final_ckpt.json` | 5 组极小骨干预训练（`MV2-Tiny` 258 KB & `Tiny-DSCNN` 80 KB）+ 最终保存权重同口径 FP32/INT8/INT4 核验 | ✅ 已完成并重评核验 | INT8 掉点 `≤ 0.10 pp`；INT4 掉点 `8.05–27.21 pp`（视觉）与 `0.61 pp`（音频） |
| **E0 v2.1** | `scripts/run_e0_kill_gate.py`<br>`results_summary/e0_verdict.json` | 9 臂 × CIFAR-100（108 组）+ 自动化预注册 Branch A/B/C 裁决 | ✅ 已完成并落盘裁决 | 自动裁决 **`BRANCH_B_LESS_IS_MORE_NATIVE_D_WINS`**：最佳 `≤96 KB` 投影臂 `A2` 较 `A0` 低 `-1.80 pp` (`95% CI [-1.94, -1.68]`) 且状态大 `1.71×` |
| **E0b / E0c** | `scripts/run_e0b_*.py`, `run_e0c_*.py` | Base/Novel 拆解；减法重构 vs Chan/Welford PSD；`QA-OAS / QA-Trace / QA-Cond` 对比 | ✅ 已完成 | 捕获混合精度灾难性相消（`5/5 → 0/5` 修复）；锁定 Chan/Welford + `QA-OAS` |
| **E2 v3.0 (视觉)** | `scripts/run_e2_v3_main_table.py`<br>`paper_assets/tables/table1_vision_2x2.tex` | 视觉 2×2 全因子 × 3 seeds × CIL / Si-Blurry（统一 Peak SRAM `128.2–162.5 KB < 256 KB`） | ✅ 基线完备<br>🔄 **P1 扩展中** | 零重叠 `DSCNN` 达 `46.85/35.50%`（`+14.87 pp` vs O-FSCIL†）；**P1 补齐 `Deep SLDA`、`FeCAM`、真多类序 3-seed 与标准 `B50-Inc50`** |
| **E2 v3.0 (音频)** | `scripts/run_kws_v3.py`<br>`paper_assets/tables/table2_audio_kws.tex` | Google Speech Commands v2（35 词跨说话人，`Tiny-DSCNN` 80 KB Flash，统一 Peak `127.8–137.4 KB`） | ✅ 基线完备<br>🔄 **P1 扩展中** | 35 词 CIL `88.41/79.09%`（`+10.32 pp`）；20 新词 Si-Blurry `79.60/75.69%`（`+17.18 pp`）；**P1 补齐 `Deep SLDA`、`FeCAM` 与 `Raw Ridge` 归因** |
| **E4 v3.0** | `scripts/run_e2_v3_main_table.py --mode e4_ablation`<br>`paper_assets/tables/table3_e4_bitwidth_and_g4.tex` | 视觉（3s × W32/W8/W4 × 5 位宽）+ 音频（s=42 × W8 × 5 位宽） | ✅ 基线完备<br>🔄 **P1 生死消融** | `Naive` Q10/Q7 初始失败 `18/30`、`30/30`、`4/4`；`QA-OAS (c_q=2)` 全 `0%`；**P1 补齐 `OAS-only (c_q=0)`、$c_q$ 敏感性与音频 3-seed** |

---

## 3. 纯 C99 引擎与 STM32 物理板级实测矩阵（G4 / E5–E8）

| 实验 ID | 对应代码与门禁 | 实测内容与验收标准 | 当前状态 |
| :---: | :--- | :--- | :---: |
| **Host G4** | `firmware/tinyacl_mcu/` (`make test_d179`, `make test_d192`) | 纯 C99 零 `malloc` 严苛编译（`-Wall -Wextra -Werror -pedantic`），校验 `D=179` (`50.13/65.03 KB`) 与 `D=192` (`56.12/74.62 KB`)、`max_rel_err < 1e-4`、`top1=100%` | ✅ **PASS** (`8.05e-6`, `32/32`) |
| **Gate G7a（冒烟）** | `firmware/stm32h7a3_tinyacl` | H7A3 @ 280 MHz 合成特征（4 任务/192 训练/32 测试）Bit-Exact + DWT（`predict_head=0.203 ms`, `batch_update=0.751 ms/sample`, `consolidate=81.75 ms`, `max_rel_err=8.17e-6`） | ✅ **PASS**（见 `docs/board_h7a3_results.md`） |
| **Phase P2（固件补完）** | `tinyacl_flash_hal.h` + `tinyacl_v3.{h,c}` + H7A3 | ① 真实双扇区 A/B NOR Flash 擦写读回与掉电恢复；② 修复 `NO_W_RAM` 直接从 Flash XIP 读本次学到的 `W`；③ C99 新增 `Q15/Q15` 模式与 `0xA5` 栈水位线；④ 真实特征流 10 任务 **`E8-Full`**（板端 AIA/Last 误差 `≤ 0.1 pp`） | 🔄 **Phase P2 排期中** |
| **E5–E8（F412ZG 终测）** | `NUCLEO-F412ZG + INA219` | 100 MHz M4F 256 KB 连续 SRAM1 物理实测：`.ld`/`.map` + 栈水位线（`<256 KB`）、端到端骨干+分类头延迟、INA219 活跃窗口能耗（`µJ/update`, `mJ/consolidate`）、真 Flash 寿命与 `E8-Full` | ⏳ **待硬件到货（Phase P3）** |
