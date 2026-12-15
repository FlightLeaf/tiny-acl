# TinyACL 实验验证矩阵（Experiment Matrix — v3.0 实证定稿版）

> **更新日期**：2026-12-15  
> **状态总览**：
> - **Phase 0（E1 / E0 v2.1 / E0b / E0c）**：✅ **已完成并通过预注册门控（Branch B 升级版胜出）**
> - **Phase 1（E2 v3.0 主表 / E4 v3.0 位宽稳定性）**：✅ 核心表已完成，2×2 全因子补测 (`run_patch_2x2_v3.sh`) 在 AutoDL 运行中
> - **Phase 2（E5–E8 STM32 裸机实测）**：🔄 纯 C99 引擎 (`firmware/tinyacl_mcu/`) 与 Host Bit-Exact 验证正在推进，待 NUCLEO-F412ZG + INA219 到货后实测板级数据

---

## 1. 硬件平台分工与约束红线

| 角色 | 硬件规格 | 核心职责 | 硬件红线 |
| :--- | :--- | :--- | :--- |
| **GPU 仿真与训练端** | AutoDL **Tesla T4**（16 GB） / PC **RTX 5070 Ti** | E0–E4 全量预训练、多随机种子基线、位宽悬崖与 C99 黄金向量导出 | 所有结果落盘至 `results/` 非覆盖目录 |
| **主目标 MCU（物理 ≤256 KB）** | **ST NUCLEO-F412ZG**（`STM32F412ZG`, Cortex-M4F @ 100 MHz, FPv4-SP 单精度 FPU, **256 KB 单一连续 SRAM1 无 CCM** / 1 MB Flash — 对齐 `MCUNetV2-M4`） | 论文主结果的 `<256 KB` 物理裸机实证：`.map` 静态内存审计、DWT 周期时延、INA219 活跃能耗与串口灌流闭环 | 无原生 FP16 算术；零 `malloc`；NOR Flash 按扇区擦除（双扇区 A/B Ping-Pong） |
| **跨核对照 MCU（已有）** | **ST NUCLEO-H7A3ZI-Q**（`STM32H7A3ZIT6Q`, Cortex-M7 @ 280 MHz, 1.4 MB 多 bank SRAM, 2 MB Flash） | 新板到货前固件 Bit-Exact 打通 + 论文中 M4F vs. M7 跨核对比（不作为 `<256 KB` 上限主证明） | 强制保留 `PWR_DIRECT_SMPS_SUPPLY`，禁止切 LDO |
| **功耗测量模块** | **INA219**（0.1 Ω 分流电阻，断开 ST-Link 串接 `IDD` 跳线） | 以 **$N = 500\text{–}1000$ 次连续重复窗口积分 ÷ $N$** 实测活跃推理与更新能耗（µJ/update） | 明确注明不测 µA 深度休眠电流；同步报扣静流前后两列 |

---

## 2. 已完成并锁定的核心仿真矩阵（Phase 0 & Phase 1）

| 实验 ID | 脚本与数据目录 | 实验覆盖范围 | 状态 | 已验证核心结论 |
| :---: | :--- | :--- | :---: | :--- |
| **E1** | `scripts/run_e1_pretrain.py`<br>`results/e1_pretrain_*` | `MobileNetV2-Tiny`（264.5K / 258 KB INT8）与 `Tiny-DSCNN`（81.6K / 79.7 KB INT8）在 CIFAR-10 / CIFAR-100 预训练与 INT8/INT4 PTQ | ✅ 核心完成<br>🔄 2×2 补全中 | INT8 权重量化相对 FP32 掉点 ≤ `0.10 pp`（近乎无损）；INT4 掉点 `2.4–8.7 pp` |
| **E0 v2.1** | `scripts/run_e0_kill_gate.py`<br>`results/e0_kill_gate/20261214_203303_cifar100` | Iso-Byte 门控：9 臂（`A0–A4, B0, B1, U0, U1`）× CIFAR-100（3 固定序 × 3 seeds + Si-Blurry = 108 组） | ✅ 已完成 | **Branch A（SeedRP 扩维）全面证伪**：`A1` 条件数 $4.48\times 10^{16}$，`A2–A4` 全线败给原生维 `A0` |
| **E0b** | `scripts/run_e0b_cosine_lambda.py`<br>`results/e0b_cosine_lambda/*` | Base-50 vs Novel-50 拆解；总协方差白化 vs 类内白化；B50-Inc50 vs 零重叠 C10→C100 对照 | ✅ 已完成 | 揭示 Raw Ridge 饿死新类（Novel50=`11.56%`）与 O-FSCIL 零重叠崩盘（`8.03%`）两大机理 |
| **E0c** | `scripts/run_e0c_adaptive_shrinkage.py`<br>`results/e0c_adaptive_shrinkage/*` | 减法重构 vs **Chan/Welford PSD 累加**；小 $\alpha$ 扫参；`QA-OAS / QA-Trace / QA-Cond` 零调参对比；位宽悬崖 | ✅ 已完成 | 捕获混合精度灾难性相消（`5/5 → 0/5` 崩溃修复）；确立零超参 **`QA-OAS`** 胜出 |
| **E2 v3.0** | `scripts/run_e2_v3_main_table.py`<br>`results/e2_v3_main_table/*` | **12 种方法 × 3 seeds (`42, 43, 44`) × 2 协议（CIL hard + Si-Blurry）× 2×2 全因子场景**（共 288 组） | ✅ `b50_mv2`, `zero_overlap_dscnn` 完成<br>🔄 其余 2 格补测中 | `TinyACL v3.0 (QA-OAS, Q15/Q7, 50–56 KB)`：<br>• B50-Inc50 CIL `61.66% / 50.21%`（胜 O-FSCIL，距 FP32 仅 `0.11 pp`），Si-Blurry `50.29% / 50.13%`（持平 FP32）<br>• 零重叠 C10→C100 CIL `35.52% / 24.76%`（**O-FSCIL 3.1×**），Si-Blurry `26.25% / 23.75%`（**3.35×**） |
| **E4 v3.0** | `scripts/run_e2_v3_main_table.py --mode e4_ablation`<br>`results/e4_v3_bitwidth_ablation/*` | **3 seeds × Backbone `{FP32, INT8, INT4}` × State `{FP32, Q15, Q12, Q10, Q7}` × `{Naive a=2e-5, QA-OAS, QA-Cond}`** | ✅ 已完成 | `Naive` 在 `Q10` 崩溃 `6/10`、在 `Q7` 崩溃 **`10/10`**；**`QA-OAS` 全位宽 `0/10` 零崩溃**，且 `Q12` 几乎零损 |

### 待补可选扩展实验（E2-Ext，提升顶会说服力）
- **E2-Ext（第二模态：嵌入式音频 / 传感）**：在 **Google Speech Commands v2（KWS 关键词持续学习）** 或 **UCI-HAR（惯性传感持续学习）** 上复现 3-seed 主表，证明 TinyACL v3.0 不局限于视觉任务。

---

## 3. 阶段二：纯 C99 裸机引擎与 STM32 物理板级实测矩阵（E5–E8）

| 实验 ID | 对应代码与门禁 | 核心实测项与测量方法 | 验收硬标准 |
| :---: | :--- | :--- | :--- |
| **G4（宿主机对齐）** | `firmware/tinyacl_mcu/` + `scripts/export_v3_golden.py` | 纯 C99（`-std=c99 -O3 -Wall -Wextra -Werror`，零 `malloc`）在 PC 宿主机跑完完整逐样本/逐批 Welford 累加 + `QA-OAS` + 原地 Cholesky 求解，与 PyTorch 黄金向量逐元素对齐 | 最大绝对 logits 误差 **`< 1e-4`**，Top-1 预测 **100% 一致**，动态堆分配 **`0 B`** |
| **E5（真实内存审计）** | `arm-none-eabi-size` + `.map` + `0xA5` 栈水位线（门禁 G5） | 精确统计 `.data + .bss + stack + Arena`；**F412ZG** 报 256 KB 单一连续 SRAM1 峰值，**H7A3** 按 bank 拆报最大连续 span | **总峰值严格 `< 256 KB`**（`tiny_dscnn` 100 类冲 **`< 128 KB`**），状态段实测与理论公式误差 `< 1 KB` |
| **E6（DWT 周期时延）** | `DWT->CYCCNT` 精确计数（F412ZG @ 100 MHz vs H7A3 @ 280 MHz） | 拆分汇报：（1）单样本前向特征提取耗时；（2）单样本 Welford `Q15` 秩-1 更新耗时；（3）任务末 `QA-OAS` + 原地 FP32 Cholesky 求解耗时 | 给出毫秒级逐阶段剖析表（证明增量更新相对骨干前向开销极低） |
| **E7（INA219 活跃能耗 & Flash 寿命）** | 断 ST-Link 测 `IDD` + GPIO 触发窗口积分（门禁 G6） | 连续运行 $N = 500\text{–}1000$ 次单样本更新与求解，积分能耗 ÷ $N$；实测 **双扇区 A/B Ping-Pong** 写 Flash 耗时、能耗与每任务扇区擦除次数 | 输出活跃 µJ/样本与 mJ/任务（直接对标 `O-FSCIL` 12 mJ/新类）；每任务严格 **1 次扇区擦除** |
| **E8（板端串口闭环验证）** | 串口逐任务灌流特征/图像至 MCU（门禁 G7） | 片上独立完成 10 任务增量学习与全历史测试集评测，回传每步精度矩阵 | 板端 AIA / Last Acc 与 PC C99 仿真误差 **`≤ 0.1 pp`** |
