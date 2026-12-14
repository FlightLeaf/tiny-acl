# TinyACL 实验验证矩阵（Experiment Matrix — v2.1 审稿定稿版）

> **v2.1 核心修正**：
> 1. **E0 重构为严格 Iso-Byte（$B_{\text{analytic}} \approx 90\text{–}100$ KB）实验**：补齐 **`A1`（SeedRP@M=512 + 精确 Gram 超预算参照臂）** 分离投影与近似效应；补齐 **`B1`（TTE-sparse）+ CORE50 远域流** 使分支 C 可测；删除无效的 `M=256` 分块臂与超预算 `M=2048` 臂；**预注册 A/B/C 数值阈值写死进 `configs/e0_kill_gate.yaml` 并在跑实验前提交 Git**；
> 2. **硬件纠错**：删除 Cortex-M4F/M7 硬件不存在的 `Compute = FP16`（仅保留 `Storage=FP16 + Compute=FP32-FPU`）；NOR Flash 改用 **双扇区 A/B Ping-Pong** 并报告每任务 **扇区擦除次数**；明确 **STM32F412ZG** 为单一连续 256 KB SRAM1（无 CCM RAM，对齐 MCUNetV2-M4），H7A3 按 bank 报告连续 span；
> 3. **功耗测量严谨化**：明确 INA219 采用 **$N=500\text{–}1000$ 次连续重复窗口积分 $\div N$** 测活跃 µJ/update（断开 ST-Link 测 `IDD`，不以 INA219 推算 µA 睡眠续航；建议有条件加购 Nordic PPK2 做交叉验证）。

---

## 1. 硬件平台分工与选型清单

| 角色 | 硬件规格 | 核心职责 | 备注与硬件红线 |
| :--- | :--- | :--- | :--- |
| **PC 训练与仿真端**（已有） | 训练 PC + **NVIDIA RTX 5070 Ti** | E0 预注册生死门禁、E1–E4 全量预训练/基线/消融、Bit-Exact 纯 C 仿真验证 | 优先 1 周内跑完 E0（9 次统计 + 95% CI）敲定分支 A/B/C |
| **主目标 MCU 板**（新购，物理 ≤256 KB SRAM） | **首选 NUCLEO-F412ZG**（STM32F412ZG，Cortex-M4F @ 100 MHz，FPv4-SP 仅 FP32，**256 KB 单一连续 SRAM1 无 CCM / 1 MB Flash** — 与 `MCUNetV2-M4` 同款）<br>备选：**NUCLEO-F446RE**（128 KB SRAM / 512 KB Flash）或 **NUCLEO-F411RE**（128 KB SRAM / 512 KB Flash） | 论文主结果的 `<256 KB`（或 `<128 KB`）物理裸机实证：`.map` 内存硬审计、DWT 时延、INA219 活跃能耗与串口闭环遗忘验证 | M4F 无原生 FP16 算术；INT4 需软件解包且开销必须单独实测；Flash 擦除按扇区（16/64/128 KB） |
| **跨核对照 MCU 板**（已有） | **ST NUCLEO-H7A3ZI-Q**（STM32H7A3ZIT6Q，Cortex-M7 @ 280 MHz，FPv5，2 MB Flash，1.4 MB 多 bank SRAM） | 新板到货前固件打通 + 论文中 M4F vs. M7 跨核对照（**按 bank 报告最大连续 span，不作为 <256 KB 物理上限主证明**） | 必须保持 `PWR_DIRECT_SMPS_SUPPLY`；引用 STM32H743 时注明总 RAM 1 MB（512 KB AXI） |
| **功耗测量模块**（新购） | **INA219**（~125 SPS, 0.1 Ω 分流, 约 100 µA 分辨率）+ 独立辅助采样板（可选补充 **Nordic PPK2** 100 kSPS µA 级） | 断开 ST-Link 后串联 `IDD` 跳线，以 **N=500–1000 次连续重复窗口积分 ÷ N** 实测活跃推理与更新 µJ/样本 | **不拿 INA219 测 µA 级睡眠电流或推算多年纽扣电池续航**；报告扣除板级静态电流前后两列 |

---

## 2. 阶段零（第 1 周最高优先级）：E0 预注册 Iso-Byte 生死门禁实验

**脚本**：`scripts/run_e0_kill_gate.py` · **预注册配置**：`configs/e0_kill_gate.yaml`
**解析状态预算定义**：$B_{\text{analytic}} = 256\text{ KB} - \text{Arena}_{\text{peak}} - \text{Stack}(8\text{ KB}) \approx \mathbf{90\text{–}100\text{ KB}}$。

| 臂 ID | 配置（统一 `Storage=INT16/INT8 + Compute=FP32-FPU`） | 约计解析状态字节（$C=100, D=256$） | 实验作用 |
| :---: | :--- | :---: | :--- |
| **A0** | **`M = D` 无投影精确对称 Gram**（$\Sigma$ INT16 打包 64 KB + $\Gamma$ INT8 25 KB） | **~89 KB** ✅ | **核心基准（分支 B 候选）** |
| **A1** | **`SeedRP@M=512` + 精确对称 Gram**（$\Sigma$ 256 KB + $\Gamma$ 50 KB） | **~306 KB**（超预算） | **上界参照臂**：严格分离“随机投影有用性”与“协方差近似折损” |
| **A2** | **`SeedRP@M=512` + `CORE-ACL` 秩-32**（因子 32 KB + $\Gamma$ INT8 50 KB） | **~82 KB** ✅ | **分支 A 候选（低秩方差恢复）** |
| **A3** | **`SeedRP@M=512` + 分块 Cholesky $b=64$**（8 块 INT16 对称打包 32.5 KB + $\Gamma$ INT8 50 KB） | **~82.5 KB** ✅ | **严格同字节对比：保序分块 vs. 失序秩-32** |
| **A4** | **`SeedRP@M=1024` + `CORE-ACL` 秩-16 + $\Gamma$ INT8**（因子 32 KB + $\Gamma$ 100 KB） | ~132 KB（仅小 Arena 骨干可行） | 宽 $M$ 极限压缩探针 |
| **B0** | **`O-FSCIL` 量化原型记忆**（Wibowo et al., IEEE DATE 2024，无 $\Sigma$） | **~25 KB** ✅ | 一阶原型 vs. 二阶协方差对标 |
| **B1** | **`TTE-SparseCL`**（静态稀疏通道微调） | 需实测 | **让分支 C 可判定**（近域/远域对照） |
| **U0 / U1** | Joint Upper Bound / Sequential Finetune Lower Bound | — | 理论天花板与地板 |

- **数据集与统计**：**CIFAR-100**（难/中/易 3 固定类序 × 3 seeds = 9 次 + Si-Blurry）+ **CORE50 远域 1 序**（专门用于判定分支 C），全部报 **Bootstrap 95% CI**。
- **预注册三分支硬阈值（已写入 `configs/e0_kill_gate.yaml`）**：
  - **分支 A（投影近似胜出）**：某 $\le 96$ KB 解析状态配置在 CIFAR-100 难序上 AIA $\ge \text{A0} + \mathbf{1.5\text{ pp}}$（95% CI 下界 $> 0$），且 Si-Blurry 残余遗忘较 `A0` 不超过 $+2.0\text{ pp}$。
  - **分支 B（`M=D` Less-is-More 胜出）**：最优 $\le 96$ KB 投影配置较 `A0` 提升 $< \mathbf{0.5\text{ pp}}$，且字节数 $\ge 1.5\times$。
  - **分支 C（冻结骨干触顶，转轨 `HeteroCL`）**：冻结解析最优配置在 CORE50 远域流上落后 `B1 (TTE-sparse)` 超 **5.0 pp**，或在 CIFAR-100 上落后 `U0 (Joint)` 超 **15.0 pp**。

---

## 3. 阶段一：预训练、三方帕累托与稳定性矩阵（RTX 5070 Ti，E1–E4）

- **E1（轻骨干预训练与 PTQ）**：`MobileNetV2Tiny-w0.35` / `TinyConvBackbone` / `DS-CNN-Tiny` 在 CIFAR-10（本地已有）、CIFAR-100、CORE50、Speech Commands v2、UCI-HAR 上导出 FP32 / INT8 / INT4 冻结骨干（**门禁 G0**）。
- **E2（三方帕累托基线对比）**：完整对比 **冻结解析/原型家族**（O-FSCIL, M=D, ACIL/RanPAC/GACL, DS-AL, LoRanPAC, CORE-ACL, TinyACL）vs. **稀疏反传/回放家族**（TTE [NeurIPS 2022], Paissan et al. [CVPRW 2024], LifeLearner [SenSys 2023], Rüb et al. [arXiv:2409.07114], 以及我们复现的轻量化头版 EWC/LwF），报告 **AIA、Last Acc、New-Task Plasticity、Residual Forgetting**（**门禁 G1**）。
- **E3（宽度/秩/分块与条件数阻尼消融）**：在 E0 胜出分支基础上精细扫描 $b, q, \lambda$ 以及 **条件数触发自适应阻尼（开 vs. 关）** 与 **Kahan 补偿求和（开 vs. 关）** 的收益（**门禁 G2**）。
- **E4（解耦存储/FPU 计算稳定性与 C99 导出）**：扫描 `Backbone ∈ {FP32, INT8, INT4}` × `Storage ∈ {FP32, FP16, Q31, Q15, Q7, BFP16}` × **`Compute ∈ {FP32-FPU, Q15}`（无虚构 FP16 算术）**；验证 10–20 任务条件数稳定性，导出 Bit-Exact `tinyacl_golden_vectors.h`（**Host 门禁 G4**）。

---

## 4. 阶段二：物理 ≤256 KB MCU 真机实测矩阵（E5–E8，门禁 G5–G7）

| 实验 ID | 核心实测项 | 测量协议与硬件纪律 | 验收标准 |
| :--- | :--- | :--- | :--- |
| **E5** | **真实内存与连续 Span 审计** | `arm-none-eabi-size` + `.map` + `0xA5` 栈水位线；**F412ZG** 报连续 256 KB SRAM1 峰值，**H7A3** 按 SRAM bank 拆报最大连续 span | 总峰值严格 **<256 KB**（10 类冲 <128 KB）；消融 Arena 复用与分类头 Flash 固化省下的实测字节（**门禁 G5**） |
| **E6** | **DWT 周期时延剖析** | Cortex-M `DWT->CYCCNT` 精确计时；额外单独实测 **Cortex-M4F 上 INT4 软件解包耗时** | 拆分汇报前向耗时 vs. 投影耗时 vs. 解析更新耗时，客观量化前向主导规律 |
| **E7** | **INA219 活跃能耗 & Ping-Pong Flash 寿命** | 断开 ST-Link 测 `IDD`，**INA219** 经 GPIO 触发积分 **$N=500\text{–}1000$ 次连续重复窗口 $\div N$**（并汇报扣静态电流前后两列）；实测 **双扇区 A/B Ping-Pong** 落盘耗时、能耗与每任务扇区擦除次数 | 输出活跃推理 µJ 与活跃更新 µJ（对标 `O-FSCIL` 12 mJ/新类）；不以 INA219 声明 µA 睡眠续航（若后续购入 PPK2 再补全周期续航）（**门禁 G6**） |
| **E8** | **板端串口灌流抗遗忘闭环** | 串口逐任务灌流至物理 ≤256 KB MCU，片上独立执行更新与全历史测试集评测 | 板端实测精度与 PC C99 仿真误差 **≤ 0.2 pp**（**门禁 G7**） |
