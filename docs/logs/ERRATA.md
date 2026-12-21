# Hardware Serial & Power Log Errata (`docs/logs/ERRATA.md`)

> **原则**：`docs/logs/*.log` 保留硬件串口与读表端的逐字原始捕获内容，不做正文内事后插注；所有关于固件日志文案缺陷、打印字段瑕疵或实验边界的勘误说明统一登记于本文件。

---

## Erratum 1 — `f412_stage2_e2e_d192_q15_raw_20261218.log`

1. **`[E2E_W5_FLASH] prog=0.13 ms` 打印字段瑕疵（第 72 行）**：
   - 捕获该日志时，固件打印的是 `flash_ctx->last_program_cycles`（仅记录最后一次 4 字节 `commit_magic` 写入耗时），而非整槽累计编程周期；
   - 全槽 `153,504 B` 完整编程耗时约 `629.6 ms`（见同日志第 33 行 `avg_prog=629.58 ms`），且已完整包含在 W5 的 `17,479.07 ms` DWT 总时长与 `INA219` 能量积分窗口内；
   - 固件源码 [`tinyacl_f4_p3_suite.c#L688`](../../firmware/stm32f412_tinyacl/Core/Src/tinyacl_f4_p3_suite.c#L688) 已修正为输出 `flash_ctx->total_program_cycles`，后续重跑将生成修正后新日志，原日志保持逐字不变。

2. **W5 串口标题文案与实际循环语义偏差（第 70–71 行）**：
   - 原日志打印 `48 raw utterances -> 6x batch_i8(8) -> A/B Flash commit` 与 `1 full 48-sample keyword enroll + A/B Flash commit`；
   - 经代码审计（[`tinyacl_f4_p3_suite.c#L655-L674`](../../firmware/stm32f412_tinyacl/Core/Src/tinyacl_f4_p3_suite.c#L655-L674)），实际循环为 `idx = (b * 8u + i) & 1u`，即 **2 条 KWS 官方测试样本各交替重复 24 次**（共 48 次前向），且初始状态为开机 `G7a` 合成头（已包含标签 `0..39`），无注册后准确率评估；
   - 因此该次捕获仅作为 **`48× backbone forward + 6× batch_i8(8) + consolidate + A/B Flash commit` 运行时与能耗微基准**，不得解读为“48 条独立新关键词注册学习效果”。真实端到端注册闭环由 `Gate R56-C1` 另行捕获并归档新日志。

3. **Gate G7b `cos_sim=1.0000001`（第 42 行）**：
   - 系 FP32 单位归一化向量内积的浮点舍入微偏（超出理论上限 1 约 `1e-7`）；正文与表格统一写作 `1.000000`（FP32 精度内）。

---

## Erratum 2 — `f412_stage2_e2e_ina219_raw_20261218.log`

1. **读表端窗口标签复用与子行忽略说明**：
   - H7A3 外部 `INA219` 读表固件复用了 Stage 1 的窗口打印名称（`W1_IDLE_WFI`..`W5_CONSOLIDATE`），实际与 Stage 2 五窗口一一对应（`W1 IDLE_WFI`、`W2 BACKBONE_ONLY`、`W3 E2E_PREDICT`、`W4 E2E_SAMPLE_UPDATE`、`W5 E2E_ENROLL_48`），其自动打印的 `Per-sample/Per-solve` 子行沿用了 Stage 1 分母，计算 Stage 2 窗口均能耗时以 `P_mean * t_DWT_F4 / N_stage2` 为准。
2. **单次窗口 `std_i` 与测量不确定度边界**：
   - 日志中 `I=mean+/-std mA` 的 `std` 为单次连续窗口内 ~115 Hz 采样的瞬时电流离散度，而非多次独立上电的 run-to-run 标准差；
   - `W3 - W2`（`+0.125 mJ / 0.777 ms`）处于单次捕获抽样噪声与未校准系统误差包络之内，正文端到端分类头能耗改引 Stage 1 孤立实测值（`85.6 µJ`），并等待 `Gate R56-C2` 补做 3–5 次独立重复测量。
