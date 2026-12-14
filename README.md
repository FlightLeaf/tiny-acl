# TinyACL — Phase 1 PyTorch 仿真与定点/低秩消融实验框架（v2.1 审稿定稿版）

本框架严格对应 [paper_skeleton.md](paper_skeleton.md)（v2.1）与 [experiment_matrix.md](experiment_matrix.md)（v2.1）的 **Phase 0–1（预注册 Iso-Byte E0 生死门禁 + E1–E4，Host 门禁 G0–G4）**，专为 **RTX 5070 Ti** 仿真端与 **物理 ≤256 KB 裸机 MCU（推荐 STM32F412ZG 连续 256 KB SRAM1）+ INA219** 协同部署设计。

## 目录结构

> **新手/训练机第一步**：请直接阅读 **[阶段零（Phase 0 / E0 生死门禁）详细操作指南](docs/phase0_e0_guide.md)**（含 RTX 5070 Ti `cu128` 环境搭建、数据集下载、执行命令与三分支结果判读）。

```text
tiny-acl/
├── docs/phase0_e0_guide.md          # ★ 阶段零详细操作指南（RTX 5070 Ti 环境 + 数据 + E0 执行）
├── paper_skeleton.md                # 论文逻辑骨架（v2.1：Iso-Byte 定位 + 完整文献谱系 + 硬件纠错）
├── experiment_matrix.md             # 全阶段实验验证矩阵（E0 预注册门禁 + E1–E8）
├── requirements.txt                 # Python 依赖
├── base-session/dataset/            # 本地数据集目录（已包含 cifar-10-python.tar.gz）
├── configs/
│   ├── e0_kill_gate.yaml            # ★ E0 预注册 Iso-Byte 生死门禁（A0–A4, B0–B1, U0–U1 + 硬阈值）
│   ├── e1_pretrain_cifar10.yaml     # E1 CIFAR-10 预训练（直读本地压缩包）
│   ├── e1_pretrain_cifar100.yaml    # E1 CIFAR-100 主基准预训练（RTX 5070 Ti）
│   ├── e3_rank_sweep.yaml           # E3 宽度/秩/分块/阻尼消融扫描
│   └── e4_quant_stability.yaml      # E4 INT8/INT4 × 解耦存储/FPU-FP32 稳定性扫描（无虚构 FP16 算术）
├── src/tinyacl/
│   ├── data/continual_streams.py    # CIFAR-10 / CIFAR-100 / Synthetic（CIL 难/中/易固定类序 + Si-Blurry）
│   ├── models/backbones.py          # MCU 轻量骨干（TinyConvBackbone ~65K / MobileNetV2Tiny-w0.35）
│   ├── models/quant_sim.py          # INT8/INT4 PTQ + 解耦存储/计算位宽（FP32/FP16/Q31/Q15/Q7/BFP16）
│   ├── algorithms/seed_rp.py        # M=D 直连 / Xorshift32 SeedRP / Top-k 稀疏 / Hadamard / Dense
│   ├── algorithms/lowrank_qrls.py   # 条件数触发自适应阻尼 + 解耦 FPU-FP32 Cholesky / CORE-ACL / Woodbury
│   ├── algorithms/baselines.py      # O-FSCIL (DATE'24) / Finetune / 轻量头复现 EWC&LwF / LifeLearner-Lite / TTE-SparseCL
│   ├── utils/metrics.py             # AIA / Last Acc / New-Task Plasticity / Residual Forgetting / BWT
│   ├── utils/sram_estimator.py      # 精确字节级 MCU SRAM/Flash 账本（含 O-FSCIL、M=D、INT8 Gamma 与 Flash 固化）
│   └── export/export_c_vectors.py   # 导出 Host Gate G4 C99 黄金测试向量（tinyacl_golden_vectors.h）
├── scripts/
│   ├── run_smoke_test.py            # 秒级端到端冒烟测试
│   ├── run_e0_kill_gate.py          # ★ E0 预注册 Iso-Byte 生死门禁（含 Bootstrap 95% CI）
│   ├── run_e1_pretrain.py           # E1 轻骨干预训练与 INT8/INT4 PTQ 评测
│   ├── run_e2_baselines.py          # E2 三方帕累托基线对比
│   ├── run_e3_rank_ablation.py      # E3 宽度/秩/分块帕累托扫描
│   └── run_e4_quant_stability.py    # E4 解耦位宽数值稳定性与 C99 导出
└── results/                         # 自动生成的只增不覆实验结果目录（已被 .gitignore 忽略）
```

## 快速运行顺序（RTX 5070 Ti 优先运行 E0 决定分支！）

### 0a. 本地端到端冒烟测试
```bash
python scripts/run_smoke_test.py
```

### 0b. ★ E0 — 预注册 Iso-Byte 生死门禁（先预训练 E1，再跑 E0 拿 95% CI 决定分支 A/B/C）
```bash
python scripts/run_e1_pretrain.py --config configs/e1_pretrain_cifar100.yaml
python scripts/run_e0_kill_gate.py --config configs/e0_kill_gate.yaml --checkpoint <E1输出路径/backbone_fp32.pt>
```

### 1. E2 / E3 / E4 — 三方帕累托、消融与 STM32 C99 向量导出
```bash
python scripts/run_e2_baselines.py --dataset cifar100 --num-tasks 10 --seeds 42 43 44 --checkpoint <E1权重>
python scripts/run_e3_rank_ablation.py --config configs/e3_rank_sweep.yaml --checkpoint <E1权重>
python scripts/run_e4_quant_stability.py --config configs/e4_quant_stability.yaml --checkpoint <E1权重>
```
