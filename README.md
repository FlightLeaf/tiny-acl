# TinyACL — Phase 1 PyTorch 仿真与定点/低秩消融实验框架

本框架严格对应 [paper_skeleton.md](paper_skeleton.md) 与 [experiment_matrix.md](experiment_matrix.md) 的 **Phase 1（E1–E4，Host 门禁 G0–G4）**，专为 **RTX 5070 Ti** 训练/仿真端与 **<256 KB 物理裸机 MCU** 协同部署设计。

## 目录结构

```text
tiny-acl/
├── paper_skeleton.md                # 论文逻辑骨架（tech-paper-template 规范）
├── experiment_matrix.md             # 全阶段实验验证矩阵（E1–E8）
├── requirements.txt                 # Python 依赖
├── base-session/dataset/            # 本地数据集目录（已包含 cifar-10-python.tar.gz）
├── configs/                         # E1 / E3 / E4 YAML 配置文件
├── src/tinyacl/
│   ├── data/continual_streams.py    # CIFAR-10 / CIFAR-100 / Synthetic（支持 CIL 与 Si-Blurry GCIL）
│   ├── models/backbones.py          # MCU 轻量骨干（TinyConvBackbone ~65K / MobileNetV2Tiny-w0.35）
│   ├── models/quant_sim.py          # INT8/INT4 通道量化 + FP16/Q31/Q15/BFP16 定点算术仿真
│   ├── algorithms/seed_rp.py        # Module A: SeedRP（与 C99 逐比特一致的 Xorshift32 流式投影）
│   ├── algorithms/lowrank_qrls.py   # Module B: LowRank-QRLS（Woodbury / Full-Cholesky / Block-Cholesky / LowRank-Nystrom）
│   ├── algorithms/baselines.py      # E2 基线（Finetune / Light-EWC / Light-LwF / LifeLearner-Lite / TTE-SparseCL）
│   ├── utils/sram_estimator.py      # 精确裸机 SRAM/Flash 账本（<256 KB & <128 KB 门禁校验）
│   └── export/export_c_vectors.py   # 导出 Host Gate G4 C99 黄金测试向量（tinyacl_golden_vectors.h）
├── scripts/
│   ├── run_smoke_test.py            # 秒级端到端冒烟测试
│   ├── run_e1_pretrain.py           # E1: 轻骨干预训练 + INT8/INT4 PTQ 评测
│   ├── run_e2_baselines.py          # E2: 多种子主实验基线对比
│   ├── run_e3_rank_ablation.py      # E3: Rank r / Block b / 投影维度 M / lambda 帕累托扫描
│   └── run_e4_quant_stability.py    # E4: INT8/INT4 × FP32/FP16/Q31/Q15/BFP16 数值稳定性与 C99 导出
└── results/                         # 自动生成的只增不覆实验结果目录
```

## 快速运行命令（本机或 RTX 5070 Ti 训练机）

### 0. 端到端冒烟测试（验证全部模块、内存门禁与 C99 导出）
```bash
python scripts/run_smoke_test.py
```

### 1. E1 — 轻量骨干预训练与 INT8/INT4 PTQ 基准（直接读取本地 `cifar-10-python.tar.gz`）
```bash
python scripts/run_e1_pretrain.py --config configs/e1_pretrain_cifar10.yaml
# RTX 5070 Ti 上运行 CIFAR-100 主基准：
python scripts/run_e1_pretrain.py --config configs/e1_pretrain_cifar100.yaml
```

### 2. E2 — 多种子持续学习基线全面对比
```bash
python scripts/run_e2_baselines.py --dataset cifar10 --num-tasks 5 --seeds 42 43 44 --checkpoint <E1输出路径/backbone_fp32.pt>
```

### 3. E3 — 低秩 Rank / 分块尺寸 / 投影维度与 `<256 KB` SRAM 帕累托扫描
```bash
python scripts/run_e3_rank_ablation.py --config configs/e3_rank_sweep.yaml --checkpoint <E1输出路径/backbone_fp32.pt>
```

### 4. E4 — 定点量化掉点、Cholesky 数值稳定性分析与 STM32 C99 向量导出（过门禁 G4）
```bash
python scripts/run_e4_quant_stability.py --config configs/e4_quant_stability.yaml --checkpoint <E1输出路径/backbone_fp32.pt>
```
