# TinyACL 阶段零（Phase 0 / E0 生死门禁）详细操作指南

> **适用目标**：在 **RTX 5070 Ti 训练 PC**（支持 Windows PowerShell 与 Linux Bash）上，从零完成环境搭建、数据准备、轻量骨干预训练（E1）与 **E0 预注册 Iso-Byte 生死门禁实验**，在投入数周编写 STM32 裸机 C 固件之前，用 1 周内（实际 GPU 计算约 20–40 分钟）的严谨实验数据敲定论文的最终分支（分支 A / 分支 B / 分支 C）。
>
> **前置对齐**：本文档对应仓库版本 `v2.1`（预注册配置已锁定于 [configs/e0_kill_gate.yaml](../configs/e0_kill_gate.yaml)）。

---

## 0. 阶段零的核心目标与预期耗时

| 环节 | 核心产出 | RTX 5070 Ti 预计耗时 |
| :--- | :--- | :---: |
| **Step 1：环境搭建与 GPU 自检** | Conda `tinyacl` 环境 + 支持 Blackwell (`sm_120`) 的 PyTorch CUDA | 5–10 分钟 |
| **Step 2：数据集准备** | `CIFAR-10`（复用已有）+ `CIFAR-100`（自动/离线下载）+ 可选 `CORE50` | 2–10 分钟（视网速） |
| **Step 3：冒烟与 CIFAR-10 快测** | 验证整套链路、显存、日志与 C99 导出无报错 | 3–5 分钟 |
| **Step 4：E1 轻量骨干预训练** | `MobileNetV2Tiny-w0.35` 收敛 FP32 权重 + INT8/INT4 PTQ 基线报告 | 10–15 分钟 |
| **Step 5：E0 预注册 Iso-Byte 门禁** | 9 臂（`A0–A4, B0–B1, U0–U1`）× 3 固定类序 × 3 种子 + `Si-Blurry` + Bootstrap 95% CI | 10–20 分钟 |

---

## 1. 环境搭建（针对 RTX 5070 Ti 训练机）

### 1.1 拉取代码仓库
在训练 PC 上打开终端（Windows PowerShell 或 Linux Bash）：

```bash
# SSH 方式（推荐，需已配置 GitHub SSH Key）
git clone git@github.com:FlightLeaf/tiny-acl.git
cd tiny-acl

# 若训练机未配 SSH，可用 HTTPS 方式：
# git clone https://github.com/FlightLeaf/tiny-acl.git && cd tiny-acl

# 核对当前提交（确保已包含 v2.1 预注册 E0 配置）
git log -n 2 --oneline
```

### 1.2 创建独立 Conda 环境（强烈推荐 Python 3.11）
> **避坑提示**：请使用 **Python 3.11**（PyTorch/TorchVision 生态预编译 wheel 最完整），避免使用过高版本的 Python（如 3.13/3.14）导致依赖缺少二进制包。

```bash
conda create -n tinyacl python=3.11 -y
conda activate tinyacl
```

### 1.3 安装适配 RTX 5070 Ti（Blackwell `sm_120`）的 PyTorch
> **关键避坑（RTX 50 系显卡必读）**：
> RTX 5070 Ti 采用 NVIDIA Blackwell 架构（计算能力 `sm_120`）。旧版 `cu121` / `cu124` 的 PyTorch 2.4/2.5 会在运行时报错 `CUDA error: no kernel image is available for execution on the device`。**必须安装 CUDA 12.8 (`cu128`) 编译的 PyTorch（`torch >= 2.7.0`）**，且主机 NVIDIA 驱动需支持 CUDA 12.8+（先执行 `nvidia-smi` 确认驱动正常）。

```bash
# 1. 先检查显卡驱动是否识别 RTX 5070 Ti
nvidia-smi

# 2. 安装支持 RTX 5070 Ti (sm_120) 的 PyTorch + TorchVision (CUDA 12.8)
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 3. 安装其余项目依赖（numpy / scipy / pyyaml / tqdm / matplotlib）
pip install -r requirements.txt
```

> **若临时使用 Tesla T4（Turing `sm_75`，16 GB 显存）或其他非 50 系显卡**：
> 无需强装 `cu128`；若云主机已预装 PyTorch + CUDA 可直接使用，如需新装则按 `nvidia-smi` 显示的 CUDA 版本选用稳定版 wheel（如 `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124`，老驱动选 `cu121`），显存峰值 <2 GB 完全够用。

*(若国内下载非 PyTorch 依赖较慢，第 3 步可加清华镜像源：`pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`)*

### 1.4 一键验证 RTX 5070 Ti 算子正常（必做！）
不要只测 `torch.cuda.is_available()`，必须实际在 GPU 上做一次矩阵乘与 Cholesky 分解（验证 `sm_120` 核函数真正可用）：

```bash
python -c "
import torch, torchvision, numpy, yaml
print('Torch:', torch.__version__, '| CUDA:', torch.version.cuda, '| GPU:', torch.cuda.get_device_name(0))
a = torch.randn(512, 512, device='cuda')
gram = a.T @ a + torch.eye(512, device='cuda')
L = torch.linalg.cholesky(gram)
print('GPU MatMul + Cholesky OK! norm =', float(L.norm().item()))
"
```
看到输出 `GPU MatMul + Cholesky OK!` 即表示 RTX 5070 Ti 环境完全就绪。

---

## 2. 数据集下载与目录摆放

所有数据集统一存放于仓库内 `base-session/dataset/` 目录（该目录已写入 `.gitignore`，不会误提交至 GitHub）：

```text
tiny-acl/
└── base-session/
    └── dataset/
        ├── cifar-10-python.tar.gz       # CIFAR-10（自动解压为 cifar-10-batches-py/）
        ├── cifar-100-python.tar.gz      # CIFAR-100（自动解压为 cifar-100-python/）
        └── core50/                      # （可选，用于分支 C 远域漂移测试）
```

### 2.1 CIFAR-10（快速链路验证与跨数据集无泄露预训练）
- 如果您是从本机同步，直接把 `d:\Desktop\L-model\tiny-acl\base-session\dataset\cifar-10-python.tar.gz` 拷贝到训练机相同路径即可；
- 或者在训练机上执行以下一行命令自动下载并解压：

```bash
python -c "import torchvision; torchvision.datasets.CIFAR10(root='./base-session/dataset', train=True, download=True)"
```

### 2.2 CIFAR-100（E0 生死门禁核心数据集，约 161 MB）
- **方式 A（推荐，自动下载并校验 MD5）**：
  ```bash
  python -c "import torchvision; torchvision.datasets.CIFAR100(root='./base-session/dataset', train=True, download=True); torchvision.datasets.CIFAR100(root='./base-session/dataset', train=False, download=True); print('CIFAR-100 ready!')"
  ```
- **方式 B（若多伦多大学官网直连超时，手动下载放入目录）**：
  1. 用浏览器或下载器获取 `cifar-100-python.tar.gz`（官方地址：`https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz`，或国内镜像站/ModelScope/HuggingFace 镜像）；
  2. 将压缩包放入 `tiny-acl/base-session/dataset/cifar-100-python.tar.gz`；
  3. 再运行方式 A 的命令，`torchvision` 会自动校验 MD5（`eb9058c3a382ffc7106e4002c42a8d85`）并解压为 `cifar-100-python/`，不会重复下载。

### 2.3 CORE50（用于分支 C 远域漂移判定，可选但建议准备）
- 官方主页与下载说明：`https://vlomonaco.github.io/core50/`（下载 `core50_128x128.zip` 及 `paths.pkl` / `LUP.pkl` / `labels.pkl` 放入 `base-session/dataset/core50/`）。
- 若第一周只想先以最快速度跑通 CIFAR-100 与跨数据集远域替代验证，可以先用 **“CIFAR-10 预训练冻结骨干 → 直接迁移至 CIFAR-100（完全未见类别）”** 作为零类别泄露的强域偏移检验（见 3.3 节方式 B）。

---

## 3. 分步执行流程（从冒烟到正式 E0 门禁）

### Step 1：确认预注册门禁版本干净（科研纪律）
确保 `configs/e0_kill_gate.yaml` 在开跑前处于已提交状态，记录当前 commit hash：

```bash
git status -s
git rev-parse --short HEAD
```

### Step 2：运行本地冒烟测试（约 10 秒）
验证全部算法模块、`O-FSCIL`、`SeedRP`、`LowRank-QRLS`、SRAM 门禁与 C99 导出器工作正常：

```bash
python scripts/run_smoke_test.py
```
预期末尾输出：`[ALL SMOKE TESTS PASSED]`。

### Step 3：预训练冻结轻量骨干（E1）

这里提供 **两种严格对照的预训练协议**，建议在 RTX 5070 Ti 上 **两者都跑**（总共不到 20 分钟），消除任何关于“基类数据泄露”的审稿质疑：

#### 协议 1（推荐主跑 — 零类别泄露迁移协议：CIFAR-10 预训练 → CIFAR-100 10 任务增量）
先用全量 CIFAR-10 训练轻量 `MobileNetV2Tiny-w0.35`（确保 CIFAR-100 的 100 个类在骨干预训练阶段 **100% 未见过**）：

```bash
# 快速用 CIFAR-10 全量训练 MobileNetV2Tiny-w0.35（约 3-5 分钟）
python scripts/run_e1_pretrain.py --config configs/e1_pretrain_cifar10.yaml --epochs 60
```
*(若想直接用 `mobilenetv2_tiny` 而不是 `tiny_dscnn`，可复制一份 yaml 将 `backbone: mobilenetv2_tiny`、`width_mult: 0.35`、`base_classes: 0` 后运行，输出权重保存在 `results/e1_pretrain_cifar10/<timestamp>/backbone_fp32.pt`。)*

#### 协议 2（标准 B50-Inc50 协议：CIFAR-100 前 50 基类预训练）
直接运行已配置好的 CIFAR-100 E1 脚本（120 epochs，RTX 5070 Ti 上约 8–12 分钟）：

```bash
python scripts/run_e1_pretrain.py --config configs/e1_pretrain_cifar100.yaml
```
运行结束后，终端会打印类似如下的关键路径与 PTQ 掉点摘要，**记下 `checkpoint` 路径**（用于下一步 E0）：
```json
{
  "backbone": "mobilenetv2_tiny",
  "dataset": "cifar100",
  "backbone_params": 238XXX,
  "fp32_acc": 6X.XX,
  "int8_ptq_acc": 6X.XX,
  "int4_ptq_acc": 5X.XX,
  "checkpoint": "results/e1_pretrain_cifar100/20261214_XXXXXX_mobilenetv2_tiny_cifar100/backbone_fp32.pt"
}
```
> **Host 门禁 G0 检查**：确认 `int8_drop_pp`（FP32 与 INT8 精度差）通常应 `< 2.0 pp`；若掉点异常偏大，检查 BatchNorm 是否处于 `eval()` 或调整预训练轮数。

### Step 4：执行正式 E0 预注册 Iso-Byte 生死门禁实验（核心！）

将 `<E1_CKPT_PATH>` 替换为 Step 3 得到的 `backbone_fp32.pt` 路径：

```bash
# 正式运行 E0（CIFAR-100，9 个对照臂 x 3 固定类序 [easy/medium/hard] x 3 种子 [42,43,44] + Si-Blurry）
python scripts/run_e0_kill_gate.py \
    --config configs/e0_kill_gate.yaml \
    --checkpoint <E1_CKPT_PATH>
```

*(Windows PowerShell 请使用反引号 `` ` `` 换行，或直接写成一行命令：)*
```powershell
python scripts/run_e0_kill_gate.py --config configs/e0_kill_gate.yaml --checkpoint results\e1_pretrain_cifar100\<你的时间戳目录>\backbone_fp32.pt
```

- **若想先做 1 分钟快速试跑**（确认脚本读取 CIFAR-100 与权重正常）：
  ```bash
  python scripts/run_e0_kill_gate.py --config configs/e0_kill_gate.yaml --checkpoint <E1_CKPT_PATH> --seeds 42 --protocols cil --ordering-modes hard
  ```
- **正式全量跑完后**，结果会自动保存至新目录（绝不覆盖历史记录）：
  - 逐次明细表：`results/e0_kill_gate/<timestamp>_cifar100/e0_kill_gate_v21.csv`
  - 汇总与 Bootstrap 95% CI：`results/e0_kill_gate/<timestamp>_cifar100/e0_summary_ci95.json`

---

## 4. 如何判读 E0 结果并做出分支决策

跑完 Step 4 后，终端会打印按 `cil` 与 `si_blurry` 分组的 **Bootstrap 95% CI 汇总表**（同时查看 `e0_kill_gate_v21.csv` 中的 `hard` 难序子集）。请严格按以下 **四步判读法** 决策：

### 第一步：先看 `A1` vs `A0`（分离“投影”与“近似”）
- **对比**：`A1`（`SeedRP@M=512` + 精确 Gram，~306 KB 超预算上界） vs. `A0`（`M=D` 无投影直连精确 Gram，~89 KB）。
- **如果 `A1` 相对 `A0` 提升 `< 0.5 pp`**：说明在 $M=512$（$M/D \approx 2\text{–}3$）尺度下，**随机投影本身几乎没有升维收益**，无需再在窄 $M$ 近似上折腾，直接指向 **分支 B（Less Is More）**！
- **如果 `A1` 相对 `A0` 显著提升（如 `+2~4 pp`）**：说明随机投影确有价值，继续看第二步检验低秩/分块近似能否保住这份收益。

### 第二步：再看 `A2` / `A3` vs `A0`（在 ≤96 KB Iso-Byte 预算内裁决分支 A / B）
对照 `configs/e0_kill_gate.yaml` 中的预注册硬阈值：
- **命中分支 A（Iso-Byte 投影近似胜出）**：
  - `A2`（CORE-ACL 秩-32，~82 KB）或 `A3`（Block-Cholesky $b=64$，~82.5 KB）在 CIFAR-100 难序上 **AIA ≥ `A0` + 1.5 pp**（且差值的 95% CI 下界 > 0），同时 `Si-Blurry` 残余遗忘较 `A0` 恶化 **≤ 2.0 pp**。
  - **动作**：进入 E2–E4 与 STM32F412ZG 物理部署，主投 **MLSys / SenSys / DATE**。
- **命中分支 B（Less Is More：`M=D` 直连精确 RLS 胜出）**：
  - 所有 ≤96 KB 投影臂（`A2`/`A3`/`A4`）较 `A0` 提升 **< 0.5 pp**（甚至不如 `A0`），且状态字节开销反而更高。
  - **动作**：启用论文标题候选 B（*"Less Is More Under 256KB SRAM"*），以反常识实证洞察 + 极简零近似 `M=D` 裸机系统主投 **MLSys / SenSys**（同样极具录用潜力，且 MCU 固件更精简、精度无近似损失！）。

### 第三步：看 `A0`/`A2`/`A3` vs `B0`（`O-FSCIL` INT8 原型）
- 确认引入二阶协方差求解相对一阶原型基线 `B0`（~25 KB）是否带来稳健精度优势（尤其在 `hard` 难序与 `Si-Blurry` 上）。若优势显著，即为本文相对 `O-FSCIL`（DATE 2024）的核心差异化证据。

### 第四步：看 `U0` 与 `B1`（裁决分支 C — 是否需要止损转轨 `HeteroCL`）
- 若最优冻结骨干解析臂在 CIFAR-100 上落后 `U0`（联合上界）超 **15.0 pp**，或在远域任务上落后 `B1`（`TTE-SparseCL`）超 **5.0 pp**：
  - **触发分支 C**：说明轻量冻结骨干本身表征天花板过低，立即止损并切换至 **切入点 2（`HeteroCL`：冻结主干 + FPU 免合并旁路微调）**，不浪费后续 STM32 固件开发时间。

---

## 5. 常见问题与排查手册（Troubleshooting）

| 报错 / 现象 | 原因 | 解决方法 |
| :--- | :--- | :--- |
| `CUDA error: no kernel image is available for execution on the device` | PyTorch CUDA 版本过旧，不支持 RTX 5070 Ti (`sm_120`) | 卸载旧 torch，重装 `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128` |
| `RuntimeError: Dataset not found. You can use download=True` | `base-session/dataset/` 下尚未放入对应压缩包且 yaml 中 `download: false` | 按第 2 节手动运行一次 `download=True` 下载命令，或把 `cifar-10-python.tar.gz` 放入 `base-session/dataset/` |
| CIFAR-100 下载极慢或连接超时 | 多伦多大学官网国内访问波动 | 手动从镜像站下载 `cifar-100-python.tar.gz` 放入 `base-session/dataset/`，再运行脚本会自动跳过下载直接解压 |
| Windows 下 DataLoader 卡死或报错 | 多进程 `num_workers > 0` 在 Windows spawn 模式下的兼容问题 | 本仓库默认已设为 `num_workers=0`（安全稳定）；如在 Linux 训练机上想进一步提速，可在 `continual_streams.py` 中调为 `4` |
| `FileNotFoundError: backbone_fp32.pt` | `--checkpoint` 路径拼写错误或未先运行 E1 | 用 `ls results/e1_pretrain_cifar100/*/` 查看确切时间戳路径后再传入 `--checkpoint` |
| 跑完 E0 想同步结果摘要回本机分析 | `results/` 默认被 `.gitignore` 忽略以防大文件污染仓库 | 只需把生成的 `e0_kill_gate_v21.csv` 和 `e0_summary_ci95.json`（仅几十 KB）直接拷回本机或贴给助手即可立刻做统计判读 |
