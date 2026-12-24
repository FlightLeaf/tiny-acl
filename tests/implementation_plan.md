# `tiny-acl` 破坏性压力测试实现计划与文件归属清单

## Goal Description

围绕 [破坏性压力测试方案.md](file:///d:/Desktop/L-model/tiny-acl/破坏性压力测试方案.md) 与 [CONTRACT.md](file:///d:/Desktop/L-model/CONTRACT.md)，在**不改动现有 TinyACL v3.0 论文主代码行为**的前提下，构建一套模块解耦、可按单文件拆解给双轨子代理并行实现的破坏性压力测试系统，用于刻画经典 ACL / RLS 在**强时间自相关数据流 × 低位宽/定点更新**组合下的数值崩塌相图与沉默退化区（`t_npsd` 与 `t_acc_drop` 之间的夹层），并为 Phase 3 归因消融（对称漂移 / 消去误差 / 量程饱和 / 局部秩亏）提供可复现证据。

```mermaid
flowchart LR
    subgraph A["Helium A 独占轨道（特征缓存与流构造）"]
        A1["continual_streams.py\n(确定性 CIFAR-10 eval 加载)"]
        A2["cache_features.py\n(MV2-Tiny 提取 Z -> /tmp)"]
        A3["autocorr_streams.py\n(iid / Markov / Dirichlet / Walk)"]
        A4["test_autocorr_streams.py"]
        A1 --> A2
        A2 -. "mv2_tiny_cifar10_seed{seed}.pt" .-> A3
    end

    subgraph C["共享只读契约 (CONTRACT.md)"]
        C1["缓存格式 .pt\nZ_train/Z_test [N,179]"]
        C2["排列契约 order\nint64 0..N-1 无重复"]
        C3["CSV 21 列表头\nresults_grid.csv"]
    end

    subgraph B["Helium B 独占轨道（定点 RLS、诊断、网格与出图）"]
        B1["quant_rls.py\n(T0-T4 量化 + naive/joseph/info_matrix)"]
        B2["diagnostics.py\n(全量 FP64 谱/误差/里程碑监控)"]
        B3["run_stress_grid.py\n(SeedRP + Oracle 缓存 + Phase 0-3)"]
        B4["plot_phase_diagram.py\n(相图双等高线 + 诊断曲线)"]
        B5["test_quant_rls_diagnostics.py"]
        B1 --> B3
        B2 --> B3
        B3 --> B4
    end

    A2 --> C1
    A3 --> C2
    C1 --> B3
    C2 --> B3
    B3 --> C3
    C3 --> B4
```

---

## User Review Required

> [!IMPORTANT]
> 本计划已汇总 `/grill-me` 全部 7 项对齐决策；**当前未修改任何工作区代码**。请审批以下核心边界后再启动实现：
> 1. **严格两轨零重叠归属**：严格遵守 [CONTRACT.md](file:///d:/Desktop/L-model/CONTRACT.md) §1 的 Helium A / Helium B 文件独占权；双方均**不修改**任何包 `__init__.py`（统一采用显式子模块导入，杜绝跨轨冲突）。
> 2. **特征提取与投影解耦**：`cache_features.py` 默认用现有 `seed=42` 的 `MobileNetV2-Tiny` 权重提取 **FP32 + L2-normalized** 特征 `Z [N, 179]`（开放 `--weight-bits 8` 与多 ckpt 扩展）；`run_stress_grid.py` 在线调用现有 [seed_rp.py](file:///d:/Desktop/L-model/tiny-acl/src/tinyacl/algorithms/seed_rp.py) 的 `SeedRP`（默认 `gaussian_dense + ReLU`，开放 `--proj-type rademacher_seed|none`），Phase 2 三种子复用 `seed42` 特征缓存、变动流顺序与投影种子。
> 3. **排列契约与可选叠加器分离**：`autocorr_streams.py` 的 4 个核心流构造器严格返回 `0..N-1` 无重复 `int64` 排列；轴 C 静止帧重复抖动（`m > 1`）与轴 D 特征空间渐进漂移作为独立可选后处理函数（默认关闭）。
> 4. **求解器全覆盖 + 21 列 CSV 严格兼容**：`quant_rls.py` 支持 `mode ∈ {naive, joseph, info_matrix}` 及 `b=1` / `b>=2` 分块；`R_0 = (1/gamma) I` 初始即过 `store_quant_fn`；Joseph 采用代数等价的 $O(b d^2)$ 双侧分解避免 `d=512` 跑满 50k 步超时；`results_grid.csv` 严格锁定 21 列表头，非默认舍入/溢出编码进 `precision_tier`（如 `q3_12_trunc_sat`）。
> 5. **三级硬验收门禁**：① 轨内单测全绿；② Phase 0 FP64 校准硬断言 `rel_err_R/W < 1e-10` 且 `delta_pi == 0.0`；③ Windows 本地 CPU 合成数据全链路烟雾测试 `< 30s` 生成合法 CSV + PNG。

---

## Module Boundaries & File Ownership Manifest

下表可直接作为两轨独立派单的**文件归属与写权限清单**。任一文件均仅归属单一轨道；未列入表中的仓库文件（含 [CONTRACT.md](file:///d:/Desktop/L-model/CONTRACT.md)、各 `__init__.py`、现有论文脚本与结果）均为**只读**。

| 序号 | 文件路径（相对 `tiny-acl/`） | 操作 | 独占归属 | 依赖模块（只读引入） | 核心职责与输出边界 |
| :-: | :--- | :-: | :-: | :--- | :--- |
| 1 | `src/tinyacl/data/continual_streams.py` | `[MODIFY]` | **Helium A** | 标准库 / `torchvision` | 仅增量添加确定性 CIFAR-10 eval 数据集加载器 `load_deterministic_cifar10`；保留既有 `ContinualStreamBuilder` / `make_train_loader` / `make_eval_loader` 零破坏兼容 |
| 2 | `src/tinyacl/data/autocorr_streams.py` | `[NEW]` | **Helium A** | `numpy`, `torch` | 4 类无重复完整排列流（`iid` / 轴 A / 轴 B / 轴 C）、统一工厂与排列校验器；另提供默认关闭的特征级静止帧抖动与渐进漂移叠加器 |
| 3 | `scripts/cache_features.py` | `[NEW]` | **Helium A** | `continual_streams`, `backbones`, `quant_sim`, `seed` | 唯一拥有 Colab L4 GPU 访问权的脚本：提取 `MobileNetV2-Tiny` CIFAR-10 特征并原子落盘至 `/tmp/tiny_acl_cache/mv2_tiny_cifar10_seed{seed}.pt`（含 `--synthetic` 本地测试模式） |
| 4 | `tests/test_autocorr_streams.py` | `[NEW]` | **Helium A** | `autocorr_streams`, `cache_features` | Helium A 轨独立验收单测：排列完整性、确定性、统计单调性、叠加器边界与缓存 schema 往返校验 |
| 5 | `src/tinyacl/algorithms/quant_rls.py` | `[NEW]` | **Helium B** | `torch` | T0–T4 精度阶梯解析、`quantize_qx_y`、`quantize_bfp_q15`、`sm_step_simulated`（禁设对称）、`woodbury_step_simulated`、$O(b d^2)$ Joseph、`info_matrix` 累加求解与 `solve_joint_ridge_fp64` |
| 6 | `src/tinyacl/utils/diagnostics.py` | `[NEW]` | **Helium B** | `numpy`, `torch` | 全量 `.double()` FP64 矩阵谱/误差诊断 `diagnose_r_matrix`、分类器指标与遗忘/范数比、4 里程碑追踪器 `MilestoneTracker`、轨迹 `.npz` 存取与 21 列 CSV 契约校验 |
| 7 | `scripts/run_stress_grid.py` | `[NEW]` | **Helium B** | `autocorr_streams`, `quant_rls`, `diagnostics`, `seed_rp`, `seed` | 加载 `.pt` 缓存 → `SeedRP` 在线投影 → FP64 Oracle 按 `(seed, d_proj, gamma, stream)` 缓存复用 → 调度 Phase 0/1/2/3/smoke → 增量写 `results_grid.csv` 与可选轨迹 `.npz` |
| 8 | `scripts/plot_phase_diagram.py` | `[NEW]` | **Helium B** | `matplotlib`, `numpy`, `csv`, `diagnostics` | 读取 `results_grid.csv` 与轨迹 `.npz`，输出 Phase 1 单轴曲线、Phase 2 二维崩塌相图（双等高线标注沉默退化区）、Phase 3 归因曲线与舍入/溢出对比图（PNG + PDF） |
| 9 | `tests/test_quant_rls_diagnostics.py` | `[NEW]` | **Helium B** | `quant_rls`, `diagnostics`, `run_stress_grid`, `plot_phase_diagram` | Helium B 轨独立验收单测：定点位级精度、非对称暴露、FP64 跨模式/跨批量等价性、诊断检出、21 列 CSV 契约与全链路合成烟雾测试 |

> [!NOTE]
> **写入目录资源边界（对齐 [CONTRACT.md](file:///d:/Desktop/L-model/CONTRACT.md) §1）**：
> - 中间产物（特征缓存 `.pt`、诊断轨迹 `.npz`）默认写入 `/tmp/tiny_acl_cache/`（Windows 本地可通过 `--cache-dir` 覆盖，避免硬编码 POSIX 路径导致 Windows 单测失败）。
> - 仅最终聚合产物（`results_grid.csv` 与 `*.png` / `*.pdf`）写入用户指定的 `--out-dir`（Colab 上指向 Google Drive 目标目录）。

---

## Proposed Changes

下文按轨道与**单文件粒度**给出完整接口规格、内部边界与关键语义约束，每个 `####` 小节均可直接拆分为独立实现工单。

---

### Track A — Helium A（数据流与特征缓存）

#### [MODIFY] [continual_streams.py](file:///d:/Desktop/L-model/tiny-acl/src/tinyacl/data/continual_streams.py)

**改动边界**：仅在文件末尾追加 1 个无副作用辅助函数，不改动现有 `ContinualStreamBuilder`、`resolve_num_workers`、`make_train_loader`、`make_eval_loader` 的签名与行为。

- **新增函数签名**：
  ```python
  def load_deterministic_cifar10(
      data_root: str | Path = "./base-session/dataset",
      download: bool = False,
  ) -> Tuple[Dataset, Dataset]:
      """Load CIFAR-10 train/test with deterministic eval transforms (ToTensor + Normalize, no random aug)."""
  ```
- **实现要求**：
  - 使用与 `ContinualStreamBuilder._load_datasets` 完全一致的标准化参数 `mean=(0.4914, 0.4822, 0.4465)`, `std=(0.2470, 0.2435, 0.2616)`，但训练集与测试集**均不加** `RandomCrop` / `RandomHorizontalFlip`，保证冻结主干提取的 `Z_train` 严格确定性可复现。
  - 与 `make_eval_loader(ds, batch_size=512, num_workers=num_workers)` 配合使用，确保在 Colab L4 上自动启用多 worker 且不出现训练期数据增强抖动。

---

#### [NEW] `tiny-acl/src/tinyacl/data/autocorr_streams.py`

**模块职责**：提供 4 类严格遵守 [CONTRACT.md](file:///d:/Desktop/L-model/CONTRACT.md) §3 完整排列契约的流构造器、统一分发工厂、排列校验函数，以及 2 个默认关闭的特征级压力叠加器。

- **核心排列接口（强制满足 `order.shape == (N,)`, `order.dtype == np.int64`, `np.array_equal(np.sort(order), np.arange(N))`）**：
  ```python
  def validate_permutation(order: np.ndarray, n_expected: int) -> None:
      """Raise ValueError if `order` is not a duplicate-free int64 permutation of 0..n_expected-1."""

  def build_iid_stream(targets: np.ndarray, seed: int = 42) -> np.ndarray:
      """Baseline uniform random permutation of 0..N-1."""

  def build_markov_burst_stream(
      targets: np.ndarray,
      p_stay: float = 0.95,
      seed: int = 42,
  ) -> np.ndarray:
      """Axis A: Markov sticky-class stream. p_stay in [0.0, 1.0)."""

  def build_dirichlet_temporal_stream(
      targets: np.ndarray,
      num_chunks: int = 50,
      alpha: float = 0.1,
      seed: int = 42,
  ) -> np.ndarray:
      """Axis B: Chunked Dirichlet class-skew stream without replacement (alpha > 0)."""

  @torch.no_grad()
  def build_feature_walk_stream(
      features: torch.Tensor,
      targets: np.ndarray,
      p_stay_class: float = 0.95,
      seed: int = 42,
      device: Optional[torch.device] = None,
  ) -> np.ndarray:
      """Axis C: Intra-class greedy cosine nearest-neighbor walk + inter-class Markov switching."""

  def build_stream_order(
      stream_type: Literal["iid", "markov_burst", "dirichlet_temporal", "feature_walk"],
      targets: np.ndarray,
      stream_param: float = 0.0,
      seed: int = 42,
      features: Optional[torch.Tensor] = None,
      num_chunks: int = 50,
      device: Optional[torch.device] = None,
  ) -> np.ndarray:
      """Unified factory dispatching to the 4 builders and calling `validate_permutation` before return."""
  ```
- **关键实现细节与边界检查**：
  - `targets` 统一转为一维 `np.asarray(targets, dtype=np.int64)`；若 `len(targets) == 0` 抛 `ValueError`。
  - `build_markov_burst_stream`：校验 `0.0 <= p_stay <= 1.0`；剩余类别切换权重按剩余池大小归一化，确保尾部绝不丢样本。
  - `build_dirichlet_temporal_stream`：校验 `num_chunks >= 1`、`alpha > 0`；当 `alpha` 极小（如 `0.01`）导致 `rng.dirichlet` 数值下溢全 `0` 时，兜底为在可用类别上均匀分配（或 one-hot 随机单类）防止 `NaN`。
  - `build_feature_walk_stream`：接收 `features: torch.Tensor [N, d0]`，在 `device`（默认 `features.device`）上做 `F.normalize(features.float(), dim=1)` 并按类计算 `zc @ zc.T` 贪心游走；类内余弦相似矩阵按类释放避免峰值显存累加；`masked_fill` 掩码值用 `-float("inf")`（而非 `-1e9`）更稳健，并在最后一步跳过 `argmax` 避免多余计算。
- **可选特征级后处理叠加器（默认关闭，不污染 `order` 契约）**：
  ```python
  @torch.no_grad()
  def apply_static_frame_jitter(
      H: torch.Tensor,
      y: torch.Tensor,
      order: np.ndarray,
      repeat_m: int = 1,
      noise_std: float = 0.01,
      seed: int = 42,
  ) -> Tuple[torch.Tensor, torch.Tensor]:
      """Axis C optional overlay: order samples then repeat each frame `repeat_m` times with tiny Gaussian jitter.
      When repeat_m == 1, returns (H[order], y[order]) with zero extra allocation/noise.
      """

  @torch.no_grad()
  def apply_feature_domain_drift(
      H: torch.Tensor,
      drift_strength: float = 0.0,
      noise_max: float = 0.0,
      seed: int = 42,
  ) -> torch.Tensor:
      """Axis D optional overlay: linear ramp feature-space shift + Gaussian noise over stream index t.
      When drift_strength == 0.0 and noise_max == 0.0, returns H unchanged.
      """
  ```

---

#### [NEW] `tiny-acl/scripts/cache_features.py`

**模块职责**：Helium A 独占特征提取脚本，一次性将冻结 `MobileNetV2-Tiny` 的 CIFAR-10 特征缓存到高速本地盘（Colab 默认 `/tmp/tiny_acl_cache/`），使后续网格扫描彻底脱离图像 IO 与 CNN 前向计算。

- **CLI 接口**：
  ```text
  python scripts/cache_features.py \
      --ckpt <default: results/e1_pretrain_cifar10/20261215_123559_mobilenetv2_tiny_cifar10_b0/backbone_fp32.pt> \
      --data-root <default: base-session/dataset> \
      --cache-dir <default: /tmp/tiny_acl_cache> \
      --seed 42 \
      --weight-bits 32 \          # 32=FP32 默认；8=INT8 PTQ 复用 QuantizedFeatureExtractor
      --act-bits 32 \             # 仅 weight-bits < 32 时默认置 8，可显式覆盖
      --no-l2-normalize \         # 默认开启 L2 归一化（l2_normalize=True）
      --batch-size 512 \
      --num-workers <auto> \
      --device auto \
      --download \                # Colab 上 CIFAR-10 缺失时自动下载
      --overwrite \               # 若缓存文件已存在，默认跳过复用；加此项强制重算
      --synthetic \               # 本地快速烟雾模式：用 SyntheticContinualDataset (N_tr=800, N_te=300) 无需权重/CIFAR
  ```
- **输出缓存格式（严格符合 [CONTRACT.md](file:///d:/Desktop/L-model/CONTRACT.md) §2）**：
  - 路径：`{cache_dir}/mv2_tiny_cifar10_seed{seed}.pt`（若 `--synthetic` 且未自定义 `--out-path`，输出到 `{cache_dir}/mv2_tiny_synthetic_seed{seed}.pt`）。
  - 内容字典：
    ```python
    {
        "Z_train": Tensor[N_train, d0],   # float32, CPU contiguous (CIFAR-10: [50000, 179])
        "y_train": Tensor[N_train],       # int64, CPU, range 0..9
        "Z_test":  Tensor[N_test, d0],    # float32, CPU contiguous (CIFAR-10: [10000, 179])
        "y_test":  Tensor[N_test],        # int64, CPU, range 0..9
        "num_classes": 10,                # int
        "seed": int(seed),                # int
        # 非破坏性附加元信息（不影响任何只读契约 6 键的消费端）
        "meta": {
            "backbone": "mobilenetv2_tiny",
            "width_mult": 0.35,
            "d0": int(d0),
            "weight_bits": int(weight_bits),
            "act_bits": int(act_bits),
            "l2_normalized": bool(l2_normalize),
            "ckpt_path": str(ckpt_path),
        },
    }
    ```
- **工程健壮性要求**：
  - 严格关闭 TF32（`allow_tf32 = False`），`backbone.eval()` + `torch.no_grad()`。
  - 先写临时文件 `{target}.tmp`，保存完成后 `os.replace` 原子重命名，防止 Colab 断连留下损坏 `.pt`。
  - 落盘前断言 `torch.isfinite(Z_train).all()`、`torch.isfinite(Z_test).all()`、`Z_train.dtype == torch.float32`、`y_train.dtype == torch.int64`。

---

#### [NEW] `tiny-acl/tests/test_autocorr_streams.py`

**模块职责**：Helium A 轨道自包含验收测试（零 GPU、零 CIFAR 下载依赖，全 CPU 运行 `< 5s`）。

- **测试清单**：
  1. `test_all_streams_strict_permutation`：对 `iid` / `markov_burst` / `dirichlet_temporal` / `feature_walk`（含极端边界 `p_stay=0.995`、`alpha=0.01`、`N` 不能被 `num_chunks` 整除）断言无重复、无缺失、`int64`、`len == N`。
  2. `test_stream_seed_determinism`：同 seed 输出 `np.array_equal` 完全一致，不同 seed 输出不同。
  3. `test_markov_empirical_burst_monotonicity`：验证 `p_stay ∈ {0.10, 0.80, 0.95, 0.99}` 的实测平均连拍长度严格递增且接近理论值 $1/(1 - p_{\text{stay}})$。
  4. `test_dirichlet_chunk_entropy_monotonicity`：验证 `alpha ∈ {10.0, 1.0, 0.1, 0.01}` 的块内类别香农熵均值随 `alpha` 减小严格下降。
  5. `test_feature_walk_lag1_cosine_similarity`：在合成聚类特征上，验证 `feature_walk` 相邻样本余弦相似度 $\mathbb{E}[\cos(z_t, z_{t+1})]$ 显著高于 `iid` 与纯 `markov_burst`。
  6. `test_optional_overlays_contract`：`repeat_m=1` 零改动；`repeat_m=4` 长度为 `4N` 且邻帧高度相关；`drift_strength=0, noise_max=0` 零改动；开启漂移时尾部特征相对首部偏移单调增大。
  7. `test_cache_features_synthetic_roundtrip`：调用 `cache_features.py --synthetic --cache-dir <tmp_path>`，校验产出 `.pt` 完全满足 [CONTRACT.md](file:///d:/Desktop/L-model/CONTRACT.md) §2 六大必填字段、shape、dtype 与有限性。

---

### Track B — Helium B（低位宽定点 RLS、诊断、网格调度与绘图）

#### [NEW] `tiny-acl/src/tinyacl/algorithms/quant_rls.py`

**模块职责**：实现五档精度阶梯（T0–T4 + 块浮点 BFP-Q15 + 舍入/溢出消融）、严格不预设对称的秩-1 Sherman-Morrison 与分块 Woodbury 仿真、$O(b d^2)$ 双侧分解 Joseph 稳定更新、信息矩阵 `C_t` 累加求解以及 FP64 Joint Ridge 真值求解器。

- **精度规格与量化器接口**：
  ```python
  @dataclass(frozen=True)
  class PrecisionSpec:
      tier_name: str               # 写入 results_grid.csv 的标准字符串，如 "q3_12" 或 "q3_12_trunc_sat"
      storage_kind: Literal["fp64", "fp32", "fp16", "bf16", "qx_y", "bfp_q15"]
      compute_dtype: torch.dtype   # torch.float64 | torch.float32 | torch.float16 | torch.bfloat16
      total_bits: int = 16         # 仅 qx_y 使用 (16 或 32)
      frac_bits: int = 12          # 仅 qx_y 使用 (8, 12, 14, 15)
      rounding: Literal["rne", "trunc", "floor"] = "rne"
      overflow: Literal["sat", "wrap"] = "sat"

  def parse_precision_tier(tier: str) -> PrecisionSpec:
      """Parse canonical tier names:
      - T0: 'fp64'
      - T1: 'fp32'
      - T2: 'fp16_fp32acc', 'bf16_fp32acc'
      - T3: 'fp16', 'bf16'
      - T4 static: 'q7_8', 'q3_12', 'q1_14', 'q0_15', 'q16_15' (all accumulate in FP64 then quantize back)
      - T4 dynamic: 'bfp_q15' (power-of-two shared exponent per matrix + Q15 mantissa)
      - Ablation suffixes on T4: '<base>_{rne|trunc|floor}_{sat|wrap}', e.g. 'q3_12_trunc_sat', 'q3_12_rne_wrap'.
      """

  def quantize_qx_y(
      x: torch.Tensor,
      total_bits: int = 16,
      frac_bits: int = 12,
      rounding: str = "rne",
      overflow: str = "sat",
  ) -> torch.Tensor: ...

  def quantize_bfp_q15(
      x: torch.Tensor,
      rounding: str = "rne",
      overflow: str = "sat",
  ) -> torch.Tensor:
      """Block floating-point Q15: shared exponent e = ceil(log2(max(|x|))), scale = 2^e,
      quantize x/scale in Q0.15 (16-bit, 15 frac bits) and multiply back by scale.
      Handles all-zero tensor safely without log2(0) -> -inf.
      """

  def make_store_quant_fn(spec: PrecisionSpec) -> Callable[[torch.Tensor], torch.Tensor]: ...
  ```
- **核心步进算子（严格对齐 [CONTRACT.md](file:///d:/Desktop/L-model/CONTRACT.md) §4）**：
  ```python
  @torch.no_grad()
  def sm_step_simulated(
      R: torch.Tensor,              # [d, d]
      W: torch.Tensor,              # [d, C]
      h: torch.Tensor,              # [d]
      y: torch.Tensor,              # [C] one-hot
      store_quant_fn: Callable[[torch.Tensor], torch.Tensor],
      compute_dtype: torch.dtype = torch.float32,
      symmetrize: bool = False,
      mode: Literal["naive", "joseph"] = "naive",
  ) -> Tuple[torch.Tensor, torch.Tensor, float]:
      """Rank-1 Sherman-Morrison / Joseph update.
      CRITICAL: Explicitly computes BOTH `u = R_c @ h_c` and `v = h_c @ R_c` (never assumes R == R.T).
      Joseph uses O(d^2) algebraically exact two-sided form:
        T1 = R_c - outer(k, v)
        T2 = T1 - outer(T1 @ h_c, k)
        R_new = T2 + outer(k, k)
      Returns (store_quant_fn(R_new), store_quant_fn(W_new), denom_val).
      """

  @torch.no_grad()
  def woodbury_step_simulated(
      R: torch.Tensor,              # [d, d]
      W: torch.Tensor,              # [d, C]
      H: torch.Tensor,              # [b, d]
      Y: torch.Tensor,              # [b, C] one-hot
      store_quant_fn: Callable[[torch.Tensor], torch.Tensor],
      compute_dtype: torch.dtype = torch.float32,
      symmetrize: bool = False,
      mode: Literal["naive", "joseph"] = "naive",
  ) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
      """Batched Woodbury (b >= 1) update.
      - When b == 1: delegates directly to `sm_step_simulated`, returning woodbury_cond2 = 1.0.
      - When b >= 2:
          U = R_c @ H_c.T, V = H_c @ R_c, S = I_b + H_c @ U
          Computes FP64 diagnostics on S: `woodbury_cond2 = cond_2(S_fp64)`, `denom_min = min_eig(0.5*(S+S.T))`.
          Solves `S @ K.T = U.T` (in `compute_dtype`; for fp16/bf16 where PyTorch lacks native linalg.solve,
          casts S/U to fp32 for solve and immediately casts K back to `compute_dtype` to preserve low-bit K).
          mode == 'naive':  R_new = R_c - K @ V
          mode == 'joseph': T1 = R_c - K @ V; T2 = T1 - (T1 @ H_c.T) @ K.T; R_new = T2 + K @ K.T
      Returns (R_q, W_q, denom_min, woodbury_cond2).
      """
  ```
- **统一状态机与信息矩阵对照（支持 Phase 3 `mode="info_matrix"`）**：
  ```python
  class StreamingRLSEngine:
      """Unified streaming RLS wrapper across mode in {'naive', 'joseph', 'info_matrix'}.
      - On init:
          * For 'naive'/'joseph': R = store_quant_fn((1.0 / gamma) * I_d), W = store_quant_fn(zeros(d, C)).
            (Quantizing R_0 at step 0 faithfully exposes static Q0.15/Q1.14 range saturation!)
          * For 'info_matrix': C = store_quant_fn(gamma * I_d), G = store_quant_fn(zeros(d, C)).
      - `step_batch(H_b, Y_b) -> Tuple[float, float]`: advances state, returns (denom_min, woodbury_cond2).
      - `snapshot_R_W() -> Tuple[Tensor, Tensor]`:
          * For 'naive'/'joseph': returns (self.R, self.W).
          * For 'info_matrix': solves C W = G and C R_eff = I_d in compute_dtype (with safe NaN/singular guard),
            so `diagnose_r_matrix` evaluates all 3 modes on a 100% identical metric basis.
      """

  @torch.no_grad()
  def solve_joint_ridge_fp64(
      H: torch.Tensor,
      Y: torch.Tensor,
      gamma: float,
  ) -> Tuple[torch.Tensor, torch.Tensor]:
      """Exact FP64 oracle: C = gamma*I + H^T H, returns (R_oracle = C^{-1}, W_oracle = C^{-1} H^T Y)."""
  ```
- **数值细节防护**：
  - `denom == 0` 或非有限值时安全拦截（不抛出未捕获异常中断整个网格扫描），标记状态为非有限，由 `diagnostics.py` 记为 `finite_ok = 0` 与 `t_collapse`。
  - `T4` 定点档位内部统一按 `compute_dtype = torch.float64`（等效 `int64` 精确乘累加器）计算中间量后再经 `store_quant_fn` 写回，与方案 §2 表格 T4 严格对齐。

---

#### [NEW] `tiny-acl/src/tinyacl/utils/diagnostics.py`

**模块职责**：全量 FP64 矩阵/分类器诊断、4 个故障里程碑步追踪、过程轨迹 `.npz` 持久化与 21 列 `results_grid.csv` 契约校验。

- **单位约定（与现有 `tiny-acl` 仓库保持 100% 一致）**：
  - 所有准确率（`acc`, `acc_oracle`, `worst_class_acc`, `forgetting_fm`）与阶段不变性缺口 `delta_pi = |acc - acc_oracle|` 均采用**百分制 `[0.0, 100.0]`**，对应里程碑阈值：`t_acc_drop` 为 `delta_pi > 3.0`，`t_collapse` 为 `acc < 15.0`（或非有限 / `denom_min <= 0`）。
  - 未触发的故障里程碑步统一记为 `-1`（整数），便于相图脚本直接区分“未崩塌”与“第 `t` 步崩塌”。
- **核心接口**：
  ```python
  CSV_COLUMNS: Tuple[str, ...] = (
      "run_id", "seed", "d_proj", "gamma", "stream_type", "stream_param",
      "batch_size", "precision_tier", "mode", "symmetrize",
      "final_acc", "delta_pi", "max_cond2", "min_lam", "max_sym_err", "min_denom",
      "t_asym", "t_npsd", "t_acc_drop", "t_collapse", "finite_ok",
  )

  @torch.no_grad()
  def fast_step_metrics(R: torch.Tensor) -> Tuple[bool, float, float]:
      """Cheap per-step check in FP64: returns (is_finite, sym_err, min_diag)."""

  @torch.no_grad()
  def diagnose_r_matrix(
      R: torch.Tensor,
      R_oracle_fp64: torch.Tensor,
      W: torch.Tensor,
      W_oracle_fp64: torch.Tensor,
      denom_min_window: float,
      woodbury_cond2_window: float = 1.0,
  ) -> Dict[str, float | int | bool]:
      """All norms, eigvalsh, svdvals, cholesky_ex strictly promoted to `.double()` (FP64) first.
      Returns: finite, sym_err, min_diag, lam_min, lam_max, n_neg_eig, cond_2, erank,
               chol_ok, denom_min, woodbury_cond2, rel_err_R, rel_err_W.
      """

  @torch.no_grad()
  def evaluate_classifier_metrics(
      W: torch.Tensor,
      W_oracle_fp64: torch.Tensor,
      H_test_fp64: torch.Tensor,
      y_test: torch.Tensor,
      num_classes: int,
      best_per_class_acc: np.ndarray,
      recent_classes: Optional[Sequence[int]] = None,
  ) -> Dict[str, float]:
      """Evaluate in FP64: returns acc, acc_oracle, delta_pi, worst_class_acc,
      logits_cos, forgetting_fm, norm_ratio (updates best_per_class_acc in place).
      """

  class MilestoneTracker:
      """Tracks worst-case summary stats + 4 first-crossing sample steps:
      - t_asym:     sym_err > 1e-3 (checked every step)
      - t_npsd:     lam_min <= 0 or chol_ok == 0 or min_diag <= 0
      - t_acc_drop: delta_pi > 3.0
      - t_collapse: acc < 15.0 or not finite or denom_min <= 0
      """
      def update_step(self, sample_t: int, is_finite: bool, sym_err: float, min_diag: float, denom_min: float) -> None: ...
      def update_checkpoint(self, sample_t: int, mat_diag: Dict[str, object], cls_diag: Dict[str, float]) -> None: ...
      def to_summary_dict(self, meta: Dict[str, object]) -> Dict[str, object]: ...

  def validate_csv_row(row: Dict[str, object]) -> Dict[str, object]:
      """Verify keys match CSV_COLUMNS exactly (no missing or extra columns)."""

  def save_trajectory_npz(path: Path, records: List[Dict[str, object]]) -> None: ...
  def load_trajectory_npz(path: Path) -> Dict[str, np.ndarray]: ...
  ```

---

#### [NEW] `tiny-acl/scripts/run_stress_grid.py`

**模块职责**：读取 Helium A 产出的 `.pt` 特征缓存，在线做 `SeedRP` 投影，按 Phase 0–3 调度压力测试矩阵，复用 FP64 Oracle 轨迹，输出 `results_grid.csv` 与可选轨迹 `.npz`。

- **CLI 接口**：
  ```text
  python scripts/run_stress_grid.py \
      --phase {0,1,2,3,all,smoke} \
      --cache-path /tmp/tiny_acl_cache/mv2_tiny_cifar10_seed42.pt \
      --out-csv /tmp/tiny_acl_cache/results_grid.csv \
      --traj-dir /tmp/tiny_acl_cache/trajectories \
      --proj-type gaussian_dense \        # {gaussian_dense, rademacher_seed, none}
      --d-proj 128 256 512 \
      --gammas 0.01 0.1 1.0 10.0 \
      --seeds 42 101 202 \
      --diag-every 500 \
      --save-traj auto \                  # auto: Phase 1/3/smoke 开, Phase 2 关; always | never
      --device cpu \                      # 默认 cpu (b=1 确定性最高且快); 可选 cuda
      --resume                            # 读取已有 out-csv，跳过已完成 run_id
  ```
- **内置 4 阶段实验矩阵（精确对应 [破坏性压力测试方案.md](file:///d:/Desktop/L-model/tiny-acl/破坏性压力测试方案.md) §4）**：
  - **Phase 0（校准期 + 硬断言门禁）**：
    - `d_proj ∈ {128, 256, 512}`, `gamma ∈ {0.01, 0.1, 1.0, 10.0}`, `stream_type="iid"`, `batch_size ∈ {1, 32}`, `precision_tier ∈ {fp64, fp32}`, `seed=42`。
    - **硬断言**：所有 `fp64` 运行在 `t=N` 必须满足 `rel_err_R < 1e-10`、`rel_err_W < 1e-10`、`delta_pi == 0.0`；不满足直接抛 `AssertionError` 终止，同时打印每个 `d_proj` 下 FP32 精度最优的推荐 `gamma*`。
  - **Phase 1（单轴破壁）**：
    - 锁定推荐 `(d_proj=256, gamma=gamma*)`（可由 CLI 覆盖）：
      - **1A（纯自相关轴，固定 `fp32`）**：`iid` + 轴 A `p_stay ∈ {0.10, 0.80, 0.95, 0.99, 0.995}` + 轴 B `alpha ∈ {10, 1, 0.1, 0.01}` + 轴 C `feature_walk (p_stay_class=0.95)` × `batch_size ∈ {1, 8, 32, 128}`。
      - **1B（纯精度轴，固定 `iid`, `b=1`）**：`fp32`, `fp16_fp32acc`, `bf16_fp32acc`, `fp16`, `bf16`, `q16_15`, `q7_8`, `q3_12`, `q1_14`, `q0_15`, `bfp_q15`。
  - **Phase 2（核心 2D 崩塌相图）**：
    - 横轴：自相关强度（轴 A `p_stay ∈ {0.10, 0.80, 0.95, 0.99, 0.995}`；另可选轴 B `alpha ∈ {10, 1, 0.1, 0.01}` 与轴 C `feature_walk`）。
    - 纵轴：精度阶梯 `fp32`, `fp16_fp32acc`, `bf16_fp32acc`, `fp16`, `bf16`, `q7_8`, `q3_12`, `q1_14`, `bfp_q15`。
    - `seeds = [42, 101, 202]`（每格 3 种子），`batch_size ∈ {1, 32}`（默认先跑 `b=1`，CLI 可叠加 `b=32`）。
  - **Phase 3（归因消融）**：
    - 对指定拐点（默认选 `markov_burst p_stay=0.99` 与 `feature_walk 0.95` × 典型崩溃档位如 `bf16`、`q3_12`、`q1_14`、`bfp_q15`，支持 `--p3-targets` 覆盖）：
      - 求解器 4 联对照：`naive (sym=False)` vs `naive (sym=True)` vs `joseph (sym=False)` vs `info_matrix (sym=False)`；
      - 舍入/溢出消融：`q3_12` (`rne_sat`) vs `q3_12_trunc_sat` vs `q3_12_rne_wrap` vs `bfp_q15`（隔离量程溢出 vs 尾数舍入消去）。
  - **Smoke 模式（`--phase smoke`）**：
    - 专为本地无 GPU 验收设计：`d_proj=64`, `gamma=1.0`, `seed=42`, `diag_every=100`，覆盖 `fp64` 校准断言 + 2 个自相关强度 × 3 个精度档 + 4 种模式，在合成特征上 `< 10s` 完成并产出完整 CSV + 轨迹。
- **关键性能优化（Oracle 共享缓存）**：
  - 同一 `(seed, d_proj, gamma, stream_type, stream_param)` 下，FP64 Joint Ridge 在每个诊断检查点 `t` 的 `(R_oracle_fp64, W_oracle_fp64, acc_oracle_t)` 与精度档、求解模式、批大小无关。
  - `run_stress_grid.py` 按该 5 元组分组执行：先用增量 FP64 Gram 累加（`C += H_chunk.T @ H_chunk; G += H_chunk.T @ Y_chunk`）一次算出全部检查点的真值并缓存于内存（`d=256` 100 个检查点仅约 50 MB RAM，耗时 `< 0.1s`），随后复用到该组全部精度档与模式，避免重复求逆。
  - 严格原子追加/刷新写入 `results_grid.csv`，每跑完一条 run 即落盘，支持 `--resume` 断点续跑。

---

#### [NEW] `tiny-acl/scripts/plot_phase_diagram.py`

**模块职责**：读取 `results_grid.csv` 与可选轨迹 `.npz`，生成可直接放进论文 Motivation 节的矢量 PDF + 高清 PNG 图表。

- **CLI 接口**：
  ```text
  python scripts/plot_phase_diagram.py \
      --csv <path/to/results_grid.csv> \
      --traj-dir <optional: /tmp/tiny_acl_cache/trajectories> \
      --out-dir <path/to/figures_out> \
      --dpi 300
  ```
- **交付图表清单（按可用数据自动生成，缺失某 Phase 数据时优雅跳过并打印提示）**：
  1. `fig_phase2_collapse_phase_<stream_type>.{png,pdf}`：
     - 左右双子图热力图：左图着色多 seed 均值 `delta_pi`（pp），右图着色 `t_npsd`（归一化流进度或样本步，未崩塌标注为 `∞`）。
     - **核心双等高线**：叠加两条显式分界等高线——**线 1（正定性丧失边界 `t_npsd != -1`）** 与 **线 2（精度跌破 3% 边界 `delta_pi > 3.0`）**，用斜线阴影高亮二者之间的**沉默退化区（Silent Degradation Zone）**。
  2. `fig_phase1_single_axis.{png,pdf}`：
     - 左图：FP32 下各流轴随自相关强度/批大小变化的 `max_cond2` 与 `delta_pi`；右图：IID 下精度阶梯（T1→T4）的 `final_acc` 与 `t_npsd` 跳水阶梯。
  3. `fig_phase3_ablation_trajectories.{png,pdf}`（依赖 `traj-dir`）：
     - 2×3 多指标时间序列诊断曲线（横轴样本步 `t`，纵轴分别为 `lam_min`（标零线）、`log10(cond_2)`、`log10(sym_err)`、`delta_pi`（标 3% 预警线）、`erank`、`worst_class_acc`），同图对比 `naive` / `symmetrize` / `joseph` / `info_matrix`，并打竖线标注 `t_asym`、`t_npsd`、`t_acc_drop`、`t_collapse`。
  4. `fig_phase3_rounding_overflow.{png,pdf}`：
     - 分组柱状/哑铃图对比 `q3_12 (rne+sat)`、`q3_12_trunc_sat`、`q3_12_rne_wrap` 与 `bfp_q15` 的 `final_acc` 与 `t_npsd / t_collapse`，直观区分量程饱和与尾数舍入消去。
- **实现要求**：强制使用无头后端 `matplotlib.use("Agg")`，兼容 Colab/Linux/Windows 无显示环境。

---

#### [NEW] `tiny-acl/tests/test_quant_rls_diagnostics.py`

**模块职责**：Helium B 轨道自包含验收测试（零 GPU、零 CIFAR 下载依赖，全 CPU 运行 `< 15s`）。

- **测试清单**：
  1. `test_quantize_qx_y_exact_modes`：手工数值真值校验 `rne` vs `trunc` vs `floor`、以及 `sat`（饱和钳位）vs `wrap`（2 补码回绕符号翻转）；验证 `q0_15` 在输入 `10.0` 时立即饱和到 `1 - 2^-15`。
  2. `test_quantize_bfp_q15_dynamic_range`：验证对 `10.0 * I` 等超 `[-1,1]` 矩阵不会饱和，且对全零张量不产出 `NaN`/`Inf`。
  3. `test_parse_precision_tier_roundtrip`：遍历 T0–T4 全部规范字符串及 `trunc`/`wrap` 后缀，验证 `compute_dtype` 与量化函数映射正确。
  4. `test_sm_step_explicit_asymmetry`：构造显式非对称矩阵 `R != R.T`，验证 `sm_step_simulated` 的 `u = R @ h` 与 `v = h @ R` 不相等，且 `R_new` 忠实保留非对称结构（`symmetrize=False`）并在 `symmetrize=True` 时归零 `sym_err`。
  5. `test_fp64_equivalence_across_modes_and_batches`：随机特征流（`N=200, d=32, C=5`）下，验证：
     - `naive (b=1)` vs `Joint Ridge FP64`：`rel_err_R < 1e-11`, `rel_err_W < 1e-11`；
     - `naive (b=8)` vs `naive (b=1)`：`rel_err_R < 1e-11`, `rel_err_W < 1e-11`；
     - 因子化 $O(b d^2)$ `joseph (b=1 & b=8)` vs 显式稠密 `M @ R @ M.T + K @ K.T`：`max_abs_diff < 1e-12` 且与 `Joint Ridge FP64` 差 `< 1e-11`；
     - `info_matrix (b=1 & b=8)` vs `Joint Ridge FP64`：`rel_err_R < 1e-11`, `rel_err_W < 1e-11`。
  6. `test_diagnostics_fp64_promotion_and_milestones`：验证 `diagnose_r_matrix` 接收 `float16`/`bfloat16` 张量时自动升至 FP64 计算、能准确检出负特征值（`chol_ok == 0`, `lam_min < 0`）、非对称（`sym_err > 1e-3`）与 `NaN/Inf`（`finite == False`）；验证 `MilestoneTracker` 准确记录 4 个首次越界步。
  7. `test_csv_schema_and_end_to_end_smoke_with_plot`：在临时目录生成合成特征缓存 → 运行 `run_stress_grid.py --phase smoke` → 校验 `results_grid.csv` 表头与 [CONTRACT.md](file:///d:/Desktop/L-model/CONTRACT.md) §5 的 21 列逐字一致、无 `NaN` 坏行 → 运行 `plot_phase_diagram.py` → 断言产出非空 PNG/PDF 文件。

---

## Verification Plan（三级硬验收标准）

### Gate 1 — 分轨单元测试（零 GPU、本地 Windows CPU 可直接跑通）

```powershell
# Helium A 独立验收（预期 < 5s，全部 PASS）
python -m unittest discover -s tiny-acl/tests -p "test_autocorr_streams.py" -v

# Helium B 独立验收（预期 < 15s，全部 PASS）
python -m unittest discover -s tiny-acl/tests -p "test_quant_rls_diagnostics.py" -v

# 既有仓库无回归验收（确保不破坏 TinyACL v3 现有模块）
python tiny-acl/scripts/run_smoke_test.py
```

### Gate 2 — 本地 CPU 全链路合成烟雾测试（硬门槛：总耗时 `< 30s`）

```powershell
python tiny-acl/scripts/cache_features.py --synthetic --cache-dir tiny-acl/.tmp_smoke_cache --seed 42
python tiny-acl/scripts/run_stress_grid.py --phase smoke `
    --cache-path tiny-acl/.tmp_smoke_cache/mv2_tiny_synthetic_seed42.pt `
    --out-csv tiny-acl/.tmp_smoke_cache/results_grid.csv `
    --traj-dir tiny-acl/.tmp_smoke_cache/trajectories `
    --device cpu
python tiny-acl/scripts/plot_phase_diagram.py `
    --csv tiny-acl/.tmp_smoke_cache/results_grid.csv `
    --traj-dir tiny-acl/.tmp_smoke_cache/trajectories `
    --out-dir tiny-acl/.tmp_smoke_cache/figures
```
**通过判据**：
1. 退出码全为 `0`，无未捕获异常；
2. `results_grid.csv` 首行与 [CONTRACT.md](file:///d:/Desktop/L-model/CONTRACT.md) §5 的 21 列**完全逐字匹配**；
3. `smoke` 内的 FP64 校准行满足 `delta_pi == 0.0`、`finite_ok == 1`、`t_npsd == -1`；
4. `figures/` 下成功生成可读 PNG 与 PDF，随后清理临时目录 `tiny-acl/.tmp_smoke_cache`。

### Gate 3 — 真实 CIFAR-10 MV2-Tiny 特征缓存与 Phase 0 数值校准（本地或 Colab L4）

```bash
# Step 1 (Helium A, Colab L4 或本机现有 seed-42 权重)
python tiny-acl/scripts/cache_features.py \
    --ckpt tiny-acl/results/e1_pretrain_cifar10/20261215_123559_mobilenetv2_tiny_cifar10_b0/backbone_fp32.pt \
    --data-root tiny-acl/base-session/dataset \
    --cache-dir /tmp/tiny_acl_cache \
    --seed 42

# Step 2 (Helium B, Phase 0 校准硬门禁)
python tiny-acl/scripts/run_stress_grid.py \
    --phase 0 \
    --cache-path /tmp/tiny_acl_cache/mv2_tiny_cifar10_seed42.pt \
    --out-csv /tmp/tiny_acl_cache/results_phase0.csv \
    --device cpu
```
**通过判据**：
1. `/tmp/tiny_acl_cache/mv2_tiny_cifar10_seed42.pt` 满足 `Z_train.shape == (50000, 179)`、`Z_test.shape == (10000, 179)`、全有限且 L2 范数均在 `1.0 ± 1e-5` 内；
2. `Phase 0` 对所有 `d_proj ∈ {128, 256, 512}` 与 `gamma ∈ {0.01, 0.1, 1.0, 10.0}` 自动通过硬断言：`rel_err_R < 1e-10`、`rel_err_W < 1e-10`、`delta_pi == 0.0`；
3. 随后方可按序启动 `--phase 1`、`--phase 2`、`--phase 3` 与 `plot_phase_diagram.py`，仅将最终 CSV/PNG/PDF 同步回传 Google Drive。

### Subagent Reporting & Stop-Loss Protocol（沿用 `CONTRACT.md` §6）

- Helium A / Helium B 完成各自文件后，汇报仅包含：① 实际改动文件清单；② 接口与 21 列/6 键契约逐项核对结果；③ 单测通过数字（≤ 5 行）；④ 未解决阻塞。
- 同一测试连续失败 2 轮立即停手，摘出 `< 20` 行最小复现上报协调者。
