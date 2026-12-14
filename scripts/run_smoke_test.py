"""Fast end-to-end Phase 1 smoke test validating every TinyACL module, baseline, <256KB gate, and C99 export."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tinyacl.algorithms.baselines import (
    CompressedReplayCL,
    LightEWCCL,
    LightLwFCL,
    SequentialFinetuneCL,
    SparseLastKCL,
)
from tinyacl.algorithms.lowrank_qrls import LowRankQRLS, QRLSConfig
from tinyacl.algorithms.seed_rp import SeedRP, xorshift32_rademacher_matrix
from tinyacl.data.continual_streams import ContinualStreamBuilder, make_eval_loader, make_train_loader
from tinyacl.export.export_c_vectors import export_stm32_golden_header
from tinyacl.models.backbones import build_backbone, count_backbone_params
from tinyacl.models.quant_sim import QuantizedFeatureExtractor
from tinyacl.utils.metrics import compute_cl_metrics
from tinyacl.utils.seed import create_run_dir, get_device, set_seed
from tinyacl.utils.sram_estimator import estimate_tinyacl_memory


def test_xorshift_determinism() -> None:
    a = xorshift32_rademacher_matrix(64, 128, seed=2463534242)
    b = xorshift32_rademacher_matrix(64, 128, seed=2463534242)
    assert np.array_equal(a, b), "Xorshift32 projection must be bit-identical across calls"
    assert set(np.unique(a).tolist()) == {-1.0, 1.0}, "Rademacher entries must be strictly {-1, +1}"
    print("[PASS] SeedRP Xorshift32 bit-exact determinism verified.")


def test_memory_gates() -> None:
    mem_block = estimate_tinyacl_memory(
        backbone_params=65000, backbone_weight_bits=8, forward_arena_kb=36.0,
        feat_dim=192, proj_dim=512, num_classes=10,
        proj_type="rademacher_seed", solver_type="block_cholesky",
        state_precision="q15", block_size=32, arena_reuse=True,
    )
    mem_lowrank = estimate_tinyacl_memory(
        backbone_params=65000, backbone_weight_bits=8, forward_arena_kb=36.0,
        feat_dim=192, proj_dim=512, num_classes=100,
        proj_type="rademacher_seed", solver_type="lowrank_nystrom",
        state_precision="q15", rank=32, arena_reuse=True,
    )
    assert mem_block.fits_budget(128.0), f"Expected <128KB for 10-cls Block-Cholesky, got {mem_block.peak_sram_kb:.2f} KB"
    assert mem_lowrank.fits_budget(256.0), f"Expected <256KB for 100-cls LowRank-Nystrom, got {mem_lowrank.peak_sram_kb:.2f} KB"
    print(f"[PASS] MCU SRAM Gate: 10-cls Block-Cholesky = {mem_block.peak_sram_kb:.2f} KB (<128 KB) | "
          f"100-cls LowRank-Nystrom = {mem_lowrank.peak_sram_kb:.2f} KB (<256 KB).")


def test_end_to_end_pipeline() -> None:
    set_seed(42)
    device = get_device("auto")
    run_dir = create_run_dir(ROOT / "results", "smoke_test", tag="synthetic")

    builder = ContinualStreamBuilder(dataset_name="synthetic", num_tasks=5, protocol="cil", seed=42)
    _, splits = builder.build_base_and_incremental_splits()
    backbone = build_backbone("tiny_dscnn", num_classes=10).to(device)
    # 3-epoch quick warmup on synthetic data so BN running stats & discriminative features are realistic
    opt = torch.optim.SGD(backbone.parameters(), lr=0.05, momentum=0.9)
    backbone.train()
    for _ in range(3):
        for xb, yb in make_train_loader(builder.train_ds, batch_size=64):
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            torch.nn.functional.cross_entropy(backbone(xb), yb).backward()
            opt.step()
    extractor = QuantizedFeatureExtractor(backbone.cpu(), weight_bits=8, act_bits=8, l2_normalize=True).to(device)

    tr_feats, te_feats = [], []
    for sp in splits:
        xs, ys = [], []
        for xb, yb in make_eval_loader(sp.train_subset, batch_size=64):
            xs.append(extractor(xb.to(device)).cpu())
            ys.append(yb)
        tr_feats.append((torch.cat(xs), torch.cat(ys)))
        xs, ys = [], []
        for xb, yb in make_eval_loader(sp.test_subset, batch_size=64):
            xs.append(extractor(xb.to(device)).cpu())
            ys.append(yb)
        te_feats.append((torch.cat(xs), torch.cat(ys)))

    feat_dim = extractor.feat_dim

    # Verify all 5 gradient baselines run cleanly
    for name, cls, kw in [
        ("Finetune", SequentialFinetuneCL, {"epochs": 3}),
        ("Light-EWC", LightEWCCL, {"epochs": 3}),
        ("Light-LwF", LightLwFCL, {"epochs": 3}),
        ("LifeLearner-Lite", CompressedReplayCL, {"epochs": 3, "buffer_kb": 32.0}),
        ("TTE-SparseCL", SparseLastKCL, {"epochs": 3}),
    ]:
        m = cls(feat_dim=feat_dim, num_classes=10, **kw).to(device)
        R = np.zeros((5, 5))
        for t in range(5):
            m.fit_task(tr_feats[t][0].to(device), tr_feats[t][1].to(device))
            for j in range(t + 1):
                p = m.predict(te_feats[j][0].to(device)).argmax(dim=1).cpu()
                R[t, j] = 100.0 * float((p == te_feats[j][1]).float().mean().item())
        cm = compute_cl_metrics(R)
        print(f"  [Baseline {name:16s}] AIA={cm.avg_incremental_acc:6.2f}% | Forget={cm.avg_forgetting:5.2f}%")

    # Verify all 4 analytic solvers + fixed-point Q15/BFP16 + stability telemetry
    for solver, prec in [
        ("full_woodbury", "fp32"),
        ("full_cholesky", "fp32"),
        ("block_cholesky", "q15"),
        ("lowrank_nystrom", "bfp16"),
    ]:
        rp = SeedRP(feat_dim, 256, proj_type="rademacher_seed", seed=2463534242).to(device)
        head = LowRankQRLS(
            QRLSConfig(feat_dim=256, num_classes=10, solver_type=solver, state_precision=prec, block_size=32, rank=16)
        ).to(device)
        R = np.zeros((5, 5))
        for t in range(5):
            zf = rp(tr_feats[t][0].to(device))
            head.update_batch(zf, tr_feats[t][1].to(device))
            for j in range(t + 1):
                p = head(rp(te_feats[j][0].to(device))).argmax(dim=1).cpu()
                R[t, j] = 100.0 * float((p == te_feats[j][1]).float().mean().item())
        cm = compute_cl_metrics(R)
        st = head.inspect_stability()
        print(f"  [TinyACL {solver:16s} {prec:5s}] AIA={cm.avg_incremental_acc:6.2f}% | Forget={cm.avg_forgetting:5.2f}% | Cond={st.max_condition_number:.2f} | Div={st.diverged}")
        if solver == "block_cholesky":
            hdr = export_stm32_golden_header(
                run_dir / "tinyacl_golden_vectors.h",
                2463534242, feat_dim, 256, 10, 32, 1.0,
                te_feats[0][0][:8], te_feats[0][1][:8], head.W,
                head(rp(te_feats[0][0][:8].to(device))), max_samples=8,
            )
            assert hdr.exists() and hdr.stat().st_size > 100
            print(f"[PASS] Exported C99 Golden Header: {hdr}")


if __name__ == "__main__":
    test_xorshift_determinism()
    test_memory_gates()
    test_end_to_end_pipeline()
    print("[ALL SMOKE TESTS PASSED]")
