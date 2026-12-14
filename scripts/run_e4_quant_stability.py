"""E4: Fixed-Point Quantization Precision & Numerical Stability Analysis + STM32 C99 Export (Gate G4)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tinyacl.algorithms.lowrank_qrls import LowRankQRLS, QRLSConfig
from tinyacl.algorithms.seed_rp import SeedRP
from tinyacl.data.continual_streams import ContinualStreamBuilder, make_eval_loader
from tinyacl.export.export_c_vectors import export_stm32_golden_header
from tinyacl.models.backbones import build_backbone, count_backbone_params
from tinyacl.models.quant_sim import QuantizedFeatureExtractor
from tinyacl.utils.metrics import compute_cl_metrics
from tinyacl.utils.seed import create_run_dir, get_device, set_seed
from tinyacl.utils.sram_estimator import estimate_tinyacl_memory


def main() -> None:
    parser = argparse.ArgumentParser(description="E4: INT8/INT4 x Q15/Q31/FP16/FP32 stability sweep & C99 export.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "e4_quant_stability.yaml"))
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.checkpoint:
        cfg["checkpoint"] = args.checkpoint
    if args.dataset:
        cfg["dataset"] = args.dataset
    if args.device:
        cfg["device"] = args.device

    set_seed(cfg["seed"])
    device = get_device(cfg["device"])
    run_dir = create_run_dir(ROOT / cfg["results_root"], cfg["exp_id"], tag=cfg["dataset"])

    builder = ContinualStreamBuilder(
        dataset_name=cfg["dataset"],
        data_root=ROOT / cfg["data_root"],
        num_tasks=cfg["num_tasks"],
        base_classes=cfg["base_classes"],
        protocol=cfg["protocol"],
        seed=cfg["seed"],
        download=cfg.get("download", False),
    )
    _, splits = builder.build_base_and_incremental_splits()
    backbone = build_backbone(cfg["backbone"], num_classes=builder.num_classes, width_mult=cfg["width_mult"])
    if cfg.get("checkpoint"):
        ckpt = torch.load(cfg["checkpoint"], map_location="cpu", weights_only=False)
        backbone.load_state_dict(ckpt["state_dict"], strict=False)
    n_params = count_backbone_params(backbone)
    arena_kb = float(getattr(backbone, "estimated_int8_arena_kb", 48.0))

    rows: List[Dict[str, object]] = []
    exported_header = None

    for w_bits in cfg["backbone_bits_grid"]:
        a_bits = 8 if w_bits < 32 else 32
        extractor = QuantizedFeatureExtractor(backbone, weight_bits=w_bits, act_bits=a_bits).to(device)
        tr_feats, te_feats = [], []
        for sp in splits:
            xs, ys = [], []
            for xb, yb in make_eval_loader(sp.train_subset, batch_size=128):
                xs.append(extractor(xb.to(device)).cpu())
                ys.append(yb)
            tr_feats.append((torch.cat(xs), torch.cat(ys)))
            xs, ys = [], []
            for xb, yb in make_eval_loader(sp.test_subset, batch_size=128):
                xs.append(extractor(xb.to(device)).cpu())
                ys.append(yb)
            te_feats.append((torch.cat(xs), torch.cat(ys)))

        seed_u32 = cfg["seed"] + 2463534242
        rp = SeedRP(extractor.feat_dim, cfg["proj_dim"], proj_type=cfg["proj_type"], seed=seed_u32).to(device)

        for solver in cfg["solvers"]:
            for sprec in cfg["state_precisions"]:
                head = LowRankQRLS(
                    QRLSConfig(
                        feat_dim=rp.out_dim,
                        num_classes=builder.num_classes,
                        solver_type=solver,
                        state_precision=sprec,
                        ridge_lambda=cfg["ridge_lambda"],
                        block_size=cfg["block_size"],
                        rank=cfg["rank"],
                    )
                ).to(device)
                T = len(tr_feats)
                acc_mat = np.zeros((T, T), dtype=np.float64)
                for t in range(T):
                    xf, yf = tr_feats[t]
                    zf = rp(xf.to(device))
                    for start in range(0, zf.shape[0], 128):
                        head.update_batch(zf[start : start + 128], yf[start : start + 128].to(device))
                    for j in range(t + 1):
                        xte, yte = te_feats[j]
                        preds = head(rp(xte.to(device))).argmax(dim=1).cpu()
                        acc_mat[t, j] = 100.0 * float((preds == yte).float().mean().item())

                cl = compute_cl_metrics(acc_mat)
                stab = head.inspect_stability()
                mem = estimate_tinyacl_memory(
                    n_params, w_bits, arena_kb, extractor.feat_dim, rp.out_dim,
                    builder.num_classes, cfg["proj_type"], solver, sprec,
                    rank=cfg["rank"], block_size=cfg["block_size"],
                )
                row = {
                    "backbone_bits": w_bits,
                    "solver": solver,
                    "state_precision": sprec,
                    "aia": round(cl.avg_incremental_acc, 2),
                    "last_acc": round(cl.last_avg_acc, 2),
                    "forgetting": round(cl.avg_forgetting, 2),
                    "max_cond": stab.to_dict()["max_condition_number"],
                    "min_eig": stab.to_dict()["min_eigenvalue"],
                    "diverged": stab.diverged,
                    "peak_sram_kb": round(mem.peak_sram_kb, 2),
                    "fits_256kb": mem.fits_budget(256.0),
                }
                rows.append(row)
                print(
                    f"[E4] W{w_bits:2d} | {solver:16s} | {sprec:5s} | AIA={row['aia']:6.2f}% | "
                    f"Forget={row['forgetting']:5.2f}% | Cond={str(row['max_cond']):>9s} | "
                    f"Div={str(row['diverged']):5s} | SRAM={row['peak_sram_kb']:6.1f} KB"
                )

                # Export Host Gate G4 C99 golden vectors for the canonical TinyACL INT8 + Block-Cholesky Q15 config
                if cfg.get("export_golden_header") and w_bits == 8 and solver == "block_cholesky" and sprec == "q15":
                    x_sample, y_sample = te_feats[0]
                    golden_logits = head(rp(x_sample[:16].to(device)))
                    exported_header = export_stm32_golden_header(
                        out_path=run_dir / "tinyacl_golden_vectors.h",
                        seed_rp_u32=seed_u32,
                        feat_dim=extractor.feat_dim,
                        proj_dim=rp.out_dim,
                        num_classes=builder.num_classes,
                        block_size=cfg["block_size"],
                        ridge_lambda=cfg["ridge_lambda"],
                        sample_feats=x_sample[:16],
                        sample_labels=y_sample[:16],
                        golden_W=head.W,
                        golden_logits=golden_logits,
                    )

    csv_path = run_dir / "e4_quant_stability.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (run_dir / "e4_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[E4] Saved stability sweep to {csv_path}")
    if exported_header:
        print(f"[E4] Exported STM32 Host Gate G4 C99 header to {exported_header}")


if __name__ == "__main__":
    main()
