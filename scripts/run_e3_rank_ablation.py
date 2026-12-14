"""E3: Low-Rank (r), Block Size (b), Projection Dim (M), and SeedRP Sensitivity Ablation."""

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
from tinyacl.models.backbones import build_backbone, count_backbone_params
from tinyacl.models.quant_sim import QuantizedFeatureExtractor
from tinyacl.utils.metrics import compute_cl_metrics
from tinyacl.utils.seed import create_run_dir, get_device, set_seed
from tinyacl.utils.sram_estimator import estimate_tinyacl_memory


@torch.no_grad()
def evaluate_config(
    tr_feats,
    te_feats,
    feat_dim: int,
    num_classes: int,
    backbone_params: int,
    arena_kb: float,
    weight_bits: int,
    proj_type: str,
    proj_dim: int,
    solver_type: str,
    state_precision: str,
    rank: int,
    block_size: int,
    ridge_lambda: float,
    seed: int,
    device: torch.device,
) -> Dict[str, object]:
    T = len(tr_feats)
    rp = SeedRP(feat_dim, proj_dim, proj_type=proj_type, seed=seed + 2463534242).to(device)
    head = LowRankQRLS(
        QRLSConfig(
            feat_dim=rp.out_dim,
            num_classes=num_classes,
            solver_type=solver_type,
            state_precision=state_precision,
            ridge_lambda=ridge_lambda,
            block_size=block_size,
            rank=rank,
        )
    ).to(device)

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
        backbone_params=backbone_params,
        backbone_weight_bits=weight_bits,
        forward_arena_kb=arena_kb,
        feat_dim=feat_dim,
        proj_dim=rp.out_dim,
        num_classes=num_classes,
        proj_type=proj_type,
        solver_type=solver_type,
        state_precision=state_precision,
        rank=rank,
        block_size=block_size,
    )
    return {
        "proj_type": proj_type,
        "proj_dim": rp.out_dim,
        "solver": solver_type,
        "precision": state_precision,
        "rank": rank if solver_type == "lowrank_nystrom" else -1,
        "block_size": block_size if solver_type == "block_cholesky" else -1,
        "lambda": ridge_lambda,
        "aia": round(cl.avg_incremental_acc, 2),
        "last_acc": round(cl.last_avg_acc, 2),
        "forgetting": round(cl.avg_forgetting, 2),
        "peak_sram_kb": round(mem.peak_sram_kb, 2),
        "total_flash_kb": round(mem.total_flash_kb, 2),
        "fits_256kb": mem.fits_budget(256.0),
        "fits_128kb": mem.fits_budget(128.0),
        "max_cond": stab.to_dict()["max_condition_number"],
        "diverged": stab.diverged,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="E3: Low-rank r, block size b, projection M & SeedRP sweep.")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "e3_rank_sweep.yaml"))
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

    extractor = QuantizedFeatureExtractor(backbone, weight_bits=cfg["weight_bits"], act_bits=cfg["act_bits"]).to(device)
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

    rows: List[Dict[str, object]] = []

    # 1. Rank sweep (LowRank-Nystrom)
    for M in cfg["proj_dims"]:
        for r in cfg["ranks"]:
            if r > M:
                continue
            row = evaluate_config(
                tr_feats, te_feats, extractor.feat_dim, builder.num_classes,
                n_params, arena_kb, cfg["weight_bits"], "rademacher_seed", M,
                "lowrank_nystrom", cfg["state_precision"], r, 32, 1.0, cfg["seed"], device,
            )
            rows.append(row)
            print(f"[E3-Rank]  M={M:4d} r={r:3d} | AIA={row['aia']:6.2f}% | SRAM={row['peak_sram_kb']:6.1f} KB | <256KB={row['fits_256kb']}")

    # 2. Block-size sweep (Block-Cholesky)
    for M in cfg["proj_dims"]:
        for b in cfg["block_sizes"]:
            if M % b != 0:
                continue
            row = evaluate_config(
                tr_feats, te_feats, extractor.feat_dim, builder.num_classes,
                n_params, arena_kb, cfg["weight_bits"], "rademacher_seed", M,
                "block_cholesky", cfg["state_precision"], 32, b, 1.0, cfg["seed"], device,
            )
            rows.append(row)
            print(f"[E3-Block] M={M:4d} b={b:3d} | AIA={row['aia']:6.2f}% | SRAM={row['peak_sram_kb']:6.1f} KB | <256KB={row['fits_256kb']}")

    # 3. Projection type & lambda sweep at M=512, b=32
    for ptype in cfg["proj_types"]:
        for lam in cfg["lambdas"]:
            row = evaluate_config(
                tr_feats, te_feats, extractor.feat_dim, builder.num_classes,
                n_params, arena_kb, cfg["weight_bits"], ptype, 512,
                "block_cholesky", cfg["state_precision"], 32, 32, lam, cfg["seed"], device,
            )
            rows.append(row)
            print(f"[E3-Proj]  {ptype:16s} lam={lam:4.1f} | AIA={row['aia']:6.2f}% | Flash={row['total_flash_kb']:6.1f} KB")

    csv_path = run_dir / "e3_rank_pareto.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (run_dir / "e3_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[E3] Saved Pareto sweep to {csv_path}")


if __name__ == "__main__":
    main()
