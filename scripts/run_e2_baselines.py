"""E2: Multi-Seed Continual Learning Baseline Comparison (RTX 5070 Ti).

Compares TinyACL (Block-Cholesky & LowRank-Nystrom) against:
  - Sequential Finetune (Lower Bound)
  - Light-EWC
  - Light-LwF
  - LifeLearner-Lite (INT8 Compressed Replay under KB budget)
  - TTE-Sparse-CL (Static Sparse Channel Update)
  - Full-Rank FP32 GACL (Analytic Upper Bound)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tinyacl.algorithms.baselines import (
    CompressedReplayCL,
    LightEWCCL,
    LightLwFCL,
    OFSCILPrototypeCL,
    SequentialFinetuneCL,
    SparseLastKCL,
)
from tinyacl.algorithms.lowrank_qrls import LowRankQRLS, QRLSConfig
from tinyacl.algorithms.seed_rp import SeedRP
from tinyacl.data.continual_streams import ContinualStreamBuilder, make_eval_loader, make_train_loader
from tinyacl.models.backbones import build_backbone, count_backbone_params
from tinyacl.models.quant_sim import QuantizedFeatureExtractor
from tinyacl.utils.metrics import compute_cl_metrics
from tinyacl.utils.seed import create_run_dir, get_device, set_seed
from tinyacl.utils.sram_estimator import estimate_tinyacl_memory


@torch.no_grad()
def extract_split_features(
    extractor: QuantizedFeatureExtractor,
    splits,
    batch_size: int,
    device: torch.device,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], List[Tuple[torch.Tensor, torch.Tensor]]]:
    tr_feats, te_feats = [], []
    for sp in splits:
        xs, ys = [], []
        for xb, yb in make_eval_loader(sp.train_subset, batch_size=batch_size):
            xs.append(extractor(xb.to(device)).cpu())
            ys.append(yb)
        tr_feats.append((torch.cat(xs, dim=0), torch.cat(ys, dim=0)))

        xs, ys = [], []
        for xb, yb in make_eval_loader(sp.test_subset, batch_size=batch_size):
            xs.append(extractor(xb.to(device)).cpu())
            ys.append(yb)
        te_feats.append((torch.cat(xs, dim=0), torch.cat(ys, dim=0)))
    return tr_feats, te_feats


def eval_head_matrix(predict_fn, te_feats: List[Tuple[torch.Tensor, torch.Tensor]], cur_t: int, acc_mat: np.ndarray, device: torch.device) -> None:
    for j in range(cur_t + 1):
        xf, yf = te_feats[j]
        logits = predict_fn(xf.to(device))
        preds = logits.argmax(dim=1).cpu()
        acc_mat[cur_t, j] = 100.0 * float((preds == yf).float().mean().item())


def run_analytic_method(
    tr_feats,
    te_feats,
    feat_dim: int,
    num_classes: int,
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
    cfg = QRLSConfig(
        feat_dim=rp.out_dim,
        num_classes=num_classes,
        solver_type=solver_type,
        state_precision=state_precision,
        ridge_lambda=ridge_lambda,
        block_size=block_size,
        rank=rank,
    )
    head = LowRankQRLS(cfg).to(device)
    acc_mat = np.zeros((T, T), dtype=np.float64)

    for t in range(T):
        xf, yf = tr_feats[t]
        zf = rp(xf.to(device))
        # Update in mini-batches matching streaming MCU ingestion
        for start in range(0, zf.shape[0], 128):
            head.update_batch(zf[start : start + 128], yf[start : start + 128].to(device))
        eval_head_matrix(lambda x: head(rp(x)), te_feats, t, acc_mat, device)

    metrics = compute_cl_metrics(acc_mat).to_dict()
    metrics["stability"] = head.inspect_stability().to_dict()
    return metrics


def run_grad_baseline(method_cls, kwargs: Dict[str, object], tr_feats, te_feats, device: torch.device) -> Dict[str, object]:
    T = len(tr_feats)
    model = method_cls(**kwargs).to(device)
    acc_mat = np.zeros((T, T), dtype=np.float64)
    for t in range(T):
        xf, yf = tr_feats[t]
        model.fit_task(xf.to(device), yf.to(device))
        eval_head_matrix(model.predict, te_feats, t, acc_mat, device)
    return compute_cl_metrics(acc_mat).to_dict()


def main() -> None:
    parser = argparse.ArgumentParser(description="E2: Multi-seed continual learning baselines vs. TinyACL.")
    parser.add_argument("--dataset", type=str, default="cifar10", choices=["cifar10", "cifar100", "synthetic"])
    parser.add_argument("--data-root", type=str, default=str(ROOT / "base-session" / "dataset"))
    parser.add_argument("--backbone", type=str, default="tiny_dscnn", choices=["tiny_dscnn", "mobilenetv2_tiny"])
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to E1 pretrained backbone .pt")
    parser.add_argument("--num-tasks", type=int, default=5)
    parser.add_argument("--protocol", type=str, default="cil", choices=["cil", "si_blurry"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--proj-dim", type=int, default=512)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--weight-bits", type=int, default=8)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = get_device(args.device)
    run_dir = create_run_dir(ROOT / "results", "e2_baselines", tag=f"{args.dataset}_{args.protocol}")
    print(f"[E2] Device={device} | Dataset={args.dataset} | Tasks={args.num_tasks} | Seeds={args.seeds}")

    all_rows: List[Dict[str, object]] = []
    agg: Dict[str, List[Dict[str, float]]] = {}

    for seed in args.seeds:
        set_seed(seed)
        builder = ContinualStreamBuilder(
            dataset_name=args.dataset,
            data_root=args.data_root,
            num_tasks=args.num_tasks,
            base_classes=0,
            protocol=args.protocol,
            seed=seed,
            download=False,
        )
        _, splits = builder.build_base_and_incremental_splits()
        backbone = build_backbone(args.backbone, num_classes=builder.num_classes)
        if args.checkpoint:
            ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
            backbone.load_state_dict(ckpt["state_dict"], strict=False)
        n_params = count_backbone_params(backbone)
        arena_kb = float(getattr(backbone, "estimated_int8_arena_kb", 48.0))

        extractor = QuantizedFeatureExtractor(backbone, weight_bits=args.weight_bits, act_bits=args.weight_bits).to(device)
        tr_feats, te_feats = extract_split_features(extractor, splits, batch_size=128, device=device)
        feat_dim = extractor.feat_dim

        methods = {
            "Finetune_LowerBound": lambda: run_grad_baseline(
                SequentialFinetuneCL, {"feat_dim": feat_dim, "num_classes": builder.num_classes}, tr_feats, te_feats, device
            ),
            "Light_EWC": lambda: run_grad_baseline(
                LightEWCCL, {"feat_dim": feat_dim, "num_classes": builder.num_classes, "ewc_lambda": 50.0}, tr_feats, te_feats, device
            ),
            "Light_LwF": lambda: run_grad_baseline(
                LightLwFCL, {"feat_dim": feat_dim, "num_classes": builder.num_classes, "kd_alpha": 1.0}, tr_feats, te_feats, device
            ),
            "LifeLearner_Lite_64KB": lambda: run_grad_baseline(
                CompressedReplayCL, {"feat_dim": feat_dim, "num_classes": builder.num_classes, "buffer_kb": 64.0}, tr_feats, te_feats, device
            ),
            "TTE_SparseCL_25pct": lambda: run_grad_baseline(
                SparseLastKCL, {"feat_dim": feat_dim, "num_classes": builder.num_classes, "active_ratio": 0.25}, tr_feats, te_feats, device
            ),
            "O-FSCIL_Proto_INT8": lambda: run_grad_baseline(
                OFSCILPrototypeCL, {"feat_dim": feat_dim, "num_classes": builder.num_classes, "proto_precision": "q7"}, tr_feats, te_feats, device
            ),
            "M=D_DirectExact_Q15s_FP32c": lambda: run_analytic_method(
                tr_feats, te_feats, feat_dim, builder.num_classes,
                "none", feat_dim, "full_cholesky", "q15",
                args.rank, args.block_size, 1.0, seed, device,
            ),
            "GACL_FP32_FullRank": lambda: run_analytic_method(
                tr_feats, te_feats, feat_dim, builder.num_classes,
                "gaussian_dense", args.proj_dim, "full_cholesky", "fp32",
                args.rank, args.block_size, 1.0, seed, device,
            ),
            "TinyACL_BlockCholesky_Q15": lambda: run_analytic_method(
                tr_feats, te_feats, feat_dim, builder.num_classes,
                "rademacher_seed", args.proj_dim, "block_cholesky", "q15",
                args.rank, args.block_size, 1.0, seed, device,
            ),
            "CORE-ACL_LowRank_Q15": lambda: run_analytic_method(
                tr_feats, te_feats, feat_dim, builder.num_classes,
                "rademacher_seed", args.proj_dim, "core_acl", "q15",
                args.rank, args.block_size, 1.0, seed, device,
            ),
        }

        for name, fn in methods.items():
            res = fn()
            sram_kb = float("nan")
            if name == "O-FSCIL_Proto_INT8":
                sram_kb = estimate_tinyacl_memory(n_params, args.weight_bits, arena_kb, feat_dim, feat_dim, builder.num_classes, "none", "o_fscil_prototype", "q7", gamma_precision="q7").peak_sram_kb
            elif name == "M=D_DirectExact_Q15s_FP32c":
                sram_kb = estimate_tinyacl_memory(n_params, args.weight_bits, arena_kb, feat_dim, feat_dim, builder.num_classes, "none", "full_cholesky", "q15").peak_sram_kb
            elif name == "GACL_FP32_FullRank":
                sram_kb = estimate_tinyacl_memory(n_params, 8, arena_kb, feat_dim, args.proj_dim, builder.num_classes, "gaussian_dense", "full_cholesky", "fp32").peak_sram_kb
            elif name == "TinyACL_BlockCholesky_Q15":
                sram_kb = estimate_tinyacl_memory(n_params, args.weight_bits, arena_kb, feat_dim, args.proj_dim, builder.num_classes, "rademacher_seed", "block_cholesky", "q15", block_size=args.block_size).peak_sram_kb
            elif name == "CORE-ACL_LowRank_Q15":
                sram_kb = estimate_tinyacl_memory(n_params, args.weight_bits, arena_kb, feat_dim, args.proj_dim, builder.num_classes, "rademacher_seed", "core_acl", "q15", rank=args.rank).peak_sram_kb

            row = {
                "seed": seed,
                "method": name,
                "aia": res["avg_incremental_acc"],
                "last_acc": res["last_avg_acc"],
                "forgetting": res["avg_forgetting"],
                "bwt": res["backward_transfer"],
                "est_peak_sram_kb": round(sram_kb, 2) if np.isfinite(sram_kb) else "N/A",
            }
            all_rows.append(row)
            agg.setdefault(name, []).append(res)
            print(f"  [Seed {seed}] {name:28s} | AIA={row['aia']:6.2f}% | Last={row['last_acc']:6.2f}% | Forget={row['forgetting']:5.2f}% | SRAM={row['est_peak_sram_kb']} KB")

    # Save raw CSV + aggregated mean +/- std JSON
    csv_path = run_dir / "e2_per_seed.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "method", "aia", "last_acc", "forgetting", "bwt", "est_peak_sram_kb"])
        writer.writeheader()
        writer.writerows(all_rows)

    summary = {}
    for name, items in agg.items():
        summary[name] = {
            "aia_mean": round(float(np.mean([x["avg_incremental_acc"] for x in items])), 2),
            "aia_std": round(float(np.std([x["avg_incremental_acc"] for x in items])), 2),
            "last_mean": round(float(np.mean([x["last_avg_acc"] for x in items])), 2),
            "last_std": round(float(np.std([x["last_avg_acc"] for x in items])), 2),
            "forget_mean": round(float(np.mean([x["avg_forgetting"] for x in items])), 2),
            "forget_std": round(float(np.std([x["avg_forgetting"] for x in items])), 2),
        }
    (run_dir / "e2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[E2] Saved results to {run_dir}")


if __name__ == "__main__":
    main()
