"""E0b Diagnostic: Lambda Scaling, Column L2-Norm (Cosine-Whitened ACL), and Shrinkage-Whitened ACL (SW-ACL).

Directly diagnoses why O-FSCIL (B0, 17.9 KB) beat raw Ridge A0 (49.6 KB) on CIL (+7.0 pp Last Acc)
while losing to A0 on Si-Blurry (-6.7 pp AIA), and tests whether zero-extra-byte scale-invariant
Shrinkage-Whitened Direct ACL (SW-ACL):
    W[:, c] = L2Norm( (Sigma / N + alpha * I)^{-1} (Gamma[:, c] / N_c) )
strictly dominates O-FSCIL on BOTH CIL (including Novel-50 unseen classes!) AND Si-Blurry
within <50 KB analytic state SRAM (<128 KB total MCU SRAM).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tinyacl.algorithms.baselines import OFSCILPrototypeCL
from tinyacl.algorithms.seed_rp import SeedRP
from tinyacl.data.continual_streams import ContinualStreamBuilder, make_eval_loader
from tinyacl.models.backbones import build_backbone
from tinyacl.models.quant_sim import QuantizedFeatureExtractor, quantize_tensor_fixed_point
from tinyacl.utils.metrics import compute_cl_metrics
from tinyacl.utils.seed import create_run_dir, get_device, set_seed


@torch.no_grad()
def extract_all_features(extractor, splits, device: torch.device):
    tr_f, te_f = [], []
    for sp in splits:
        xs, ys = [], []
        for xb, yb in make_eval_loader(sp.train_subset, batch_size=256):
            xs.append(extractor(xb.to(device)).cpu())
            ys.append(yb)
        tr_f.append((torch.cat(xs), torch.cat(ys)))
        xs, ys = [], []
        for xb, yb in make_eval_loader(sp.test_subset, batch_size=256):
            xs.append(extractor(xb.to(device)).cpu())
            ys.append(yb)
        te_f.append((torch.cat(xs), torch.cat(ys)))
    return tr_f, te_f


@torch.no_grad()
def eval_analytic_variant(
    tr_f,
    te_f,
    num_classes: int,
    base_classes_set: Optional[set],
    mode: str,
    reg_val: float,
    proj_dim: Optional[int],
    state_prec: str,
    gamma_prec: str,
    seed: int,
    device: torch.device,
) -> Dict[str, object]:
    """Evaluate a single (mode, reg_val) analytic configuration across T sequential tasks.

    Modes:
      - 'raw_ridge':      (Sigma + lambda * I)^{-1} Gamma
      - 'cosine_ridge':   ColNorm( (Sigma + lambda * I)^{-1} Gamma )
      - 'sw_acl':         ColNorm( (Sigma / N + alpha * I)^{-1} (Gamma / N_c) )  [scale & imbalance invariant!]
      - 'sw_acl_centered': Centered covariance (Sigma/N - mu mu^T + alpha I)^{-1} (mu_c - mu), then ColNorm
    """
    D = tr_f[0][0].shape[1]
    rp = None
    M = D
    if proj_dim is not None and proj_dim != D:
        rp = SeedRP(D, proj_dim, proj_type="rademacher_seed", seed=seed + 2463534242).to(device)
        M = rp.out_dim

    T = len(tr_f)
    acc_mat = np.zeros((T, T), dtype=np.float64)

    A = torch.zeros(M, M, device=device, dtype=torch.float32)
    C = torch.zeros(M, num_classes, device=device, dtype=torch.float32)
    sum_z = torch.zeros(M, device=device, dtype=torch.float32)
    counts = torch.zeros(num_classes, device=device, dtype=torch.float32)
    N_total = 0.0
    eye = torch.eye(M, device=device, dtype=torch.float32)
    last_cond = 1.0

    for t in range(T):
        xf = tr_f[t][0].to(device)
        yf = tr_f[t][1].to(device, dtype=torch.long)
        zf = rp(xf) if rp is not None else xf

        Y = torch.zeros(zf.shape[0], num_classes, device=device, dtype=torch.float32)
        Y.scatter_(1, yf.unsqueeze(1), 1.0)

        # Accumulate in FP32 FPU, store compressed in state_prec / gamma_prec
        A = quantize_tensor_fixed_point(A + zf.T @ zf, precision=state_prec)
        C = quantize_tensor_fixed_point(C + zf.T @ Y, precision=gamma_prec)
        sum_z = sum_z + zf.sum(dim=0)
        counts = counts + Y.sum(dim=0)
        N_total += float(zf.shape[0])

        # Solve linear system in FP32 FPU
        if mode in ("raw_ridge", "cosine_ridge"):
            reg_mat = 0.5 * (A + A.T) + float(reg_val) * eye
            rhs = C
        elif mode == "sw_acl":
            # Scale-normalized Gram (trace ≈ 1.0 regardless of N!) + class-mean prototypes
            A_norm = (0.5 * (A + A.T)) / max(N_total, 1.0)
            reg_mat = A_norm + float(reg_val) * eye
            rhs = C / counts.clamp(min=1.0).unsqueeze(0)
        elif mode == "sw_acl_centered":
            mu = sum_z / max(N_total, 1.0)
            A_norm = (0.5 * (A + A.T)) / max(N_total, 1.0) - torch.outer(mu, mu)
            reg_mat = 0.5 * (A_norm + A_norm.T) + float(reg_val) * eye
            rhs = C / counts.clamp(min=1.0).unsqueeze(0) - mu.unsqueeze(1)
        elif mode in ("sw_acl_within", "sw_acl_within_lda"):
            # Exact incremental within-class covariance using ONLY existing (A, C, counts) -> 0 extra SRAM bytes!
            # Sigma_within = (1/N) * A - sum_c (N_c / N) * mu_c mu_c^T
            seen_c = counts > 0
            mu_cls = torch.zeros_like(C)
            mu_cls[:, seen_c] = C[:, seen_c] / counts[seen_c].unsqueeze(0)
            weights_c = counts / max(N_total, 1.0)
            between = (mu_cls * weights_c.unsqueeze(0)) @ mu_cls.T
            A_within = (0.5 * (A + A.T)) / max(N_total, 1.0) - between
            A_within = 0.5 * (A_within + A_within.T)
            # Clip any tiny negative eigenvalues from Q15/Q7 rounding before Cholesky
            reg_mat = A_within + float(reg_val) * eye
            rhs = mu_cls
        else:
            raise ValueError(f"Unknown mode: {mode}")

        # Safe Cholesky with jitter fallback for quantized within-class matrices
        jitter = 0.0
        L = None
        for _ in range(6):
            try:
                L = torch.linalg.cholesky(reg_mat + jitter * eye)
                break
            except RuntimeError:
                jitter = max(1e-4, jitter * 4.0)
        if L is None:
            W = torch.linalg.pinv(reg_mat) @ rhs
        else:
            W = torch.cholesky_solve(rhs, L)

        bias = None
        if mode in ("cosine_ridge", "sw_acl", "sw_acl_centered", "sw_acl_within"):
            W = F.normalize(W, p=2, dim=0)
        elif mode == "sw_acl_within_lda":
            # Exact Mahalanobis / LDA bias: b_c = -0.5 * mu_c^T w_c (400 B for C=100)
            bias = -0.5 * (rhs * W).sum(dim=0)

        if t == T - 1:
            eigs = torch.linalg.eigvalsh(reg_mat + jitter * eye)
            last_cond = float((eigs.max() / eigs.min().clamp(min=1e-12)).item())

        unseen = counts <= 0
        for j in range(t + 1):
            xte = te_f[j][0].to(device)
            zte = rp(xte) if rp is not None else xte
            if mode == "sw_acl_centered":
                zte = zte - (sum_z / max(N_total, 1.0)).unsqueeze(0)
            logits = zte @ W
            if bias is not None:
                logits = logits + bias.unsqueeze(0)
            logits = logits.masked_fill(unseen.unsqueeze(0), -1e9)
            preds = logits.argmax(dim=1).cpu()
            acc_mat[t, j] = 100.0 * float((preds == te_f[j][1]).float().mean().item())

    # Base-50 vs Novel-50 breakdown at final step
    base_acc, novel_acc = float("nan"), float("nan")
    if base_classes_set:
        all_xte = torch.cat([x for x, _ in te_f], dim=0).to(device)
        all_yte = torch.cat([y for _, y in te_f], dim=0)
        zte = rp(all_xte) if rp is not None else all_xte
        if mode == "sw_acl_centered":
            zte = zte - (sum_z / max(N_total, 1.0)).unsqueeze(0)
        logits_all = zte @ W
        if bias is not None:
            logits_all = logits_all + bias.unsqueeze(0)
        preds = logits_all.argmax(dim=1).cpu()
        is_base = torch.tensor([int(y) in base_classes_set for y in all_yte.tolist()], dtype=torch.bool)
        if is_base.any():
            base_acc = 100.0 * float((preds[is_base] == all_yte[is_base]).float().mean().item())
        if (~is_base).any():
            novel_acc = 100.0 * float((preds[~is_base] == all_yte[~is_base]).float().mean().item())

    cl = compute_cl_metrics(acc_mat)
    return {
        "M": M,
        "mode": mode,
        "reg": reg_val,
        "aia": round(cl.avg_incremental_acc, 2),
        "last_acc": round(cl.last_avg_acc, 2),
        "base50_acc": round(base_acc, 2) if np.isfinite(base_acc) else "N/A",
        "novel50_acc": round(novel_acc, 2) if np.isfinite(novel_acc) else "N/A",
        "plasticity": round(cl.avg_new_task_plasticity, 2),
        "forgetting": round(cl.avg_forgetting, 2),
        "cond": round(last_cond, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="E0b Diagnostic: Cosine-Whitened & SW-ACL vs O-FSCIL.")
    parser.add_argument("--dataset", type=str, default="cifar100", choices=["cifar100", "cifar10", "synthetic"])
    parser.add_argument("--data-root", type=str, default=str(ROOT / "base-session" / "dataset"))
    parser.add_argument("--backbone", type=str, default="mobilenetv2_tiny", choices=["mobilenetv2_tiny", "tiny_dscnn"])
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--num-tasks", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    set_seed(args.seed)
    device = get_device(args.device)
    run_dir = create_run_dir(ROOT / "results", "e0b_cosine_lambda", tag=args.dataset)

    base_classes_set = None
    ckpt = None
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        # Reconstruct exact E1 base classes (seed 42, base_classes=50) to split Base-50 vs Novel-50 cleanly
        e1_cfg = ckpt.get("config", {})
        if e1_cfg.get("dataset") == args.dataset and e1_cfg.get("base_classes", 0) > 0:
            rng = np.random.default_rng(e1_cfg.get("seed", 42))
            ord_arr = np.arange(ckpt.get("num_classes", 100))
            rng.shuffle(ord_arr)
            base_classes_set = set(ord_arr[: int(e1_cfg["base_classes"])].tolist())

    all_rows: List[Dict[str, object]] = []

    for protocol, order in [("cil", "hard"), ("si_blurry", "medium")]:
        builder = ContinualStreamBuilder(
            dataset_name=args.dataset,
            data_root=args.data_root,
            num_tasks=args.num_tasks,
            base_classes=0,
            protocol=protocol,
            ordering_mode=order,
            seed=args.seed,
            download=False,
        )
        _, splits = builder.build_base_and_incremental_splits()
        backbone = build_backbone(args.backbone, num_classes=builder.num_classes)
        if ckpt is not None:
            model_sd = backbone.state_dict()
            filtered_sd = {
                k: v for k, v in ckpt["state_dict"].items()
                if k in model_sd and v.shape == model_sd[k].shape
            }
            backbone.load_state_dict(filtered_sd, strict=False)
        extractor = QuantizedFeatureExtractor(backbone, weight_bits=8, act_bits=8, l2_normalize=True).to(device)
        tr_f, te_f = extract_all_features(extractor, splits, device)
        D = extractor.feat_dim

        # Control: O-FSCIL INT8 Prototype
        T = len(tr_f)
        ofscil = OFSCILPrototypeCL(feat_dim=D, num_classes=builder.num_classes, proto_precision="q7").to(device)
        R_b0 = np.zeros((T, T))
        for t in range(T):
            ofscil.fit_task(tr_f[t][0].to(device), tr_f[t][1].to(device))
            for j in range(t + 1):
                preds = ofscil.predict(te_f[j][0].to(device)).argmax(dim=1).cpu()
                R_b0[t, j] = 100.0 * float((preds == te_f[j][1]).float().mean().item())
        b0_base, b0_novel = "N/A", "N/A"
        if base_classes_set:
            all_xte = torch.cat([x for x, _ in te_f], dim=0).to(device)
            all_yte = torch.cat([y for _, y in te_f], dim=0)
            preds = ofscil.predict(all_xte).argmax(dim=1).cpu()
            is_base = torch.tensor([int(y) in base_classes_set for y in all_yte.tolist()], dtype=torch.bool)
            b0_base = round(100.0 * float((preds[is_base] == all_yte[is_base]).float().mean().item()), 2)
            b0_novel = round(100.0 * float((preds[~is_base] == all_yte[~is_base]).float().mean().item()), 2)
        cl_b0 = compute_cl_metrics(R_b0)
        b0_row = {
            "protocol": protocol, "order": order, "M": D, "mode": "O-FSCIL_B0_INT8", "reg": 0.0,
            "aia": round(cl_b0.avg_incremental_acc, 2), "last_acc": round(cl_b0.last_avg_acc, 2),
            "base50_acc": b0_base, "novel50_acc": b0_novel,
            "plasticity": round(cl_b0.avg_new_task_plasticity, 2), "forgetting": round(cl_b0.avg_forgetting, 2), "cond": 1.0,
        }
        all_rows.append(b0_row)

        print(f"\n================ [E0b] {args.dataset} | {protocol} ({order}) | D={D} ================")
        print(f"  {'O-FSCIL_B0_INT8':24s} | M={D:3d} | reg={'N/A':>6s} | AIA={b0_row['aia']:6.2f}% | Last={b0_row['last_acc']:6.2f}% | Base50={str(b0_base):>6s} | Novel50={str(b0_novel):>6s} | Fgt={b0_row['forgetting']:5.2f}%")

        # Sweep raw_ridge, cosine_ridge, sw_acl, sw_acl_centered, sw_acl_within (Q15/Q7 + FP32 ceiling)
        sweep = [
            ("raw_ridge",         1.0,    None, "q15",  "q7"),
            ("raw_ridge",         100.0,  None, "q15",  "q7"),
            ("raw_ridge",         500.0,  None, "q15",  "q7"),
            ("cosine_ridge",      1.0,    None, "q15",  "q7"),
            ("cosine_ridge",      100.0,  None, "q15",  "q7"),
            ("cosine_ridge",      500.0,  None, "q15",  "q7"),
            ("sw_acl",            0.001,  None, "q15",  "q7"),
            ("sw_acl",            0.005,  None, "q15",  "q7"),
            ("sw_acl",            0.01,   None, "q15",  "q7"),
            ("sw_acl",            0.05,   None, "q15",  "q7"),
            ("sw_acl",            0.1,    None, "q15",  "q7"),
            ("sw_acl_centered",   0.005,  None, "q15",  "q7"),
            ("sw_acl_centered",   0.01,   None, "q15",  "q7"),
            ("sw_acl_centered",   0.05,   None, "q15",  "q7"),
            ("sw_acl_within",     0.001,  None, "q15",  "q7"),
            ("sw_acl_within",     0.005,  None, "q15",  "q7"),
            ("sw_acl_within",     0.01,   None, "q15",  "q7"),
            ("sw_acl_within",     0.05,   None, "q15",  "q7"),
            ("sw_acl_within_lda", 0.001,  None, "q15",  "q7"),
            ("sw_acl_within_lda", 0.005,  None, "q15",  "q7"),
            ("sw_acl_within_lda", 0.01,   None, "q15",  "q7"),
            ("sw_acl_within_lda", 0.05,   None, "q15",  "q7"),
            ("sw_acl_within",     0.005,  None, "fp32", "fp32"),
            ("sw_acl_within_lda", 0.005,  None, "fp32", "fp32"),
            ("sw_acl",            0.01,   512,  "q15",  "q7"),
            ("sw_acl",            0.05,   512,  "q15",  "q7"),
        ]
        for mode, reg, pdim, sprec, gprec in sweep:
            r = eval_analytic_variant(
                tr_f, te_f, builder.num_classes, base_classes_set,
                mode, reg, pdim, sprec, gprec, args.seed, device,
            )
            if sprec == "fp32":
                r["mode"] = f"{mode}_fp32"
            r["protocol"] = protocol
            r["order"] = order
            all_rows.append(r)
            print(
                f"  {r['mode']:24s} | M={r['M']:3d} | reg={r['reg']:6g} | AIA={r['aia']:6.2f}% | "
                f"Last={r['last_acc']:6.2f}% | Base50={str(r['base50_acc']):>6s} | Novel50={str(r['novel50_acc']):>6s} | "
                f"Fgt={r['forgetting']:5.2f}% | Cond={r['cond']:7.1f}"
            )

    csv_path = run_dir / "e0b_cosine_lambda.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["protocol", "order", "M", "mode", "reg", "aia", "last_acc", "base50_acc", "novel50_acc", "plasticity", "forgetting", "cond"])
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\n[E0b] Saved diagnostic table to {csv_path}")


if __name__ == "__main__":
    main()
