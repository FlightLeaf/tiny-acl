"""Step 1 (E0c): Small-Alpha Sweep, Hardware-Aware Zero-Tuning Shrinkage (QA-OAS),
and Fixed-Point Bit-Width Stability Cliff (FP32 -> Q15 -> Q12 -> Q10 -> Q7).

Validates three key hypotheses on BOTH B50-Inc50 and Zero-Overlap Pure Transfer:
  1. Small-alpha sweep (2e-5 .. 5e-3) for within-class SW-ACL / Quantized SLDA.
  2. Zero-hyperparameter Quantization-Aware OAS (QA-OAS):
        alpha = alpha_OAS(Sigma, N) + c_q * alpha_quant(b)
     where alpha_quant(b) = sqrt(D / 3) * (||A||_inf / (N * (2^(b-1) - 1)))
     is the Wigner spectral perturbation bound of b-bit fixed-point storage of A.
  3. Bit-width stability cliff across {fp32, q15, q12, q10, q7_global}:
     Naive small alpha breaks Cholesky / accuracy at low bit-width, whereas
     QA-OAS automatically lifts alpha above the hardware noise floor with 0 fallbacks.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tinyacl.algorithms.baselines import OFSCILPrototypeCL
from tinyacl.data.continual_streams import ContinualStreamBuilder, make_eval_loader
from tinyacl.models.backbones import build_backbone
from tinyacl.models.quant_sim import QuantizedFeatureExtractor, quantize_tensor_fixed_point
from tinyacl.utils.metrics import compute_cl_metrics
from tinyacl.utils.seed import create_run_dir, get_device, set_seed

QMAX_MAP = {
    "fp32": None,
    "q31": float((1 << 31) - 1),
    "q15": float((1 << 15) - 1),
    "q12": float((1 << 11) - 1),
    "q10": float((1 << 9) - 1),
    "q7_global": float((1 << 7) - 1),
    "q7": float((1 << 7) - 1),
}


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


def compute_quant_noise_floor(A: torch.Tensor, n_total: float, state_prec: str) -> float:
    """Wigner spectral perturbation bound for b-bit global fixed-point storage of A."""
    qmax = QMAX_MAP.get(state_prec.lower(), None)
    if qmax is None:
        return 0.0
    d = A.shape[0]
    scale_a = float(A.detach().abs().max().clamp(min=1e-12).item()) / qmax
    return math.sqrt(d / 3.0) * (scale_a / max(n_total, 1.0))


def compute_oas_alpha(S: torch.Tensor, n_total: float) -> float:
    """Exact Oracle Approximating Shrinkage (Chen et al., IEEE TSP 2010) from S and N alone (0 extra SRAM)."""
    p = float(S.shape[0])
    tr_s = float(torch.trace(S).clamp(min=1e-12).item())
    tr_s2 = float((S * S).sum().clamp(min=1e-12).item())
    num = (1.0 - 2.0 / p) * tr_s2 + tr_s * tr_s
    den = (max(n_total, 2.0) + 1.0 - 2.0 / p) * max(tr_s2 - (tr_s * tr_s) / p, 1e-12)
    rho = min(max(num / den, 0.0), 0.999)
    return (rho / (1.0 - rho)) * (tr_s / p)


def estimate_lmax_power_iter(S: torch.Tensor, iters: int = 8) -> float:
    """Deterministic power iteration (O(D^2), MCU C99 friendly) for top eigenvalue."""
    d = S.shape[0]
    v = torch.ones(d, device=S.device, dtype=S.dtype) / math.sqrt(d)
    for _ in range(iters):
        w = S @ v
        nrm = float(w.norm().item())
        if nrm < 1e-12:
            return 0.0
        v = w / nrm
    return float((v @ (S @ v)).clamp(min=0.0).item())


@torch.no_grad()
def eval_config(
    tr_f,
    te_f,
    num_classes: int,
    base_classes_set: Optional[set],
    label: str,
    cov_type: str,        # 'within' | 'total' | 'raw_ridge_cos'
    head_type: str,       # 'lda' | 'cosine'
    shrink_rule: str,     # 'fixed' | 'qa_oas' | 'qa_trace' | 'qa_cond'
    param: float,         # fixed alpha (or lambda for raw_ridge_cos), c_q for qa_oas, ratio for qa_trace, kappa for qa_cond
    c_q: float,           # multiplier on quantization noise floor
    state_prec: str,
    gamma_prec: str,
    device: torch.device,
) -> Dict[str, object]:
    D = tr_f[0][0].shape[1]
    T = len(tr_f)
    acc_mat = np.zeros((T, T), dtype=np.float64)

    A = torch.zeros(D, D, device=device, dtype=torch.float32)
    C = torch.zeros(D, num_classes, device=device, dtype=torch.float32)
    counts = torch.zeros(num_classes, device=device, dtype=torch.float32)
    N_total = 0.0
    eye = torch.eye(D, device=device, dtype=torch.float32)

    chol_fallbacks = 0
    last_cond = 1.0
    last_alpha = 0.0
    last_qfloor = 0.0

    for t in range(T):
        zf = tr_f[t][0].to(device)
        yf = tr_f[t][1].to(device, dtype=torch.long)

        Y = torch.zeros(zf.shape[0], num_classes, device=device, dtype=torch.float32)
        Y.scatter_(1, yf.unsqueeze(1), 1.0)

        if cov_type == "within_direct":
            # Exact Chan/Welford PSD online within-class scatter accumulation (0 subtraction cancellation!)
            delta_S = torch.zeros(D, D, device=device, dtype=torch.float32)
            for c_idx in torch.unique(yf).tolist():
                mask_c = yf == c_idx
                zc = zf[mask_c]
                m_c = float(zc.shape[0])
                mean_batch = zc.mean(dim=0)
                zc_centered = zc - mean_batch.unsqueeze(0)
                delta_S = delta_S + zc_centered.T @ zc_centered
                n_old = float(counts[c_idx].item())
                if n_old > 0.0:
                    mu_old = C[:, c_idx] / n_old
                    diff = mean_batch - mu_old
                    delta_S = delta_S + (n_old * m_c / (n_old + m_c)) * torch.outer(diff, diff)
            A = quantize_tensor_fixed_point(A + delta_S, precision=state_prec)
        else:
            A = quantize_tensor_fixed_point(A + zf.T @ zf, precision=state_prec)

        if gamma_prec == "fp32":
            C = C + zf.T @ Y
        else:
            C = quantize_tensor_fixed_point(C + zf.T @ Y, precision=gamma_prec, block_dim=0)
        counts = counts + Y.sum(dim=0)
        N_total += float(zf.shape[0])

        A_sym = 0.5 * (A + A.T)
        seen_c = counts > 0
        mu_cls = torch.zeros_like(C)
        mu_cls[:, seen_c] = C[:, seen_c] / counts[seen_c].unsqueeze(0)

        if cov_type == "raw_ridge_cos":
            reg_mat = A_sym + float(param) * eye
            rhs = C
            alpha_eff = float(param) / max(N_total, 1.0)
            qfloor = compute_quant_noise_floor(A_sym, N_total, state_prec)
        else:
            if cov_type == "within_direct":
                S = A_sym / max(N_total, 1.0)
            elif cov_type == "within_subtract":
                weights_c = counts / max(N_total, 1.0)
                between = (mu_cls * weights_c.unsqueeze(0)) @ mu_cls.T
                S = A_sym / max(N_total, 1.0) - between
                S = 0.5 * (S + S.T)
            elif cov_type == "total":
                S = A_sym / max(N_total, 1.0)
            else:
                raise ValueError(f"Unknown cov_type: {cov_type}")

            qfloor = compute_quant_noise_floor(A_sym, N_total, state_prec)
            if shrink_rule == "fixed":
                alpha_eff = float(param)
            elif shrink_rule == "qa_oas":
                alpha_oas = compute_oas_alpha(S, N_total)
                alpha_eff = alpha_oas + c_q * qfloor
            elif shrink_rule == "qa_trace":
                tr_mean = float(torch.trace(S).clamp(min=1e-12).item()) / float(D)
                alpha_eff = max(float(param) * tr_mean, c_q * qfloor)
            elif shrink_rule == "qa_cond":
                lmax = estimate_lmax_power_iter(S, iters=8)
                alpha_eff = max(lmax / float(param), c_q * qfloor)
            else:
                raise ValueError(f"Unknown shrink_rule: {shrink_rule}")

            reg_mat = S + alpha_eff * eye
            rhs = mu_cls

        # Attempt clean Cholesky first (record any failure!), then safe jitter fallback
        L = None
        try:
            L = torch.linalg.cholesky(reg_mat)
        except RuntimeError:
            chol_fallbacks += 1
            jitter = max(1e-5, alpha_eff * 0.5)
            for _ in range(8):
                try:
                    L = torch.linalg.cholesky(reg_mat + jitter * eye)
                    break
                except RuntimeError:
                    jitter *= 4.0

        if L is None:
            W = torch.linalg.pinv(reg_mat) @ rhs
        else:
            W = torch.cholesky_solve(rhs, L)

        bias = None
        if head_type == "cosine":
            W = F.normalize(W, p=2, dim=0)
        elif head_type == "lda":
            bias = -0.5 * (rhs * W).sum(dim=0)
        else:
            raise ValueError(f"Unknown head_type: {head_type}")

        if t == T - 1:
            eigs = torch.linalg.eigvalsh(reg_mat)
            min_e = float(eigs.min().item())
            max_e = float(eigs.max().item())
            last_cond = (max_e / max(min_e, 1e-12)) if min_e > 0 else float("inf")
            last_alpha = alpha_eff
            last_qfloor = qfloor

        unseen = counts <= 0
        for j in range(t + 1):
            xte = te_f[j][0].to(device)
            logits = xte @ W
            if bias is not None:
                logits = logits + bias.unsqueeze(0)
            logits = logits.masked_fill(unseen.unsqueeze(0), -1e9)
            preds = logits.argmax(dim=1).cpu()
            acc_mat[t, j] = 100.0 * float((preds == te_f[j][1]).float().mean().item())

    base_acc, novel_acc = float("nan"), float("nan")
    if base_classes_set:
        all_xte = torch.cat([x for x, _ in te_f], dim=0).to(device)
        all_yte = torch.cat([y for _, y in te_f], dim=0)
        logits_all = all_xte @ W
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
        "label": label,
        "state_prec": state_prec,
        "alpha_eff": f"{last_alpha:.2e}",
        "qfloor": f"{last_qfloor:.2e}",
        "aia": round(cl.avg_incremental_acc, 2),
        "last_acc": round(cl.last_avg_acc, 2),
        "base50_acc": round(base_acc, 2) if np.isfinite(base_acc) else "N/A",
        "novel50_acc": round(novel_acc, 2) if np.isfinite(novel_acc) else "N/A",
        "forgetting": round(cl.avg_forgetting, 2),
        "cond": round(last_cond, 1) if np.isfinite(last_cond) else "INF",
        "chol_fail": f"{chol_fallbacks}/{T}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="E0c: Small-alpha, QA-OAS Zero-Tuning, and Bit-Width Cliff.")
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
    run_dir = create_run_dir(ROOT / "results", "e0c_adaptive_shrinkage", tag=f"{args.dataset}_{args.backbone}")

    base_classes_set = None
    ckpt = None
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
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
        wm = float(ckpt.get("config", {}).get("width_mult", 1.0)) if ckpt is not None else 1.0
        backbone = build_backbone(args.backbone, num_classes=builder.num_classes, width_mult=wm)
        if ckpt is not None:
            model_sd = backbone.state_dict()
            filtered_sd = {
                k: v for k, v in ckpt["state_dict"].items()
                if k in model_sd and v.shape == model_sd[k].shape and not k.startswith("fc.")
            }
            non_fc_keys = [k for k in model_sd if not k.startswith("fc.")]
            load_ratio = len(filtered_sd) / max(1, len(non_fc_keys))
            if load_ratio < 0.9:
                raise RuntimeError(
                    f"Checkpoint shape mismatch! Loaded only {len(filtered_sd)}/{len(non_fc_keys)} "
                    f"non-fc keys (width_mult={wm}, backbone={args.backbone})."
                )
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
            "protocol": protocol, "order": order, "section": "control",
            "label": "O-FSCIL_B0_INT8", "state_prec": "q7", "alpha_eff": "N/A", "qfloor": "0.00e+00",
            "aia": round(cl_b0.avg_incremental_acc, 2), "last_acc": round(cl_b0.last_avg_acc, 2),
            "base50_acc": b0_base, "novel50_acc": b0_novel,
            "forgetting": round(cl_b0.avg_forgetting, 2), "cond": 1.0, "chol_fail": "0/10",
        }
        all_rows.append(b0_row)

        print(f"\n================ [E0c] {args.dataset} ({args.backbone}) | {protocol} ({order}) | D={D} ================")
        print(
            f"  {'O-FSCIL_B0_INT8':28s} | {'q7':9s} | a={'N/A':>8s} | AIA={b0_row['aia']:6.2f}% | "
            f"Last={b0_row['last_acc']:6.2f}% | B50={str(b0_base):>5s} | N50={str(b0_novel):>5s} | "
            f"Fgt={b0_row['forgetting']:5.2f}% | Cond={'1.0':>7s} | Fail=0/{T}"
        )

        # Config tuple: (section, label, cov_type, head_type, shrink_rule, param, c_q, state_prec, gamma_prec)
        experiments = [
            # --- Part 1: Small-alpha fine sweep (Chan/Welford PSD Q15 S_within + per-class Q7 C) ---
            ("part1_sweep", "cosine_ridge_lam1",          "raw_ridge_cos",   "cosine", "fixed",    1.0,    0.0, "q15",  "q7"),
            ("part1_sweep", "subtract_lda_a=1e-4 (BUG!)", "within_subtract", "lda",    "fixed",    1e-4,   0.0, "q15",  "q7"),
            ("part1_sweep", "welford_lda_a=2e-5",         "within_direct",   "lda",    "fixed",    2e-5,   0.0, "q15",  "q7"),
            ("part1_sweep", "welford_lda_a=5e-5",         "within_direct",   "lda",    "fixed",    5e-5,   0.0, "q15",  "q7"),
            ("part1_sweep", "welford_lda_a=1e-4",         "within_direct",   "lda",    "fixed",    1e-4,   0.0, "q15",  "q7"),
            ("part1_sweep", "welford_lda_a=2e-4",         "within_direct",   "lda",    "fixed",    2e-4,   0.0, "q15",  "q7"),
            ("part1_sweep", "welford_lda_a=5e-4",         "within_direct",   "lda",    "fixed",    5e-4,   0.0, "q15",  "q7"),
            ("part1_sweep", "welford_lda_a=1e-3",         "within_direct",   "lda",    "fixed",    1e-3,   0.0, "q15",  "q7"),
            ("part1_sweep", "welford_lda_a=2e-5_fp32",    "within_direct",   "lda",    "fixed",    2e-5,   0.0, "fp32", "fp32"),
            ("part1_sweep", "welford_lda_a=1e-4_fp32",    "within_direct",   "lda",    "fixed",    1e-4,   0.0, "fp32", "fp32"),
            ("part1_sweep", "welford_lda_a=2e-5_q15C",    "within_direct",   "lda",    "fixed",    2e-5,   0.0, "q15",  "q15"),
            ("part1_sweep", "total_cos_a=2e-5",           "total",           "cosine", "fixed",    2e-5,   0.0, "q15",  "q7"),
            ("part1_sweep", "total_cos_a=1e-4",           "total",           "cosine", "fixed",    1e-4,   0.0, "q15",  "q7"),
            ("part1_sweep", "total_cos_a=5e-4",           "total",           "cosine", "fixed",    5e-4,   0.0, "q15",  "q7"),

            # --- Part 2: Zero-hyperparameter Hardware-Aware Adaptive Shrinkage (on PSD Welford S_within) ---
            ("part2_adapt", "QA-OAS_welford_lda (cq=1)",  "within_direct",   "lda",    "qa_oas",   0.0,    1.0, "q15",  "q7"),
            ("part2_adapt", "QA-OAS_welford_lda (cq=2)",  "within_direct",   "lda",    "qa_oas",   0.0,    2.0, "q15",  "q7"),
            ("part2_adapt", "QA-OAS_welford_lda (cq=4)",  "within_direct",   "lda",    "qa_oas",   0.0,    4.0, "q15",  "q7"),
            ("part2_adapt", "QA-OAS_welford_q15C (cq=2)", "within_direct",   "lda",    "qa_oas",   0.0,    2.0, "q15",  "q15"),
            ("part2_adapt", "QA-OAS_total_cos  (cq=1)",   "total",           "cosine", "qa_oas",   0.0,    1.0, "q15",  "q7"),
            ("part2_adapt", "QA-OAS_total_cos  (cq=2)",   "total",           "cosine", "qa_oas",   0.0,    2.0, "q15",  "q7"),
            ("part2_adapt", "QA-Trace_lda (0.02, cq=2)",  "within_direct",   "lda",    "qa_trace", 0.02,   2.0, "q15",  "q7"),
            ("part2_adapt", "QA-Cond_lda (k=500, cq=2)",  "within_direct",   "lda",    "qa_cond",  500.0,  2.0, "q15",  "q7"),
            ("part2_adapt", "QA-Cond_lda (k=200, cq=2)",  "within_direct",   "lda",    "qa_cond",  200.0,  2.0, "q15",  "q7"),

            # --- Part 3: Bit-Width Stability Cliff (Naive a=2e-5 vs QA-OAS cq=2 on PSD Welford S_within) ---
            ("part3_cliff", "Naive_a2e-5_FP32",           "within_direct",   "lda",    "fixed",    2e-5,   0.0, "fp32",      "fp32"),
            ("part3_cliff", "Naive_a2e-5_Q15",            "within_direct",   "lda",    "fixed",    2e-5,   0.0, "q15",       "q7"),
            ("part3_cliff", "Naive_a2e-5_Q12",            "within_direct",   "lda",    "fixed",    2e-5,   0.0, "q12",       "q7"),
            ("part3_cliff", "Naive_a2e-5_Q10",            "within_direct",   "lda",    "fixed",    2e-5,   0.0, "q10",       "q7"),
            ("part3_cliff", "Naive_a2e-5_Q7",             "within_direct",   "lda",    "fixed",    2e-5,   0.0, "q7_global", "q7"),
            ("part3_cliff", "QA-OAS_cq2_FP32",            "within_direct",   "lda",    "qa_oas",   0.0,    2.0, "fp32",      "fp32"),
            ("part3_cliff", "QA-OAS_cq2_Q15",             "within_direct",   "lda",    "qa_oas",   0.0,    2.0, "q15",       "q7"),
            ("part3_cliff", "QA-OAS_cq2_Q12",             "within_direct",   "lda",    "qa_oas",   0.0,    2.0, "q12",       "q7"),
            ("part3_cliff", "QA-OAS_cq2_Q10",             "within_direct",   "lda",    "qa_oas",   0.0,    2.0, "q10",       "q7"),
            ("part3_cliff", "QA-OAS_cq2_Q7",              "within_direct",   "lda",    "qa_oas",   0.0,    2.0, "q7_global", "q7"),
        ]

        prev_sec = None
        for sec, label, cov_t, head_t, rule, param, cq, sprec, gprec in experiments:
            if sec != prev_sec:
                print(f"  --- {sec} ---")
                prev_sec = sec
            r = eval_config(
                tr_f, te_f, builder.num_classes, base_classes_set,
                label, cov_t, head_t, rule, param, cq, sprec, gprec, device,
            )
            r["protocol"] = protocol
            r["order"] = order
            r["section"] = sec
            all_rows.append(r)
            print(
                f"  {r['label']:28s} | {r['state_prec']:9s} | a={r['alpha_eff']:>8s} | "
                f"AIA={r['aia']:6.2f}% | Last={r['last_acc']:6.2f}% | "
                f"B50={str(r['base50_acc']):>5s} | N50={str(r['novel50_acc']):>5s} | "
                f"Fgt={r['forgetting']:5.2f}% | Cond={str(r['cond']):>7s} | Fail={r['chol_fail']}"
            )

    csv_path = run_dir / "e0c_adaptive_shrinkage.csv"
    fieldnames = [
        "protocol", "order", "section", "label", "state_prec", "alpha_eff", "qfloor",
        "aia", "last_acc", "base50_acc", "novel50_acc", "forgetting", "cond", "chol_fail",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"\n[E0c] Saved diagnostic table to {csv_path}")


if __name__ == "__main__":
    main()
