"""Phase P1 Rectification Suite (R-P1-1, R-P1-2, R-P1-3, R-P1-4).

Addresses all MAJOR methodological & statistical items from `docs/review_report_20261215.md`:
  - Stage `p1_1_oas` (R-P1-1):
      Decisive `OAS-only (c_q=0)` vs `QA-OAS (c_q in {0.5, 1, 2, 4})` vs `Naive (2e-5)` vs
      `Fixed SLDA (1e-4)` across Vision (W8 & W4, 3 seeds) and Audio KWS (3 seeds!).
      Logs initial Cholesky failure counts, total jitter retries, alpha_oas, alpha_quant, and Last Acc.
  - Stage `p1_2_baselines` (R-P1-2 & R-P1-4):
      Adds `Deep SLDA` (Hayes & Kanan, CVPRW 2020: Fixed FP32, Plastic FP32, Plastic Q15Q7, Plastic Q7Q7)
      and `FeCAM` (Goswami et al., NeurIPS 2023: Shared-Cov FP32 & Per-Class OOM reference).
      Evaluates across:
        (a) Vision 2x2 with TRUE multi-class-ordering 3-seed (`ordering_mode="random"`, seeds 42/43/44)
        (b) Standard `B50-Inc50` protocol (Task 0 = 50 Base classes + 10x5 novel tasks, 3 seeds)
        (c) Audio KWS (35-word B15-pretrain & 20-word Zero-Overlap, 3 seeds)
  - Stage `p1_3_kws_ridge` (R-P1-3):
      Causal diagnosis of Raw Ridge collapse on Speech Commands v2:
      lambda sweep {0.01, 0.1, 1, 10, 100, 500} x {FP32, Q15, CosHead_Q15, ClassBalanced_Q15}.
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
from torch.utils.data import Subset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_e0c_adaptive_shrinkage import (
    compute_oas_alpha,
    compute_quant_noise_floor,
    estimate_lmax_power_iter,
    extract_all_features,
)
from run_kws_v3 import (
    KWS_35_CLASSES,
    extract_tensor_features,
    load_or_build_kws_dataset,
    make_kws_task_splits,
)
from tinyacl.algorithms.baselines import DeepSLDACL, FeCAMCL, OFSCILPrototypeCL
from tinyacl.algorithms.lowrank_qrls import LowRankQRLS, QRLSConfig
from tinyacl.algorithms.seed_rp import SeedRP
from tinyacl.data.continual_streams import ContinualStreamBuilder, TaskSplit, make_eval_loader
from tinyacl.models.backbones import build_backbone, count_backbone_params
from tinyacl.models.quant_sim import QuantizedFeatureExtractor, quantize_tensor_fixed_point
from tinyacl.utils.metrics import compute_cl_metrics
from tinyacl.utils.seed import create_run_dir, get_device, set_seed


def _load_ckpt_strict_backbone(backbone: torch.nn.Module, ckpt_path: Path) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    model_sd = backbone.state_dict()
    filtered = {k: v for k, v in sd.items() if k in model_sd and v.shape == model_sd[k].shape and not k.startswith("fc.")}
    expected = sum(1 for k in model_sd if not k.startswith("fc."))
    if len(filtered) < max(1, int(0.9 * expected)):
        raise RuntimeError(f"Checkpoint mismatch on {ckpt_path}: loaded {len(filtered)}/{expected} keys")
    backbone.load_state_dict(filtered, strict=False)
    return ckpt


def _get_ckpt_base50_order(ckpt: dict) -> Tuple[List[int], List[int]]:
    """Recover the exact 50 base classes & 50 novel classes used during E1 CIFAR-100 B50 pretraining."""
    e1_cfg = ckpt.get("config", {})
    e1_seed = int(e1_cfg.get("seed", 42))
    n_cls = int(ckpt.get("num_classes", 100))
    n_base = int(e1_cfg.get("base_classes", 50))
    rng = np.random.default_rng(e1_seed)
    ord_arr = np.arange(n_cls)
    rng.shuffle(ord_arr)
    return ord_arr[:n_base].tolist(), ord_arr[n_base:].tolist()


@torch.no_grad()
def _extract_full_cifar100_features(
    backbone_name: str,
    ckpt_path: Path,
    w_bits: int,
    data_root: Path,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict, int]:
    """Extract deterministic normalized features once for all 50k train & 10k test CIFAR-100 images."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    wm = float(ckpt.get("config", {}).get("width_mult", 1.0 if backbone_name == "tiny_dscnn" else 0.35))
    backbone = build_backbone(backbone_name, num_classes=100, width_mult=wm)
    _load_ckpt_strict_backbone(backbone, ckpt_path)
    extractor = QuantizedFeatureExtractor(backbone, weight_bits=w_bits, act_bits=8, l2_normalize=True).to(device)
    extractor.eval()

    # Use deterministic eval transforms for reproducible feature extraction across multi-orderings
    import torchvision
    import torchvision.transforms as T

    mean, std = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)
    tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    tr_ds = torchvision.datasets.CIFAR100(root=str(data_root), train=True, download=False, transform=tf)
    te_ds = torchvision.datasets.CIFAR100(root=str(data_root), train=False, download=False, transform=tf)

    def _run_ds(ds):
        xs, ys = [], []
        non_blocking = device.type == "cuda"
        for xb, yb in make_eval_loader(ds, batch_size=512):
            xs.append(extractor(xb.to(device, non_blocking=non_blocking)).cpu())
            ys.append(yb)
        return torch.cat(xs, dim=0), torch.cat(ys, dim=0)

    F_tr, y_tr = _run_ds(tr_ds)
    F_te, y_te = _run_ds(te_ds)
    return F_tr, y_tr, F_te, y_te, ckpt, extractor.feat_dim


def _build_tensor_splits_multiorder(
    F_tr: torch.Tensor,
    y_tr: torch.Tensor,
    F_te: torch.Tensor,
    y_te: torch.Tensor,
    num_classes: int,
    num_tasks: int,
    protocol: str,
    seed: int,
    blurry_ratio: float = 0.3,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], List[Tuple[torch.Tensor, torch.Tensor]]]:
    """Build TRUE seed-dependent multi-class-ordering splits (each seed shuffles all classes!)."""
    rng = np.random.default_rng(seed)
    cls_order = np.arange(num_classes)
    rng.shuffle(cls_order)
    chunks = [c.tolist() for c in np.array_split(cls_order, num_tasks)]

    tr_by_c: Dict[int, np.ndarray] = {}
    te_by_c: Dict[int, np.ndarray] = {}
    y_tr_np = y_tr.numpy()
    y_te_np = y_te.numpy()
    for c in range(num_classes):
        tr_by_c[c] = np.where(y_tr_np == c)[0]
        te_by_c[c] = np.where(y_te_np == c)[0]

    tr_splits, te_splits = [], []
    if protocol == "cil":
        for cls_list in chunks:
            tr_idx = np.concatenate([tr_by_c[c] for c in cls_list])
            te_idx = np.concatenate([te_by_c[c] for c in cls_list])
            tr_splits.append((F_tr[tr_idx], y_tr[tr_idx]))
            te_splits.append((F_te[te_idx], y_te[te_idx]))
    elif protocol == "si_blurry":
        rng_b = np.random.default_rng(seed + 101)
        task_tr: List[List[int]] = [[] for _ in range(num_tasks)]
        for t, cls_list in enumerate(chunks):
            for c in cls_list:
                idxs = tr_by_c[c].copy()
                rng_b.shuffle(idxs)
                n_blur = int(len(idxs) * blurry_ratio)
                task_tr[t].extend(idxs[n_blur:].tolist())
                for idx in idxs[:n_blur]:
                    task_tr[int(rng_b.integers(0, num_tasks))].append(int(idx))
        for t, cls_list in enumerate(chunks):
            te_idx = np.concatenate([te_by_c[c] for c in cls_list])
            tr_splits.append((F_tr[task_tr[t]], y_tr[task_tr[t]]))
            te_splits.append((F_te[te_idx], y_te[te_idx]))
    else:
        raise ValueError(f"Unknown protocol: {protocol}")
    return tr_splits, te_splits


def _build_standard_b50_inc50_splits(
    F_tr: torch.Tensor,
    y_tr: torch.Tensor,
    F_te: torch.Tensor,
    y_te: torch.Tensor,
    base50: List[int],
    novel50: List[int],
    inc_tasks: int,
    seed: int,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], List[Tuple[torch.Tensor, torch.Tensor]]]:
    """Standard B50-Inc50: Task 0 = all 50 Base classes; Tasks 1..inc_tasks = 50 novel classes shuffled."""
    rng = np.random.default_rng(seed)
    nov = np.array(novel50, dtype=np.int64)
    rng.shuffle(nov)
    chunks = [base50] + [c.tolist() for c in np.array_split(nov, inc_tasks)]

    y_tr_np = y_tr.numpy()
    y_te_np = y_te.numpy()
    tr_splits, te_splits = [], []
    for cls_list in chunks:
        tr_idx = np.concatenate([np.where(y_tr_np == c)[0] for c in cls_list])
        te_idx = np.concatenate([np.where(y_te_np == c)[0] for c in cls_list])
        tr_splits.append((F_tr[tr_idx], y_tr[tr_idx]))
        te_splits.append((F_te[te_idx], y_te[te_idx]))
    return tr_splits, te_splits


@torch.no_grad()
def _eval_welford_detailed(
    tr_f,
    te_f,
    num_classes: int,
    rule_name: str,
    shrink_mode: str,   # 'fixed' | 'qa_oas'
    fixed_alpha: float,
    c_q: float,
    state_prec: str,
    gamma_prec: str,
    device: torch.device,
    base_set: Optional[set] = None,
) -> Dict[str, object]:
    """Exact Chan/Welford PSD evaluator logging initial Cholesky failures & retry counts."""
    D = tr_f[0][0].shape[1]
    T = len(tr_f)
    acc_mat = np.zeros((T, T), dtype=np.float64)

    S_acc = torch.zeros(D, D, device=device, dtype=torch.float32)
    C = torch.zeros(D, num_classes, device=device, dtype=torch.float32)
    counts = torch.zeros(num_classes, device=device, dtype=torch.float32)
    N_total = 0.0
    eye = torch.eye(D, device=device, dtype=torch.float32)

    init_fails = 0
    total_retries = 0
    last_alpha_oas = 0.0
    last_alpha_q = 0.0
    last_alpha_eff = 0.0
    last_cond = 1.0

    for t in range(T):
        zf = tr_f[t][0].to(device)
        yf = tr_f[t][1].to(device, dtype=torch.long)

        Y = torch.zeros(zf.shape[0], num_classes, device=device, dtype=torch.float32)
        Y.scatter_(1, yf.unsqueeze(1), 1.0)

        delta_S = torch.zeros(D, D, device=device, dtype=torch.float32)
        for c_idx in torch.unique(yf).tolist():
            mask_c = yf == c_idx
            zc = zf[mask_c]
            m_c = float(zc.shape[0])
            mean_batch = zc.mean(dim=0)
            zc_cent = zc - mean_batch.unsqueeze(0)
            delta_S = delta_S + zc_cent.T @ zc_cent
            n_old = float(counts[c_idx].item())
            if n_old > 0.0:
                mu_old = C[:, c_idx] / n_old
                diff = mean_batch - mu_old
                delta_S = delta_S + (n_old * m_c / (n_old + m_c)) * torch.outer(diff, diff)

        S_acc = quantize_tensor_fixed_point(S_acc + delta_S, precision=state_prec)
        if gamma_prec == "fp32":
            C = C + zf.T @ Y
        else:
            C = quantize_tensor_fixed_point(C + zf.T @ Y, precision=gamma_prec, block_dim=0)
        counts = counts + Y.sum(dim=0)
        N_total += float(zf.shape[0])

        S_sym = 0.5 * (S_acc + S_acc.T)
        S = S_sym / max(N_total, 1.0)

        seen_c = counts > 0
        mu_cls = torch.zeros_like(C)
        mu_cls[:, seen_c] = C[:, seen_c] / counts[seen_c].unsqueeze(0)

        qfloor = compute_quant_noise_floor(S_sym, N_total, state_prec)
        if shrink_mode == "fixed":
            alpha_oas = 0.0
            alpha_q = 0.0
            alpha_eff = float(fixed_alpha)
        elif shrink_mode == "qa_oas":
            alpha_oas = compute_oas_alpha(S, N_total)
            alpha_q = float(c_q) * qfloor
            alpha_eff = alpha_oas + alpha_q
        elif shrink_mode == "qa_cond":
            lmax = estimate_lmax_power_iter(S, iters=8)
            alpha_oas = lmax / max(float(fixed_alpha), 1.0)
            alpha_q = float(c_q) * qfloor
            alpha_eff = max(alpha_oas, alpha_q)
        else:
            raise ValueError(f"Unknown shrink_mode: {shrink_mode}")

        reg_mat = S + alpha_eff * eye
        L = None
        try:
            L = torch.linalg.cholesky(reg_mat)
        except RuntimeError:
            init_fails += 1
            jitter = max(1e-5, alpha_eff * 0.5)
            for _ in range(8):
                total_retries += 1
                try:
                    L = torch.linalg.cholesky(reg_mat + jitter * eye)
                    break
                except RuntimeError:
                    jitter *= 4.0

        W = torch.cholesky_solve(mu_cls, L) if L is not None else (torch.linalg.pinv(reg_mat) @ mu_cls)
        bias = -0.5 * (mu_cls * W).sum(dim=0)

        if t == T - 1:
            eigs = torch.linalg.eigvalsh(reg_mat)
            min_e = float(eigs.min().item())
            max_e = float(eigs.max().item())
            last_cond = (max_e / max(min_e, 1e-12)) if min_e > 0 else float("inf")
            last_alpha_oas = alpha_oas
            last_alpha_q = alpha_q
            last_alpha_eff = alpha_eff

        unseen = counts <= 0
        for j in range(t + 1):
            xte = te_f[j][0].to(device)
            logits = (xte @ W + bias.unsqueeze(0)).masked_fill(unseen.unsqueeze(0), -1e9)
            preds = logits.argmax(dim=1).cpu()
            acc_mat[t, j] = 100.0 * float((preds == te_f[j][1]).float().mean().item())

    base_acc, novel_acc = float("nan"), float("nan")
    if base_set:
        all_xte = torch.cat([x for x, _ in te_f], dim=0).to(device)
        all_yte = torch.cat([y for _, y in te_f], dim=0)
        preds = (all_xte @ W + bias.unsqueeze(0)).argmax(dim=1).cpu()
        is_base = torch.tensor([int(y) in base_set for y in all_yte.tolist()], dtype=torch.bool)
        if is_base.any():
            base_acc = 100.0 * float((preds[is_base] == all_yte[is_base]).float().mean().item())
        if (~is_base).any():
            novel_acc = 100.0 * float((preds[~is_base] == all_yte[~is_base]).float().mean().item())

    cl = compute_cl_metrics(acc_mat)
    return {
        "rule": rule_name,
        "state_prec": state_prec,
        "aia": round(cl.avg_incremental_acc, 2),
        "last_acc": round(cl.last_avg_acc, 2),
        "forgetting": round(cl.avg_forgetting, 2),
        "base50_acc": round(base_acc, 2) if np.isfinite(base_acc) else "N/A",
        "novel50_acc": round(novel_acc, 2) if np.isfinite(novel_acc) else "N/A",
        "init_fail_cnt": init_fails,
        "num_tasks": T,
        "total_retries": total_retries,
        "alpha_oas": f"{last_alpha_oas:.2e}",
        "alpha_quant": f"{last_alpha_q:.2e}",
        "alpha_eff": f"{last_alpha_eff:.2e}",
        "cond": round(last_cond, 1) if np.isfinite(last_cond) else "INF",
    }


@torch.no_grad()
def _eval_module_cl(
    model_cls,
    kwargs: dict,
    tr_f,
    te_f,
    device: torch.device,
    base_set: Optional[set] = None,
) -> Dict[str, object]:
    T = len(tr_f)
    acc_mat = np.zeros((T, T), dtype=np.float64)
    learner = model_cls(**kwargs).to(device)
    for t in range(T):
        learner.fit_task(tr_f[t][0].to(device), tr_f[t][1].to(device))
        for j in range(t + 1):
            preds = learner.predict(te_f[j][0].to(device)).argmax(dim=1).cpu()
            acc_mat[t, j] = 100.0 * float((preds == te_f[j][1]).float().mean().item())

    base_acc, novel_acc = float("nan"), float("nan")
    if base_set:
        all_xte = torch.cat([x for x, _ in te_f], dim=0).to(device)
        all_yte = torch.cat([y for _, y in te_f], dim=0)
        preds = learner.predict(all_xte).argmax(dim=1).cpu()
        is_base = torch.tensor([int(y) in base_set for y in all_yte.tolist()], dtype=torch.bool)
        if is_base.any():
            base_acc = 100.0 * float((preds[is_base] == all_yte[is_base]).float().mean().item())
        if (~is_base).any():
            novel_acc = 100.0 * float((preds[~is_base] == all_yte[~is_base]).float().mean().item())

    cl = compute_cl_metrics(acc_mat)
    init_fails = int(getattr(learner, "init_chol_failures", 0))
    return {
        "aia": round(cl.avg_incremental_acc, 2),
        "last_acc": round(cl.last_avg_acc, 2),
        "forgetting": round(cl.avg_forgetting, 2),
        "base50_acc": round(base_acc, 2) if np.isfinite(base_acc) else "N/A",
        "novel50_acc": round(novel_acc, 2) if np.isfinite(novel_acc) else "N/A",
        "init_fail_cnt": init_fails,
        "num_tasks": T,
    }


@torch.no_grad()
def _eval_qrls_baseline(
    tr_f,
    te_f,
    D: int,
    K: int,
    proj_type: str,
    M: int,
    solver_type: str,
    rank: int,
    seed: int,
    device: torch.device,
    base_set: Optional[set] = None,
) -> Dict[str, object]:
    T = len(tr_f)
    acc_mat = np.zeros((T, T), dtype=np.float64)
    rp = SeedRP(D, M, proj_type=proj_type, seed=seed + 2463534242).to(device)
    head = LowRankQRLS(
        QRLSConfig(
            feat_dim=rp.out_dim,
            num_classes=K,
            solver_type=solver_type,
            state_precision="q15",
            compute_precision="fp32",
            gamma_precision="q7",
            ridge_lambda=1.0,
            rank=rank,
        )
    ).to(device)
    seen = torch.zeros(K, dtype=torch.bool, device=device)
    for t in range(T):
        zf = rp(tr_f[t][0].to(device))
        yf = tr_f[t][1].to(device, dtype=torch.long)
        seen[yf] = True
        for start in range(0, zf.shape[0], 128):
            head.update_batch(zf[start : start + 128], yf[start : start + 128])
        for j in range(t + 1):
            logits = head(rp(te_f[j][0].to(device))).masked_fill(~seen.unsqueeze(0), -1e9)
            preds = logits.argmax(dim=1).cpu()
            acc_mat[t, j] = 100.0 * float((preds == te_f[j][1]).float().mean().item())

    base_acc, novel_acc = float("nan"), float("nan")
    if base_set:
        all_xte = torch.cat([x for x, _ in te_f], dim=0).to(device)
        all_yte = torch.cat([y for _, y in te_f], dim=0)
        preds = head(rp(all_xte)).masked_fill(~seen.unsqueeze(0), -1e9).argmax(dim=1).cpu()
        is_base = torch.tensor([int(y) in base_set for y in all_yte.tolist()], dtype=torch.bool)
        if is_base.any():
            base_acc = 100.0 * float((preds[is_base] == all_yte[is_base]).float().mean().item())
        if (~is_base).any():
            novel_acc = 100.0 * float((preds[~is_base] == all_yte[~is_base]).float().mean().item())

    cl = compute_cl_metrics(acc_mat)
    return {
        "aia": round(cl.avg_incremental_acc, 2),
        "last_acc": round(cl.last_avg_acc, 2),
        "forgetting": round(cl.avg_forgetting, 2),
        "base50_acc": round(base_acc, 2) if np.isfinite(base_acc) else "N/A",
        "novel50_acc": round(novel_acc, 2) if np.isfinite(novel_acc) else "N/A",
        "init_fail_cnt": 0,
        "num_tasks": T,
    }


def _save_csv(rows: List[Dict[str, object]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _aggregate(rows: List[Dict[str, object]], key_fields: Tuple[str, ...]) -> List[Dict[str, object]]:
    groups: Dict[tuple, List[Dict[str, object]]] = {}
    for r in rows:
        k = tuple(r[f] for f in key_fields)
        groups.setdefault(k, []).append(r)

    summary = []
    for k, items in groups.items():
        out = {f: v for f, v in zip(key_fields, k)}
        for m in ("aia", "last_acc", "forgetting"):
            vals = [float(x[m]) for x in items]
            out[f"{m}_mean"] = round(float(np.mean(vals)), 2)
            out[f"{m}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 2)
        for opt_m in ("base50_acc", "novel50_acc"):
            vals = [float(x[opt_m]) for x in items if x.get(opt_m, "N/A") != "N/A"]
            out[f"{opt_m}_mean"] = round(float(np.mean(vals)), 2) if vals else "N/A"
        if "init_fail_cnt" in items[0]:
            f_sum = sum(int(x["init_fail_cnt"]) for x in items)
            t_sum = sum(int(x["num_tasks"]) for x in items)
            out["init_fail_total"] = f"{f_sum}/{t_sum}"
        if "total_retries" in items[0]:
            out["retries_total"] = sum(int(x["total_retries"]) for x in items)
        out["n_seeds"] = len(items)
        summary.append(out)
    return summary


# ==============================================================================
# STAGE R-P1-1: Decisive OAS-only (c_q=0) & c_q Sensitivity + 3-Seed Audio E4
# ==============================================================================
def run_stage_p1_1_oas(args, out_dir: Path, device: torch.device) -> None:
    print("\n" + "=" * 76)
    print("[R-P1-1] Decisive OAS-only (c_q=0) vs QA-OAS Sensitivity + 3-Seed Audio E4")
    print("=" * 76)
    seeds = args.seeds
    precs = ["fp32", "q15", "q12", "q10", "q7_global"]
    rules = [
        ("Naive_a2e-5", "fixed", 2e-5, 0.0),
        ("Fixed_SLDA_1e-4", "fixed", 1e-4, 0.0),
        ("OAS_only_cq0", "qa_oas", 0.0, 0.0),
        ("QA-OAS_cq0.5", "qa_oas", 0.0, 0.5),
        ("QA-OAS_cq1.0", "qa_oas", 0.0, 1.0),
        ("QA-OAS_cq2.0", "qa_oas", 0.0, 2.0),
        ("QA-OAS_cq4.0", "qa_oas", 0.0, 4.0),
    ]

    raw_rows: List[Dict[str, object]] = []

    # 1. Vision scenarios (W8 & W4, 3 distinct multi-orderings!)
    vision_jobs = [
        ("vision_mv2_50ov", "mobilenetv2_tiny", Path(args.ckpt_mv2_c100), [8, 4]),
        ("vision_dscnn_zero", "tiny_dscnn", Path(args.ckpt_dscnn_c10), [8, 4]),
    ]
    for scen, bb_name, ckpt_p, wb_list in vision_jobs:
        if not ckpt_p.exists():
            print(f"[WARN] Skipping {scen}: missing {ckpt_p}")
            continue
        for wb in wb_list:
            F_tr, y_tr, F_te, y_te, _, _ = _extract_full_cifar100_features(bb_name, ckpt_p, wb, Path(args.data_root), device)
            for proto in ("cil", "si_blurry"):
                for seed in seeds:
                    tr_f, te_f = _build_tensor_splits_multiorder(F_tr, y_tr, F_te, y_te, 100, 10, proto, seed)
                    for prec in precs:
                        g_prec = "fp32" if prec == "fp32" else "q7"
                        for r_name, s_mode, f_a, cq in rules:
                            res = _eval_welford_detailed(tr_f, te_f, 100, r_name, s_mode, f_a, cq, prec, g_prec, device)
                            res.update({"scenario": scen, "w_bits": wb, "protocol": proto, "seed": seed})
                            raw_rows.append(res)

    # 2. Audio KWS Zero-Overlap (expanded to 3 seeds!)
    if args.ckpt_kws and Path(args.ckpt_kws).exists():
        X_tr, y_tr_k, X_te, y_te_k, _ = load_or_build_kws_dataset(Path(args.data_root), device, synthetic_audio=False, seed=42)
        bb_kws = build_backbone("tiny_dscnn", num_classes=35, width_mult=1.0)
        kws_ckpt = _load_ckpt_strict_backbone(bb_kws, Path(args.ckpt_kws))
        ext_kws = QuantizedFeatureExtractor(bb_kws, weight_bits=8, act_bits=8, l2_normalize=True).to(device)
        F_tr_k = extract_tensor_features(ext_kws, X_tr, device)
        F_te_k = extract_tensor_features(ext_kws, X_te, device)
        base15_ids = kws_ckpt.get("base_classes", [])
        if not base15_ids:
            rng_k = np.random.default_rng(42)
            perm_k = np.arange(35)
            rng_k.shuffle(perm_k)
            base15_ids = sorted(perm_k[:15].tolist())
        novel20_ids = sorted([i for i in range(35) if i not in set(base15_ids)])

        for proto in ("cil", "si_blurry"):
            for seed in seeds:
                tr_f, te_f, K = make_kws_task_splits(F_tr_k, y_tr_k, F_te_k, y_te_k, novel20_ids, 4, proto, seed)
                for prec in precs:
                    g_prec = "fp32" if prec == "fp32" else "q7"
                    for r_name, s_mode, f_a, cq in rules:
                        res = _eval_welford_detailed(tr_f, te_f, K, r_name, s_mode, f_a, cq, prec, g_prec, device)
                        res.update({"scenario": "audio_kws_zero", "w_bits": 8, "protocol": proto, "seed": seed})
                        raw_rows.append(res)

    summary = _aggregate(raw_rows, ("scenario", "w_bits", "protocol", "state_prec", "rule"))
    _save_csv(raw_rows, out_dir / "p1_1_oas_ablation_raw.csv")
    _save_csv(summary, out_dir / "p1_1_oas_ablation_summary.csv")

    print("\n--- [R-P1-1 KEY VERDICT: OAS_only (c_q=0) vs QA-OAS (c_q=2) at Q10 & Q7 (W8 CIL)] ---")
    for r in summary:
        if r["w_bits"] == 8 and r["protocol"] == "cil" and r["state_prec"] in ("q15", "q10", "q7_global"):
            if r["rule"] in ("Naive_a2e-5", "Fixed_SLDA_1e-4", "OAS_only_cq0", "QA-OAS_cq1.0", "QA-OAS_cq2.0", "QA-OAS_cq4.0"):
                print(
                    f"  {r['scenario']:18s} | {r['state_prec']:9s} | {r['rule']:16s} | "
                    f"Last={r['last_acc_mean']:5.2f}+/-{r['last_acc_std']:4.2f}% | "
                    f"InitFail={r['init_fail_total']:>5s} | Retries={r['retries_total']}"
                )


# ==============================================================================
# STAGE R-P1-2 & R-P1-4: Deep SLDA + FeCAM + True Multi-Ordering + Std B50-Inc50
# ==============================================================================
def _run_method_suite(
    tr_f,
    te_f,
    D: int,
    K: int,
    seed: int,
    device: torch.device,
    base_set: Optional[set] = None,
) -> List[Tuple[str, Dict[str, object]]]:
    specs = [
        ("O-FSCIL_Proto_INT8", lambda: _eval_module_cl(OFSCILPrototypeCL, {"feat_dim": D, "num_classes": K, "proto_precision": "q7"}, tr_f, te_f, device, base_set)),
        ("SeedRP512_CORE-ACL_r32", lambda: _eval_qrls_baseline(tr_f, te_f, D, K, "rademacher_seed", 512, "core_acl", 32, seed, device, base_set)),
        ("Raw_Ridge_M=D_Q15", lambda: _eval_qrls_baseline(tr_f, te_f, D, K, "none", D, "full_cholesky", 32, seed, device, base_set)),
        ("DeepSLDA_Fixed_FP32", lambda: _eval_module_cl(DeepSLDACL, {"feat_dim": D, "num_classes": K, "shrinkage": 1e-4, "plastic": False, "cov_precision": "fp32", "proto_precision": "fp32"}, tr_f, te_f, device, base_set)),
        ("DeepSLDA_Plastic_FP32", lambda: _eval_module_cl(DeepSLDACL, {"feat_dim": D, "num_classes": K, "shrinkage": 1e-4, "plastic": True, "cov_precision": "fp32", "proto_precision": "fp32"}, tr_f, te_f, device, base_set)),
        ("DeepSLDA_Plastic_Q15Q7", lambda: _eval_module_cl(DeepSLDACL, {"feat_dim": D, "num_classes": K, "shrinkage": 1e-4, "plastic": True, "cov_precision": "q15", "proto_precision": "q7"}, tr_f, te_f, device, base_set)),
        ("DeepSLDA_Plastic_Q7Q7", lambda: _eval_module_cl(DeepSLDACL, {"feat_dim": D, "num_classes": K, "shrinkage": 1e-4, "plastic": True, "cov_precision": "q7_global", "proto_precision": "q7"}, tr_f, te_f, device, base_set)),
        ("FeCAM_Shared_FP32", lambda: _eval_module_cl(FeCAMCL, {"feat_dim": D, "num_classes": K, "tukey_beta": 0.5, "per_class_cov": False}, tr_f, te_f, device, base_set)),
        ("FeCAM_PerClass_OOM", lambda: _eval_module_cl(FeCAMCL, {"feat_dim": D, "num_classes": K, "tukey_beta": 0.5, "per_class_cov": True}, tr_f, te_f, device, base_set)),
        ("TinyACL_v3_QA-OAS_Q15Q7", lambda: _eval_welford_detailed(tr_f, te_f, K, "QA-OAS_Q15Q7", "qa_oas", 0.0, 2.0, "q15", "q7", device, base_set)),
        ("TinyACL_v3_QA-OAS_Q15Q15", lambda: _eval_welford_detailed(tr_f, te_f, K, "QA-OAS_Q15Q15", "qa_oas", 0.0, 2.0, "q15", "q15", device, base_set)),
        ("TinyACL_v3_FP32_Ref", lambda: _eval_welford_detailed(tr_f, te_f, K, "FP32_Ref", "qa_oas", 0.0, 0.0, "fp32", "fp32", device, base_set)),
    ]
    return [(name, fn()) for name, fn in specs]


def run_stage_p1_2_baselines(args, out_dir: Path, device: torch.device) -> None:
    print("\n" + "=" * 76)
    print("[R-P1-2 & R-P1-4] Deep SLDA + FeCAM + Vision True Multi-Order + Std B50-Inc50 + KWS")
    print("=" * 76)
    seeds = args.seeds

    # (A) Vision 2x2 True Multi-Ordering
    vis_raw: List[Dict[str, object]] = []
    std_raw: List[Dict[str, object]] = []
    vis_jobs = [
        ("mv2_50ov", "mobilenetv2_tiny", Path(args.ckpt_mv2_c100), True),
        ("dscnn_50ov", "tiny_dscnn", Path(args.ckpt_dscnn_c100), True),
        ("mv2_zero", "mobilenetv2_tiny", Path(args.ckpt_mv2_c10), False),
        ("dscnn_zero", "tiny_dscnn", Path(args.ckpt_dscnn_c10), False),
    ]
    for tag, bb_name, ckpt_p, is_b50 in vis_jobs:
        if not ckpt_p.exists():
            print(f"[WARN] Skipping {tag}: missing {ckpt_p}")
            continue
        F_tr, y_tr, F_te, y_te, ckpt, D = _extract_full_cifar100_features(bb_name, ckpt_p, 8, Path(args.data_root), device)
        base50, novel50 = _get_ckpt_base50_order(ckpt) if is_b50 else ([], [])
        base_set = set(base50) if is_b50 else None

        # Multi-ordering 10-task CIL & Si-Blurry
        for proto in ("cil", "si_blurry"):
            for seed in seeds:
                set_seed(seed)
                tr_f, te_f = _build_tensor_splits_multiorder(F_tr, y_tr, F_te, y_te, 100, 10, proto, seed)
                for mname, res in _run_method_suite(tr_f, te_f, D, 100, seed, device, base_set):
                    vis_raw.append({
                        "scenario": tag, "protocol": proto, "seed": seed, "method": mname,
                        "aia": res["aia"], "last_acc": res["last_acc"], "forgetting": res["forgetting"],
                        "base50_acc": res["base50_acc"], "novel50_acc": res["novel50_acc"],
                        "init_fail_cnt": res["init_fail_cnt"], "num_tasks": res["num_tasks"],
                    })

        # Standard B50-Inc50 (Task 0 = all 50 Base classes, followed by 10x5 novel tasks)
        if is_b50:
            for seed in seeds:
                set_seed(seed)
                tr_f, te_f = _build_standard_b50_inc50_splits(F_tr, y_tr, F_te, y_te, base50, novel50, 10, seed)
                for mname, res in _run_method_suite(tr_f, te_f, D, 100, seed, device, base_set):
                    std_raw.append({
                        "scenario": f"{tag}_std_b50inc50", "protocol": "std_b50_inc50", "seed": seed, "method": mname,
                        "aia": res["aia"], "last_acc": res["last_acc"], "forgetting": res["forgetting"],
                        "base50_acc": res["base50_acc"], "novel50_acc": res["novel50_acc"],
                        "init_fail_cnt": res["init_fail_cnt"], "num_tasks": res["num_tasks"],
                    })

    vis_sum = _aggregate(vis_raw, ("scenario", "protocol", "method"))
    std_sum = _aggregate(std_raw, ("scenario", "protocol", "method"))
    _save_csv(vis_raw, out_dir / "p1_2_vision_multiorder_raw.csv")
    _save_csv(vis_sum, out_dir / "p1_2_vision_multiorder_summary.csv")
    _save_csv(std_raw, out_dir / "p1_2_vision_std_b50inc50_raw.csv")
    _save_csv(std_sum, out_dir / "p1_2_vision_std_b50inc50_summary.csv")

    print("\n--- [R-P1-2/4 VISION MULTI-ORDER SUMMARY (CIL, 3 Distinct Class Orders)] ---")
    for r in vis_sum:
        if r["protocol"] == "cil":
            print(
                f"  {r['scenario']:12s} | {r['method']:25s} | "
                f"AIA={r['aia_mean']:5.2f}+/-{r['aia_std']:4.2f} | "
                f"Last={r['last_acc_mean']:5.2f}+/-{r['last_acc_std']:4.2f} | Fail={r['init_fail_total']}"
            )

    print("\n--- [R-P1-4 STANDARD B50-INC50 SUMMARY (T0=50 Base + 10x5 Novel, 3 Orders)] ---")
    for r in std_sum:
        print(
            f"  {r['scenario']:24s} | {r['method']:25s} | "
            f"AIA={r['aia_mean']:5.2f}+/-{r['aia_std']:4.2f} | "
            f"Last={r['last_acc_mean']:5.2f}+/-{r['last_acc_std']:4.2f} | "
            f"B50={r['base50_acc_mean']} | N50={r['novel50_acc_mean']}"
        )

    # (C) Audio KWS with Deep SLDA & FeCAM
    if args.ckpt_kws and Path(args.ckpt_kws).exists():
        kws_raw: List[Dict[str, object]] = []
        X_tr, y_tr_k, X_te, y_te_k, _ = load_or_build_kws_dataset(Path(args.data_root), device, synthetic_audio=False, seed=42)
        bb_kws = build_backbone("tiny_dscnn", num_classes=35, width_mult=1.0)
        kws_ckpt = _load_ckpt_strict_backbone(bb_kws, Path(args.ckpt_kws))
        ext_kws = QuantizedFeatureExtractor(bb_kws, weight_bits=8, act_bits=8, l2_normalize=True).to(device)
        F_tr_k = extract_tensor_features(ext_kws, X_tr, device)
        F_te_k = extract_tensor_features(ext_kws, X_te, device)
        D = ext_kws.feat_dim

        base15_ids = kws_ckpt.get("base_classes", [])
        if not base15_ids:
            rng_k = np.random.default_rng(42)
            perm_k = np.arange(35)
            rng_k.shuffle(perm_k)
            base15_ids = sorted(perm_k[:15].tolist())
        novel20_ids = sorted([i for i in range(35) if i not in set(base15_ids)])

        for scen, cls_ids, n_tasks in [("kws_all35", list(range(35)), 7), ("kws_zero20", novel20_ids, 4)]:
            for proto in ("cil", "si_blurry"):
                for seed in seeds:
                    set_seed(seed)
                    tr_f, te_f, K = make_kws_task_splits(F_tr_k, y_tr_k, F_te_k, y_te_k, cls_ids, n_tasks, proto, seed)
                    for mname, res in _run_method_suite(tr_f, te_f, D, K, seed, device, None):
                        kws_raw.append({
                            "scenario": scen, "protocol": proto, "seed": seed, "method": mname,
                            "aia": res["aia"], "last_acc": res["last_acc"], "forgetting": res["forgetting"],
                            "init_fail_cnt": res["init_fail_cnt"], "num_tasks": res["num_tasks"],
                        })
        kws_sum = _aggregate(kws_raw, ("scenario", "protocol", "method"))
        _save_csv(kws_raw, out_dir / "p1_2_kws_slda_fecam_raw.csv")
        _save_csv(kws_sum, out_dir / "p1_2_kws_slda_fecam_summary.csv")

        print("\n--- [R-P1-2 AUDIO KWS WITH DEEP SLDA & FECAM (3 Seeds)] ---")
        for r in kws_sum:
            print(
                f"  {r['scenario']:10s} | {r['protocol']:9s} | {r['method']:25s} | "
                f"AIA={r['aia_mean']:5.2f}+/-{r['aia_std']:4.2f} | "
                f"Last={r['last_acc_mean']:5.2f}+/-{r['last_acc_std']:4.2f} | Fail={r['init_fail_total']}"
            )


# ==============================================================================
# STAGE R-P1-3: Audio KWS Raw Ridge Collapse Root-Cause Diagnosis
# ==============================================================================
@torch.no_grad()
def _eval_ridge_diag(
    tr_f,
    te_f,
    K: int,
    lam: float,
    variant: str,  # 'raw_fp32' | 'raw_q15' | 'cos_head_q15' | 'balanced_q15'
    device: torch.device,
) -> Dict[str, object]:
    D = tr_f[0][0].shape[1]
    T = len(tr_f)
    acc_mat = np.zeros((T, T), dtype=np.float64)
    A = torch.zeros(D, D, device=device, dtype=torch.float32)
    C = torch.zeros(D, K, device=device, dtype=torch.float32)
    counts = torch.zeros(K, device=device, dtype=torch.float32)
    eye = torch.eye(D, device=device, dtype=torch.float32)
    state_prec = "fp32" if variant == "raw_fp32" else "q15"
    gamma_prec = "fp32" if variant == "raw_fp32" else "q7"

    for t in range(T):
        zf = tr_f[t][0].to(device)
        yf = tr_f[t][1].to(device, dtype=torch.long)
        if variant == "balanced_q15":
            # Weight each sample inversely by class count in batch to neutralize class imbalance
            dA = torch.zeros(D, D, device=device, dtype=torch.float32)
            dC = torch.zeros(D, K, device=device, dtype=torch.float32)
            for c_i in torch.unique(yf).tolist():
                zc = zf[yf == c_i]
                w = 100.0 / float(zc.shape[0])  # normalize each class to 100 effective samples
                dA = dA + w * (zc.T @ zc)
                dC[:, c_i] += w * zc.sum(dim=0)
                counts[c_i] += float(zc.shape[0])
            A = quantize_tensor_fixed_point(A + dA, precision="q15")
            C = quantize_tensor_fixed_point(C + dC, precision="q7", block_dim=0)
        else:
            Y = torch.zeros(zf.shape[0], K, device=device, dtype=torch.float32)
            Y.scatter_(1, yf.unsqueeze(1), 1.0)
            A = quantize_tensor_fixed_point(A + zf.T @ zf, precision=state_prec)
            C = quantize_tensor_fixed_point(C + zf.T @ Y, precision=gamma_prec, block_dim=0)
            counts = counts + Y.sum(dim=0)

        reg = 0.5 * (A + A.T) + float(lam) * eye
        try:
            L = torch.linalg.cholesky(reg)
            W = torch.cholesky_solve(C, L)
        except RuntimeError:
            W = torch.linalg.pinv(reg) @ C
        if variant == "cos_head_q15":
            W = F.normalize(W, p=2, dim=0)

        unseen = counts <= 0
        for j in range(t + 1):
            logits = (te_f[j][0].to(device) @ W).masked_fill(unseen.unsqueeze(0), -1e9)
            preds = logits.argmax(dim=1).cpu()
            acc_mat[t, j] = 100.0 * float((preds == te_f[j][1]).float().mean().item())

    cl = compute_cl_metrics(acc_mat)
    return {
        "aia": round(cl.avg_incremental_acc, 2),
        "last_acc": round(cl.last_avg_acc, 2),
        "forgetting": round(cl.avg_forgetting, 2),
    }


def run_stage_p1_3_kws_ridge(args, out_dir: Path, device: torch.device) -> None:
    print("\n" + "=" * 76)
    print("[R-P1-3] Audio KWS Raw Ridge Collapse Root-Cause Diagnosis (Lambda / Norm / Balance)")
    print("=" * 76)
    if not args.ckpt_kws or not Path(args.ckpt_kws).exists():
        print(f"[WARN] Skipping R-P1-3: missing {args.ckpt_kws}")
        return

    X_tr, y_tr_k, X_te, y_te_k, _ = load_or_build_kws_dataset(Path(args.data_root), device, synthetic_audio=False, seed=42)
    bb_kws = build_backbone("tiny_dscnn", num_classes=35, width_mult=1.0)
    kws_ckpt = _load_ckpt_strict_backbone(bb_kws, Path(args.ckpt_kws))
    ext_kws = QuantizedFeatureExtractor(bb_kws, weight_bits=8, act_bits=8, l2_normalize=True).to(device)
    F_tr_k = extract_tensor_features(ext_kws, X_tr, device)
    F_te_k = extract_tensor_features(ext_kws, X_te, device)

    base15_ids = kws_ckpt.get("base_classes", [])
    if not base15_ids:
        rng_k = np.random.default_rng(42)
        perm_k = np.arange(35)
        rng_k.shuffle(perm_k)
        base15_ids = sorted(perm_k[:15].tolist())
    novel20_ids = sorted([i for i in range(35) if i not in set(base15_ids)])

    raw_rows: List[Dict[str, object]] = []
    for scen, cls_ids, n_tasks in [("kws_all35", list(range(35)), 7), ("kws_zero20", novel20_ids, 4)]:
        for proto in ("cil", "si_blurry"):
            for seed in args.seeds:
                tr_f, te_f, K = make_kws_task_splits(F_tr_k, y_tr_k, F_te_k, y_te_k, cls_ids, n_tasks, proto, seed)
                for variant in ("raw_fp32", "raw_q15", "cos_head_q15", "balanced_q15"):
                    for lam in (0.01, 0.1, 1.0, 10.0, 100.0, 500.0):
                        res = _eval_ridge_diag(tr_f, te_f, K, lam, variant, device)
                        raw_rows.append({
                            "scenario": scen, "protocol": proto, "seed": seed,
                            "variant": variant, "lambda": lam, **res,
                        })
                # TinyACL reference
                ref = _eval_welford_detailed(tr_f, te_f, K, "TinyACL_QA-OAS_Q15Q7", "qa_oas", 0.0, 2.0, "q15", "q7", device)
                raw_rows.append({
                    "scenario": scen, "protocol": proto, "seed": seed,
                    "variant": "TinyACL_QA-OAS_Q15Q7", "lambda": 0.0,
                    "aia": ref["aia"], "last_acc": ref["last_acc"], "forgetting": ref["forgetting"],
                })

    summary = _aggregate(raw_rows, ("scenario", "protocol", "variant", "lambda"))
    _save_csv(raw_rows, out_dir / "p1_3_kws_ridge_diag_raw.csv")
    _save_csv(summary, out_dir / "p1_3_kws_ridge_diag_summary.csv")

    print("\n--- [R-P1-3 AUDIO RAW RIDGE DIAGNOSIS (kws_all35 CIL, 3 Seeds)] ---")
    for r in summary:
        if r["scenario"] == "kws_all35" and r["protocol"] == "cil":
            print(
                f"  {r['variant']:22s} | lam={str(r['lambda']):>5s} | "
                f"AIA={r['aia_mean']:5.2f}+/-{r['aia_std']:4.2f} | "
                f"Last={r['last_acc_mean']:5.2f}+/-{r['last_acc_std']:4.2f}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="TinyACL v3.0 Phase P1 Rectification Suite.")
    parser.add_argument("--stage", type=str, default="all", choices=["all", "p1_1_oas", "p1_2_baselines", "p1_3_kws_ridge", "smoke"])
    parser.add_argument("--data-root", type=str, default=str(ROOT / "base-session" / "dataset"))
    parser.add_argument("--ckpt-mv2-c100", type=str, required=False, default="")
    parser.add_argument("--ckpt-dscnn-c100", type=str, required=False, default="")
    parser.add_argument("--ckpt-mv2-c10", type=str, required=False, default="")
    parser.add_argument("--ckpt-dscnn-c10", type=str, required=False, default="")
    parser.add_argument("--ckpt-kws", type=str, required=False, default="")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--out-dir", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = get_device(args.device)
    out_dir = Path(args.out_dir) if args.out_dir else create_run_dir(ROOT / "results", "p1_rectification", tag=args.stage)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[P1] Device={device} | Stage={args.stage} | Seeds={args.seeds} | OutDir={out_dir}")

    if args.stage == "smoke":
        # Ultra-fast synthetic smoke test verifying all new baselines & evaluators run error-free
        torch.manual_seed(42)
        D, K, T = 32, 20, 4
        tr_f, te_f = [], []
        centers = F.normalize(torch.randn(K, D), p=2, dim=1)
        for t in range(T):
            cs = list(range(t * 5, (t + 1) * 5))
            xs = torch.cat([F.normalize((centers[c] + 0.25 * torch.randn(40, D)).clamp(min=0.0), p=2, dim=1) for c in cs])
            ys = torch.cat([torch.full((40,), c, dtype=torch.long) for c in cs])
            tr_f.append((xs, ys))
            xte = torch.cat([F.normalize((centers[c] + 0.25 * torch.randn(15, D)).clamp(min=0.0), p=2, dim=1) for c in cs])
            yte = torch.cat([torch.full((15,), c, dtype=torch.long) for c in cs])
            te_f.append((xte, yte))
        for mname, res in _run_method_suite(tr_f, te_f, D, K, 42, device, set(range(10))):
            print(f"  [SMOKE] {mname:25s} | AIA={res['aia']:5.2f} | Last={res['last_acc']:5.2f} | Fail={res['init_fail_cnt']}")
        for rname, smode, fa, cq in [("OAS_only_cq0", "qa_oas", 0.0, 0.0), ("QA-OAS_cq2", "qa_oas", 0.0, 2.0)]:
            r = _eval_welford_detailed(tr_f, te_f, K, rname, smode, fa, cq, "q7_global", "q7", device)
            print(f"  [SMOKE-E4] {rname:16s} | Last={r['last_acc']:5.2f} | InitFail={r['init_fail_cnt']}/{r['num_tasks']} | alpha_oas={r['alpha_oas']} | alpha_q={r['alpha_quant']}")
        rd = _eval_ridge_diag(tr_f, te_f, K, 1.0, "balanced_q15", device)
        print(f"  [SMOKE-RIDGE] balanced_q15 Last={rd['last_acc']:5.2f}")
        print("[P1] SMOKE TEST PASS!")
        return

    if args.stage in ("all", "p1_1_oas"):
        run_stage_p1_1_oas(args, out_dir, device)
    if args.stage in ("all", "p1_2_baselines"):
        run_stage_p1_2_baselines(args, out_dir, device)
    if args.stage in ("all", "p1_3_kws_ridge"):
        run_stage_p1_3_kws_ridge(args, out_dir, device)

    print(f"\n[P1] All requested stages completed! Results saved to: {out_dir}")


if __name__ == "__main__":
    main()
