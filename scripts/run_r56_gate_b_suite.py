"""Gate R56-B + R56-A5 Unified Deterministic Rectification Experiment Suite.

Closes ALL Round 5 & Round 6 P0 computational, theoretical, attribution, and statistical items
with zero cloud GPU dependency and bit-deterministic CPU IEEE-754 FP32/FP64 linear algebra:

  1. [R56-A5] Full-100-class `Last` (N=10,000) paired exact McNemar + 10k Bootstrap 95% CI
     for `std_b50_inc50` (MV2-Tiny & Tiny-DSCNN), matching Table 4's `Last` column endpoint
     -> `results_summary/r56_std_b50_last_paired_significance.csv`

  2. [R56-B1] Extended 9-point Fixed-Shrinkage sweep eps in {1e-6, 5e-6, 2e-5, 1e-4, 3e-4,
     1e-3, 3e-3, 1e-2, 3e-2} + leak-free `Deep SLDA (base-CV-tuned eps)` strong baseline +
     actual shrinkage magnitude audit (alpha_oas, alpha_quant_single, alpha_quant_cum, eps_cv)
     -> `results_summary/r56_fixed_shrink_extended_summary.csv`
     -> `results_summary/r56_slda_base_cv_summary.csv`
     -> `results_summary/r56_alpha_magnitude_audit.csv`

  3. [R56-B2] A8 Upgraded to P0: Exact quantization error decomposition E_b = Sigma_q - Sigma_fp32
     (single-shot vs T-step cumulative requantization vs true Sigma_fp32 rank deficiency) across
     all 10 tracks x 3 seeds x 4 quantized precisions (1,056 solves) + cumulative bound
     alpha_quant_cum = sqrt(D/3) * sqrt(sum_t Delta_{S,t}^2) / N (+4 B MCU scalar) + micro-batch
     streaming requantization stress test
     -> `results_summary/r56_a8_spectral_audit.csv`
     -> `results_summary/r56_a8_microbatch_audit.csv`

  4. [R56-B3] Controlled synthetic sqrt(D) dimension scaling (D in {64, 128, 192, 256, 384}) +
     fine-grid 10-fold LOTO & 2-fold cross-modality CV over {0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 4.0}
     for both single-shot and cumulative Wigner bounds
     -> `results_summary/r56_dim_scaling_audit.csv`
     -> `results_summary/r56_cq_fine_cv.csv`

  5. [R56-B4] Single-environment deterministic CPU IEEE-754 re-run of full 10-track ablation
     (OAS-only, Wigner-only, QA-OAS, QA-OAS-Cum) verifying strict failure monotonicity +
     condition number kappa(Sigma_q + alpha*I) & spectral safety margin lambda_min/alpha distributions
     -> `results_summary/r56_deterministic_ablation_cond.csv`
"""

from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_e0c_adaptive_shrinkage import QMAX_MAP, compute_oas_alpha, compute_quant_noise_floor
from run_kws_v3 import extract_tensor_features, load_or_build_kws_dataset, make_kws_task_splits
from run_p1_rectification import (
    _build_standard_b50_inc50_splits,
    _build_tensor_splits_multiorder,
    _extract_full_cifar100_features,
    _get_ckpt_base50_order,
    _load_ckpt_strict_backbone,
    _save_csv,
)
from run_r3_rectification import _run_paired_tests_for_split
from tinyacl.models.backbones import build_backbone
from tinyacl.models.quant_sim import QuantizedFeatureExtractor, quantize_tensor_fixed_point
from tinyacl.utils.metrics import compute_cl_metrics
from tinyacl.utils.seed import get_device, set_seed

# Disable TF32 globally for strict IEEE-754 FP32 reproducibility
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

DATA_ROOT = ROOT / "base-session" / "dataset"
SUMMARY = ROOT / "results_summary"

CKPT_MV2_C100 = ROOT / "results/e1_pretrain_cifar100/20261214_200847_mobilenetv2_tiny_cifar100/backbone_fp32.pt"
CKPT_DSCNN_C100 = ROOT / "results/e1_pretrain_cifar100/20261215_122003_tiny_dscnn_cifar100_b50/backbone_fp32.pt"
CKPT_MV2_C10 = ROOT / "results/e1_pretrain_cifar10/20261215_123559_mobilenetv2_tiny_cifar10_b0/backbone_fp32.pt"
CKPT_DSCNN_C10 = ROOT / "results/e1_pretrain_cifar10/20261215_132136_tiny_dscnn_cifar10_b0/backbone_fp32.pt"
CKPT_KWS = ROOT / "results/e2_v3_kws/20261215_150138_speech_commands_v2_tiny_dscnn/kws_tiny_dscnn_b15.pt"

EPS_GRID_9 = [1e-6, 5e-6, 2e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]


def _fmt_eps(eps: float) -> str:
    return f"Fixed_{eps:.0e}"


@torch.no_grad()
def build_trajectory(
    tr_f: List[Tuple[torch.Tensor, torch.Tensor]],
    num_classes: int,
    state_prec: str,
    gamma_prec: str = "q7",
) -> List[Dict[str, object]]:
    """Precompute exact Chan/Welford state trajectory on CPU FP32 once per (track, seed, prec).

    Also tracks exact unquantized FP32 reference scatter S_fp32 and cumulative Delta_S^2
    for A8 spectral decomposition.
    """
    D = tr_f[0][0].shape[1]
    T = len(tr_f)
    qmax = QMAX_MAP.get(state_prec.lower(), None)

    S_q_acc = torch.zeros(D, D, dtype=torch.float32)
    S_fp_acc = torch.zeros(D, D, dtype=torch.float32)
    C_q = torch.zeros(D, num_classes, dtype=torch.float32)
    C_fp = torch.zeros(D, num_classes, dtype=torch.float32)
    counts = torch.zeros(num_classes, dtype=torch.float32)
    N_total = 0.0
    sum_delta2 = 0.0

    steps: List[Dict[str, object]] = []
    for t in range(T):
        zf = tr_f[t][0].cpu().float()
        yf = tr_f[t][1].cpu().long()
        Y = torch.zeros(zf.shape[0], num_classes, dtype=torch.float32)
        Y.scatter_(1, yf.unsqueeze(1), 1.0)

        delta_S_q = torch.zeros(D, D, dtype=torch.float32)
        delta_S_fp = torch.zeros(D, D, dtype=torch.float32)
        for c_idx in torch.unique(yf).tolist():
            mask_c = yf == c_idx
            zc = zf[mask_c]
            m_c = float(zc.shape[0])
            mean_b = zc.mean(dim=0)
            zc_c = zc - mean_b.unsqueeze(0)
            within = zc_c.T @ zc_c
            delta_S_q = delta_S_q + within
            delta_S_fp = delta_S_fp + within
            n_old = float(counts[c_idx].item())
            if n_old > 0.0:
                coeff = n_old * m_c / (n_old + m_c)
                diff_q = mean_b - (C_q[:, c_idx] / n_old)
                diff_fp = mean_b - (C_fp[:, c_idx] / n_old)
                delta_S_q = delta_S_q + coeff * torch.outer(diff_q, diff_q)
                delta_S_fp = delta_S_fp + coeff * torch.outer(diff_fp, diff_fp)

        S_fp_acc = S_fp_acc + delta_S_fp
        S_pre_q = S_q_acc + delta_S_q
        if qmax is not None:
            delta_s_t = float(S_pre_q.abs().max().clamp(min=1e-12).item()) / qmax
            sum_delta2 += delta_s_t * delta_s_t
        else:
            delta_s_t = 0.0
        S_q_acc = quantize_tensor_fixed_point(S_pre_q, precision=state_prec)

        if gamma_prec == "fp32":
            C_q = C_q + zf.T @ Y
        else:
            C_q = quantize_tensor_fixed_point(C_q + zf.T @ Y, precision=gamma_prec, block_dim=0)
        C_fp = C_fp + zf.T @ Y
        counts = counts + Y.sum(dim=0)
        N_total += float(zf.shape[0])

        S_q_sym = 0.5 * (S_q_acc + S_q_acc.T)
        S_fp_sym = 0.5 * (S_fp_acc + S_fp_acc.T)
        Sigma_q = S_q_sym / max(N_total, 1.0)
        Sigma_fp = S_fp_sym / max(N_total, 1.0)

        # Single-shot quantization of exact FP32 scatter at step t
        if qmax is not None:
            S_single_q = quantize_tensor_fixed_point(S_fp_sym, precision=state_prec)
            S_single_q = 0.5 * (S_single_q + S_single_q.T)
            Sigma_single = S_single_q / max(N_total, 1.0)
        else:
            Sigma_single = Sigma_fp

        seen_c = counts > 0
        mu_cls = torch.zeros_like(C_q)
        mu_cls[:, seen_c] = C_q[:, seen_c] / counts[seen_c].unsqueeze(0)

        qfloor_single = compute_quant_noise_floor(S_q_sym, N_total, state_prec)
        qfloor_cum = (
            math.sqrt(D / 3.0) * (math.sqrt(sum_delta2) / max(N_total, 1.0))
            if qmax is not None
            else 0.0
        )
        alpha_oas = compute_oas_alpha(Sigma_q, N_total)

        steps.append({
            "t": t,
            "N_total": N_total,
            "D": D,
            "Sigma_q": Sigma_q,
            "Sigma_fp": Sigma_fp,
            "Sigma_single": Sigma_single,
            "mu_cls": mu_cls,
            "unseen": (~seen_c).clone(),
            "qfloor_single": qfloor_single,
            "qfloor_cum": qfloor_cum,
            "alpha_oas": alpha_oas,
            "delta_s_t": delta_s_t,
            "s_max": float(S_q_sym.abs().max().item()),
        })
    return steps


@torch.no_grad()
def solve_and_eval_step(
    step: Dict[str, object],
    te_f: List[Tuple[torch.Tensor, torch.Tensor]],
    alpha_eff: float,
    convex_eps: Optional[float] = None,
    compute_cond: bool = True,
) -> Dict[str, object]:
    """Solve single task step deterministically on CPU FP32 and measure Cholesky, cond, margin, acc."""
    Sigma_q: torch.Tensor = step["Sigma_q"]
    mu_cls: torch.Tensor = step["mu_cls"]
    unseen: torch.Tensor = step["unseen"]
    t: int = int(step["t"])
    D = Sigma_q.shape[0]
    eye = torch.eye(D, dtype=torch.float32)

    if convex_eps is not None:
        reg_mat = (1.0 - convex_eps) * Sigma_q + convex_eps * eye
        alpha_used = convex_eps
    else:
        reg_mat = Sigma_q + alpha_eff * eye
        alpha_used = alpha_eff

    init_fail = 0
    retries = 0
    L = None
    try:
        L = torch.linalg.cholesky(reg_mat)
    except RuntimeError:
        init_fail = 1
        jitter = max(1e-5, alpha_used * 0.5)
        for _ in range(8):
            retries += 1
            try:
                L = torch.linalg.cholesky(reg_mat + jitter * eye)
                break
            except RuntimeError:
                jitter *= 4.0

    cond_pre = float("nan")
    margin_pre = float("nan")
    lmin_pre = float("nan")
    if compute_cond:
        eigs = torch.linalg.eigvalsh(reg_mat.double())
        lmin_pre = float(eigs[0].item())
        lmax_pre = float(eigs[-1].item())
        cond_pre = (lmax_pre / lmin_pre) if lmin_pre > 0.0 else float("inf")
        margin_pre = (lmin_pre / alpha_used) if alpha_used > 0.0 else float("nan")

    W = torch.cholesky_solve(mu_cls, L) if L is not None else (torch.linalg.pinv(reg_mat) @ mu_cls)
    bias = -0.5 * (mu_cls * W).sum(dim=0)

    task_accs = []
    for j in range(t + 1):
        xte = te_f[j][0].cpu().float()
        yte = te_f[j][1].cpu()
        logits = (xte @ W + bias.unsqueeze(0)).masked_fill(unseen.unsqueeze(0), -1e9)
        preds = logits.argmax(dim=1)
        task_accs.append(100.0 * float((preds == yte).float().mean().item()))

    return {
        "init_fail": init_fail,
        "retries": retries,
        "cond_pre": cond_pre,
        "margin_pre": margin_pre,
        "lmin_pre": lmin_pre,
        "task_accs": task_accs,
    }


def eval_trajectory_rule(
    steps: List[Dict[str, object]],
    te_f: List[Tuple[torch.Tensor, torch.Tensor]],
    mode: str,
    param: float,
    compute_cond: bool = True,
) -> Dict[str, object]:
    """Evaluate a shrinkage rule across an entire precomputed trajectory."""
    T = len(steps)
    acc_mat = np.zeros((T, T), dtype=np.float64)
    init_fails = 0
    total_retries = 0
    conds: List[float] = []
    margins: List[float] = []
    lmins: List[float] = []

    for t, st in enumerate(steps):
        if mode == "fixed_convex":
            res = solve_and_eval_step(st, te_f, alpha_eff=param, convex_eps=param, compute_cond=compute_cond)
        elif mode == "oas_only":
            res = solve_and_eval_step(st, te_f, alpha_eff=float(st["alpha_oas"]), compute_cond=compute_cond)
        elif mode == "wigner_only":
            res = solve_and_eval_step(st, te_f, alpha_eff=param * float(st["qfloor_single"]), compute_cond=compute_cond)
        elif mode == "qa_oas":
            res = solve_and_eval_step(
                st, te_f, alpha_eff=float(st["alpha_oas"]) + param * float(st["qfloor_single"]), compute_cond=compute_cond
            )
        elif mode == "wigner_cum_only":
            res = solve_and_eval_step(st, te_f, alpha_eff=param * float(st["qfloor_cum"]), compute_cond=compute_cond)
        elif mode == "qa_oas_cum":
            res = solve_and_eval_step(
                st, te_f, alpha_eff=float(st["alpha_oas"]) + param * float(st["qfloor_cum"]), compute_cond=compute_cond
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")

        init_fails += int(res["init_fail"])
        total_retries += int(res["retries"])
        if compute_cond:
            conds.append(float(res["cond_pre"]))
            margins.append(float(res["margin_pre"]))
            lmins.append(float(res["lmin_pre"]))
        for j, a in enumerate(res["task_accs"]):
            acc_mat[t, j] = a

    cl = compute_cl_metrics(acc_mat)
    return {
        "aia": cl.avg_incremental_acc,
        "last_acc": cl.last_avg_acc,
        "forgetting": cl.avg_forgetting,
        "init_fail_cnt": init_fails,
        "num_tasks": T,
        "total_retries": total_retries,
        "conds": conds,
        "margins": margins,
        "lmins": lmins,
    }


# ==============================================================================
# MODULE 2B: Leak-Free 5-Fold Stratified Base-Session CV for Deep SLDA eps
# ==============================================================================
@torch.no_grad()
def select_eps_via_task0_cv(
    x0: torch.Tensor,
    y0: torch.Tensor,
    state_prec: str,
    gamma_prec: str,
    eps_grid: List[float],
    n_folds: int = 5,
    seed: int = 42,
) -> Tuple[float, float, int]:
    """Select fixed eps strictly on Task-0 training features using stratified 5-fold CV.

    Criterion: zero initial Cholesky failures across all 5 CV folds (or min fails),
    then highest mean 5-fold validation accuracy. Zero test-set leakage.
    """
    x_cpu = x0.cpu().float()
    y_cpu = y0.cpu().long()
    D = x_cpu.shape[1]
    classes = sorted(torch.unique(y_cpu).tolist())
    K_local = len(classes)
    cls_to_loc = {c: i for i, c in enumerate(classes)}
    y_loc = torch.tensor([cls_to_loc[int(c)] for c in y_cpu.tolist()], dtype=torch.long)

    rng = np.random.default_rng(seed)
    fold_ids = np.zeros(len(y_loc), dtype=np.int64)
    for c in range(K_local):
        idx = np.where(y_loc.numpy() == c)[0]
        rng.shuffle(idx)
        for pos, sample_i in enumerate(idx):
            fold_ids[sample_i] = pos % n_folds

    # Precompute quantized Sigma_q & mu_cls per fold once
    fold_stats = []
    for f in range(n_folds):
        tr_m = torch.from_numpy(fold_ids != f)
        va_m = torch.from_numpy(fold_ids == f)
        xf_tr, yf_tr = x_cpu[tr_m], y_loc[tr_m]
        xf_va, yf_va = x_cpu[va_m], y_loc[va_m]

        S_acc = torch.zeros(D, D, dtype=torch.float32)
        C = torch.zeros(D, K_local, dtype=torch.float32)
        cnt = torch.zeros(K_local, dtype=torch.float32)
        for c in range(K_local):
            zc = xf_tr[yf_tr == c]
            if zc.shape[0] == 0:
                continue
            mb = zc.mean(dim=0)
            zcc = zc - mb.unsqueeze(0)
            S_acc = S_acc + zcc.T @ zcc
            C[:, c] = zc.sum(dim=0)
            cnt[c] = float(zc.shape[0])
        S_q = quantize_tensor_fixed_point(S_acc, precision=state_prec)
        S_q = 0.5 * (S_q + S_q.T) / max(float(xf_tr.shape[0]), 1.0)
        C_q = C if gamma_prec == "fp32" else quantize_tensor_fixed_point(C, precision=gamma_prec, block_dim=0)
        mu_q = C_q / cnt.clamp(min=1.0).unsqueeze(0)
        fold_stats.append((S_q, mu_q, xf_va, yf_va))

    eye = torch.eye(D, dtype=torch.float32)
    best_key = None
    best_eps = eps_grid[0]
    best_acc = -1.0
    best_fails = 999
    for eps in eps_grid:
        fails = 0
        accs = []
        for S_q, mu_q, xf_va, yf_va in fold_stats:
            reg = (1.0 - eps) * S_q + eps * eye
            L = None
            try:
                L = torch.linalg.cholesky(reg)
            except RuntimeError:
                fails += 1
                jitter = max(1e-5, eps * 0.5)
                for _ in range(8):
                    try:
                        L = torch.linalg.cholesky(reg + jitter * eye)
                        break
                    except RuntimeError:
                        jitter *= 4.0
            W = torch.cholesky_solve(mu_q, L) if L is not None else (torch.linalg.pinv(reg) @ mu_q)
            b = -0.5 * (mu_q * W).sum(dim=0)
            preds = (xf_va @ W + b.unsqueeze(0)).argmax(dim=1)
            accs.append(100.0 * float((preds == yf_va).float().mean().item()))
        mean_acc = float(np.mean(accs))
        # Prefer minimum fails (0 fails first), then highest validation accuracy
        score_key = (-fails, mean_acc)
        if best_key is None or score_key > best_key:
            best_key = score_key
            best_eps = eps
            best_acc = mean_acc
            best_fails = fails
    return best_eps, best_acc, best_fails


# ==============================================================================
# MODULE 3B: Micro-Batch Streaming Requantization Stress Test (T_fw = 10..200)
# ==============================================================================
@torch.no_grad()
def run_microbatch_requant_audit(
    tr_f: List[Tuple[torch.Tensor, torch.Tensor]],
    te_f: List[Tuple[torch.Tensor, torch.Tensor]],
    num_classes: int,
    scenario: str,
) -> List[Dict[str, object]]:
    """Compare single-shot vs cumulative Wigner bound as streaming micro-batch count grows."""
    D = tr_f[0][0].shape[1]
    eye = torch.eye(D, dtype=torch.float32)
    rows: List[Dict[str, object]] = []

    for mb_size in [5000, 500, 100]:  # ~10, ~100, ~500 requantization steps across 50k samples
        for state_prec in ["q15", "q10", "q7_global"]:
            qmax = QMAX_MAP[state_prec]
            S_q = torch.zeros(D, D, dtype=torch.float32)
            S_fp = torch.zeros(D, D, dtype=torch.float32)
            C_q = torch.zeros(D, num_classes, dtype=torch.float32)
            C_fp = torch.zeros(D, num_classes, dtype=torch.float32)
            counts = torch.zeros(num_classes, dtype=torch.float32)
            N_total = 0.0
            sum_delta2 = 0.0
            n_requants = 0

            for zf_all, yf_all in tr_f:
                zf_all = zf_all.cpu().float()
                yf_all = yf_all.cpu().long()
                n_s = zf_all.shape[0]
                for start in range(0, n_s, mb_size):
                    zf = zf_all[start : start + mb_size]
                    yf = yf_all[start : start + mb_size]
                    Y = torch.zeros(zf.shape[0], num_classes, dtype=torch.float32)
                    Y.scatter_(1, yf.unsqueeze(1), 1.0)
                    dSq = torch.zeros(D, D, dtype=torch.float32)
                    dSf = torch.zeros(D, D, dtype=torch.float32)
                    for c_idx in torch.unique(yf).tolist():
                        mc_mask = yf == c_idx
                        zc = zf[mc_mask]
                        m_c = float(zc.shape[0])
                        mb = zc.mean(dim=0)
                        zcc = zc - mb.unsqueeze(0)
                        w = zcc.T @ zcc
                        dSq = dSq + w
                        dSf = dSf + w
                        n_old = float(counts[c_idx].item())
                        if n_old > 0.0:
                            co = n_old * m_c / (n_old + m_c)
                            dSq = dSq + co * torch.outer(mb - C_q[:, c_idx] / n_old, mb - C_q[:, c_idx] / n_old)
                            dSf = dSf + co * torch.outer(mb - C_fp[:, c_idx] / n_old, mb - C_fp[:, c_idx] / n_old)
                    S_fp = S_fp + dSf
                    S_pre = S_q + dSq
                    ds = float(S_pre.abs().max().clamp(min=1e-12).item()) / qmax
                    sum_delta2 += ds * ds
                    n_requants += 1
                    S_q = quantize_tensor_fixed_point(S_pre, precision=state_prec)
                    C_q = quantize_tensor_fixed_point(C_q + zf.T @ Y, precision="q7", block_dim=0)
                    C_fp = C_fp + zf.T @ Y
                    counts = counts + Y.sum(dim=0)
                    N_total += float(zf.shape[0])

            Sq_sym = 0.5 * (S_q + S_q.T)
            Sf_sym = 0.5 * (S_fp + S_fp.T)
            Sigma_q = Sq_sym / N_total
            Sigma_fp = Sf_sym / N_total
            E = (Sigma_q - Sigma_fp).double()
            eigs_E = torch.linalg.eigvalsh(E)
            err_norm = float(eigs_E.abs().max().item())
            err_lmin = float(eigs_E[0].item())
            sig_q_lmin = float(torch.linalg.eigvalsh(Sigma_q.double())[0].item())

            pred_single = compute_quant_noise_floor(Sq_sym, N_total, state_prec)
            pred_cum = math.sqrt(D / 3.0) * (math.sqrt(sum_delta2) / N_total)
            alpha_oas = compute_oas_alpha(Sigma_q, N_total)

            def _chol_ok(alpha_val: float) -> int:
                try:
                    torch.linalg.cholesky(Sigma_q + alpha_val * eye)
                    return 1
                except RuntimeError:
                    return 0

            rows.append({
                "scenario": scenario,
                "mb_size": mb_size,
                "n_requants": n_requants,
                "state_prec": state_prec,
                "emp_err_norm": f"{err_norm:.4e}",
                "emp_err_lmin": f"{err_lmin:.4e}",
                "emp_sigma_q_lmin": f"{sig_q_lmin:.4e}",
                "pred_single_cq1": f"{pred_single:.4e}",
                "pred_cum_cq1": f"{pred_cum:.4e}",
                "ratio_emp_over_single": round(err_norm / max(pred_single, 1e-12), 3),
                "ratio_emp_over_cum": round(err_norm / max(pred_cum, 1e-12), 3),
                "ok_single_cq2": _chol_ok(alpha_oas + 2.0 * pred_single),
                "ok_cum_cq1": _chol_ok(alpha_oas + 1.0 * pred_cum),
                "ok_cum_cq125": _chol_ok(alpha_oas + 1.25 * pred_cum),
            })
    return rows


# ==============================================================================
# MODULE 4A: Controlled Synthetic sqrt(D) Dimension Scaling
# ==============================================================================
@torch.no_grad()
def run_controlled_dim_scaling() -> Tuple[List[Dict[str, object]], Dict[str, float]]:
    """Verify spectral perturbation scales as sqrt(D) on controlled anisotropic synthetic data."""
    dims = [64, 128, 192, 256, 384]
    precs = ["q12", "q10", "q7_global"]
    seeds = [11, 22, 33, 44, 55]
    N_per_step = 1000
    T_steps = 10

    raw_rows: List[Dict[str, object]] = []
    for D in dims:
        # Anisotropic spectrum mimicking ReLU CNN features (top modes + small tail)
        spectrum = np.geomspace(1.0, 1e-3, D).astype(np.float32)
        sqrt_spec = torch.from_numpy(np.sqrt(spectrum))
        for seed in seeds:
            gen = torch.Generator().manual_seed(seed * 1000 + D)
            # Generate 10 steps of centered within-class samples
            deltas = []
            for _ in range(T_steps):
                z = torch.randn(N_per_step, D, generator=gen) * sqrt_spec.unsqueeze(0)
                z = z / z.norm(dim=1, keepdim=True).clamp(min=1e-8)
                z = z - z.mean(dim=0, keepdim=True)
                deltas.append(z.T @ z)
            S_fp_total = sum(deltas)
            N_tot = float(N_per_step * T_steps)
            Sigma_fp = (0.5 * (S_fp_total + S_fp_total.T)) / N_tot

            for prec in precs:
                qmax = QMAX_MAP[prec]
                # 1. Single-shot quantization
                S_single = quantize_tensor_fixed_point(S_fp_total, precision=prec)
                S_single = 0.5 * (S_single + S_single.T)
                Sigma_single = S_single / N_tot
                E_single = (Sigma_single - Sigma_fp).double()
                eigs_s = torch.linalg.eigvalsh(E_single)
                norm_s = float(eigs_s.abs().max().item())
                lmin_s = float(eigs_s[0].item())
                delta_sig_s = (float(S_fp_total.abs().max().item()) / qmax) / N_tot
                pred_s = math.sqrt(D / 3.0) * delta_sig_s

                # 2. T=10 sequential requantization
                S_q = torch.zeros(D, D, dtype=torch.float32)
                sum_d2 = 0.0
                for dS in deltas:
                    S_pre = S_q + dS
                    ds = float(S_pre.abs().max().clamp(min=1e-12).item()) / qmax
                    sum_d2 += ds * ds
                    S_q = quantize_tensor_fixed_point(S_pre, precision=prec)
                S_q = 0.5 * (S_q + S_q.T)
                Sigma_q = S_q / N_tot
                E_cum = (Sigma_q - Sigma_fp).double()
                eigs_c = torch.linalg.eigvalsh(E_cum)
                norm_c = float(eigs_c.abs().max().item())
                lmin_c = float(eigs_c[0].item())
                pred_c = math.sqrt(D / 3.0) * (math.sqrt(sum_d2) / N_tot)

                raw_rows.append({
                    "D": D,
                    "state_prec": prec,
                    "seed": seed,
                    "norm_single_over_delta": norm_s / max(delta_sig_s, 1e-12),
                    "abs_lmin_single_over_delta": abs(lmin_s) / max(delta_sig_s, 1e-12),
                    "ratio_single_over_wigner": norm_s / max(pred_s, 1e-12),
                    "norm_cum_over_cumdelta": norm_c / max(math.sqrt(sum_d2) / N_tot, 1e-12),
                    "ratio_cum_over_wignercum": norm_c / max(pred_c, 1e-12),
                    "ratio_cum_over_single_wigner": norm_c / max(pred_s, 1e-12),
                })

    # Aggregate by (D, state_prec) and compute log-log slopes
    summary_rows: List[Dict[str, object]] = []
    slopes: Dict[str, float] = {}
    for prec in precs:
        xs_log, ys_s_log, ys_c_log = [], [], []
        for D in dims:
            sub = [r for r in raw_rows if r["D"] == D and r["state_prec"] == prec]
            m_ns = float(np.mean([r["norm_single_over_delta"] for r in sub]))
            s_ns = float(np.std([r["norm_single_over_delta"] for r in sub], ddof=1))
            m_ls = float(np.mean([r["abs_lmin_single_over_delta"] for r in sub]))
            m_rs = float(np.mean([r["ratio_single_over_wigner"] for r in sub]))
            m_nc = float(np.mean([r["norm_cum_over_cumdelta"] for r in sub]))
            s_nc = float(np.std([r["norm_cum_over_cumdelta"] for r in sub], ddof=1))
            m_rc = float(np.mean([r["ratio_cum_over_wignercum"] for r in sub]))
            m_rcs = float(np.mean([r["ratio_cum_over_single_wigner"] for r in sub]))
            xs_log.append(math.log(D))
            ys_s_log.append(math.log(m_ns))
            ys_c_log.append(math.log(m_nc))
            summary_rows.append({
                "state_prec": prec,
                "D": D,
                "sqrt_D_over_3": round(math.sqrt(D / 3.0), 3),
                "single_norm_over_delta_mean": round(m_ns, 3),
                "single_norm_over_delta_std": round(s_ns, 3),
                "single_abs_lmin_over_delta": round(m_ls, 3),
                "single_over_wigner_ratio": round(m_rs, 3),
                "cum10_norm_over_cumdelta_mean": round(m_nc, 3),
                "cum10_norm_over_cumdelta_std": round(s_nc, 3),
                "cum10_over_wignercum_ratio": round(m_rc, 3),
                "cum10_over_single_wigner_ratio": round(m_rcs, 3),
            })
        slope_s, intercept_s = np.polyfit(xs_log, ys_s_log, 1)
        r2_s = float(np.corrcoef(xs_log, ys_s_log)[0, 1] ** 2)
        slope_c, _ = np.polyfit(xs_log, ys_c_log, 1)
        r2_c = float(np.corrcoef(xs_log, ys_c_log)[0, 1] ** 2)
        slopes[f"{prec}_single_slope"] = round(float(slope_s), 4)
        slopes[f"{prec}_single_r2"] = round(r2_s, 5)
        slopes[f"{prec}_cum10_slope"] = round(float(slope_c), 4)
        slopes[f"{prec}_cum10_r2"] = round(r2_c, 5)
        for row in summary_rows:
            if row["state_prec"] == prec:
                row["loglog_slope_single"] = round(float(slope_s), 4)
                row["loglog_r2_single"] = round(r2_s, 5)
                row["loglog_slope_cum10"] = round(float(slope_c), 4)
                row["loglog_r2_cum10"] = round(r2_c, 5)

    return summary_rows, slopes


# ==============================================================================
# Fine-Grid CV Helper
# ==============================================================================
def run_fine_grid_cv(det_summary: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Run 10-fold LOTO & 2-fold Cross-Modality CV on fine grids for QA-OAS & QA-OAS-Cum."""
    tracks = sorted(set((r["scenario"], int(r["w_bits"]), r["protocol"]) for r in det_summary))
    precs = ["q15", "q12", "q10", "q7_global"]
    vis_tracks = {t for t in tracks if str(t[0]).startswith("vision_")}
    aud_tracks = {t for t in tracks if str(t[0]).startswith("audio_")}

    out_rows: List[Dict[str, object]] = []
    families = [
        (
            "QA-OAS_single_fine",
            [
                ("QA-OAS_cq0.5", 0.5),
                ("QA-OAS_cq1.0", 1.0),
                ("QA-OAS_cq1.25", 1.25),
                ("QA-OAS_cq1.5", 1.5),
                ("QA-OAS_cq1.75", 1.75),
                ("QA-OAS_cq2.0", 2.0),
                ("QA-OAS_cq4.0", 4.0),
            ],
        ),
        (
            "QA-OAS_cum_fine",
            [
                ("QA-OAS-Cum_cq0.75", 0.75),
                ("QA-OAS-Cum_cq1.0", 1.0),
                ("QA-OAS-Cum_cq1.25", 1.25),
                ("QA-OAS-Cum_cq1.5", 1.5),
                ("QA-OAS-Cum_cq2.0", 2.0),
            ],
        ),
    ]

    def _pf(s: str) -> Tuple[int, int]:
        a, b = str(s).split("/")
        return int(a), int(b)

    for fam_name, cands in families:
        def _sel(tr_set: set):
            f_map = {}
            for rn, _ in cands:
                f_map[rn] = sum(
                    _pf(r["init_fail_total"])[0]
                    for r in det_summary
                    if (r["scenario"], int(r["w_bits"]), r["protocol"]) in tr_set
                    and r["rule"] == rn
                    and r["state_prec"] in precs
                )
            for rn, val in cands:
                if f_map[rn] == 0:
                    return rn, val, f_map
            rn, val = min(cands, key=lambda kv: f_map[kv[0]])
            return rn, val, f_map

        def _ev(te_set: set, rn: str):
            fa = ta = fq7 = tq7 = 0
            q15s, q7s = [], []
            for r in det_summary:
                if (r["scenario"], int(r["w_bits"]), r["protocol"]) in te_set and r["rule"] == rn and r["state_prec"] in precs:
                    f, t = _pf(r["init_fail_total"])
                    fa += f
                    ta += t
                    if r["state_prec"] == "q7_global":
                        fq7 += f
                        tq7 += t
                        q7s.append(float(r["last_acc_mean"]))
                    elif r["state_prec"] == "q15":
                        q15s.append(float(r["last_acc_mean"]))
            return fa, ta, fq7, tq7, float(np.mean(q15s)), float(np.mean(q7s))

        # 10-Fold LOTO
        for idx, held in enumerate(tracks, start=1):
            tr_s = {t for t in tracks if t != held}
            sel_r, sel_cq, f_map = _sel(tr_s)
            fa, ta, fq7, tq7, q15m, q7m = _ev({held}, sel_r)
            out_rows.append({
                "family": fam_name,
                "cv_scheme": "LOTO_10fold",
                "fold_id": f"fold_{idx:02d}",
                "held_out": f"{held[0]}_W{held[1]}_{held[2]}",
                "train_fails_cq1.0": f_map.get(cands[1][0], -1),
                "selected_cq": sel_cq,
                "heldout_fails_4qprec": f"{fa}/{ta}",
                "heldout_fails_q7": f"{fq7}/{tq7}",
                "heldout_q15_last_acc": round(q15m, 2),
                "heldout_q7_last_acc": round(q7m, 2),
            })

        # 2-Fold Cross-Modality
        for fn, tr_s, te_s, hd in [
            ("vision_to_audio", vis_tracks, aud_tracks, "all_audio_2tracks"),
            ("audio_to_vision", aud_tracks, vis_tracks, "all_vision_8tracks"),
        ]:
            sel_r, sel_cq, f_map = _sel(tr_s)
            fa, ta, fq7, tq7, q15m, q7m = _ev(te_s, sel_r)
            out_rows.append({
                "family": fam_name,
                "cv_scheme": "CrossModality_2fold",
                "fold_id": fn,
                "held_out": hd,
                "train_fails_cq1.0": f_map.get(cands[1][0], -1),
                "selected_cq": sel_cq,
                "heldout_fails_4qprec": f"{fa}/{ta}",
                "heldout_fails_q7": f"{fq7}/{tq7}",
                "heldout_q15_last_acc": round(q15m, 2),
                "heldout_q7_last_acc": round(q7m, 2),
            })
    return out_rows


def _aggregate_det(raw: List[Dict[str, object]], key_fields: Tuple[str, ...]) -> List[Dict[str, object]]:
    groups: Dict[tuple, List[Dict[str, object]]] = {}
    for r in raw:
        groups.setdefault(tuple(r[k] for k in key_fields), []).append(r)
    out: List[Dict[str, object]] = []
    for k, items in groups.items():
        row: Dict[str, object] = {f: v for f, v in zip(key_fields, k)}
        for m in ("aia", "last_acc", "forgetting"):
            vals = [float(x[m]) for x in items]
            row[f"{m}_mean"] = round(float(np.mean(vals)), 2)
            row[f"{m}_std"] = round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 2)
        f_sum = sum(int(x["init_fail_cnt"]) for x in items)
        t_sum = sum(int(x["num_tasks"]) for x in items)
        row["init_fail_total"] = f"{f_sum}/{t_sum}"
        row["retries_total"] = sum(int(x["total_retries"]) for x in items)
        all_conds = [c for x in items for c in x.get("conds", [])]
        all_margins = [m for x in items for m in x.get("margins", []) if not math.isnan(m)]
        if all_conds:
            fin_conds = [c for c in all_conds if math.isfinite(c)]
            row["cond_p50"] = round(float(np.median(fin_conds)), 1) if fin_conds else "INF"
            row["cond_p95"] = round(float(np.percentile(fin_conds, 95)), 1) if fin_conds else "INF"
            row["cond_max"] = round(float(max(all_conds)), 1) if all(math.isfinite(c) for c in all_conds) else "INF"
            row["n_indef_pre"] = sum(1 for c in all_conds if not math.isfinite(c))
        if all_margins:
            row["margin_min"] = round(float(min(all_margins)), 3)
            row["margin_p05"] = round(float(np.percentile(all_margins, 5)), 3)
            row["margin_p50"] = round(float(np.median(all_margins)), 3)
        row["n_seeds"] = len(items)
        out.append(row)
    return out


def main() -> int:
    t0 = time.time()
    ext_device = get_device("auto")
    print(f"[R56-Suite] Feature extraction device={ext_device} | Linear algebra=CPU IEEE-754 deterministic", flush=True)

    # ==========================================================================
    # STEP 0: Single-Pass Feature Extraction (Cached in RAM for All 5 Modules)
    # ==========================================================================
    print("\n[Step 0] Extracting deterministic INT8/INT4 features once...", flush=True)
    feat_cache: Dict[tuple, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict, int]] = {}
    for name, bb, ckpt_p, wb_list in [
        ("mv2_50ov", "mobilenetv2_tiny", CKPT_MV2_C100, [8, 4]),
        ("dscnn_50ov", "tiny_dscnn", CKPT_DSCNN_C100, [8]),
        ("dscnn_zero", "tiny_dscnn", CKPT_DSCNN_C10, [8, 4]),
    ]:
        for wb in wb_list:
            print(f"  Extracting {name} W{wb}...", flush=True)
            feat_cache[(name, wb)] = _extract_full_cifar100_features(bb, ckpt_p, wb, DATA_ROOT, ext_device)

    print("  Extracting audio_kws W8...", flush=True)
    X_tr_k, y_tr_k, X_te_k, y_te_k, _ = load_or_build_kws_dataset(DATA_ROOT, ext_device, synthetic_audio=False, seed=42)
    bb_k = build_backbone("tiny_dscnn", num_classes=35, width_mult=1.0)
    ckpt_k = _load_ckpt_strict_backbone(bb_k, CKPT_KWS)
    ext_k = QuantizedFeatureExtractor(bb_k, weight_bits=8, act_bits=8, l2_normalize=True).to(ext_device)
    F_tr_k = extract_tensor_features(ext_k, X_tr_k, ext_device, batch_size=512).cpu()
    F_te_k = extract_tensor_features(ext_k, X_te_k, ext_device, batch_size=512).cpu()
    base15_ids = ckpt_k.get("base_classes", [])
    if not base15_ids:
        rng_k = np.random.default_rng(42)
        perm_k = np.arange(35)
        rng_k.shuffle(perm_k)
        base15_ids = sorted(perm_k[:15].tolist())
    novel20_ids = sorted([i for i in range(35) if i not in set(base15_ids)])
    print(f"[Step 0] Feature extraction done in {time.time() - t0:.1f}s!", flush=True)

    # ==========================================================================
    # MODULE 1 [R56-A5]: Table 4 Full-100-Class Last (N=10,000) Paired Tests
    # ==========================================================================
    print("\n[Module 1 / R56-A5] Running Full-100-Class Last (N=10,000) paired McNemar/Bootstrap for std_b50_inc50...", flush=True)
    std_last_sig_rows: List[Dict[str, object]] = []
    cpu_dev = torch.device("cpu")
    for scen in ("mv2_50ov", "dscnn_50ov"):
        F_tr, y_tr, F_te, y_te, ckpt, D = feat_cache[(scen, 8)]
        base50, novel50 = _get_ckpt_base50_order(ckpt)
        tr_f, te_f = _build_standard_b50_inc50_splits(F_tr, y_tr, F_te, y_te, base50, novel50, 10, seed=42)
        rows_full = _run_paired_tests_for_split(f"{scen}_std_b50inc50", "std_b50_inc50_last100", tr_f, te_f, D, 100, cpu_dev)
        for r in rows_full:
            r["endpoint"] = "last_100"
        std_last_sig_rows.extend(rows_full)
        # Also verify exact Novel-50 numbers match r3_paired_significance.csv
        rows_nov = _run_paired_tests_for_split(f"{scen}_std_b50inc50", "std_b50_inc50", tr_f, te_f[1:], D, 100, cpu_dev)
        for r in rows_nov:
            r["endpoint"] = "novel_50"
        std_last_sig_rows.extend(rows_nov)

    _save_csv(std_last_sig_rows, SUMMARY / "r56_std_b50_last_paired_significance.csv")
    print("  [R56-A5] std_b50_inc50 Last-100 (N=10,000) vs Novel-50 (N=5,000):")
    for r in std_last_sig_rows:
        if r["comparison_type"] in ("same_prec_Q15Q15", "same_prec_Q15Q7") and r["endpoint"] == "last_100":
            print(
                f"    {r['scenario']:24s} | {r['comparison_type']:16s} | {r['method_a']:24s} vs {r['method_b']:23s} | "
                f"d={r['delta_pp']:+5.2f} [{r['ci95_lo']:+5.2f},{r['ci95_hi']:+5.2f}] p={r['mcnemar_p']} ({r['sig']})"
            )

    # ==========================================================================
    # MODULES 2 + 3 + 5: 10-Track Single-Env Deterministic Ablation, A8 & B1
    # ==========================================================================
    print("\n[Modules 2/3/5] Running 10-track deterministic ablation + A8 spectral audit + B1 tuned SLDA...", flush=True)
    seeds = [42, 43, 44]
    precs = ["q15", "q12", "q10", "q7_global"]

    det_rules = [
        ("OAS_only_cq0", "oas_only", 0.0),
        ("Wigner_only_cq1.0", "wigner_only", 1.0),
        ("Wigner_only_cq1.25", "wigner_only", 1.25),
        ("Wigner_only_cq1.5", "wigner_only", 1.5),
        ("Wigner_only_cq1.75", "wigner_only", 1.75),
        ("Wigner_only_cq2.0", "wigner_only", 2.0),
        ("QA-OAS_cq0.5", "qa_oas", 0.5),
        ("QA-OAS_cq1.0", "qa_oas", 1.0),
        ("QA-OAS_cq1.25", "qa_oas", 1.25),
        ("QA-OAS_cq1.5", "qa_oas", 1.5),
        ("QA-OAS_cq1.75", "qa_oas", 1.75),
        ("QA-OAS_cq2.0", "qa_oas", 2.0),
        ("QA-OAS_cq4.0", "qa_oas", 4.0),
        ("Wigner-Cum_only_cq1.0", "wigner_cum_only", 1.0),
        ("QA-OAS-Cum_cq0.75", "qa_oas_cum", 0.75),
        ("QA-OAS-Cum_cq1.0", "qa_oas_cum", 1.0),
        ("QA-OAS-Cum_cq1.25", "qa_oas_cum", 1.25),
        ("QA-OAS-Cum_cq1.5", "qa_oas_cum", 1.5),
        ("QA-OAS-Cum_cq2.0", "qa_oas_cum", 2.0),
    ]

    det_raw: List[Dict[str, object]] = []
    a8_rows: List[Dict[str, object]] = []
    ext_sweep_raw: List[Dict[str, object]] = []
    base_cv_rows: List[Dict[str, object]] = []
    alpha_audit_rows: List[Dict[str, object]] = []

    track_specs = [
        ("vision_mv2_50ov", 8, "cil", "mv2_50ov", 100),
        ("vision_mv2_50ov", 8, "si_blurry", "mv2_50ov", 100),
        ("vision_mv2_50ov", 4, "cil", "mv2_50ov", 100),
        ("vision_mv2_50ov", 4, "si_blurry", "mv2_50ov", 100),
        ("vision_dscnn_zero", 8, "cil", "dscnn_zero", 100),
        ("vision_dscnn_zero", 8, "si_blurry", "dscnn_zero", 100),
        ("vision_dscnn_zero", 4, "cil", "dscnn_zero", 100),
        ("vision_dscnn_zero", 4, "si_blurry", "dscnn_zero", 100),
        ("audio_kws_zero", 8, "cil", "kws_zero20", 20),
        ("audio_kws_zero", 8, "si_blurry", "kws_zero20", 20),
    ]

    for sc_name, wb, proto, src_key, K_cls in track_specs:
        t_track = time.time()
        is_w8_cil = (wb == 8 and proto == "cil")
        for seed in seeds:
            if src_key == "kws_zero20":
                tr_f, te_f, K_use = make_kws_task_splits(F_tr_k, y_tr_k, F_te_k, y_te_k, novel20_ids, 4, proto, seed)
            else:
                F_tr, y_tr, F_te, y_te, _, _ = feat_cache[(src_key, wb)]
                tr_f, te_f = _build_tensor_splits_multiorder(F_tr, y_tr, F_te, y_te, K_cls, 10, proto, seed)
                K_use = K_cls

            for prec in precs:
                steps = build_trajectory(tr_f, K_use, state_prec=prec, gamma_prec="q7")

                # --- A8 Spectral Audit on every step t ---
                for st in steps:
                    Sig_q = st["Sigma_q"].double()
                    Sig_fp = st["Sigma_fp"].double()
                    Sig_s = st["Sigma_single"].double()
                    eigs_fp = torch.linalg.eigvalsh(Sig_fp)
                    eigs_q = torch.linalg.eigvalsh(Sig_q)
                    eigs_Es = torch.linalg.eigvalsh(Sig_s - Sig_fp)
                    eigs_Ec = torch.linalg.eigvalsh(Sig_q - Sig_fp)

                    fp_lmin = float(eigs_fp[0].item())
                    q_lmin = float(eigs_q[0].item())
                    es_norm = float(eigs_Es.abs().max().item())
                    es_lmin = float(eigs_Es[0].item())
                    ec_norm = float(eigs_Ec.abs().max().item())
                    ec_lmin = float(eigs_Ec[0].item())
                    ps = float(st["qfloor_single"])
                    pc = float(st["qfloor_cum"])
                    ao = float(st["alpha_oas"])

                    # Check whether raw cholesky passes at c_q = 1.0 (single) and c_q' = 1.0 (cum)
                    eye_f = torch.eye(int(st["D"]), dtype=torch.float32)
                    def _pass_chol(a_val: float) -> int:
                        try:
                            torch.linalg.cholesky(st["Sigma_q"] + a_val * eye_f)
                            return 1
                        except RuntimeError:
                            return 0

                    a8_rows.append({
                        "scenario": sc_name,
                        "w_bits": wb,
                        "protocol": proto,
                        "seed": seed,
                        "state_prec": prec,
                        "task_t": int(st["t"]),
                        "N_total": int(st["N_total"]),
                        "D": int(st["D"]),
                        "sigma_fp32_lmin": f"{fp_lmin:.5e}",
                        "sigma_q_lmin": f"{q_lmin:.5e}",
                        "single_err_norm": f"{es_norm:.5e}",
                        "single_err_lmin": f"{es_lmin:.5e}",
                        "cum_err_norm": f"{ec_norm:.5e}",
                        "cum_err_lmin": f"{ec_lmin:.5e}",
                        "pred_wigner_single": f"{ps:.5e}",
                        "pred_wigner_cum": f"{pc:.5e}",
                        "alpha_oas": f"{ao:.5e}",
                        "ratio_cum_over_single": round(ec_norm / max(ps, 1e-12), 4),
                        "ratio_cum_over_cum_pred": round(ec_norm / max(pc, 1e-12), 4),
                        "ratio_single_over_single_pred": round(es_norm / max(ps, 1e-12), 4),
                        "pass_oas_only": _pass_chol(ao),
                        "pass_single_cq1": _pass_chol(ao + 1.0 * ps),
                        "pass_single_cq15": _pass_chol(ao + 1.5 * ps),
                        "pass_single_cq2": _pass_chol(ao + 2.0 * ps),
                        "pass_cum_cq1": _pass_chol(ao + 1.0 * pc),
                        "pass_cum_cq125": _pass_chol(ao + 1.25 * pc),
                    })

                # --- B4 Full Deterministic Ablation + Condition Number / Margin ---
                for rname, rmode, rparam in det_rules:
                    res = eval_trajectory_rule(steps, te_f, rmode, rparam, compute_cond=True)
                    res.update({
                        "scenario": sc_name,
                        "w_bits": wb,
                        "protocol": proto,
                        "state_prec": prec,
                        "rule": rname,
                        "seed": seed,
                    })
                    det_raw.append(res)

                # --- B1 Extended 9-Point Fixed-Shrinkage Sweep + Alpha Audit on W8 CIL ---
                if is_w8_cil and prec in ("q15", "q10", "q7_global"):
                    for eps in EPS_GRID_9:
                        r_eps = eval_trajectory_rule(steps, te_f, "fixed_convex", eps, compute_cond=True)
                        r_eps.update({
                            "scenario": sc_name,
                            "state_prec": prec,
                            "rule": _fmt_eps(eps),
                            "eps": eps,
                            "seed": seed,
                        })
                        ext_sweep_raw.append(r_eps)
                    # Also append reference adaptive rules from exact same steps
                    for rname, rmode, rparam in [
                        ("Wigner_only_cq1.5", "wigner_only", 1.5),
                        ("Wigner_only_cq2.0", "wigner_only", 2.0),
                        ("QA-OAS_cq1.5", "qa_oas", 1.5),
                        ("QA-OAS_cq2.0", "qa_oas", 2.0),
                        ("QA-OAS-Cum_cq1.0", "qa_oas_cum", 1.0),
                        ("QA-OAS-Cum_cq1.25", "qa_oas_cum", 1.25),
                    ]:
                        r_ad = eval_trajectory_rule(steps, te_f, rmode, rparam, compute_cond=True)
                        r_ad.update({
                            "scenario": sc_name,
                            "state_prec": prec,
                            "rule": rname,
                            "eps": -1.0,
                            "seed": seed,
                        })
                        ext_sweep_raw.append(r_ad)

                # Log Task-0 & Final-Task alpha magnitudes on W8 CIL seed=42
                if is_w8_cil and seed == 42:
                    for tag_t, st in [("task0", steps[0]), ("final", steps[-1])]:
                        alpha_audit_rows.append({
                            "scenario": sc_name,
                            "state_prec": prec,
                            "stage": tag_t,
                            "N_total": int(st["N_total"]),
                            "s_max": f"{st['s_max']:.4e}",
                            "alpha_oas": f"{st['alpha_oas']:.3e}",
                            "alpha_quant_single_cq1": f"{st['qfloor_single']:.3e}",
                            "alpha_quant_single_cq2": f"{2.0 * st['qfloor_single']:.3e}",
                            "alpha_quant_cum_cq1": f"{st['qfloor_cum']:.3e}",
                            "alpha_eff_qa_oas_cq2": f"{st['alpha_oas'] + 2.0 * st['qfloor_single']:.3e}",
                            "alpha_eff_cum_cq1": f"{st['alpha_oas'] + st['qfloor_cum']:.3e}",
                        })

            # --- B1 Leak-Free Base-CV-Tuned Deep SLDA (Q15 & Q7, Q7 & Q15 prototypes) on W8 CIL ---
            if is_w8_cil:
                for sp, gp in [("q15", "q7"), ("q15", "q15"), ("q7_global", "q7")]:
                    eps_cv, cv_val_acc, cv_fails = select_eps_via_task0_cv(
                        tr_f[0][0], tr_f[0][1], state_prec=sp, gamma_prec=gp, eps_grid=EPS_GRID_9, n_folds=5, seed=seed
                    )
                    steps_cv = build_trajectory(tr_f, K_use, state_prec=sp, gamma_prec=gp)
                    res_cv = eval_trajectory_rule(steps_cv, te_f, "fixed_convex", eps_cv, compute_cond=True)
                    res_def = eval_trajectory_rule(steps_cv, te_f, "fixed_convex", 1e-4, compute_cond=True)
                    res_qa2 = eval_trajectory_rule(steps_cv, te_f, "qa_oas", 2.0, compute_cond=True)
                    res_wig2 = eval_trajectory_rule(steps_cv, te_f, "wigner_only", 2.0, compute_cond=True)
                    res_qac125 = eval_trajectory_rule(steps_cv, te_f, "qa_oas_cum", 1.25, compute_cond=True)
                    # Cross-bitwidth transfer check: take Q15 CV-selected eps and test on Q7!
                    cross_q7_fail = "N/A"
                    cross_q7_acc = "N/A"
                    if sp == "q15" and gp == "q7":
                        steps_q7 = build_trajectory(tr_f, K_use, state_prec="q7_global", gamma_prec="q7")
                        res_x = eval_trajectory_rule(steps_q7, te_f, "fixed_convex", eps_cv, compute_cond=False)
                        cross_q7_fail = f"{res_x['init_fail_cnt']}/{res_x['num_tasks']}"
                        cross_q7_acc = round(float(res_x["last_acc"]), 2)

                    base_cv_rows.append({
                        "scenario": sc_name,
                        "state_prec": sp,
                        "gamma_prec": gp,
                        "seed": seed,
                        "eps_cv_selected": f"{eps_cv:.0e}",
                        "task0_cv_val_acc": round(cv_val_acc, 2),
                        "slda_default_1e4_last": round(float(res_def["last_acc"]), 2),
                        "slda_default_1e4_fail": f"{res_def['init_fail_cnt']}/{res_def['num_tasks']}",
                        "slda_base_cv_last": round(float(res_cv["last_acc"]), 2),
                        "slda_base_cv_fail": f"{res_cv['init_fail_cnt']}/{res_cv['num_tasks']}",
                        "wigner_only_cq2_last": round(float(res_wig2["last_acc"]), 2),
                        "qa_oas_cq2_last": round(float(res_qa2["last_acc"]), 2),
                        "qa_oas_cq2_fail": f"{res_qa2['init_fail_cnt']}/{res_qa2['num_tasks']}",
                        "qa_oas_cum_cq125_last": round(float(res_qac125["last_acc"]), 2),
                        "qa_oas_cum_cq125_fail": f"{res_qac125['init_fail_cnt']}/{res_qac125['num_tasks']}",
                        "q15_cv_eps_deployed_on_q7_last": cross_q7_acc,
                        "q15_cv_eps_deployed_on_q7_fail": cross_q7_fail,
                    })

        print(f"  Track {sc_name:18s} W{wb} {proto:9s} done in {time.time() - t_track:.1f}s", flush=True)

    # Aggregate deterministic ablation & extended sweep
    det_summary = _aggregate_det(det_raw, ("scenario", "w_bits", "protocol", "state_prec", "rule"))
    ext_sweep_summary = _aggregate_det(ext_sweep_raw, ("scenario", "state_prec", "rule"))

    _save_csv(det_summary, SUMMARY / "r56_deterministic_ablation_cond.csv")
    _save_csv(a8_rows, SUMMARY / "r56_a8_spectral_audit.csv")
    _save_csv(ext_sweep_summary, SUMMARY / "r56_fixed_shrink_extended_summary.csv")
    _save_csv(base_cv_rows, SUMMARY / "r56_slda_base_cv_summary.csv")
    _save_csv(alpha_audit_rows, SUMMARY / "r56_alpha_magnitude_audit.csv")

    # --- Strict Monotonicity Verification [R56-B4] ---
    print("\n================ [R56-B4: Strict Monotonicity & Global Failure Audit] ================")
    det_idx = {(r["scenario"], r["w_bits"], r["protocol"], r["state_prec"], r["rule"]): r for r in det_summary}
    mono_violations = []
    for sc_name, wb, proto, _, _ in track_specs:
        for prec in precs:
            for cq_lbl in ("1.0", "1.25", "1.5", "1.75", "2.0"):
                f_wig = int(det_idx[(sc_name, wb, proto, prec, f"Wigner_only_cq{cq_lbl}")]["init_fail_total"].split("/")[0])
                f_qa = int(det_idx[(sc_name, wb, proto, prec, f"QA-OAS_cq{cq_lbl}")]["init_fail_total"].split("/")[0])
                if f_qa > f_wig:
                    mono_violations.append((sc_name, wb, proto, prec, cq_lbl, f_wig, f_qa))
    print(f"  Monotonicity check (fail(QA-OAS) <= fail(Wigner-only)) violations: {len(mono_violations)}", flush=True)
    if mono_violations:
        print("  [WARN] Violations:", mono_violations)

    for rname, _, _ in det_rules:
        by_p = {}
        tot_f = tot_t = 0
        for prec in precs:
            f_s = sum(int(r["init_fail_total"].split("/")[0]) for r in det_summary if r["rule"] == rname and r["state_prec"] == prec)
            t_s = sum(int(r["init_fail_total"].split("/")[1]) for r in det_summary if r["rule"] == rname and r["state_prec"] == prec)
            by_p[prec] = f"{f_s}/{t_s}"
            tot_f += f_s
            tot_t += t_s
        print(f"  {rname:22s} | Q15={by_p['q15']:7s} Q12={by_p['q12']:7s} Q10={by_p['q10']:7s} Q7={by_p['q7_global']:7s} | Total={tot_f:3d}/{tot_t}")

    # Print specific Round 6 M1 cell: vision_dscnn_zero W4 CIL Q10
    print("\n  [R6-M1 Target Cell: vision_dscnn_zero, W4, CIL, Q10]")
    for rn in ("OAS_only_cq0", "Wigner_only_cq1.0", "QA-OAS_cq1.0", "QA-OAS_cq1.5", "QA-OAS_cq2.0", "QA-OAS-Cum_cq1.0", "QA-OAS-Cum_cq1.25"):
        r = det_idx[("vision_dscnn_zero", 4, "cil", "q10", rn)]
        print(
            f"    {rn:20s} | Last={r['last_acc_mean']:5.2f}+/-{r['last_acc_std']:4.2f} | "
            f"Fail={r['init_fail_total']:5s} | cond_p50={str(r['cond_p50']):>8s} cond_max={str(r['cond_max']):>10s} | "
            f"margin_min={r['margin_min']:+.3f}"
        )

    # ==========================================================================
    # MODULE 3B: Micro-Batch Streaming Requantization Stress Test
    # ==========================================================================
    print("\n[Module 3B / R56-B2] Running micro-batch streaming requantization audit...", flush=True)
    F_tr_d, y_tr_d, F_te_d, y_te_d, _, _ = feat_cache[("dscnn_zero", 8)]
    tr_d42, te_d42 = _build_tensor_splits_multiorder(F_tr_d, y_tr_d, F_te_d, y_te_d, 100, 10, "cil", 42)
    mb_rows = run_microbatch_requant_audit(tr_d42, te_d42, 100, "vision_dscnn_zero_W8_cil")
    _save_csv(mb_rows, SUMMARY / "r56_a8_microbatch_audit.csv")
    for r in mb_rows:
        print(
            f"  mb={r['mb_size']:4d} (T={r['n_requants']:3d}) {r['state_prec']:9s} | "
            f"emp/single={r['ratio_emp_over_single']:5.2f}x | emp/cum={r['ratio_emp_over_cum']:5.2f}x | "
            f"ok(single_c2={r['ok_single_cq2']}, cum_c1={r['ok_cum_cq1']}, cum_c125={r['ok_cum_cq125']})"
        )

    # ==========================================================================
    # MODULE 4 [R56-B3]: Controlled sqrt(D) Scaling + Fine-Grid CV
    # ==========================================================================
    print("\n[Module 4 / R56-B3] Running controlled synthetic sqrt(D) dimension scaling + fine-grid CV...", flush=True)
    dim_rows, slopes = run_controlled_dim_scaling()
    _save_csv(dim_rows, SUMMARY / "r56_dim_scaling_audit.csv")
    print("  Controlled synthetic log-log slopes (theoretical = 0.5000):", slopes)

    fine_cv_rows = run_fine_grid_cv(det_summary)
    _save_csv(fine_cv_rows, SUMMARY / "r56_cq_fine_cv.csv")
    for fam in ("QA-OAS_single_fine", "QA-OAS_cum_fine"):
        sub = [r for r in fine_cv_rows if r["family"] == fam]
        loto = [r for r in sub if r["cv_scheme"] == "LOTO_10fold"]
        cm = [r for r in sub if r["cv_scheme"] == "CrossModality_2fold"]
        print(
            f"  [Fine CV | {fam:20s}] LOTO selected={sorted(set(r['selected_cq'] for r in loto))} "
            f"(fails={sum(int(r['heldout_fails_4qprec'].split('/')[0]) for r in loto)}) | "
            f"CrossMod: v2a={cm[0]['selected_cq']}({cm[0]['heldout_fails_4qprec']}), "
            f"a2v={cm[1]['selected_cq']}({cm[1]['heldout_fails_4qprec']})"
        )

    # Print A8 summary statistics
    print("\n================ [R56-B2: A8 Spectral Ratio Summary Across All 1,056 Solves] ================")
    for prec in precs:
        sub = [r for r in a8_rows if r["state_prec"] == prec]
        rs = [float(r["ratio_cum_over_single"]) for r in sub]
        rc = [float(r["ratio_cum_over_cum_pred"]) for r in sub]
        r1 = [float(r["ratio_single_over_single_pred"]) for r in sub]
        fp_dead = sum(1 for r in sub if float(r["sigma_fp32_lmin"]) < 1e-8)
        print(
            f"  {prec:9s} (n={len(sub):3d}) | single/Wigner1: med={np.median(r1):.3f} max={np.max(r1):.3f} | "
            f"cum/Wigner1: med={np.median(rs):.3f} max={np.max(rs):.3f} | "
            f"cum/WignerCum1: med={np.median(rc):.3f} p95={np.percentile(rc,95):.3f} max={np.max(rc):.3f} | "
            f"fp32_near_zero={fp_dead}/{len(sub)}"
        )

    # Print B1 Base-CV Summary
    print("\n================ [R56-B1: Base-CV-Tuned Deep SLDA vs Default vs QA-OAS] ================")
    for sc in ("vision_mv2_50ov", "vision_dscnn_zero", "audio_kws_zero"):
        for sp, gp in [("q15", "q7"), ("q15", "q15"), ("q7_global", "q7")]:
            sub = [r for r in base_cv_rows if r["scenario"] == sc and r["state_prec"] == sp and r["gamma_prec"] == gp]
            eps_set = sorted(set(r["eps_cv_selected"] for r in sub))
            m_def = np.mean([r["slda_default_1e4_last"] for r in sub])
            m_cv = np.mean([r["slda_base_cv_last"] for r in sub])
            m_w2 = np.mean([r["wigner_only_cq2_last"] for r in sub])
            m_q2 = np.mean([r["qa_oas_cq2_last"] for r in sub])
            m_qc = np.mean([r["qa_oas_cum_cq125_last"] for r in sub])
            f_cv = sum(int(r["slda_base_cv_fail"].split("/")[0]) for r in sub)
            t_cv = sum(int(r["slda_base_cv_fail"].split("/")[1]) for r in sub)
            print(
                f"  {sc:18s} {sp:9s}/{gp:3s} | eps_cv={str(eps_set):16s} | "
                f"Def1e-4={m_def:5.2f} | BaseCV={m_cv:5.2f} (fail {f_cv}/{t_cv}) | "
                f"Wig2={m_w2:5.2f} | QA2={m_q2:5.2f} | QACum1.25={m_qc:5.2f}"
            )

    print(f"\n[R56-Suite] ALL MODULES COMPLETE in {time.time() - t0:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
