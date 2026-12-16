"""Round 3 Unified Rectification Suite (R3-A4, R3-B2, R3-B3, and R3-C1 Accuracy Rows).

Single-pass feature extraction per backbone to execute ALL zero-retraining Round 3 experiments
reproducibly on the exact P1/R2 3-random-class-ordering splits (seeds 42/43/44):
  1. R3-A4 (M9): Paired exact McNemar test + 10,000-iteration paired Bootstrap 95% CI on full
     test sets (N=10,000 CIFAR-100; official speaker-disjoint Speech Commands v2 test set) across
     Vision 2x2, Standard B50-Inc50, and Audio KWS -> `r3_paired_significance.csv`.
  2. R3-B2 (M6): Fixed-Shrinkage SLDA 7-point sweep eps in {2e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2}
     across {Q15, Q10, Q7} on the 3 W8 CIL tracks (MV2 50%-Ov., DSCNN Zero-Ov., Audio Zero-20)
     -> `r3_fixed_shrink_sweep_summary.csv`.
  3. R3-B3 (M1) & R3-C1 (M4): Evaluate MCU-feasible `DeepSLDA_Plastic_Q15Q15`, `FeCAM_Shared_Q15Q15`,
     and ultra-compact `TinyACL_v3_QA-OAS_Q7Q7` (<128 KB Peak SRAM) across Vision 2x2, Standard
     B50-Inc50, and Audio KWS -> `r3_{vision_multiorder,vision_std_b50inc50,kws}_patch_summary.csv`.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_e0c_adaptive_shrinkage import compute_oas_alpha, compute_quant_noise_floor
from run_kws_v3 import (
    extract_tensor_features,
    load_or_build_kws_dataset,
    make_kws_task_splits,
)
from run_p1_rectification import (
    _aggregate,
    _build_standard_b50_inc50_splits,
    _build_tensor_splits_multiorder,
    _eval_welford_detailed,
    _extract_full_cifar100_features,
    _get_ckpt_base50_order,
    _load_ckpt_strict_backbone,
    _save_csv,
)
from run_r2_gate_b_patch import _eval_cl_learner
from tinyacl.algorithms.baselines import DeepSLDACL, FeCAMCL, OFSCILPrototypeCL
from tinyacl.models.backbones import build_backbone
from tinyacl.models.quant_sim import QuantizedFeatureExtractor, quantize_tensor_fixed_point
from tinyacl.utils.metrics import compute_cl_metrics
from tinyacl.utils.seed import get_device, set_seed


# ==============================================================================
# Exact Two-Sided McNemar Test & Vectorized 10,000-Iter Paired Bootstrap 95% CI
# ==============================================================================
def exact_mcnemar_p(n10: int, n01: int) -> float:
    """Exact two-sided binomial McNemar p-value using log-gamma (zero scipy dependency)."""
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    log_half_n = -n * math.log(2.0)
    lgamma_n1 = math.lgamma(n + 1)
    # Sum exact probabilities for i = 0..k
    tail = 0.0
    for i in range(k + 1):
        log_p = lgamma_n1 - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
        tail += math.exp(log_p)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci95(
    correct_a: np.ndarray,
    correct_b: np.ndarray,
    n_boot: int = 10000,
    seed: int = 20261216,
) -> Tuple[float, float, float]:
    """Paired bootstrap on per-sample accuracy difference d_i = a_i - b_i in {-1, 0, +1} (returns pp)."""
    diff = (correct_a.astype(np.int8) - correct_b.astype(np.int8))
    n = diff.shape[0]
    n10 = int(np.sum(diff == 1))
    n01 = int(np.sum(diff == -1))
    n00 = n - n10 - n01
    point_pp = 100.0 * (n10 - n01) / float(n)

    # Exact multinomial bootstrap over (n10, n01, n00) — algebraically identical to
    # drawing N indices with replacement, while 500x faster & exact!
    rng = np.random.default_rng(seed)
    probs = np.array([n10 / n, n01 / n, n00 / n], dtype=np.float64)
    draws = rng.multinomial(n, probs, size=n_boot)  # [n_boot, 3]
    boot_diffs_pp = 100.0 * (draws[:, 0] - draws[:, 1]) / float(n)
    lo, hi = np.percentile(boot_diffs_pp, [2.5, 97.5])
    return float(point_pp), float(lo), float(hi)


def _sig_label(p_val: float, ci_lo: float, ci_hi: float) -> str:
    if ci_lo <= 0.0 <= ci_hi or p_val >= 0.05:
        return "ns"
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    return "*"


# ==============================================================================
# Final-Task Per-Sample Correctness Extractors (for R3-A4)
# ==============================================================================
@torch.no_grad()
def _welford_final_correct(
    tr_f: List[Tuple[torch.Tensor, torch.Tensor]],
    te_f: List[Tuple[torch.Tensor, torch.Tensor]],
    K: int,
    state_prec: str,
    gamma_prec: str,
    c_q: float,
    device: torch.device,
) -> np.ndarray:
    """Run exact TinyACL Chan/Welford QA-OAS through all T tasks and return per-sample boolean correctness."""
    D = tr_f[0][0].shape[1]
    S_acc = torch.zeros(D, D, device=device, dtype=torch.float32)
    C = torch.zeros(D, K, device=device, dtype=torch.float32)
    counts = torch.zeros(K, device=device, dtype=torch.float32)
    N_total = 0.0
    eye = torch.eye(D, device=device, dtype=torch.float32)

    for zf_cpu, yf_cpu in tr_f:
        zf = zf_cpu.to(device)
        yf = yf_cpu.to(device, dtype=torch.long)
        Y = torch.zeros(zf.shape[0], K, device=device, dtype=torch.float32)
        Y.scatter_(1, yf.unsqueeze(1), 1.0)
        delta_S = torch.zeros(D, D, device=device, dtype=torch.float32)
        for c_idx in torch.unique(yf).tolist():
            mask_c = yf == c_idx
            zc = zf[mask_c]
            m_c = float(zc.shape[0])
            mean_b = zc.mean(dim=0)
            zc_c = zc - mean_b.unsqueeze(0)
            delta_S = delta_S + zc_c.T @ zc_c
            n_old = float(counts[c_idx].item())
            if n_old > 0.0:
                diff = mean_b - (C[:, c_idx] / n_old)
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
    alpha_eff = compute_oas_alpha(S, N_total) + float(c_q) * compute_quant_noise_floor(S_sym, N_total, state_prec)
    reg_mat = S + alpha_eff * eye
    L = None
    try:
        L = torch.linalg.cholesky(reg_mat)
    except RuntimeError:
        jitter = max(1e-5, alpha_eff * 0.5)
        for _ in range(8):
            try:
                L = torch.linalg.cholesky(reg_mat + jitter * eye)
                break
            except RuntimeError:
                jitter *= 4.0
    W = torch.cholesky_solve(mu_cls, L) if L is not None else (torch.linalg.pinv(reg_mat) @ mu_cls)
    bias = -0.5 * (mu_cls * W).sum(dim=0)
    unseen = counts <= 0

    all_xte = torch.cat([x for x, _ in te_f], dim=0).to(device)
    all_yte = torch.cat([y for _, y in te_f], dim=0)
    logits = (all_xte @ W + bias.unsqueeze(0)).masked_fill(unseen.unsqueeze(0), -1e9)
    preds = logits.argmax(dim=1).cpu()
    return (preds == all_yte).numpy()


@torch.no_grad()
def _module_final_correct(
    learner: torch.nn.Module,
    tr_f: List[Tuple[torch.Tensor, torch.Tensor]],
    te_f: List[Tuple[torch.Tensor, torch.Tensor]],
    device: torch.device,
) -> np.ndarray:
    for zf, yf in tr_f:
        learner.fit_task(zf.to(device), yf.to(device))
    all_xte = torch.cat([x for x, _ in te_f], dim=0).to(device)
    all_yte = torch.cat([y for _, y in te_f], dim=0)
    preds = learner.predict(all_xte).argmax(dim=1).cpu()
    return (preds == all_yte).numpy()


def _run_paired_tests_for_split(
    scenario: str,
    protocol: str,
    tr_f: List[Tuple[torch.Tensor, torch.Tensor]],
    te_f: List[Tuple[torch.Tensor, torch.Tensor]],
    D: int,
    K: int,
    device: torch.device,
) -> List[Dict[str, object]]:
    """Run all key methods on seed-42 split and compute exact McNemar + 10k Bootstrap 95% CI."""
    set_seed(42)
    corr: Dict[str, np.ndarray] = {
        "O-FSCIL_Proto_INT8": _module_final_correct(OFSCILPrototypeCL(D, K, "q7").to(device), tr_f, te_f, device),
        "DeepSLDA_Plastic_Q15Q7": _module_final_correct(
            DeepSLDACL(D, K, shrinkage=1e-4, plastic=True, cov_precision="q15", proto_precision="q7").to(device),
            tr_f, te_f, device,
        ),
        "DeepSLDA_Plastic_Q15Q15": _module_final_correct(
            DeepSLDACL(D, K, shrinkage=1e-4, plastic=True, cov_precision="q15", proto_precision="q15").to(device),
            tr_f, te_f, device,
        ),
        "FeCAM_Shared_Q15Q7": _module_final_correct(
            FeCAMCL(D, K, per_class_cov=False, cov_precision="q15", proto_precision="q7").to(device),
            tr_f, te_f, device,
        ),
        "FeCAM_Shared_Q15Q15": _module_final_correct(
            FeCAMCL(D, K, per_class_cov=False, cov_precision="q15", proto_precision="q15").to(device),
            tr_f, te_f, device,
        ),
        "TinyACL_v3_QA-OAS_Q7Q7": _welford_final_correct(tr_f, te_f, K, "q7_global", "q7", 2.0, device),
        "TinyACL_v3_QA-OAS_Q15Q7": _welford_final_correct(tr_f, te_f, K, "q15", "q7", 2.0, device),
        "TinyACL_v3_QA-OAS_Q15Q15": _welford_final_correct(tr_f, te_f, K, "q15", "q15", 2.0, device),
    }

    comparisons = [
        ("TinyACL_v3_QA-OAS_Q15Q7", "DeepSLDA_Plastic_Q15Q7", "same_prec_Q15Q7"),
        ("TinyACL_v3_QA-OAS_Q15Q7", "FeCAM_Shared_Q15Q7", "same_prec_Q15Q7"),
        ("TinyACL_v3_QA-OAS_Q15Q15", "DeepSLDA_Plastic_Q15Q15", "same_prec_Q15Q15"),
        ("TinyACL_v3_QA-OAS_Q15Q15", "FeCAM_Shared_Q15Q15", "same_prec_Q15Q15"),
        ("TinyACL_v3_QA-OAS_Q15Q15", "DeepSLDA_Plastic_Q15Q7", "iso_sram"),
        ("TinyACL_v3_QA-OAS_Q15Q15", "FeCAM_Shared_Q15Q7", "iso_sram"),
        ("TinyACL_v3_QA-OAS_Q15Q15", "O-FSCIL_Proto_INT8", "vs_1st_order"),
        ("TinyACL_v3_QA-OAS_Q15Q15", "TinyACL_v3_QA-OAS_Q15Q7", "proto_q15_vs_q7"),
    ]
    rows: List[Dict[str, object]] = []
    for ma, mb, cmp_type in comparisons:
        ca, cb = corr[ma], corr[mb]
        n = int(ca.shape[0])
        n10 = int(np.sum(ca & (~cb)))
        n01 = int(np.sum((~ca) & cb))
        p_val = exact_mcnemar_p(n10, n01)
        diff_pp, lo, hi = paired_bootstrap_ci95(ca, cb, n_boot=10000)
        rows.append({
            "scenario": scenario,
            "protocol": protocol,
            "comparison_type": cmp_type,
            "method_a": ma,
            "method_b": mb,
            "n_test": n,
            "acc_a": round(100.0 * float(ca.mean()), 2),
            "acc_b": round(100.0 * float(cb.mean()), 2),
            "delta_pp": round(diff_pp, 2),
            "ci95_lo": round(lo, 2),
            "ci95_hi": round(hi, 2),
            "n10_a_wins": n10,
            "n01_b_wins": n01,
            "mcnemar_p": f"{p_val:.3e}",
            "sig": _sig_label(p_val, lo, hi),
        })
    return rows


# ==============================================================================
# R3-B2: Fixed-Shrinkage SLDA 7-Point Sweep (Exact Hayes & Kanan Form)
# ==============================================================================
@torch.no_grad()
def _eval_fixed_shrink_sweep_one(
    tr_f: List[Tuple[torch.Tensor, torch.Tensor]],
    te_f: List[Tuple[torch.Tensor, torch.Tensor]],
    K: int,
    eps: float,
    state_prec: str,
    device: torch.device,
) -> Dict[str, object]:
    """Evaluate online Welford covariance + exact Deep SLDA shrinkage `(1 - eps)*S + eps*I`."""
    D = tr_f[0][0].shape[1]
    T = len(tr_f)
    acc_mat = np.zeros((T, T), dtype=np.float64)
    S_acc = torch.zeros(D, D, device=device, dtype=torch.float32)
    C = torch.zeros(D, K, device=device, dtype=torch.float32)
    counts = torch.zeros(K, device=device, dtype=torch.float32)
    N_total = 0.0
    eye = torch.eye(D, device=device, dtype=torch.float32)

    init_fails = 0
    total_retries = 0

    for t in range(T):
        zf = tr_f[t][0].to(device)
        yf = tr_f[t][1].to(device, dtype=torch.long)
        Y = torch.zeros(zf.shape[0], K, device=device, dtype=torch.float32)
        Y.scatter_(1, yf.unsqueeze(1), 1.0)
        delta_S = torch.zeros(D, D, device=device, dtype=torch.float32)
        for c_idx in torch.unique(yf).tolist():
            mask_c = yf == c_idx
            zc = zf[mask_c]
            m_c = float(zc.shape[0])
            mean_b = zc.mean(dim=0)
            zc_c = zc - mean_b.unsqueeze(0)
            delta_S = delta_S + zc_c.T @ zc_c
            n_old = float(counts[c_idx].item())
            if n_old > 0.0:
                diff = mean_b - (C[:, c_idx] / n_old)
                delta_S = delta_S + (n_old * m_c / (n_old + m_c)) * torch.outer(diff, diff)
        S_acc = quantize_tensor_fixed_point(S_acc + delta_S, precision=state_prec)
        C = quantize_tensor_fixed_point(C + zf.T @ Y, precision="q7", block_dim=0)
        counts = counts + Y.sum(dim=0)
        N_total += float(zf.shape[0])

        S_sym = 0.5 * (S_acc + S_acc.T)
        S = S_sym / max(N_total, 1.0)
        seen_c = counts > 0
        mu_cls = torch.zeros_like(C)
        mu_cls[:, seen_c] = C[:, seen_c] / counts[seen_c].unsqueeze(0)

        reg_mat = (1.0 - eps) * S + eps * eye
        L = None
        try:
            L = torch.linalg.cholesky(reg_mat)
        except RuntimeError:
            init_fails += 1
            jitter = max(1e-5, eps * 0.5)
            for _ in range(8):
                total_retries += 1
                try:
                    L = torch.linalg.cholesky(reg_mat + jitter * eye)
                    break
                except RuntimeError:
                    jitter *= 4.0

        W = torch.cholesky_solve(mu_cls, L) if L is not None else (torch.linalg.pinv(reg_mat) @ mu_cls)
        bias = -0.5 * (mu_cls * W).sum(dim=0)
        unseen = counts <= 0
        for j in range(t + 1):
            xte = te_f[j][0].to(device)
            logits = (xte @ W + bias.unsqueeze(0)).masked_fill(unseen.unsqueeze(0), -1e9)
            preds = logits.argmax(dim=1).cpu()
            acc_mat[t, j] = 100.0 * float((preds == te_f[j][1]).float().mean().item())

    cl = compute_cl_metrics(acc_mat)
    return {
        "aia": round(cl.avg_incremental_acc, 2),
        "last_acc": round(cl.last_avg_acc, 2),
        "forgetting": round(cl.avg_forgetting, 2),
        "init_fail_cnt": init_fails,
        "num_tasks": T,
        "total_retries": total_retries,
    }


# ==============================================================================
# R3-B3 + R3-C1 New Arms Runner
# ==============================================================================
def _run_r3_new_arms(
    scenario: str,
    protocol: str,
    seed: int,
    tr_f: List[Tuple[torch.Tensor, torch.Tensor]],
    te_f: List[Tuple[torch.Tensor, torch.Tensor]],
    D: int,
    K: int,
    base_set: Optional[set],
    device: torch.device,
) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []

    def _rec(method: str, res: Dict[str, object]) -> None:
        out.append({
            "scenario": scenario,
            "protocol": protocol,
            "seed": seed,
            "method": method,
            "aia": res["aia"],
            "last_acc": res["last_acc"],
            "forgetting": res["forgetting"],
            "base50_acc": res.get("base50_acc", "N/A"),
            "novel50_acc": res.get("novel50_acc", "N/A"),
            "init_fail_cnt": int(res.get("init_fail_cnt", 0)),
            "num_tasks": int(res.get("num_tasks", len(tr_f))),
        })

    # 1. Deep SLDA (Plastic, Dense Q15/Q15)
    set_seed(seed)
    m_slda = DeepSLDACL(D, K, shrinkage=1e-4, plastic=True, cov_precision="q15", proto_precision="q15").to(device)
    _rec("DeepSLDA_Plastic_Q15Q15", _eval_cl_learner(m_slda, tr_f, te_f, base_set, device))

    # 2. FeCAM-Shared (Dense Q15/Q15, no resident inverse)
    set_seed(seed)
    m_fecam = FeCAMCL(D, K, per_class_cov=False, cov_precision="q15", proto_precision="q15").to(device)
    _rec("FeCAM_Shared_Q15Q15", _eval_cl_learner(m_fecam, tr_f, te_f, base_set, device))

    # 3. TinyACL v3.0 (QA-OAS, Q7/Q7 — Ultra-Compact <128 KB mode, c_q=2.0)
    res_q7q7 = _eval_welford_detailed(
        tr_f=tr_f, te_f=te_f, num_classes=K, rule_name="QA-OAS_Q7Q7",
        shrink_mode="qa_oas", fixed_alpha=0.0, c_q=2.0,
        state_prec="q7_global", gamma_prec="q7", device=device, base_set=base_set,
    )
    _rec("TinyACL_v3_QA-OAS_Q7Q7", res_q7q7)

    return out


def run_all_r3(args: argparse.Namespace, out_dir: Path, device: torch.device) -> None:
    data_root = Path(args.data_root)
    seeds = args.seeds
    eps_grid = [2e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
    sweep_precs = ["q15", "q10", "q7_global"]

    sig_rows: List[Dict[str, object]] = []
    sweep_raw: List[Dict[str, object]] = []
    vis_multi_raw: List[Dict[str, object]] = []
    vis_std_raw: List[Dict[str, object]] = []
    kws_raw: List[Dict[str, object]] = []

    # ------------------------------------------------------------------
    # PART A: Vision (4 Backbones, Single Feature Extraction Each)
    # ------------------------------------------------------------------
    vision_specs = [
        ("mv2_50ov", "mobilenetv2_tiny", Path(args.ckpt_mv2_c100), True, True),
        ("dscnn_50ov", "tiny_dscnn", Path(args.ckpt_dscnn_c100), True, False),
        ("mv2_zero", "mobilenetv2_tiny", Path(args.ckpt_mv2_c10), False, False),
        ("dscnn_zero", "tiny_dscnn", Path(args.ckpt_dscnn_c10), False, True),
    ]

    for scen, bb, ckpt_p, has_base50, do_sweep in vision_specs:
        print(f"\n[R3 Vision] Extracting W8A8 features for {scen} ({bb})...", flush=True)
        F_tr, y_tr, F_te, y_te, ckpt, D = _extract_full_cifar100_features(bb, ckpt_p, 8, data_root, device)
        base_set: Optional[set] = None
        base_cls_list, novel_cls_list = [], []
        if has_base50:
            base_cls_list, novel_cls_list = _get_ckpt_base50_order(ckpt)
            base_set = set(base_cls_list)

        # Vision 2x2 (CIL + Si-Blurry)
        for proto in ("cil", "si_blurry"):
            for seed in seeds:
                tr_f, te_f = _build_tensor_splits_multiorder(F_tr, y_tr, F_te, y_te, 100, 10, proto, seed)
                # R3-B3 + R3-C1 new arms
                vis_multi_raw.extend(_run_r3_new_arms(scen, proto, seed, tr_f, te_f, D, 100, base_set, device))
                # R3-A4 paired significance on seed 42 (canonical full test set)
                if seed == 42:
                    sig_rows.extend(_run_paired_tests_for_split(scen, proto, tr_f, te_f, D, 100, device))
                # R3-B2 fixed-shrinkage sweep on W8 CIL for MV2 50%-Ov. and DSCNN Zero-Ov.
                if do_sweep and proto == "cil":
                    sw_scen = f"vision_{scen}"
                    for sp in sweep_precs:
                        for eps in eps_grid:
                            r = _eval_fixed_shrink_sweep_one(tr_f, te_f, 100, eps, sp, device)
                            r.update({"scenario": sw_scen, "state_prec": sp, "rule": f"Fixed_{eps:.0e}", "eps": eps, "seed": seed})
                            sweep_raw.append(r)
                        # Reference QA-OAS (c_q=2.0) on identical split (keep identical CSV schema)
                        rq_full = _eval_welford_detailed(tr_f, te_f, 100, "QA-OAS_cq2.0", "qa_oas", 0.0, 2.0, sp, "q7", device)
                        rq = {
                            "aia": rq_full["aia"], "last_acc": rq_full["last_acc"], "forgetting": rq_full["forgetting"],
                            "init_fail_cnt": rq_full["init_fail_cnt"], "num_tasks": rq_full["num_tasks"],
                            "total_retries": rq_full["total_retries"],
                            "scenario": sw_scen, "state_prec": sp, "rule": "QA-OAS_cq2.0", "eps": -1.0, "seed": seed,
                        }
                        sweep_raw.append(rq)
            print(f"  [R3 Vision | {scen:10s} | {proto:9s}] done", flush=True)

        # Standard B50-Inc50
        if has_base50:
            for seed in seeds:
                tr_f, te_f = _build_standard_b50_inc50_splits(F_tr, y_tr, F_te, y_te, base_cls_list, novel_cls_list, 10, seed)
                vis_std_raw.extend(_run_r3_new_arms(f"{scen}_std_b50inc50", "std_b50_inc50", seed, tr_f, te_f, D, 100, base_set, device))
                if seed == 42:
                    # Evaluate paired test on Novel-50 tasks (te_f[1:], N=5,000), which directly govern 10/11 of Table 4 Last Acc & Novel-50!
                    sig_rows.extend(_run_paired_tests_for_split(f"{scen}_std_b50inc50", "std_b50_inc50", tr_f, te_f[1:], D, 100, device))
            print(f"  [R3 Vision | {scen:10s} | std_b50  ] done", flush=True)

    # ------------------------------------------------------------------
    # PART B: Audio KWS (Speech Commands v2)
    # ------------------------------------------------------------------
    if not args.skip_kws:
        print("\n[R3 Audio KWS] Loading/extracting Speech Commands v2 W8A8 features...", flush=True)
        X_tr_k, y_tr_k, X_te_k, y_te_k, _ = load_or_build_kws_dataset(data_root, device, synthetic_audio=False, seed=42)
        bb_k = build_backbone("tiny_dscnn", num_classes=35, width_mult=1.0)
        ckpt_k = _load_ckpt_strict_backbone(bb_k, Path(args.ckpt_kws))
        ext_k = QuantizedFeatureExtractor(bb_k, weight_bits=8, act_bits=8, l2_normalize=True).to(device)
        F_tr_k = extract_tensor_features(ext_k, X_tr_k, device, batch_size=512)
        F_te_k = extract_tensor_features(ext_k, X_te_k, device, batch_size=512)
        D_k = ext_k.feat_dim

        base15_ids = ckpt_k.get("base_classes", [])
        if not base15_ids:
            rng_k = np.random.default_rng(42)
            perm_k = np.arange(35)
            rng_k.shuffle(perm_k)
            base15_ids = sorted(perm_k[:15].tolist())
        novel20_ids = sorted([i for i in range(35) if i not in set(base15_ids)])

        for scen, cls_subset, n_tasks, do_sweep in [
            ("kws_all35", list(range(35)), 7, False),
            ("kws_zero20", novel20_ids, 4, True),
        ]:
            for proto in ("cil", "si_blurry"):
                for seed in seeds:
                    tr_f, te_f, K_s = make_kws_task_splits(F_tr_k, y_tr_k, F_te_k, y_te_k, cls_subset, n_tasks, proto, seed)
                    kws_raw.extend(_run_r3_new_arms(scen, proto, seed, tr_f, te_f, D_k, K_s, None, device))
                    if seed == 42:
                        sig_rows.extend(_run_paired_tests_for_split(scen, proto, tr_f, te_f, D_k, K_s, device))
                    if do_sweep and proto == "cil":
                        for sp in sweep_precs:
                            for eps in eps_grid:
                                r = _eval_fixed_shrink_sweep_one(tr_f, te_f, K_s, eps, sp, device)
                                r.update({"scenario": "audio_kws_zero", "state_prec": sp, "rule": f"Fixed_{eps:.0e}", "eps": eps, "seed": seed})
                                sweep_raw.append(r)
                            rq_full = _eval_welford_detailed(tr_f, te_f, K_s, "QA-OAS_cq2.0", "qa_oas", 0.0, 2.0, sp, "q7", device)
                            rq = {
                                "aia": rq_full["aia"], "last_acc": rq_full["last_acc"], "forgetting": rq_full["forgetting"],
                                "init_fail_cnt": rq_full["init_fail_cnt"], "num_tasks": rq_full["num_tasks"],
                                "total_retries": rq_full["total_retries"],
                                "scenario": "audio_kws_zero", "state_prec": sp, "rule": "QA-OAS_cq2.0", "eps": -1.0, "seed": seed,
                            }
                            sweep_raw.append(rq)
                print(f"  [R3 Audio  | {scen:10s} | {proto:9s}] done", flush=True)

    # Save raw & aggregated CSVs
    sum_vis_multi = _aggregate(vis_multi_raw, ("scenario", "protocol", "method"))
    sum_vis_std = _aggregate(vis_std_raw, ("scenario", "protocol", "method"))
    sum_kws = _aggregate(kws_raw, ("scenario", "protocol", "method"))
    sum_sweep = _aggregate(sweep_raw, ("scenario", "state_prec", "rule"))

    _save_csv(sig_rows, out_dir / "r3_paired_significance.csv")
    _save_csv(sweep_raw, out_dir / "r3_fixed_shrink_sweep_raw.csv")
    _save_csv(sum_sweep, out_dir / "r3_fixed_shrink_sweep_summary.csv")
    _save_csv(vis_multi_raw, out_dir / "r3_vision_multiorder_patch_raw.csv")
    _save_csv(sum_vis_multi, out_dir / "r3_vision_multiorder_patch_summary.csv")
    _save_csv(vis_std_raw, out_dir / "r3_vision_std_b50inc50_patch_raw.csv")
    _save_csv(sum_vis_std, out_dir / "r3_vision_std_b50inc50_patch_summary.csv")
    if kws_raw:
        _save_csv(kws_raw, out_dir / "r3_kws_patch_raw.csv")
        _save_csv(sum_kws, out_dir / "r3_kws_patch_summary.csv")

    if args.sync_summary:
        res_sum = ROOT / "results_summary"
        _save_csv(sig_rows, res_sum / "r3_paired_significance.csv")
        _save_csv(sum_sweep, res_sum / "r3_fixed_shrink_sweep_summary.csv")
        _save_csv(sum_vis_multi, res_sum / "r3_vision_multiorder_patch_summary.csv")
        _save_csv(sum_vis_std, res_sum / "r3_vision_std_b50inc50_patch_summary.csv")
        if sum_kws:
            _save_csv(sum_kws, res_sum / "r3_kws_patch_summary.csv")
        print(f"\n[R3] Synced ALL summary CSVs into {res_sum}", flush=True)

    print("\n================ [R3-A4: Paired McNemar & 10k Bootstrap 95% CI Summary] ================")
    for r in sig_rows:
        if r["comparison_type"] in ("same_prec_Q15Q7", "same_prec_Q15Q15", "iso_sram"):
            print(
                f"  {r['scenario']:22s} | {r['protocol']:12s} | {r['comparison_type']:16s} | "
                f"{r['method_a']:24s} vs {r['method_b']:23s} | "
                f"d={r['delta_pp']:+5.2f} pp [{r['ci95_lo']:+5.2f}, {r['ci95_hi']:+5.2f}] | "
                f"p={r['mcnemar_p']} ({r['sig']})"
            )

    print("\n================ [R3-B2: Fixed-Shrinkage 7-Point Sweep (Q15 / Q10 / Q7)] ================")
    for r in sum_sweep:
        print(
            f"  {r['scenario']:18s} | {r['state_prec']:9s} | {r['rule']:13s} | "
            f"Last={r['last_acc_mean']:5.2f}+/-{r['last_acc_std']:4.2f}% | "
            f"Fail={r['init_fail_total']:>5s} | Retries={r['retries_total']}"
        )

    print("\n================ [R3-B3 & R3-C1: Dense Q15/Q15 Baselines & TinyACL Q7/Q7] ================")
    for tag, rows in [("VISION_2x2", sum_vis_multi), ("STD_B50", sum_vis_std), ("AUDIO_KWS", sum_kws)]:
        print(f"--- {tag} ---")
        for r in rows:
            print(
                f"  {r['scenario']:22s} | {r['protocol']:12s} | {r['method']:25s} | "
                f"AIA={r['aia_mean']:5.2f}+/-{r['aia_std']:4.2f} | "
                f"Last={r['last_acc_mean']:5.2f}+/-{r['last_acc_std']:4.2f} | Fail={r['init_fail_total']}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 3 Unified Rectification Suite (R3-A4, R3-B2, R3-B3, R3-C1)")
    parser.add_argument("--data-root", type=str, default=str(ROOT / "base-session" / "dataset"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "r3_rectification"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--ckpt-mv2-c100", type=str, required=True)
    parser.add_argument("--ckpt-dscnn-c100", type=str, required=True)
    parser.add_argument("--ckpt-mv2-c10", type=str, required=True)
    parser.add_argument("--ckpt-dscnn-c10", type=str, required=True)
    parser.add_argument("--ckpt-kws", type=str, required=True)
    parser.add_argument("--skip-kws", action="store_true")
    parser.add_argument("--sync-summary", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    print(f"[R3] Device={device} | OutDir={out_dir} | Seeds={args.seeds}", flush=True)
    run_all_r3(args, out_dir, device)
    print(f"\n[R3] ALL DONE! Results written to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
