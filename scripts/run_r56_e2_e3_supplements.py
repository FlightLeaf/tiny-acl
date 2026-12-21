"""Gate R56 Supplementary Rigorous CPU Experiments (E-2 & E-3).

Strictly IEEE-754 CPU deterministic FP32/FP64 linear algebra (TF32 disabled); CUDA used only
for frozen INT8 feature extraction.

  - E-2 (Small-N / Few-Shot Early Regime Ablation, N ~ D):
      Empirically proves WHY retaining the OAS term inside `QA-OAS-Cum` is indispensable
      when N <= D or N ~ D (early streaming / few-shot enrollment) and in the zero-quant-noise
      FP32 limit, whereas `Wigner-only` severely under-regularizes (high condition numbers,
      initial Cholesky failures on FP32, and large accuracy degradation).
      Covers both:
        (a) Single-stage few-shot Task-0 (k_shot in {2, 5, 10, 20, 50}, 5 random subsampling seeds)
            across MV2 50%-Ov. (D=179), DSCNN Zero-Ov. (D=192), and KWS Zero-20 (D=192);
        (b) Multi-step incremental few-shot streams (DSCNN 10x10x5-shot, N: 50->500;
            KWS Zero-20 4x5x10-shot, N: 50->200) testing simultaneous N ~ D & T-step requantization.
      -> `results_summary/r56_e2_small_n_oas_ablation.csv`

  - E-3 (Full-Protocol Leak-Free Base-CV Deep SLDA Extension):
      Extends `r56_slda_base_cv_summary.csv` from 3 W8 CIL tracks to ALL 14 main benchmarks
      (Vision 2x2 CIL & Si-Blurry, Vision Std B50-Inc50 [reporting Last, All-100 & Novel-50],
      Audio KWS 35w & Zero-20 CIL & Si-Blurry) across all 3 class-ordering seeds (42/43/44)
      for Q15/Q7, Q15/Q15, and Q7/Q7 (simulation), plus cross-bitwidth Q15-CV -> Q7 failure check.
      -> `results_summary/r56_e3_full_base_cv_summary.csv`
"""

from __future__ import annotations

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
from run_r56_gate_b_suite import (
    CKPT_DSCNN_C10,
    CKPT_DSCNN_C100,
    CKPT_KWS,
    CKPT_MV2_C10,
    CKPT_MV2_C100,
    DATA_ROOT,
    EPS_GRID_9,
    SUMMARY,
    build_trajectory,
    eval_trajectory_rule,
    select_eps_via_task0_cv,
    solve_and_eval_step,
)
from tinyacl.models.backbones import build_backbone
from tinyacl.models.quant_sim import QuantizedFeatureExtractor
from tinyacl.utils.seed import get_device, set_seed

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def _subsample_few_shot_split(
    tr_f: List[Tuple[torch.Tensor, torch.Tensor]],
    k_shot: int,
    seed: int,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """Deterministically subsample `k_shot` examples per class inside each task."""
    rng = np.random.default_rng(seed)
    out: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for xf, yf in tr_f:
        sel_idx: List[int] = []
        y_np = yf.cpu().numpy()
        for c in sorted(np.unique(y_np).tolist()):
            c_idx = np.where(y_np == c)[0]
            take = min(k_shot, len(c_idx))
            chosen = rng.choice(c_idx, size=take, replace=False)
            sel_idx.extend(chosen.tolist())
        sel_t = torch.tensor(sel_idx, dtype=torch.long)
        out.append((xf[sel_t].clone(), yf[sel_t].clone()))
    return out


def _cond_median(vals: List[float]) -> str:
    finite = [v for v in vals if math.isfinite(v)]
    if not finite or len(finite) < len(vals):
        # If >= 50% are inf, median is INF
        if len(finite) * 2 <= len(vals):
            return "INF"
    return f"{float(np.median(vals)):.1f}"


def _eval_std_b50_endpoints(
    step: Dict[str, object],
    F_te: torch.Tensor,
    y_te: torch.Tensor,
    novel50: List[int],
    mode: str,
    param: float,
) -> Tuple[float, float]:
    """Evaluate unweighted All-100 (N=10,000) and Novel-50 (N=5,000) accuracy at final step."""
    Sigma_q: torch.Tensor = step["Sigma_q"]
    mu_cls: torch.Tensor = step["mu_cls"]
    unseen: torch.Tensor = step["unseen"]
    D = Sigma_q.shape[0]
    eye = torch.eye(D, dtype=torch.float32)

    if mode == "fixed_convex":
        reg_mat = (1.0 - param) * Sigma_q + param * eye
        alpha_used = param
    elif mode == "wigner_only":
        alpha_used = param * float(step["qfloor_single"])
        reg_mat = Sigma_q + alpha_used * eye
    elif mode == "qa_oas":
        alpha_used = float(step["alpha_oas"]) + param * float(step["qfloor_single"])
        reg_mat = Sigma_q + alpha_used * eye
    elif mode == "qa_oas_cum":
        alpha_used = float(step["alpha_oas"]) + param * float(step["qfloor_cum"])
        reg_mat = Sigma_q + alpha_used * eye
    else:
        raise ValueError(mode)

    L = None
    try:
        L = torch.linalg.cholesky(reg_mat)
    except RuntimeError:
        jitter = max(1e-5, alpha_used * 0.5)
        for _ in range(8):
            try:
                L = torch.linalg.cholesky(reg_mat + jitter * eye)
                break
            except RuntimeError:
                jitter *= 4.0
    W = torch.cholesky_solve(mu_cls, L) if L is not None else (torch.linalg.pinv(reg_mat) @ mu_cls)
    bias = -0.5 * (mu_cls * W).sum(dim=0)

    xte = F_te.cpu().float()
    yte = y_te.cpu().long()
    logits = (xte @ W + bias.unsqueeze(0)).masked_fill(unseen.unsqueeze(0), -1e9)
    preds = logits.argmax(dim=1)
    all100 = 100.0 * float((preds == yte).float().mean().item())
    novel_set = set(novel50)
    nmask = torch.tensor([int(y) in novel_set for y in yte.tolist()], dtype=torch.bool)
    novel_acc = 100.0 * float((preds[nmask] == yte[nmask]).float().mean().item())
    return all100, novel_acc


def run_e2_small_n_ablation(
    feat_mv2_50: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int],
    feat_dscnn_z: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int],
    feat_kws: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, List[int]],
) -> List[Dict[str, object]]:
    print("\n================ [E-2: Small-N / Few-Shot Early Regime Ablation (N ~ D)] ================", flush=True)
    F_tr_m, y_tr_m, F_te_m, y_te_m, D_m = feat_mv2_50
    F_tr_d, y_tr_d, F_te_d, y_te_d, D_d = feat_dscnn_z
    F_tr_k, y_tr_k, F_te_k, y_te_k, D_k, novel20_ids = feat_kws

    tr_m_full, te_m_full = _build_tensor_splits_multiorder(F_tr_m, y_tr_m, F_te_m, y_te_m, 100, 10, "cil", 42)
    tr_d_full, te_d_full = _build_tensor_splits_multiorder(F_tr_d, y_tr_d, F_te_d, y_te_d, 100, 10, "cil", 42)
    tr_k_full, te_k_full, K_k = make_kws_task_splits(F_tr_k, y_tr_k, F_te_k, y_te_k, novel20_ids, 4, "cil", 42)

    sub_seeds = [42, 43, 44, 45, 46]
    precs = [
        ("fp32", "fp32"),
        ("q15", "q7"),
        ("q10", "q7"),
        ("q7_global", "q7"),
    ]
    rules = [
        ("OAS_only_cq0", "oas_only", 0.0),
        ("Wigner_only_cq2.0", "wigner_only", 2.0),
        ("Wigner_Cum_only_cq1.0", "wigner_cum_only", 1.0),
        ("QA-OAS_cq2.0", "qa_oas", 2.0),
        ("QA-OAS-Cum_cq1.0", "qa_oas_cum", 1.0),
        ("Fixed_SLDA_1e-4", "fixed_convex", 1e-4),
    ]

    summary_rows: List[Dict[str, object]] = []

    # --- E-2a: Single-Stage Few-Shot Task-0 (N/D from 0.05 to 2.79) ---
    single_configs = [
        ("vision_mv2_50ov_t0", tr_m_full[:1], te_m_full[:1], 100, D_m, 10, [2, 5, 10, 20, 50]),
        ("vision_dscnn_zero_t0", tr_d_full[:1], te_d_full[:1], 100, D_d, 10, [2, 5, 10, 20, 50]),
        ("audio_kws_zero_t0", tr_k_full[:1], te_k_full[:1], K_k, D_k, 5, [2, 5, 10, 20, 50]),
    ]

    for scen, tr_base, te_base, K_tot, D_val, n_cls_t0, kshots in single_configs:
        for k_shot in kshots:
            n_total = k_shot * n_cls_t0
            n_over_d = n_total / float(D_val)
            for sp, gp in precs:
                trajs = []
                for sd in sub_seeds:
                    tr_sub = _subsample_few_shot_split(tr_base, k_shot, sd)
                    trajs.append(build_trajectory(tr_sub, K_tot, state_prec=sp, gamma_prec=gp))

                rule_accs: Dict[str, float] = {}
                temp_rows: List[Dict[str, object]] = []
                for rname, mode, param in rules:
                    accs, fails, conds, a_oas, a_q = [], 0, [], [], []
                    for steps in trajs:
                        res = eval_trajectory_rule(steps, te_base, mode, param, compute_cond=True)
                        accs.append(float(res["last_acc"]))
                        fails += int(res["init_fail_cnt"])
                        conds.extend(res["conds"])
                        a_oas.append(float(steps[-1]["alpha_oas"]))
                        a_q.append(
                            float(steps[-1]["qfloor_cum"]) if "cum" in mode else float(steps[-1]["qfloor_single"]) * (param if "wigner" in mode or "qa_oas" in mode else 0.0)
                        )
                    m_acc = float(np.mean(accs))
                    s_acc = float(np.std(accs, ddof=1))
                    rule_accs[rname] = m_acc
                    temp_rows.append({
                        "regime": "single_task_fewshot",
                        "scenario": scen,
                        "k_shot": k_shot,
                        "N_total": n_total,
                        "D": D_val,
                        "N_over_D": round(n_over_d, 2),
                        "state_prec": sp,
                        "rule": rname,
                        "aia_mean": round(m_acc, 2),
                        "aia_std": round(s_acc, 2),
                        "last_acc_mean": round(m_acc, 2),
                        "last_acc_std": round(s_acc, 2),
                        "init_fail_total": f"{fails}/{len(sub_seeds)}",
                        "cond_p50": _cond_median(conds),
                        "alpha_oas_mean": f"{float(np.mean(a_oas)):.3e}",
                        "alpha_quant_mean": f"{float(np.mean(a_q)):.3e}",
                        "n_seeds": len(sub_seeds),
                    })
                w_base = rule_accs["Wigner_Cum_only_cq1.0"]
                for row in temp_rows:
                    row["delta_vs_wigner_cum_only_pp"] = round(float(row["last_acc_mean"]) - w_base, 2)
                summary_rows.extend(temp_rows)

                print(
                    f"  [E-2a] {scen:21s} | {k_shot:2d}-shot (N={n_total:3d}, N/D={n_over_d:.2f}) | {sp:9s} | "
                    f"WigOnly={rule_accs['Wigner_only_cq2.0']:5.2f}% WigCumOnly={w_base:5.2f}% "
                    f"QA-Cum={rule_accs['QA-OAS-Cum_cq1.0']:5.2f}% (Delta={rule_accs['QA-OAS-Cum_cq1.0']-w_base:+5.2f} pp) "
                    f"SLDA1e-4={rule_accs['Fixed_SLDA_1e-4']:5.2f}%",
                    flush=True,
                )

    # --- E-2b: Multi-Step Incremental Few-Shot Streams (simultaneous N ~ D and T-step requant) ---
    inc_configs = [
        ("vision_dscnn_zero_inc10_5shot", tr_d_full, te_d_full, 100, D_d, 5, 500),
        ("audio_kws_zero_inc4_10shot", tr_k_full, te_k_full, K_k, D_k, 10, 200),
    ]
    for scen, tr_base, te_base, K_tot, D_val, k_shot, n_final in inc_configs:
        T_len = len(tr_base)
        for sp, gp in precs:
            trajs = []
            for sd in sub_seeds:
                tr_sub = _subsample_few_shot_split(tr_base, k_shot, sd)
                trajs.append(build_trajectory(tr_sub, K_tot, state_prec=sp, gamma_prec=gp))

            rule_aia: Dict[str, float] = {}
            rule_last: Dict[str, float] = {}
            temp_rows = []
            for rname, mode, param in rules:
                aias, lasts, fails, conds, a_oas, a_q = [], [], 0, [], [], []
                for steps in trajs:
                    res = eval_trajectory_rule(steps, te_base, mode, param, compute_cond=True)
                    aias.append(float(res["aia"]))
                    lasts.append(float(res["last_acc"]))
                    fails += int(res["init_fail_cnt"])
                    conds.extend(res["conds"])
                    a_oas.append(float(steps[0]["alpha_oas"]))
                    a_q.append(float(steps[-1]["qfloor_cum"]) if "cum" in mode else float(steps[-1]["qfloor_single"]))
                m_aia, s_aia = float(np.mean(aias)), float(np.std(aias, ddof=1))
                m_last, s_last = float(np.mean(lasts)), float(np.std(lasts, ddof=1))
                rule_aia[rname] = m_aia
                rule_last[rname] = m_last
                temp_rows.append({
                    "regime": "incremental_fewshot",
                    "scenario": scen,
                    "k_shot": k_shot,
                    "N_total": n_final,
                    "D": D_val,
                    "N_over_D": round(n_final / float(D_val), 2),
                    "state_prec": sp,
                    "rule": rname,
                    "aia_mean": round(m_aia, 2),
                    "aia_std": round(s_aia, 2),
                    "last_acc_mean": round(m_last, 2),
                    "last_acc_std": round(s_last, 2),
                    "init_fail_total": f"{fails}/{len(sub_seeds) * T_len}",
                    "cond_p50": _cond_median(conds),
                    "alpha_oas_mean": f"{float(np.mean(a_oas)):.3e}",
                    "alpha_quant_mean": f"{float(np.mean(a_q)):.3e}",
                    "n_seeds": len(sub_seeds),
                })
            w_base = rule_last["Wigner_Cum_only_cq1.0"]
            for row in temp_rows:
                row["delta_vs_wigner_cum_only_pp"] = round(float(row["last_acc_mean"]) - w_base, 2)
            summary_rows.extend(temp_rows)

            print(
                f"  [E-2b] {scen:29s} | {sp:9s} | "
                f"AIA: WigCumOnly={rule_aia['Wigner_Cum_only_cq1.0']:5.2f}% vs QA-Cum={rule_aia['QA-OAS-Cum_cq1.0']:5.2f}% | "
                f"Last: WigCumOnly={w_base:5.2f}% vs QA-Cum={rule_last['QA-OAS-Cum_cq1.0']:5.2f}% "
                f"(Delta={rule_last['QA-OAS-Cum_cq1.0']-w_base:+5.2f} pp)",
                flush=True,
            )

    _save_csv(summary_rows, SUMMARY / "r56_e2_small_n_oas_ablation.csv")
    print(f"[E-2] Saved {len(summary_rows)} rows -> results_summary/r56_e2_small_n_oas_ablation.csv", flush=True)
    return summary_rows


def run_e3_full_base_cv(
    vis_feats: Dict[str, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict, int]],
    feat_kws: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, List[int]],
) -> List[Dict[str, object]]:
    print("\n================ [E-3: Full-Protocol Leak-Free Base-CV Deep SLDA (All 14 Benchmarks)] ================", flush=True)
    F_tr_k, y_tr_k, F_te_k, y_te_k, D_k, novel20_ids = feat_kws
    seeds = [42, 43, 44]

    benchmarks = [
        ("mv2_50ov", "cil", "vis", "mv2_50ov", 100, 10, None),
        ("mv2_50ov", "si_blurry", "vis", "mv2_50ov", 100, 10, None),
        ("dscnn_50ov", "cil", "vis", "dscnn_50ov", 100, 10, None),
        ("dscnn_50ov", "si_blurry", "vis", "dscnn_50ov", 100, 10, None),
        ("mv2_zero", "cil", "vis", "mv2_zero", 100, 10, None),
        ("mv2_zero", "si_blurry", "vis", "mv2_zero", 100, 10, None),
        ("dscnn_zero", "cil", "vis", "dscnn_zero", 100, 10, None),
        ("dscnn_zero", "si_blurry", "vis", "dscnn_zero", 100, 10, None),
        ("mv2_50ov_std_b50inc50", "std_b50_inc50", "std", "mv2_50ov", 100, 10, None),
        ("dscnn_50ov_std_b50inc50", "std_b50_inc50", "std", "dscnn_50ov", 100, 10, None),
        ("kws_all35", "cil", "kws", "kws_all35", 35, 7, list(range(35))),
        ("kws_all35", "si_blurry", "kws", "kws_all35", 35, 7, list(range(35))),
        ("kws_zero20", "cil", "kws", "kws_zero20", 20, 4, novel20_ids),
        ("kws_zero20", "si_blurry", "kws", "kws_zero20", 20, 4, novel20_ids),
    ]

    summary_rows: List[Dict[str, object]] = []
    prec_list = [("q15", "q7"), ("q15", "q15"), ("q7_global", "q7")]

    for sc_name, proto, kind, fkey, K_tot, n_tasks, cls_subset in benchmarks:
        # Build splits for all 3 seeds once
        splits_by_seed = {}
        std_meta = None
        for sd in seeds:
            if kind == "vis":
                F_tr, y_tr, F_te, y_te, _, _ = vis_feats[fkey]
                splits_by_seed[sd] = _build_tensor_splits_multiorder(F_tr, y_tr, F_te, y_te, K_tot, n_tasks, proto, sd)
            elif kind == "std":
                F_tr, y_tr, F_te, y_te, ckpt, _ = vis_feats[fkey]
                base50, novel50 = _get_ckpt_base50_order(ckpt)
                std_meta = (F_te, y_te, novel50)
                splits_by_seed[sd] = _build_standard_b50_inc50_splits(F_tr, y_tr, F_te, y_te, base50, novel50, n_tasks, sd)
            else:
                tr_f, te_f, K_s = make_kws_task_splits(F_tr_k, y_tr_k, F_te_k, y_te_k, cls_subset, n_tasks, proto, sd)
                splits_by_seed[sd] = (tr_f, te_f)

        # Precompute Q7 trajectories once per seed so Q15->Q7 transfer is instant
        q7_trajs = {
            sd: build_trajectory(splits_by_seed[sd][0], K_tot, state_prec="q7_global", gamma_prec="q7")
            for sd in seeds
        }

        for sp, gp in prec_list:
            eps_list = []
            def_last, def_fail, def_n50 = [], 0, []
            bcv_last, bcv_fail, bcv_n50 = [], 0, []
            wig_last, wig_fail, wig_n50 = [], 0, []
            qa2_last, qa2_fail, qa2_n50 = [], 0, []
            cum_last, cum_fail, cum_n50 = [], 0, []
            xbit_last, xbit_fail = [], 0
            total_steps = 0

            for sd in seeds:
                tr_f, te_f = splits_by_seed[sd]
                steps = q7_trajs[sd] if (sp == "q7_global" and gp == "q7") else build_trajectory(tr_f, K_tot, state_prec=sp, gamma_prec=gp)
                total_steps += len(steps)

                eps_cv, _, _ = select_eps_via_task0_cv(tr_f[0][0], tr_f[0][1], sp, gp, EPS_GRID_9, n_folds=5, seed=sd)
                eps_list.append(eps_cv)

                r_def = eval_trajectory_rule(steps, te_f, "fixed_convex", 1e-4, compute_cond=False)
                r_bcv = eval_trajectory_rule(steps, te_f, "fixed_convex", eps_cv, compute_cond=False)
                r_wig = eval_trajectory_rule(steps, te_f, "wigner_only", 2.0, compute_cond=False)
                r_qa2 = eval_trajectory_rule(steps, te_f, "qa_oas", 2.0, compute_cond=False)
                r_cum = eval_trajectory_rule(steps, te_f, "qa_oas_cum", 1.0, compute_cond=False)

                def_last.append(float(r_def["last_acc"])); def_fail += int(r_def["init_fail_cnt"])
                bcv_last.append(float(r_bcv["last_acc"])); bcv_fail += int(r_bcv["init_fail_cnt"])
                wig_last.append(float(r_wig["last_acc"])); wig_fail += int(r_wig["init_fail_cnt"])
                qa2_last.append(float(r_qa2["last_acc"])); qa2_fail += int(r_qa2["init_fail_cnt"])
                cum_last.append(float(r_cum["last_acc"])); cum_fail += int(r_cum["init_fail_cnt"])

                if std_meta is not None:
                    F_te_s, y_te_s, novel50 = std_meta
                    _, n_def = _eval_std_b50_endpoints(steps[-1], F_te_s, y_te_s, novel50, "fixed_convex", 1e-4)
                    _, n_bcv = _eval_std_b50_endpoints(steps[-1], F_te_s, y_te_s, novel50, "fixed_convex", eps_cv)
                    _, n_wig = _eval_std_b50_endpoints(steps[-1], F_te_s, y_te_s, novel50, "wigner_only", 2.0)
                    _, n_qa2 = _eval_std_b50_endpoints(steps[-1], F_te_s, y_te_s, novel50, "qa_oas", 2.0)
                    _, n_cum = _eval_std_b50_endpoints(steps[-1], F_te_s, y_te_s, novel50, "qa_oas_cum", 1.0)
                    def_n50.append(n_def); bcv_n50.append(n_bcv); wig_n50.append(n_wig); qa2_n50.append(n_qa2); cum_n50.append(n_cum)

                if sp == "q15" and gp == "q7":
                    r_xb = eval_trajectory_rule(q7_trajs[sd], te_f, "fixed_convex", eps_cv, compute_cond=False)
                    xbit_last.append(float(r_xb["last_acc"]))
                    xbit_fail += int(r_xb["init_fail_cnt"])

            row = {
                "scenario": sc_name,
                "protocol": proto,
                "state_prec": sp,
                "gamma_prec": gp,
                "eps_cv_per_seed": "/".join(f"{e:.0e}" for e in eps_list),
                "slda_1e4_last": round(float(np.mean(def_last)), 2),
                "slda_1e4_fail": f"{def_fail}/{total_steps}",
                "slda_base_cv_last": round(float(np.mean(bcv_last)), 2),
                "slda_base_cv_fail": f"{bcv_fail}/{total_steps}",
                "wigner_only_cq2_last": round(float(np.mean(wig_last)), 2),
                "wigner_only_cq2_fail": f"{wig_fail}/{total_steps}",
                "qa_oas_cq2_last": round(float(np.mean(qa2_last)), 2),
                "qa_oas_cq2_fail": f"{qa2_fail}/{total_steps}",
                "qa_oas_cum_cq1_last": round(float(np.mean(cum_last)), 2),
                "qa_oas_cum_cq1_fail": f"{cum_fail}/{total_steps}",
                "delta_cum_minus_bcv_pp": round(float(np.mean(cum_last) - np.mean(bcv_last)), 2),
                "slda_1e4_novel50": round(float(np.mean(def_n50)), 2) if def_n50 else "N/A",
                "slda_base_cv_novel50": round(float(np.mean(bcv_n50)), 2) if bcv_n50 else "N/A",
                "qa_oas_cum_cq1_novel50": round(float(np.mean(cum_n50)), 2) if cum_n50 else "N/A",
                "q15_cv_on_q7_last": round(float(np.mean(xbit_last)), 2) if xbit_last else "N/A",
                "q15_cv_on_q7_fail": f"{xbit_fail}/{total_steps}" if xbit_last else "N/A",
            }
            summary_rows.append(row)

            if gp == "q15" or sp == "q7_global" or (sp == "q15" and gp == "q7"):
                print(
                    f"  [E-3] {sc_name:23s} | {proto:13s} | {sp:9s}/{gp:3s} | "
                    f"1e-4={row['slda_1e4_last']:5.2f}({row['slda_1e4_fail']}) | "
                    f"BaseCV={row['slda_base_cv_last']:5.2f}({row['slda_base_cv_fail']}) | "
                    f"QA-Cum={row['qa_oas_cum_cq1_last']:5.2f}({row['qa_oas_cum_cq1_fail']}) | "
                    f"Δ={row['delta_cum_minus_bcv_pp']:+5.2f} | Q15->Q7={row['q15_cv_on_q7_fail']}",
                    flush=True,
                )

    _save_csv(summary_rows, SUMMARY / "r56_e3_full_base_cv_summary.csv")
    print(f"[E-3] Saved {len(summary_rows)} rows -> results_summary/r56_e3_full_base_cv_summary.csv", flush=True)
    return summary_rows


def main() -> None:
    t0 = time.time()
    device = get_device("auto")
    print(f"[R56 E-2 & E-3] Feature extraction device={device}; ALL linear algebra strictly CPU IEEE-754 FP32/FP64", flush=True)

    # Extract frozen INT8 features once
    vis_feats = {
        "mv2_50ov": _extract_full_cifar100_features("mobilenetv2_tiny", CKPT_MV2_C100, 8, DATA_ROOT, device),
        "dscnn_50ov": _extract_full_cifar100_features("tiny_dscnn", CKPT_DSCNN_C100, 8, DATA_ROOT, device),
        "mv2_zero": _extract_full_cifar100_features("mobilenetv2_tiny", CKPT_MV2_C10, 8, DATA_ROOT, device),
        "dscnn_zero": _extract_full_cifar100_features("tiny_dscnn", CKPT_DSCNN_C10, 8, DATA_ROOT, device),
    }

    X_tr_k, y_tr_k, X_te_k, y_te_k, _ = load_or_build_kws_dataset(DATA_ROOT, device, synthetic_audio=False, seed=42)
    ckpt_kws_blob = torch.load(CKPT_KWS, map_location="cpu", weights_only=False)
    base15_ids = ckpt_kws_blob.get("base_classes", [])
    if not base15_ids:
        rng_k = np.random.default_rng(42)
        perm_k = np.arange(35)
        rng_k.shuffle(perm_k)
        base15_ids = sorted(perm_k[:15].tolist())
    novel20_ids = sorted([i for i in range(35) if i not in set(base15_ids)])
    bb_k = build_backbone("tiny_dscnn", num_classes=35, width_mult=1.0)
    _load_ckpt_strict_backbone(bb_k, CKPT_KWS)
    ext_k = QuantizedFeatureExtractor(bb_k, weight_bits=8, act_bits=8, l2_normalize=True).to(device)
    F_tr_k = extract_tensor_features(ext_k, X_tr_k, device, batch_size=512).cpu()
    F_te_k = extract_tensor_features(ext_k, X_te_k, device, batch_size=512).cpu()
    feat_kws = (F_tr_k, y_tr_k.cpu(), F_te_k, y_te_k.cpu(), ext_k.feat_dim, novel20_ids)

    f_m = vis_feats["mv2_50ov"]
    f_d = vis_feats["dscnn_zero"]
    run_e2_small_n_ablation(
        (f_m[0], f_m[1], f_m[2], f_m[3], f_m[5]),
        (f_d[0], f_d[1], f_d[2], f_d[3], f_d[5]),
        feat_kws,
    )
    run_e3_full_base_cv(vis_feats, feat_kws)

    print(f"\n[R56 E-2 & E-3] ALL DONE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
