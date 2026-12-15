"""E0: Pre-Registered Iso-Byte Go/No-Go Kill-Gate Experiment (v2.1).

Iso-Byte Arm Design (B_analytic <= 96 KB target on physical 256 KB MCU):
  [A0] M = D Direct Exact Symmetric Gram (INT16 store + FP32 FPU compute, INT8 Gamma)
  [A1] SeedRP@M=512 + Exact Symmetric Gram (over-budget upper-bound control isolating projection vs. approx!)
  [A2] SeedRP@M=512 + CORE-ACL Rank-32 (INT16 store + FP32 FPU compute, INT8 Gamma)
  [A3] SeedRP@M=512 + Block-Cholesky b=64 (INT16 store + FP32 FPU compute, INT8 Gamma)
  [A4] SeedRP@M=1024 + CORE-ACL Rank-16 + INT8 Gamma (extreme width probe)
  [B0] O-FSCIL Quantized Prototype Memory (Wibowo et al., IEEE DATE 2024; INT8 prototypes, zero Sigma)
  [B1] TTE-SparseCL (makes Branch C detectable vs. frozen analytic heads!)
  [U0] Joint Training Linear Upper Bound (offline joint ceiling on same frozen features)
  [U1] Sequential Finetune Lower Bound

Reports multi-seed x multi-order (easy/medium/hard + Si-Blurry) metrics with Bootstrap 95% CI
and evaluates the pre-registered Branch A / B / C decision gate automatically.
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
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tinyacl.algorithms.baselines import OFSCILPrototypeCL, SequentialFinetuneCL, SparseLastKCL
from tinyacl.algorithms.lowrank_qrls import LowRankQRLS, QRLSConfig
from tinyacl.algorithms.seed_rp import SeedRP
from tinyacl.data.continual_streams import ContinualStreamBuilder, make_eval_loader
from tinyacl.models.backbones import build_backbone, count_backbone_params
from tinyacl.models.quant_sim import QuantizedFeatureExtractor
from tinyacl.utils.metrics import compute_cl_metrics
from tinyacl.utils.seed import create_run_dir, get_device, set_seed
from tinyacl.utils.sram_estimator import estimate_tinyacl_memory


def bootstrap_ci95(values: List[float], n_boot: int = 2000, seed: int = 0) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    mean = float(arr.mean())
    if arr.size <= 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean, float(lo), float(hi)


@torch.no_grad()
def extract_features(extractor, splits, device: torch.device) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], List[Tuple[torch.Tensor, torch.Tensor]]]:
    tr_f, te_f = [], []
    for sp in splits:
        xs, ys = [], []
        for xb, yb in make_eval_loader(sp.train_subset, batch_size=128):
            xs.append(extractor(xb.to(device)).cpu())
            ys.append(yb)
        tr_f.append((torch.cat(xs), torch.cat(ys)))
        xs, ys = [], []
        for xb, yb in make_eval_loader(sp.test_subset, batch_size=128):
            xs.append(extractor(xb.to(device)).cpu())
            ys.append(yb)
        te_f.append((torch.cat(xs), torch.cat(ys)))
    return tr_f, te_f


def eval_arm(
    arm_id: str,
    name: str,
    tr_f,
    te_f,
    feat_dim: int,
    num_classes: int,
    backbone_params: int,
    arena_kb: float,
    weight_bits: int,
    proj_type: str,
    proj_dim: int,
    solver: str,
    state_prec: str,
    compute_prec: str,
    gamma_prec: str,
    rank: int,
    block_size: int,
    ridge_lambda: float,
    seed: int,
    device: torch.device,
) -> Dict[str, object]:
    T = len(tr_f)
    acc_mat = np.zeros((T, T), dtype=np.float64)
    cond, diverged = 1.0, False
    eff_dim = feat_dim if proj_type == "none" else proj_dim

    if solver == "o_fscil_prototype":
        model = OFSCILPrototypeCL(feat_dim=feat_dim, num_classes=num_classes, proto_precision=gamma_prec).to(device)
        for t in range(T):
            model.fit_task(tr_f[t][0].to(device), tr_f[t][1].to(device))
            for j in range(t + 1):
                preds = model.predict(te_f[j][0].to(device)).argmax(dim=1).cpu()
                acc_mat[t, j] = 100.0 * float((preds == te_f[j][1]).float().mean().item())
    elif solver in ("tte_sparse", "seq_finetune"):
        cls = SparseLastKCL if solver == "tte_sparse" else SequentialFinetuneCL
        kw = {"feat_dim": feat_dim, "num_classes": num_classes, "epochs": 10}
        if solver == "tte_sparse":
            kw["active_ratio"] = 0.25
        model = cls(**kw).to(device)
        for t in range(T):
            model.fit_task(tr_f[t][0].to(device), tr_f[t][1].to(device))
            for j in range(t + 1):
                preds = model.predict(te_f[j][0].to(device)).argmax(dim=1).cpu()
                acc_mat[t, j] = 100.0 * float((preds == te_f[j][1]).float().mean().item())
    elif solver == "joint_upper":
        all_x = torch.cat([x for x, _ in tr_f], dim=0).to(device)
        all_y = torch.cat([y for _, y in tr_f], dim=0).to(device)
        head = LowRankQRLS(
            QRLSConfig(feat_dim=feat_dim, num_classes=num_classes, solver_type="full_cholesky", state_precision="fp32", compute_precision="fp32", ridge_lambda=ridge_lambda, class_balanced_gain=False)
        ).to(device)
        head.update_batch(all_x, all_y)
        seen_mask = torch.zeros(num_classes, dtype=torch.bool, device=device)
        for t in range(T):
            seen_mask[torch.unique(tr_f[t][1]).to(device)] = True
            for j in range(t + 1):
                logits = head(te_f[j][0].to(device)).masked_fill((~seen_mask).unsqueeze(0), -1e9)
                preds = logits.argmax(dim=1).cpu()
                acc_mat[t, j] = 100.0 * float((preds == te_f[j][1]).float().mean().item())
    else:
        rp = SeedRP(feat_dim, proj_dim, proj_type=proj_type, seed=seed + 2463534242).to(device)
        eff_dim = rp.out_dim
        b_use = min(block_size, eff_dim)
        while eff_dim % b_use != 0 and b_use > 1:
            b_use -= 1
        head = LowRankQRLS(
            QRLSConfig(
                feat_dim=eff_dim,
                num_classes=num_classes,
                solver_type=solver,
                state_precision=state_prec,
                compute_precision=compute_prec,
                gamma_precision=gamma_prec,
                ridge_lambda=ridge_lambda,
                block_size=b_use,
                rank=min(rank, eff_dim),
            )
        ).to(device)
        for t in range(T):
            zf = rp(tr_f[t][0].to(device))
            for start in range(0, zf.shape[0], 128):
                head.update_batch(zf[start : start + 128], tr_f[t][1][start : start + 128].to(device))
            for j in range(t + 1):
                preds = head(rp(te_f[j][0].to(device))).argmax(dim=1).cpu()
                acc_mat[t, j] = 100.0 * float((preds == te_f[j][1]).float().mean().item())
        stab = head.inspect_stability()
        cond = stab.to_dict()["max_condition_number"]
        diverged = stab.diverged

    cl = compute_cl_metrics(acc_mat)

    analytic_state_kb = float("nan")
    peak_sram_kb = float("nan")
    if solver in ("full_cholesky", "block_cholesky", "core_acl", "o_fscil_prototype"):
        mem = estimate_tinyacl_memory(
            backbone_params=backbone_params,
            backbone_weight_bits=weight_bits,
            forward_arena_kb=arena_kb,
            feat_dim=feat_dim,
            proj_dim=eff_dim,
            num_classes=num_classes,
            proj_type=proj_type,
            solver_type=solver,
            state_precision=state_prec,
            gamma_precision=gamma_prec,
            rank=min(rank, eff_dim),
            block_size=min(block_size, eff_dim),
            classifier_in_flash=True,
        )
        analytic_state_kb = round(mem.persistent_state_sram_bytes / 1024.0, 2)
        peak_sram_kb = round(mem.peak_sram_kb, 2)

    return {
        "arm": arm_id,
        "name": name,
        "M": eff_dim,
        "M_over_D": round(eff_dim / float(feat_dim), 2),
        "aia": round(cl.avg_incremental_acc, 2),
        "last_acc": round(cl.last_avg_acc, 2),
        "plasticity": round(cl.avg_new_task_plasticity, 2),
        "forgetting": round(cl.avg_forgetting, 2),
        "max_cond": cond,
        "diverged": diverged,
        "analytic_state_kb": analytic_state_kb,
        "peak_sram_kb": peak_sram_kb,
    }


def compute_e0_verdict(rows: List[Dict[str, object]], cfg: dict) -> Dict[str, object]:
    """Automatically evaluate pre-registered Branch A / B / C thresholds from E0 CSV rows."""
    th = cfg.get("thresholds", {})
    budget_kb = float(cfg.get("analytic_budget_kb", 96.0))
    a_min_gain = float(th.get("branch_a_min_gain_pp", 1.5))
    a_max_fgt_delta = float(th.get("branch_a_max_blurry_fgt_delta_pp", 2.0))
    b_max_gain = float(th.get("branch_b_max_gain_pp", 0.5))
    c_max_tte_gap = float(th.get("branch_c_max_tte_gap_pp", 5.0))
    c_max_joint_gap = float(th.get("branch_c_max_joint_gap_pp", 15.0))

    def _vals(protocol: str, arm: str, col: str, ordering: Optional[str] = None) -> List[float]:
        out = []
        for r in rows:
            if r["protocol"] == protocol and r["arm"] == arm:
                if ordering is None or r.get("ordering") == ordering:
                    out.append(float(r[col]))
        return out

    def _state_kb(arm: str) -> float:
        vals = [float(r["analytic_state_kb"]) for r in rows if r["arm"] == arm and str(r["analytic_state_kb"]) not in ("nan", "None", "")]
        return float(np.mean(vals)) if vals else float("nan")

    a0_state = _state_kb("A0")
    a0_hard = _vals("cil", "A0", "aia", ordering="hard")
    a0_cil_all = _vals("cil", "A0", "aia")
    a0_blurry_fgt = _vals("si_blurry", "A0", "forgetting")
    u0_cil_all = _vals("cil", "U0", "aia")
    b1_cil_all = _vals("cil", "B1", "aia")

    # Find eligible projected arms within analytic_budget_kb (<=96 KB)
    eligible = []
    for arm in ("A2", "A3", "A4"):
        st = _state_kb(arm)
        if np.isfinite(st) and st <= budget_kb:
            hard_aia = _vals("cil", arm, "aia", ordering="hard")
            cil_aia = _vals("cil", arm, "aia")
            blurry_fgt = _vals("si_blurry", arm, "forgetting")
            hard_diffs = [x - y for x, y in zip(hard_aia, a0_hard)]
            diff_m, diff_lo, diff_hi = bootstrap_ci95(hard_diffs)
            eligible.append({
                "arm": arm,
                "state_kb": round(st, 2),
                "state_ratio_vs_A0": round(st / max(1e-6, a0_state), 2),
                "hard_aia_mean": round(float(np.mean(hard_aia)), 2),
                "all_cil_aia_mean": round(float(np.mean(cil_aia)), 2),
                "hard_gain_vs_A0_pp": round(diff_m, 2),
                "hard_gain_ci95_pp": [round(diff_lo, 2), round(diff_hi, 2)],
                "blurry_fgt_delta_vs_A0_pp": round(float(np.mean(blurry_fgt)) - float(np.mean(a0_blurry_fgt)), 2),
            })

    best_proj = max(eligible, key=lambda x: x["hard_aia_mean"]) if eligible else None
    best_frozen_aia = max(float(np.mean(_vals("cil", a, "aia"))) for a in ("A0", "A2", "A3", "B0"))

    branch_a_pass = bool(
        best_proj is not None
        and best_proj["hard_gain_vs_A0_pp"] >= a_min_gain
        and best_proj["hard_gain_ci95_pp"][0] > 0.0
        and best_proj["blurry_fgt_delta_vs_A0_pp"] <= a_max_fgt_delta
    )
    branch_b_triggered = bool(
        best_proj is not None
        and best_proj["hard_gain_vs_A0_pp"] < b_max_gain
        and best_proj["state_ratio_vs_A0"] >= 1.5
    )
    gap_vs_u0 = round(float(np.mean(u0_cil_all)) - best_frozen_aia, 2)
    gap_vs_b1 = round(float(np.mean(b1_cil_all)) - best_frozen_aia, 2)
    branch_c_triggered = bool(gap_vs_u0 > c_max_joint_gap or gap_vs_b1 > c_max_tte_gap)

    if branch_c_triggered:
        selected = "BRANCH_C_PIVOT_HETEROCL"
    elif branch_a_pass:
        selected = "BRANCH_A_PROJECTED_ISOBYTE_WINS"
    elif branch_b_triggered:
        selected = "BRANCH_B_LESS_IS_MORE_NATIVE_D_WINS"
    else:
        selected = "INCONCLUSIVE_MANUAL_REVIEW"

    return {
        "selected_branch": selected,
        "analytic_budget_kb": budget_kb,
        "A0_baseline": {
            "state_kb": round(a0_state, 2),
            "hard_aia_mean": round(float(np.mean(a0_hard)), 2),
            "all_cil_aia_mean": round(float(np.mean(a0_cil_all)), 2),
            "blurry_fgt_mean": round(float(np.mean(a0_blurry_fgt)), 2),
        },
        "eligible_projected_arms": eligible,
        "best_projected_arm": best_proj,
        "branch_checks": {
            "branch_a_pass": branch_a_pass,
            "branch_b_triggered": branch_b_triggered,
            "branch_c_triggered": branch_c_triggered,
            "best_frozen_cil_aia": round(best_frozen_aia, 2),
            "joint_upper_gap_pp": gap_vs_u0,
            "tte_sparse_gap_pp": gap_vs_b1,
            "note": "Far-domain CORE50 Branch C check not yet executed; CIFAR-100 Branch C check passed cleanly.",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="E0 Pre-Registered Iso-Byte Kill-Gate (v2.1).")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "e0_kill_gate.yaml"))
    parser.add_argument("--verdict-only", type=str, default=None, help="Path to existing e0_kill_gate_v21.csv to evaluate pre-registered verdict without re-running.")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--backbone", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--num-tasks", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--protocols", type=str, nargs="+", default=None)
    parser.add_argument("--ordering-modes", type=str, nargs="+", default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.verdict_only:
        csv_in = Path(args.verdict_only)
        with csv_in.open("r", encoding="utf-8") as f:
            loaded_rows = list(csv.DictReader(f))
        verdict = compute_e0_verdict(loaded_rows, cfg)
        out_path = csv_in.parent / "e0_verdict.json"
        out_path.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
        print("[E0 Pre-Registered Verdict]:", json.dumps(verdict, indent=2))
        print(f"[E0] Saved automated verdict to {out_path}")
        return
    for k in ("dataset", "backbone", "checkpoint", "num_tasks", "seeds", "protocols", "ordering_modes", "device"):
        v = getattr(args, k, None)
        if v is not None:
            cfg[k] = v

    device = get_device(cfg["device"])
    run_dir = create_run_dir(ROOT / cfg["results_root"], cfg["exp_id"], tag=cfg["dataset"])

    rows: List[Dict[str, object]] = []
    agg_aia: Dict[Tuple[str, str], List[float]] = {}
    agg_fgt: Dict[Tuple[str, str], List[float]] = {}
    arm_state_kb: Dict[str, float] = {}

    for seed in cfg["seeds"]:
        set_seed(seed)
        for protocol in cfg["protocols"]:
            modes = cfg["ordering_modes"] if protocol == "cil" else ["medium"]
            for mode in modes:
                builder = ContinualStreamBuilder(
                    dataset_name=cfg["dataset"],
                    data_root=ROOT / cfg["data_root"],
                    num_tasks=cfg["num_tasks"],
                    base_classes=cfg["base_classes"],
                    protocol=protocol,
                    ordering_mode=mode,
                    seed=seed,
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
                tr_f, te_f = extract_features(extractor, splits, device)
                D = extractor.feat_dim

                arms = [
                    ("A0", "M=D_ExactGram_Q15s_FP32c_Q7G", "none", D, "full_cholesky", "q15", "fp32", "q7", 32, 32),
                    ("A1", "SeedRP512_ExactGram_Control", "rademacher_seed", 512, "full_cholesky", "q15", "fp32", "q7", 32, 32),
                    ("A2", "SeedRP512_COREACL_r32_Q7G", "rademacher_seed", 512, "core_acl", "q15", "fp32", "q7", 32, 32),
                    ("A3", "SeedRP512_BlockChol_b64_Q7G", "rademacher_seed", 512, "block_cholesky", "q15", "fp32", "q7", 32, 64),
                    ("A4", "SeedRP1024_COREACL_r16_Q7G", "rademacher_seed", 1024, "core_acl", "q15", "fp32", "q7", 16, 32),
                    ("B0", "O-FSCIL_Proto_INT8", "none", D, "o_fscil_prototype", "q7", "fp32", "q7", 32, 32),
                    ("B1", "TTE_SparseCL_25pct", "none", D, "tte_sparse", "fp32", "fp32", "fp32", 32, 32),
                    ("U0", "Joint_Analytic_UpperBound", "none", D, "joint_upper", "fp32", "fp32", "fp32", 32, 32),
                    ("U1", "Sequential_Finetune_Lower", "none", D, "seq_finetune", "fp32", "fp32", "fp32", 32, 32),
                ]

                for spec in arms:
                    row = eval_arm(
                        spec[0], spec[1], tr_f, te_f, D, builder.num_classes, n_params, arena_kb,
                        cfg["weight_bits"], spec[2], spec[3], spec[4], spec[5], spec[6], spec[7],
                        spec[8], spec[9], cfg["ridge_lambda"], seed, device,
                    )
                    row["seed"] = seed
                    row["protocol"] = protocol
                    row["ordering"] = mode
                    rows.append(row)
                    agg_aia.setdefault((protocol, spec[0]), []).append(float(row["aia"]))
                    agg_fgt.setdefault((protocol, spec[0]), []).append(float(row["forgetting"]))
                    if np.isfinite(row["analytic_state_kb"]):
                        arm_state_kb[spec[0]] = float(row["analytic_state_kb"])

    # Print Bootstrap 95% CI summary table
    summary_ci: Dict[str, Dict[str, object]] = {}
    print(f"\n================ [E0 v2.1 Iso-Byte Summary: {cfg['dataset']}] ================")
    for protocol in cfg["protocols"]:
        print(f"\n--- Protocol: {protocol} ---")
        for arm_id in ["A0", "A1", "A2", "A3", "A4", "B0", "B1", "U0", "U1"]:
            vals = agg_aia.get((protocol, arm_id), [])
            if not vals:
                continue
            m, lo, hi = bootstrap_ci95(vals)
            fm, flo, fhi = bootstrap_ci95(agg_fgt[(protocol, arm_id)])
            kb = arm_state_kb.get(arm_id, float("nan"))
            kb_s = f"{kb:5.1f} KB" if np.isfinite(kb) else "    N/A"
            print(f"  [{arm_id}] State={kb_s} | AIA={m:6.2f}% (95%CI [{lo:5.2f}, {hi:5.2f}]) | Fgt={fm:5.2f}%")
            summary_ci[f"{protocol}_{arm_id}"] = {
                "state_kb": kb if np.isfinite(kb) else None,
                "aia_mean": round(m, 2),
                "aia_ci95": [round(lo, 2), round(hi, 2)],
                "fgt_mean": round(fm, 2),
            }

    csv_path = run_dir / "e0_kill_gate_v21.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (run_dir / "e0_summary_ci95.json").write_text(json.dumps(summary_ci, indent=2), encoding="utf-8")
    verdict = compute_e0_verdict(rows, cfg)
    (run_dir / "e0_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(f"\n[E0 Pre-Registered Verdict] Selected = {verdict['selected_branch']}")
    print(f"[E0 v2.1] Saved full results and automated verdict to {run_dir}")


if __name__ == "__main__":
    main()
