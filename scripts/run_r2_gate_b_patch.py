"""Round 2 Gate B Patch Suite (R2-B2): FeCAM-Shared Q15/Q7 + Q7/Q7, QA-Cond, and MCU System Baselines.

Runs on the EXACT same 3-random-class-ordering Vision 2x2, Standard B50-Inc50, and
Audio KWS splits as `scripts/run_p1_rectification.py` (seeds 42/43/44) so results merge
seamlessly with `results_summary/p1_2_*.csv`.

New / Restored Arms Evaluated:
  1. `FeCAM_Shared_Q15Q7`     — MCU-feasible quantized shared-covariance FeCAM (no resident inverse)
  2. `FeCAM_Shared_Q7Q7`      — Ultra-low-bit quantized shared-covariance FeCAM
  3. `TinyACL_v3_QA-Cond_Q15Q7` — Condition-number bounded QA-Cond variant on P1 splits
  4. `Finetune_LowerBound`, `Light_EWC`, `Light_LwF`, `LifeLearner_Lite_64KB`, `TTE_SparseCL_25pct`
     — Head-only MCU continual learning system baselines unified onto the exact P1 protocol!
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_kws_v3 import (
    KWS_35_CLASSES,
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
from tinyacl.algorithms.baselines import (
    CompressedReplayCL,
    FeCAMCL,
    LightEWCCL,
    LightLwFCL,
    SequentialFinetuneCL,
    SparseLastKCL,
)
from tinyacl.models.backbones import build_backbone
from tinyacl.models.quant_sim import QuantizedFeatureExtractor
from tinyacl.utils.metrics import compute_cl_metrics
from tinyacl.utils.seed import get_device, set_seed


def _eval_cl_learner(
    learner: torch.nn.Module,
    tr_f: List[Tuple[torch.Tensor, torch.Tensor]],
    te_f: List[Tuple[torch.Tensor, torch.Tensor]],
    base_set: Optional[set],
    device: torch.device,
) -> Dict[str, object]:
    """Evaluate both gradient-based and analytic CL learners cleanly (no_grad ONLY during predict)."""
    T = len(tr_f)
    acc_mat = np.zeros((T, T), dtype=np.float64)
    for t in range(T):
        learner.fit_task(tr_f[t][0].to(device), tr_f[t][1].to(device))
        with torch.no_grad():
            for j in range(t + 1):
                preds = learner.predict(te_f[j][0].to(device)).argmax(dim=1).cpu()
                acc_mat[t, j] = 100.0 * float((preds == te_f[j][1]).float().mean().item())

    base_acc, novel_acc = float("nan"), float("nan")
    if base_set:
        with torch.no_grad():
            all_xte = torch.cat([x for x, _ in te_f], dim=0).to(device)
            all_yte = torch.cat([y for _, y in te_f], dim=0)
            preds = learner.predict(all_xte).argmax(dim=1).cpu()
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
        "init_fail_cnt": int(getattr(learner, "init_chol_failures", 0)),
        "num_tasks": T,
    }


def _run_patch_arms_on_splits(
    scenario: str,
    protocol: str,
    seed: int,
    tr_f: List[Tuple[torch.Tensor, torch.Tensor]],
    te_f: List[Tuple[torch.Tensor, torch.Tensor]],
    D: int,
    K: int,
    base_set: Optional[set],
    device: torch.device,
    include_grad: bool = True,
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

    # 1. Quantized FeCAM-Shared (Q15/Q7 and Q7/Q7 — Cholesky-solved, no resident inverse!)
    for mname, cprec in [("FeCAM_Shared_Q15Q7", "q15"), ("FeCAM_Shared_Q7Q7", "q7_global")]:
        set_seed(seed)
        m = FeCAMCL(D, K, per_class_cov=False, cov_precision=cprec, proto_precision="q7").to(device)
        res = _eval_cl_learner(m, tr_f, te_f, base_set, device)
        _rec(mname, res)

    # 2. TinyACL QA-Cond (Q15/Q7, target_cond=200, c_q=2.0) on identical P1 splits
    res_qacond = _eval_welford_detailed(
        tr_f=tr_f,
        te_f=te_f,
        num_classes=K,
        rule_name="QA-Cond",
        shrink_mode="qa_cond",
        fixed_alpha=200.0,
        c_q=2.0,
        state_prec="q15",
        gamma_prec="q7",
        device=device,
        base_set=base_set,
    )
    _rec("TinyACL_v3_QA-Cond_Q15Q7", res_qacond)

    # 3. MCU Head-Only System Baselines (unified onto identical P1 splits)
    if include_grad:
        grad_specs = [
            ("Finetune_LowerBound", lambda: SequentialFinetuneCL(D, K)),
            ("Light_EWC", lambda: LightEWCCL(D, K, ewc_lambda=50.0)),
            ("Light_LwF", lambda: LightLwFCL(D, K, kd_alpha=1.0)),
            ("LifeLearner_Lite_64KB", lambda: CompressedReplayCL(D, K, buffer_kb=64.0)),
            ("TTE_SparseCL_25pct", lambda: SparseLastKCL(D, K, active_ratio=0.25)),
        ]
        for mname, factory in grad_specs:
            set_seed(seed)
            m = factory().to(device)
            res = _eval_cl_learner(m, tr_f, te_f, base_set, device)
            _rec(mname, res)

    return out


def run_gate_b_patch(args: argparse.Namespace, out_dir: Path, device: torch.device) -> None:
    data_root = Path(args.data_root)
    seeds = args.seeds

    # --- Part A: Vision 2x2 True Multi-Order + Standard B50-Inc50 ---
    vision_specs = [
        ("mv2_50ov", "mobilenetv2_tiny", Path(args.ckpt_mv2_c100), True),
        ("dscnn_50ov", "tiny_dscnn", Path(args.ckpt_dscnn_c100), True),
        ("mv2_zero", "mobilenetv2_tiny", Path(args.ckpt_mv2_c10), False),
        ("dscnn_zero", "tiny_dscnn", Path(args.ckpt_dscnn_c10), False),
    ]
    if args.smoke:
        vision_specs = vision_specs[:1]

    rows_multi: List[Dict[str, object]] = []
    rows_std: List[Dict[str, object]] = []

    for scen, bb, ckpt_p, has_base50 in vision_specs:
        print(f"\n[Gate B Vision] Extracting W8A8 features for {scen} ({bb})...")
        F_tr, y_tr, F_te, y_te, ckpt, D = _extract_full_cifar100_features(bb, ckpt_p, 8, data_root, device)
        base_set: Optional[set] = None
        base_cls_list: List[int] = []
        novel_cls_list: List[int] = []
        if has_base50:
            base_cls_list, novel_cls_list = _get_ckpt_base50_order(ckpt)
            base_set = set(base_cls_list)

        protocols = ["cil"] if args.smoke else ["cil", "si_blurry"]
        for proto in protocols:
            for seed in seeds:
                tr_f, te_f = _build_tensor_splits_multiorder(F_tr, y_tr, F_te, y_te, 100, 10, proto, seed)
                if args.smoke:
                    tr_f, te_f = tr_f[:3], te_f[:3]
                res_list = _run_patch_arms_on_splits(
                    scen, proto, seed, tr_f, te_f, D, 100, base_set, device, include_grad=not args.no_grad
                )
                rows_multi.extend(res_list)
                print(f"  [MultiOrder | {scen:10s} | {proto:9s} | s={seed}] done ({len(res_list)} arms)")

        if has_base50:
            for seed in seeds:
                tr_f, te_f = _build_standard_b50_inc50_splits(
                    F_tr, y_tr, F_te, y_te, base_cls_list, novel_cls_list, 10, seed
                )
                if args.smoke:
                    tr_f, te_f = tr_f[:3], te_f[:3]
                res_list = _run_patch_arms_on_splits(
                    f"{scen}_std_b50inc50", "std_b50_inc50", seed, tr_f, te_f, D, 100, base_set, device,
                    include_grad=not args.no_grad
                )
                rows_std.extend(res_list)
                print(f"  [Std B50    | {scen:10s} | s={seed}] done ({len(res_list)} arms)")

    sum_multi = _aggregate(rows_multi, ("scenario", "protocol", "method"))
    sum_std = _aggregate(rows_std, ("scenario", "protocol", "method"))
    _save_csv(rows_multi, out_dir / "r2_vision_multiorder_patch_raw.csv")
    _save_csv(sum_multi, out_dir / "r2_vision_multiorder_patch_summary.csv")
    _save_csv(rows_std, out_dir / "r2_vision_std_b50inc50_patch_raw.csv")
    _save_csv(sum_std, out_dir / "r2_vision_std_b50inc50_patch_summary.csv")

    # --- Part B: Audio KWS (Speech Commands v2) ---
    rows_kws: List[Dict[str, object]] = []
    sum_kws: List[Dict[str, object]] = []
    if not args.skip_kws:
        print("\n[Gate B KWS] Extracting W8A8 features for Speech Commands v2...")
        kws_cache_exists = (data_root / "speech_commands_v2" / "speech_commands_v2_mel32.pt").exists()
        X_tr_kws, y_tr_kws, X_te_kws, y_te_kws, _ = load_or_build_kws_dataset(
            data_root, device, synthetic_audio=(args.smoke and not kws_cache_exists), seed=42
        )
        kws_ckpt_p = Path(args.ckpt_kws)
        bb_kws = build_backbone("tiny_dscnn", num_classes=35, width_mult=1.0)
        ckpt_k = _load_ckpt_strict_backbone(bb_kws, kws_ckpt_p)
        ext_kws = QuantizedFeatureExtractor(bb_kws, weight_bits=8, act_bits=8, l2_normalize=True).to(device)
        F_tr_k = extract_tensor_features(ext_kws, X_tr_kws, device, batch_size=512)
        F_te_k = extract_tensor_features(ext_kws, X_te_kws, device, batch_size=512)
        D_k = ext_kws.feat_dim

        base15_ids = ckpt_k.get("base_classes", [])
        if not base15_ids:
            rng_k = np.random.default_rng(42)
            perm_k = np.arange(35)
            rng_k.shuffle(perm_k)
            base15_ids = sorted(perm_k[:15].tolist())
        novel20_ids = sorted([i for i in range(35) if i not in set(base15_ids)])
        kws_specs = [
            ("kws_all35", list(range(35)), 7),
            ("kws_zero20", novel20_ids, 4),
        ]
        if args.smoke:
            kws_specs = kws_specs[1:]

        protocols = ["cil"] if args.smoke else ["cil", "si_blurry"]
        for scen, cls_subset, n_tasks in kws_specs:
            for proto in protocols:
                for seed in seeds:
                    tr_f, te_f, K_s = make_kws_task_splits(
                        F_tr_k, y_tr_kws, F_te_k, y_te_kws, cls_subset, n_tasks, proto, seed
                    )
                    if args.smoke:
                        tr_f, te_f = tr_f[:2], te_f[:2]
                    res_list = _run_patch_arms_on_splits(
                        scen, proto, seed, tr_f, te_f, D_k, K_s, None, device, include_grad=not args.no_grad
                    )
                    rows_kws.extend(res_list)
                    print(f"  [KWS        | {scen:10s} | {proto:9s} | s={seed}] done ({len(res_list)} arms)")

        sum_kws = _aggregate(rows_kws, ("scenario", "protocol", "method"))
        _save_csv(rows_kws, out_dir / "r2_kws_patch_raw.csv")
        _save_csv(sum_kws, out_dir / "r2_kws_patch_summary.csv")

    print("\n================ [Gate B Patch Summary] ================")
    for tag, rows in [("VISION_MULTI", sum_multi), ("VISION_STD_B50", sum_std)]:
        print(f"--- {tag} ---")
        for r in rows:
            print(
                f"  {r['scenario']:22s} | {r['protocol']:13s} | {r['method']:25s} | "
                f"AIA={r['aia_mean']:5.2f}+/-{r['aia_std']:4.2f} | "
                f"Last={r['last_acc_mean']:5.2f}+/-{r['last_acc_std']:4.2f} | Fail={r['init_fail_total']}"
            )
    if rows_kws:
        print("--- AUDIO_KWS ---")
        for r in sum_kws:
            print(
                f"  {r['scenario']:22s} | {r['protocol']:13s} | {r['method']:25s} | "
                f"AIA={r['aia_mean']:5.2f}+/-{r['aia_std']:4.2f} | "
                f"Last={r['last_acc_mean']:5.2f}+/-{r['last_acc_std']:4.2f} | Fail={r['init_fail_total']}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Round 2 Gate B Patch Suite (FeCAM-Q15 + QA-Cond + MCU Baselines)")
    parser.add_argument("--data-root", type=str, default=str(ROOT / "base-session" / "dataset"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "r2_gate_b_patch"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--ckpt-mv2-c100", type=str, required=True)
    parser.add_argument("--ckpt-dscnn-c100", type=str, required=True)
    parser.add_argument("--ckpt-mv2-c10", type=str, required=True)
    parser.add_argument("--ckpt-dscnn-c10", type=str, required=True)
    parser.add_argument("--ckpt-kws", type=str, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--no-grad", action="store_true")
    parser.add_argument("--skip-kws", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    print(f"[Gate B] Device={device} | OutDir={out_dir} | Seeds={args.seeds} | Smoke={args.smoke}")
    run_gate_b_patch(args, out_dir, device)
    print(f"\n[Gate B] Finished cleanly! Outputs in {out_dir}")


if __name__ == "__main__":
    main()
