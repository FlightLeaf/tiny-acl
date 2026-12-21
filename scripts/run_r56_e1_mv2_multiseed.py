"""Experiment E-1 (Colab-Ready): Multi-Backbone-Seed Robustness for MobileNetV2-Tiny (D=179).

Complements `scripts/run_r3_multiseed_backbone.py` (Tiny-DSCNN 3 seeds) by adding 3 independent
backbone training seeds (42, 101, 202) for `MobileNetV2-Tiny` (w=0.35, 264,520 params, D=179):
  1. CIFAR-10 full pretrain (Zero-Overlap: CIFAR-10 -> CIFAR-100 CIL & Si-Blurry)
  2. CIFAR-100 Base-50 pretrain (50%-Ov. CIL & Si-Blurry + Standard B50-Inc50)

Key R56 enhancements over R3-D1:
  - Evaluates matched-precision `DeepSLDA_Plastic_Q15Q15`, leak-free `DeepSLDA_BaseCV_Q15Q15`,
    `FeCAM_Shared_Q15Q15`, and parameter-free cumulative `TinyACL_v3_QA-OAS-Cum` (c_q'=1.0)
    alongside single-shot `QA-OAS` (c_q=2.0) and `Q7/Q7` (simulation).
  - Strictly disables TF32 and runs all linear algebra on deterministic CPU IEEE-754 FP32.
  - Supports `--out-dir /content/drive/MyDrive/...` for crash-safe checkpoint persistence on Colab,
    auto-downloads CIFAR-10/100 if absent, and saves intermediate raw CSV after every seed.
  - Supports `--eval-only-s42` for fast local smoke-testing without training extra seeds.

Recommended Colab T4 command (~15-20 min total for 4 x 120-epoch backbones):
  python -u scripts/run_r56_e1_mv2_multiseed.py \
      --out-dir /content/drive/MyDrive/tiny-acl-outputs/e1_mv2_multiseed \
      --sync-summary
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_e1_pretrain import evaluate_cls, train_backbone
from run_p1_rectification import (
    _build_standard_b50_inc50_splits,
    _build_tensor_splits_multiorder,
    _extract_full_cifar100_features,
    _get_ckpt_base50_order,
    _save_csv,
)
from run_r2_gate_b_patch import _eval_cl_learner
from run_r56_e2_e3_supplements import _eval_std_b50_endpoints
from run_r56_gate_b_suite import (
    CKPT_MV2_C10,
    CKPT_MV2_C100,
    EPS_GRID_9,
    build_trajectory,
    eval_trajectory_rule,
    select_eps_via_task0_cv,
)
from tinyacl.algorithms.baselines import DeepSLDACL, FeCAMCL, OFSCILPrototypeCL
from tinyacl.data.continual_streams import ContinualStreamBuilder, make_eval_loader, make_train_loader
from tinyacl.models.backbones import build_backbone
from tinyacl.utils.seed import get_device, set_seed

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def _train_mv2_seed(
    dataset: str,
    base_classes: int,
    seed: int,
    epochs: int,
    data_root: Path,
    ckpt_out: Path,
    device: torch.device,
    download: bool = True,
    num_workers: Optional[int] = None,
    cudnn_benchmark: bool = True,
) -> Path:
    if ckpt_out.exists():
        print(f"[E-1 MV2] Reusing existing checkpoint: {ckpt_out}", flush=True)
        return ckpt_out
    t_seed = time.time()
    set_seed(seed)
    # Keep canonical base50 class partition fixed (seed=42) for B50 so only model init/SGD varies
    split_seed = 42 if base_classes > 0 else seed
    builder = ContinualStreamBuilder(
        dataset_name=dataset,
        data_root=data_root,
        num_tasks=10,
        base_classes=base_classes,
        protocol="cil",
        seed=split_seed,
        download=download,
    )
    base_split, _ = builder.build_base_and_incremental_splits()
    tr_ds = base_split.train_subset if base_split is not None else builder.train_ds
    te_ds = base_split.test_subset if base_split is not None else builder.test_ds
    tr_loader = make_train_loader(tr_ds, batch_size=128, num_workers=num_workers)
    te_loader = make_eval_loader(te_ds, batch_size=256, num_workers=num_workers, persistent_workers=True)

    use_bench = bool(cudnn_benchmark) and (device.type == "cuda")
    print(
        f"[E-1 MV2] Training MobileNetV2-Tiny (w=0.35) on {dataset} "
        f"(base={base_classes}, seed={seed}, epochs={epochs}, "
        f"num_workers={tr_loader.num_workers}, persistent_workers={tr_loader.persistent_workers}, "
        f"cudnn_benchmark={use_bench})...",
        flush=True,
    )
    set_seed(seed, deterministic=not use_bench, cudnn_benchmark=use_bench)
    try:
        model = build_backbone("mobilenetv2_tiny", num_classes=builder.num_classes, width_mult=0.35)
        best_acc = train_backbone(model, tr_loader, te_loader, epochs=epochs, lr=0.05, weight_decay=5e-4, device=device)
        final_acc = evaluate_cls(model, te_loader, device)
    finally:
        if torch.cuda.is_available():
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    cfg = {
        "backbone": "mobilenetv2_tiny",
        "width_mult": 0.35,
        "dataset": dataset,
        "base_classes": base_classes,
        "seed": split_seed,
        "train_seed": seed,
        "epochs": epochs,
        "best_fp32_acc": round(best_acc, 2),
        "final_fp32_acc": round(final_acc, 2),
    }
    torch.save({"state_dict": model.state_dict(), "config": cfg, "num_classes": builder.num_classes}, ckpt_out)
    print(
        f"[E-1 MV2] Saved checkpoint -> {ckpt_out} "
        f"(final_acc={final_acc:.2f}%, elapsed={time.time() - t_seed:.1f}s)",
        flush=True,
    )
    return ckpt_out


def _eval_mv2_suite_cpu(
    scenario: str,
    protocol: str,
    backbone_seed: int,
    tr_f: List[Tuple[torch.Tensor, torch.Tensor]],
    te_f: List[Tuple[torch.Tensor, torch.Tensor]],
    D: int,
    K: int,
    base_set: Optional[set],
    std_meta: Optional[Tuple[torch.Tensor, torch.Tensor, List[int]]] = None,
) -> List[Dict[str, object]]:
    """Evaluate all core sub-256 KB methods + QA-OAS-Cum + Base-CV SLDA on CPU IEEE-754."""
    cpu_dev = torch.device("cpu")
    tr_cpu = [(x.cpu().float(), y.cpu().long()) for x, y in tr_f]
    te_cpu = [(x.cpu().float(), y.cpu().long()) for x, y in te_f]
    order_seed = 42
    rows: List[Dict[str, object]] = []

    def _rec(method: str, res: Dict[str, object], novel50_val: Optional[float] = None) -> None:
        rows.append({
            "scenario": scenario,
            "protocol": protocol,
            "backbone_seed": backbone_seed,
            "method": method,
            "aia": round(float(res["aia"]), 4),
            "last_acc": round(float(res["last_acc"]), 4),
            "novel50_acc": round(float(novel50_val), 4) if novel50_val is not None else "N/A",
            "forgetting": round(float(res["forgetting"]), 4),
            "init_fail_cnt": int(res.get("init_fail_cnt", 0)),
            "num_tasks": int(res.get("num_tasks", len(tr_cpu))),
        })

    # Reference baselines via standard learner interface on CPU
    for mname, cls_fn in [
        ("O-FSCIL_Proto_INT8", lambda: OFSCILPrototypeCL(D, K, "q7")),
        ("DeepSLDA_Plastic_Q15Q7", lambda: DeepSLDACL(D, K, 1e-4, True, "q15", "q7")),
        ("DeepSLDA_Plastic_Q15Q15", lambda: DeepSLDACL(D, K, 1e-4, True, "q15", "q15")),
        ("FeCAM_Shared_Q15Q7", lambda: FeCAMCL(D, K, per_class_cov=False, cov_precision="q15", proto_precision="q7")),
        ("FeCAM_Shared_Q15Q15", lambda: FeCAMCL(D, K, per_class_cov=False, cov_precision="q15", proto_precision="q15")),
    ]:
        set_seed(order_seed)
        res = _eval_cl_learner(cls_fn().to(cpu_dev), tr_cpu, te_cpu, base_set, cpu_dev)
        n50 = float(res["novel_acc"]) if ("novel_acc" in res and std_meta is not None) else None
        _rec(mname, res, n50)

    # Precomputed trajectories on CPU for Q7/Q7 (sim), Q15/Q7, Q15/Q15
    traj_q7 = build_trajectory(tr_cpu, K, state_prec="q7_global", gamma_prec="q7")
    traj_q15q7 = build_trajectory(tr_cpu, K, state_prec="q15", gamma_prec="q7")
    traj_q15q15 = build_trajectory(tr_cpu, K, state_prec="q15", gamma_prec="q15")

    # Leak-free Task-0 5-fold CV tuned Deep SLDA (Q15/Q15)
    eps_bcv, _, _ = select_eps_via_task0_cv(tr_cpu[0][0], tr_cpu[0][1], "q15", "q15", EPS_GRID_9, n_folds=5, seed=order_seed)
    res_bcv = eval_trajectory_rule(traj_q15q15, te_cpu, "fixed_convex", eps_bcv, compute_cond=False)
    n50_bcv = _eval_std_b50_endpoints(traj_q15q15[-1], std_meta[0], std_meta[1], std_meta[2], "fixed_convex", eps_bcv)[1] if std_meta else None
    _rec("DeepSLDA_BaseCV_Q15Q15", res_bcv, n50_bcv)

    for mname, traj, mode, param in [
        ("TinyACL_v3_QA-OAS_Q7Q7", traj_q7, "qa_oas", 2.0),
        ("TinyACL_v3_QA-OAS-Cum_Q7Q7", traj_q7, "qa_oas_cum", 1.0),
        ("TinyACL_v3_QA-OAS_Q15Q7", traj_q15q7, "qa_oas", 2.0),
        ("TinyACL_v3_QA-OAS_Q15Q15", traj_q15q15, "qa_oas", 2.0),
        ("TinyACL_v3_QA-OAS-Cum_Q15Q15", traj_q15q15, "qa_oas_cum", 1.0),
    ]:
        res = eval_trajectory_rule(traj, te_cpu, mode, param, compute_cond=False)
        n50 = _eval_std_b50_endpoints(traj[-1], std_meta[0], std_meta[1], std_meta[2], mode, param)[1] if std_meta else None
        _rec(mname, res, n50)

    return rows


def _aggregate_mv2_seeds(raw_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[tuple, List[Dict[str, object]]] = {}
    for r in raw_rows:
        groups.setdefault((r["scenario"], r["protocol"], r["method"]), []).append(r)

    lookup = {(r["scenario"], r["protocol"], int(r["backbone_seed"]), r["method"]): float(r["last_acc"]) for r in raw_rows}
    out = []
    for (sc, pr, m), items in groups.items():
        aia_v = [float(x["aia"]) for x in items]
        last_v = [float(x["last_acc"]) for x in items]
        n50_v = [float(x["novel50_acc"]) for x in items if x["novel50_acc"] != "N/A"]
        seeds_used = sorted(int(x["backbone_seed"]) for x in items)

        # Matched-precision Q15/Q15 deltas (fixes Round 6 M4 cross-precision issue)
        d_slda15 = [lookup[(sc, pr, s, m)] - lookup.get((sc, pr, s, "DeepSLDA_Plastic_Q15Q15"), np.nan) for s in seeds_used]
        d_bcv15 = [lookup[(sc, pr, s, m)] - lookup.get((sc, pr, s, "DeepSLDA_BaseCV_Q15Q15"), np.nan) for s in seeds_used]
        d_fecam15 = [lookup[(sc, pr, s, m)] - lookup.get((sc, pr, s, "FeCAM_Shared_Q15Q15"), np.nan) for s in seeds_used]

        out.append({
            "scenario": sc,
            "protocol": pr,
            "method": m,
            "n_backbone_seeds": len(items),
            "aia_mean": round(float(np.mean(aia_v)), 2),
            "aia_std": round(float(np.std(aia_v, ddof=1)) if len(aia_v) > 1 else 0.0, 2),
            "last_acc_mean": round(float(np.mean(last_v)), 2),
            "last_acc_std": round(float(np.std(last_v, ddof=1)) if len(last_v) > 1 else 0.0, 2),
            "novel50_mean": round(float(np.mean(n50_v)), 2) if n50_v else "N/A",
            "novel50_std": round(float(np.std(n50_v, ddof=1)) if len(n50_v) > 1 else 0.0, 2) if n50_v else "N/A",
            "delta_vs_slda_q15q15_mean": round(float(np.nanmean(d_slda15)), 2),
            "delta_vs_slda_q15q15_min": round(float(np.nanmin(d_slda15)), 2),
            "delta_vs_bcv_q15q15_mean": round(float(np.nanmean(d_bcv15)), 2),
            "delta_vs_fecam_q15q15_mean": round(float(np.nanmean(d_fecam15)), 2),
            "wins_vs_slda_q15q15": f"{sum(v > 0 for v in d_slda15)}/{len(d_slda15)}",
            "wins_vs_fecam_q15q15": f"{sum(v > 0 for v in d_fecam15)}/{len(d_fecam15)}",
            "init_fail_total": f"{sum(int(x['init_fail_cnt']) for x in items)}/{sum(int(x['num_tasks']) for x in items)}",
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="E-1: 3-Backbone-Seed Robustness for MobileNetV2-Tiny (Colab-Ready)")
    parser.add_argument("--data-root", type=str, default=str(ROOT / "base-session" / "dataset"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "r56_e1_mv2_multiseed"))
    parser.add_argument("--ckpt-mv2-c10-s42", type=str, default=str(CKPT_MV2_C10))
    parser.add_argument("--ckpt-mv2-c100-s42", type=str, default=str(CKPT_MV2_C100))
    parser.add_argument("--extra-seeds", type=int, nargs="+", default=[101, 202])
    parser.add_argument("--vision-epochs", type=int, default=120)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--eval-only-s42", action="store_true", help="Fast smoke test: evaluate existing seed-42 ckpts only")
    parser.add_argument("--sync-summary", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=None, help="DataLoader workers (default: auto, 4 on Linux/Colab CUDA, 0 on Windows/CPU)")
    parser.add_argument("--no-cudnn-benchmark", action="store_true", help="Disable cuDNN auto-tuner during 32x32 backbone pretraining (strict cuDNN determinism)")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)
    device = get_device(args.device)
    download = not args.no_download
    cudnn_bench = (not args.no_cudnn_benchmark) and (device.type == "cuda")
    seeds_extra = [] if args.eval_only_s42 else list(args.extra_seeds)
    print(
        f"[E-1 MV2] Device={device} | ExtraSeeds={seeds_extra} | "
        f"NumWorkers={args.num_workers if args.num_workers is not None else 'auto'} | "
        f"cuDNNBenchmark={cudnn_bench} | OutDir={out_dir}",
        flush=True,
    )

    if download and not (data_root / "cifar-100-python").exists():
        import torchvision
        data_root.mkdir(parents=True, exist_ok=True)
        torchvision.datasets.CIFAR100(root=str(data_root), train=True, download=True)

    raw_rows: List[Dict[str, object]] = []

    # 1. Vision Zero-Overlap (CIFAR-10 full pretrain -> CIFAR-100 CIL & Si-Blurry)
    c10_s42 = Path(args.ckpt_mv2_c10_s42)
    if not c10_s42.exists():
        c10_s42 = _train_mv2_seed(
            "cifar10", 0, 42, args.vision_epochs, data_root, ckpt_dir / "mv2_c10_s42.pt",
            device, download, num_workers=args.num_workers, cudnn_benchmark=cudnn_bench,
        )
    c10_ckpts: Dict[int, Path] = {42: c10_s42}
    for s in seeds_extra:
        c10_ckpts[s] = _train_mv2_seed(
            "cifar10", 0, s, args.vision_epochs, data_root, ckpt_dir / f"mv2_c10_s{s}.pt",
            device, download, num_workers=args.num_workers, cudnn_benchmark=cudnn_bench,
        )

    for s, cp in c10_ckpts.items():
        F_tr, y_tr, F_te, y_te, _, D = _extract_full_cifar100_features("mobilenetv2_tiny", cp, 8, data_root, device)
        for proto in ("cil", "si_blurry"):
            tr_f, te_f = _build_tensor_splits_multiorder(F_tr, y_tr, F_te, y_te, 100, 10, proto, 42)
            raw_rows.extend(_eval_mv2_suite_cpu("mv2_zero", proto, s, tr_f, te_f, D, 100, None))
        _save_csv(raw_rows, out_dir / "r56_e1_mv2_multiseed_raw.csv")
        print(f"  [E-1 MV2] Evaluated mv2_zero backbone_seed={s}", flush=True)

    # 2. Vision 50%-Overlap (CIFAR-100 B50 pretrain -> 50%-Ov. CIL/SiB + Standard B50-Inc50)
    c100_s42 = Path(args.ckpt_mv2_c100_s42)
    if not c100_s42.exists():
        c100_s42 = _train_mv2_seed(
            "cifar100", 50, 42, args.vision_epochs, data_root, ckpt_dir / "mv2_c100_b50_s42.pt",
            device, download, num_workers=args.num_workers, cudnn_benchmark=cudnn_bench,
        )
    c100_ckpts: Dict[int, Path] = {42: c100_s42}
    for s in seeds_extra:
        c100_ckpts[s] = _train_mv2_seed(
            "cifar100", 50, s, args.vision_epochs, data_root, ckpt_dir / f"mv2_c100_b50_s{s}.pt",
            device, download, num_workers=args.num_workers, cudnn_benchmark=cudnn_bench,
        )

    for s, cp in c100_ckpts.items():
        F_tr, y_tr, F_te, y_te, ckpt, D = _extract_full_cifar100_features("mobilenetv2_tiny", cp, 8, data_root, device)
        for proto in ("cil", "si_blurry"):
            tr_f, te_f = _build_tensor_splits_multiorder(F_tr, y_tr, F_te, y_te, 100, 10, proto, 42)
            raw_rows.extend(_eval_mv2_suite_cpu("mv2_50ov", proto, s, tr_f, te_f, D, 100, None))
        base50, novel50 = _get_ckpt_base50_order(ckpt)
        tr_std, te_std = _build_standard_b50_inc50_splits(F_tr, y_tr, F_te, y_te, base50, novel50, 10, 42)
        raw_rows.extend(
            _eval_mv2_suite_cpu(
                "mv2_50ov_std_b50inc50",
                "std_b50_inc50",
                s,
                tr_std,
                te_std,
                D,
                100,
                set(base50),
                std_meta=(F_te.cpu().float(), y_te.cpu().long(), novel50),
            )
        )
        _save_csv(raw_rows, out_dir / "r56_e1_mv2_multiseed_raw.csv")
        print(f"  [E-1 MV2] Evaluated mv2_50ov & std_b50 backbone_seed={s}", flush=True)

    summary = _aggregate_mv2_seeds(raw_rows)
    _save_csv(raw_rows, out_dir / "r56_e1_mv2_multiseed_raw.csv")
    _save_csv(summary, out_dir / "r56_e1_mv2_multiseed_summary.csv")
    if args.sync_summary and not args.eval_only_s42:
        _save_csv(summary, ROOT / "results_summary" / "r56_e1_mv2_multiseed_summary.csv")

    print(f"\n================ [E-1 MV2-Tiny Multi-Seed Summary ({time.time() - t0:.1f}s)] ================")
    for r in summary:
        print(
            f"  {r['scenario']:23s} | {r['protocol']:13s} | {r['method']:28s} | "
            f"Last={r['last_acc_mean']:5.2f}+/-{r['last_acc_std']:4.2f}% | "
            f"vs SLDA15={r['delta_vs_slda_q15q15_mean']:+5.2f} ({r['wins_vs_slda_q15q15']}) | "
            f"vs BaseCV15={r['delta_vs_bcv_q15q15_mean']:+5.2f} | "
            f"Fails={r['init_fail_total']}"
        )


if __name__ == "__main__":
    main()
