"""Round 3 Gate R3-D (R3-D1): Multi-Backbone-Seed Robustness Verification (M9 True Training Variance).

Addresses Review Round 3 M9: analytic closed-form CL has zero/tiny class-ordering variance on a single
frozen backbone, so true statistical variance across training randomness requires multiple independent
backbone training seeds.

Trains 2 additional independent backbone seeds (`101`, `202`) alongside the existing canonical `seed=42`
checkpoint (total: **3 independent backbone training seeds**) for the compact 80 KB `Tiny-DSCNN` on:
  1. Vision Zero-Overlap (`CIFAR-10 -> CIFAR-100`, 10-task CIL & Si-Blurry)
  2. Vision Standard `B50-Inc50` (`CIFAR-100 B50 -> 10x5 novel`)
  3. Audio KWS (`Speech Commands v2`, 15-word pretrain -> 35-word & Zero-20 unseen CIL & Si-Blurry)

Evaluates all core sub-256 KB methods (`O-FSCIL†`, `Deep SLDA Q15/Q7 & Q15/Q15`, `FeCAM-Shared Q15/Q7
& Q15/Q15`, `TinyACL Q7/Q7`, `TinyACL Q15/Q7`, `TinyACL Q15/Q15`) on every backbone seed and reports:
  - Cross-backbone `mean +/- std` (true training-seed variance!)
  - Per-backbone paired advantage `Delta_s = Acc(TinyACL) - Acc(Baseline)` across all 3 seeds (3/3 consistency).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_e1_pretrain import evaluate_cls, train_backbone
from run_kws_v3 import (
    extract_tensor_features,
    load_or_build_kws_dataset,
    make_kws_task_splits,
)
from run_p1_rectification import (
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
from tinyacl.data.continual_streams import ContinualStreamBuilder, make_eval_loader, make_train_loader
from tinyacl.models.backbones import build_backbone
from tinyacl.models.quant_sim import QuantizedFeatureExtractor
from tinyacl.utils.seed import get_device, set_seed


def _eval_core_suite(
    scenario: str,
    protocol: str,
    backbone_seed: int,
    tr_f: List[Tuple[torch.Tensor, torch.Tensor]],
    te_f: List[Tuple[torch.Tensor, torch.Tensor]],
    D: int,
    K: int,
    base_set: Optional[set],
    device: torch.device,
) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    order_seed = 42  # Fixed canonical class order so variance isolates pure backbone-training randomness

    def _rec(method: str, res: Dict[str, object]) -> None:
        rows.append({
            "scenario": scenario,
            "protocol": protocol,
            "backbone_seed": backbone_seed,
            "method": method,
            "aia": res["aia"],
            "last_acc": res["last_acc"],
            "forgetting": res["forgetting"],
            "init_fail_cnt": int(res.get("init_fail_cnt", 0)),
            "num_tasks": int(res.get("num_tasks", len(tr_f))),
        })

    set_seed(order_seed)
    _rec("O-FSCIL_Proto_INT8", _eval_cl_learner(OFSCILPrototypeCL(D, K, "q7").to(device), tr_f, te_f, base_set, device))
    for mname, cls_fn in [
        ("DeepSLDA_Plastic_Q15Q7", lambda: DeepSLDACL(D, K, 1e-4, True, "q15", "q7")),
        ("DeepSLDA_Plastic_Q15Q15", lambda: DeepSLDACL(D, K, 1e-4, True, "q15", "q15")),
        ("FeCAM_Shared_Q15Q7", lambda: FeCAMCL(D, K, per_class_cov=False, cov_precision="q15", proto_precision="q7")),
        ("FeCAM_Shared_Q15Q15", lambda: FeCAMCL(D, K, per_class_cov=False, cov_precision="q15", proto_precision="q15")),
    ]:
        set_seed(order_seed)
        _rec(mname, _eval_cl_learner(cls_fn().to(device), tr_f, te_f, base_set, device))

    for mname, sp, gp in [
        ("TinyACL_v3_QA-OAS_Q7Q7", "q7_global", "q7"),
        ("TinyACL_v3_QA-OAS_Q15Q7", "q15", "q7"),
        ("TinyACL_v3_QA-OAS_Q15Q15", "q15", "q15"),
    ]:
        res = _eval_welford_detailed(tr_f, te_f, K, mname, "qa_oas", 0.0, 2.0, sp, gp, device, base_set)
        _rec(mname, res)
    return rows


def _train_vision_dscnn_seed(
    dataset: str,
    base_classes: int,
    seed: int,
    epochs: int,
    data_root: Path,
    ckpt_out: Path,
    device: torch.device,
    num_workers: Optional[int] = None,
    cudnn_benchmark: bool = True,
) -> Path:
    if ckpt_out.exists():
        print(f"[R3-D1] Reusing existing checkpoint: {ckpt_out}", flush=True)
        return ckpt_out
    set_seed(seed)
    # Keep canonical base50 class partition fixed (seed=42) for B50-Inc50 so only model init/SGD varies!
    split_seed = 42 if base_classes > 0 else seed
    builder = ContinualStreamBuilder(
        dataset_name=dataset,
        data_root=data_root,
        num_tasks=10,
        base_classes=base_classes,
        protocol="cil",
        seed=split_seed,
        download=False,
    )
    base_split, _ = builder.build_base_and_incremental_splits()
    tr_ds = base_split.train_subset if base_split is not None else builder.train_ds
    te_ds = base_split.test_subset if base_split is not None else builder.test_ds
    tr_loader = make_train_loader(tr_ds, batch_size=128, num_workers=num_workers)
    te_loader = make_eval_loader(te_ds, batch_size=256, num_workers=num_workers, persistent_workers=True)

    use_bench = bool(cudnn_benchmark) and (device.type == "cuda")
    print(
        f"[R3-D1] Training Tiny-DSCNN on {dataset} (base={base_classes}, seed={seed}, epochs={epochs}, "
        f"num_workers={tr_loader.num_workers}, cudnn_benchmark={use_bench})...",
        flush=True,
    )
    set_seed(seed, deterministic=not use_bench, cudnn_benchmark=use_bench)
    try:
        model = build_backbone("tiny_dscnn", num_classes=builder.num_classes, width_mult=1.0)
        train_backbone(model, tr_loader, te_loader, epochs=epochs, lr=0.05, weight_decay=5e-4, device=device)
    finally:
        if torch.cuda.is_available():
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    cfg = {
        "backbone": "tiny_dscnn",
        "width_mult": 1.0,
        "dataset": dataset,
        "base_classes": base_classes,
        "seed": split_seed,
        "train_seed": seed,
        "epochs": epochs,
    }
    torch.save({"state_dict": model.state_dict(), "config": cfg, "num_classes": builder.num_classes}, ckpt_out)
    print(f"[R3-D1] Saved checkpoint -> {ckpt_out}", flush=True)
    return ckpt_out


def _train_kws_dscnn_seed(
    X_tr: torch.Tensor,
    y_tr: torch.Tensor,
    X_te: torch.Tensor,
    y_te: torch.Tensor,
    base15_ids: List[int],
    seed: int,
    epochs: int,
    ckpt_out: Path,
    device: torch.device,
) -> Path:
    if ckpt_out.exists():
        print(f"[R3-D1] Reusing existing KWS checkpoint: {ckpt_out}", flush=True)
        return ckpt_out
    print(f"[R3-D1] Training Tiny-DSCNN on KWS 15-base (seed={seed}, epochs={epochs})...", flush=True)
    set_seed(seed)
    base_set = set(base15_ids)
    tr_mask = torch.tensor([int(y) in base_set for y in y_tr.tolist()], dtype=torch.bool)
    te_mask = torch.tensor([int(y) in base_set for y in y_te.tolist()], dtype=torch.bool)
    pin = device.type == "cuda"
    tr_loader = DataLoader(TensorDataset(X_tr[tr_mask], y_tr[tr_mask]), batch_size=128, shuffle=True, pin_memory=pin)
    te_loader = DataLoader(TensorDataset(X_te[te_mask], y_te[te_mask]), batch_size=256, shuffle=False, pin_memory=pin)

    model = build_backbone("tiny_dscnn", num_classes=35, width_mult=1.0).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(device, non_blocking=pin), yb.to(device, non_blocking=pin)
            opt.zero_grad(set_to_none=True)
            F.cross_entropy(model(xb), yb).backward()
            opt.step()
        sched.step()
        if ep == 1 or ep % max(1, epochs // 4) == 0 or ep == epochs:
            acc = evaluate_cls(model, te_loader, device)
            print(f"  [KWS Seed {seed} | Epoch {ep:2d}/{epochs}] base15_acc={acc:.2f}%", flush=True)
    ckpt_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "base_classes": base15_ids, "train_seed": seed}, ckpt_out)
    print(f"[R3-D1] Saved KWS checkpoint -> {ckpt_out}", flush=True)
    return ckpt_out


def _aggregate_backbone_seeds(raw_rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    groups: Dict[tuple, List[Dict[str, object]]] = {}
    for r in raw_rows:
        groups.setdefault((r["scenario"], r["protocol"], r["method"]), []).append(r)

    # Also compute per-seed paired advantage vs DeepSLDA_Q15Q7 / FeCAM_Q15Q7
    lookup = {(r["scenario"], r["protocol"], r["backbone_seed"], r["method"]): float(r["last_acc"]) for r in raw_rows}
    out = []
    for (sc, pr, m), items in groups.items():
        aia_v = [float(x["aia"]) for x in items]
        last_v = [float(x["last_acc"]) for x in items]
        seeds_used = sorted(int(x["backbone_seed"]) for x in items)
        d_slda = [lookup[(sc, pr, s, m)] - lookup.get((sc, pr, s, "DeepSLDA_Plastic_Q15Q7"), np.nan) for s in seeds_used]
        d_fecam = [lookup[(sc, pr, s, m)] - lookup.get((sc, pr, s, "FeCAM_Shared_Q15Q7"), np.nan) for s in seeds_used]
        out.append({
            "scenario": sc,
            "protocol": pr,
            "method": m,
            "n_backbone_seeds": len(items),
            "aia_mean": round(float(np.mean(aia_v)), 2),
            "aia_std": round(float(np.std(aia_v, ddof=1)) if len(aia_v) > 1 else 0.0, 2),
            "last_acc_mean": round(float(np.mean(last_v)), 2),
            "last_acc_std": round(float(np.std(last_v, ddof=1)) if len(last_v) > 1 else 0.0, 2),
            "delta_vs_slda_q15q7_mean": round(float(np.nanmean(d_slda)), 2),
            "delta_vs_slda_q15q7_min": round(float(np.nanmin(d_slda)), 2),
            "delta_vs_fecam_q15q7_mean": round(float(np.nanmean(d_fecam)), 2),
            "delta_vs_fecam_q15q7_min": round(float(np.nanmin(d_fecam)), 2),
            "wins_vs_slda": f"{sum(v > 0 for v in d_slda)}/{len(d_slda)}",
            "wins_vs_fecam": f"{sum(v > 0 for v in d_fecam)}/{len(d_fecam)}",
            "init_fail_total": f"{sum(int(x['init_fail_cnt']) for x in items)}/{sum(int(x['num_tasks']) for x in items)}",
        })
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="R3-D1: Multi-Backbone-Seed Training & Evaluation (Tiny-DSCNN)")
    parser.add_argument("--data-root", type=str, default=str(ROOT / "base-session" / "dataset"))
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results" / "r3_multiseed_backbone"))
    parser.add_argument("--ckpt-dscnn-c10-s42", type=str, required=True)
    parser.add_argument("--ckpt-dscnn-c100-s42", type=str, required=True)
    parser.add_argument("--ckpt-kws-s42", type=str, required=True)
    parser.add_argument("--extra-seeds", type=int, nargs="+", default=[101, 202])
    parser.add_argument("--vision-epochs", type=int, default=120)
    parser.add_argument("--kws-epochs", type=int, default=45)
    parser.add_argument("--sync-summary", action="store_true")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--no-cudnn-benchmark", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)
    device = get_device(args.device)
    cudnn_bench = (not args.no_cudnn_benchmark) and (device.type == "cuda")
    print(f"[R3-D1] Device={device} | ExtraSeeds={args.extra_seeds} | cuDNNBenchmark={cudnn_bench} | OutDir={out_dir}", flush=True)

    raw_rows: List[Dict[str, object]] = []

    # 1. Vision Zero-Overlap (CIFAR-10 -> CIFAR-100)
    c10_ckpts: Dict[int, Path] = {42: Path(args.ckpt_dscnn_c10_s42)}
    for s in args.extra_seeds:
        c10_ckpts[s] = _train_vision_dscnn_seed(
            "cifar10", 0, s, args.vision_epochs, data_root, ckpt_dir / f"dscnn_c10_s{s}.pt",
            device, num_workers=args.num_workers, cudnn_benchmark=cudnn_bench,
        )
    for s, cp in c10_ckpts.items():
        F_tr, y_tr, F_te, y_te, _, D = _extract_full_cifar100_features("tiny_dscnn", cp, 8, data_root, device)
        for proto in ("cil", "si_blurry"):
            tr_f, te_f = _build_tensor_splits_multiorder(F_tr, y_tr, F_te, y_te, 100, 10, proto, 42)
            raw_rows.extend(_eval_core_suite("dscnn_zero", proto, s, tr_f, te_f, D, 100, None, device))
        print(f"  [R3-D1] Evaluated dscnn_zero backbone_seed={s}", flush=True)

    # 2. Vision Standard B50-Inc50 (CIFAR-100 B50 -> 10x5 novel)
    c100_ckpts: Dict[int, Path] = {42: Path(args.ckpt_dscnn_c100_s42)}
    for s in args.extra_seeds:
        c100_ckpts[s] = _train_vision_dscnn_seed(
            "cifar100", 50, s, args.vision_epochs, data_root, ckpt_dir / f"dscnn_c100_b50_s{s}.pt",
            device, num_workers=args.num_workers, cudnn_benchmark=cudnn_bench,
        )
    for s, cp in c100_ckpts.items():
        F_tr, y_tr, F_te, y_te, ckpt, D = _extract_full_cifar100_features("tiny_dscnn", cp, 8, data_root, device)
        base50, novel50 = _get_ckpt_base50_order(ckpt)
        tr_f, te_f = _build_standard_b50_inc50_splits(F_tr, y_tr, F_te, y_te, base50, novel50, 10, 42)
        raw_rows.extend(_eval_core_suite("dscnn_50ov_std_b50inc50", "std_b50_inc50", s, tr_f, te_f, D, 100, set(base50), device))
        print(f"  [R3-D1] Evaluated dscnn_std_b50 backbone_seed={s}", flush=True)

    # 3. Audio KWS (Speech Commands v2 15-base -> 35w & Zero-20)
    X_tr_k, y_tr_k, X_te_k, y_te_k, _ = load_or_build_kws_dataset(data_root, device, synthetic_audio=False, seed=42)
    ckpt42_blob = torch.load(Path(args.ckpt_kws_s42), map_location="cpu", weights_only=False)
    base15_ids = ckpt42_blob.get("base_classes", [])
    if not base15_ids:
        rng_k = np.random.default_rng(42)
        perm_k = np.arange(35)
        rng_k.shuffle(perm_k)
        base15_ids = sorted(perm_k[:15].tolist())
    novel20_ids = sorted([i for i in range(35) if i not in set(base15_ids)])

    kws_ckpts: Dict[int, Path] = {42: Path(args.ckpt_kws_s42)}
    for s in args.extra_seeds:
        kws_ckpts[s] = _train_kws_dscnn_seed(
            X_tr_k, y_tr_k, X_te_k, y_te_k, base15_ids, s, args.kws_epochs, ckpt_dir / f"kws_dscnn_b15_s{s}.pt", device
        )
    for s, cp in kws_ckpts.items():
        bb_k = build_backbone("tiny_dscnn", num_classes=35, width_mult=1.0)
        _load_ckpt_strict_backbone(bb_k, cp)
        ext_k = QuantizedFeatureExtractor(bb_k, weight_bits=8, act_bits=8, l2_normalize=True).to(device)
        F_tr_k = extract_tensor_features(ext_k, X_tr_k, device, batch_size=512)
        F_te_k = extract_tensor_features(ext_k, X_te_k, device, batch_size=512)
        for scen, cls_subset, n_tasks in [("kws_all35", list(range(35)), 7), ("kws_zero20", novel20_ids, 4)]:
            for proto in ("cil", "si_blurry"):
                tr_f, te_f, K_s = make_kws_task_splits(F_tr_k, y_tr_k, F_te_k, y_te_k, cls_subset, n_tasks, proto, 42)
                raw_rows.extend(_eval_core_suite(scen, proto, s, tr_f, te_f, ext_k.feat_dim, K_s, None, device))
        print(f"  [R3-D1] Evaluated KWS backbone_seed={s}", flush=True)

    summary = _aggregate_backbone_seeds(raw_rows)
    _save_csv(raw_rows, out_dir / "r3_multiseed_backbone_raw.csv")
    _save_csv(summary, out_dir / "r3_multiseed_backbone_summary.csv")
    if args.sync_summary:
        _save_csv(summary, ROOT / "results_summary" / "r3_multiseed_backbone_summary.csv")

    print("\n================ [R3-D1: 3-Backbone-Seed Robustness Summary] ================")
    for r in summary:
        print(
            f"  {r['scenario']:23s} | {r['protocol']:13s} | {r['method']:25s} | "
            f"Last={r['last_acc_mean']:5.2f}+/-{r['last_acc_std']:4.2f}% | "
            f"vs SLDA={r['delta_vs_slda_q15q7_mean']:+5.2f} (min {r['delta_vs_slda_q15q7_min']:+5.2f}, {r['wins_vs_slda']}) | "
            f"vs FeCAM={r['delta_vs_fecam_q15q7_mean']:+5.2f} ({r['wins_vs_fecam']})"
        )


if __name__ == "__main__":
    main()
