"""E2 v3.0 & E4 v3.0: Multi-Seed Paper Main Table & Bit-Width Stability Matrix.

Modes:
  - main_table:
      Compares 12 methods across multiple seeds on BOTH CIL (hard) and Si-Blurry (medium):
        1. Finetune_LowerBound
        2. Light_EWC
        3. Light_LwF
        4. LifeLearner_Lite_64KB (INT8 compressed replay)
        5. TTE_SparseCL_25pct (sparse update)
        6. O-FSCIL_Proto_INT8 (first-order prototype SOTA, ~18 KB)
        7. SeedRP512_CORE-ACL_r32 (v2 falsified RP+lowrank control, ~85 KB)
        8. Raw_Ridge_M=D_Q15 (v2 Branch B raw ridge, ~50 KB)
        9. TinyACL_v3_QA-OAS_Q15Q7 (Chan/Welford PSD + QA-OAS, ~50 KB, zero-tuning)
       10. TinyACL_v3_QA-Cond_Q15Q7 (Chan/Welford PSD + QA-Cond k=200, ~50 KB)
       11. TinyACL_v3_QA-Cond_Q15Q15 (Chan/Welford PSD + Q15 prototypes, ~67 KB)
       12. TinyACL_v3_FP32_Upper (Chan/Welford FP32 theoretical upper bound)
  - e4_ablation:
      3-seed cross-ablation of Backbone {FP32, INT8, INT4} x State {FP32, Q15, Q12, Q10, Q7}
      comparing Naive small alpha (2e-5) vs QA-OAS (cq=2) vs QA-Cond (k=200, cq=2).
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_e0c_adaptive_shrinkage import eval_config, extract_all_features
from tinyacl.algorithms.baselines import (
    CompressedReplayCL,
    LightEWCCL,
    LightLwFCL,
    OFSCILPrototypeCL,
    SequentialFinetuneCL,
    SparseLastKCL,
)
from tinyacl.algorithms.lowrank_qrls import LowRankQRLS, QRLSConfig
from tinyacl.algorithms.seed_rp import SeedRP
from tinyacl.data.continual_streams import ContinualStreamBuilder
from tinyacl.models.backbones import build_backbone, count_backbone_params
from tinyacl.models.quant_sim import QuantizedFeatureExtractor
from tinyacl.utils.metrics import compute_cl_metrics
from tinyacl.utils.seed import create_run_dir, get_device, set_seed
from tinyacl.utils.sram_estimator import (
    DEFAULT_HAL_KB,
    DEFAULT_STACK_KB,
    estimate_tinyacl_memory,
    estimate_welford_tinyacl_sram,
)


def _load_ckpt_safe(backbone: torch.nn.Module, ckpt: Optional[dict]) -> None:
    if ckpt is None:
        return
    model_sd = backbone.state_dict()
    filtered = {
        k: v for k, v in ckpt["state_dict"].items()
        if k in model_sd and v.shape == model_sd[k].shape and not k.startswith("fc.")
    }
    non_fc_keys = [k for k in model_sd if not k.startswith("fc.")]
    load_ratio = len(filtered) / max(1, len(non_fc_keys))
    if load_ratio < 0.9:
        raise RuntimeError(
            f"Checkpoint shape mismatch! Loaded only {len(filtered)}/{len(non_fc_keys)} non-fc keys."
        )
    backbone.load_state_dict(filtered, strict=False)


def _eval_base_novel(preds: torch.Tensor, y_true: torch.Tensor, base_set: Optional[set]) -> Tuple[object, object]:
    if not base_set:
        return "N/A", "N/A"
    is_base = torch.tensor([int(y) in base_set for y in y_true.tolist()], dtype=torch.bool)
    b_acc = round(100.0 * float((preds[is_base] == y_true[is_base]).float().mean().item()), 2) if is_base.any() else "N/A"
    n_acc = round(100.0 * float((preds[~is_base] == y_true[~is_base]).float().mean().item()), 2) if (~is_base).any() else "N/A"
    return b_acc, n_acc


@torch.no_grad()
def _eval_qrls_arm(
    tr_f,
    te_f,
    feat_dim: int,
    num_classes: int,
    base_set: Optional[set],
    proj_type: str,
    proj_dim: int,
    solver_type: str,
    rank: int,
    seed: int,
    device: torch.device,
) -> Dict[str, object]:
    T = len(tr_f)
    rp = SeedRP(feat_dim, proj_dim, proj_type=proj_type, seed=seed + 2463534242).to(device)
    head = LowRankQRLS(
        QRLSConfig(
            feat_dim=rp.out_dim,
            num_classes=num_classes,
            solver_type=solver_type,
            state_precision="q15",
            compute_precision="fp32",
            gamma_precision="q7",
            ridge_lambda=1.0,
            rank=rank,
        )
    ).to(device)
    acc_mat = np.zeros((T, T), dtype=np.float64)
    seen = torch.zeros(num_classes, dtype=torch.bool, device=device)

    for t in range(T):
        xf, yf = tr_f[t]
        zf = rp(xf.to(device))
        yf_dev = yf.to(device, dtype=torch.long)
        seen[yf_dev] = True
        for start in range(0, zf.shape[0], 128):
            head.update_batch(zf[start : start + 128], yf_dev[start : start + 128])
        for j in range(t + 1):
            xte, yte = te_f[j]
            logits = head(rp(xte.to(device))).masked_fill(~seen.unsqueeze(0), -1e9)
            preds = logits.argmax(dim=1).cpu()
            acc_mat[t, j] = 100.0 * float((preds == yte).float().mean().item())

    all_xte = torch.cat([x for x, _ in te_f], dim=0).to(device)
    all_yte = torch.cat([y for _, y in te_f], dim=0)
    preds_all = head(rp(all_xte)).masked_fill(~seen.unsqueeze(0), -1e9).argmax(dim=1).cpu()
    b50, n50 = _eval_base_novel(preds_all, all_yte, base_set)
    cl = compute_cl_metrics(acc_mat)
    stab = head.inspect_stability()
    return {
        "aia": round(cl.avg_incremental_acc, 2),
        "last_acc": round(cl.last_avg_acc, 2),
        "base50_acc": b50,
        "novel50_acc": n50,
        "forgetting": round(cl.avg_forgetting, 2),
        "cond": stab.to_dict()["max_condition_number"],
        "chol_fail": f"0/{T}",
    }


def _eval_grad_arm(
    method_cls,
    kwargs: Dict[str, object],
    tr_f,
    te_f,
    base_set: Optional[set],
    device: torch.device,
) -> Dict[str, object]:
    T = len(tr_f)
    model = method_cls(**kwargs).to(device)
    acc_mat = np.zeros((T, T), dtype=np.float64)
    for t in range(T):
        xf, yf = tr_f[t]
        model.fit_task(xf.to(device), yf.to(device))
        for j in range(t + 1):
            xte, yte = te_f[j]
            preds = model.predict(xte.to(device)).argmax(dim=1).cpu()
            acc_mat[t, j] = 100.0 * float((preds == yte).float().mean().item())
    all_xte = torch.cat([x for x, _ in te_f], dim=0).to(device)
    all_yte = torch.cat([y for _, y in te_f], dim=0)
    preds_all = model.predict(all_xte).argmax(dim=1).cpu()
    b50, n50 = _eval_base_novel(preds_all, all_yte, base_set)
    cl = compute_cl_metrics(acc_mat)
    return {
        "aia": round(cl.avg_incremental_acc, 2),
        "last_acc": round(cl.last_avg_acc, 2),
        "base50_acc": b50,
        "novel50_acc": n50,
        "forgetting": round(cl.avg_forgetting, 2),
        "cond": 1.0,
        "chol_fail": f"0/{T}",
    }


def _aggregate_rows(rows: List[Dict[str, object]], group_keys: Tuple[str, ...]) -> List[Dict[str, object]]:
    buckets: Dict[Tuple[object, ...], List[Dict[str, object]]] = {}
    for r in rows:
        key = tuple(r[k] for k in group_keys)
        buckets.setdefault(key, []).append(r)

    summary_rows: List[Dict[str, object]] = []
    for key, items in buckets.items():
        out = {k: v for k, v in zip(group_keys, key)}
        for metric in ("aia", "last_acc", "forgetting"):
            vals = [float(x[metric]) for x in items]
            out[f"{metric}_mean"] = round(float(np.mean(vals)), 2)
            out[f"{metric}_std"] = round(float(np.std(vals)), 2)
        for metric in ("base50_acc", "novel50_acc"):
            vals = [float(x[metric]) for x in items if x[metric] != "N/A"]
            out[f"{metric}_mean"] = round(float(np.mean(vals)), 2) if vals else "N/A"
        out["state_kb"] = items[0].get("state_kb", "N/A")
        out["peak_sram_kb"] = items[0].get("peak_sram_kb", "N/A")
        out["n_seeds"] = len(items)
        summary_rows.append(out)
    return summary_rows


def _estimate_welford_sram_kb(
    n_params: int,
    w_bits: int,
    arena_kb: float,
    D: int,
    K: int,
    state_prec: str,
    gamma_prec: str,
) -> Tuple[float, float]:
    """Unified Peak SRAM: state + max(forward_arena, FP32_Cholesky_workspace) + stack(8) + HAL(5)."""
    st_kb, _ws_kb, pk_kb = estimate_welford_tinyacl_sram(
        feat_dim=D,
        num_classes=K,
        forward_arena_kb=arena_kb,
        state_prec=state_prec,
        gamma_prec=gamma_prec,
        stack_kb=DEFAULT_STACK_KB,
        hal_kb=DEFAULT_HAL_KB,
    )
    return st_kb, pk_kb


def main() -> None:
    parser = argparse.ArgumentParser(description="E2 v3.0 Main Table & E4 v3.0 Bit-Width Stability Matrix.")
    parser.add_argument("--mode", type=str, default="main_table", choices=["main_table", "e4_ablation"])
    parser.add_argument("--tag", type=str, default="exp")
    parser.add_argument("--dataset", type=str, default="cifar100", choices=["cifar100", "cifar10", "synthetic"])
    parser.add_argument("--data-root", type=str, default=str(ROOT / "base-session" / "dataset"))
    parser.add_argument("--backbone", type=str, default="mobilenetv2_tiny", choices=["mobilenetv2_tiny", "tiny_dscnn"])
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--num-tasks", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--protocols", type=str, nargs="+", default=["cil", "si_blurry"])
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = get_device(args.device)
    exp_name = "e2_v3_main_table" if args.mode == "main_table" else "e4_v3_bitwidth_ablation"
    run_dir = create_run_dir(ROOT / "results", exp_name, tag=f"{args.tag}_{args.backbone}")
    print(f"[{exp_name}] Device={device} | Tag={args.tag} | Backbone={args.backbone} | Seeds={args.seeds} | RunDir={run_dir}")

    ckpt = None
    base_classes_set = None
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        e1_cfg = ckpt.get("config", {})
        if e1_cfg.get("dataset") == args.dataset and e1_cfg.get("base_classes", 0) > 0:
            rng = np.random.default_rng(e1_cfg.get("seed", 42))
            ord_arr = np.arange(ckpt.get("num_classes", 100))
            rng.shuffle(ord_arr)
            base_classes_set = set(ord_arr[: int(e1_cfg["base_classes"])].tolist())

    all_rows: List[Dict[str, object]] = []

    if args.mode == "main_table":
        for protocol in args.protocols:
            order = "hard" if protocol == "cil" else "medium"
            for seed in args.seeds:
                set_seed(seed)
                builder = ContinualStreamBuilder(
                    dataset_name=args.dataset,
                    data_root=args.data_root,
                    num_tasks=args.num_tasks,
                    base_classes=0,
                    protocol=protocol,
                    ordering_mode=order,
                    seed=seed,
                    download=False,
                )
                _, splits = builder.build_base_and_incremental_splits()
                wm = float(ckpt.get("config", {}).get("width_mult", 1.0)) if ckpt is not None else 1.0
                backbone = build_backbone(args.backbone, num_classes=builder.num_classes, width_mult=wm)
                _load_ckpt_safe(backbone, ckpt)
                n_params = count_backbone_params(backbone)
                arena_kb = float(getattr(backbone, "estimated_int8_arena_kb", 48.0))

                extractor = QuantizedFeatureExtractor(backbone, weight_bits=8, act_bits=8, l2_normalize=True).to(device)
                tr_f, te_f = extract_all_features(extractor, splits, device)
                D = extractor.feat_dim
                K = builder.num_classes

                # Estimate state / peak SRAM per family
                mem_b0 = estimate_tinyacl_memory(n_params, 8, arena_kb, D, D, K, "none", "o_fscil_prototype", "q7", gamma_precision="q7")
                mem_a0 = estimate_tinyacl_memory(n_params, 8, arena_kb, D, D, K, "none", "full_cholesky", "q15", gamma_precision="q7")
                mem_a2 = estimate_tinyacl_memory(n_params, 8, arena_kb, D, 512, K, "rademacher_seed", "core_acl", "q15", gamma_precision="q7", rank=32)
                st_q15q7, pk_q15q7 = _estimate_welford_sram_kb(n_params, 8, arena_kb, D, K, "q15", "q7")
                st_q15q15, pk_q15q15 = _estimate_welford_sram_kb(n_params, 8, arena_kb, D, K, "q15", "q15")
                st_fp32, pk_fp32 = _estimate_welford_sram_kb(n_params, 8, arena_kb, D, K, "fp32", "fp32")

                specs = [
                    ("Finetune_LowerBound", "N/A", "N/A", lambda: _eval_grad_arm(
                        SequentialFinetuneCL, {"feat_dim": D, "num_classes": K}, tr_f, te_f, base_classes_set, device)),
                    ("Light_EWC", "N/A", "N/A", lambda: _eval_grad_arm(
                        LightEWCCL, {"feat_dim": D, "num_classes": K, "ewc_lambda": 50.0}, tr_f, te_f, base_classes_set, device)),
                    ("Light_LwF", "N/A", "N/A", lambda: _eval_grad_arm(
                        LightLwFCL, {"feat_dim": D, "num_classes": K, "kd_alpha": 1.0}, tr_f, te_f, base_classes_set, device)),
                    ("LifeLearner_Lite_64KB", 64.0, round(arena_kb + 64.0 + DEFAULT_STACK_KB + DEFAULT_HAL_KB, 2), lambda: _eval_grad_arm(
                        CompressedReplayCL, {"feat_dim": D, "num_classes": K, "buffer_kb": 64.0}, tr_f, te_f, base_classes_set, device)),
                    ("TTE_SparseCL_25pct", "N/A", "N/A", lambda: _eval_grad_arm(
                        SparseLastKCL, {"feat_dim": D, "num_classes": K, "active_ratio": 0.25}, tr_f, te_f, base_classes_set, device)),
                    ("O-FSCIL_Proto_INT8", round(mem_b0.persistent_state_sram_bytes / 1024.0, 2), round(mem_b0.peak_sram_kb, 2), lambda: _eval_grad_arm(
                        OFSCILPrototypeCL, {"feat_dim": D, "num_classes": K, "proto_precision": "q7"}, tr_f, te_f, base_classes_set, device)),
                    ("SeedRP512_CORE-ACL_r32", round(mem_a2.persistent_state_sram_bytes / 1024.0, 2), round(mem_a2.peak_sram_kb, 2), lambda: _eval_qrls_arm(
                        tr_f, te_f, D, K, base_classes_set, "rademacher_seed", 512, "core_acl", 32, seed, device)),
                    ("Raw_Ridge_M=D_Q15", round(mem_a0.persistent_state_sram_bytes / 1024.0, 2), round(mem_a0.peak_sram_kb, 2), lambda: _eval_qrls_arm(
                        tr_f, te_f, D, K, base_classes_set, "none", D, "full_cholesky", 32, seed, device)),
                    ("TinyACL_v3_QA-OAS_Q15Q7", st_q15q7, pk_q15q7, lambda: eval_config(
                        tr_f, te_f, K, base_classes_set, "QA-OAS", "within_direct", "lda", "qa_oas", 0.0, 2.0, "q15", "q7", device)),
                    ("TinyACL_v3_QA-OAS_Q15Q15", st_q15q15, pk_q15q15, lambda: eval_config(
                        tr_f, te_f, K, base_classes_set, "QA-OAS15", "within_direct", "lda", "qa_oas", 0.0, 2.0, "q15", "q15", device)),
                    ("TinyACL_v3_QA-Cond_Q15Q7", st_q15q7, pk_q15q7, lambda: eval_config(
                        tr_f, te_f, K, base_classes_set, "QA-Cond", "within_direct", "lda", "qa_cond", 200.0, 2.0, "q15", "q7", device)),
                    ("TinyACL_v3_FP32_Upper", st_fp32, pk_fp32, lambda: eval_config(
                        tr_f, te_f, K, base_classes_set, "FP32", "within_direct", "lda", "qa_oas", 0.0, 0.0, "fp32", "fp32", device)),
                ]

                for method_name, st_kb, pk_kb, fn in specs:
                    res = fn()
                    row = {
                        "tag": args.tag,
                        "protocol": protocol,
                        "seed": seed,
                        "method": method_name,
                        "state_kb": st_kb,
                        "peak_sram_kb": pk_kb,
                        "aia": res["aia"],
                        "last_acc": res["last_acc"],
                        "base50_acc": res["base50_acc"],
                        "novel50_acc": res["novel50_acc"],
                        "forgetting": res["forgetting"],
                        "cond": res["cond"],
                        "chol_fail": res["chol_fail"],
                    }
                    all_rows.append(row)
                    print(
                        f"  [{protocol:9s}|s={seed}] {method_name:26s} | St={str(st_kb):>6s} KB | "
                        f"AIA={row['aia']:6.2f}% | Last={row['last_acc']:6.2f}% | "
                        f"B50={str(row['base50_acc']):>5s} | N50={str(row['novel50_acc']):>5s} | Fgt={row['forgetting']:5.2f}%"
                    )

        summary = _aggregate_rows(all_rows, ("protocol", "method"))
        print(f"\n================ [E2 v3.0 Summary: {args.tag} ({args.backbone})] ================")
        for s in summary:
            print(
                f"  [{s['protocol']:9s}] {s['method']:26s} | St={str(s['state_kb']):>6s} KB | Pk={str(s['peak_sram_kb']):>6s} KB | "
                f"AIA={s['aia_mean']:6.2f}+/-{s['aia_std']:4.2f}% | Last={s['last_acc_mean']:6.2f}+/-{s['last_acc_std']:4.2f}% | "
                f"Fgt={s['forgetting_mean']:5.2f}%"
            )

    else:
        # E4 v3.0: Backbone {32, 8, 4} x State {fp32, q15, q12, q10, q7_global} x {Naive, QA-OAS, QA-Cond}
        for protocol in args.protocols:
            order = "hard" if protocol == "cil" else "medium"
            for seed in args.seeds:
                set_seed(seed)
                builder = ContinualStreamBuilder(
                    dataset_name=args.dataset,
                    data_root=args.data_root,
                    num_tasks=args.num_tasks,
                    base_classes=0,
                    protocol=protocol,
                    ordering_mode=order,
                    seed=seed,
                    download=False,
                )
                _, splits = builder.build_base_and_incremental_splits()
                wm = float(ckpt.get("config", {}).get("width_mult", 1.0)) if ckpt is not None else 1.0
                backbone = build_backbone(args.backbone, num_classes=builder.num_classes, width_mult=wm)
                _load_ckpt_safe(backbone, ckpt)
                n_params = count_backbone_params(backbone)
                arena_kb = float(getattr(backbone, "estimated_int8_arena_kb", 48.0))
                K = builder.num_classes

                for w_bits in [32, 8, 4]:
                    a_bits = 8 if w_bits < 32 else 32
                    extractor = QuantizedFeatureExtractor(backbone, weight_bits=w_bits, act_bits=a_bits, l2_normalize=True).to(device)
                    tr_f, te_f = extract_all_features(extractor, splits, device)
                    D = extractor.feat_dim

                    for sprec in ["fp32", "q15", "q12", "q10", "q7_global"]:
                        gprec = "fp32" if sprec == "fp32" else "q7"
                        st_kb, pk_kb = _estimate_welford_sram_kb(n_params, w_bits, arena_kb, D, K, sprec, gprec)
                        for rule_name, rule, param, cq in [
                            ("Naive_a2e-5", "fixed", 2e-5, 0.0),
                            ("QA-OAS_cq2", "qa_oas", 0.0, 2.0),
                            ("QA-Cond_k200_cq2", "qa_cond", 200.0, 2.0),
                        ]:
                            res = eval_config(
                                tr_f, te_f, K, base_classes_set,
                                f"W{w_bits}_{sprec}_{rule_name}", "within_direct", "lda",
                                rule, param, cq, sprec, gprec, device,
                            )
                            row = {
                                "tag": args.tag,
                                "protocol": protocol,
                                "seed": seed,
                                "w_bits": w_bits,
                                "state_prec": sprec,
                                "rule": rule_name,
                                "state_kb": st_kb,
                                "peak_sram_kb": pk_kb,
                                "aia": res["aia"],
                                "last_acc": res["last_acc"],
                                "base50_acc": res["base50_acc"],
                                "novel50_acc": res["novel50_acc"],
                                "forgetting": res["forgetting"],
                                "cond": res["cond"],
                                "chol_fail": res["chol_fail"],
                            }
                            all_rows.append(row)
                            print(
                                f"  [{protocol:9s}|s={seed}|W{w_bits:2d}|{sprec:9s}] {rule_name:16s} | "
                                f"AIA={row['aia']:6.2f}% | Last={row['last_acc']:6.2f}% | Cond={str(row['cond']):>7s} | Fail={row['chol_fail']}"
                            )

        summary = _aggregate_rows(all_rows, ("protocol", "w_bits", "state_prec", "rule"))

    csv_raw = run_dir / "per_seed.csv"
    with csv_raw.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    csv_sum = run_dir / "summary_mean_std.csv"
    with csv_sum.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    (run_dir / "summary_mean_std.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{exp_name}] Saved outputs to {run_dir}")


if __name__ == "__main__":
    main()
