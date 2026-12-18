"""Round 4 §2.3 Ablation: Wigner-Only (No OAS) & Fine-Grid c_q = 1.5 Across All 10 Tracks.

Closes the two Round 4 methodological ablation questions on the exact 10-track P1 suite
(Vision MV2 50%-Ov. W8/W4 CIL+SiB, Vision DSCNN Zero-Ov. W8/W4 CIL+SiB, Audio KWS Zero-20 W8 CIL+SiB;
3 random class orderings 42/43/44 = 264 task solves per precision):
  1. Wigner-only (`alpha_eff = c_q * alpha_quant`, `alpha_oas = 0`) for `c_q in {1.0, 1.5, 2.0}`:
     Tests whether the Wigner quantization floor alone suffices for stability AND/OR accuracy,
     or whether OAS and Wigner play complementary, non-redundant roles.
  2. Fine-grid `QA-OAS (c_q = 1.5)` alongside `QA-OAS (c_q = 2.0)` (exact cross-check vs P1 SSOT):
     Tests whether `c_q = 1.5` already achieves 0/1,056 initial Cholesky failures across
     {Q15, Q12, Q10, Q7} or whether failures still occur below `c_q = 2.0`.

Outputs:
  - `results_summary/r4_wigner_only_and_cq15_summary.csv`
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_e0c_adaptive_shrinkage import compute_oas_alpha, compute_quant_noise_floor
from run_kws_v3 import extract_tensor_features, load_or_build_kws_dataset, make_kws_task_splits
from run_p1_rectification import (
    _aggregate,
    _build_tensor_splits_multiorder,
    _extract_full_cifar100_features,
    _load_ckpt_strict_backbone,
    _save_csv,
)
from tinyacl.models.backbones import build_backbone
from tinyacl.models.quant_sim import QuantizedFeatureExtractor, quantize_tensor_fixed_point
from tinyacl.utils.metrics import compute_cl_metrics
from tinyacl.utils.seed import get_device


@torch.no_grad()
def eval_welford_r4(
    tr_f,
    te_f,
    num_classes: int,
    rule_name: str,
    use_oas: bool,
    c_q: float,
    state_prec: str,
    gamma_prec: str,
    device: torch.device,
) -> Dict[str, object]:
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
        C = quantize_tensor_fixed_point(C + zf.T @ Y, precision=gamma_prec, block_dim=0)
        counts = counts + Y.sum(dim=0)
        N_total += float(zf.shape[0])

        S_sym = 0.5 * (S_acc + S_acc.T)
        S = S_sym / max(N_total, 1.0)
        seen_c = counts > 0
        mu_cls = torch.zeros_like(C)
        mu_cls[:, seen_c] = C[:, seen_c] / counts[seen_c].unsqueeze(0)

        qfloor = compute_quant_noise_floor(S_sym, N_total, state_prec)
        alpha_oas = compute_oas_alpha(S, N_total) if use_oas else 0.0
        alpha_eff = alpha_oas + float(c_q) * qfloor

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

        unseen = counts <= 0
        for j in range(t + 1):
            xte = te_f[j][0].to(device)
            logits = (xte @ W + bias.unsqueeze(0)).masked_fill(unseen.unsqueeze(0), -1e9)
            preds = logits.argmax(dim=1).cpu()
            acc_mat[t, j] = 100.0 * float((preds == te_f[j][1]).float().mean().item())

    cl = compute_cl_metrics(acc_mat)
    return {
        "rule": rule_name,
        "state_prec": state_prec,
        "aia": round(cl.avg_incremental_acc, 2),
        "last_acc": round(cl.last_avg_acc, 2),
        "forgetting": round(cl.avg_forgetting, 2),
        "init_fail_cnt": init_fails,
        "total_retries": total_retries,
        "num_tasks": T,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=str, default=str(ROOT / "base-session" / "dataset"))
    ap.add_argument("--ckpt-mv2-c100", type=str, default=str(ROOT / "results/e1_pretrain_cifar100/20261214_200847_mobilenetv2_tiny_cifar100/backbone_fp32.pt"))
    ap.add_argument("--ckpt-dscnn-c10", type=str, default=str(ROOT / "results/e1_pretrain_cifar10/20261215_132136_tiny_dscnn_cifar10_b0/backbone_fp32.pt"))
    ap.add_argument("--ckpt-kws", type=str, default=str(ROOT / "results/e2_v3_kws/20261215_150138_speech_commands_v2_tiny_dscnn/kws_tiny_dscnn_b15.pt"))
    ap.add_argument("--out-csv", type=str, default=str(ROOT / "results_summary/r4_wigner_only_and_cq15_summary.csv"))
    args = ap.parse_args()

    device = get_device()
    seeds = [42, 43, 44]
    precs = ["q15", "q12", "q10", "q7_global"]
    rules = [
        ("Wigner_only_cq1.0", False, 1.0),
        ("Wigner_only_cq1.5", False, 1.5),
        ("Wigner_only_cq2.0", False, 2.0),
        ("QA-OAS_cq1.5", True, 1.5),
        ("QA-OAS_cq2.0", True, 2.0),
    ]

    print(f"[R4-Ablation] Device={device} | 10 tracks x 3 seeds = 264 solves/precision")
    raw_rows: List[Dict[str, object]] = []

    vision_jobs = [
        ("vision_mv2_50ov", "mobilenetv2_tiny", Path(args.ckpt_mv2_c100), [8, 4]),
        ("vision_dscnn_zero", "tiny_dscnn", Path(args.ckpt_dscnn_c10), [8, 4]),
    ]
    for scen, bb_name, ckpt_p, wb_list in vision_jobs:
        for wb in wb_list:
            print(f"  Extracting {scen} W{wb}...")
            F_tr, y_tr, F_te, y_te, _, _ = _extract_full_cifar100_features(bb_name, ckpt_p, wb, Path(args.data_root), device)
            for proto in ("cil", "si_blurry"):
                for seed in seeds:
                    tr_f, te_f = _build_tensor_splits_multiorder(F_tr, y_tr, F_te, y_te, 100, 10, proto, seed)
                    for prec in precs:
                        for r_name, use_oas, cq in rules:
                            res = eval_welford_r4(tr_f, te_f, 100, r_name, use_oas, cq, prec, "q7", device)
                            res.update({"scenario": scen, "w_bits": wb, "protocol": proto, "seed": seed})
                            raw_rows.append(res)

    print("  Extracting audio_kws_zero W8...")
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
                for r_name, use_oas, cq in rules:
                    res = eval_welford_r4(tr_f, te_f, K, r_name, use_oas, cq, prec, "q7", device)
                    res.update({"scenario": "audio_kws_zero", "w_bits": 8, "protocol": proto, "seed": seed})
                    raw_rows.append(res)

    summary = _aggregate(raw_rows, ("scenario", "w_bits", "protocol", "state_prec", "rule"))
    _save_csv(summary, Path(args.out_csv))
    print(f"[R4-Ablation] Saved -> {args.out_csv}")

    # Print global 10-track failure counts per rule & precision + W8 CIL accuracy comparison
    print("\n=== Global 10-Track Initial Cholesky Failures (264 solves/prec; 1,056 across Q15/Q12/Q10/Q7) ===")
    for r_name, _, _ in rules:
        by_p = {}
        tot_f, tot_t = 0, 0
        for prec in precs:
            f_s = sum(int(r["init_fail_total"].split("/")[0]) for r in summary if r["rule"] == r_name and r["state_prec"] == prec)
            t_s = sum(int(r["init_fail_total"].split("/")[1]) for r in summary if r["rule"] == r_name and r["state_prec"] == prec)
            by_p[prec] = f"{f_s}/{t_s}"
            tot_f += f_s
            tot_t += t_s
        print(f"  {r_name:18s} | Q15={by_p['q15']:7s} Q12={by_p['q12']:7s} Q10={by_p['q10']:7s} Q7={by_p['q7_global']:7s} | Total={tot_f}/{tot_t}")

    print("\n=== W8 CIL 3-Track Accuracy (Last Acc %) ===")
    for prec in ("q15", "q10", "q7_global"):
        print(f"  [{prec}]")
        for r_name, _, _ in rules:
            parts = []
            for sc in ("vision_mv2_50ov", "vision_dscnn_zero", "audio_kws_zero"):
                row = [r for r in summary if r["scenario"] == sc and r["w_bits"] == 8 and r["protocol"] == "cil" and r["state_prec"] == prec and r["rule"] == r_name][0]
                parts.append(f"{sc.split('_')[1]}={row['last_acc_mean']:.2f}({row['init_fail_total']})")
            print(f"    {r_name:18s}: " + " | ".join(parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
