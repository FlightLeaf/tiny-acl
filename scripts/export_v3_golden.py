"""Export TinyACL v3.0 (Chan/Welford PSD Q15/Q7 + QA-OAS-Cum / Single-Shot) C99 Golden Vectors.

Generates independent golden headers (`d179_q7`, `d192_q7`, `d192_q15`, `d192_q7q7`) so
`test_host_bitexact.c` and STM32F412ZG / STM32H7A3 firmware verify bit-exact numerical agreement
against PyTorch across all covariance bit-widths (`TINYACL_COV_BITS` in {7, 15}), prototype
bit-widths (`TINYACL_PROTO_BITS` in {7, 15}), and cumulative vs single-shot Wigner bounds
(`TINYACL_USE_CUM_WIGNER` in {1, 0}).
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tinyacl.models.quant_sim import quantize_tensor_fixed_point


def _fmt_f32(name: str, arr: np.ndarray) -> str:
    flat = arr.reshape(-1)
    chunks: List[str] = []
    for i in range(0, flat.size, 8):
        chunks.append("    " + ", ".join(f"{float(v):.8e}f" for v in flat[i : i + 8]))
    return f"static const float {name}[{flat.size}] = {{\n" + ",\n".join(chunks) + "\n};\n"


def _fmt_i32(name: str, arr: np.ndarray) -> str:
    flat = arr.reshape(-1)
    chunks: List[str] = []
    for i in range(0, flat.size, 16):
        chunks.append("    " + ", ".join(str(int(v)) for v in flat[i : i + 16]))
    return f"static const int32_t {name}[{flat.size}] = {{\n" + ",\n".join(chunks) + "\n};\n"


def _fmt_u32(name: str, arr: np.ndarray) -> str:
    flat = arr.reshape(-1)
    vals = ", ".join(f"{int(v)}u" for v in flat)
    return f"static const uint32_t {name}[{flat.size}] = {{ {vals} }};\n"


@torch.no_grad()
def run_pytorch_reference_and_export(
    out_path: Path,
    feat_dim: int = 179,
    num_classes: int = 100,
    num_tasks: int = 4,
    samples_per_task: int = 48,
    num_test: int = 32,
    c_q: float = 1.0,
    cov_bits: int = 15,
    proto_bits: int = 7,
    use_cum_wigner: int = 1,
    seed: int = 42,
) -> dict:
    """Run exact Chan/Welford PSD + QA-OAS(-Cum) reference in PyTorch and emit C99 header.

    Uses realistic anisotropic L2-normalized features with BOTH disjoint new classes AND
    reappearing classes across tasks so both single-task and cross-batch Chan merge paths are tested!
    """
    assert cov_bits in (7, 15), f"Unsupported cov_bits={cov_bits}"
    assert proto_bits in (7, 15), f"Unsupported proto_bits={proto_bits}"
    assert use_cum_wigner in (0, 1), f"Unsupported use_cum_wigner={use_cum_wigner}"

    rng = np.random.default_rng(seed)
    proj = rng.normal(0.0, 1.0, size=(feat_dim, feat_dim)).astype(np.float32)
    eigs = np.geomspace(1.0, 0.02, num=feat_dim).astype(np.float32)
    aniso = (proj * eigs[None, :]) / math.sqrt(feat_dim)
    centers = rng.normal(0.0, 1.0, size=(num_classes, feat_dim)).astype(np.float32) @ aniso

    task_feats: List[torch.Tensor] = []
    task_labels: List[torch.Tensor] = []
    seen_list: List[int] = []

    for t in range(num_tasks):
        new_cls = list(range(t * 10, min((t + 1) * 10, num_classes)))
        active_cls = new_cls + (seen_list[:5] if seen_list else [])
        seen_list.extend(new_cls)

        xs, ys = [], []
        for i in range(samples_per_task):
            c = active_cls[i % len(active_cls)]
            z = centers[c] + rng.normal(0.0, 0.25, size=(feat_dim,)).astype(np.float32) @ aniso
            z = z / max(float(np.linalg.norm(z)), 1e-12)
            xs.append(z)
            ys.append(c)
        task_feats.append(torch.from_numpy(np.stack(xs, axis=0)))
        task_labels.append(torch.tensor(ys, dtype=torch.long))

    test_xs = []
    for i in range(num_test):
        c = seen_list[i % len(seen_list)]
        z = centers[c] + rng.normal(0.0, 0.25, size=(feat_dim,)).astype(np.float32) @ aniso
        z = z / max(float(np.linalg.norm(z)), 1e-12)
        test_xs.append(z)
    test_feats = torch.from_numpy(np.stack(test_xs, axis=0))

    # --- Exact PyTorch Reference (mirrors tinyacl_v3.c 1-to-1) ---
    D = feat_dim
    K = num_classes
    cov_prec = "q15" if cov_bits == 15 else "q7_global"
    cov_qmax = 32767.0 if cov_bits == 15 else 127.0
    gamma_prec = "q15" if proto_bits == 15 else "q7"

    A = torch.zeros(D, D, dtype=torch.float32)
    C = torch.zeros(D, K, dtype=torch.float32)
    counts = torch.zeros(K, dtype=torch.float32)
    N_total = 0.0
    sum_delta2 = 0.0

    for zf, yf in zip(task_feats, task_labels):
        Y = torch.zeros(zf.shape[0], K, dtype=torch.float32)
        Y.scatter_(1, yf.unsqueeze(1), 1.0)

        delta_S = torch.zeros(D, D, dtype=torch.float32)
        for c_idx in torch.unique(yf).tolist():
            mask_c = yf == c_idx
            zc = zf[mask_c]
            m_c = float(zc.shape[0])
            mean_batch = zc.mean(dim=0)
            zc_c = zc - mean_batch.unsqueeze(0)
            delta_S = delta_S + zc_c.T @ zc_c
            n_old = float(counts[c_idx].item())
            if n_old > 0.0:
                mu_old = C[:, c_idx] / n_old
                diff = mean_batch - mu_old
                delta_S = delta_S + (n_old * m_c / (n_old + m_c)) * torch.outer(diff, diff)

        A_pre = A + delta_S
        scale_t = float(A_pre.abs().max().clamp(min=1e-12).item()) / cov_qmax
        sum_delta2 += scale_t * scale_t
        A = quantize_tensor_fixed_point(A_pre, precision=cov_prec)
        C = quantize_tensor_fixed_point(C + zf.T @ Y, precision=gamma_prec, block_dim=0)
        counts = counts + Y.sum(dim=0)
        N_total += float(zf.shape[0])

    A_sym = 0.5 * (A + A.T)
    S = A_sym / N_total
    tr_s = float(torch.trace(S).clamp(min=1e-12).item())
    tr_s2 = float((S * S).sum().clamp(min=1e-12).item())
    p = float(D)
    num = (1.0 - 2.0 / p) * tr_s2 + tr_s * tr_s
    den = (max(N_total, 2.0) + 1.0 - 2.0 / p) * max(tr_s2 - (tr_s * tr_s) / p, 1e-12)
    rho = min(max(num / den, 0.0), 0.999)
    alpha_oas = (rho / (1.0 - rho)) * (tr_s / p)

    if use_cum_wigner == 1:
        alpha_quant = c_q * math.sqrt(p / 3.0) * (math.sqrt(sum_delta2) / N_total)
    else:
        scale_S = float(A_sym.abs().max().clamp(min=1e-12).item()) / cov_qmax
        alpha_quant = c_q * math.sqrt(p / 3.0) * (scale_S / N_total)
    alpha_eff = alpha_oas + alpha_quant

    reg_mat = S + alpha_eff * torch.eye(D, dtype=torch.float32)
    L = torch.linalg.cholesky(reg_mat)

    seen_c = counts > 0
    mu_cls = torch.zeros_like(C)
    mu_cls[:, seen_c] = C[:, seen_c] / counts[seen_c].unsqueeze(0)
    W = torch.cholesky_solve(mu_cls, L)
    bias = -0.5 * (mu_cls * W).sum(dim=0)

    logits = test_feats @ W + bias.unsqueeze(0)
    logits = logits.masked_fill((~seen_c).unsqueeze(0), -1.0e9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_tr_f = torch.cat(task_feats, dim=0).numpy().astype(np.float32)
    all_tr_y = torch.cat(task_labels, dim=0).numpy().astype(np.int32)
    task_sizes = np.array([int(x.shape[0]) for x in task_feats], dtype=np.uint32)
    w_cols = W.T.contiguous().numpy().astype(np.float32)

    header_lines = [
        "/* Auto-generated by scripts/export_v3_golden.py for Host Gate G4 & STM32 verification. */",
        "#ifndef TINYACL_V3_GOLDEN_H",
        "#define TINYACL_V3_GOLDEN_H",
        "",
        "#include <stdint.h>",
        "",
        f"#define TINYACL_GOLDEN_D          ({D}u)",
        f"#define TINYACL_GOLDEN_K          ({K}u)",
        f"#define TINYACL_GOLDEN_COV_BITS   ({cov_bits}u)",
        f"#define TINYACL_GOLDEN_PROTO_BITS ({proto_bits}u)",
        f"#define TINYACL_GOLDEN_USE_CUM    ({use_cum_wigner}u)",
        f"#define TINYACL_GOLDEN_CQ         ({c_q:.6e}f)",
        f"#define TINYACL_GOLDEN_NUM_TASKS  ({num_tasks}u)",
        f"#define TINYACL_GOLDEN_NUM_TEST   ({num_test}u)",
        f"#define TINYACL_GOLDEN_ALPHA_EFF  ({alpha_eff:.8e}f)",
        "",
        _fmt_u32("TINYACL_GOLDEN_TASK_SIZES", task_sizes),
        _fmt_f32("TINYACL_GOLDEN_TRAIN_FEATS", all_tr_f),
        _fmt_i32("TINYACL_GOLDEN_TRAIN_LABELS", all_tr_y),
        _fmt_f32("TINYACL_GOLDEN_TEST_FEATS", test_feats.numpy().astype(np.float32)),
        _fmt_f32("TINYACL_GOLDEN_W_COLS", w_cols),
        _fmt_f32("TINYACL_GOLDEN_BIAS", bias.numpy().astype(np.float32)),
        _fmt_f32("TINYACL_GOLDEN_TEST_LOGITS", logits.numpy().astype(np.float32)),
        "#endif /* TINYACL_V3_GOLDEN_H */",
        "",
    ]
    out_path.write_text("\n".join(header_lines), encoding="utf-8")
    return {
        "out_path": str(out_path),
        "D": D,
        "K": K,
        "cov_bits": cov_bits,
        "proto_bits": proto_bits,
        "use_cum_wigner": use_cum_wigner,
        "c_q": c_q,
        "alpha_oas": alpha_oas,
        "alpha_quant": alpha_quant,
        "alpha_eff": alpha_eff,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export TinyACL v3.0 C99 golden vectors.")
    parser.add_argument("--out", type=str, default=str(ROOT / "firmware" / "tinyacl_mcu" / "tinyacl_v3_golden.h"))
    parser.add_argument("--feat-dim", type=int, default=179)
    parser.add_argument("--num-classes", type=int, default=100)
    parser.add_argument("--num-tasks", type=int, default=4)
    parser.add_argument("--samples-per-task", type=int, default=48)
    parser.add_argument("--num-test", type=int, default=32)
    parser.add_argument("--cq", type=float, default=1.0)
    parser.add_argument("--cov-bits", type=int, default=15, choices=[7, 15])
    parser.add_argument("--proto-bits", type=int, default=7, choices=[7, 15])
    parser.add_argument("--use-cum", type=int, default=1, choices=[0, 1])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    info = run_pytorch_reference_and_export(
        out_path=Path(args.out),
        feat_dim=args.feat_dim,
        num_classes=args.num_classes,
        num_tasks=args.num_tasks,
        samples_per_task=args.samples_per_task,
        num_test=args.num_test,
        c_q=args.cq,
        cov_bits=args.cov_bits,
        proto_bits=args.proto_bits,
        use_cum_wigner=args.use_cum,
        seed=args.seed,
    )
    print("[export_v3_golden] Exported:", info)


if __name__ == "__main__":
    main()
