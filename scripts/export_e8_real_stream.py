"""Export Real-Feature 10-Task CIFAR-100 E8-Full Stream for On-Board STM32 Verification (R-P2-4).

Extracts real frozen INT8 features from the trained MobileNetV2-Tiny (D=179, C100 B50)
checkpoint across ALL 100 CIFAR-100 classes (10 sequential CIL tasks x 10 classes/task),
quantizes each L2-normalized feature to compact symmetric INT8 + per-sample FP32 scale
(~539 KB total Flash .rodata -> fits inside STM32H7A3 Bank 1 while leaving Bank 2 100%
free for real Dual-Sector A/B Ping-Pong Flash commits), runs the exact TinyACL v3.0
(Q15/Q7 + QA-OAS c_q=2.0) reference in PyTorch, and writes:
  - `tinyacl_e8_real_data.h` (extern declarations + PyTorch golden Acc_t / AIA / Last Acc)
  - `tinyacl_e8_real_data.c` (const Flash .rodata arrays)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_p1_rectification import _extract_full_cifar100_features
from tinyacl.models.quant_sim import quantize_tensor_fixed_point
from tinyacl.utils.seed import get_device


def _fmt_i8_array(name: str, arr: np.ndarray) -> str:
    flat = arr.reshape(-1)
    lines: List[str] = [f"const int8_t {name}[{flat.size}] = {{"]
    step = 24
    for i in range(0, flat.size, step):
        lines.append("    " + ",".join(str(int(v)) for v in flat[i : i + step]) + ",")
    lines.append("};\n")
    return "\n".join(lines)


def _fmt_u8_array(name: str, arr: np.ndarray) -> str:
    flat = arr.reshape(-1)
    lines: List[str] = [f"const uint8_t {name}[{flat.size}] = {{"]
    step = 24
    for i in range(0, flat.size, step):
        lines.append("    " + ",".join(str(int(v)) for v in flat[i : i + step]) + ",")
    lines.append("};\n")
    return "\n".join(lines)


def _fmt_f32_array(name: str, arr: np.ndarray) -> str:
    flat = arr.reshape(-1)
    lines: List[str] = [f"const float {name}[{flat.size}] = {{"]
    step = 8
    for i in range(0, flat.size, step):
        lines.append("    " + ",".join(f"{float(v):.8e}f" for v in flat[i : i + step]) + ",")
    lines.append("};\n")
    return "\n".join(lines)


def _quantize_features_sym_i8(feats: torch.Tensor) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    """Symmetric per-sample INT8 quantization matching `z_i = (float)q_i * scale` in C99."""
    max_abs = feats.abs().amax(dim=1).clamp(min=1e-12)
    scales = (max_abs / 127.0).to(torch.float32)
    q = torch.clamp(torch.round(feats / scales.unsqueeze(1)), -127.0, 127.0)
    deq = q * scales.unsqueeze(1)
    return q.to(torch.int8).numpy(), scales.numpy().astype(np.float32), deq


@torch.no_grad()
def export_e8_real_cifar100(
    ckpt_path: Path,
    data_root: Path,
    out_h: Path,
    out_c: Path,
    backbone_name: str = "mobilenetv2_tiny",
    train_per_class: int = 20,
    test_per_class: int = 10,
    num_tasks: int = 10,
    c_q: float = 2.0,
    proto_bits: int = 7,
    seed: int = 42,
) -> dict:
    device = get_device()
    F_tr, y_tr, F_te, y_te, _ckpt, D = _extract_full_cifar100_features(
        backbone_name=backbone_name,
        ckpt_path=ckpt_path,
        w_bits=8,
        data_root=data_root,
        device=device,
    )
    K = 100
    assert K % num_tasks == 0
    cls_per_task = K // num_tasks

    rng = np.random.default_rng(seed)
    cls_order = np.arange(K)
    rng.shuffle(cls_order)

    y_tr_np = y_tr.numpy()
    y_te_np = y_te.numpy()

    tr_feats_list, tr_labels_list = [], []
    te_feats_list, te_labels_list = [], []

    for t in range(num_tasks):
        t_classes = cls_order[t * cls_per_task : (t + 1) * cls_per_task]
        for c in t_classes:
            tr_idx = np.where(y_tr_np == c)[0]
            te_idx = np.where(y_te_np == c)[0]
            sel_tr = rng.choice(tr_idx, size=min(train_per_class, len(tr_idx)), replace=False)
            sel_te = rng.choice(te_idx, size=min(test_per_class, len(te_idx)), replace=False)
            tr_feats_list.append(F_tr[sel_tr])
            tr_labels_list.append(torch.full((len(sel_tr),), int(c), dtype=torch.long))
            te_feats_list.append(F_te[sel_te])
            te_labels_list.append(torch.full((len(sel_te),), int(c), dtype=torch.long))

    tr_feats_all = torch.cat(tr_feats_list, dim=0)
    tr_labels_all = torch.cat(tr_labels_list, dim=0)
    te_feats_all = torch.cat(te_feats_list, dim=0)
    te_labels_all = torch.cat(te_labels_list, dim=0)

    tr_i8, tr_scales, tr_deq = _quantize_features_sym_i8(tr_feats_all)
    te_i8, te_scales, te_deq = _quantize_features_sym_i8(te_feats_all)

    tr_per_task = cls_per_task * train_per_class
    te_per_task = cls_per_task * test_per_class

    # --- Run Exact TinyACL v3.0 Reference (mirrors tinyacl_v3.c 1-to-1) ---
    A = torch.zeros(D, D, dtype=torch.float32)
    C = torch.zeros(D, K, dtype=torch.float32)
    counts = torch.zeros(K, dtype=torch.float32)
    N_total = 0.0
    gamma_prec = "q15" if proto_bits == 15 else "q7"

    pt_task_acc: List[float] = []
    pt_task_alpha: List[float] = []

    for t in range(num_tasks):
        s_tr = t * tr_per_task
        e_tr = (t + 1) * tr_per_task
        zf = tr_deq[s_tr:e_tr]
        yf = tr_labels_all[s_tr:e_tr]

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

        A = quantize_tensor_fixed_point(A + delta_S, precision="q15")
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

        scale_S = float(A_sym.abs().max().clamp(min=1e-12).item()) / 32767.0
        alpha_quant = c_q * math.sqrt(p / 3.0) * (scale_S / N_total)
        alpha_eff = alpha_oas + alpha_quant

        reg_mat = S + alpha_eff * torch.eye(D, dtype=torch.float32)
        L = torch.linalg.cholesky(reg_mat)

        seen_c = counts > 0
        mu_cls = torch.zeros_like(C)
        mu_cls[:, seen_c] = C[:, seen_c] / counts[seen_c].unsqueeze(0)
        W = torch.cholesky_solve(mu_cls, L)
        bias = -0.5 * (mu_cls * W).sum(dim=0)

        # Evaluate on ALL seen test samples up through Task t
        e_te = (t + 1) * te_per_task
        te_z = te_deq[:e_te]
        te_y = te_labels_all[:e_te]
        logits = te_z @ W + bias.unsqueeze(0)
        logits = logits.masked_fill((~seen_c).unsqueeze(0), -1.0e9)
        preds = logits.argmax(dim=1)
        acc = float((preds == te_y).float().mean().item()) * 100.0
        pt_task_acc.append(acc)
        pt_task_alpha.append(alpha_eff)

    aia = float(np.mean(pt_task_acc))
    last_acc = float(pt_task_acc[-1])
    rodata_bytes = (
        tr_i8.nbytes + tr_scales.nbytes + tr_labels_all.numel()
        + te_i8.nbytes + te_scales.nbytes + te_labels_all.numel()
    )

    out_h.parent.mkdir(parents=True, exist_ok=True)
    out_c.parent.mkdir(parents=True, exist_ok=True)

    h_text = f"""/* Auto-generated by scripts/export_e8_real_stream.py (R-P2-4).
 * Real frozen INT8 MobileNetV2-Tiny features on 10-task CIFAR-100 (100 classes).
 * Total Flash .rodata = {rodata_bytes} B ({rodata_bytes / 1024.0:.1f} KB).
 */
#ifndef TINYACL_E8_REAL_DATA_H
#define TINYACL_E8_REAL_DATA_H

#include <stdint.h>

#define TINYACL_E8_D               ({D}u)
#define TINYACL_E8_K               ({K}u)
#define TINYACL_E8_NUM_TASKS       ({num_tasks}u)
#define TINYACL_E8_TRAIN_PER_TASK  ({tr_per_task}u)
#define TINYACL_E8_TEST_PER_TASK   ({te_per_task}u)
#define TINYACL_E8_NUM_TRAIN       ({int(tr_labels_all.numel())}u)
#define TINYACL_E8_NUM_TEST        ({int(te_labels_all.numel())}u)
#define TINYACL_E8_CQ              ({c_q:.6e}f)
#define TINYACL_E8_PT_AIA          ({aia:.6f}f)
#define TINYACL_E8_PT_LAST_ACC     ({last_acc:.6f}f)

extern const int8_t  TINYACL_E8_TRAIN_FEATS_I8[{tr_i8.size}];
extern const float   TINYACL_E8_TRAIN_SCALES[{tr_scales.size}];
extern const uint8_t TINYACL_E8_TRAIN_LABELS[{int(tr_labels_all.numel())}];

extern const int8_t  TINYACL_E8_TEST_FEATS_I8[{te_i8.size}];
extern const float   TINYACL_E8_TEST_SCALES[{te_scales.size}];
extern const uint8_t TINYACL_E8_TEST_LABELS[{int(te_labels_all.numel())}];

extern const float   TINYACL_E8_PT_TASK_ACC[{num_tasks}];
extern const float   TINYACL_E8_PT_TASK_ALPHA[{num_tasks}];

#endif /* TINYACL_E8_REAL_DATA_H */
"""
    out_h.write_text(h_text, encoding="utf-8")

    c_parts = [
        "/* Auto-generated real CIFAR-100 INT8 feature stream for on-board E8-Full (R-P2-4). */",
        '#include "tinyacl_e8_real_data.h"\n',
        _fmt_i8_array("TINYACL_E8_TRAIN_FEATS_I8", tr_i8),
        _fmt_f32_array("TINYACL_E8_TRAIN_SCALES", tr_scales),
        _fmt_u8_array("TINYACL_E8_TRAIN_LABELS", tr_labels_all.numpy().astype(np.uint8)),
        _fmt_i8_array("TINYACL_E8_TEST_FEATS_I8", te_i8),
        _fmt_f32_array("TINYACL_E8_TEST_SCALES", te_scales),
        _fmt_u8_array("TINYACL_E8_TEST_LABELS", te_labels_all.numpy().astype(np.uint8)),
        _fmt_f32_array("TINYACL_E8_PT_TASK_ACC", np.array(pt_task_acc, dtype=np.float32)),
        _fmt_f32_array("TINYACL_E8_PT_TASK_ALPHA", np.array(pt_task_alpha, dtype=np.float32)),
    ]
    out_c.write_text("\n".join(c_parts), encoding="utf-8")

    summary = {
        "backbone": backbone_name,
        "D": D,
        "K": K,
        "num_tasks": num_tasks,
        "num_train": int(tr_labels_all.numel()),
        "num_test": int(te_labels_all.numel()),
        "rodata_bytes": rodata_bytes,
        "rodata_kb": round(rodata_bytes / 1024.0, 2),
        "pt_task_acc": [round(x, 2) for x in pt_task_acc],
        "pt_aia": round(aia, 4),
        "pt_last_acc": round(last_acc, 4),
        "out_h": str(out_h),
        "out_c": str(out_c),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Export real-feature 10-task CIFAR-100 E8-Full stream.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(
            ROOT
            / "results"
            / "e1_pretrain_cifar100"
            / "20261214_200847_mobilenetv2_tiny_cifar100"
            / "backbone_fp32.pt"
        ),
    )
    parser.add_argument("--data-root", type=str, default=str(ROOT / "base-session" / "dataset"))
    parser.add_argument("--out-h", type=str, default=str(ROOT / "firmware" / "tinyacl_mcu" / "tinyacl_e8_real_data.h"))
    parser.add_argument("--out-c", type=str, default=str(ROOT / "firmware" / "tinyacl_mcu" / "tinyacl_e8_real_data.c"))
    parser.add_argument("--train-per-class", type=int, default=20)
    parser.add_argument("--test-per-class", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    info = export_e8_real_cifar100(
        ckpt_path=Path(args.checkpoint),
        data_root=Path(args.data_root),
        out_h=Path(args.out_h),
        out_c=Path(args.out_c),
        train_per_class=args.train_per_class,
        test_per_class=args.test_per_class,
        seed=args.seed,
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
