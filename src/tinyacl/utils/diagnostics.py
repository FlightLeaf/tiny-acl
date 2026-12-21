"""FP64 matrix/classifier diagnostics, milestone tracking, and CSV/NPZ I/O (Track B).

Shared contract notes (CONTRACT.md §4 & §5):
- All norms, eigenvalues, condition numbers, effective ranks, and Cholesky checks
  promote inputs to `.double()` (FP64) BEFORE any numerical computation.
- `diagnose_r_matrix` computes `cond_2` (and `erank`) directly from
  `eigvals.abs().sort(descending=True)` of `R_sym` (no redundant `svdvals(R_sym)` call);
  returns `float("inf")` when the smallest |eigval| is 0.
- `MilestoneTracker` ignores NaN `denom_min` values (used by mode="info_matrix") for
  both collapse triggering (`denom_min <= 0`) and `min_denom` aggregation.
- Accuracy and delta_pi are in percentage points [0.0, 100.0].
- Unreached milestones are recorded as -1 (right-censored).
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

CSV_COLUMNS: Tuple[str, ...] = (
    "run_id",
    "seed",
    "d_proj",
    "gamma",
    "stream_type",
    "stream_param",
    "batch_size",
    "precision_tier",
    "mode",
    "symmetrize",
    "final_acc",
    "delta_pi",
    "max_cond2",
    "min_lam",
    "max_sym_err",
    "min_denom",
    "t_asym",
    "t_npsd",
    "t_acc_drop",
    "t_collapse",
    "finite_ok",
)


@torch.no_grad()
def fast_step_metrics(R: torch.Tensor, compute_sym_err: bool = True) -> Tuple[bool, float, float]:
    """Cheap per-step check in FP64: returns (is_finite, sym_err, min_diag).

    When `compute_sym_err=False`, skips the Frobenius symmetry norm computation and
    returns `float("nan")` for `sym_err` (MilestoneTracker ignores NaN sym_err).
    """
    R64 = R.double()
    is_finite = bool(torch.isfinite(R64).all().item())
    if not is_finite:
        return False, float("nan"), float("nan")

    min_diag = float(R64.diagonal().min().item())
    if not compute_sym_err:
        return True, float("nan"), min_diag

    denom = float(torch.linalg.matrix_norm(R64, ord="fro").item())
    if denom == 0.0:
        sym_err = 0.0
    else:
        sym_err = float(torch.linalg.matrix_norm(R64 - R64.T, ord="fro").item()) / denom
    return True, sym_err, min_diag


@torch.no_grad()
def diagnose_r_matrix(
    R: torch.Tensor,
    R_oracle_fp64: torch.Tensor,
    W: torch.Tensor,
    W_oracle_fp64: torch.Tensor,
    denom_min_window: float,
    woodbury_cond2_window: float = 1.0,
) -> Dict[str, float | int | bool]:
    """Run full FP64 spectral, symmetry, Cholesky, and oracle-error diagnostics.

    Uses `eigvalsh(R_sym)` directly for `cond_2` and `erank` (since R_sym is real
    symmetric, singular values equal |eigvals|), avoiding a redundant SVD call.
    """
    R64 = R.double()
    Ro64 = R_oracle_fp64.double()
    W64 = W.double()
    Wo64 = W_oracle_fp64.double()

    is_finite = bool(torch.isfinite(R64).all().item() and torch.isfinite(W64).all().item())
    if not is_finite:
        return {
            "finite": False,
            "sym_err": float("nan"),
            "min_diag": float("nan"),
            "lam_min": float("nan"),
            "lam_max": float("nan"),
            "n_neg_eig": int(R64.shape[0]),
            "cond_2": float("inf"),
            "erank": 0.0,
            "chol_ok": 0,
            "denom_min": float(denom_min_window),
            "woodbury_cond2": float(woodbury_cond2_window),
            "rel_err_R": float("nan"),
            "rel_err_W": float("nan"),
        }

    norm_R = float(torch.linalg.matrix_norm(R64, ord="fro").item())
    sym_err = (
        0.0
        if norm_R == 0.0
        else float(torch.linalg.matrix_norm(R64 - R64.T, ord="fro").item()) / norm_R
    )
    min_diag = float(R64.diagonal().min().item())

    R_sym = 0.5 * (R64 + R64.T)
    eigvals = torch.linalg.eigvalsh(R_sym)
    lam_min = float(eigvals.min().item())
    lam_max = float(eigvals.max().item())
    n_neg_eig = int((eigvals < 0.0).sum().item())

    # Derive cond_2 and effective rank directly from |eigvals| of R_sym (no redundant svdvals)
    abs_eigs = eigvals.abs().sort(descending=True).values
    s_max = float(abs_eigs[0].item())
    s_min = float(abs_eigs[-1].item())
    cond_2 = (s_max / s_min) if s_min > 0.0 else float("inf")

    s_sum = float(abs_eigs.sum().item())
    if s_sum <= 0.0 or not math.isfinite(s_sum):
        erank = 0.0
    else:
        p = abs_eigs / s_sum
        p_pos = p[p > 0.0]
        entropy = float(-(p_pos * torch.log(p_pos)).sum().item())
        erank = math.exp(entropy)

    _, info = torch.linalg.cholesky_ex(R_sym)
    chol_ok = int(int(info.item()) == 0)

    norm_Ro = float(torch.linalg.matrix_norm(Ro64, ord="fro").item())
    rel_err_R = (
        float(torch.linalg.matrix_norm(R64 - Ro64, ord="fro").item()) / max(norm_Ro, 1e-30)
    )
    norm_Wo = float(torch.linalg.matrix_norm(Wo64, ord="fro").item())
    rel_err_W = (
        float(torch.linalg.matrix_norm(W64 - Wo64, ord="fro").item()) / max(norm_Wo, 1e-30)
    )

    return {
        "finite": True,
        "sym_err": sym_err,
        "min_diag": min_diag,
        "lam_min": lam_min,
        "lam_max": lam_max,
        "n_neg_eig": n_neg_eig,
        "cond_2": cond_2,
        "erank": erank,
        "chol_ok": chol_ok,
        "denom_min": float(denom_min_window),
        "woodbury_cond2": float(woodbury_cond2_window),
        "rel_err_R": rel_err_R,
        "rel_err_W": rel_err_W,
    }


@torch.no_grad()
def evaluate_classifier_metrics(
    W: torch.Tensor,
    W_oracle_fp64: torch.Tensor,
    H_test_fp64: torch.Tensor,
    y_test: torch.Tensor,
    num_classes: int,
    best_per_class_acc: np.ndarray,
    recent_classes: Optional[Sequence[int]] = None,
) -> Dict[str, float]:
    """Evaluate classifier metrics strictly in FP64 (percentage scale [0.0, 100.0])."""
    W64 = W.double()
    Wo64 = W_oracle_fp64.double()
    H64 = H_test_fp64.double()
    y_t = y_test.to(device=H64.device, dtype=torch.long)

    logits_o = H64 @ Wo64
    preds_o = logits_o.argmax(dim=1)
    acc_oracle = float((preds_o == y_t).double().mean().item() * 100.0)

    if not bool(torch.isfinite(W64).all().item()):
        return {
            "acc": 0.0,
            "acc_oracle": acc_oracle,
            "delta_pi": acc_oracle,
            "worst_class_acc": 0.0,
            "logits_cos": float("nan"),
            "forgetting_fm": float(np.mean(best_per_class_acc)) if len(best_per_class_acc) > 0 else 0.0,
            "norm_ratio": float("nan"),
        }

    logits = H64 @ W64
    preds = logits.argmax(dim=1)
    acc = float((preds == y_t).double().mean().item() * 100.0)
    delta_pi = abs(acc - acc_oracle)

    per_class_accs = np.zeros(num_classes, dtype=np.float64)
    present_mask = np.zeros(num_classes, dtype=bool)
    for c in range(num_classes):
        mask = y_t == c
        if bool(mask.any().item()):
            present_mask[c] = True
            c_acc = float((preds[mask] == y_t[mask]).double().mean().item() * 100.0)
            per_class_accs[c] = c_acc
            if c_acc > best_per_class_acc[c]:
                best_per_class_acc[c] = c_acc

    worst_class_acc = float(per_class_accs[present_mask].min()) if present_mask.any() else 0.0

    # Cosine similarity between flattened/row-wise logits
    dot = (logits * logits_o).sum(dim=1)
    denom = logits.norm(dim=1) * logits_o.norm(dim=1)
    valid = denom > 0.0
    logits_cos = float((dot[valid] / denom[valid]).mean().item()) if bool(valid.any().item()) else 0.0

    # Forgetting on non-recent classes (or all present classes if recent_classes is None)
    recent_set = set(int(c) for c in recent_classes) if recent_classes is not None else set()
    eval_classes = [c for c in range(num_classes) if present_mask[c] and c not in recent_set]
    if not eval_classes:
        eval_classes = [c for c in range(num_classes) if present_mask[c]]
    forgetting_fm = (
        float(np.mean([max(0.0, float(best_per_class_acc[c]) - float(per_class_accs[c])) for c in eval_classes]))
        if eval_classes
        else 0.0
    )

    norm_W = float(torch.linalg.matrix_norm(W64, ord="fro").item())
    norm_Wo = float(torch.linalg.matrix_norm(Wo64, ord="fro").item())
    norm_ratio = norm_W / max(norm_Wo, 1e-30)

    return {
        "acc": acc,
        "acc_oracle": acc_oracle,
        "delta_pi": delta_pi,
        "worst_class_acc": worst_class_acc,
        "logits_cos": logits_cos,
        "forgetting_fm": forgetting_fm,
        "norm_ratio": norm_ratio,
    }


class MilestoneTracker:
    """Tracks worst-case summary stats and 4 first-crossing failure sample steps.

    Thresholds:
      - t_asym:     sym_err > 1e-3
      - t_npsd:     lam_min <= 0 or chol_ok == 0 or min_diag <= 0
      - t_acc_drop: delta_pi > 3.0 (percentage points)
      - t_collapse: acc < 15.0 or not finite or (isfinite(denom_min) and denom_min <= 0)
    Unreached milestones stay -1 (right-censored).
    """

    def __init__(self) -> None:
        self.t_asym: int = -1
        self.t_npsd: int = -1
        self.t_acc_drop: int = -1
        self.t_collapse: int = -1

        self.finite_ok: int = 1
        self.max_cond2: float = 0.0
        self.min_lam: float = float("inf")
        self.max_sym_err: float = 0.0
        self.min_denom: float = float("inf")
        self.final_acc: float = 0.0
        self.final_delta_pi: float = 0.0

    def update_step(
        self,
        sample_t: int,
        is_finite: bool,
        sym_err: float,
        min_diag: float,
        denom_min: float,
    ) -> None:
        t = int(sample_t)
        if not is_finite:
            self.finite_ok = 0
            if self.t_collapse == -1:
                self.t_collapse = t
            if self.t_npsd == -1:
                self.t_npsd = t

        if math.isfinite(sym_err):
            if sym_err > self.max_sym_err:
                self.max_sym_err = sym_err
            if self.t_asym == -1 and sym_err > 1e-3:
                self.t_asym = t

        if math.isfinite(min_diag) and min_diag <= 0.0 and self.t_npsd == -1:
            self.t_npsd = t

        # Strictly skip NaN denom_min (used by mode="info_matrix") to avoid false collapse or NaN poisoning
        if math.isfinite(denom_min):
            if denom_min < self.min_denom:
                self.min_denom = denom_min
            if denom_min <= 0.0 and self.t_collapse == -1:
                self.t_collapse = t

    def update_checkpoint(
        self,
        sample_t: int,
        mat_diag: Dict[str, float | int | bool],
        cls_diag: Dict[str, float],
    ) -> None:
        t = int(sample_t)
        is_finite = bool(mat_diag.get("finite", False))
        sym_err = float(mat_diag.get("sym_err", float("nan")))
        min_diag = float(mat_diag.get("min_diag", float("nan")))
        lam_min = float(mat_diag.get("lam_min", float("nan")))
        chol_ok = int(mat_diag.get("chol_ok", 0))
        cond_2 = float(mat_diag.get("cond_2", float("inf")))
        denom_min = float(mat_diag.get("denom_min", float("nan")))

        acc = float(cls_diag.get("acc", 0.0))
        delta_pi = float(cls_diag.get("delta_pi", 0.0))

        self.update_step(t, is_finite=is_finite, sym_err=sym_err, min_diag=min_diag, denom_min=denom_min)

        if math.isfinite(lam_min) and lam_min < self.min_lam:
            self.min_lam = lam_min
        if math.isnan(cond_2) or cond_2 > self.max_cond2:
            self.max_cond2 = float("inf") if math.isnan(cond_2) else cond_2

        if self.t_npsd == -1 and ((math.isfinite(lam_min) and lam_min <= 0.0) or chol_ok == 0 or (math.isfinite(min_diag) and min_diag <= 0.0)):
            self.t_npsd = t
        if self.t_acc_drop == -1 and delta_pi > 3.0:
            self.t_acc_drop = t
        if self.t_collapse == -1 and (acc < 15.0 or not is_finite or (math.isfinite(denom_min) and denom_min <= 0.0)):
            self.t_collapse = t

        self.final_acc = acc
        self.final_delta_pi = delta_pi

    def to_summary_dict(self, meta: Dict[str, object]) -> Dict[str, object]:
        min_lam_out = self.min_lam if math.isfinite(self.min_lam) else float("nan")
        min_denom_out = self.min_denom if math.isfinite(self.min_denom) else float("nan")
        row: Dict[str, object] = {
            **meta,
            "final_acc": round(float(self.final_acc), 6),
            "delta_pi": round(float(self.final_delta_pi), 6),
            "max_cond2": float(self.max_cond2),
            "min_lam": float(min_lam_out),
            "max_sym_err": float(self.max_sym_err),
            "min_denom": float(min_denom_out),
            "t_asym": int(self.t_asym),
            "t_npsd": int(self.t_npsd),
            "t_acc_drop": int(self.t_acc_drop),
            "t_collapse": int(self.t_collapse),
            "finite_ok": int(self.finite_ok),
        }
        return validate_csv_row(row)


def validate_csv_row(row: Dict[str, object]) -> Dict[str, object]:
    """Verify row keys match CSV_COLUMNS exactly (no missing or extra columns)."""
    keys = set(row.keys())
    expected = set(CSV_COLUMNS)
    if keys != expected:
        missing = sorted(expected - keys)
        extra = sorted(keys - expected)
        raise ValueError(f"CSV schema mismatch: missing={missing}, extra={extra}")
    return {col: row[col] for col in CSV_COLUMNS}


def append_csv_row(path: str | Path, row: Dict[str, object]) -> None:
    """Validate and append a single row to results_grid.csv (writing header if new)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ordered = validate_csv_row(row)
    write_header = not p.exists() or p.stat().st_size == 0
    with p.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(CSV_COLUMNS))
        if write_header:
            writer.writeheader()
        writer.writerow(ordered)


def save_trajectory_npz(path: str | Path, records: List[Dict[str, object]]) -> None:
    """Persist checkpoint diagnostic trajectory records as a compressed .npz file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        np.savez_compressed(p)
        return
    keys = list(records[0].keys())
    arrays: Dict[str, np.ndarray] = {}
    for k in keys:
        vals = [r[k] for r in records]
        arrays[k] = np.asarray(vals, dtype=np.float64)
    np.savez_compressed(p, **arrays)


def load_trajectory_npz(path: str | Path) -> Dict[str, np.ndarray]:
    """Load a compressed trajectory .npz file into a plain dict of NumPy arrays."""
    with np.load(Path(path), allow_pickle=False) as data:
        return {k: data[k].copy() for k in data.files}
