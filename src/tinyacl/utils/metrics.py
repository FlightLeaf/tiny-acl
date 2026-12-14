"""Continual learning evaluation metrics (AIA, Last Acc, Plasticity, Forgetting, BWT)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np


@dataclass
class CLMetrics:
    """Summary metrics computed from the lower-triangular task accuracy matrix R[t, j]."""

    task_acc_matrix: np.ndarray  # shape (T, T), R[t, j] = acc on task j after training task t
    avg_incremental_acc: float   # AIA: mean over t of mean_{j<=t} R[t, j]
    last_avg_acc: float          # mean_{j<T} R[T-1, j]
    avg_new_task_plasticity: float  # mean_{t<T} R[t, t] (new-class plasticity!)
    avg_forgetting: float        # mean_{j<T-1} max_{t in [j, T-2]} (R[t, j] - R[T-1, j])
    backward_transfer: float     # BWT: mean_{j<T-1} (R[T-1, j] - R[j, j])

    def to_dict(self) -> Dict[str, object]:
        return {
            "avg_incremental_acc": round(float(self.avg_incremental_acc), 4),
            "last_avg_acc": round(float(self.last_avg_acc), 4),
            "avg_new_task_plasticity": round(float(self.avg_new_task_plasticity), 4),
            "avg_forgetting": round(float(self.avg_forgetting), 4),
            "backward_transfer": round(float(self.backward_transfer), 4),
            "per_step_avg_acc": [
                round(float(np.mean(self.task_acc_matrix[t, : t + 1])), 4)
                for t in range(self.task_acc_matrix.shape[0])
            ],
            "task_acc_matrix": np.round(self.task_acc_matrix, 4).tolist(),
        }


def compute_cl_metrics(acc_matrix: np.ndarray) -> CLMetrics:
    """Compute AIA, Last Acc, New-Task Plasticity, Average Forgetting, and BWT from R[t, j]."""
    R = np.asarray(acc_matrix, dtype=np.float64)
    T = R.shape[0]
    assert R.shape == (T, T), f"Expected square (T, T) matrix, got {R.shape}"

    step_avgs = [float(np.mean(R[t, : t + 1])) for t in range(T)]
    aia = float(np.mean(step_avgs))
    last_avg = float(step_avgs[-1])
    plasticity = float(np.mean([R[t, t] for t in range(T)]))

    if T <= 1:
        forgetting = 0.0
        bwt = 0.0
    else:
        forgets: List[float] = []
        bwts: List[float] = []
        for j in range(T - 1):
            best_prev = float(np.max(R[j : T - 1, j]))
            forgets.append(max(0.0, best_prev - float(R[T - 1, j])))
            bwts.append(float(R[T - 1, j]) - float(R[j, j]))
        forgetting = float(np.mean(forgets))
        bwt = float(np.mean(bwts))

    return CLMetrics(
        task_acc_matrix=R,
        avg_incremental_acc=aia,
        last_avg_acc=last_avg,
        avg_new_task_plasticity=plasticity,
        avg_forgetting=forgetting,
        backward_transfer=bwt,
    )
