"""Destructive stress-test grid runner for tiny-acl (Track B).

Loads cached backbone features (.pt per CONTRACT.md §2), applies SeedRP projection
online, caches exact FP64 Joint Ridge oracles per (seed, d_proj, gamma, stream_type,
stream_param), executes Phase 0/1/2/3/smoke schedules, and incrementally writes
21-column results_grid.csv (CONTRACT.md §5) plus optional .npz diagnostic trajectories.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from tinyacl.algorithms.quant_rls import (
    RLSMode,
    StreamingRLSEngine,
    parse_precision_tier,
)
from tinyacl.algorithms.seed_rp import SeedRP
from tinyacl.utils.diagnostics import (
    CSV_COLUMNS,
    MilestoneTracker,
    append_csv_row,
    diagnose_r_matrix,
    evaluate_classifier_metrics,
    fast_step_metrics,
    save_trajectory_npz,
)
from tinyacl.utils.seed import get_device, set_seed


@dataclass(frozen=True)
class JobSpec:
    """Single stress-test execution unit."""

    phase: str
    seed: int
    d_proj: int
    gamma: float
    stream_type: str
    stream_param: float
    batch_size: int
    precision_tier: str
    mode: RLSMode
    symmetrize: bool
    save_traj: bool
    diag_every: int

    @property
    def run_id(self) -> str:
        return (
            f"p{self.phase}_s{self.seed}_d{self.d_proj}_g{self.gamma:g}_"
            f"{self.stream_type}_{self.stream_param:g}_b{self.batch_size}_"
            f"{self.precision_tier}_{self.mode}_sym{int(self.symmetrize)}"
        )

    @property
    def oracle_key(self) -> Tuple[int, int, float, str, float]:
        return (self.seed, self.d_proj, float(self.gamma), self.stream_type, float(self.stream_param))


def _import_build_stream_order():
    from tinyacl.data.autocorr_streams import build_stream_order  # type: ignore[import-not-found]
    return build_stream_order


def _should_save_traj(save_traj_arg: str, phase: str) -> bool:
    if save_traj_arg == "always":
        return True
    if save_traj_arg == "never":
        return False
    # auto: Phase 1/3/smoke ON, Phase 2 OFF
    return phase in ("1", "3", "smoke")


def _compute_batch_aligned_checkpoints(n_samples: int, batch_size: int, diag_every: int) -> List[int]:
    """Return sorted sample indices (exact batch ends) nearest >= each diag_every step, always including N."""
    if n_samples <= 0:
        return []
    de = max(1, int(diag_every))
    b = max(1, int(batch_size))
    raw_targets = list(range(de, n_samples, de))
    raw_targets.append(n_samples)
    cps = set()
    for t in raw_targets:
        aligned = min(n_samples, ((t + b - 1) // b) * b)
        cps.add(aligned)
    cps.add(n_samples)
    return sorted(cps)


def build_phase0_jobs(args: argparse.Namespace) -> List[JobSpec]:
    jobs: List[JobSpec] = []
    seed = int(args.seeds[0]) if args.seeds else 42
    for d in args.d_proj:
        for g in args.gammas:
            for b in (1, 32):
                for tier in ("fp64", "fp32"):
                    jobs.append(
                        JobSpec(
                            phase="0",
                            seed=seed,
                            d_proj=int(d),
                            gamma=float(g),
                            stream_type="iid",
                            stream_param=0.0,
                            batch_size=b,
                            precision_tier=tier,
                            mode="naive",
                            symmetrize=False,
                            save_traj=_should_save_traj(args.save_traj, "0"),
                            diag_every=int(args.diag_every),
                        )
                    )
    return jobs


def build_phase1_jobs(args: argparse.Namespace, gamma_star: float) -> List[JobSpec]:
    jobs: List[JobSpec] = []
    seed = int(args.seeds[0]) if args.seeds else 42
    d_proj = int(args.phase1_d_proj)
    st = _should_save_traj(args.save_traj, "1")

    # 1A: pure autocorrelation axis at FP32 across batch sizes
    streams_1a: List[Tuple[str, float]] = [("iid", 0.0)]
    streams_1a += [("markov_burst", p) for p in (0.10, 0.80, 0.95, 0.99, 0.995)]
    streams_1a += [("dirichlet_temporal", a) for a in (10.0, 1.0, 0.1, 0.01)]
    streams_1a += [("feature_walk", 0.95)]
    for stream_type, stream_param in streams_1a:
        for b in (1, 8, 32, 128):
            jobs.append(
                JobSpec(
                    phase="1",
                    seed=seed,
                    d_proj=d_proj,
                    gamma=float(gamma_star),
                    stream_type=stream_type,
                    stream_param=float(stream_param),
                    batch_size=b,
                    precision_tier="fp32",
                    mode="naive",
                    symmetrize=False,
                    save_traj=st and (b == 1),
                    diag_every=int(args.diag_every),
                )
            )

    # 1B: pure precision ladder at IID, b=1
    tiers_1b = (
        "fp32",
        "fp16_fp32acc",
        "bf16_fp32acc",
        "fp16",
        "bf16",
        "q16_15",
        "q7_8",
        "q3_12",
        "q1_14",
        "q0_15",
        "bfp_q15",
    )
    for tier in tiers_1b:
        jobs.append(
            JobSpec(
                phase="1",
                seed=seed,
                d_proj=d_proj,
                gamma=float(gamma_star),
                stream_type="iid",
                stream_param=0.0,
                batch_size=1,
                precision_tier=tier,
                mode="naive",
                symmetrize=False,
                save_traj=st,
                diag_every=int(args.diag_every),
            )
        )
    return jobs


def build_phase2_jobs(args: argparse.Namespace, gamma_star: float) -> List[JobSpec]:
    jobs: List[JobSpec] = []
    d_proj = int(args.phase1_d_proj)
    st = _should_save_traj(args.save_traj, "2")
    tiers_p2 = (
        "fp32",
        "fp16_fp32acc",
        "bf16_fp32acc",
        "fp16",
        "bf16",
        "q7_8",
        "q3_12",
        "q1_14",
        "bfp_q15",
    )
    p2_streams_arg = getattr(args, "phase2_streams", ["markov_burst"]) or ["markov_burst"]
    streams_p2: List[Tuple[str, float]] = []
    for st_name in p2_streams_arg:
        if st_name == "markov_burst":
            streams_p2.extend([("markov_burst", p) for p in (0.10, 0.80, 0.95, 0.99, 0.995)])
        elif st_name == "dirichlet_temporal":
            streams_p2.extend([("dirichlet_temporal", a) for a in (10.0, 1.0, 0.1, 0.01)])
        else:
            raise ValueError(f"Unsupported Phase 2 stream type: {st_name!r}")
    for seed in args.seeds:
        for stream_type, stream_param in streams_p2:
            for b in args.batch_sizes:
                for tier in tiers_p2:
                    jobs.append(
                        JobSpec(
                            phase="2",
                            seed=int(seed),
                            d_proj=d_proj,
                            gamma=float(gamma_star),
                            stream_type=stream_type,
                            stream_param=float(stream_param),
                            batch_size=int(b),
                            precision_tier=tier,
                            mode="naive",
                            symmetrize=False,
                            save_traj=st,
                            diag_every=int(args.diag_every),
                        )
                    )
    return jobs


def build_phase3_jobs(args: argparse.Namespace, gamma_star: float) -> List[JobSpec]:
    jobs: List[JobSpec] = []
    seed = int(args.seeds[0]) if args.seeds else 42
    d_proj = int(args.phase1_d_proj)
    st = _should_save_traj(args.save_traj, "3")
    p3_gamma = float(args.p3_gamma) if args.p3_gamma is not None else float(gamma_star)

    if args.p3_targets:
        target_tiers = tuple(t.strip() for t in args.p3_targets.split(",") if t.strip())
    else:
        target_tiers = ("bf16", "q3_12", "q1_14", "bfp_q15")

    knobs: List[Tuple[str, float]] = [("markov_burst", 0.99), ("feature_walk", 0.95)]
    solver_cfgs: List[Tuple[RLSMode, bool]] = [
        ("naive", False),
        ("naive", True),
        ("joseph", False),
        ("info_matrix", False),
    ]

    # 1) 4-way solver attribution ablation
    for stream_type, stream_param in knobs:
        for tier in target_tiers:
            for mode, sym in solver_cfgs:
                jobs.append(
                    JobSpec(
                        phase="3",
                        seed=seed,
                        d_proj=d_proj,
                        gamma=p3_gamma,
                        stream_type=stream_type,
                        stream_param=stream_param,
                        batch_size=1,
                        precision_tier=tier,
                        mode=mode,
                        symmetrize=sym,
                        save_traj=st,
                        diag_every=int(args.diag_every),
                    )
                )

    # 2) Rounding/overflow ablation at primary Phase 3 gamma
    ablation_tiers = ("q3_12", "q3_12_trunc_sat", "q3_12_rne_wrap", "bfp_q15")
    for stream_type, stream_param in knobs:
        for tier in ablation_tiers:
            jobs.append(
                JobSpec(
                    phase="3",
                    seed=seed,
                    d_proj=d_proj,
                    gamma=p3_gamma,
                    stream_type=stream_type,
                    stream_param=stream_param,
                    batch_size=1,
                    precision_tier=tier,
                    mode="naive",
                    symmetrize=False,
                    save_traj=st,
                    diag_every=int(args.diag_every),
                )
            )

    # 3) Override #4: Explicit gamma=1.0 control group (q3_12 rne_sat vs rne_wrap)
    # Distinguishes step-0 initialization wrap (when 1/gamma >= 8) from mid-stream wrap.
    for stream_type, stream_param in knobs:
        for tier in ("q3_12", "q3_12_rne_wrap"):
            jobs.append(
                JobSpec(
                    phase="3",
                    seed=seed,
                    d_proj=d_proj,
                    gamma=1.0,
                    stream_type=stream_type,
                    stream_param=stream_param,
                    batch_size=1,
                    precision_tier=tier,
                    mode="naive",
                    symmetrize=False,
                    save_traj=st,
                    diag_every=int(args.diag_every),
                )
            )

    # Deduplicate by run_id preserving order (e.g., if p3_gamma == 1.0)
    seen = set()
    unique_jobs: List[JobSpec] = []
    for j in jobs:
        if j.run_id not in seen:
            seen.add(j.run_id)
            unique_jobs.append(j)
    return unique_jobs


def build_smoke_jobs(args: argparse.Namespace) -> List[JobSpec]:
    jobs: List[JobSpec] = []
    seed = 42
    d_proj = 64
    gamma = 1.0
    diag_every = 100
    st = _should_save_traj(args.save_traj, "smoke")

    # 1) FP64 calibration assertions (b=1 and b=16)
    for b in (1, 16):
        jobs.append(
            JobSpec(
                phase="smoke",
                seed=seed,
                d_proj=d_proj,
                gamma=gamma,
                stream_type="iid",
                stream_param=0.0,
                batch_size=b,
                precision_tier="fp64",
                mode="naive",
                symmetrize=False,
                save_traj=False,
                diag_every=diag_every,
            )
        )

    # 2) 2 autocorrelation strengths x 3 precision tiers
    for stream_type, stream_param in (("iid", 0.0), ("markov_burst", 0.95)):
        for tier in ("fp32", "bf16", "q3_12"):
            jobs.append(
                JobSpec(
                    phase="smoke",
                    seed=seed,
                    d_proj=d_proj,
                    gamma=gamma,
                    stream_type=stream_type,
                    stream_param=stream_param,
                    batch_size=1,
                    precision_tier=tier,
                    mode="naive",
                    symmetrize=False,
                    save_traj=st and (stream_type == "markov_burst" and tier == "bf16"),
                    diag_every=diag_every,
                )
            )

    # 3) 4 solver modes on markov_burst 0.95 x bf16
    for mode, sym in (("naive", True), ("joseph", False), ("info_matrix", False)):
        jobs.append(
            JobSpec(
                phase="smoke",
                seed=seed,
                d_proj=d_proj,
                gamma=gamma,
                stream_type="markov_burst",
                stream_param=0.95,
                batch_size=1,
                precision_tier="bf16",
                mode=mode,  # type: ignore[arg-type]
                symmetrize=sym,
                save_traj=st,
                diag_every=diag_every,
            )
        )

    # 4) Rounding/overflow ablation at gamma=1.0 (plus gamma=0.1 control for plot facet)
    for g in (0.1, 1.0):
        for tier in ("q3_12", "q3_12_trunc_sat", "q3_12_rne_wrap", "bfp_q15"):
            if g == 1.0 and tier == "q3_12":
                continue  # already included above
            jobs.append(
                JobSpec(
                    phase="smoke",
                    seed=seed,
                    d_proj=d_proj,
                    gamma=g,
                    stream_type="markov_burst",
                    stream_param=0.95,
                    batch_size=1,
                    precision_tier=tier,
                    mode="naive",
                    symmetrize=False,
                    save_traj=False,
                    diag_every=diag_every,
                )
            )

    seen = set()
    unique_jobs: List[JobSpec] = []
    for j in jobs:
        if j.run_id not in seen:
            seen.add(j.run_id)
            unique_jobs.append(j)
    return unique_jobs


@torch.no_grad()
def precompute_oracle_checkpoints(
    H_stream_fp64: torch.Tensor,
    Y_stream_fp64: torch.Tensor,
    gamma: float,
    checkpoints: Sequence[int],
) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
    """Incrementally accumulate FP64 Gram/RHS matrices and solve exact oracles at checkpoints."""
    cps = sorted(set(int(c) for c in checkpoints if c > 0))
    d = H_stream_fp64.shape[1]
    device = H_stream_fp64.device
    I_d = torch.eye(d, dtype=torch.float64, device=device)
    C = float(gamma) * I_d
    G = torch.zeros((d, Y_stream_fp64.shape[1]), dtype=torch.float64, device=device)

    oracles: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
    prev = 0
    for cp in cps:
        H_seg = H_stream_fp64[prev:cp]
        Y_seg = Y_stream_fp64[prev:cp]
        C = C + H_seg.T @ H_seg
        G = G + H_seg.T @ Y_seg
        R_o = torch.linalg.solve(C, I_d)
        W_o = torch.linalg.solve(C, G)
        oracles[cp] = (R_o, W_o)
        prev = cp
    return oracles


def _load_completed_run_ids(csv_path: Path) -> set[str]:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return set()
    done: set[str] = set()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rid = row.get("run_id")
            if rid:
                done.add(rid)
    return done


def run_single_job(
    job: JobSpec,
    H_stream_fp32: torch.Tensor,
    Y_stream_fp32: torch.Tensor,
    y_stream_np: np.ndarray,
    H_test_fp64: torch.Tensor,
    y_test: torch.Tensor,
    num_classes: int,
    oracles: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
    fast_diag_every: int,
    traj_dir: Optional[Path],
    device: torch.device,
) -> Tuple[Dict[str, object], Dict[str, float | int | bool]]:
    """Execute one stress-test run and return (csv_row_dict, final_mat_diag)."""
    n_samples = int(H_stream_fp32.shape[0])
    d_proj = int(H_stream_fp32.shape[1])
    spec = parse_precision_tier(job.precision_tier)

    engine = StreamingRLSEngine(
        d=d_proj,
        num_classes=num_classes,
        gamma=job.gamma,
        precision_spec=spec,
        mode=job.mode,
        symmetrize=job.symmetrize,
        device=device,
    )
    tracker = MilestoneTracker()
    best_per_class_acc = np.zeros(num_classes, dtype=np.float64)

    checkpoints = _compute_batch_aligned_checkpoints(n_samples, job.batch_size, job.diag_every)
    cp_set = set(checkpoints)

    # Initial step-0 health check (catches step-0 init overflow/wrap cleanly for naive/joseph)
    if engine.mode in ("naive", "joseph"):
        f0, sym0, md0 = fast_step_metrics(engine.R, compute_sym_err=True)
        tracker.update_step(0, is_finite=f0, sym_err=sym0, min_diag=md0, denom_min=float("nan"))

    records: List[Dict[str, object]] = []
    denom_min_window = float("inf")
    woodbury_cond2_window = 1.0
    final_mat_diag: Dict[str, float | int | bool] = {}

    b = max(1, int(job.batch_size))
    step_idx = 0
    fast_every = max(1, int(fast_diag_every))

    for start in range(0, n_samples, b):
        end = min(n_samples, start + b)
        step_idx += 1
        H_b = H_stream_fp32[start:end]
        Y_b = Y_stream_fp32[start:end]

        denom_min, w_cond2 = engine.step_batch(H_b, Y_b)

        if math.isfinite(denom_min):
            denom_min_window = min(denom_min_window, denom_min)
        if math.isnan(w_cond2) or w_cond2 > woodbury_cond2_window:
            woodbury_cond2_window = float("inf") if math.isnan(w_cond2) else w_cond2

        is_cp = end in cp_set
        is_final = end == n_samples
        do_sym_check = is_cp or is_final or (step_idx % fast_every == 0)

        if engine.mode in ("naive", "joseph"):
            is_fin, sym_err, min_diag = fast_step_metrics(engine.R, compute_sym_err=do_sym_check)
            tracker.update_step(end, is_finite=is_fin, sym_err=sym_err, min_diag=min_diag, denom_min=denom_min)
        else:
            # Avoid O(d^3) solve on non-checkpoint steps; still verify C and G finiteness every step
            assert engine.C is not None and engine.G is not None
            is_fin = bool(
                torch.isfinite(engine.C).all().item() and torch.isfinite(engine.G).all().item()
            )
            tracker.update_step(end, is_finite=is_fin, sym_err=float("nan"), min_diag=float("nan"), denom_min=denom_min)

        if is_cp:
            R_eff, W_eff = engine.snapshot_R_W()
            R_o, W_o = oracles[end]
            d_win = denom_min_window if math.isfinite(denom_min_window) else float("nan")
            mat_diag = diagnose_r_matrix(
                R_eff, R_o, W_eff, W_o,
                denom_min_window=d_win,
                woodbury_cond2_window=woodbury_cond2_window,
            )
            recent_start = max(0, end - job.diag_every)
            recent_classes = np.unique(y_stream_np[recent_start:end]).tolist()
            cls_diag = evaluate_classifier_metrics(
                W_eff, W_o, H_test_fp64, y_test,
                num_classes=num_classes,
                best_per_class_acc=best_per_class_acc,
                recent_classes=recent_classes,
            )
            tracker.update_checkpoint(end, mat_diag, cls_diag)
            if is_final:
                final_mat_diag = mat_diag

            if job.save_traj and traj_dir is not None:
                rec: Dict[str, object] = {"sample_t": float(end)}
                rec.update({k: float(v) for k, v in mat_diag.items()})
                rec.update({k: float(v) for k, v in cls_diag.items()})
                records.append(rec)

            # Reset window aggregates after checkpoint
            denom_min_window = float("inf")
            woodbury_cond2_window = 1.0

    if job.save_traj and traj_dir is not None and records:
        save_trajectory_npz(traj_dir / f"{job.run_id}.npz", records)

    meta: Dict[str, object] = {
        "run_id": job.run_id,
        "seed": job.seed,
        "d_proj": job.d_proj,
        "gamma": job.gamma,
        "stream_type": job.stream_type,
        "stream_param": job.stream_param,
        "batch_size": job.batch_size,
        "precision_tier": job.precision_tier,
        "mode": job.mode,
        "symmetrize": int(job.symmetrize),
    }
    return tracker.to_summary_dict(meta), final_mat_diag


def _execute_jobs(
    jobs: List[JobSpec],
    cache_data: Dict[str, object],
    args: argparse.Namespace,
    device: torch.device,
    out_csv: Path,
    traj_dir: Path,
    completed: set[str],
) -> List[Tuple[JobSpec, Dict[str, object], Dict[str, float | int | bool]]]:
    Z_train = cache_data["Z_train"].to(device=device, dtype=torch.float32)  # type: ignore[union-attr]
    y_train = cache_data["y_train"].to(device=device, dtype=torch.long)     # type: ignore[union-attr]
    Z_test = cache_data["Z_test"].to(device=device, dtype=torch.float32)    # type: ignore[union-attr]
    y_test = cache_data["y_test"].to(device=device, dtype=torch.long)       # type: ignore[union-attr]
    num_classes = int(cache_data["num_classes"])
    y_train_np = y_train.detach().cpu().numpy().astype(np.int64)
    d0 = int(Z_train.shape[1])

    build_stream_order = _import_build_stream_order()

    groups: Dict[Tuple[int, int, float, str, float], List[JobSpec]] = defaultdict(list)
    for j in jobs:
        if args.resume and j.run_id in completed:
            continue
        groups[j.oracle_key].append(j)

    results: List[Tuple[JobSpec, Dict[str, object], Dict[str, float | int | bool]]] = []
    for (seed, d_proj, gamma, stream_type, stream_param), grp_jobs in groups.items():
        set_seed(seed)
        proj = SeedRP(
            in_dim=d0,
            out_dim=d_proj,
            proj_type=args.proj_type,
            seed=seed,
            activation="relu",
        ).to(device)
        with torch.no_grad():
            H_train_all = proj(Z_train).contiguous()
            H_test_fp64 = proj(Z_test).to(torch.float64).contiguous()

        order = build_stream_order(
            stream_type=stream_type,
            targets=y_train_np,
            stream_param=stream_param,
            seed=seed,
            features=Z_train if stream_type == "feature_walk" else None,
            device=device,
        )
        order_t = torch.from_numpy(order).to(device=device, dtype=torch.long)
        H_stream_fp32 = H_train_all.index_select(0, order_t)
        y_stream = y_train.index_select(0, order_t)
        y_stream_np = y_train_np[order]
        Y_stream_fp32 = F.one_hot(y_stream, num_classes=num_classes).to(torch.float32)

        # Union of checkpoints required by all jobs in this oracle group
        n_samples = int(H_stream_fp32.shape[0])
        union_cps: set[int] = set()
        for j in grp_jobs:
            union_cps.update(_compute_batch_aligned_checkpoints(n_samples, j.batch_size, j.diag_every))

        oracles = precompute_oracle_checkpoints(
            H_stream_fp32.to(torch.float64),
            Y_stream_fp32.to(torch.float64),
            gamma=gamma,
            checkpoints=sorted(union_cps),
        )

        for j in grp_jobs:
            t0 = time.perf_counter()
            row, final_diag = run_single_job(
                job=j,
                H_stream_fp32=H_stream_fp32,
                Y_stream_fp32=Y_stream_fp32,
                y_stream_np=y_stream_np,
                H_test_fp64=H_test_fp64,
                y_test=y_test,
                num_classes=num_classes,
                oracles=oracles,
                fast_diag_every=int(args.fast_diag_every),
                traj_dir=traj_dir,
                device=device,
            )
            dt = time.perf_counter() - t0
            append_csv_row(out_csv, row)
            completed.add(j.run_id)
            results.append((j, row, final_diag))
            print(
                f"[{j.run_id}] acc={row['final_acc']:.2f} dpi={row['delta_pi']:.2f} "
                f"t_npsd={row['t_npsd']} t_col={row['t_collapse']} fin={row['finite_ok']} ({dt:.2f}s)",
                flush=True,
            )

    return results


def _assert_fp64_calibration(
    results: List[Tuple[JobSpec, Dict[str, object], Dict[str, float | int | bool]]],
) -> None:
    for job, row, mat_diag in results:
        if job.precision_tier == "fp64":
            rel_R = float(mat_diag.get("rel_err_R", float("inf")))
            rel_W = float(mat_diag.get("rel_err_W", float("inf")))
            dpi = float(row["delta_pi"])  # type: ignore[arg-type]
            if not (rel_R < 1e-10 and rel_W < 1e-10 and dpi == 0.0):
                raise AssertionError(
                    f"FP64 calibration failed for {job.run_id}: "
                    f"rel_err_R={rel_R:.3e}, rel_err_W={rel_W:.3e}, delta_pi={dpi}"
                )


def _select_best_gamma(
    results: List[Tuple[JobSpec, Dict[str, object], Dict[str, float | int | bool]]],
    d_proj: int,
    fallback: float = 1.0,
) -> float:
    candidates = [
        (float(row["final_acc"]), -float(row["delta_pi"]), job.gamma)  # type: ignore[arg-type]
        for job, row, _ in results
        if job.phase == "0" and job.precision_tier == "fp32" and job.d_proj == d_proj and job.batch_size == 1
    ]
    if not candidates:
        return fallback
    candidates.sort(reverse=True)
    return float(candidates[0][2])


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run tiny-acl destructive stress-test grid.")
    parser.add_argument("--phase", choices=("0", "1", "2", "3", "all", "smoke"), default="smoke")
    parser.add_argument("--cache-path", type=str, default="/tmp/tiny_acl_cache/mv2_tiny_cifar10_seed42.pt")
    parser.add_argument("--out-csv", type=str, default="/tmp/tiny_acl_cache/results_grid.csv")
    parser.add_argument("--traj-dir", type=str, default="/tmp/tiny_acl_cache/trajectories")
    parser.add_argument("--proj-type", choices=("gaussian_dense", "rademacher_seed", "none"), default="gaussian_dense")
    parser.add_argument("--d-proj", nargs="+", type=int, default=[128, 256, 512])
    parser.add_argument("--gammas", nargs="+", type=float, default=[0.01, 0.1, 1.0, 10.0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 101, 202])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1])
    parser.add_argument(
        "--phase2-streams",
        nargs="+",
        choices=("markov_burst", "dirichlet_temporal"),
        default=["markov_burst"],
    )
    parser.add_argument("--phase1-d-proj", type=int, default=256)
    parser.add_argument("--phase1-gamma", type=float, default=None)
    parser.add_argument("--p3-targets", type=str, default="")
    parser.add_argument("--p3-gamma", type=float, default=None)
    parser.add_argument("--diag-every", type=int, default=500)
    parser.add_argument("--fast-diag-every", type=int, default=10)
    parser.add_argument("--save-traj", choices=("auto", "always", "never"), default="auto")
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    device = get_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(1)

    cache_path = Path(args.cache_path)
    out_csv = Path(args.out_csv)
    traj_dir = Path(args.traj_dir)
    if not cache_path.exists():
        raise FileNotFoundError(f"Feature cache not found: {cache_path}")

    cache_data = torch.load(cache_path, map_location="cpu", weights_only=True)
    for req_key in ("Z_train", "y_train", "Z_test", "y_test", "num_classes", "seed"):
        if req_key not in cache_data:
            raise KeyError(f"Cache {cache_path} missing required contract key {req_key!r}")

    completed = _load_completed_run_ids(out_csv) if args.resume else set()
    gamma_star = float(args.phase1_gamma) if args.phase1_gamma is not None else 1.0

    if args.phase == "smoke":
        jobs = build_smoke_jobs(args)
        results = _execute_jobs(jobs, cache_data, args, device, out_csv, traj_dir, completed)
        _assert_fp64_calibration(results)
        return 0

    phases_to_run = ["0", "1", "2", "3"] if args.phase == "all" else [args.phase]
    for ph in phases_to_run:
        if ph == "0":
            jobs = build_phase0_jobs(args)
            results = _execute_jobs(jobs, cache_data, args, device, out_csv, traj_dir, completed)
            _assert_fp64_calibration(results)
            if args.phase1_gamma is None:
                gamma_star = _select_best_gamma(results, int(args.phase1_d_proj), fallback=1.0)
                print(f"[Phase 0] Recommended gamma* for d_proj={args.phase1_d_proj}: {gamma_star}", flush=True)
        elif ph == "1":
            jobs = build_phase1_jobs(args, gamma_star)
            _execute_jobs(jobs, cache_data, args, device, out_csv, traj_dir, completed)
        elif ph == "2":
            jobs = build_phase2_jobs(args, gamma_star)
            _execute_jobs(jobs, cache_data, args, device, out_csv, traj_dir, completed)
        elif ph == "3":
            jobs = build_phase3_jobs(args, gamma_star)
            _execute_jobs(jobs, cache_data, args, device, out_csv, traj_dir, completed)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
