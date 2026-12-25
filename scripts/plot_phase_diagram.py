"""Phase-diagram & ablation plotter for tiny-acl destructive stress tests (Track B).

Reads results_grid.csv (21 columns per CONTRACT.md §5) and optional .npz trajectories,
generating headless PNG + PDF figures.

Right-censored statistics (strict):
- t_npsd == -1 means "did not lose PSD within the stream" (right-censored).
- Never mixes -1 into arithmetic means/medians of positive step counts.
- Heatmaps display conditional median (or mean) over collapsed seeds (t_npsd > 0)
  together with collapse rate k/N (annotated as "∞\\n(0/N)" when k == 0).
- The PSD-loss contour is defined by collapse_rate >= 0.5 and clearly labeled.
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from tinyacl.utils.diagnostics import load_trajectory_npz

TIER_ORDER: Tuple[str, ...] = (
    "fp64",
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

ABLATION_TIERS: Tuple[str, ...] = (
    "q3_12",
    "q3_12_trunc_sat",
    "q3_12_rne_wrap",
    "bfp_q15",
)


def _safe_float(val: object, default: float = float("nan")) -> float:
    try:
        return float(val)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _safe_int(val: object, default: int = -1) -> int:
    try:
        return int(float(val))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def summarize_right_censored(steps: Sequence[int]) -> Tuple[int, int, float, float, float]:
    """Summarize right-censored milestone steps where -1 means unreached.

    Returns: (k_collapsed, n_total, collapse_rate, cond_mean, cond_median).
    When k_collapsed == 0, cond_mean and cond_median are NaN (never includes -1).
    Step 0 (e.g. initialization wrap/saturation) counts as collapsed (s >= 0).
    """
    n_total = len(steps)
    collapsed = [float(s) for s in steps if s >= 0]
    k = len(collapsed)
    if n_total == 0:
        return 0, 0, 0.0, float("nan"), float("nan")
    rate = k / float(n_total)
    if k == 0:
        return 0, n_total, rate, float("nan"), float("nan")
    return k, n_total, rate, float(np.mean(collapsed)), float(np.median(collapsed))


def _load_csv_rows(csv_path: Path) -> List[Dict[str, str]]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _save_fig_pair(fig: plt.Figure, out_base: Path, dpi: int) -> List[Path]:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    png_path = out_base.with_suffix(".png")
    pdf_path = out_base.with_suffix(".pdf")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    return [png_path, pdf_path]


def _tier_sort_key(tier: str) -> Tuple[int, str]:
    try:
        return (TIER_ORDER.index(tier), tier)
    except ValueError:
        return (len(TIER_ORDER), tier)


def plot_phase2_heatmaps(rows: List[Dict[str, str]], out_dir: Path, dpi: int) -> List[Path]:
    """Generate 2D collapse phase diagrams per stream_type with right-censored semantics."""
    # Prefer Phase 2 rows, falling back to non-calibration rows (e.g. smoke)
    p2_rows = [r for r in rows if r.get("run_id", "").startswith("p2_") and r.get("mode") == "naive"]
    if not p2_rows:
        p2_rows = [
            r for r in rows
            if r.get("mode") == "naive"
            and r.get("symmetrize") in ("0", "False", "false")
            and r.get("precision_tier") not in ("fp64", "q3_12_trunc_sat", "q3_12_rne_wrap")
        ]

    if not p2_rows:
        return []

    by_stream_b: Dict[Tuple[str, int], List[Dict[str, str]]] = defaultdict(list)
    for r in p2_rows:
        by_stream_b[(r["stream_type"], _safe_int(r.get("batch_size", 1), 1))].append(r)

    saved: List[Path] = []
    for (stream_type, batch_size), srows in sorted(by_stream_b.items()):
        reverse_x = stream_type == "dirichlet_temporal"
        params = sorted(
            {_safe_float(r["stream_param"]) for r in srows if math.isfinite(_safe_float(r["stream_param"]))},
            reverse=reverse_x,
        )
        tiers = sorted({r["precision_tier"] for r in srows}, key=_tier_sort_key)
        if not params or not tiers:
            continue

        grid: Dict[Tuple[str, float], List[Dict[str, str]]] = defaultdict(list)
        for r in srows:
            grid[(r["precision_tier"], _safe_float(r["stream_param"]))].append(r)

        n_y, n_x = len(tiers), len(params)
        dpi_mat = np.full((n_y, n_x), np.nan, dtype=np.float64)
        med_t_mat = np.full((n_y, n_x), np.nan, dtype=np.float64)
        rate_mat = np.zeros((n_y, n_x), dtype=np.float64)
        annot_t: List[List[str]] = [["" for _ in range(n_x)] for _ in range(n_y)]

        for yi, tier in enumerate(tiers):
            for xi, param in enumerate(params):
                cell = grid.get((tier, param), [])
                if not cell:
                    annot_t[yi][xi] = "—"
                    continue
                dpis = [_safe_float(c["delta_pi"]) for c in cell if math.isfinite(_safe_float(c["delta_pi"]))]
                if dpis:
                    dpi_mat[yi, xi] = float(np.mean(dpis))
                t_steps = [_safe_int(c["t_npsd"]) for c in cell]
                k, n, rate, _, cond_med = summarize_right_censored(t_steps)
                rate_mat[yi, xi] = rate
                if k == 0:
                    med_t_mat[yi, xi] = np.nan
                    annot_t[yi][xi] = f"∞\n(0/{n})"
                else:
                    med_t_mat[yi, xi] = cond_med
                    annot_t[yi][xi] = f"{int(round(cond_med))}\n({k}/{n})"

        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(max(9.0, 2.2 * n_x + 4.0), max(4.2, 0.75 * n_y + 1.8)))
        fig.suptitle(
            f"Phase Diagram ({stream_type}, b={batch_size}) — Right-censored t_npsd (-1 excluded from avg); "
            "PSD-loss contour: rate ≥ 0.5",
            fontsize=11,
        )

        # Left heatmap: mean delta_pi (pp)
        cmap_l = plt.get_cmap("magma_r").copy()
        cmap_l.set_bad(color="#e6e6e6")
        im_l = ax_l.imshow(dpi_mat, aspect="auto", cmap=cmap_l, origin="lower")
        ax_l.set_title("Mean Δπ (pp)")
        fig.colorbar(im_l, ax=ax_l, shrink=0.85, label="Δπ (pp)")

        # Right heatmap: conditional median t_npsd among collapsed seeds
        cmap_r = plt.get_cmap("viridis_r").copy()
        cmap_r.set_bad(color="#d9d9d9")
        im_r = ax_r.imshow(med_t_mat, aspect="auto", cmap=cmap_r, origin="lower")
        ax_r.set_title("Cond. median t_npsd (collapsed only) & k/N")
        fig.colorbar(im_r, ax=ax_r, shrink=0.85, label="t_npsd (steps, collapsed seeds)")

        vmin_l, vmax_l = im_l.get_clim()
        vmin_r, vmax_r = im_r.get_clim()
        for yi in range(n_y):
            for xi in range(n_x):
                val = dpi_mat[yi, xi]
                txt = f"{val:.1f}" if math.isfinite(val) else "—"
                if math.isfinite(val) and vmax_l > vmin_l:
                    rgba_l = cmap_l((val - vmin_l) / (vmax_l - vmin_l))
                    lum_l = 0.299 * rgba_l[0] + 0.587 * rgba_l[1] + 0.114 * rgba_l[2]
                    col_l = "white" if lum_l < 0.48 else "black"
                else:
                    col_l = "black"
                ax_l.text(xi, yi, txt, ha="center", va="center", fontsize=8, color=col_l, fontweight="medium")

                tval = med_t_mat[yi, xi]
                if math.isfinite(tval) and vmax_r > vmin_r:
                    rgba_r = cmap_r((tval - vmin_r) / (vmax_r - vmin_r))
                    lum_r = 0.299 * rgba_r[0] + 0.587 * rgba_r[1] + 0.114 * rgba_r[2]
                    col_r = "white" if lum_r < 0.48 else "black"
                else:
                    col_r = "black"
                ax_r.text(xi, yi, annot_t[yi][xi], ha="center", va="center", fontsize=7.5, color=col_r, fontweight="medium")

                # Hatch silent degradation zone: PSD-loss rate >= 0.5 and mean delta_pi <= 3.0 pp
                if rate_mat[yi, xi] >= 0.5 and math.isfinite(val) and val <= 3.0:
                    rect = plt.Rectangle(
                        (xi - 0.5, yi - 0.5), 1.0, 1.0,
                        fill=False, hatch="///", edgecolor="cyan", linewidth=1.2,
                    )
                    ax_l.add_patch(rect)

        # Overlay dual contours when grid is 2D and crosses threshold
        if n_x >= 2 and n_y >= 2:
            xs = np.arange(n_x)
            ys = np.arange(n_y)
            if np.nanmin(rate_mat) < 0.5 <= np.nanmax(rate_mat):
                for ax in (ax_l, ax_r):
                    ax.contour(xs, ys, rate_mat, levels=[0.5], colors=["crimson"], linewidths=2.0)
            valid_dpi = np.nan_to_num(dpi_mat, nan=-1.0)
            if np.min(valid_dpi) < 3.0 <= np.max(valid_dpi):
                for ax in (ax_l, ax_r):
                    ax.contour(xs, ys, valid_dpi, levels=[3.0], colors=["navy"], linewidths=1.8, linestyles="--")

        x_label = (
            "Dirichlet α (weak → strong skew)"
            if stream_type == "dirichlet_temporal"
            else ("Markov p_stay (weak → strong stickiness)" if stream_type == "markov_burst" else "stream_param")
        )
        for ax in (ax_l, ax_r):
            ax.set_xticks(np.arange(n_x))
            ax.set_xticklabels([f"{p:g}" for p in params])
            ax.set_yticks(np.arange(n_y))
            ax.set_yticklabels(tiers)
            ax.set_xlabel(x_label)
            ax.set_ylabel("precision_tier")

        # Legend describing contour & right-censoring conventions
        handles = [
            plt.Line2D([0], [0], color="crimson", lw=2.0, label="PSD-loss rate ≥ 0.5"),
            plt.Line2D([0], [0], color="navy", lw=1.8, ls="--", label="Δπ = 3.0 pp"),
            plt.Rectangle((0, 0), 1, 1, fill=False, hatch="///", ec="cyan", label="Silent deg. zone"),
        ]
        fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
        fig.tight_layout(rect=[0, 0.04, 1, 0.93])
        stem = (
            f"fig_phase2_collapse_phase_{stream_type}"
            if batch_size == 1
            else f"fig_phase2_collapse_phase_{stream_type}_b{batch_size}"
        )
        saved.extend(_save_fig_pair(fig, out_dir / stem, dpi))
    return saved


def plot_phase1_single_axis(rows: List[Dict[str, str]], out_dir: Path, dpi: int) -> List[Path]:
    """Generate single-axis autocorrelation & precision ladder overview."""
    p1_rows = [r for r in rows if r.get("run_id", "").startswith("p1_")]
    if not p1_rows:
        return []

    rows_1a = [r for r in p1_rows if r.get("precision_tier") == "fp32" and r.get("stream_type") == "markov_burst"]
    rows_1b = [r for r in p1_rows if r.get("stream_type") == "iid" and r.get("batch_size") == "1"]
    if not rows_1a and not rows_1b:
        return []

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    if rows_1a:
        by_b: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
        for r in rows_1a:
            by_b[_safe_int(r["batch_size"], 1)].append((_safe_float(r["stream_param"]), _safe_float(r["delta_pi"])))
        for b, pts in sorted(by_b.items()):
            pts.sort(key=lambda t: t[0])
            ax_l.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=f"b={b}")
        ax_l.set_title("Phase 1A: FP32 Markov burst Δπ")
        ax_l.set_xlabel("p_stay")
        ax_l.set_ylabel("Δπ (pp)")
        ax_l.legend()
        ax_l.grid(True, alpha=0.3)
    else:
        ax_l.text(0.5, 0.5, "No Phase 1A data", ha="center", va="center", transform=ax_l.transAxes)

    if rows_1b:
        rows_1b.sort(key=lambda r: _tier_sort_key(r["precision_tier"]))
        labels = [r["precision_tier"] for r in rows_1b]
        accs = [_safe_float(r["final_acc"], 0.0) for r in rows_1b]
        t_npsds = [_safe_int(r["t_npsd"], -1) for r in rows_1b]
        x = np.arange(len(labels))
        bars = ax_r.bar(x, accs, color="#4c72b0")
        for bar, t in zip(bars, t_npsds):
            lbl = "∞" if t == -1 else f"t={t}"
            ax_r.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 1.0, lbl, ha="center", va="bottom", fontsize=7)
        ax_r.set_xticks(x)
        ax_r.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
        ax_r.set_ylabel("Final Acc (%)")
        ax_r.set_title("Phase 1B: IID precision ladder (∞ = PSD preserved)")
        ax_r.grid(True, axis="y", alpha=0.3)
    else:
        ax_r.text(0.5, 0.5, "No Phase 1B data", ha="center", va="center", transform=ax_r.transAxes)

    fig.tight_layout()
    return _save_fig_pair(fig, out_dir / "fig_phase1_single_axis", dpi)


def plot_phase3_trajectories(traj_dir: Optional[Path], out_dir: Path, dpi: int) -> List[Path]:
    """Generate 2x3 multi-metric diagnostic curves from .npz trajectory files."""
    if traj_dir is None or not traj_dir.exists():
        return []
    npz_files = sorted(traj_dir.glob("*.npz"))
    if not npz_files:
        return []

    metrics = [
        ("lam_min", "λ_min(R_sym)", 0.0),
        ("cond_2", "log10(cond₂(R_sym))", None),
        ("sym_err", "log10(sym_err)", -3.0),
        ("delta_pi", "Δπ (pp)", 3.0),
        ("erank", "Effective Rank", None),
        ("worst_class_acc", "Worst-class Acc (%)", None),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.2))
    for npz_path in npz_files[:8]:
        data = load_trajectory_npz(npz_path)
        if "sample_t" not in data:
            continue
        t = data["sample_t"]
        label = npz_path.stem
        for ax, (key, ylabel, ref_line) in zip(axes.flat, metrics):
            if key not in data:
                continue
            y = data[key].astype(np.float64)
            if key in ("cond_2", "sym_err"):
                y = np.where(y > 0.0, np.log10(np.maximum(y, 1e-30)), np.nan)
            ax.plot(t, y, lw=1.4, label=label)
            ax.set_ylabel(ylabel)
            ax.set_xlabel("sample_t")
            ax.grid(True, alpha=0.25)

    for ax, (_, _, ref_line) in zip(axes.flat, metrics):
        if ref_line is not None:
            ax.axhline(ref_line, color="crimson", ls="--", lw=1.0, alpha=0.8)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(4, len(labels)), fontsize=7, frameon=False)
    fig.suptitle("Diagnostic Trajectories (mode & ablation comparison)", y=1.01, fontsize=11)
    fig.tight_layout()
    return _save_fig_pair(fig, out_dir / "fig_phase3_ablation_trajectories", dpi)


def plot_phase3_rounding_overflow(rows: List[Dict[str, str]], out_dir: Path, dpi: int) -> List[Path]:
    """Compare rounding/overflow tiers, faceting by gamma (supports gamma=1.0 control group)."""
    ab_rows = [
        r for r in rows
        if r.get("precision_tier") in ABLATION_TIERS and r.get("mode") == "naive"
    ]
    if not ab_rows:
        return []

    by_gamma: Dict[float, List[Dict[str, str]]] = defaultdict(list)
    for r in ab_rows:
        g = _safe_float(r["gamma"])
        if math.isfinite(g):
            by_gamma[g].append(r)

    gammas = sorted(by_gamma.keys())
    if not gammas:
        return []

    n_g = len(gammas)
    fig, axes = plt.subplots(1, n_g, figsize=(max(5.5, 4.8 * n_g), 4.4), sharey=True, squeeze=False)
    for ax, g in zip(axes[0], gammas):
        grows = by_gamma[g]
        tier_stats: List[Tuple[str, float, str]] = []
        for tier in ABLATION_TIERS:
            trows = [r for r in grows if r["precision_tier"] == tier]
            if not trows:
                continue
            accs = [_safe_float(r["final_acc"]) for r in trows if math.isfinite(_safe_float(r["final_acc"]))]
            mean_acc = float(np.mean(accs)) if accs else 0.0
            k, n, _, _, cond_med = summarize_right_censored([_safe_int(r["t_npsd"]) for r in trows])
            lbl = f"∞ (0/{n})" if k == 0 else f"t={int(round(cond_med))}\n({k}/{n})"
            tier_stats.append((tier, mean_acc, lbl))

        if not tier_stats:
            ax.set_title(f"γ = {g:g} (no data)")
            continue
        x = np.arange(len(tier_stats))
        vals = [t[1] for t in tier_stats]
        bars = ax.bar(x, vals, color=["#4c72b0", "#dd8452", "#c44e52", "#55a868"][: len(tier_stats)])
        for bar, (_, _, lbl) in zip(bars, tier_stats):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.5,
                lbl,
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([t[0] for t in tier_stats], rotation=20, ha="right", fontsize=8.5)
        ax.set_ylim(0, 115)
        tag = " (mid-stream wrap control)" if abs(g - 1.0) < 1e-9 else " (init-range stress)"
        ax.set_title(f"γ = {g:g}{tag}", fontsize=9.5)
        ax.grid(True, axis="y", alpha=0.3)

    axes[0][0].set_ylabel("Final Acc (%)")
    fig.suptitle("Rounding & Overflow Ablation (labels: right-censored t_npsd & k/N)", fontsize=10.5)
    fig.tight_layout()
    return _save_fig_pair(fig, out_dir / "fig_phase3_rounding_overflow", dpi)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot tiny-acl stress-test phase diagrams.")
    parser.add_argument("--csv", type=str, required=True, help="Path to results_grid.csv")
    parser.add_argument("--traj-dir", type=str, default="", help="Optional trajectory .npz directory")
    parser.add_argument("--out-dir", type=str, required=True, help="Output directory for PNG/PDF figures")
    parser.add_argument("--dpi", type=int, default=300)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    csv_path = Path(args.csv)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_dir = Path(args.traj_dir) if args.traj_dir else None

    rows = _load_csv_rows(csv_path)
    if not rows:
        print("No rows found in CSV; nothing to plot.", flush=True)
        return 0

    generated: List[Path] = []
    generated.extend(plot_phase2_heatmaps(rows, out_dir, args.dpi))
    generated.extend(plot_phase1_single_axis(rows, out_dir, args.dpi))
    generated.extend(plot_phase3_trajectories(traj_dir, out_dir, args.dpi))
    generated.extend(plot_phase3_rounding_overflow(rows, out_dir, args.dpi))

    for p in generated:
        print(f"Generated: {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
