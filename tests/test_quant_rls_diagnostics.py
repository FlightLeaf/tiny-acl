"""Track B unit tests: quant_rls, diagnostics, run_stress_grid, plot_phase_diagram.

Verifies all 6 mandatory technical/semantic overrides:
1. Asymmetric Woodbury solves S.T @ K.T = U.T => K @ S == U for b >= 2.
2. mode="info_matrix" returns denom_min=NaN; MilestoneTracker ignores NaN denom_min.
3. quantize_bfp_q15 uses shared exp = floor(log2(max_abs)) + 1 (no saturation at 2^k)
   and safely returns zeros when max_abs == 0.
4. Phase 3 includes gamma=1.0 control group (q3_12 vs q3_12_rne_wrap) and plotter facets it.
5. diagnose_r_matrix derives cond_2 from |eigvals(R_sym)| without redundant svdvals;
   CLI exposes --fast-diag-every (default 10).
6. Right-censored plotting excludes t_npsd == -1 from averages and outputs PNG + PDF.

Test 7 (cross-track --phase smoke) gracefully skips when tinyacl.data.autocorr_streams
is not yet present in this worktree.
"""

from __future__ import annotations

import csv
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from tinyacl.algorithms.quant_rls import (
    StreamingRLSEngine,
    _solve_woodbury_gain,
    parse_precision_tier,
    quantize_bfp_q15,
    quantize_qx_y,
    sm_step_simulated,
    solve_joint_ridge_fp64,
    woodbury_step_simulated,
)
from tinyacl.utils.diagnostics import (
    CSV_COLUMNS,
    MilestoneTracker,
    diagnose_r_matrix,
    evaluate_classifier_metrics,
    fast_step_metrics,
)
import plot_phase_diagram
import run_stress_grid


class TestQuantRLSDiagnostics(unittest.TestCase):
    def test_quantize_qx_y_exact_modes(self) -> None:
        # Q0.15 saturates 10.0 to 1 - 2^-15
        x_big = torch.tensor([10.0, -10.0], dtype=torch.float64)
        q0_sat = quantize_qx_y(x_big, total_bits=16, frac_bits=15, rounding="rne", overflow="sat")
        self.assertAlmostEqual(float(q0_sat[0].item()), 1.0 - 2.0 ** -15, places=15)
        self.assertAlmostEqual(float(q0_sat[1].item()), -1.0, places=15)

        # Q3.12 wrap flips sign on 10.0 -> -6.0 (two's complement mod 16)
        q3_wrap = quantize_qx_y(torch.tensor([10.0], dtype=torch.float64), total_bits=16, frac_bits=12, rounding="rne", overflow="wrap")
        self.assertAlmostEqual(float(q3_wrap[0].item()), -6.0, places=12)

        # Rounding comparison on half-way tie and negative value (frac_bits=0, int range [-8, 7])
        x_tie = torch.tensor([2.5, 3.5, -1.3], dtype=torch.float64)
        r_rne = quantize_qx_y(x_tie, total_bits=4, frac_bits=0, rounding="rne", overflow="sat")
        r_trunc = quantize_qx_y(x_tie, total_bits=4, frac_bits=0, rounding="trunc", overflow="sat")
        r_floor = quantize_qx_y(x_tie, total_bits=4, frac_bits=0, rounding="floor", overflow="sat")
        self.assertEqual(r_rne.tolist(), [2.0, 4.0, -1.0])
        self.assertEqual(r_trunc.tolist(), [2.0, 3.0, -1.0])
        self.assertEqual(r_floor.tolist(), [2.0, 3.0, -2.0])

        # Non-finite preserved
        x_nf = torch.tensor([float("nan"), float("inf"), 1.0], dtype=torch.float64)
        q_nf = quantize_qx_y(x_nf, total_bits=16, frac_bits=12, rounding="rne", overflow="sat")
        self.assertTrue(math.isnan(float(q_nf[0].item())))
        self.assertTrue(math.isinf(float(q_nf[1].item())))
        self.assertAlmostEqual(float(q_nf[2].item()), 1.0, places=12)

    def test_quantize_bfp_q15_dynamic_range_and_exact_pow2(self) -> None:
        # Exact power of 2 (e.g. 8.0 and 16.0) must NOT saturate under floor(log2(max_abs)) + 1
        x_pow2 = torch.tensor([[8.0, -4.0], [0.5, 0.0]], dtype=torch.float64)
        q_pow2 = quantize_bfp_q15(x_pow2, rounding="rne", overflow="sat")
        self.assertTrue(torch.equal(q_pow2, x_pow2))

        # Matrix exceeding [-1, 1] does not saturate
        x_large = 10.0 * torch.eye(4, dtype=torch.float64)
        q_large = quantize_bfp_q15(x_large)
        self.assertGreater(float(q_large.max().item()), 9.99)
        self.assertLessEqual(float((q_large - x_large).abs().max().item()), 16.0 * 2.0 ** -15)

        # All-zero tensor returns exact zeros (no -inf/NaN)
        z = torch.zeros(3, 3, dtype=torch.float32)
        qz = quantize_bfp_q15(z)
        self.assertTrue(torch.isfinite(qz).all().item())
        self.assertEqual(float(qz.abs().max().item()), 0.0)
        self.assertEqual(qz.dtype, torch.float32)

    def test_parse_precision_tier_roundtrip(self) -> None:
        cases = {
            "fp64": ("fp64", torch.float64, "rne", "sat"),
            "fp32": ("fp32", torch.float32, "rne", "sat"),
            "fp16_fp32acc": ("fp16", torch.float32, "rne", "sat"),
            "bf16_fp32acc": ("bf16", torch.float32, "rne", "sat"),
            "fp16": ("fp16", torch.float16, "rne", "sat"),
            "bf16": ("bf16", torch.bfloat16, "rne", "sat"),
            "q7_8": ("qx_y", torch.float64, "rne", "sat"),
            "q3_12": ("qx_y", torch.float64, "rne", "sat"),
            "q1_14": ("qx_y", torch.float64, "rne", "sat"),
            "q0_15": ("qx_y", torch.float64, "rne", "sat"),
            "q16_15": ("qx_y", torch.float64, "rne", "sat"),
            "bfp_q15": ("bfp_q15", torch.float64, "rne", "sat"),
            "q3_12_trunc_sat": ("qx_y", torch.float64, "trunc", "sat"),
            "q3_12_rne_wrap": ("qx_y", torch.float64, "rne", "wrap"),
            "bfp_q15_floor_wrap": ("bfp_q15", torch.float64, "floor", "wrap"),
        }
        for name, (kind, cdtype, rnd, ovf) in cases.items():
            spec = parse_precision_tier(name)
            self.assertEqual(spec.storage_kind, kind, name)
            self.assertEqual(spec.compute_dtype, cdtype, name)
            self.assertEqual(spec.rounding, rnd, name)
            self.assertEqual(spec.overflow, ovf, name)
        with self.assertRaises(ValueError):
            parse_precision_tier("nonexistent_tier")

    def test_asymmetric_sm_and_woodbury_b_ge_2(self) -> None:
        g = torch.Generator().manual_seed(7)
        d, C, b = 10, 4, 3
        # Deliberately asymmetric R
        R = torch.eye(d, dtype=torch.float64) * 2.0 + torch.triu(torch.randn(d, d, generator=g, dtype=torch.float64) * 0.4, diagonal=1)
        W = torch.randn(d, C, generator=g, dtype=torch.float64)
        h = torch.randn(d, generator=g, dtype=torch.float64)
        y = torch.zeros(C, dtype=torch.float64)
        y[1] = 1.0

        # Rank-1 SM must keep u = R@h != v = h@R and preserve asymmetry when symmetrize=False
        self.assertGreater(float((R @ h - h @ R).norm().item()), 1e-2)
        R_asym, _, _ = sm_step_simulated(R, W, h, y, lambda t: t, compute_dtype=torch.float64, symmetrize=False, mode="naive")
        R_sym, _, _ = sm_step_simulated(R, W, h, y, lambda t: t, compute_dtype=torch.float64, symmetrize=True, mode="naive")
        self.assertGreater(float((R_asym - R_asym.T).norm().item()), 1e-2)
        self.assertLess(float((R_sym - R_sym.T).norm().item()), 1e-13)

        # Override #1: batched Woodbury b >= 2 under asymmetric R satisfies K @ S == U
        H = torch.randn(b, d, generator=g, dtype=torch.float64)
        Y = torch.zeros(b, C, dtype=torch.float64)
        Y[torch.arange(b), torch.tensor([0, 2, 1])] = 1.0
        U = R @ H.T
        V = H @ R
        S = torch.eye(b, dtype=torch.float64) + H @ U
        # Confirm S is genuinely asymmetric (distinguishes S.T solve from wrong S solve)
        self.assertGreater(float((S - S.T).norm().item()), 1e-2)

        K = _solve_woodbury_gain(S, U, compute_dtype=torch.float64)
        self.assertLess(float((K @ S - U).abs().max().item()), 1e-12)

        # Verify woodbury_step_simulated matches exact R - K @ V and W + K @ (Y - H @ W)
        R_ref = R - K @ V
        W_ref = W + K @ (Y - H @ W)
        R_out, W_out, _, _ = woodbury_step_simulated(R, W, H, Y, lambda t: t, compute_dtype=torch.float64, symmetrize=False, mode="naive")
        self.assertLess(float((R_out - R_ref).abs().max().item()), 1e-12)
        self.assertLess(float((W_out - W_ref).abs().max().item()), 1e-12)

        # Also verify low-precision fp16/bf16 solve path executes cleanly and preserves dtype
        K_fp16 = _solve_woodbury_gain(S.to(torch.float16), U.to(torch.float16), compute_dtype=torch.float16)
        self.assertEqual(K_fp16.dtype, torch.float16)
        self.assertTrue(torch.isfinite(K_fp16).all().item())

    def test_fp64_equivalence_and_info_matrix_nan_denom(self) -> None:
        g = torch.Generator().manual_seed(123)
        N, d, C, gamma = 160, 24, 5, 0.5
        H = torch.randn(N, d, generator=g, dtype=torch.float64)
        labels = torch.randint(0, C, (N,), generator=g)
        Y = torch.zeros(N, C, dtype=torch.float64)
        Y[torch.arange(N), labels] = 1.0

        R_o, W_o = solve_joint_ridge_fp64(H, Y, gamma)
        norm_Ro = float(torch.linalg.matrix_norm(R_o, ord="fro").item())
        norm_Wo = float(torch.linalg.matrix_norm(W_o, ord="fro").item())
        spec64 = parse_precision_tier("fp64")

        for mode, bs in (("naive", 1), ("naive", 8), ("joseph", 1), ("joseph", 8), ("info_matrix", 1), ("info_matrix", 8)):
            eng = StreamingRLSEngine(d, C, gamma, spec64, mode=mode, symmetrize=False, device="cpu")  # type: ignore[arg-type]
            for start in range(0, N, bs):
                denom_min, _ = eng.step_batch(H[start : start + bs], Y[start : start + bs])
                # Override #2: info_matrix MUST return denom_min == NaN
                if mode == "info_matrix":
                    self.assertTrue(math.isnan(denom_min))
                else:
                    self.assertTrue(math.isfinite(denom_min))
            R_e, W_e = eng.snapshot_R_W()
            rel_R = float(torch.linalg.matrix_norm(R_e - R_o, ord="fro").item()) / norm_Ro
            rel_W = float(torch.linalg.matrix_norm(W_e - W_o, ord="fro").item()) / norm_Wo
            self.assertLess(rel_R, 1e-11, f"{mode} b={bs} rel_R={rel_R}")
            self.assertLess(rel_W, 1e-11, f"{mode} b={bs} rel_W={rel_W}")

        # Dense Joseph cross-check against factored O(b d^2) Joseph on b=4
        R0 = torch.eye(d, dtype=torch.float64) * 1.3
        W0 = torch.zeros(d, C, dtype=torch.float64)
        Hb, Yb = H[:4], Y[:4]
        U = R0 @ Hb.T
        S = torch.eye(4, dtype=torch.float64) + Hb @ U
        K = torch.linalg.solve(S.T, U.T).T
        M = torch.eye(d, dtype=torch.float64) - K @ Hb
        R_dense = M @ R0 @ M.T + K @ K.T
        R_fact, _, _, _ = woodbury_step_simulated(R0, W0, Hb, Yb, lambda t: t, compute_dtype=torch.float64, mode="joseph")
        self.assertLess(float((R_fact - R_dense).abs().max().item()), 1e-12)

    def test_diagnostics_milestones_and_overrides_4_5_6(self) -> None:
        # Override #5: diagnose_r_matrix promotes fp16 to fp64, computes cond_2 from |eigvals| (inf on singular)
        R_sing = torch.tensor([[2.0, 0.0], [0.0, 0.0]], dtype=torch.float16)
        R_o = torch.eye(2, dtype=torch.float64)
        W = torch.zeros(2, 2, dtype=torch.float16)
        W_o = torch.zeros(2, 2, dtype=torch.float64)
        diag_s = diagnose_r_matrix(R_sing, R_o, W, W_o, denom_min_window=1.0)
        self.assertTrue(math.isinf(float(diag_s["cond_2"])))
        self.assertEqual(int(diag_s["chol_ok"]), 0)

        # Negative eigenvalue + asymmetry detection
        R_bad = torch.tensor([[1.0, 0.5], [0.0, -0.2]], dtype=torch.bfloat16)
        diag_b = diagnose_r_matrix(R_bad, R_o, W, W_o, denom_min_window=0.5)
        self.assertEqual(int(diag_b["chol_ok"]), 0)
        self.assertLess(float(diag_b["lam_min"]), 0.0)
        self.assertGreater(float(diag_b["sym_err"]), 1e-3)
        self.assertGreater(float(diag_b["cond_2"]), 1.0)

        # Non-finite detection
        R_nan = torch.tensor([[float("nan"), 0.0], [0.0, 1.0]], dtype=torch.float32)
        is_fin, sym_e, min_d = fast_step_metrics(R_nan, compute_sym_err=False)
        self.assertFalse(is_fin)
        self.assertTrue(math.isnan(sym_e))
        self.assertTrue(math.isnan(min_d))
        diag_nf = diagnose_r_matrix(R_nan, R_o, W, W_o, denom_min_window=float("nan"))
        self.assertFalse(bool(diag_nf["finite"]))

        # Override #2: MilestoneTracker skips NaN denom_min (no false collapse, no NaN min_denom poisoning)
        tracker = MilestoneTracker()
        tracker.update_step(1, is_finite=True, sym_err=0.0, min_diag=1.0, denom_min=float("nan"))
        tracker.update_step(2, is_finite=True, sym_err=2e-3, min_diag=1.0, denom_min=float("nan"))
        self.assertEqual(tracker.t_collapse, -1)
        self.assertEqual(tracker.t_asym, 2)
        summary = tracker.to_summary_dict({
            "run_id": "t1", "seed": 42, "d_proj": 8, "gamma": 1.0,
            "stream_type": "iid", "stream_param": 0.0, "batch_size": 1,
            "precision_tier": "fp32", "mode": "info_matrix", "symmetrize": 0,
        })
        self.assertEqual(tuple(summary.keys()), CSV_COLUMNS)
        self.assertTrue(math.isnan(float(summary["min_denom"])))

        # Finite denom_min still updates min_denom and triggers collapse when <= 0
        tracker.update_step(3, is_finite=True, sym_err=0.0, min_diag=1.0, denom_min=0.5)
        self.assertAlmostEqual(tracker.min_denom, 0.5)
        tracker.update_step(4, is_finite=True, sym_err=0.0, min_diag=1.0, denom_min=-0.1)
        self.assertEqual(tracker.t_collapse, 4)

        # evaluate_classifier_metrics sanity check
        best_c = np.zeros(2, dtype=np.float64)
        cls_m = evaluate_classifier_metrics(
            torch.eye(2, dtype=torch.float64), torch.eye(2, dtype=torch.float64),
            torch.eye(2, dtype=torch.float64), torch.tensor([0, 1]), 2, best_c,
        )
        self.assertAlmostEqual(cls_m["acc"], 100.0)
        self.assertAlmostEqual(cls_m["delta_pi"], 0.0)

        # Override #4: Phase 3 includes gamma=1.0 control (q3_12 vs q3_12_rne_wrap)
        p3_args = run_stress_grid.parse_args(["--phase", "3", "--p3-gamma", "0.1"])
        self.assertEqual(p3_args.fast_diag_every, 10)  # Override #5 CLI default
        p3_jobs = run_stress_grid.build_phase3_jobs(p3_args, gamma_star=0.1)
        g1_tiers = {j.precision_tier for j in p3_jobs if abs(j.gamma - 1.0) < 1e-9}
        self.assertIn("q3_12", g1_tiers)
        self.assertIn("q3_12_rne_wrap", g1_tiers)

        # Override #6: right-censored summarization excludes -1 and plotter emits PNG + PDF
        k, n, rate, c_mean, c_med = plot_phase_diagram.summarize_right_censored([-1, 100, 300])
        self.assertEqual((k, n), (2, 3))
        self.assertAlmostEqual(rate, 2.0 / 3.0)
        self.assertAlmostEqual(c_mean, 200.0)
        self.assertAlmostEqual(c_med, 200.0)
        # Step-0 wrap/failure (t_npsd == 0) MUST count as collapsed, not right-censored
        kz, nz, rz, mz, mdz = plot_phase_diagram.summarize_right_censored([-1, 0, 200])
        self.assertEqual((kz, nz), (2, 3))
        self.assertAlmostEqual(rz, 2.0 / 3.0)
        self.assertAlmostEqual(mz, 100.0)
        self.assertAlmostEqual(mdz, 100.0)
        k0, n0, r0, m0, md0 = plot_phase_diagram.summarize_right_censored([-1, -1])
        self.assertEqual((k0, n0, r0), (0, 2, 0.0))
        self.assertTrue(math.isnan(m0) and math.isnan(md0))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            csv_p = tmp_p / "results_grid.csv"
            fig_d = tmp_p / "figs"
            sample_rows = [
                # Phase 2 mock rows with right-censored -1 and collapsed positive steps
                {"run_id": "p2_1", "seed": 42, "d_proj": 64, "gamma": 1.0, "stream_type": "markov_burst", "stream_param": 0.1, "batch_size": 1, "precision_tier": "fp32", "mode": "naive", "symmetrize": 0, "final_acc": 80.0, "delta_pi": 0.1, "max_cond2": 10.0, "min_lam": 0.1, "max_sym_err": 0.0, "min_denom": 1.0, "t_asym": -1, "t_npsd": -1, "t_acc_drop": -1, "t_collapse": -1, "finite_ok": 1},
                {"run_id": "p2_2", "seed": 101, "d_proj": 64, "gamma": 1.0, "stream_type": "markov_burst", "stream_param": 0.1, "batch_size": 1, "precision_tier": "fp32", "mode": "naive", "symmetrize": 0, "final_acc": 80.0, "delta_pi": 0.2, "max_cond2": 10.0, "min_lam": 0.1, "max_sym_err": 0.0, "min_denom": 1.0, "t_asym": -1, "t_npsd": -1, "t_acc_drop": -1, "t_collapse": -1, "finite_ok": 1},
                {"run_id": "p2_3", "seed": 42, "d_proj": 64, "gamma": 1.0, "stream_type": "markov_burst", "stream_param": 0.99, "batch_size": 1, "precision_tier": "q3_12", "mode": "naive", "symmetrize": 0, "final_acc": 50.0, "delta_pi": 1.5, "max_cond2": 1e4, "min_lam": -0.1, "max_sym_err": 0.02, "min_denom": 0.1, "t_asym": 50, "t_npsd": 200, "t_acc_drop": -1, "t_collapse": -1, "finite_ok": 1},
                {"run_id": "p2_4", "seed": 101, "d_proj": 64, "gamma": 1.0, "stream_type": "markov_burst", "stream_param": 0.99, "batch_size": 1, "precision_tier": "q3_12", "mode": "naive", "symmetrize": 0, "final_acc": 20.0, "delta_pi": 12.0, "max_cond2": 1e5, "min_lam": -0.5, "max_sym_err": 0.05, "min_denom": 0.05, "t_asym": 40, "t_npsd": 100, "t_acc_drop": 150, "t_collapse": 250, "finite_ok": 1},
                # Phase 3 multi-gamma rounding/overflow control rows
                {"run_id": "p3_g01_sat", "seed": 42, "d_proj": 64, "gamma": 0.1, "stream_type": "markov_burst", "stream_param": 0.99, "batch_size": 1, "precision_tier": "q3_12", "mode": "naive", "symmetrize": 0, "final_acc": 60.0, "delta_pi": 5.0, "max_cond2": 1e3, "min_lam": 0.01, "max_sym_err": 0.0, "min_denom": 1.0, "t_asym": -1, "t_npsd": -1, "t_acc_drop": 200, "t_collapse": -1, "finite_ok": 1},
                {"run_id": "p3_g01_wrap", "seed": 42, "d_proj": 64, "gamma": 0.1, "stream_type": "markov_burst", "stream_param": 0.99, "batch_size": 1, "precision_tier": "q3_12_rne_wrap", "mode": "naive", "symmetrize": 0, "final_acc": 10.0, "delta_pi": 60.0, "max_cond2": 1e6, "min_lam": -6.0, "max_sym_err": 0.0, "min_denom": -1.0, "t_asym": -1, "t_npsd": 0, "t_acc_drop": 100, "t_collapse": 0, "finite_ok": 1},
                {"run_id": "p3_g1_sat", "seed": 42, "d_proj": 64, "gamma": 1.0, "stream_type": "markov_burst", "stream_param": 0.99, "batch_size": 1, "precision_tier": "q3_12", "mode": "naive", "symmetrize": 0, "final_acc": 75.0, "delta_pi": 1.0, "max_cond2": 100.0, "min_lam": 0.1, "max_sym_err": 0.0, "min_denom": 1.0, "t_asym": -1, "t_npsd": -1, "t_acc_drop": -1, "t_collapse": -1, "finite_ok": 1},
                {"run_id": "p3_g1_wrap", "seed": 42, "d_proj": 64, "gamma": 1.0, "stream_type": "markov_burst", "stream_param": 0.99, "batch_size": 1, "precision_tier": "q3_12_rne_wrap", "mode": "naive", "symmetrize": 0, "final_acc": 74.0, "delta_pi": 1.2, "max_cond2": 100.0, "min_lam": 0.1, "max_sym_err": 0.0, "min_denom": 1.0, "t_asym": -1, "t_npsd": -1, "t_acc_drop": -1, "t_collapse": -1, "finite_ok": 1},
            ]
            with csv_p.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(CSV_COLUMNS))
                w.writeheader()
                w.writerows(sample_rows)
            rc = plot_phase_diagram.main(["--csv", str(csv_p), "--out-dir", str(fig_d), "--dpi", "120"])
            self.assertEqual(rc, 0)
            for stem in ("fig_phase2_collapse_phase_markov_burst", "fig_phase3_rounding_overflow"):
                self.assertGreater((fig_d / f"{stem}.png").stat().st_size, 0)
                self.assertGreater((fig_d / f"{stem}.pdf").stat().st_size, 0)

    def test_csv_schema_and_end_to_end_smoke_with_plot(self) -> None:
        try:
            import tinyacl.data.autocorr_streams  # noqa: F401
        except ImportError:
            self.skipTest("Cross-track module tinyacl.data.autocorr_streams not present yet.")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            cache_p = tmp_p / "mv2_tiny_synthetic_seed42.pt"
            csv_p = tmp_p / "results_grid.csv"
            traj_d = tmp_p / "trajectories"
            fig_d = tmp_p / "figures"

            # Create synthetic cache matching CONTRACT.md §2
            g = torch.Generator().manual_seed(42)
            torch.save(
                {
                    "Z_train": torch.nn.functional.normalize(torch.randn(400, 32, generator=g), dim=1),
                    "y_train": torch.randint(0, 10, (400,), generator=g, dtype=torch.long),
                    "Z_test": torch.nn.functional.normalize(torch.randn(100, 32, generator=g), dim=1),
                    "y_test": torch.randint(0, 10, (100,), generator=g, dtype=torch.long),
                    "num_classes": 10,
                    "seed": 42,
                },
                cache_p,
            )

            proc_run = subprocess.run(
                [
                    sys.executable,
                    str(_SCRIPTS_DIR / "run_stress_grid.py"),
                    "--phase", "smoke",
                    "--cache-path", str(cache_p),
                    "--out-csv", str(csv_p),
                    "--traj-dir", str(traj_d),
                    "--device", "cpu",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_run.returncode, 0, msg=proc_run.stderr)

            with csv_p.open("r", encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                header = next(reader)
                rows = list(reader)
            self.assertEqual(tuple(header), CSV_COLUMNS)
            self.assertGreaterEqual(len(rows), 10)

            proc_plot = subprocess.run(
                [
                    sys.executable,
                    str(_SCRIPTS_DIR / "plot_phase_diagram.py"),
                    "--csv", str(csv_p),
                    "--traj-dir", str(traj_d),
                    "--out-dir", str(fig_d),
                    "--dpi", "120",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_plot.returncode, 0, msg=proc_plot.stderr)
            pngs = list(fig_d.glob("*.png"))
            pdfs = list(fig_d.glob("*.pdf"))
            self.assertTrue(pngs and all(p.stat().st_size > 0 for p in pngs))
            self.assertTrue(pdfs and all(p.stat().st_size > 0 for p in pdfs))


if __name__ == "__main__":
    unittest.main()
