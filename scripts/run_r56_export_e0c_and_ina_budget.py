"""Gate R56-A4/A6 Helper: Export E0c Subtraction-vs-Welford CSV & Compute INA219 Uncertainty Budget.

Outputs:
  - `results_summary/e0c_subtraction_vs_welford_summary.csv` (git-tracked summary of local E0c runs)
  - `results_summary/r56_ina219_uncertainty_budget.csv` (Type-A sampling + Type-B instrument uncertainty)
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results_summary"
LOGS = ROOT / "docs" / "logs"


def export_e0c() -> None:
    e0c_root = ROOT / "results" / "e0c_adaptive_shrinkage"
    rows_out = []
    for p in sorted(e0c_root.glob("*/e0c_adaptive_shrinkage.csv")):
        run_id = p.parent.name
        with p.open("r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["label"] in ("subtract_lda_a=1e-4 (BUG!)", "welford_lda_a=1e-4"):
                    rows_out.append({
                        "run_id": run_id,
                        "protocol": r["protocol"],
                        "order": r["order"],
                        "variant": "within_subtract" if "subtract" in r["label"] else "within_direct_welford",
                        "state_prec": r["state_prec"],
                        "alpha_eff": r["alpha_eff"],
                        "aia": r["aia"],
                        "last_acc": r["last_acc"],
                        "forgetting": r["forgetting"],
                        "cond": r["cond"],
                        "chol_fail": r["chol_fail"],
                    })
    out_csv = SUMMARY / "e0c_subtraction_vs_welford_summary.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    print(f"[e0c] Exported {len(rows_out)} rows -> {out_csv}")
    sub_f = sum(int(r["chol_fail"].split("/")[0]) for r in rows_out if r["variant"] == "within_subtract")
    sub_t = sum(int(r["chol_fail"].split("/")[1]) for r in rows_out if r["variant"] == "within_subtract")
    wel_f = sum(int(r["chol_fail"].split("/")[0]) for r in rows_out if r["variant"] == "within_direct_welford")
    wel_t = sum(int(r["chol_fail"].split("/")[1]) for r in rows_out if r["variant"] == "within_direct_welford")
    print(f"[e0c] Totals across all {len(rows_out)//2} tracks: within_subtract={sub_f}/{sub_t}, within_direct_welford={wel_f}/{wel_t}")
    for r in rows_out:
        print(f"  {r['run_id']:42s} {r['protocol']:9s} {r['variant']:22s} last={r['last_acc']:>6s} cond={r['cond']:>6s} fail={r['chol_fail']}")


def compute_ina219_budget() -> None:
    pat = re.compile(
        r"\[INA219\s+(\S+)\]\s+dur=(\d+)\s+ms\s+\|\s+N=(\d+)\s+\|\s+V=([\d.]+)\s+V\s+\|\s+"
        r"I=([\d.]+)\+/-([\d.]+)\s+mA\s+\|\s+P=([\d.]+)\s+mW\s+\|\s+E_tot=([\d.]+)\s+mJ"
    )
    # Exact DWT durations (ms) and op counts from F412 serial logs
    stage_meta = {
        "f412_d179_q7_e7_ina219_raw_20261218.log": {
            "config": "stage1_d179_q7",
            "windows": {
                "W1_IDLE_WFI": ("IDLE_WFI", 2999.7, 1),
                "W2_IDLE_SPIN": ("IDLE_SPIN", 2999.7, 1),
                "W3_SAMPLE_UPDATE": ("SAMPLE_UPDATE", 23.83 * 500, 500),
                "W4_BATCH_UPDATE_48": ("BATCH_UPDATE_48", 2.90 * 2400, 2400),
                "W5_CONSOLIDATE": ("CONSOLIDATE", 355.2 * 20, 20),
                "W6_PREDICT_HEAD_XIP": ("PREDICT_HEAD_XIP", 0.776 * 2000, 2000),
                "W7_FLASH_AB_COMMIT": ("FLASH_AB_COMMIT", 1878.2 * 4, 4),
            },
        },
        "f412_d192_q7_e7_ina219_raw_20261218.log": {
            "config": "stage1_d192_q7",
            "windows": {
                "W1_IDLE_WFI": ("IDLE_WFI", 2999.7, 1),
                "W2_IDLE_SPIN": ("IDLE_SPIN", 2999.7, 1),
                "W3_SAMPLE_UPDATE": ("SAMPLE_UPDATE", 27.40 * 500, 500),
                "W4_BATCH_UPDATE_48": ("BATCH_UPDATE_48", 3.50 * 2400, 2400),
                "W5_CONSOLIDATE": ("CONSOLIDATE", 392.1 * 20, 20),
                "W6_PREDICT_HEAD_XIP": ("PREDICT_HEAD_XIP", 0.830 * 2000, 2000),
                "W7_FLASH_AB_COMMIT": ("FLASH_AB_COMMIT", 2992.0 * 4, 4),
            },
        },
        "f412_d192_q15_e7_ina219_raw_20261218.log": {
            "config": "stage1_d192_q15",
            "windows": {
                "W1_IDLE_WFI": ("IDLE_WFI", 2999.7, 1),
                "W2_IDLE_SPIN": ("IDLE_SPIN", 2999.7, 1),
                "W3_SAMPLE_UPDATE": ("SAMPLE_UPDATE", 27.40 * 500, 500),
                "W4_BATCH_UPDATE_48": ("BATCH_UPDATE_48", 3.32 * 2400, 2400),
                "W5_CONSOLIDATE": ("CONSOLIDATE", 387.5 * 20, 20),
                "W6_PREDICT_HEAD_XIP": ("PREDICT_HEAD_XIP", 0.8312 * 2000, 2000),
                "W7_FLASH_AB_COMMIT": ("FLASH_AB_COMMIT", 3052.24 * 4, 4),
            },
        },
        "f412_stage2_e2e_ina219_raw_20261218.log": {
            "config": "stage2_e2e_d192_q15",
            "windows": {
                "W1_IDLE_WFI": ("E2E_W1_IDLE_WFI", 2999.65, 1),
                "W2_IDLE_SPIN": ("E2E_W2_BACKBONE_ONLY", 8855.02, 30),
                "W3_SAMPLE_UPDATE": ("E2E_W3_E2E_PREDICT", 8878.34, 30),
                "W4_BATCH_UPDATE_48": ("E2E_W4_E2E_SAMPLE_UPDATE", 6451.15, 20),
                "W5_CONSOLIDATE": ("E2E_W5_MICROBENCH_48FWD", 17479.07, 1),
            },
        },
    }

    # Uncalibrated INA219 Type-B components (1-sigma rectangular -> /sqrt(3)):
    #   - INA219 ADC/PGA gain error: +/-0.5% (TI SBOS448G)
    #   - External R_shunt (0.100 Ohm) nominal tolerance: +/-1.0% (typical 1% SMD shunt)
    #   - Current LSB quantization: 0.1 mA / sqrt(12) = 0.0289 mA
    #   - Bus voltage error: +/-0.2% (TI SBOS448G)
    #   - DWT clock calibration residual: +/-0.04%
    u_gain = 0.005 / math.sqrt(3.0)
    u_shunt = 0.010 / math.sqrt(3.0)
    u_vbus = 0.002 / math.sqrt(3.0)
    u_clk = 0.0004 / math.sqrt(3.0)
    u_lsb_ma = 0.1 / math.sqrt(12.0)

    out_rows = []
    print("\n=== INA219 Single-Capture Uncertainty Budget (Type-A SE + Type-B Uncalibrated Instrument) ===")
    for fn, meta in stage_meta.items():
        txt = (LOGS / fn).read_text(encoding="utf-8")
        p_wfi = None
        u_p_wfi = None
        for m in pat.finditer(txt):
            wn = m.group(1)
            if wn not in meta["windows"]:
                continue
            label, dwt_ms, ops = meta["windows"][wn]
            N = int(m.group(3))
            V = float(m.group(4))
            I = float(m.group(5))
            sd_I = float(m.group(6))
            P = float(m.group(7))

            se_I = sd_I / math.sqrt(N)
            # Relative 1-sigma Type-A (within-window sampling) and Type-B (instrument)
            u_stat_rel = se_I / I
            u_sys_rel = math.sqrt(u_gain**2 + u_shunt**2 + u_vbus**2 + u_clk**2 + (u_lsb_ma / I) ** 2)
            u_comb_rel = math.sqrt(u_stat_rel**2 + u_sys_rel**2)

            e_tot_op_mj = (P * (dwt_ms / 1000.0)) / float(ops)
            ci95_stat_mj = 1.96 * u_stat_rel * e_tot_op_mj
            ci95_comb_mj = 1.96 * u_comb_rel * e_tot_op_mj

            if p_wfi is None:
                p_wfi = P
                u_p_wfi = P * u_comb_rel

            e_dyn_op_mj = ((P - p_wfi) * (dwt_ms / 1000.0)) / float(ops) if label != meta["windows"]["W1_IDLE_WFI"][0] else 0.0
            u_p_cur = P * u_comb_rel
            ci95_dyn_mj = (
                1.96 * math.sqrt(u_p_cur**2 + u_p_wfi**2) * (dwt_ms / 1000.0) / float(ops)
                if e_dyn_op_mj > 0
                else 0.0
            )

            out_rows.append({
                "config": meta["config"],
                "window": label,
                "n_ina_samples": N,
                "ops": ops,
                "t_dwt_op_ms": round(dwt_ms / ops, 4),
                "mean_i_ma": round(I, 3),
                "std_i_ma": round(sd_I, 3),
                "se_i_ma": round(se_I, 4),
                "mean_p_mw": round(P, 3),
                "e_tot_op_mj": round(e_tot_op_mj, 5),
                "ci95_stat_pct": round(100.0 * 1.96 * u_stat_rel, 2),
                "ci95_comb_pct": round(100.0 * 1.96 * u_comb_rel, 2),
                "ci95_comb_op_mj": round(ci95_comb_mj, 5),
                "e_dyn_op_mj": round(e_dyn_op_mj, 5),
                "ci95_dyn_op_mj": round(ci95_dyn_mj, 5),
            })
            print(
                f"  [{meta['config']:19s}] {label:25s} | P={P:6.2f}mW | E_tot={e_tot_op_mj:9.4f} +/- {ci95_comb_mj:7.4f} mJ "
                f"(stat={100*1.96*u_stat_rel:4.2f}%, comb95={100*1.96*u_comb_rel:4.2f}%)"
            )

    # Also compute explicit difference uncertainties for Stage 2 W3 - W2 and W5 - 48*W2
    s2 = {r["window"]: r for r in out_rows if r["config"] == "stage2_e2e_d192_q15"}
    w2, w3, w5 = s2["E2E_W2_BACKBONE_ONLY"], s2["E2E_W3_E2E_PREDICT"], s2["E2E_W5_MICROBENCH_48FWD"]
    d_e32 = w3["e_tot_op_mj"] - w2["e_tot_op_mj"]
    # For W3 - W2 on the SAME meter/shunt, common-mode gain/shunt mostly cancels, leaving stat95 + LSB!
    u_diff32_stat = math.sqrt((w3["ci95_stat_pct"] / 100 * w3["e_tot_op_mj"]) ** 2 + (w2["ci95_stat_pct"] / 100 * w2["e_tot_op_mj"]) ** 2)
    u_diff32_comb = math.sqrt(w3["ci95_comb_op_mj"] ** 2 + w2["ci95_comb_op_mj"] ** 2)
    d_t32 = w3["t_dwt_op_ms"] - w2["t_dwt_op_ms"]
    p_implied = d_e32 / (d_t32 / 1000.0)
    print(f"\n  [Stage 2 W3 - W2 Diagnostic] dE = {d_e32:+.4f} mJ +/- {u_diff32_stat:.4f} mJ (stat 95% CI) / +/- {u_diff32_comb:.4f} mJ (comb 95% CI)")
    print(f"    -> Implied marginal power = {p_implied:.1f} mW (exceeds full-chip active power ~75-105 mW -> below resolution!)")
    res_w5 = w5["e_tot_op_mj"] - 48.0 * w2["e_tot_op_mj"]
    u_res_w5_stat = math.sqrt((w5["ci95_stat_pct"] / 100 * w5["e_tot_op_mj"]) ** 2 + (48.0 * w2["ci95_stat_pct"] / 100 * w2["e_tot_op_mj"]) ** 2)
    print(f"  [Stage 2 W5 - 48*W2 Residual] dE = {res_w5:.2f} mJ +/- {u_res_w5_stat:.2f} mJ (stat 95% CI, {100*u_res_w5_stat/res_w5:.1f}%) vs S1 sum 199.22 mJ")

    out_ina = SUMMARY / "r56_ina219_uncertainty_budget.csv"
    with out_ina.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"[INA219] Saved budget -> {out_ina}")


if __name__ == "__main__":
    export_e0c()
    compute_ina219_budget()
