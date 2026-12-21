"""Summarize Gate R56-C2 / R3-C / R56-C4 NUCLEO-F412ZG + INA219 Repeat Hardware Measurements.

Parses verbatim F412ZG DWT logs and H7A3ZI-Q INA219 logs across independent cold-reset runs:
  - D=192 Q15/Q15 Stage 1 (7 windows x 3 independent runs)
  - D=192 Q15/Q15 Stage 2 E2E (5 windows x 3 independent runs)
  - D=192 Q7/Q7 Stage 1 Single-Sector (7 windows x 1 run)
  - D=192 Dense Deep SLDA Q15/Q15 Baseline (4 windows x 3 independent runs)

Computes exact DWT-calibrated energy E_tot = P_mean(mW) * dur_DWT(s) / ops, run-level mean ± SD,
run-level CV (%), and combined 95% uncertainty (Type-A run SD + Type-B INA219 0.5% gain / 1.0% shunt /
0.1 mA LSB / 0.2% V_bus / 0.04% clock) and exports `results_summary/r56_f412_ina219_repeat_summary.csv`.
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOGS = ROOT / "docs" / "logs"

# INA219 Type-B systematic fractional standard uncertainties (rectangular -> / sqrt(3))
U_GAIN_REL = 0.005 / math.sqrt(3.0)
U_SHUNT_REL = 0.010 / math.sqrt(3.0)
U_VBUS_REL = 0.002 / math.sqrt(3.0)
U_CLK_REL = 0.0004 / math.sqrt(3.0)


def parse_runs(text: str) -> List[str]:
    parts = re.split(r"=+\s*\[REPEAT RUN \d+/\d+[^\]]*\]\s*=+", text)
    return [p for p in parts[1:] if p.strip()]


def parse_ina_windows(run_txt: str) -> List[Dict[str, float]]:
    pat = re.compile(
        r"\[INA219\s+(\S+)\]\s+dur=(\d+)\s+ms\s+\|\s+N=(\d+)\s+\|\s+V=([\d.]+)\s+V\s+\|\s+"
        r"I=([\d.]+)\+/-([\d.]+)\s+mA\s+\|\s+P=([\d.]+)\s+mW\s+\|\s+E_tot=([\d.]+)\s+mJ"
    )
    out = []
    for m in pat.finditer(run_txt):
        out.append({
            "ina_label": m.group(1),
            "ina_dur_ms": float(m.group(2)),
            "n_samp": int(m.group(3)),
            "v_bus": float(m.group(4)),
            "i_ma": float(m.group(5)),
            "i_sd_ma": float(m.group(6)),
            "p_mw": float(m.group(7)),
            "ina_e_mj": float(m.group(8)),
        })
    return out


def parse_f4_durs(run_txt: str, patterns: List[Tuple[str, str, int]]) -> List[Dict[str, object]]:
    out = []
    for wname, pat_s, ops in patterns:
        m = re.search(pat_s, run_txt)
        if not m:
            raise RuntimeError(f"Could not find DWT duration for {wname} using {pat_s}")
        out.append({"window": wname, "dwt_dur_ms": float(m.group(1)), "ops": ops})
    return out


def combined_u95_frac(i_ma: float, n_samp: int, i_sd_ma: float, run_vals: List[float]) -> Tuple[float, float]:
    """Return (run_cv_pct, combined_u95_rel_frac)."""
    # Type-A within-window sampling SE + across-run SE (if n_runs >= 2)
    se_within_rel = (i_sd_ma / math.sqrt(max(n_samp, 1))) / max(i_ma, 1e-6)
    u_lsb_rel = (0.1 / math.sqrt(12.0)) / max(i_ma, 1e-6)
    if len(run_vals) >= 2:
        sd_run = float(np.std(run_vals, ddof=1))
        mean_run = float(np.mean(run_vals))
        cv_pct = 100.0 * sd_run / max(mean_run, 1e-9)
        se_run_rel = (sd_run / math.sqrt(len(run_vals))) / max(mean_run, 1e-9)
    else:
        cv_pct = 0.0
        se_run_rel = 0.0
    u_c = math.sqrt(
        se_within_rel ** 2 + se_run_rel ** 2 + u_lsb_rel ** 2 +
        U_GAIN_REL ** 2 + U_SHUNT_REL ** 2 + U_VBUS_REL ** 2 + U_CLK_REL ** 2
    )
    return cv_pct, 1.96 * u_c


def process_suite(
    suite_name: str,
    f4_log: Path,
    ina_log: Path,
    patterns: List[Tuple[str, str, int]],
) -> List[Dict[str, object]]:
    f4_runs = parse_runs(f4_log.read_text(encoding="utf-8", errors="replace"))
    ina_runs = parse_runs(ina_log.read_text(encoding="utf-8", errors="replace"))
    assert len(f4_runs) == len(ina_runs) and len(f4_runs) >= 1, f"Run count mismatch for {suite_name}: {len(f4_runs)} vs {len(ina_runs)}"

    per_win: Dict[str, List[Dict[str, float]]] = {p[0]: [] for p in patterns}
    for fr, ir in zip(f4_runs, ina_runs):
        durs = parse_f4_durs(fr, patterns)
        inas = parse_ina_windows(ir)
        assert len(inas) >= len(durs), f"{suite_name}: INA windows {len(inas)} < DWT windows {len(durs)}"
        p_wfi = inas[0]["p_mw"]
        for d, w in zip(durs, inas[:len(durs)]):
            ops = int(d["ops"])
            dur_ms = float(d["dwt_dur_ms"])
            e_tot_op_mj = (w["p_mw"] * (dur_ms / 1000.0)) / ops
            e_dyn_op_mj = ((w["p_mw"] - p_wfi) * (dur_ms / 1000.0)) / ops
            per_win[str(d["window"])].append({
                "dur_op_ms": dur_ms / ops,
                "p_mw": w["p_mw"],
                "i_ma": w["i_ma"],
                "i_sd_ma": w["i_sd_ma"],
                "n_samp": w["n_samp"],
                "e_tot_op_mj": e_tot_op_mj,
                "e_dyn_op_mj": e_dyn_op_mj,
            })

    rows: List[Dict[str, object]] = []
    for wname, _, ops in patterns:
        recs = per_win[wname]
        p_vals = [r["p_mw"] for r in recs]
        t_vals = [r["dur_op_ms"] for r in recs]
        e_vals = [r["e_tot_op_mj"] for r in recs]
        ed_vals = [r["e_dyn_op_mj"] for r in recs]
        cv_pct, u95_rel = combined_u95_frac(
            float(np.mean([r["i_ma"] for r in recs])),
            int(np.mean([r["n_samp"] for r in recs])),
            float(np.mean([r["i_sd_ma"] for r in recs])),
            e_vals,
        )
        e_mean = float(np.mean(e_vals))
        e_sd = float(np.std(e_vals, ddof=1)) if len(e_vals) >= 2 else 0.0
        ed_mean = float(np.mean(ed_vals))
        rows.append({
            "suite": suite_name,
            "window": wname,
            "n_runs": len(recs),
            "ops_per_win": ops,
            "dwt_ms_per_op_mean": round(float(np.mean(t_vals)), 4),
            "dwt_ms_per_op_sd": round(float(np.std(t_vals, ddof=1)) if len(t_vals) >= 2 else 0.0, 4),
            "power_mw_mean": round(float(np.mean(p_vals)), 3),
            "power_mw_sd": round(float(np.std(p_vals, ddof=1)) if len(p_vals) >= 2 else 0.0, 3),
            "e_tot_mj_per_op_mean": round(e_mean, 6),
            "e_tot_mj_per_op_sd": round(e_sd, 6),
            "e_tot_run_cv_pct": round(cv_pct, 3),
            "e_tot_u95_mj": round(e_mean * u95_rel, 6),
            "e_dyn_mj_per_op_mean": round(ed_mean, 6),
        })
    return rows


def main() -> int:
    stage1_pats = [
        ("W1_IDLE_WFI",         r"\[E7_W1_END\]\s+IDLE_WFI\s+\|\s+dur=([\d.]+)\s+ms", 1),
        ("W2_IDLE_SPIN",        r"\[E7_W2_END\]\s+IDLE_SPIN\s+\|\s+dur=([\d.]+)\s+ms", 1),
        ("W3_SAMPLE_UPDATE",    r"\[E7_W3_END\]\s+SAMPLE_UPDATE\s+\|\s+N=500\s+\|\s+dur=([\d.]+)\s+ms", 500),
        ("W4_BATCH_UPDATE_48",  r"\[E7_W4_END\]\s+BATCH_UPDATE\s+\|\s+batches=50\s+\|\s+dur=([\d.]+)\s+ms", 2400),
        ("W5_CONSOLIDATE",      r"\[E7_W5_END\]\s+CONSOLIDATE_COMPUTE\s+\|\s+N=20\s+\|\s+dur=([\d.]+)\s+ms", 20),
        ("W6_PREDICT_HEAD_XIP", r"\[E7_W6_END\]\s+PREDICT_HEAD_XIP\s+\|\s+N=2000\s+\|\s+dur=([\d.]+)\s+ms", 2000),
        ("W7_FLASH_AB_COMMIT",  r"\[E7_W7_END\]\s+FLASH_AB_COMMIT\s+\|\s+N=4\s+\|\s+dur=([\d.]+)\s+ms", 4),
    ]
    stage2_pats = [
        ("W1_IDLE_WFI",            r"\[E2E_W1_END\]\s+IDLE_WFI\s+\|\s+dur=([\d.]+)\s+ms", 1),
        ("W2_BACKBONE_ONLY",       r"\[E2E_W2_END\]\s+BACKBONE_ONLY\s+\|\s+N=30\s+\|\s+dur=([\d.]+)\s+ms", 30),
        ("W3_E2E_PREDICT",         r"\[E2E_W3_END\]\s+E2E_PREDICT\s+\|\s+N=30\s+\|\s+dur=([\d.]+)\s+ms", 30),
        ("W4_E2E_SAMPLE_UPDATE",   r"\[E2E_W4_END\]\s+E2E_SAMPLE_UPDATE\s+\|\s+N=20\s+\|\s+dur=([\d.]+)\s+ms", 20),
        ("W5_E2E_MICROBENCH_48FWD", r"\[E2E_W5_END\]\s+E2E_MICROBENCH_48FWD\s+\|\s+dur=([\d.]+)\s+ms", 1),
    ]
    dense_pats = [
        ("W1_IDLE_WFI",        r"\[DENSE_W1_END\]\s+IDLE_WFI\s+\|\s+dur=([\d.]+)\s+ms", 1),
        ("W2_SAMPLE_UPDATE",   r"\[Dense DWT\]\s+sample_update\s+=\s+[\d.]+\s+ms\s+\(\d+\s+cyc\s+\|\s+N=200\s+dur=([\d.]+)\s+ms\)", 200),
        ("W3_BATCH_UPDATE_48", r"\[Dense DWT\]\s+batch_update\(48\)=\s+[\d.]+\s+ms\s+\(\d+\s+cyc\s+\|\s+[\d.]+\s+ms/sample\s+\|\s+N=40\s+dur=([\d.]+)\s+ms\)", 1920),
        ("W4_CONSOLIDATE",     r"\[Dense DWT\]\s+consolidate\s+=\s+[\d.]+\s+ms\s+\(\d+\s+cyc\s+\|\s+retries=\d+\s+\|\s+N=15\s+dur=([\d.]+)\s+ms", 15),
    ]

    all_rows: List[Dict[str, object]] = []
    suites = [
        ("D192_Q15Q15_Stage1_Rep3", LOGS / "f412_d192_q15_e7_rep3_f4_raw.log", LOGS / "f412_d192_q15_e7_rep3_ina219_raw.log", stage1_pats),
        ("D192_Q15Q15_Stage2_Rep3", LOGS / "f412_d192_q15_stage2_rep3_f4_raw.log", LOGS / "f412_d192_q15_stage2_rep3_ina219_raw.log", stage2_pats),
        ("D192_Q7Q7_Stage1_SingleSector", LOGS / "f412_d192_q7q7_e7_f4_raw.log", LOGS / "f412_d192_q7q7_e7_ina219_raw.log", stage1_pats),
        ("D192_DenseSLDA_Q15Q15_Rep3", LOGS / "f412_dense_slda_q15_rep3_f4_raw.log", LOGS / "f412_dense_slda_q15_rep3_ina219_raw.log", dense_pats),
    ]
    for name, f4p, inap, pats in suites:
        if f4p.exists() and inap.exists():
            rows = process_suite(name, f4p, inap, pats)
            all_rows.extend(rows)
            print(f"\n=== {name} ===")
            for r in rows:
                print(
                    f"  {r['window']:24s} | n={r['n_runs']} | t={r['dwt_ms_per_op_mean']:8.3f} ms | "
                    f"P={r['power_mw_mean']:6.2f}+/-{r['power_mw_sd']:.2f} mW | "
                    f"E_tot={r['e_tot_mj_per_op_mean']:9.4f}+/-{r['e_tot_mj_per_op_sd']:.4f} mJ "
                    f"(CV={r['e_tot_run_cv_pct']:.2f}%, U95=+/-{r['e_tot_u95_mj']:.4f}) | E_dyn={r['e_dyn_mj_per_op_mean']:8.4f} mJ"
                )

    out_csv = ROOT / "results_summary" / "r56_f412_ina219_repeat_summary.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(f"\n[Saved] {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

