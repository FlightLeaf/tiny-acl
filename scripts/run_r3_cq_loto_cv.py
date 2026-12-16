"""Round 3 R3-B1: Leave-One-Track-Out (10-Fold LOTO) & Cross-Modality (2-Fold) CV for Wigner c_q.

Directly audits `results_summary/p1_1_oas_ablation_summary.csv` (10 tracks x 5 precisions = 1,320 solves)
to verify whether `c_q = 2.0` is deterministically selected WITHOUT peeking at the held-out track
or held-out modality, alongside the analytical Wigner semicircle spectral edge (c_q = 1.0 -> Delta*sqrt(D/3))
with a 2x finite-D safety factor.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
IN_CSV = ROOT / "results_summary" / "p1_1_oas_ablation_summary.csv"
OUT_CSV = ROOT / "results_summary" / "r3_cq_loto_cv.csv"

CANDIDATES = [
    ("QA-OAS_cq0.5", 0.5),
    ("QA-OAS_cq1.0", 1.0),
    ("QA-OAS_cq2.0", 2.0),
    ("QA-OAS_cq4.0", 4.0),
]
PRECS = ["fp32", "q15", "q12", "q10", "q7_global"]


def _parse_fail(val: str) -> Tuple[int, int]:
    a, b = val.split("/")
    return int(a), int(b)


def _select_min_safe_cq(
    rows: List[Dict[str, str]],
    train_tracks: set,
) -> Tuple[str, float, Dict[str, int]]:
    """Select smallest c_q in {0.5, 1.0, 2.0, 4.0} achieving 0 initial failures across all train tracks & precisions."""
    fail_by_rule: Dict[str, int] = {}
    for rname, _ in CANDIDATES:
        f_sum = 0
        for r in rows:
            tr = (r["scenario"], r["w_bits"], r["protocol"])
            if tr in train_tracks and r["rule"] == rname and r["state_prec"] in PRECS:
                f, _ = _parse_fail(r["init_fail_total"])
                f_sum += f
        fail_by_rule[rname] = f_sum

    for rname, cq_val in CANDIDATES:
        if fail_by_rule[rname] == 0:
            return rname, cq_val, fail_by_rule
    # Fallback: minimal failure count
    best_r, best_cq = min(CANDIDATES, key=lambda item: fail_by_rule[item[0]])
    return best_r, best_cq, fail_by_rule


def _eval_on_tracks(
    rows: List[Dict[str, str]],
    test_tracks: set,
    rule_name: str,
) -> Tuple[int, int, int, int, float, float]:
    """Return (test_fail_all, test_total_all, test_fail_q7, test_total_q7, q15_last_mean, q7_last_mean)."""
    f_all, t_all = 0, 0
    f_q7, t_q7 = 0, 0
    q15_accs, q7_accs = [], []
    for r in rows:
        tr = (r["scenario"], r["w_bits"], r["protocol"])
        if tr in test_tracks and r["rule"] == rule_name and r["state_prec"] in PRECS:
            f, t = _parse_fail(r["init_fail_total"])
            f_all += f
            t_all += t
            if r["state_prec"] == "q7_global":
                f_q7 += f
                t_q7 += t
                q7_accs.append(float(r["last_acc_mean"]))
            elif r["state_prec"] == "q15":
                q15_accs.append(float(r["last_acc_mean"]))
    q15_m = sum(q15_accs) / max(1, len(q15_accs))
    q7_m = sum(q7_accs) / max(1, len(q7_accs))
    return f_all, t_all, f_q7, t_q7, q15_m, q7_m


def main() -> None:
    with IN_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    all_tracks = sorted(set((r["scenario"], r["w_bits"], r["protocol"]) for r in rows))
    assert len(all_tracks) == 10, f"Expected 10 tracks, found {len(all_tracks)}"

    out_rows: List[Dict[str, object]] = []

    # 1. 10-Fold Leave-One-Track-Out CV
    for idx, held in enumerate(all_tracks, start=1):
        train_set = {t for t in all_tracks if t != held}
        test_set = {held}
        sel_rule, sel_cq, train_fails = _select_min_safe_cq(rows, train_set)
        fa, ta, fq7, tq7, q15_m, q7_m = _eval_on_tracks(rows, test_set, sel_rule)
        out_rows.append({
            "cv_scheme": "LOTO_10fold",
            "fold_id": f"fold_{idx:02d}",
            "held_out": f"{held[0]}_W{held[1]}_{held[2]}",
            "train_tracks": len(train_set),
            "train_fails_cq0.5": train_fails["QA-OAS_cq0.5"],
            "train_fails_cq1.0": train_fails["QA-OAS_cq1.0"],
            "train_fails_cq2.0": train_fails["QA-OAS_cq2.0"],
            "selected_cq": sel_cq,
            "heldout_fails_all5prec": f"{fa}/{ta}",
            "heldout_fails_q7": f"{fq7}/{tq7}",
            "heldout_q15_last_acc": round(q15_m, 2),
            "heldout_q7_last_acc": round(q7_m, 2),
        })

    # 2. 2-Fold Strict Cross-Modality CV (Vision <-> Audio)
    vis_tracks = {t for t in all_tracks if t[0].startswith("vision_")}
    aud_tracks = {t for t in all_tracks if t[0].startswith("audio_")}
    for fold_name, train_set, test_set, held_desc in [
        ("vision_to_audio", vis_tracks, aud_tracks, "all_audio_2tracks"),
        ("audio_to_vision", aud_tracks, vis_tracks, "all_vision_8tracks"),
    ]:
        sel_rule, sel_cq, train_fails = _select_min_safe_cq(rows, train_set)
        fa, ta, fq7, tq7, q15_m, q7_m = _eval_on_tracks(rows, test_set, sel_rule)
        out_rows.append({
            "cv_scheme": "CrossModality_2fold",
            "fold_id": fold_name,
            "held_out": held_desc,
            "train_tracks": len(train_set),
            "train_fails_cq0.5": train_fails["QA-OAS_cq0.5"],
            "train_fails_cq1.0": train_fails["QA-OAS_cq1.0"],
            "train_fails_cq2.0": train_fails["QA-OAS_cq2.0"],
            "selected_cq": sel_cq,
            "heldout_fails_all5prec": f"{fa}/{ta}",
            "heldout_fails_q7": f"{fq7}/{tq7}",
            "heldout_q15_last_acc": round(q15_m, 2),
            "heldout_q7_last_acc": round(q7_m, 2),
        })

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    print("================ [R3-B1: 10-Fold LOTO & 2-Fold Cross-Modality c_q CV] ================")
    for r in out_rows:
        print(
            f"  [{r['cv_scheme']:19s} | {r['fold_id']:15s}] held={r['held_out']:34s} | "
            f"tr_fails(c1={r['train_fails_cq1.0']:2d}, c2={r['train_fails_cq2.0']}) -> "
            f"sel_cq={r['selected_cq']} | test_fails={r['heldout_fails_all5prec']:>6s} "
            f"(Q7={r['heldout_fails_q7']:>5s})"
        )
    loto_sel = [r["selected_cq"] for r in out_rows if r["cv_scheme"] == "LOTO_10fold"]
    cm_sel = [r["selected_cq"] for r in out_rows if r["cv_scheme"] == "CrossModality_2fold"]
    print(f"\n[VERDICT] LOTO 10/10 selected c_q=2.0: {all(v == 2.0 for v in loto_sel)} ({loto_sel.count(2.0)}/10)")
    print(f"[VERDICT] Cross-Modality 2/2 selected c_q=2.0: {all(v == 2.0 for v in cm_sel)} ({cm_sel.count(2.0)}/2)")
    print(f"[VERDICT] Saved CSV -> {OUT_CSV}")


if __name__ == "__main__":
    main()
