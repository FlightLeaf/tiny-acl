"""Automated Gate R56-A Red-Line Wording & Markdown Link Integrity Audit.

Scans all active SSOT documents and generated LaTeX/Markdown tables for prohibited legacy
red-line strings (Round 5 & Round 6 audit criteria) and verifies that every relative Markdown
link resolves to an existing file on disk.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]

ACTIVE_FILES = [
    ROOT / "README.md",
    ROOT / "paper_skeleton.md",
    ROOT / "experiment_matrix.md",
    ROOT / "docs/phase3_stage_report.md",
    ROOT / "docs/phase4_stage_report.md",
    ROOT / "docs/board_f412_results.md",
    ROOT / "docs/contribution_positioning_20261216.md",
    ROOT / "docs/review_audit_ledger.md",
    ROOT / "docs/verification_runbook.md",
    ROOT / "paper_assets/README_ASSETS.md",
    ROOT / "paper_assets/tables/tables_auto.md",
] + sorted((ROOT / "paper_assets/tables").glob("table*.tex"))

LINK_CHECK_FILES = ACTIVE_FILES + [
    ROOT / "docs/review_response_round5_6_20261220.md",
    ROOT / "docs/rectification_plan_round5_6_20261220.md",
    ROOT / "docs/literature_review_2023_2026_key_works.md",
    ROOT / "docs/iccad_submission_plan_20261216.md",
    ROOT / "docs/archive/README.md",
    ROOT / "docs/logs/ERRATA.md",
]

# Red-line patterns prohibited in active SSOT docs & LaTeX tables
REDLINES: List[Tuple[str, str]] = [
    ("R5-CRIT1-enroll-en", r"new keyword enroll|48-sample enrollment|48 raw utterances|complete enrollment"),
    ("R5-CRIT1-enroll-zh", r"完整\s*48\s*样本新关键词|完整新关键词注册"),
    ("R5-M4-exact-energy", r"exact energy"),
    ("R5-m2-cmsis-pred", r"加速约\s*3|3×[–-]4×|3x-4x"),
    ("R5-m1-power-fail", r"掉电安全|power-fail safe"),
    ("R6-M4-21-21-wins", r"21/21\s*(?:全胜|领先|独立|胜出|wins?)"),
    ("R6-Min1-s-inf-norm", r"\\\|S\\\|_\\infty|\|S\|_\\infty"),
    ("R5-m6-cos-gt1", r"1\.0000001"),
    ("R5-m4-prereg28", r"预注册的?\s*28\s*组|pre-registered\s+28"),
]

# Context exceptions where a string is explicitly negated/explained (e.g., in audit ledger citing old bug)
AUDIT_LEDGER_EXEMPT = {"R5-CRIT1-enroll-zh", "R6-M4-21-21-wins"}

LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#\s]+)(?:#[^)]*)?\)")


def main() -> int:
    red_hits = 0
    for fpath in ACTIVE_FILES:
        if not fpath.exists():
            print(f"[MISSING] {fpath.relative_to(ROOT)}")
            red_hits += 1
            continue
        text = fpath.read_text(encoding="utf-8")
        rel = fpath.relative_to(ROOT).as_posix()
        for idx, line in enumerate(text.splitlines(), 1):
            for tag, pat in REDLINES:
                if fpath.name == "review_audit_ledger.md" and tag in AUDIT_LEDGER_EXEMPT:
                    continue
                if re.search(pat, line, flags=re.IGNORECASE):
                    # Allow explicit negation inside footnotes explaining FP32 rounding or prohibition
                    if tag == "R5-m6-cos-gt1" and ("舍入" in line or "clip" in line or "原始打印" in line):
                        continue
                    if tag == "R6-M4-21-21-wins" and ("不再" in line or "已去" in line or "取消" in line):
                        continue
                    if tag == "R6-Min1-s-inf-norm" and ("消除" in line or "取代" in line or "改为" in line):
                        continue
                    print(f"[REDLINE:{tag}] {rel}:{idx}: {line.strip()[:140]}")
                    red_hits += 1

    broken_links = 0
    total_links = 0
    for fpath in LINK_CHECK_FILES:
        if not fpath.exists() or fpath.suffix != ".md":
            continue
        text = fpath.read_text(encoding="utf-8")
        rel = fpath.relative_to(ROOT).as_posix()
        for idx, line in enumerate(text.splitlines(), 1):
            for m in LINK_RE.finditer(line):
                target = m.group(1)
                if target.startswith(("http://", "https://", "mailto:", "file://", "#")):
                    continue
                if "*" in target:
                    continue
                total_links += 1
                resolved = (fpath.parent / target).resolve()
                if not resolved.exists():
                    print(f"[BROKEN_LINK] {rel}:{idx} -> {target}")
                    broken_links += 1

    print(
        f"[DocAudit] Active files checked={len(ACTIVE_FILES)} | "
        f"Red-line hits={red_hits} | Relative links checked={total_links} | Broken links={broken_links}"
    )
    return 1 if (red_hits > 0 or broken_links > 0) else 0


if __name__ == "__main__":
    sys.exit(main())
