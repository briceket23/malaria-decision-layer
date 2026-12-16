#!/usr/bin/env python3
"""Regression checks for the source study's class ontologies.

The source (Guemas et al. 2024) reports RT-DETR patient-level totals in three
ontologies: six parasite classes (116/170), five with P. ovale and P. vivax
merged (135/170), and infected vs uninfected (156/170). The engine's
GROUPING_5 is NOT the source five-class ontology (it pools Babesia with
Trypanosoma instead); these checks pin the analysis layer's comparison to the
right one, using only the saved source-condition patient calls.
Adapted from an external revision package (see CHANGELOG.md).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import ontology_correction as OC  # noqa: E402


def main() -> int:
    rows = OC.read_errors(ROOT / "results_source" / "errors.csv")
    six, five = OC.score(rows), OC.score(rows, OC.MERGE)
    binary = sum((r["truth"] == "uninfected") == (r["pred"] == "uninfected")
                 for r in rows)
    neg_ok, neg_n = OC.negatives(rows)
    checks = {
        "170 patient calls": len(rows) == 170,
        "six-class target is 116 and five-class target is 135":
            OC.PUBLISHED["six"] == 116 and OC.PUBLISHED["five"] == 135,
        "the five-class merge pools ovale and vivax only":
            set(OC.MERGE) == {"P_ovale", "P_vivax"}
            and len(set(OC.MERGE.values())) == 1,
        "six-class reconstruction 105/170": six == 105,
        "source five-class reconstruction 122/170": five == 122,
        "binary reconstruction 155/170": binary == 155,
        "uninfected 40/54, as published": (neg_ok, neg_n) == (40, 54),
    }
    for label, ok in checks.items():
        print(f"  [{'ok ' if ok else 'FAIL'}] {label}")
    print("ALL PASS" if all(checks.values()) else "FAIL")
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
