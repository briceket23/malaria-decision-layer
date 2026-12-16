#!/usr/bin/env python3
"""
ontology_correction.py --- align the reconstruction comparison with the source
study's class ontology, and re-target the configuration sweep.

WHY THIS EXISTS
---------------
The source study (Guemas et al. 2024, Microbiology Spectrum,
doi:10.1128/spectrum.01440-23) reports several patient-level totals for the SAME
RT-DETR checkpoint, one per class ontology (its Table 4, RT-DETR column, and
Results section "Patient level"):

    six-parasite class model .................... 116/170 (68.2%)
    five-parasite class model (ovale+vivax) ..... 135/170 (79.4%)
    four-parasite class model ................... 135/170 (79.4%)
    two-parasite class model (infected/not) ..... 156/170 (91.8%)

This analysis pipeline scores in the SIX-class ontology: PARASITE_CLASSES keeps
P_ovale and P_vivax separate, and errors.csv records ovale<->vivax confusions as
errors. The like-for-like published target for our reconstruction is therefore
116/170, NOT the five-class 135/170.

This module recomputes, from artefacts the completed run already wrote:
  * the six-class reconstruction total (as implemented);
  * the five-class total, merging ovale+vivax in BOTH truth and prediction, so a
    second, like-for-like comparison against 135 is also available;
  * the negative-smear split, which is the part that reconstructs exactly;
  * the configuration sweep re-scored against the correct six-class target.

It types no result. Every number is derived here and emitted as a \\defresult
macro. Published totals are literature constants and are labelled as such.

USAGE
    python ontology_correction.py --results results \\
        --results-source results_source --out ontology.tex
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

# --- Literature constants: the source study's own reported totals. ----------- #
# Provenance: Guemas et al. 2024, Microbiol Spectr 12(2):e0144023,
# doi:10.1128/spectrum.01440-23, Table 4 (RT-DETR column) and Results,
# section "Patient level". These are NOT computed here; they are transcribed
# from the publication and are the comparison targets.
PUBLISHED = {
    "six": 116,     # six-parasite class model
    "five": 135,    # five-parasite class model (P. ovale + P. vivax merged)
    "four": 135,    # four-parasite class model
    "two": 156,     # two-parasite class model (infected vs uninfected)
}
PUBLISHED_TOTAL = 170
PUBLISHED_NEG_CORRECT = 40      # negative smears correctly called (recall 74%)
PUBLISHED_NEG_TOTAL = 54
PUBLISHED_SPEC = PUBLISHED_NEG_CORRECT / PUBLISHED_NEG_TOTAL

TOLERANCE = 5                   # patients; fixed in the analysis plan

# The ovale/vivax merge that defines the source study's five-class ontology.
MERGE = {"P_ovale": "P_ovale_vivax", "P_vivax": "P_ovale_vivax"}


def _need(path: Path) -> Path:
    if not path.exists():
        sys.exit(f"REFUSED  required input missing: {path}")
    return path


def read_errors(path: Path) -> list[dict]:
    rows = list(csv.DictReader(open(_need(path), newline="")))
    if not rows:
        sys.exit(f"REFUSED  {path} is empty")
    for col in ("truth", "pred"):
        if col not in rows[0]:
            sys.exit(f"REFUSED  {path} has no '{col}' column")
    return rows


def score(rows: list[dict], merge: dict[str, str] | None = None) -> int:
    """Patient-level correct count under an optional class merge."""
    m = merge or {}
    return sum(1 for r in rows if m.get(r["truth"], r["truth"]) == m.get(r["pred"], r["pred"]))


def negatives(rows: list[dict]) -> tuple[int, int]:
    tot = sum(1 for r in rows if r["truth"] == "uninfected")
    ok = sum(1 for r in rows if r["truth"] == "uninfected" and r["pred"] == "uninfected")
    return ok, tot


def sweep_against(sweep_rows: list[dict], target: int) -> dict:
    """Re-score the configuration sweep against a given published total."""
    out = {"n": len(sweep_rows)}
    vals = []
    for r in sweep_rows:
        try:
            vals.append((int(float(r["n_correct"])), r))
        except (KeyError, ValueError):
            continue
    if not vals:
        sys.exit("REFUSED  sweep.csv has no readable n_correct column")
    within = [(n, r) for n, r in vals if abs(n - target) <= TOLERANCE]
    exact = [(n, r) for n, r in vals if n == target]
    best = min(vals, key=lambda nr: abs(nr[0] - target))
    out["within"] = len(within)
    out["exact"] = len(exact)
    out["closest_n"] = best[0]
    out["closest_gap"] = abs(best[0] - target)
    out["closest_desc"] = _describe(best[1])
    out["exact_desc"] = "; ".join(_describe(r) for _, r in exact) if exact else ""
    if exact:
        specs = [float(r["specificity"]) for _, r in exact]
        sens = [float(r["sensitivity"]) for _, r in exact]
        out["exact_spec_lo"], out["exact_spec_hi"] = min(specs), max(specs)
        out["exact_sens_lo"], out["exact_sens_hi"] = min(sens), max(sens)
    return out


def _describe(r: dict) -> str:
    key = r.get("theta_key") or "theta"
    return f"{r.get('rule','?')} at {key}={r.get('theta','?')} under {r.get('condition','?')}"


def defresult(name: str, body: str) -> str:
    if "%" in body and r"\%" not in body:
        body = body.replace("%", r"\%")
    return "\\defresult{%s}{%s}\n" % (name, body)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results",
                    help="matched-condition results directory (holds sweep.csv)")
    ap.add_argument("--results-source", default="results_source",
                    help="source-condition results directory (holds errors.csv)")
    ap.add_argument("--out", default="ontology.tex")
    a = ap.parse_args()

    src = Path(a.results_source)
    res = Path(a.results)

    rows = read_errors(src / "errors.csv")
    if len(rows) != PUBLISHED_TOTAL:
        print(f"NOTE  source-condition errors.csv has {len(rows)} rows "
              f"(expected {PUBLISHED_TOTAL})", file=sys.stderr)

    n_six = score(rows)
    n_five = score(rows, MERGE)
    neg_ok, neg_tot = negatives(rows)

    gap_six = PUBLISHED["six"] - n_six
    gap_five = PUBLISHED["five"] - n_five

    sweep_rows = list(csv.DictReader(open(_need(res / "sweep.csv"), newline="")))
    sw = sweep_against(sweep_rows, PUBLISHED["six"])

    lines = [
        "% ontology.tex --- generated by ontology_correction.py. Do not edit.\n",
        "% Aligns the reconstruction comparison with the source study's class\n",
        "% ontology. Published totals are transcribed from Guemas et al. 2024\n",
        "% (doi:10.1128/spectrum.01440-23), Table 4, RT-DETR column.\n",
    ]
    add = lines.append

    add(defresult("reconPublishedSix", str(PUBLISHED["six"])))
    add(defresult("reconPublishedFive", str(PUBLISHED["five"])))
    add(defresult("reconPublishedTwo", str(PUBLISHED["two"])))
    add(defresult("reconNSix", str(n_six)))
    add(defresult("reconNFive", str(n_five)))
    add(defresult("reconGapSix", str(gap_six)))
    add(defresult("reconGapFive", str(gap_five)))
    add(defresult("reconNegExact", f"{neg_ok} of {neg_tot}"))
    add(defresult("reconNegPublished", f"{PUBLISHED_NEG_CORRECT} of {PUBLISHED_NEG_TOTAL}"))
    add(defresult("reconNegAgrees",
                  "exactly" if neg_ok == PUBLISHED_NEG_CORRECT else "not exactly"))
    add(defresult("publishedSpec", f"{PUBLISHED_SPEC*100:.1f}%"))
    add(defresult("reconToleranceN", str(TOLERANCE)))
    add(defresult("reconTolerancePct",
                  f"{TOLERANCE / PUBLISHED_TOTAL * 100:.1f}%"))

    add(defresult("sweepTargetSix", str(PUBLISHED["six"])))
    add(defresult("sweepWithinSix", str(sw["within"])))
    add(defresult("sweepExactSix", str(sw["exact"])))
    add(defresult("sweepClosestSix", sw["closest_desc"]))
    add(defresult("sweepClosestSixN", f"{sw['closest_n']}/{PUBLISHED_TOTAL}"))
    add(defresult("sweepClosestSixGap", str(sw["closest_gap"])))
    if sw["exact"]:
        add(defresult("sweepExactList", sw["exact_desc"]))
        add(defresult("sweepExactSpecRange",
                      f"{sw['exact_spec_lo']*100:.1f}% to {sw['exact_spec_hi']*100:.1f}%"))
        add(defresult("sweepExactSensRange",
                      f"{sw['exact_sens_lo']*100:.1f}% to {sw['exact_sens_hi']*100:.1f}%"))

    add(defresult("reconSixSentence",
                  f"our implementation of the documented rule, scored in the release's "
                  f"six-class ontology, called {n_six} of {PUBLISHED_TOTAL} patients "
                  f"correctly against the published six-class total of "
                  f"{PUBLISHED['six']} of {PUBLISHED_TOTAL}, a shortfall of {gap_six} "
                  f"patients and outside the {TOLERANCE}-patient tolerance"))
    add(defresult("reconFiveSentence",
                  f"merging P. ovale and P. vivax in both the reference labels and the "
                  f"predictions, to match the source study's five-class ontology, gives "
                  f"{n_five} of {PUBLISHED_TOTAL} against the published "
                  f"{PUBLISHED['five']} of {PUBLISHED_TOTAL}, a shortfall of {gap_five}"))

    Path(a.out).write_text("".join(lines), encoding="utf-8")

    print(f"wrote {a.out}")
    print(f"  six-class   {n_six}/{PUBLISHED_TOTAL} vs published {PUBLISHED['six']}  gap {gap_six}")
    print(f"  five-class  {n_five}/{PUBLISHED_TOTAL} vs published {PUBLISHED['five']}  gap {gap_five}")
    print(f"  negatives   {neg_ok}/{neg_tot} vs published {PUBLISHED_NEG_CORRECT}/{PUBLISHED_NEG_TOTAL}")
    print(f"  sweep vs {PUBLISHED['six']}: {sw['within']} within {TOLERANCE}, "
          f"{sw['exact']} exact, closest {sw['closest_desc']} ({sw['closest_n']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
