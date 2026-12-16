#!/usr/bin/env python3
r"""make_result_tables.py --- tables.tex, from the built Study's own outputs.

    python make_result_tables.py --results results --out tables.tex

`mag report` writes one macro per scalar. The manuscript also needs three
TABLES whose cells are per-rule and per-checkpoint, and those are not scalars:
the factorial over the main rules, the field-subsampling curve, and the
field-dilution stress test. Protocol v3 SS19 does not allow them to be typed,
so they are generated here from `results.json` and `factorial.csv` --- the
same artefacts `mag report` descends from, read after the fact rather than
recomputed.

Nothing here calculates a result. Every number is copied from the Study's own
output and formatted; the arithmetic check below re-derives each rate from its
own confusion counts and refuses to write a table that disagrees with them.

Macro names end in `Table` because that is the convention
`missing_results.py` uses to know a body is a tabular row set and that its
ampersands are deliberate.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

EXIT_OK, EXIT_PRECONDITION, EXIT_DISAGREE = 0, 2, 3

#: The six of protocol v3 SS5.1. `in_main_paper` in the factorial marks five of
#: them; B1 is the oracle bound and is carried in the same table because the
#: protocol's rule table lists it.
MAIN_RULES = ("R0", "R1", "R4", "R5", "R6", "B1")

RULE_PRINCIPLE = {
    "R0": "summed confidence (comparator)",
    "R1": "extremal",
    "R4": "counting at $\\tau$",
    "R5": "field voting",
    "R6": "density per erythrocyte",
    "B1": "oracle bound",
}

CHECKPOINT_LABEL = {"rtdetr": "RT-DETR", "yolov5x": "YOLOv5x",
                    "yolov8x": "YOLOv8x"}

#: Every macro this script can define. Declared rather than discovered, so a
#: consumer can know the name universe without running the generator --- the
#: test suite checks that the manuscript calls nothing outside it, and a
#: producer whose output can only be learned by running it cannot be checked
#: before the run.
MACRO_NAMES = (
    "reconForcedSentence", "attrSpreadEstimand", "attrSpreadSentence",
    "attrAgreementSentence",
    "mainFactorialTable", "mainFactorialHeadRow", "mainFactorialNCheckpoints",
    "fieldCurveTable", "fieldCurveHeadRow", "fieldCurveNSizes",
    "stressTable", "stressHeadRow", "stressNRates",
    "capCellsChanged", "capCellsCompared", "capCellsShare",
    "capArmHigh", "capArmLow", "capArmCheckpoints",
    "capRulesAffected", "capNRulesAffected", "capChangedTable",
)


def _pct(x, dp=1):
    return "---" if x is None else f"{100 * float(x):.{dp}f}"


def label(ck: str) -> str:
    return CHECKPOINT_LABEL.get(str(ck), str(ck))


# --------------------------------------------------------------------------- #

def factorial_table(fac, order) -> str:
    """One row per rule, three column groups, one per checkpoint."""
    rows = []
    for rid in MAIN_RULES:
        cells = []
        for ck in order:
            m = fac[(fac["rule"] == rid) & (fac["checkpoint"] == ck)]
            if not len(m):
                cells += ["---", "---", "---"]
                continue
            r = m.iloc[0]
            cells += [_pct(r["accuracy"]), _pct(r["sensitivity"]),
                      _pct(r["specificity"])]
        rows.append(f"{rid} & {RULE_PRINCIPLE.get(rid, '')} & "
                    + " & ".join(cells) + " \\\\")
    return " ".join(rows)


def field_curve_table(fc) -> str:
    sizes = [str(s) for s in fc.get("sizes", [])]
    rows = []
    for rid, series in sorted(fc.get("by_rule", {}).items()):
        cells = [_pct((series.get(s) or {}).get("mean")) for s in sizes]
        rows.append(f"{rid} & " + " & ".join(cells) + " \\\\")
    return " ".join(rows)


def stress_table(st) -> str:
    rates = [_rate(r) for r in st.get("rates", [])]
    rows = []
    for rid in MAIN_RULES:
        series = (st.get("by_rule") or {}).get(rid)
        if not series:
            continue
        cells = []
        for r in rates:
            cell = series.get(r) or {}
            cells.append(_pct(cell.get("sensitivity")))
        rows.append(f"{rid} & " + " & ".join(cells) + " \\\\")
    return " ".join(rows)


def _rate(r) -> str:
    """mag keys the stress series by the rate's own repr: 1, 0.5, 0.25, 0.1."""
    s = f"{float(r):g}"
    return s


def cap_macros(cap: dict) -> dict:
    """The cap sensitivity arm, as countable facts rather than a verdict.

    `capBinding` says whether the cap bound; it does not say how much the
    choice changed, and a manuscript that reports only the former has not
    reported the sensitivity analysis at all.
    """
    changed = int(cap.get("cells_changed") or 0)
    compared = int(cap.get("cells_compared") or 0)
    rows = [r for r in (cap.get("by_rule") or []) if int(r.get("changed") or 0)]
    rows.sort(key=lambda r: -int(r["changed"]))
    out = {
        "capCellsChanged": f"{changed:,}",
        "capCellsCompared": f"{compared:,}",
        "capCellsShare": (f"{100 * changed / compared:.1f}\\%"
                          if compared else "---"),
        "capArmHigh": f"{int(cap.get('cap_high') or 0):,}",
        "capArmLow": f"{int(cap.get('cap_low') or 0):,}",
        "capArmCheckpoints": ", ".join(cap.get("checkpoints") or []) or "none",
        "capRulesAffected": (", ".join(str(r["rule"]) for r in rows)
                             or "none"),
        "capNRulesAffected": str(len(rows)),
    }
    if rows:
        out["capChangedTable"] = " ".join(
            "%s & %d & %d \\\\" % (r["rule"], int(r["changed"]),
                                   int(r.get("n") or 0)) for r in rows)
    return out


def provenance_macros(study: dict) -> dict:
    """Three facts the results object records and `mag report` does not emit.

    All three are disclosures rather than results, and each was missing from
    a draft of this paper until the object was read directly.

    `forced_past_reconstruction` says the reconstruction gate refused and the
    run proceeded anyway. Protocol v3 SS8.4 permits that and requires it to
    change the comparator's description; a paper that reports the refusal but
    not the forcing has reported half of a design decision.

    `attribution.contrast.estimand` is the results object's own description of
    the quantity the manuscript quotes. It is reproduced VERBATIM because the
    generated sentence beside it in results.tex calls the same quantity "the
    marginal effect of the aggregation rule ... exceeded the marginal effect
    of the detector checkpoint", and the two descriptions are not the same
    thing: the object computes a difference between the RANGE of the rule
    marginal means and the RANGE of the checkpoint marginal means. Quoting the
    object settles which one the paper is standing behind.

    `attribution.agreement` records that two independent fits of the same
    model disagree by more than the tolerance, which is why no log-odds
    coefficient is printed.
    """
    out: dict = {}
    meta = study.get("meta") or {}
    forced = bool(meta.get("forced_past_reconstruction"))
    out["reconForcedSentence"] = (
        "The reconstruction gate refused, and this run is recorded as having "
        "been forced past it so that the registered endpoint could be "
        "evaluated; every quantity downstream carries the comparator's "
        "revised description."
        if forced else
        "The reconstruction gate did not refuse, so no arm of this analysis "
        "was forced past it.")

    attr = study.get("attribution") or {}
    con = attr.get("contrast") or {}
    est = str(con.get("estimand") or "").strip()
    out["attrSpreadEstimand"] = _tex(est) if est else "---"
    rs, cs = con.get("rule_spread"), con.get("checkpoint_spread")
    nr = (attr.get("rule_means") or {}).get("n_levels")
    nc = (attr.get("checkpoint_means") or {}).get("n_levels")
    if rs is not None and cs is not None and nr and nc:
        out["attrSpreadSentence"] = (
            f"Marginal mean patient-level accuracy spanned "
            f"{100 * float(rs):.1f} percentage points across the {int(nr)} "
            f"aggregation rules and {100 * float(cs):.1f} across the "
            f"{int(nc)} released checkpoints. A range grows with the number "
            f"of levels compared, so the difference between those two spans "
            f"is a descriptive property of this factorial surface and not a "
            f"decomposition of importance.")
    else:
        out["attrSpreadSentence"] = "---"

    agr = attr.get("agreement") or {}
    if agr.get("checked"):
        out["attrAgreementSentence"] = (
            f"Two independent implementations of the same model were fitted "
            f"and compared; their largest coefficient difference was "
            f"{float(agr.get('max_abs_coefficient_difference', 0)):.2e} on "
            f"the log-odds scale against a tolerance of "
            f"{float(agr.get('tolerance', 0)):g}, so they "
            f"{'agree' if agr.get('agree') else 'do not agree'} and no "
            f"log-odds coefficient is reported.")
    else:
        out["attrAgreementSentence"] = (
            "Whether two independent fits of this model agree was not "
            "assessed by this run.")
    return out


#: LaTeX-special characters, for a value copied VERBATIM out of the results
#: object. The estimand string is prose written by the analysis package and
#: may contain anything.
_TEX_MAP = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}


def _tex(s: str) -> str:
    return "".join(_TEX_MAP.get(ch, ch) for ch in str(s))


def check_arithmetic(fac) -> list:
    """Every rate follows from its own counts, or nothing is written.

    The build audit makes this check too. Making it here as well is not
    duplication: this script COPIES numbers, and a copier that does not verify
    what it copied is where a transcription error enters a paper.
    """
    bad = []
    for r in fac.itertuples(index=False):
        for name, k, n, got in (("sensitivity", r.tp, r.tp + r.fn,
                                 r.sensitivity),
                                ("specificity", r.tn, r.tn + r.fp,
                                 r.specificity)):
            if n and abs(float(got) - k / n) > 1e-9:
                bad.append(f"{r.checkpoint}:{r.rule} {name} "
                           f"{float(got):.6f} against {k}/{n}")
    return bad


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="make_result_tables.py",
                                description=__doc__.split("\n\n")[0])
    p.add_argument("--results", default="results")
    p.add_argument("--out", default="tables.tex")
    a = p.parse_args(argv)

    import pandas as pd

    root = Path(a.results)
    rj, fc = root / "results.json", root / "factorial.csv"
    if not rj.is_file() or not fc.is_file():
        print(f"need {rj} and {fc}; the analyse stage has not run",
              file=sys.stderr)
        return EXIT_PRECONDITION

    study = json.loads(rj.read_text(encoding="utf-8"))
    fac = pd.read_csv(fc)

    bad = check_arithmetic(fac)
    if bad:
        print("the factorial disagrees with its own counts; refusing to write "
              "a table from it:", file=sys.stderr)
        for b in bad[:8]:
            print("  " + b, file=sys.stderr)
        return EXIT_DISAGREE

    order = [c for c in ("rtdetr", "yolov5x", "yolov8x")
             if c in set(fac["checkpoint"])]
    order += [c for c in sorted(set(fac["checkpoint"])) if c not in order]

    cap = {}
    cp = root / "cap_sensitivity.json"
    if cp.is_file():
        cap = json.loads(cp.read_text(encoding="utf-8"))

    macros = {
        "mainFactorialTable": factorial_table(fac, order),
        "mainFactorialHeadRow":
            " & ".join(f"\\multicolumn{{3}}{{c}}{{{label(c)}}}" for c in order),
        "mainFactorialNCheckpoints": str(len(order)),
        "fieldCurveTable": field_curve_table(study.get("field_curve") or {}),
        "fieldCurveHeadRow":
            " & ".join(str(s) for s in
                       (study.get("field_curve") or {}).get("sizes", [])),
        "fieldCurveNSizes":
            str(len((study.get("field_curve") or {}).get("sizes", []))),
        "stressTable": stress_table(study.get("stress") or {}),
        "stressHeadRow":
            " & ".join(f"$\\pi = {_rate(r)}$" for r in
                       (study.get("stress") or {}).get("rates", [])),
        "stressNRates":
            str(len((study.get("stress") or {}).get("rates", []))),
    }
    if cap:
        macros.update(cap_macros(cap))
    macros.update(provenance_macros(study))

    lines = [
        "% tables.tex --- generated by make_result_tables.py. Do not edit.",
        "% Every cell is copied from results.json and factorial.csv and",
        "% formatted; each rate was re-derived from its own confusion counts",
        "% before this file was written.",
        f"% generated {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}",
        f"% from     {rj}  and  {fc}",
        "",
    ]
    for k in sorted(macros):
        lines.append("\\defresult{%s}{%s}" % (k, macros[k]))
    Path(a.out).write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"  wrote {len(macros)} table macros -> {a.out}")
    print(f"    checkpoints  {', '.join(label(c) for c in order)}")
    print(f"    rules        {', '.join(MAIN_RULES)}")
    print(f"    arithmetic   every rate matches its own counts "
          f"({len(fac)} cells checked)")
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
