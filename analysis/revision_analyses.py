#!/usr/bin/env python3
r"""revision_analyses.py --- the v5.0 revision's new quantities, from
artefacts the completed run already wrote.

    python revision_analyses.py inspect    [--results DIR] [--data DIR]
    python revision_analyses.py spans      --results results --out revision.tex
    python revision_analyses.py nulls      --results results --reps 10000
    python revision_analyses.py paired     --results results --results-source results_source
    python revision_analyses.py calibration --results results
    python revision_analyses.py geometry   --data data
    python revision_analyses.py families   --results results
    python revision_analyses.py all        --results results [--results-source ...]

WHAT THIS FILE IS, AND IS NOT

Every quantity here answers a named concern from the pre-submission panel
review (M1--M15, m1--m20) and from the revision dossier's N-list. Protocol
v3 SS19 still governs: nothing is typed into a manuscript; every value is
emitted as a `\defresult` macro into `revision.tex`, which
`resultmacros.tex` reads after `tables.tex`. A quantity whose input artefact
is absent is REFUSED with a named reason --- it is never estimated, defaulted
or invented. Wherever this module recomputes something the engine also
computes (the confirmatory 2x2, a spread), the recomputation is compared to
the engine's macro and a disagreement is a hard error, in the same spirit as
make_result_tables.py's confusion-count check.

The statistics implemented here, so that a reader can audit them without the
engine (panel concern M7):

  * Wilson score interval for a binomial proportion            [N7]
  * one-sided exact McNemar (conditional binomial)             [N1]
  * Tango's score interval for a paired difference in
    proportions, one-sided lower bound (Tango 1998; the
    non-inferiority estimator the registration's deviation 2
    adopted)                                                   [N1, N6]
  * marginal-mean spans with the R6-excluded companion         [N3]
  * symmetric permutation nulls for BOTH factors: checkpoint
    values permuted within rule, and rule labels permuted
    within patient x checkpoint --- the construction the v4.0
    text wrongly said did not exist                            [N2]
  * Monte-Carlo p-values as (1+r)/(1+B), B always emitted      [N4/M9]
  * the no-skill Brier reference at the cohort prevalence      [N11/M12]

INPUT SHAPES (all written by the existing pipeline)

  results/factorial.csv     rule, checkpoint, accuracy, sensitivity,
                            specificity + confusion counts per cell
  results/predictions.csv   wide: patient_id, then "<checkpoint>:<rule>"
                            columns holding the patient-level call
                            (melted exactly as run_experiment.melt_predictions
                            does; the truth column is `reference` when the
                            engine writes it, else --truth supplies it)
  results/results.json      the results object (denominators, confirmatory
                            block, sweep, calibration, wc)
  data/geometry_exclusions.json   written by run_experiment.sanitise_geometry
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import random
import sys
from pathlib import Path

EXIT_OK, EXIT_PRECONDITION, EXIT_DISAGREE = 0, 2, 3

# --------------------------------------------------------------------------- #
# statistics --- auditable without the engine
# --------------------------------------------------------------------------- #


def wilson(k: int, n: int, z: float = 1.959963984540054):
    """Wilson score interval for k/n. Returns (lo, hi) as proportions."""
    if n <= 0:
        raise ValueError("wilson: n must be positive")
    p = k / n
    z2 = z * z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = (z / (1 + z2 / n)) * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact_one_sided(b: int, c: int) -> float:
    """P(X >= b | X ~ Binomial(b + c, 1/2)): one-sided, in the direction of
    the candidate correcting the comparator's errors. Conditional on the
    discordant total, so a degenerate comparator (c forced to 0) changes what
    the test MEANS, not whether this arithmetic is right --- which is exactly
    concern M1, and why the caller emits the comparator's own rate beside p."""
    n = b + c
    if n == 0:
        return 1.0
    total = sum(math.comb(n, k) for k in range(b, n + 1))
    return total / (2 ** n)


def _tango_score(b: int, c: int, n: int, delta: float) -> float:
    """Tango (1998) score statistic for H0: p1 - p2 = delta, paired binary.

    b = pairs candidate-correct/comparator-wrong, c = the reverse, n = pairs.
    Restricted MLE of the nuisance (Tango eq. 3 / Tamhane-Dunnett form)."""
    if n <= 0:
        raise ValueError("tango: n must be positive")
    d = delta
    # restricted MLE q21_hat of the discordant-cell probability under H0
    aa = 2.0 * n
    bb = -b - c + (2.0 * n - b + c) * d
    cc = -c * d * (1.0 - d)
    disc = bb * bb - 4.0 * aa * cc
    disc = max(disc, 0.0)
    q21 = (-bb + math.sqrt(disc)) / (2.0 * aa)
    var = n * (2.0 * q21 + d * (1.0 - d))
    if var <= 0:
        return math.inf if (b - c - n * d) > 0 else -math.inf
    return (b - c - n * d) / math.sqrt(var)


def tango_lower_bound(b: int, c: int, n: int, alpha: float = 0.05) -> float:
    """One-sided 100(1-alpha)% lower confidence bound for p1 - p2:
    the smallest delta not rejected against the upper tail. Bisection on the
    monotone score statistic."""
    z = 1.6448536269514722 if abs(alpha - 0.05) < 1e-12 else _z(1 - alpha)
    lo, hi = -1.0 + 1e-9, 1.0 - 1e-9
    # score(delta) is decreasing in delta; find delta where score == z
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _tango_score(b, c, n, mid) > z:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def tango_interval(b: int, c: int, n: int, alpha: float = 0.05):
    """Two-sided 100(1-alpha)% score interval for p1 - p2 (Tango 1998):
    the set of deltas not rejected in either tail at alpha/2."""
    z = _z(1 - alpha / 2)
    lo, hi = -1.0 + 1e-9, 1.0 - 1e-9
    for _ in range(200):                      # lower limit: score == +z
        mid = 0.5 * (lo + hi)
        if _tango_score(b, c, n, mid) > z:
            lo = mid
        else:
            hi = mid
    lower = 0.5 * (lo + hi)
    lo, hi = -1.0 + 1e-9, 1.0 - 1e-9
    for _ in range(200):                      # upper limit: score == -z
        mid = 0.5 * (lo + hi)
        if _tango_score(b, c, n, mid) > -z:
            lo = mid
        else:
            hi = mid
    upper = 0.5 * (lo + hi)
    return lower, upper


def _z(p: float) -> float:
    """Inverse standard normal CDF (Acklam's rational approximation)."""
    if not 0 < p < 1:
        raise ValueError("z: p in (0,1)")
    a = [-3.969683028665376e+01, 2.209460984245205e+02,
         -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00]
    bq = [-5.447609879822406e+01, 1.615858368580409e+02,
          -1.556989798598866e+02, 6.680131188771972e+01,
          -1.328068155288572e+01]
    cq = [-7.784894002430293e-03, -3.223964580411365e-01,
          -2.400758277161838e+00, -2.549732539343734e+00,
          4.374664141464968e+00, 2.938163982698783e+00]
    dq = [7.784695709041462e-03, 3.224671290700398e-01,
          2.445134137142996e+00, 3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((cq[0]*q+cq[1])*q+cq[2])*q+cq[3])*q+cq[4])*q+cq[5]) / \
               ((((dq[0]*q+dq[1])*q+dq[2])*q+dq[3])*q+1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((cq[0]*q+cq[1])*q+cq[2])*q+cq[3])*q+cq[4])*q+cq[5]) / \
               ((((dq[0]*q+dq[1])*q+dq[2])*q+dq[3])*q+1)
    q = p - 0.5
    r = q * q
    return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
           (((((bq[0]*r+bq[1])*r+bq[2])*r+bq[3])*r+bq[4])*r+1)


def mc_p(r: int, B: int) -> float:
    """(1 + r) / (1 + B): the Monte-Carlo p-value convention of concern M9.
    Bounded below by 1/(1+B); a caller must never format it as `<0.0001`
    unless B >= 10,000."""
    return (1 + r) / (1 + B)


# --------------------------------------------------------------------------- #
# macro emission --- same contract as the other generators
# --------------------------------------------------------------------------- #

def _tex_escape_pct(s: str) -> str:
    return s.replace("%", r"\%")


def _pct(x, dp=1) -> str:
    return _tex_escape_pct(f"{100 * float(x):.{dp}f}%")


def _pp(x, dp=1) -> str:
    return f"{100 * float(x):.{dp}f}"


class Macros:
    """Collects \\defresult bodies; refuses bare % and unbalanced braces at
    write time --- the failure mode the widened hazard scan exists for."""

    def __init__(self) -> None:
        self.d: dict[str, str] = {}

    def set(self, name: str, body: str) -> None:
        import re as _re
        if _re.search(r"(?<!\\)%", body):
            raise ValueError(f"{name}: bare % in macro body")
        if body.count("{") != body.count("}"):
            raise ValueError(f"{name}: unbalanced braces")
        self.d[name] = body

    def has(self, name: str) -> bool:
        return name in self.d

    def write(self, out: Path, header: str) -> None:
        lines = [
            "% revision.tex --- generated by revision_analyses.py. Do not "
            "edit.",
            f"% generated {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}",
            f"% {header}",
            "",
        ]
        for k in sorted(self.d):
            lines.append(f"\\defresult{{{k}}}{{{self.d[k]}}}")
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote {out} ({len(self.d)} macro(s))")


def _read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def refuse(what: str, why: str) -> None:
    print(f"REFUSED  {what}: {why}", file=sys.stderr)


# --------------------------------------------------------------------------- #
# artefact discovery --- the suite has been run with more than one layout
# (results/, build/results/, hb2/...), and a refusal must say WHERE it looked
# --------------------------------------------------------------------------- #

RESULT_ROOTS = ("results", "build/results", "hb2/results", "out/results")
DATA_ROOTS = ("data", "build/data", "hb2/data", "out/data")
ID_COLUMNS = ("patient_id", "patient", "smear_id", "smear", "id")
REF_COLUMNS = ("reference", "species", "reference_species", "label",
               "truth", "ref")
NEGATIVE_LABELS = {"uninfected", "negative", "none", "neg", "no_parasite",
                   "healthy", "0"}


def find_artefact(explicit_dir, name: str, roots) -> Path | None:
    """The file `name` in the explicit directory if given and present, else
    the first root that holds it. Prints where it looked on failure."""
    tried = []
    # An explicit directory is authoritative. Falling back to the default
    # roots when it lacks the file read ./results/<name> from whatever the
    # current directory happened to be -- the offline test then scored a
    # synthetic grid against the real factorial and found zero rules.
    cands = ([Path(explicit_dir)] if explicit_dir else
             [Path(r) for r in roots])
    for d in cands:
        f = d / name
        tried.append(str(f))
        if f.is_file():
            return f
    print(f"  looked for {name} in: {', '.join(tried)}", file=sys.stderr)
    return None


def is_negative(label) -> bool:
    return str(label).strip().lower() in NEGATIVE_LABELS


def _pick_col(df, options, what: str):
    for c in options:
        if c in df.columns:
            return c
    lower = {c.lower(): c for c in df.columns}
    for c in options:
        if c in lower:
            return lower[c]
    print(f"  no {what} column among {list(df.columns)}; expected one of "
          f"{list(options)}", file=sys.stderr)
    return None


def load_predictions(results_dir):
    """(wide frame indexed by patient id, list of '<ckpt>:<rule>' columns)."""
    import pandas as pd
    pc = find_artefact(results_dir, "predictions.csv", RESULT_ROOTS)
    if pc is None:
        return None, None
    wide = pd.read_csv(pc)
    idc = _pick_col(wide, ID_COLUMNS, "patient-id")
    if idc is None:
        return None, None
    arms = [c for c in wide.columns if ":" in c]
    if not arms:
        print("  predictions.csv has no '<checkpoint>:<rule>' columns",
              file=sys.stderr)
        return None, None
    wide = wide.set_index(idc)
    wide.index = wide.index.astype(str)
    print(f"  predictions: {pc} ({len(wide)} patients, {len(arms)} arms)")
    return wide, arms


def load_truth(a, wide=None):
    """Reference standard per patient id, as a Series of labels.

    Order of preference: a `reference` column in predictions.csv; --truth
    CSV; the ingest stage's patients.csv (`--patients`, else auto-found under
    the data roots). Never inferred from the predictions themselves."""
    import pandas as pd
    if wide is not None:
        rc = next((c for c in REF_COLUMNS if c in wide.columns), None)
        if rc:
            print(f"  reference standard: predictions.csv column '{rc}'")
            return wide[rc].astype(str)
    src = None
    if getattr(a, "truth", None):
        src = Path(a.truth)
        if not src.is_file():
            print(f"  --truth {src} not found", file=sys.stderr)
            src = None
    if src is None:
        src = find_artefact(getattr(a, "patients", None) or
                            getattr(a, "data", None), "patients.csv",
                            DATA_ROOTS)
    if src is None:
        refuse("reference standard", "no reference column, no --truth, and "
               "no patients.csv under the data roots (--patients PATH)")
        return None
    t = pd.read_csv(src)
    idc = _pick_col(t, ID_COLUMNS, "patient-id")
    rc = _pick_col(t, REF_COLUMNS, "reference")
    if idc is None or rc is None:
        return None
    ser = t.drop_duplicates(subset=[idc]).set_index(idc)[rc].astype(str)
    ser.index = ser.index.astype(str)
    print(f"  reference standard: {src} column '{rc}' ({len(ser)} patients, "
          f"{int(ser.map(is_negative).sum())} negative)")
    return ser


def cohort_counts(a, res: dict):
    """(n_infected, n_uninfected, n_patients) from results.json when it
    carries them, else from the reference standard."""
    denom = (res or {}).get("cohort") or {}
    n_pos, n_neg, n_all = (denom.get("n_infected"), denom.get("n_uninfected"),
                           denom.get("n_patients"))
    if all(isinstance(x, int) and x > 0 for x in (n_pos, n_neg, n_all)):
        return n_pos, n_neg, n_all
    truth = load_truth(a)
    if truth is None:
        return None
    n_neg = int(truth.map(is_negative).sum())
    n_all = int(len(truth))
    return n_all - n_neg, n_neg, n_all


def _describe(obj, depth=0, max_depth=3, out=None):
    """Key structure of a JSON object, no values --- so a reader can map the
    engine's schema to this module's expectations without leaking numbers."""
    out = out if out is not None else []
    pad = "  " * depth
    if isinstance(obj, dict):
        for k, v in list(obj.items())[:60]:
            kind = type(v).__name__
            size = f"[{len(v)}]" if isinstance(v, (list, dict)) else ""
            out.append(f"{pad}{k}: {kind}{size}")
            if depth < max_depth and isinstance(v, dict):
                _describe(v, depth + 1, max_depth, out)
            elif depth < max_depth and isinstance(v, list) and v \
                    and isinstance(v[0], dict):
                out.append(f"{pad}  [0]:")
                _describe(v[0], depth + 2, max_depth, out)
    return out


def cmd_inspect(a, M: Macros) -> int:
    """Where every input artefact is (or is not), and the shape of
    results.json. Paste this back when a refusal is unexpected."""
    print("== artefacts ==")
    for name, roots, explicit in (("results.json", RESULT_ROOTS, a.results),
                                  ("factorial.csv", RESULT_ROOTS, a.results),
                                  ("predictions.csv", RESULT_ROOTS, a.results),
                                  ("patients.csv", DATA_ROOTS,
                                   a.patients or a.data),
                                  ("geometry_exclusions.json", DATA_ROOTS,
                                   a.data)):
        f = find_artefact(explicit, name, roots)
        print(f"  {name:28s} {'FOUND ' + str(f) if f else 'absent'}")
    rj = find_artefact(a.results, "results.json", RESULT_ROOTS)
    if rj:
        print("== results.json structure (keys only) ==")
        for line in _describe(_read_json(rj)):
            print("  " + line)
    pc = find_artefact(a.results, "predictions.csv", RESULT_ROOTS)
    if pc:
        import pandas as pd
        head = pd.read_csv(pc, nrows=2)
        print("== predictions.csv columns ==")
        print("  " + ", ".join(map(str, head.columns[:40]))
              + (" ..." if len(head.columns) > 40 else ""))
    pt = find_artefact(a.patients or a.data, "patients.csv", DATA_ROOTS)
    if pt:
        import pandas as pd
        head = pd.read_csv(pt, nrows=2)
        print("== patients.csv columns ==")
        print("  " + ", ".join(map(str, head.columns)))
    return EXIT_OK


# --------------------------------------------------------------------------- #
# N3 / N7 --- spans, composition, cellwise intervals
# --------------------------------------------------------------------------- #

def cmd_spans(a, M: Macros) -> int:
    try:
        import pandas as pd
    except ImportError:
        refuse("spans", "pandas is required (already a suite dependency)")
        return EXIT_PRECONDITION
    fc = find_artefact(a.results, "factorial.csv", RESULT_ROOTS)
    if fc is None:
        refuse("spans", "no factorial.csv (mag writes it beside "
                        "results.json; pass --results <that directory>)")
        return EXIT_PRECONDITION
    fac = pd.read_csv(fc)
    print(f"  factorial: {fc} ({len(fac)} cells)")
    need = {"rule", "checkpoint", "accuracy"}
    if not need <= set(fac.columns):
        refuse("spans", f"factorial.csv lacks {need - set(fac.columns)}")
        return EXIT_PRECONDITION

    # the rule span is a statement about DECISION RULES, so it is taken over
    # exactly the set the engine's apportionment models (attribution.n_rules
    # == 10): the bounds B0/B1/B2 and the fitted rules are not rules of the
    # comparison and must not enter the marginal. Without this restriction a
    # bound can tie the minimum rule (here B0 and R6 both sit at 31.8%) and
    # be mis-named as the composition, and the ex-density span is left
    # contaminated by the bound.
    design = _apportionment_rules(a)
    if design:
        fac = fac[fac["rule"].isin(design)]
    else:
        fac = fac[fac["rule"] != "B1"]  # fallback: drop only the oracle bound
    marg_rule = fac.groupby("rule")["accuracy"].mean().sort_values()
    marg_ck = fac.groupby("checkpoint")["accuracy"].mean().sort_values()

    span_rule = float(marg_rule.max() - marg_rule.min())
    span_ck = float(marg_ck.max() - marg_ck.min())
    lo_rule, hi_rule = marg_rule.index[0], marg_rule.index[-1]

    no_r6 = marg_rule.drop(index=[r for r in ("R6", "R6b")
                                  if r in marg_rule.index])
    span_ex = float(no_r6.max() - no_r6.min())

    M.set("spreadRuleComposition",
          f"the rule span is the distance between {hi_rule} "
          f"({_pct(marg_rule.max())}) and {lo_rule} ({_pct(marg_rule.min())})")
    M.set("spreadRuleExR6", _pct(span_ex))
    # the ex-R6 DIFFERENCE of spans, the companion to the pre-declared
    # contrast (rule span minus checkpoint span); descriptive, and reported
    # only beside the level counts and the composition
    M.set("spreadContrastExR6",
          f"{100 * (span_ex - span_ck):+.1f} percentage points")
    M.set("spreadRuleRecheck", _pct(span_rule))
    M.set("spreadCkptRecheck", _pct(span_ck))
    M.set("ruleMarginalTable", " ".join(
        f"{r} & {_pp(v)} \\\\" for r, v in marg_rule.items()))

    # cross-check against the engine's own macros when present [audit rule]
    rj = find_artefact(a.results, "results.json", RESULT_ROOTS)
    res = (_read_json(rj) if rj else None) or {}
    attr = (res.get("attribution") or {}).get("contrast") or {}
    if attr.get("rule_spread") is not None:
        gap = abs(float(attr["rule_spread"]) - span_rule)
        if gap > 0.005:
            print(f"DISAGREE spans: engine rule_spread "
                  f"{attr['rule_spread']} vs recheck {span_rule:.4f}",
                  file=sys.stderr)
            return EXIT_DISAGREE

    # Wilson intervals per cell [N7] --- needs denominators
    counts = cohort_counts(a, res)
    if counts:
        n_pos, n_neg, n_all = counts
        rows = []
        for _, r in fac.iterrows():
            cells = []
            for col, n in (("accuracy", n_all), ("sensitivity", n_pos),
                           ("specificity", n_neg)):
                v = r.get(col)
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    cells.append("---")
                    continue
                k = round(float(v) * n)
                lo, hi = wilson(k, n)
                cells.append(f"{_pp(float(v))} ({_pp(lo)}--{_pp(hi)})")
            rows.append(f"{r['rule']} & {r['checkpoint']} & "
                        + " & ".join(cells) + r" \\")
        M.set("mainFactorialCiTable", " ".join(rows))
    else:
        refuse("mainFactorialCiTable",
               "no cohort denominators in results.json and no reference "
               "standard found to derive them from")
    return EXIT_OK


# --------------------------------------------------------------------------- #
# N2 / N4 --- symmetric permutation nulls
# --------------------------------------------------------------------------- #

def _apportionment_rules(a) -> set | None:
    """The rule set the engine's apportionment models: the decision rules,
    excluding the fitted rules and the oracle/comparator bounds. Read from
    factorial.csv (`fitted`==False and `family`!='bound'), never typed. A
    symmetric permutation null across rule x checkpoint needs a complete
    (rectangular) design, so a rule the archive only measures on one
    checkpoint --- e.g. the reconstruction-only comparator B2 --- cannot
    enter it; this is also exactly the set the engine reports on
    (attribution.n_rules == 10)."""
    try:
        import pandas as pd
    except ImportError:
        return None
    fc = find_artefact(a.results, "factorial.csv", RESULT_ROOTS)
    if fc is None:
        return None
    fac = pd.read_csv(fc)
    if not {"rule", "fitted", "family"} <= set(fac.columns):
        return None
    def _is_true(v) -> bool:
        return str(v).strip().lower() in ("true", "1", "yes")
    keep = fac[(~fac["fitted"].map(_is_true))
               & (fac["family"].astype(str).str.lower() != "bound")]
    return set(keep["rule"].astype(str))


def _load_grid(a, what: str = "nulls"):
    """patient x rule x checkpoint SPECIES-correctness grid from
    predictions.csv and the reference standard.

    Restricted to a complete (rectangular) rule x checkpoint design: the
    engine's apportionment rule set, intersected with the rules present on
    every checkpoint. Without this a rule measured on a single checkpoint
    (the reconstruction-only comparator B2) makes the design ragged and the
    symmetric permutation null ill-defined."""
    try:
        import pandas as pd
    except ImportError:
        refuse(what, "pandas is required")
        return None
    wide, arms = load_predictions(a.results)
    if wide is None:
        refuse(what, "predictions.csv not found or not in the expected "
                     "`patient_id` + `<checkpoint>:<rule>` shape")
        return None
    truth = load_truth(a, wide)
    if truth is None:
        refuse(what, "no reference standard; a correctness grid cannot be "
                     "built without it")
        return None
    common = wide.index.intersection(truth.index)
    if len(common) < len(wide):
        print(f"  ! {len(wide) - len(common)} predicted patient(s) have no "
              f"reference label and are dropped", file=sys.stderr)

    # which rules on which checkpoints does the archive actually carry?
    ck_of_rule: dict[str, set] = {}
    for c in arms:
        ck, rid = c.split(":", 1)
        if rid == "B1":                       # the oracle is a cache bound
            continue
        ck_of_rule.setdefault(rid, set()).add(ck)
    all_cks = set().union(*ck_of_rule.values()) if ck_of_rule else set()

    design = _apportionment_rules(a)          # the engine's 10-rule set
    if design is None:                        # fall back to "present everywhere"
        design = {r for r, cks in ck_of_rule.items() if cks == all_cks}
    # keep only design rules that are complete across every checkpoint
    keep = {r for r in design
            if r in ck_of_rule and ck_of_rule[r] == all_cks}
    dropped = sorted(set(ck_of_rule) - keep)
    if dropped:
        print(f"  grid: {len(keep)} rules x {len(all_cks)} checkpoints "
              f"(rectangular apportionment design); excluded {', '.join(dropped)} "
              f"(fitted, a bound, or not measured on every checkpoint)",
              file=sys.stderr)

    rows = []
    for c in arms:
        ck, rid = c.split(":", 1)
        if rid not in keep:
            continue
        col = wide.loc[common, c].astype(str)
        for pid, call in col.items():
            rows.append((pid, rid, ck,
                         1.0 if call.strip().lower()
                         == truth[pid].strip().lower() else 0.0))
    return pd.DataFrame(rows,
                        columns=["patient_id", "rule", "checkpoint", "y"])


def _spans_of(df) -> tuple[float, float]:
    mr = df.groupby("rule")["y"].mean()
    mc = df.groupby("checkpoint")["y"].mean()
    return float(mr.max() - mr.min()), float(mc.max() - mc.min())


def _symmetric_permutation_summary(values, n_rules: int, n_checkpoints: int,
                                   reps: int, seed: int,
                                   observed_rule: float,
                                   observed_checkpoint: float,
                                   batch_size: int = 64) -> dict:
    """Run the two symmetric permutation nulls with bounded vectorisation.

    This is an execution-only optimisation of the original construction. It
    preserves ``random.Random(seed)``, the number and order of calls to
    ``shuffle``, both row/column traversal orders, and both test statistics.
    The RNG permutations are generated one replicate at a time in the same
    sequence as the reference implementation. Their application and marginal
    reductions are then vectorised in bounded batches, avoiding a full grid
    copy and a Python-level reduction for every shuffled row.

    For this analysis ``values`` is a complete patient x (rule*checkpoint)
    correctness matrix containing only 0/1 values. Missing, ragged or
    non-binary input is refused rather than imputed or silently dropped.
    """
    import numpy as np

    arr = np.asarray(values)
    if arr.ndim != 2 or arr.shape[1] != n_rules * n_checkpoints:
        raise ValueError("permutation grid must be a complete patient x rule x checkpoint matrix")
    if not np.isfinite(arr).all() or not np.isin(arr, (0, 1)).all():
        raise ValueError("permutation grid must contain finite binary correctness values")
    if reps < 1 or n_rules < 2 or n_checkpoints < 2:
        raise ValueError("permutation reps and factorial dimensions must be positive")
    if batch_size < 1:
        raise ValueError("permutation batch_size must be positive")

    arr = np.ascontiguousarray(arr, dtype=np.int8)
    grid = arr.reshape(arr.shape[0], n_rules, n_checkpoints)
    grid_t = grid.transpose(0, 2, 1)
    n_patients = arr.shape[0]
    rng = random.Random(seed)
    ck_base = list(range(n_checkpoints))
    ck_perm = ck_base.copy()
    rule_base = list(range(n_rules))
    rule_perm = rule_base.copy()

    r_ck = r_rule = 0
    null_ck_sum = null_rule_sum = 0.0
    ck_den = float(n_patients * n_rules)
    rule_den = float(n_patients * n_checkpoints)

    for batch_start in range(0, reps, batch_size):
        batch_n = min(batch_size, reps - batch_start)
        # The index tensor stores, for each patient/rule, the source checkpoint
        # index at each destination checkpoint. int8 is sufficient because the
        # supplied factorial has only three checkpoints.
        ck_indices = np.empty((batch_n, n_patients, n_rules, n_checkpoints),
                              dtype=np.int8)
        # For the mirror null, it stores the source rule at each destination
        # rule, separately within each patient x checkpoint.
        rule_indices = np.empty((batch_n, n_patients, n_checkpoints, n_rules),
                                 dtype=np.int8)

        # Keep this outer order exact: for each replicate, consume all
        # checkpoint shuffles, then all rule shuffles, before the next replicate.
        for bi in range(batch_n):
            for ri in range(n_rules):
                for pi in range(n_patients):
                    ck_perm[:] = ck_base
                    rng.shuffle(ck_perm)
                    ck_indices[bi, pi, ri, :] = ck_perm
            for pi in range(n_patients):
                for ci in range(n_checkpoints):
                    rule_perm[:] = rule_base
                    rng.shuffle(rule_perm)
                    rule_indices[bi, pi, ci, :] = rule_perm

        # Same permutations and marginal means as the former per-row loop,
        # applied in NumPy over the bounded batch.
        ck_grid = np.broadcast_to(grid, ck_indices.shape)
        ck_values = np.take_along_axis(ck_grid, ck_indices, axis=3)
        mck = ck_values.mean(axis=(1, 2))
        spans_ck = mck.max(axis=1) - mck.min(axis=1)
        null_ck_sum += float(spans_ck.sum())
        r_ck += int(np.count_nonzero(spans_ck >= observed_checkpoint))

        rule_grid = np.broadcast_to(grid_t, rule_indices.shape)
        rule_values = np.take_along_axis(rule_grid, rule_indices, axis=3)
        mr = rule_values.mean(axis=(1, 2))
        spans_rule = mr.max(axis=1) - mr.min(axis=1)
        null_rule_sum += float(spans_rule.sum())
        r_rule += int(np.count_nonzero(spans_rule >= observed_rule))

    return {
        "reps": int(reps), "seed": int(seed),
        "exceed_checkpoint": int(r_ck), "exceed_rule": int(r_rule),
        "mean_checkpoint_span": float(null_ck_sum / reps),
        "mean_rule_span": float(null_rule_sum / reps),
    }


def cmd_nulls(a, M: Macros) -> int:
    df = _load_grid(a)
    if df is None:
        return EXIT_PRECONDITION
    B = int(a.reps)
    obs_rule, obs_ck = _spans_of(df)
    rules = sorted(df["rule"].unique())
    cks = sorted(df["checkpoint"].unique())
    piv = df.pivot_table(index="patient_id", columns=["rule", "checkpoint"],
                         values="y", observed=True).sort_index(axis=1)
    try:
        summary = _symmetric_permutation_summary(
            piv.to_numpy(), len(rules), len(cks), B, int(a.seed),
            obs_rule, obs_ck)
    except ValueError as exc:
        refuse("nulls", str(exc))
        return EXIT_PRECONDITION
    r_ck = summary["exceed_checkpoint"]
    r_rule = summary["exceed_rule"]
    null_ck_sum = summary["mean_checkpoint_span"] * B
    null_rule_sum = summary["mean_rule_span"] * B

    M.set("permB", f"{B:,}")
    M.set("permNullRuleMean", _pct(null_rule_sum / B))
    M.set("permNullCkptMean", _pct(null_ck_sum / B))
    M.set("permRuleP", f"{mc_p(r_rule, B):.4f}")
    M.set("permCkptPRecheck", f"{mc_p(r_ck, B):.4f}")
    M.set("permNullSentence",
          f"permutation nulls were constructed symmetrically for the two "
          f"factors (B = {B:,} each; p-values are (1+r)/(1+B)): permuting "
          f"each rule's values across checkpoints within patient gave a mean "
          f"null checkpoint span of {_pct(null_ck_sum / B)} against the "
          f"observed {_pct(obs_ck)} (p = {mc_p(r_ck, B):.4f}); permuting "
          f"rule labels within patient and checkpoint --- which leaves every "
          f"patient and checkpoint marginal untouched --- gave a mean null "
          f"rule span of {_pct(null_rule_sum / B)} against the observed "
          f"{_pct(obs_rule)} (p = {mc_p(r_rule, B):.4f})")
    return EXIT_OK


# --------------------------------------------------------------------------- #
# N1 / N6 --- paired comparisons (registered recheck + source companion)
# --------------------------------------------------------------------------- #

def _paired(df, truth_positive: bool, ck: str, cand="R4", comp="R0"):
    """b, c, n over the truth-positive or truth-negative patients."""
    sub = df[(df["checkpoint"] == ck) & (df["rule"].isin([cand, comp]))]
    piv = sub.pivot_table(index="patient_id", columns="rule", values="y")
    piv = piv.dropna()
    b = int(((piv[cand] == 1) & (piv[comp] == 0)).sum())
    c = int(((piv[cand] == 0) & (piv[comp] == 1)).sum())
    return b, c, len(piv)


def cmd_paired(a, M: Macros) -> int:
    """The source-condition companion [N1], POST HOC by declaration, plus a
    recheck of the registered matched-condition 2x2 against the engine."""
    try:
        import pandas as pd
    except ImportError:
        refuse("paired", "pandas is required")
        return EXIT_PRECONDITION

    rj = find_artefact(a.results, "results.json", RESULT_ROOTS)
    res = (_read_json(rj) if rj else None) or {}
    conf = res.get("confirmatory") or {}
    ck = a.checkpoint or conf.get("checkpoint") or "rtdetr"

    outcomes = []
    for tag, results_dir in (("matched", a.results),
                             ("source", a.results_source)):
        if tag == "source" and not results_dir:
            refuse("paired[source]",
                   "no --results-source given. Build the source condition "
                   "on the SAME cache (no re-detection):  python "
                   "run_experiment.py --root <archive> --stages analyse "
                   "--condition source --out <cache dir> --results "
                   "results_source --force-reconstruction")
            continue
        # For the source branch, the predictions MUST come from the source
        # results directory itself --- never fall back to the matched
        # `results/` via RESULT_ROOTS, which would silently report the matched
        # 2x2 as though it were the source condition. If the source analyse
        # stage was refused (reconstruction gate) it writes no predictions.csv,
        # and that must surface as a refusal, not a wrong number.
        if tag == "source" and not (Path(results_dir) / "predictions.csv").is_file():
            refuse("paired[source]",
                   f"{results_dir}/predictions.csv not found: the source "
                   f"analyse stage did not complete (the reconstruction gate "
                   f"stops before writing predictions). Re-run with "
                   f"--force-reconstruction so the source predictions are "
                   f"produced.")
            continue
        wide, arms = load_predictions(results_dir)
        if wide is None:
            refuse(f"paired[{tag}]", "predictions.csv not found")
            continue
        truth = load_truth(a, wide)
        if truth is None:
            refuse(f"paired[{tag}]", "no reference standard available")
            continue
        common = wide.index.intersection(truth.index)
        neg_ids = [p for p in common if is_negative(truth[p])]
        pos_ids = [p for p in common if not is_negative(truth[p])]
        rows = []
        for col in arms:
            ck_i, rid = col.split(":", 1)
            if ck_i != ck or rid not in (a.candidate, a.comparator):
                continue
            calls = wide.loc[common, col].astype(str)
            for pid, call in calls.items():
                infected_call = not is_negative(call)
                if pid in pos_ids:
                    rows.append((pid, rid, ck_i, "sens",
                                 1.0 if infected_call else 0.0))
                else:
                    rows.append((pid, rid, ck_i, "spec",
                                 0.0 if infected_call else 1.0))
        sdf = pd.DataFrame(rows, columns=["patient_id", "rule", "checkpoint",
                                          "endpoint", "y"])
        if sdf.empty:
            refuse(f"paired[{tag}]", f"no {a.candidate}/{a.comparator} "
                                     f"columns for checkpoint {ck} among "
                                     f"{sorted(set(c.split(':')[0] for c in arms))}")
            continue
        if tag == "source":
            # [N9] the comparator's own split under the published operating
            # point, like-for-like with the source publication's 40/54 and
            # 95/116 --- read from the same grid, never typed.
            comp = sdf[sdf["rule"] == a.comparator]
            neg = comp[comp["endpoint"] == "spec"]
            pos = comp[comp["endpoint"] == "sens"]
            if len(neg) and len(pos):
                M.set("reconNegSplit", f"{int(neg['y'].sum())} of {len(neg)}")
                M.set("reconPosSplit", f"{int(pos['y'].sum())} of {len(pos)}")
        for endpoint in ("spec", "sens"):
            e = sdf[sdf["endpoint"] == endpoint]
            b, c, n = _paired(e, endpoint == "sens", ck,
                              a.candidate, a.comparator)
            p = mcnemar_exact_one_sided(b, c)
            lower = tango_lower_bound(b, c, n)
            prefix = "src" if tag == "source" else "recheck"
            ep = "Spec" if endpoint == "spec" else "Sens"
            M.set(f"{prefix}{ep}B", str(b))
            M.set(f"{prefix}{ep}C", str(c))
            M.set(f"{prefix}{ep}N", str(n))
            M.set(f"{prefix}{ep}P", "$<$0.0001" if p < 1e-4 else f"{p:.4f}")
            M.set(f"{prefix}{ep}TangoLower", f"{100 * lower:+.1f}")
            if tag == "matched" and endpoint == "spec":
                # [N6] the governing (score-type) interval for the registered
                # specificity difference, two-sided 95%, in percentage points
                lo2, hi2 = tango_interval(b, c, n)
                M.set("specDeltaCiScore", f"{100 * lo2:.1f} to {100 * hi2:.1f}")
            print(f"  {tag:8s} {endpoint}: b={b} c={c} n={n} p={p:.3g} "
                  f"tango_lower={100 * lower:+.1f}pp")
            outcomes.append((tag, endpoint, b, c, n, p, lower))

    # The reconstruction's own screening split (the published operating
    # point) is already carried by the completed run: the reconstruction
    # comparator arm (the `B2` bound on the reconstruction checkpoint) is
    # built under condition="source", and its confusion counts in
    # factorial.csv are exactly reconNegSplit (tn of n_uninfected) and
    # reconPosSplit (tp of n_infected). Recover them from that arm rather
    # than demand a separate source build --- this reads the completed run,
    # and is cross-checked against reconstruction.{specificity,sensitivity}.
    if not M.has("reconNegSplit") or not M.has("reconPosSplit"):
        rec = res.get("reconstruction") or {}
        rck = rec.get("checkpoint")
        fc = find_artefact(a.results, "factorial.csv", RESULT_ROOTS)
        if rck and fc is not None:
            try:
                import pandas as pd
                fac = pd.read_csv(fc)
                row = fac[(fac["checkpoint"] == rck) & (fac["rule"] == "B2")]
                if len(row) == 1:
                    r = row.iloc[0]
                    tn, fp = int(r["tn"]), int(r["fp"])
                    tp, fn = int(r["tp"]), int(r["fn"])
                    # audit: the arm must reproduce the engine's reconstruction
                    spec_ok = abs(tn / (tn + fp) - float(rec.get("specificity", -9))) < 5e-3
                    sens_ok = abs(tp / (tp + fn) - float(rec.get("sensitivity", -9))) < 5e-3
                    if spec_ok and sens_ok:
                        M.set("reconNegSplit", f"{tn} of {tn + fp}")
                        M.set("reconPosSplit", f"{tp} of {tp + fn}")
                        print(f"  reconstruction split from {rck}:B2 (condition "
                              f"source): spec {tn} of {tn + fp}, sens {tp} of "
                              f"{tp + fn}")
                    else:
                        print(f"DISAGREE recon-split: {rck}:B2 confusion does "
                              f"not match reconstruction rates", file=sys.stderr)
                        return EXIT_DISAGREE
            except Exception as e:                       # never fabricate
                print(f"  reconstruction split not recovered: {e}",
                      file=sys.stderr)

    if not outcomes:
        return EXIT_PRECONDITION

    # cross-check the matched recheck against the engine's macros
    mc = conf.get("mcnemar") or {}
    got_b = next((b for t, e, b, c, n, p, lo in outcomes
                  if t == "matched" and e == "spec"), None)
    if mc.get("b") is not None and got_b is not None \
            and int(mc["b"]) != got_b:
        print(f"DISAGREE paired: engine b={mc['b']} vs recheck b={got_b}",
              file=sys.stderr)
        return EXIT_DISAGREE

    if any(o[0] == "source" for o in outcomes):
        M.set("srcCompanionSentence",
              "under the published operating point (source condition), on "
              "the same cached detections and the same patients, the paired "
              "comparison of the candidate against the now-functioning "
              "comparator is reported above; this companion analysis is "
              "post hoc, was added at revision in response to peer review, "
              "and carries no confirmatory decision")
    return EXIT_OK


# --------------------------------------------------------------------------- #
# N11 --- calibration references
# --------------------------------------------------------------------------- #

def cmd_calibration(a, M: Macros) -> int:
    rj = find_artefact(a.results, "results.json", RESULT_ROOTS)
    res = (_read_json(rj) if rj else None) or {}
    counts = cohort_counts(a, res)
    if not counts:
        refuse("calibration", "no cohort denominators in results.json and no "
                              "reference standard to derive them from")
        return EXIT_PRECONDITION
    n_pos, n_neg, _n_all = counts
    prev = n_pos / (n_pos + n_neg)
    M.set("brierNoSkill", f"{prev * (1 - prev):.4f}")
    M.set("brierNoSkillSentence",
          f"a constant predictor at the cohort prevalence scores a Brier of "
          f"{prev * (1 - prev):.4f}; any value above it is worse than no "
          f"skill")
    cal = res.get("calibration") or {}
    bins = cal.get("bins") or {}
    if bins:
        for name, spec in sorted(bins.items()):
            occ = spec.get("occupancies")
            if occ:
                M.set(f"eceBins{name.capitalize()}", str(len(occ)))
                M.set(f"eceOcc{name.capitalize()}",
                      "/".join(str(int(x)) for x in occ))
    else:
        refuse("eceBins*", "results.json calibration block carries no "
                           "per-map binning; re-run `mag report` at "
                           ">= the engine version that writes it")
    return EXIT_OK


# --------------------------------------------------------------------------- #
# N10 --- geometry sanitisation into the manuscript
# --------------------------------------------------------------------------- #

def cmd_geometry(a, M: Macros) -> int:
    p = find_artefact(a.data, "geometry_exclusions.json", DATA_ROOTS)
    doc = _read_json(p) if p else None
    if doc is None:
        refuse("geometry", "no geometry_exclusions.json (written by "
                           "run_experiment.sanitise_geometry into the cache "
                           "directory; pass --data <that directory>)")
        return EXIT_PRECONDITION
    recs = doc if isinstance(doc, list) else doc.get("excluded") or []
    total = sum(int(r.get("n", r.get("count", 0))) for r in recs) \
        if recs and isinstance(recs[0], dict) else int(doc.get("total", 0))
    above = sum(int(r.get("above_0_25", 0)) for r in recs) \
        if recs and isinstance(recs[0], dict) else int(doc.get("above_0_25",
                                                              0))
    M.set("geomExcluded", f"{total:,}")
    M.set("geomExcludedAbove25", f"{above:,}")
    M.set("geomSentence",
          f"{total:,} boxes with non-positive area were removed from the "
          f"caches before any condition read them, of which {above:,} "
          f"scored at or above the published 0.25 operating point; the "
          f"exclusion record is released with the analysis")
    return EXIT_OK


# --------------------------------------------------------------------------- #
# N13 --- family sizes, one macro per statistic
# --------------------------------------------------------------------------- #

def cmd_families(a, M: Macros) -> int:
    rj = find_artefact(a.results, "results.json", RESULT_ROOTS)
    res = (_read_json(rj) if rj else None) or {}
    missing = []
    fam = {
        "familyFactorialTable": ("main table", 6,
                                 "the six rules of Table 3 (five rules and "
                                 "the oracle bound)"),
    }
    attr = res.get("attribution") or {}
    n_rules = attr.get("n_rules") or (attr.get("contrast") or {}).get("n_rules")
    if not n_rules:
        # derive from factorial.csv (the same rule set the engine models),
        # and say so in the macro
        fc = find_artefact(a.results, "factorial.csv", RESULT_ROOTS)
        if fc is not None:
            import pandas as pd
            rules = sorted(set(pd.read_csv(fc)["rule"]) - {"B1"})
            n_rules = len(rules)
            print(f"  familyGee derived from factorial.csv: {n_rules} rules "
                  f"({', '.join(rules)})")
    if n_rules:
        fam["familyGee"] = ("GEE / spans", int(n_rules),
                            "the rules entering the patient-clustered model, "
                            "excluding the oracle")
    else:
        missing.append("familyGee")
    sweep = res.get("sweep") or res.get("reconstruction_sweep") or {}
    if not sweep.get("n_rules") and isinstance(sweep.get("rules"), list):
        sweep = dict(sweep, n_rules=len(sweep["rules"]))
    if sweep.get("n_rules"):
        fam["familySweep"] = ("reconstruction sweep", int(sweep["n_rules"]),
                              "the rules swept against the published total")
    else:
        missing.append("familySweep")
    nulls = res.get("nulls") or {}
    wc = res.get("wc") or res.get("selection_null") or \
        res.get("winners_curse") or nulls.get("winners_curse") or {}
    # the engine records the cell count under winners_curse.detail.n_cells
    if not wc.get("n_cells") and isinstance(wc.get("detail"), dict) \
            and wc["detail"].get("n_cells"):
        wc = dict(wc, n_cells=wc["detail"]["n_cells"])
    if not wc.get("n_cells") and wc.get("cells"):
        wc = dict(wc, n_cells=len(wc["cells"]) if isinstance(wc["cells"], list)
                  else wc["cells"])
    if wc.get("n_cells"):
        fam["familySelectionNull"] = ("selection null", int(wc["n_cells"]),
                                      "the cells the null maximises over")
    else:
        missing.append("familySelectionNull")
    for k, (where, n, what) in fam.items():
        M.set(k, f"{n} ({what})")
    if missing:
        refuse("families", "absent in results.json: " + ", ".join(missing)
               + " --- re-run `mag report` at an engine version that writes "
                 "the family sizes; do NOT type them")
    M.set("familySentence",
          "each statistic in this paper names the rule family it is "
          "computed over; the families differ by design and are listed in "
          "Methods")
    return EXIT_OK


# --------------------------------------------------------------------------- #
# N14 --- the comparator's threshold, from the registration, never typed
# --------------------------------------------------------------------------- #

def cmd_registration(a, M: Macros) -> int:
    """Reads the registered rule parameters (registration.json, exported
    from the OSF registration or the engine's rules module) and emits R0's
    threshold and its provenance. If the registration fixed no explicit R0
    threshold, that fact is emitted verbatim --- it bears on the degeneracy
    mechanism and must not be papered over."""
    p = Path(a.registration) if a.registration else None
    doc = _read_json(p) if p else None
    if doc is None:
        refuse("registration", "no registration file given/found "
                               "(--registration registration.json)")
        return EXIT_PRECONDITION
    r0 = (doc.get("rules") or {}).get("R0") or {}
    thr = r0.get("threshold")
    src = r0.get("source") or r0.get("provenance")
    if thr is None:
        M.set("r0Threshold", "0 (any positive evidence)")
        M.set("r0ThresholdSource",
              "the registration fixed no explicit threshold for R0: the "
              "documented rule calls a patient infected on any positive "
              "summed evidence, which is the mechanism of its degeneracy "
              "under an unfloored condition")
    else:
        M.set("r0Threshold", str(thr))
        M.set("r0ThresholdSource", str(src or "registration, source field "
                                                "absent --- [FILL]"))
    return EXIT_OK


# --------------------------------------------------------------------------- #
# N12 --- cohort duplication check, from the manifest
# --------------------------------------------------------------------------- #

def cmd_cohort(a, M: Macros) -> int:
    """Two centres in the v4.0 cohort table carry identical species rows.
    Check the cohort file (patients.csv from the ingest stage, or the
    archive manifest via --manifest): do the two centres' patients share
    identifiers?"""
    try:
        import pandas as pd
    except ImportError:
        refuse("cohort", "pandas is required")
        return EXIT_PRECONDITION
    src = Path(a.manifest) if a.manifest else None
    if src is None or not src.is_file():
        src = find_artefact(a.patients or a.data, "patients.csv", DATA_ROOTS)
    if src is None:
        refuse("cohort", "no patients.csv under the data roots and no "
                         "--manifest <csv>")
        return EXIT_PRECONDITION
    df = pd.read_csv(src)
    idc = _pick_col(df, ID_COLUMNS, "patient-id")
    cc = _pick_col(df, ("centre", "center", "site", "hospital"), "centre")
    sc = _pick_col(df, REF_COLUMNS, "species")
    if not (idc and cc and sc):
        refuse("cohort", f"{src} lacks an id/centre/species column")
        return EXIT_PRECONDITION
    pc = _pick_col(df, ("partition", "split", "set"), "partition")
    if pc:
        t = df[df[pc].astype(str).str.lower().isin(("test", "testing"))]
        t = t if len(t) else df
    else:
        t = df
    t = t.drop_duplicates(subset=[idc])
    rows = t.groupby(cc)[sc].value_counts().unstack(fill_value=0)
    dup_pairs = []
    idx = list(rows.index)
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            if (rows.loc[idx[i]] == rows.loc[idx[j]]).all():
                shared = set(t[t[cc] == idx[i]][idc].astype(str)) \
                    & set(t[t[cc] == idx[j]][idc].astype(str))
                dup_pairs.append((idx[i], idx[j], len(shared)))
    print(f"  cohort: {src}, {len(t)} patients over {len(idx)} centres; "
          f"identical species rows: {len(dup_pairs)} pair(s)")
    if not dup_pairs:
        M.set("cohortDupCheck", "no two centres share a species row")
    else:
        parts = []
        for x, y, n in dup_pairs:
            parts.append(f"{x} and {y} carry identical species rows and "
                         f"share {n} patient identifier(s)"
                         + ("; the rows are a coincidence of distinct "
                            "patients" if n == 0 else
                            "; this is a duplication and every downstream "
                            "count must be re-emitted"))
        M.set("cohortDupCheck", "; ".join(parts))
    return EXIT_OK


# --------------------------------------------------------------------------- #

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cmd", choices=("inspect", "spans", "nulls", "paired",
                                   "calibration", "geometry", "families",
                                   "registration", "cohort", "all"))
    p.add_argument("--patients", default=None,
                   help="patients.csv from the ingest stage (the reference "
                        "standard and cohort file); auto-found under "
                        + ", ".join(DATA_ROOTS) + " when omitted")
    p.add_argument("--registration", default="registration.json",
                   help="registered rule parameters (exported from OSF or "
                        "the engine's rules module) for the R0 threshold")
    p.add_argument("--manifest", default=None,
                   help="the archive manifest CSV, for the cohort "
                        "duplication check")
    p.add_argument("--results", default=None,
                   help="the engine's results directory (results.json, "
                        "factorial.csv, predictions.csv); auto-found under "
                        + ", ".join(RESULT_ROOTS) + " when omitted")
    p.add_argument("--results-source", dest="results_source", default=None,
                   help="a second build directory produced with "
                        "--condition source, for the post hoc companion")
    p.add_argument("--data", default=None,
                   help="the cache/data directory (patients.csv, "
                        "geometry_exclusions.json); auto-found under "
                        + ", ".join(DATA_ROOTS) + " when omitted")
    p.add_argument("--truth", default=None,
                   help="CSV with patient_id,reference when predictions.csv "
                        "carries no reference column")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--candidate", default="R4")
    p.add_argument("--comparator", default="R0")
    p.add_argument("--reps", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="revision.tex")
    a = p.parse_args(argv)

    M = Macros()
    cmds = {"inspect": cmd_inspect,
            "spans": cmd_spans, "nulls": cmd_nulls, "paired": cmd_paired,
            "calibration": cmd_calibration, "geometry": cmd_geometry,
            "families": cmd_families, "registration": cmd_registration,
            "cohort": cmd_cohort}
    order = [c for c in cmds if c != "inspect"] if a.cmd == "all" \
        else [a.cmd]
    if a.cmd == "inspect":
        return cmd_inspect(a, M)
    worst = EXIT_OK
    for c in order:
        rc = cmds[c](a, M)
        worst = max(worst, rc if rc != EXIT_PRECONDITION or a.cmd != "all"
                    else EXIT_OK)  # in `all`, a refused optional stays soft
        if rc == EXIT_DISAGREE:
            return EXIT_DISAGREE
    if M.d:
        M.write(Path(a.out), f"command: {a.cmd}")
    else:
        print("nothing produced; every input artefact was refused",
              file=sys.stderr)
        return EXIT_PRECONDITION
    return worst


if __name__ == "__main__":
    sys.exit(main())
