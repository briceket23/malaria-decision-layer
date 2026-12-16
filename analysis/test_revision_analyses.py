#!/usr/bin/env python3
r"""test_revision_analyses.py --- the v5.0 module against known values.

    python test_revision_analyses.py

The statistical functions are checked against the manuscript's own reported
numbers wherever the build has already published one (the exact McNemar p at
b=47/c=0; Tango's lower bound at b=0/c=4/N=116 against the reported -7.5),
and against textbook identities otherwise. The permutation nulls are checked
on constructed grids where the truth is known by design.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import revision_analyses as RA

FAILED = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global FAILED
    mark = "ok " if ok else "FAIL"
    print(f"  [{mark}] {name}" + (f"  ({detail})" if detail and not ok
                                  else ""))
    if not ok:
        FAILED += 1


def test_wilson():
    print("\nWilson interval")
    lo, hi = RA.wilson(47, 54)
    check("47/54 lower ~ 0.756", abs(lo - 0.7558) < 0.002, f"{lo:.4f}")
    check("47/54 upper ~ 0.936", abs(hi - 0.9358) < 0.002, f"{hi:.4f}")
    lo, hi = RA.wilson(0, 54)
    check("0/54 lower is 0", lo == 0.0)
    check("0/54 upper positive", hi > 0.0)


def test_mcnemar():
    print("\nexact one-sided McNemar")
    p = RA.mcnemar_exact_one_sided(47, 0)
    check("b=47,c=0 gives 0.5^47", abs(p - 0.5 ** 47) < 1e-20, f"{p:.3e}")
    check("matches the manuscript's 7.1e-15 order",
          6.9e-15 < p < 7.3e-15, f"{p:.3e}")
    check("b=0,c=4 gives 1.0", RA.mcnemar_exact_one_sided(0, 4) == 1.0)
    # the design fact of powerMinDiscordant = 5
    check("4 discordant pairs cannot reach 0.05",
          RA.mcnemar_exact_one_sided(4, 0) > 0.05)
    check("5 discordant pairs can", RA.mcnemar_exact_one_sided(5, 0) <= 0.05)
    # minimum rejecting count at n=47 (powerSpecSentence's 30)
    kmin = next(k for k in range(48)
                if RA.mcnemar_exact_one_sided(k, 47 - k) <= 0.05)
    check("minimum rejecting b at n=47 is 30", kmin == 30, str(kmin))


def test_tango():
    print("\nTango one-sided lower bound")
    lo = RA.tango_lower_bound(0, 4, 116)
    check("b=0,c=4,N=116 lower ~ -0.075 (manuscript -7.5pp)",
          abs(lo - (-0.0746)) < 0.004, f"{lo:.4f}")
    check("bound sits below the point estimate",
          lo < (0 - 4) / 116)
    lo2 = RA.tango_lower_bound(47, 0, 54)
    check("b=47,c=0,N=54 lower is large and positive", lo2 > 0.5,
          f"{lo2:.4f}")
    lo2, hi2 = RA.tango_interval(47, 0, 54)
    check("two-sided score interval brackets the point estimate 0.870",
          lo2 < 47 / 54 < hi2, f"{lo2:.3f}..{hi2:.3f}")
    check("two-sided lower is below the one-sided lower",
          lo2 < RA.tango_lower_bound(47, 0, 54))
    check("score stat decreasing in delta",
          RA._tango_score(10, 5, 100, -0.1)
          > RA._tango_score(10, 5, 100, 0.1))


def test_mc_p():
    print("\nMonte-Carlo p convention")
    check("(1+0)/(1+50) cannot say <0.0001",
          RA.mc_p(0, 50) > 0.0001, f"{RA.mc_p(0, 50):.4f}")
    check("B=10000 floor is ~1e-4",
          abs(RA.mc_p(0, 10000) - 1 / 10001) < 1e-12)


def test_macros_guard():
    print("\nmacro emission guard")
    M = RA.Macros()
    M.set("okPct", RA._pct(0.5))
    check("percent is escaped", "\\%" in M.d["okPct"], M.d["okPct"])
    try:
        M.set("bad", "50%")
        check("bare % refused", False)
    except ValueError:
        check("bare % refused", True)
    try:
        M.set("bad2", "unbalanced {")
        check("unbalanced braces refused", False)
    except ValueError:
        check("unbalanced braces refused", True)


def _write_fixture(root: Path):
    """A tiny factorial + predictions fixture with known structure."""
    import pandas as pd
    rows = []
    # 3 rules x 2 checkpoints; R6-like rule is the outlier
    acc = {("R4", "ck1"): 0.8, ("R4", "ck2"): 0.7,
           ("R1", "ck1"): 0.6, ("R1", "ck2"): 0.6,
           ("R6", "ck1"): 0.2, ("R6", "ck2"): 0.3}
    for (rid, ck), v in acc.items():
        rows.append({"rule": rid, "checkpoint": ck, "accuracy": v,
                     "sensitivity": v, "specificity": v})
    rows.append({"rule": "B1", "checkpoint": "ck1", "accuracy": 1.0,
                 "sensitivity": 1.0, "specificity": 1.0})
    pd.DataFrame(rows).to_csv(root / "factorial.csv", index=False)
    (root / "results.json").write_text(json.dumps({
        "cohort": {"n_infected": 6, "n_uninfected": 4, "n_patients": 10},
        "attribution": {"contrast": {
            "rule_spread": 0.75 - 0.25}},  # matches the fixture marginals
    }), encoding="utf-8")


def test_spans_fixture():
    print("\nspans on a fixture")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_fixture(root)
        M = RA.Macros()
        a = type("A", (), {"results": str(root)})()
        rc = RA.cmd_spans(a, M)
        check("spans runs", rc == RA.EXIT_OK, str(rc))
        # marginals: R4 .75, R1 .60, R6 .25 -> span .50; exR6 span .15
        check("rule span recheck 50.0",
              M.d.get("spreadRuleRecheck", "").startswith("50.0"),
              M.d.get("spreadRuleRecheck", ""))
        check("exR6 span 15.0",
              M.d.get("spreadRuleExR6", "").startswith("15.0"),
              M.d.get("spreadRuleExR6", ""))
        check("composition names R4 and R6",
              "R4" in M.d.get("spreadRuleComposition", "")
              and "R6" in M.d.get("spreadRuleComposition", ""))
        check("oracle excluded from marginals",
              "B1" not in M.d.get("ruleMarginalTable", ""))
        check("cellwise Wilson table produced",
              "mainFactorialCiTable" in M.d)


def test_spans_disagreement_refused():
    print("\nspans refuses an engine disagreement")
    import pandas as pd  # noqa: F401
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _write_fixture(root)
        doc = json.loads((root / "results.json").read_text())
        doc["attribution"]["contrast"]["rule_spread"] = 0.99
        (root / "results.json").write_text(json.dumps(doc))
        M = RA.Macros()
        a = type("A", (), {"results": str(root)})()
        rc = RA.cmd_spans(a, M)
        check("EXIT_DISAGREE on a mismatched engine spread",
              rc == RA.EXIT_DISAGREE, str(rc))


def test_permutation_nulls():
    print("\nsymmetric permutation nulls on constructed grids")
    import pandas as pd
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # 40 patients, 3 rules x 2 checkpoints. RuleA is right on everyone,
        # RuleC wrong on everyone: a maximal pure rule effect, no
        # checkpoint effect.
        pids = [f"S{i}" for i in range(40)]
        wide = {"patient_id": pids,
                "reference": ["P_falciparum"] * 40}
        for ck in ("ck1", "ck2"):
            wide[f"{ck}:RA"] = ["P_falciparum"] * 40
            wide[f"{ck}:RB"] = ["P_falciparum"] * 20 + ["uninfected"] * 20
            wide[f"{ck}:RC"] = ["uninfected"] * 40
        pd.DataFrame(wide).to_csv(root / "predictions.csv", index=False)
        M = RA.Macros()
        a = type("A", (), {"results": str(root), "truth": None,
                           "reps": 400, "seed": 0})()
        rc = RA.cmd_nulls(a, M)
        check("nulls runs", rc == RA.EXIT_OK, str(rc))
        check("B emitted", M.d.get("permB") == "400", str(M.d.get("permB")))
        p_rule = float(M.d["permRuleP"].replace("$<$", ""))
        check("a pure rule effect rejects under the rule null",
              p_rule <= 0.01, M.d["permRuleP"])
        p_ck = float(M.d["permCkptPRecheck"].replace("$<$", ""))
        check("no checkpoint effect: checkpoint null does not reject",
              p_ck > 0.10, M.d["permCkptPRecheck"])
        check("null sentence names both constructions",
              "within patient and checkpoint" in M.d["permNullSentence"])



def test_permutation_optimisation_equivalence():
    """The fast kernel must preserve the old RNG stream and null statistics."""
    print("\npermutation optimisation is RNG/statistic preserving")
    import random
    import numpy as np

    # Deterministic, complete binary grid: 37 patients x 4 rules x 3 models.
    rng_data = np.random.default_rng(41)
    values = rng_data.integers(0, 2, size=(37, 12), dtype=np.int8)
    n_patients, n_rules, n_checkpoints = 37, 4, 3
    B, seed = 250, 9182
    observed_rule, observed_checkpoint = 0.3, 0.2

    # Reference implementation copied from the pre-optimisation code.
    rng_old = random.Random(seed)
    exceed_ck_old = exceed_rule_old = 0
    sum_ck_old = sum_rule_old = 0.0
    for _ in range(B):
        vals = values.astype(float, copy=True)
        for ri in range(n_rules):
            block = vals[:, ri * n_checkpoints:(ri + 1) * n_checkpoints]
            for row in block:
                perm = list(range(n_checkpoints))
                rng_old.shuffle(perm)
                row[:] = row[perm]
        mck = vals.reshape(n_patients, n_rules, n_checkpoints).mean(axis=(0, 1))
        span_ck = float(mck.max() - mck.min())
        sum_ck_old += span_ck
        exceed_ck_old += int(span_ck >= observed_checkpoint)

        vals = values.astype(float, copy=True)
        for row in vals:
            matrix = row.reshape(n_rules, n_checkpoints)
            for ci in range(n_checkpoints):
                column = matrix[:, ci]
                perm = list(range(n_rules))
                rng_old.shuffle(perm)
                matrix[:, ci] = column[perm]
        mr = vals.reshape(n_patients, n_rules, n_checkpoints).mean(axis=(0, 2))
        span_rule = float(mr.max() - mr.min())
        sum_rule_old += span_rule
        exceed_rule_old += int(span_rule >= observed_rule)

    fast = RA._symmetric_permutation_summary(
        values, n_rules, n_checkpoints, B, seed,
        observed_rule, observed_checkpoint)
    check("checkpoint exceedance count preserved",
          fast["exceed_checkpoint"] == exceed_ck_old,
          f"{fast['exceed_checkpoint']} vs {exceed_ck_old}")
    check("rule exceedance count preserved",
          fast["exceed_rule"] == exceed_rule_old,
          f"{fast['exceed_rule']} vs {exceed_rule_old}")
    check("checkpoint null mean preserved",
          abs(fast["mean_checkpoint_span"] - sum_ck_old / B) < 1e-15,
          f"{fast['mean_checkpoint_span']:.16g} vs {sum_ck_old / B:.16g}")
    check("rule null mean preserved",
          abs(fast["mean_rule_span"] - sum_rule_old / B) < 1e-15,
          f"{fast['mean_rule_span']:.16g} vs {sum_rule_old / B:.16g}")
    # Reproducibility and refusal of a malformed grid are part of the contract.
    again = RA._symmetric_permutation_summary(
        values, n_rules, n_checkpoints, B, seed,
        observed_rule, observed_checkpoint)
    check("same seed returns identical summary", fast == again)
    try:
        RA._symmetric_permutation_summary(
            np.full((37, 12), np.nan), n_rules, n_checkpoints, B, seed,
            observed_rule, observed_checkpoint)
        check("non-finite input refused", False)
    except ValueError:
        check("non-finite input refused", True)

def test_calibration_and_geometry():
    print("\ncalibration references and geometry macros")
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "results.json").write_text(json.dumps({
            "cohort": {"n_infected": 116, "n_uninfected": 54,
                       "n_patients": 170}}), encoding="utf-8")
        M = RA.Macros()
        a = type("A", (), {"results": str(root)})()
        rc = RA.cmd_calibration(a, M)
        check("calibration runs", rc == RA.EXIT_OK, str(rc))
        # 116/170 * 54/170 = 0.21675 -> 0.2167 at 4 dp
        check("no-skill Brier at the cohort prevalence is 0.2167",
              M.d.get("brierNoSkill") == "0.2167",
              str(M.d.get("brierNoSkill")))
        d = Path(td) / "data"
        d.mkdir()
        (d / "geometry_exclusions.json").write_text(json.dumps([
            {"checkpoint": "yolov5x", "n": 12, "above_0_25": 3},
            {"checkpoint": "rtdetr", "n": 5, "above_0_25": 0}]),
            encoding="utf-8")
        a2 = type("A", (), {"data": str(d)})()
        rc = RA.cmd_geometry(a2, M)
        check("geometry runs", rc == RA.EXIT_OK, str(rc))
        check("geometry totals", M.d.get("geomExcluded") == "17"
              and M.d.get("geomExcludedAbove25") == "3",
              f"{M.d.get('geomExcluded')}/{M.d.get('geomExcludedAbove25')}")


def test_refusals_are_loud():
    print("\nabsent inputs are refused, not defaulted")
    with tempfile.TemporaryDirectory() as td:
        M = RA.Macros()
        a = type("A", (), {"results": td, "truth": None,
                           "reps": 10, "seed": 0})()
        check("nulls refuses without predictions.csv",
              RA.cmd_nulls(a, M) == RA.EXIT_PRECONDITION)
        a2 = type("A", (), {"data": td})()
        check("geometry refuses without the exclusion record",
              RA.cmd_geometry(a2, M) == RA.EXIT_PRECONDITION)
        a3 = type("A", (), {"results": td})()
        check("calibration refuses without denominators",
              RA.cmd_calibration(a3, M) == RA.EXIT_PRECONDITION)


def test_real_layout_discovery():
    """The suite has been run with results under build/results and the
    cache under build/data; predictions.csv keys on `patient` and carries no
    reference column; patients.csv carries the reference standard. `all`
    must find everything without flags, from that working directory."""
    print("\nend-to-end on the build/ layout, no flags")
    import os
    import pandas as pd
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "build" / "results").mkdir(parents=True)
        (root / "build" / "data").mkdir(parents=True)
        pids = [f"S{i:03d}" for i in range(30)]
        species = ["uninfected"] * 10 + ["P_falciparum"] * 12 + ["P_vivax"] * 8
        centres = ["Montpellier"] * 10 + ["Rouen"] * 10 + ["Lille"] * 10
        pd.DataFrame({"patient_id": pids, "centre": centres,
                      "species": species, "partition": "test",
                      "n_fields": 25}).to_csv(
            root / "build" / "data" / "patients.csv", index=False)
        # predictions: R0 calls everyone infected (degenerate); R4 gets all
        # negatives right and misses one positive
        wide = {"patient": pids}
        for ck in ("rtdetr", "yolov8x"):
            wide[f"{ck}:R0"] = [s if s != "uninfected" else "P_falciparum"
                                for s in species]
            r4 = list(species)
            r4[12] = "uninfected"
            wide[f"{ck}:R4"] = r4
            wide[f"{ck}:R6"] = ["P_falciparum"] * 30
        pd.DataFrame(wide).to_csv(root / "build" / "results" /
                                  "predictions.csv", index=False)
        rows = []
        for ck in ("rtdetr", "yolov8x"):
            for rid, acc in (("R0", 20 / 30), ("R4", 29 / 30), ("R6", 12 / 30)):
                rows.append({"rule": rid, "checkpoint": ck, "accuracy": acc,
                             "sensitivity": 1.0 if rid != "R4" else 19 / 20,
                             "specificity": 0.0 if rid != "R4" else 1.0})
        pd.DataFrame(rows).to_csv(root / "build" / "results" / "factorial.csv",
                                  index=False)
        (root / "build" / "results" / "results.json").write_text(json.dumps({
            "confirmatory": {"checkpoint": "rtdetr",
                             "mcnemar": {"b": 10, "c": 0}}}), encoding="utf-8")
        cwd = os.getcwd()
        os.chdir(root)
        try:
            rc = RA.main(["all", "--reps", "200", "--out", "revision.tex"])
            body = (root / "revision.tex").read_text()
        finally:
            os.chdir(cwd)
        check("`all` completes on the build/ layout", rc == RA.EXIT_OK, str(rc))
        for k in ("spreadRuleExR6", "permRuleP", "recheckSpecB",
                  "specDeltaCiScore", "brierNoSkill", "cohortDupCheck",
                  "mainFactorialCiTable", "familyGee"):
            check(f"emits {k}", f"\\defresult{{{k}}}" in body)
        check("recheck b matches the engine (10 negatives corrected)",
              "\\defresult{recheckSpecB}{10}" in body)
        check("recheck c is structurally zero against a degenerate comparator",
              "\\defresult{recheckSpecC}{0}" in body)
        check("no-skill Brier at 20/30 prevalence is 0.2222",
              "\\defresult{brierNoSkill}{0.2222}" in body)
        check("familyGee derived from factorial.csv is 3",
              "\\defresult{familyGee}{3 (" in body)
        os.chdir(root)
        try:
            rc2 = RA.main(["inspect"])
        finally:
            os.chdir(cwd)
        check("inspect runs", rc2 == RA.EXIT_OK)


def main() -> int:
    for fn in (test_wilson, test_mcnemar, test_tango, test_mc_p,
               test_macros_guard, test_spans_fixture,
               test_spans_disagreement_refused, test_permutation_nulls,
               test_permutation_optimisation_equivalence,
               test_calibration_and_geometry, test_refusals_are_loud,
               test_real_layout_discovery):
        fn()
    print(f"\n{'ALL PASS' if not FAILED else f'{FAILED} FAILURE(S)'}")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
