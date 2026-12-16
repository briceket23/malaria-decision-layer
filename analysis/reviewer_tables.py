#!/usr/bin/env python3
r"""reviewer_tables.py --- patient-level tables the revision asks for.

    python reviewer_tables.py --results ../results --results-source ../results_source \
        --patients ../data/patients.csv --out ../results_reviewer

Reads only finished outputs (predictions.csv, factorial.csv, sweep.csv) and the
cohort file. It re-scores the stored per-patient calls; it never re-runs a rule,
so it cannot change a frozen number, and it writes into its own directory.

Outputs (all CSV, plus reviewer.tex with \defresult macros):

  cells.csv            every (condition, checkpoint, rule): sensitivity,
                       specificity, six-class accuracy, each with Wilson and
                       Clopper--Pearson 95% intervals
  species_recall.csv   per reference class recall (six-class), exact interval
  centre.csv           per centre: sensitivity and six-class accuracy
  confusion_<cond>_<ck>_<rule>.csv   7x7 reference x call tables
                       (primary rules R0 and R4, every checkpoint)
  fields.csv           correctness by number of fields examined (<20, 20-30,
                       >30), per reference class
  reconstruction.csv   R0 per-species agreement with the source study's
                       published patient-level table (Guemas et al. 2024,
                       Table 3), for every results directory given
  sweep_distinct.csv   sweep rows near the published total, de-duplicated by
                       confusion signature (raw and matched rows that produce
                       the same calls are counted once)

Two things this script will not do: invent a reference standard (patients.csv
is required) or score a directory whose predictions do not cover all 170
patients.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

UNINF = "uninfected"
CLASSES = ["P_falciparum", "P_malariae", "P_ovale", "P_vivax",
           "Babesia_divergens", "T_brucei", UNINF]

#: Guemas et al., Microbiol Spectr 2024, doi:10.1128/spectrum.01440-23,
#: Table 3 (RT-DETR, patient level): correct / denominator as published. The
#: paper's own Table 1 gives 43 P. falciparum and 22 P. vivax (matching the
#: archive manifest); Table 3 uses 42 and 23. Both are kept so the comparison
#: can say which denominator it is against.
PUBLISHED_RTDETR = {
    "P_falciparum": (38, 42), "P_malariae": (18, 22), "P_ovale": (10, 23),
    "P_vivax": (6, 23), "Babesia_divergens": (1, 3), "T_brucei": (3, 3),
    UNINF: (40, 54),
}
PUBLISHED_TOTAL = (116, 170)


# --------------------------------------------------------------------------- #
# intervals
# --------------------------------------------------------------------------- #

def wilson(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def clopper_pearson(k: int, n: int, alpha: float = 0.05):
    """Exact binomial interval from beta quantiles (scipy ships with
    statsmodels, which requirements.txt pins)."""
    from scipy.stats import beta
    if n == 0:
        return (float("nan"), float("nan"))
    lo = 0.0 if k == 0 else float(beta.ppf(alpha / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))
    return (lo, hi)


def rate(k: int, n: int) -> dict:
    w = wilson(k, n)
    e = clopper_pearson(k, n)
    return {"k": int(k), "n": int(n), "est": k / n if n else float("nan"),
            "wilson_lo": w[0], "wilson_hi": w[1], "exact_lo": e[0], "exact_hi": e[1]}


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #

def load_calls(results: Path, patients: pd.DataFrame) -> pd.DataFrame:
    pred = pd.read_csv(results / "predictions.csv")
    if "patient_id" not in pred.columns:
        raise SystemExit(f"{results}/predictions.csv has no patient_id column")
    extra = set(pred["patient_id"]) - set(patients["patient_id"])
    if extra:
        raise SystemExit(f"{results}: {len(extra)} patients in predictions.csv "
                         "are not in patients.csv; refusing to guess their truth")
    m = patients.merge(pred, on="patient_id", how="left", validate="1:1")
    arms = [c for c in pred.columns if ":" in c]
    # a missing call must never be scored: `call != uninfected` would count it
    # as a positive call
    holes = m[arms].isna()
    if holes.to_numpy().any():
        bad = holes.sum()
        raise SystemExit(f"{results}: missing calls in "
                         f"{', '.join(f'{k} ({v})' for k, v in bad[bad > 0].items())}"
                         "; refusing to score a partial cohort")
    return m, arms


def score_arm(df: pd.DataFrame, arm: str) -> dict:
    truth, call = df["truth"], df[arm]
    pos = truth != UNINF
    tp = int(((call != UNINF) & pos).sum()); fn = int(pos.sum()) - tp
    tn = int(((call == UNINF) & ~pos).sum()); fp = int((~pos).sum()) - tn
    ok = int((call == truth).sum())
    return {"tp": tp, "fn": fn, "tn": tn, "fp": fp, "correct6": ok, "n": len(df)}


# --------------------------------------------------------------------------- #

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--results-source", type=Path, default=None)
    ap.add_argument("--extra", nargs="*", default=[], metavar="LABEL=DIR",
                    help="further results directories to score, e.g. "
                         "test_zoom_source=../results_zoom_source")
    ap.add_argument("--patients", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)

    pat = pd.read_csv(a.patients)
    need = {"patient_id", "centre", "truth", "n_images"}
    if not need <= set(pat.columns):
        raise SystemExit(f"patients.csv lacks {sorted(need - set(pat.columns))}")
    a.out.mkdir(parents=True, exist_ok=True)

    dirs = {"matched": a.results}
    if a.results_source:
        dirs["source"] = a.results_source
    for x in a.extra:
        lab, _, d = x.partition("=")
        dirs[lab] = Path(d)

    cells, species, centre, fields, recon = [], [], [], [], []
    band = pd.cut(pat["n_images"], [0, 19, 30, 10 ** 6],
                  labels=["<20", "20-30", ">30"])
    for cond, d in dirs.items():
        df, arms = load_calls(d, pat)
        df["band"] = band.values
        for arm in arms:
            ck, rule = arm.split(":", 1)
            s = score_arm(df, arm)
            row = {"condition": cond, "checkpoint": ck, "rule": rule}
            for name, k, n in (("sens", s["tp"], s["tp"] + s["fn"]),
                               ("spec", s["tn"], s["tn"] + s["fp"]),
                               ("acc6", s["correct6"], s["n"])):
                r = rate(k, n)
                row.update({f"{name}_{kk}": v for kk, v in r.items()})
            cells.append(row)

            ok = df[arm] == df["truth"]
            for c in CLASSES:
                sel = df["truth"] == c
                species.append({"condition": cond, "checkpoint": ck, "rule": rule,
                                "class": c, **rate(int(ok[sel].sum()), int(sel.sum()))})
            for cen, g in df.groupby("centre"):
                gi = g[g["truth"] != UNINF]
                rs = rate(int((gi[arm] != UNINF).sum()), len(gi))
                ra = rate(int((g[arm] == g["truth"]).sum()), len(g))
                centre.append({"condition": cond, "checkpoint": ck, "rule": rule,
                               "centre": cen, "sens_k": rs["k"], "sens_n": rs["n"],
                               "sens": rs["est"], "acc6_k": ra["k"],
                               "acc6_n": ra["n"], "acc6": ra["est"]})
            if rule in ("R0", "R4"):
                for c in CLASSES:
                    for b in ["<20", "20-30", ">30"]:
                        sel = (df["truth"] == c) & (df["band"] == b)
                        if sel.any():
                            fields.append({"condition": cond, "checkpoint": ck,
                                           "rule": rule, "class": c, "fields": b,
                                           **rate(int(ok[sel].sum()), int(sel.sum()))})
                tab = pd.crosstab(pd.Categorical(df["truth"], CLASSES),
                                  pd.Categorical(df[arm], CLASSES),
                                  rownames=["reference"], colnames=["call"],
                                  dropna=False)
                tab.to_csv(a.out / f"confusion_{cond}_{ck}_{rule}.csv")
            if rule == "R0" and ck == "rtdetr":
                for c, (pk, pn) in PUBLISHED_RTDETR.items():
                    sel = df["truth"] == c
                    recon.append({"condition": cond, "class": c,
                                  "reconstructed": int(ok[sel].sum()),
                                  "manifest_n": int(sel.sum()),
                                  "published": pk, "published_n": pn,
                                  "gap": pk - int(ok[sel].sum())})
                recon.append({"condition": cond, "class": "TOTAL",
                              "reconstructed": int(ok.sum()), "manifest_n": len(df),
                              "published": PUBLISHED_TOTAL[0],
                              "published_n": PUBLISHED_TOTAL[1],
                              "gap": PUBLISHED_TOTAL[0] - int(ok.sum())})

    pd.DataFrame(cells).to_csv(a.out / "cells.csv", index=False)
    pd.DataFrame(species).to_csv(a.out / "species_recall.csv", index=False)
    pd.DataFrame(centre).to_csv(a.out / "centre.csv", index=False)
    pd.DataFrame(fields).to_csv(a.out / "fields.csv", index=False)
    rc = pd.DataFrame(recon)
    rc.to_csv(a.out / "reconstruction.csv", index=False)

    # sweep: rows within the registered tolerance of the published total,
    # counted once per distinct confusion signature
    sw_path = a.results / "sweep.csv"
    if sw_path.is_file():
        sw = pd.read_csv(sw_path)
        sig = ["rule", "tp", "tn", "fp", "fn", "n_correct"]
        if set(sig) <= set(sw.columns):
            # distance to the six-class published total (the engine's own
            # distance_to_target column is measured against 135, the
            # five-class figure). n_correct is the engine's grouped count; the
            # reviewer note on ontology applies.
            d116 = sw["n_correct"] - PUBLISHED_TOTAL[0]
            near = sw[d116.abs() <= 5]
            dd = (near.groupby(sig, as_index=False)
                  .agg(conditions=("condition", lambda s: "+".join(sorted(set(s)))),
                       thetas=("theta", lambda s: ",".join(str(x) for x in s)),
                       rows=("condition", "size")))
            dd.to_csv(a.out / "sweep_distinct.csv", index=False)
            exact = sw[d116 == 0]
            n_exact_rows = len(exact)
            n_exact_distinct = len(exact.groupby(sig))
            n_near_rows, n_near_distinct = len(near), len(dd)
        else:
            n_exact_rows = n_exact_distinct = n_near_rows = n_near_distinct = None
    else:
        n_exact_rows = n_exact_distinct = n_near_rows = n_near_distinct = None

    # macros for the primary rules
    cdf = pd.DataFrame(cells)

    def cell(cond, ck, rule):
        r = cdf[(cdf.condition == cond) & (cdf.checkpoint == ck) & (cdf.rule == rule)]
        return None if r.empty else r.iloc[0]

    def pct(x):
        return f"{100 * x:.1f}"

    lines = ["% reviewer.tex --- generated by reviewer_tables.py. Do not edit.",
             "% Clopper--Pearson exact 95% intervals from stored per-patient calls."]
    for cond in dirs:
        for ck in ("rtdetr", "yolov5x", "yolov8x"):
            for rule in ("R0", "R4"):
                r = cell(cond, ck, rule)
                if r is None:
                    continue
                tag = f"{cond}{ck}{rule}".replace("_", "").replace("-", "")
                for m in ("sens", "spec", "acc6"):
                    lines.append(
                        f"\\defresult{{rv{tag}{m.capitalize()}}}"
                        f"{{{pct(r[m + '_est'])} ({pct(r[m + '_exact_lo'])}--"
                        f"{pct(r[m + '_exact_hi'])})}}")
    if n_exact_rows is not None:
        lines.append(f"\\defresult{{rvSweepExactRows}}{{{n_exact_rows}}}")
        lines.append(f"\\defresult{{rvSweepExactDistinct}}{{{n_exact_distinct}}}")
        lines.append(f"\\defresult{{rvSweepNearRows}}{{{n_near_rows}}}")
        lines.append(f"\\defresult{{rvSweepNearDistinct}}{{{n_near_distinct}}}")
    (a.out / "reviewer.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # console summary
    print(f"wrote {a.out}")
    for cond in dirs:
        r = rc[(rc.condition == cond) & (rc["class"] == "TOTAL")]
        if not r.empty:
            r = r.iloc[0]
            print(f"  R0 rtdetr {cond:<16} six-class {r.reconstructed}/{r.manifest_n}"
                  f"  published {r.published}/{r.published_n}  gap {r.gap}")
    if n_exact_rows is not None:
        print(f"  sweep: {n_exact_rows} rows hit the published total exactly, "
              f"{n_exact_distinct} distinct confusion signatures; within 5: "
              f"{n_near_rows} rows, {n_near_distinct} distinct")
    return 0


if __name__ == "__main__":
    sys.exit(main())
