#!/usr/bin/env python3
r"""export_patient_scores.py --- continuous patient scores and exploratory ROC.

    python export_patient_scores.py --cache <data>\test --patients <data>\patients.csv \
        --out ..\results_reviewer\scores [--conditions matched source]

Reviewer 1 (major 6) asked for patient-level ROC/AUROC. The shipped
predictions hold only categorical calls, so this re-reads the DETECTION CACHE
(no GPU) and, for every checkpoint x condition x fixed rule, exports the
screening statistic g that each rule thresholds (R0: summed confidence; R4:
the largest per-class count at tau; ...), together with the label the rule
assigns. From those it reports, per cell:

  * AUROC (infected vs uninfected) with a DeLong 95% interval;
  * the same restricted to Montpellier, the only centre with both infected
    (11) and uninfected (54) patients, so centre cannot explain the contrast;
  * paired DeLong tests of R4 against R0 on the same patients.

EXPLORATORY by construction: there is no untouched validation partition, so
no threshold is chosen from these curves and nothing here replaces the
pre-specified analysis. The labels exported here must equal the shipped
predictions.csv for the same cache and condition; the script checks that when
--predictions is given and stops if they differ.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# DeLong (fast midrank form, Sun & Xu 2014)
# --------------------------------------------------------------------------- #

def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = t
    return out


def delong(scores: np.ndarray, y: np.ndarray):
    """AUCs and their covariance for k score vectors (k x n) on one cohort."""
    scores = np.atleast_2d(np.asarray(scores, dtype=float))
    y = np.asarray(y, dtype=bool)
    pos, neg = scores[:, y], scores[:, ~y]
    m, n = pos.shape[1], neg.shape[1]
    k = scores.shape[0]
    tx = np.array([_midrank(r) for r in pos])
    ty = np.array([_midrank(r) for r in neg])
    tz = np.array([_midrank(r) for r in np.hstack([pos, neg])])
    auc = (tz[:, :m].sum(axis=1) / m - (m + 1) / 2) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01)) if k > 1 else np.array([[np.var(v01, ddof=1)]])
    sy = np.atleast_2d(np.cov(v10)) if k > 1 else np.array([[np.var(v10, ddof=1)]])
    return auc, sx / m + sy / n


def _ci(auc: float, var: float, z: float = 1.959963984540054):
    if not np.isfinite(var):
        return (float("nan"), float("nan"))
    if var <= 0:                       # perfect or degenerate separation
        return (auc, auc)
    # logit-transformed interval stays inside [0, 1]
    if 0 < auc < 1:
        lg = math.log(auc / (1 - auc))
        se = math.sqrt(var) / (auc * (1 - auc))
        lo, hi = lg - z * se, lg + z * se
        return (1 / (1 + math.exp(-lo)), 1 / (1 + math.exp(-hi)))
    return (max(0.0, auc - z * math.sqrt(var)), min(1.0, auc + z * math.sqrt(var)))


def _norm_sf(x: float) -> float:
    return 0.5 * math.erfc(x / math.sqrt(2))


# --------------------------------------------------------------------------- #

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--cache", required=True, type=Path,
                    help="the detection cache folder (holds manifest_*.json)")
    ap.add_argument("--patients", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--conditions", nargs="+", default=["matched", "source"])
    ap.add_argument("--rules", nargs="+", default=None,
                    help="default: every fixed rule (R0-R8)")
    ap.add_argument("--predictions", nargs="*", default=[], metavar="COND=CSV",
                    help="shipped predictions.csv per condition to check "
                         "the exported labels against, e.g. "
                         "matched=..\\results\\predictions.csv")
    ap.add_argument("--write-predictions", type=Path, default=None,
                    metavar="DIR",
                    help="also write DIR/results_<label>_<condition>/"
                         "predictions.csv (patient x checkpoint:rule labels) "
                         "for reviewer_tables.py; label from --label")
    ap.add_argument("--label", default="zoom",
                    help="name used in --write-predictions folders")
    a = ap.parse_args(argv)
    np.seterr(all="ignore")

    from mag import cache as mcache, evidence, rules as mrules

    pat = pd.read_csv(a.patients, dtype={"patient_id": str})
    order = pat["patient_id"].tolist()
    y = (pat["truth"] != "uninfected").to_numpy()
    mont = (pat["centre"] == "Montpellier").to_numpy()
    rule_ids = a.rules or [r for r in sorted(mrules.RULES)
                           if r.startswith("R") and r[1:].rstrip("b").isdigit()]
    checks = dict(x.split("=", 1) for x in a.predictions)
    a.out.mkdir(parents=True, exist_ok=True)

    long_rows, auc_rows, pair_rows, mismatches = [], [], [], 0
    ev_rows = []
    for ck in mcache.available(a.cache):
        det, _ = mcache.load(a.cache, ck, verify=True)
        for cond in a.conditions:
            views = evidence.build_views(det, pat, cond)
            g, lab = {}, {}
            for rid in rule_ids:
                labels, _ev, screen, _t = mrules.predict(views, order, rid)
                if rid == "R0":
                    # per-class summed confidence: which species won, and by
                    # how much (reviewer 1, major 3)
                    evd = _ev.reindex(order).copy()
                    evd.insert(0, "patient_id", order)
                    evd.insert(1, "checkpoint", ck)
                    evd.insert(2, "condition", cond)
                    ev_rows.append(evd)
                g[rid] = screen.reindex(order).to_numpy(dtype=float)
                lab[rid] = labels.reindex(order).to_numpy()
                for pid, s, l in zip(order, g[rid], lab[rid]):
                    long_rows.append({"condition": cond, "checkpoint": ck,
                                      "rule": rid, "patient_id": pid,
                                      "screen": s, "label": l})
            if cond in checks:
                shipped = pd.read_csv(checks[cond], dtype={"patient_id": str}
                                      ).set_index("patient_id")
                missing = set(order) - set(shipped.index)
                if missing:
                    print(f"STOP: {len(missing)} of {len(order)} patients in "
                          f"{a.patients} are absent from {checks[cond]}; this "
                          "cache and patient table are not the ones the "
                          "reported results came from.", file=sys.stderr)
                    return 1
                for rid in rule_ids:
                    col = f"{ck}:{rid}"
                    if col in shipped.columns:
                        bad = int((shipped.loc[order, col].to_numpy() != lab[rid]).sum())
                        if bad:
                            print(f"  MISMATCH {cond} {col}: {bad} patients differ "
                                  "from the shipped predictions", file=sys.stderr)
                            mismatches += bad
            for subset, mask in (("all", np.ones(len(order), bool)),
                                 ("Montpellier", mont)):
                yy = y[mask]
                if yy.all() or not yy.any():
                    continue
                for rid in rule_ids:
                    auc, cov = delong(g[rid][mask][None, :], yy)
                    lo, hi = _ci(float(auc[0]), float(cov[0, 0]))
                    auc_rows.append({"condition": cond, "checkpoint": ck,
                                     "rule": rid, "subset": subset,
                                     "n_infected": int(yy.sum()),
                                     "n_uninfected": int((~yy).sum()),
                                     "auroc": float(auc[0]), "lo95": lo, "hi95": hi})
                if "R0" in g and "R4" in g:
                    auc, cov = delong(np.vstack([g["R4"][mask], g["R0"][mask]]), yy)
                    d = float(auc[0] - auc[1])
                    v = float(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
                    z = d / math.sqrt(v) if v > 0 else float("nan")
                    pair_rows.append({"condition": cond, "checkpoint": ck,
                                      "subset": subset, "auroc_R4": float(auc[0]),
                                      "auroc_R0": float(auc[1]), "difference": d,
                                      "z": z, "p_two_sided":
                                      2 * _norm_sf(abs(z)) if np.isfinite(z) else float("nan")})
            print(f"  {ck:<8} {cond:<8} scored {len(rule_ids)} rules", flush=True)

    scores = pd.DataFrame(long_rows)
    scores.to_csv(a.out / "patient_scores.csv", index=False)
    if ev_rows:
        pd.concat(ev_rows, ignore_index=True).to_csv(
            a.out / "R0_class_evidence.csv", index=False)
    if a.write_predictions is not None and not scores.empty:
        for cond, sub in scores.groupby("condition"):
            wide = (sub.assign(arm=sub["checkpoint"] + ":" + sub["rule"])
                       .pivot(index="patient_id", columns="arm", values="label")
                       .reindex(order))
            wide.index.name = "patient_id"
            d = a.write_predictions / f"results_{a.label}_{cond}"
            d.mkdir(parents=True, exist_ok=True)
            wide.to_csv(d / "predictions.csv")
            print(f"wrote {d / 'predictions.csv'}")
    au = pd.DataFrame(auc_rows)
    au.to_csv(a.out / "auroc.csv", index=False)
    pd.DataFrame(pair_rows).to_csv(a.out / "delong_R4_vs_R0.csv", index=False)
    print(f"wrote {a.out}")
    if not au.empty:
        show = au[(au.rule.isin(["R0", "R4"])) & (au.subset == "all")]
        for r in show.itertuples(index=False):
            print(f"  {r.checkpoint:<8} {r.condition:<8} {r.rule}: AUROC "
                  f"{r.auroc:.3f} ({r.lo95:.3f}-{r.hi95:.3f})")
    if mismatches:
        print(f"STOP: {mismatches} exported labels differ from the shipped "
              "predictions; this cache is not the one the results came from.")
        return 1
    print("labels match the shipped predictions" if checks else
          "(pass --predictions to check the labels against the shipped calls)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
