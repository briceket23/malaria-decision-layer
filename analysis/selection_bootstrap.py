#!/usr/bin/env python3
"""selection_bootstrap.py --- post hoc, exploratory selection-stability analysis.

    python3 analysis/selection_bootstrap.py [--work <repo root>]

Revision analysis (December 2026), written in response to Reviewer 1,
comment 8. POST HOC AND EXPLORATORY: nothing here was in the analysis plan.

Part 1. Selection stability of the factorial's best cell.
    The manuscript reports a best cell (macro bestCell / bestCellAcc), chosen
    by the engine (mag.report, `fixed_only.loc[fixed_only.accuracy.idxmax()]`)
    as the maximum six-class patient-level accuracy over the fixed-rule,
    non-baseline cells of results/factorial.csv (matched post-processing):
    3 checkpoints x 10 rules = 30 cells. Ties go to the first cell in
    factorial.csv row order (pandas idxmax); np.argmax over the same column
    order reproduces that rule.

    Accuracy is per-patient correctness of results/predictions.csv against
    data/patients.csv, after the engine's GROUPING_5 regroup (B. divergens and
    T. brucei -> "other"), exactly as mag.study builds the matrix passed to
    mag.simulate.winners_curse. The per-cell counts are checked against
    results/factorial.csv n_correct before anything is resampled.

    Patient-level bootstrap (B = 2000, numpy default_rng(20261214); one
    rng.integers(0, 170, 170) draw per replicate): in every resample the whole
    selection is repeated (argmax over the same 30 cells, same tie rule).
    Reported: (a) selection frequency per cell; (b) apparent accuracy of the
    selected cell in the resample; (c) accuracy of that cell on the original
    sample; (d) Harrell optimism = mean(b - c) and the optimism-corrected
    accuracy = original best accuracy - optimism. Percentile 2.5/97.5 ranges
    of (b), (c) and (b - c) describe their bootstrap spread; they are not
    confidence intervals for the corrected accuracy.
    The same is repeated, as a secondary check, over the 42-cell family the
    engine's winner's-curse null maximises over (fixed + fitted rules).

Part 2. Feasibility of the same analysis for the S12 reconstruction sweep.
    results/sweep.csv stores, per (condition, rule, threshold), only
    aggregate counts. For each of its rows this script asks whether the
    per-patient calls can be derived from the stored per-patient statistics
    (results_reviewer/scores/patient_scores.csv: screen statistic g and the
    call at the rule's DEFAULT threshold, conditions matched and source,
    RT-DETR included) without the detector caches. Rule.decide calls a
    patient uninfected when g < theta and otherwise takes an argmax of an
    evidence vector that does not depend on theta (for every rule in the
    sweep), so a call at theta >= default is derivable from (g, default
    call); at theta < default it is derivable only when no patient has
    theta <= g < default (the argmax class of those patients is not stored).
    Derived counts are validated against sweep.csv.

Writes results_reviewer/selection_bootstrap/{selection_bootstrap.json,
selection_frequency.csv, replicates.csv, sweep_feasibility.json,
sweep_feasibility.csv} and manuscript/selection.tex (\\defresult macros).
No number is typed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261214
B = 2000
GROUPING_5 = {"Babesia_divergens": "other", "T_brucei": "other"}   # mag.schema
CKPT = {"rtdetr": "RT-DETR", "yolov5x": "YOLOv5x", "yolov8x": "YOLOv8x"}
# rule defaults on the rule's own threshold key (mag.rules.RULES)
DEFAULTS = {"R0": 1e-9, "R1": 0.50, "R2": 0.50, "R3": 0.30, "R4": 2.0,
            "R5": 0.50, "R6": 0.05, "R6b": 0.001, "R7": 0.50, "R8": 0.50}
STORED_CONDITIONS = ("matched", "source")


def regroup(s: pd.Series) -> pd.Series:
    return s.map(lambda x: GROUPING_5.get(x, x))


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}\\%"


def pp(x: float, d: int = 1) -> str:
    t = f"{100 * x:.{d}f}"
    return "$-$" + t[1:] if t.startswith("-") else t      # typographic minus


def fpct(freq: float, reps: int = B) -> str:
    """A selection frequency in percent, rounded half up from its exact count
    (count / B), so that 1,647 of 2,000 prints as 82.4 and not as the binary
    float's 82.3."""
    from decimal import ROUND_HALF_UP, Decimal
    cnt = int(round(freq * reps))
    return str((Decimal(cnt) * 100 / Decimal(reps)).quantize(Decimal("0.1"),
                                                            ROUND_HALF_UP))


def cell_name(c: str) -> str:
    ck, r = c.split(":")
    return f"{CKPT[ck]} with {r}"


def run_bootstrap(C: np.ndarray, cols: list[str], seed: int, reps: int) -> dict:
    n, k = C.shape
    orig = C.mean(axis=0)
    best = int(np.argmax(orig))
    rng = np.random.default_rng(seed)
    sel = np.empty(reps, dtype=int)
    app = np.empty(reps)
    on_orig = np.empty(reps)
    best_in_resample = np.empty(reps)
    for b in range(reps):
        idx = rng.integers(0, n, size=n)
        acc = C[idx].mean(axis=0)
        s = int(np.argmax(acc))           # first maximum: same tie rule
        sel[b] = s
        app[b] = acc[s]
        on_orig[b] = orig[s]
        best_in_resample[b] = acc[best]
    opt = app - on_orig
    freq = np.bincount(sel, minlength=k) / reps
    q = lambda a: [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]
    return {
        "n_patients": int(n), "n_cells": int(k), "B": int(reps), "seed": int(seed),
        "original_best_cell": cols[best],
        "original_best_accuracy": float(orig[best]),
        "original_best_n_correct": int(C[:, best].sum()),
        "selection_frequency": {cols[j]: float(freq[j]) for j in range(k)},
        "n_cells_ever_selected": int((freq > 0).sum()),
        "apparent_mean": float(app.mean()), "apparent_pct": q(app),
        "selected_on_original_mean": float(on_orig.mean()),
        "selected_on_original_pct": q(on_orig),
        "optimism": float(opt.mean()), "optimism_pct": q(opt),
        "optimism_corrected_accuracy": float(orig[best] - opt.mean()),
        "best_cell_resample_accuracy_pct": q(best_in_resample),
        "_sel": sel, "_app": app, "_orig": on_orig,
    }


def part1(w: Path, out: Path) -> tuple[dict, dict, list[str]]:
    pred = pd.read_csv(w / "results/predictions.csv").set_index("patient_id")
    truth = (pd.read_csv(w / "data/patients.csv").set_index("patient_id")
             ["truth"].reindex(pred.index))
    assert truth.notna().all() and len(pred) == 170
    fac = pd.read_csv(w / "results/factorial.csv")
    real = fac[~fac["rule"].str.startswith("B")]
    fixed = real[~real["fitted"].astype(bool)]
    cols30 = [f"{r.checkpoint}:{r.rule}" for r in fixed.itertuples()]
    cols42 = [f"{r.checkpoint}:{r.rule}" for r in real.itertuples()]
    t = regroup(truth).to_numpy()
    C_all = {c: (regroup(pred[c]).to_numpy() == t).astype(float) for c in cols42}
    # validation 1: per-cell counts equal the published factorial table, and
    # the ungrouped (raw seven-label) count is identical
    mism = []
    for r in real.itertuples():
        c = f"{r.checkpoint}:{r.rule}"
        grouped = int(C_all[c].sum())
        raw = int((pred[c].to_numpy() == truth.to_numpy()).sum())
        if grouped != int(r.n_correct) or raw != int(r.n_correct):
            mism.append((c, grouped, raw, int(r.n_correct)))
    assert not mism, f"per-cell counts do not reproduce factorial.csv: {mism}"
    C30 = np.column_stack([C_all[c] for c in cols30])
    C42 = np.column_stack([C_all[c] for c in cols42])
    # validation 2: engine's best cell (idxmax over fixed cells) and its value
    eng = fixed.loc[fixed["accuracy"].idxmax()]
    assert cols30[int(np.argmax(C30.mean(0)))] == f"{eng.checkpoint}:{eng.rule}"
    rj = json.load(open(w / "results/results.json"))
    wc = rj["nulls"]["winners_curse"]["detail"]
    assert wc["n_cells"] == 42 and abs(C42.mean(0).max() - wc["best_accuracy"]) < 1e-12
    assert abs(C42.mean(0).mean() - wc["mean_accuracy"]) < 1e-12
    r30 = run_bootstrap(C30, cols30, SEED, B)
    r42 = run_bootstrap(C42, cols42, SEED, B)
    pd.DataFrame({"replicate": np.arange(1, B + 1),
                  "selected_cell": [cols30[j] for j in r30["_sel"]],
                  "apparent_accuracy": r30["_app"],
                  "accuracy_on_original": r30["_orig"],
                  "optimism": r30["_app"] - r30["_orig"]}
                 ).to_csv(out / "replicates.csv", index=False)
    rows = []
    o30 = C30.mean(0)
    for j, c in enumerate(cols30):
        rows.append({"cell": c, "family": "fixed (30)",
                     "n_correct": int(C30[:, j].sum()), "accuracy": float(o30[j]),
                     "selection_frequency": r30["selection_frequency"][c],
                     "selection_frequency_42": r42["selection_frequency"][c]})
    for c in cols42:
        if c not in cols30:
            rows.append({"cell": c, "family": "fitted",
                         "n_correct": int(C_all[c].sum()),
                         "accuracy": float(C_all[c].mean()),
                         "selection_frequency": float("nan"),
                         "selection_frequency_42": r42["selection_frequency"][c]})
    (pd.DataFrame(rows).sort_values(["selection_frequency", "accuracy"],
                                    ascending=False)
     .to_csv(out / "selection_frequency.csv", index=False))
    validation = {"per_cell_counts_match_factorial_csv": True,
                  "n_cells_checked": len(cols42),
                  "grouped_equals_ungrouped_counts": True,
                  "engine_best_cell_reproduced": f"{eng.checkpoint}:{eng.rule}",
                  "winners_curse_42cell_best_and_mean_reproduced": True}
    return r30, r42, cols30, validation


# --------------------------------------------------------------------------- #
def part2(w: Path, out: Path) -> dict:
    sw = pd.read_csv(w / "results/sweep.csv")
    rj = json.load(open(w / "results/results.json"))
    sweep_ck = rj["sweep"]["checkpoint"]
    ps = pd.read_csv(w / "results_reviewer/scores/patient_scores.csv")
    truth = pd.read_csv(w / "data/patients.csv").set_index("patient_id")["truth"]
    rows = []
    for r in sw.itertuples():
        rec = {"condition": r.condition, "rule": r.rule, "theta_key": r.theta_key,
               "theta": r.theta, "n_correct_sweep": int(r.n_correct)}
        if r.condition not in STORED_CONDITIONS:
            rec.update(derivable=False,
                       reason="no per-patient statistic stored for this condition")
            rows.append(rec)
            continue
        d = ps[(ps.condition == r.condition) & (ps.checkpoint == sweep_ck)
               & (ps.rule == r.rule)].set_index("patient_id")
        g, lab = d["screen"].astype(float), d["label"]
        dflt = DEFAULTS[r.rule]
        if r.theta < dflt:
            amb = int(((g >= r.theta) & (g < dflt)).sum())
            if amb:
                rec.update(derivable=False, n_ambiguous=amb,
                           reason=("threshold below the rule default: argmax class "
                                   "not stored for patients with theta <= g < default"))
                rows.append(rec)
                continue
        call = lab.where(g >= r.theta, "uninfected")
        tt = truth.reindex(call.index)
        nc = int((regroup(call) == regroup(tt)).sum())
        pos, inf = call != "uninfected", tt != "uninfected"
        rec.update(derivable=True, n_correct_derived=nc,
                   tp=int((pos & inf).sum()), tn=int((~pos & ~inf).sum()),
                   matches_sweep=bool(nc == int(r.n_correct)
                                      and int((pos & inf).sum()) == int(r.tp)
                                      and int((~pos & ~inf).sum()) == int(r.tn)))
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(out / "sweep_feasibility.csv", index=False)
    target, tol = 116, 5          # ontology_correction.PUBLISHED["six"], TOLERANCE
    near = (df.n_correct_sweep - target).abs() <= tol
    exact = df.n_correct_sweep == target
    der = df.derivable.astype(bool)
    res = {
        "sweep_checkpoint": sweep_ck,
        "n_configurations": int(len(df)),
        "n_derivable": int(der.sum()),
        "n_not_derivable": int((~der).sum()),
        "n_not_derivable_condition": int((df.condition == "raw").sum()),
        "n_not_derivable_threshold": int((~der & (df.condition != "raw")).sum()),
        "derivable_all_validate": bool(df.loc[der, "matches_sweep"].all()),
        "n_derivable_validated": int(df.loc[der, "matches_sweep"].sum()),
        "n_exact": int(exact.sum()), "n_exact_derivable": int((exact & der).sum()),
        "n_near": int(near.sum()), "n_near_derivable": int((near & der).sum()),
        "exact_rows": df.loc[exact, ["condition", "rule", "theta", "derivable"]]
                       .to_dict("records"),
        "verdict": ("not feasible: per-patient calls cannot be derived for every "
                    "configuration of the sweep without the detector caches"),
    }
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, default=Path(__file__).resolve().parents[1])
    a = ap.parse_args()
    w = a.work
    out = w / "results_reviewer/selection_bootstrap"
    out.mkdir(parents=True, exist_ok=True)
    r30, r42, cols30, val = part1(w, out)
    feas = part2(w, out)
    strip = lambda d: {k: v for k, v in d.items() if not k.startswith("_")}
    json.dump({"post_hoc": True, "exploratory": True,
               "accuracy_definition": ("six-class patient-level accuracy: "
                                       "results/predictions.csv vs data/patients.csv "
                                       "after mag GROUPING_5"),
               "selection_rule": ("argmax of accuracy over the 30 fixed-rule, "
                                  "non-baseline cells of results/factorial.csv "
                                  "(matched); first maximum in factorial.csv row "
                                  "order, as pandas idxmax in mag.report"),
               "resampling": ("patients with replacement, n = 170, one "
                              "rng.integers(0, 170, 170) per replicate"),
               "validation": val, "primary_30_cells": strip(r30),
               "secondary_42_cells": strip(r42)},
              open(out / "selection_bootstrap.json", "w"), indent=1)
    json.dump(feas, open(out / "sweep_feasibility.json", "w"), indent=1)

    # macros
    f = r30["selection_frequency"]
    top = sorted(f.items(), key=lambda kv: (-kv[1], cols30.index(kv[0])))
    acc = {c: v for c, v in zip(cols30, pd.read_csv(out / "selection_frequency.csv")
                                .set_index("cell").loc[cols30, "accuracy"])}
    ncor = pd.read_csv(out / "selection_frequency.csv").set_index("cell")["n_correct"]
    shown = [kv for kv in top if kv[1] >= 0.01]
    rest = [kv for kv in top if 0 < kv[1] < 0.01]
    tab = " ".join(
        f"{cell_name(c)} & {int(ncor[c])}/170 ({pp(acc[c])}) & {fpct(v)} \\\\"
        for c, v in shown)
    if rest:
        tab += (f" {len(rest)} other cells & --- & {fpct(sum(v for _, v in rest))}"
                " (each $<$1.0) \\\\")
    m = []
    d = lambda k, v: m.append(f"\\defresult{{{k}}}{{{v}}}\n")
    m.append("% selection.tex --- written by analysis/selection_bootstrap.py. "
             "Do not edit.\n% Post hoc, exploratory (Reviewer 1, comment 8). "
             "Source: results_reviewer/selection_bootstrap/*.json\n")
    d("sbB", f"{B:,}")
    d("sbSeed", str(SEED))
    d("sbNCells", str(r30["n_cells"]))
    d("sbNCellsAlt", str(r42["n_cells"]))
    d("sbBestCell", cell_name(r30["original_best_cell"]))
    d("sbBestAcc", pct(r30["original_best_accuracy"]))
    d("sbBestFreq", fpct(f[r30["original_best_cell"]]) + "\\%")
    d("sbBestCount", f"{int(round(f[r30['original_best_cell']] * B)):,}")
    d("sbNEverSelected", str(r30["n_cells_ever_selected"]))
    d("sbRunnerUp", cell_name(top[1][0]))
    d("sbRunnerUpFreq", fpct(top[1][1]) + "\\%")
    d("sbApparentMean", pct(r30["apparent_mean"]))
    d("sbApparentLo", pct(r30["apparent_pct"][0]))
    d("sbApparentHi", pct(r30["apparent_pct"][1]))
    d("sbOrigMean", pct(r30["selected_on_original_mean"]))
    d("sbOrigLo", pct(r30["selected_on_original_pct"][0]))
    d("sbOrigHi", pct(r30["selected_on_original_pct"][1]))
    d("sbOptimism", pp(r30["optimism"]))
    d("sbOptimismLo", pp(r30["optimism_pct"][0]))
    d("sbOptimismHi", pp(r30["optimism_pct"][1]))
    d("sbCorrected", pct(r30["optimism_corrected_accuracy"]))
    d("sbBestFreqAlt", fpct(r42["selection_frequency"][r42["original_best_cell"]]) + "\\%")
    d("sbBestCellAlt", cell_name(r42["original_best_cell"]))
    d("sbOptimismAlt", pp(r42["optimism"]))
    d("sbCorrectedAlt", pct(r42["optimism_corrected_accuracy"]))
    d("sbTopTable", tab)
    m.append("% sweep feasibility (results_reviewer/selection_bootstrap/"
             "sweep_feasibility.json)\n")
    d("sfNConfig", str(feas["n_configurations"]))
    d("sfNDerivable", str(feas["n_derivable"]))
    d("sfNRaw", str(feas["n_not_derivable_condition"]))
    d("sfNThreshold", str(feas["n_not_derivable_threshold"]))
    d("sfNExact", str(feas["n_exact"]))
    d("sfNExactDerivable", str(feas["n_exact_derivable"]))
    d("sfNNear", str(feas["n_near"]))
    d("sfNNearDerivable", str(feas["n_near_derivable"]))
    (w / "manuscript/selection.tex").write_text("".join(m))
    print(json.dumps({k: v for k, v in strip(r30).items()
                      if k != "selection_frequency"}, indent=1))
    print("top", top[:6])
    print("42:", strip(r42)["original_best_cell"], r42["optimism"],
          r42["optimism_corrected_accuracy"],
          r42["selection_frequency"][r42["original_best_cell"]])
    print(json.dumps(feas, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
