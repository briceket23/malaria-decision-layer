#!/usr/bin/env python3
r"""Reproduce and diagnose the clustered-GEE discrepancy in the frozen study.

This script deliberately does not rewrite results.json or any frozen result.
It fits the exact 10-rule x 3-checkpoint patient-level correctness grid from
predictions.csv under two working-correlation assumptions, compares the
independence GEE with the engine's independent Fisher-scoring implementation,
and checks whether the saturated rule-by-checkpoint interaction is invariant.

It runs against the UNMODIFIED engine that produced the reported results
(vendor/mag3.0.0-reference, build 8d3140ff57), so what it diagnoses is that
build, not a later one. Adapted from an external revision package; see
analysis/CHANGELOG.md.

Example (paths are relative to the current directory):
    python analysis/gee_diagnostics.py --results results \
        --results-source results_source --results-cap results_cap3000 \
        --patients data/patients.csv --out results_reviewer/gee

Writes gee_diagnostics.json, gee_diagnostics.md and gee.tex (\defresult
macros for every number the manuscript may quote).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2

REPO = Path(__file__).resolve().parents[1]
VENDOR_SRC = REPO / "vendor" / "mag3.0.0-reference" / "src"
if str(VENDOR_SRC) not in sys.path:
    sys.path.insert(0, str(VENDOR_SRC))

from mag import rules  # noqa: E402
from mag.attribute import _design, long_frame, sandwich_check  # noqa: E402
from mag.schema import GROUPING_5, file_sha256  # noqa: E402

#: The source study's five-parasite ontology (Guemas et al. 2024): P. ovale
#: and P. vivax merged; Babesia and Trypanosoma kept separate. NOT the
#: engine's GROUPING_5, which instead pools Babesia with Trypanosoma.
SOURCE_FIVE_GROUPING = {"P_ovale": "P_ovale_vivax", "P_vivax": "P_ovale_vivax"}
from statsmodels.genmod.cov_struct import Exchangeable, Independence  # noqa: E402
from statsmodels.genmod.families import Binomial  # noqa: E402
from statsmodels.genmod.generalized_estimating_equations import GEE  # noqa: E402


def _json_float(x: Any) -> float | None:
    x = float(x)
    return x if math.isfinite(x) else None


def _fit_gee(y, X, groups, cov_struct, cov_type="robust"):
    model = GEE(y, X, groups=groups, family=Binomial(),
                cov_struct=cov_struct)
    result = model.fit(cov_type=cov_type)
    history = getattr(result, "fit_history", {}) or {}
    n_iter = None
    if isinstance(history, dict) and isinstance(history.get("params"), list):
        n_iter = max(0, len(history["params"]) - 1)
    dep = getattr(result, "cov_struct", None)
    dep_params = getattr(dep, "dep_params", None)
    if isinstance(dep_params, np.ndarray):
        dep_params = dep_params.tolist()
    return result, {
        "converged": bool(getattr(result, "converged", True)),
        "iterations_reported": n_iter,
        "working_correlation": type(cov_struct).__name__,
        "dependence_parameters": dep_params,
        "covariance_type": cov_type,
    }


def _wald(result, names: list[str]) -> dict:
    idx = [i for i, name in enumerate(names) if ":" in name]
    beta = np.asarray(result.params, dtype=float)[idx]
    cov = np.asarray(result.cov_params(), dtype=float)[np.ix_(idx, idx)]
    stat = float(beta @ np.linalg.pinv(cov) @ beta)
    df = int(len(idx))
    return {"statistic": stat, "df": df,
            "p_value": float(chi2.sf(stat, df))}


def _load_study(results_dir: Path, patients_path: Path, grouping=GROUPING_5):
    pred_path = results_dir / "predictions.csv"
    if not pred_path.is_file():
        raise FileNotFoundError(f"missing {pred_path}")
    if not patients_path.is_file():
        raise FileNotFoundError(f"missing {patients_path}")

    patients = pd.read_csv(patients_path, dtype={"patient_id": str})
    predictions = pd.read_csv(pred_path, dtype={"patient_id": str})
    if "patient_id" not in patients or "truth" not in patients:
        raise ValueError("patients.csv must contain patient_id and truth")
    if "patient_id" not in predictions:
        raise ValueError("predictions.csv must contain patient_id")
    if patients["patient_id"].duplicated().any():
        raise ValueError("patients.csv contains duplicate patient identifiers")
    if predictions["patient_id"].duplicated().any():
        raise ValueError("predictions.csv contains duplicate patient identifiers")

    order = patients["patient_id"].astype(str).tolist()
    truth = pd.Series(patients["truth"].astype(str).to_numpy(), index=order)
    pred_ids = set(predictions["patient_id"].astype(str))
    if set(order) != pred_ids:
        missing = sorted(set(order) - pred_ids)
        extra = sorted(pred_ids - set(order))
        raise ValueError(f"patient mismatch: {len(missing)} missing predictions; "
                         f"{len(extra)} unknown prediction IDs")

    rule_ids = list(rules.rule_ids())
    checkpoint_ids = sorted({c.split(":", 1)[0] for c in predictions.columns
                             if ":" in c})
    needed = [f"{ck}:{rid}" for ck in checkpoint_ids for rid in rule_ids]
    absent = [c for c in needed if c not in predictions.columns]
    if absent:
        raise ValueError(f"incomplete attribution factorial; missing {absent}")

    p = predictions.set_index("patient_id")
    p.index = p.index.astype(str)
    p = p.reindex(order)
    prediction_map = {
        (ck, rid): pd.Series(p[f"{ck}:{rid}"].astype(str).to_numpy(),
                             index=order)
        for ck in checkpoint_ids for rid in rule_ids
    }
    frame = long_frame(prediction_map, truth, order, rules=rule_ids,
                       checkpoints=checkpoint_ids, grouping=grouping)
    return patients, predictions, frame, rule_ids, checkpoint_ids


def _interaction_ontology_summary(frame: pd.DataFrame) -> dict:
    """Fit robust full-interaction GEE under one explicitly named ontology."""
    y = frame["y"].to_numpy(dtype=float)
    groups = pd.factorize(frame["patient"], sort=True)[0]
    X, names, _, _ = _design(frame, interaction=True)
    exchangeable, ex_info = _fit_gee(y, X, groups, Exchangeable())
    independence, ind_info = _fit_gee(y, X, groups, Independence())
    cell = (frame.groupby(["rule", "checkpoint"], observed=True)["y"]
            .agg(n="size", successes="sum", accuracy="mean")
            .reset_index())
    cell["failures"] = cell["n"] - cell["successes"]
    return {
        "observations": int(len(frame)),
        "patients": int(frame["patient"].nunique()),
        "mean_patient_correctness": float(frame["y"].mean()),
        "design": {"shape": list(X.shape),
                   "rank": int(np.linalg.matrix_rank(X)),
                   "condition_number": float(np.linalg.cond(X)),
                   "interaction_terms": int(sum(":" in n for n in names))},
        "exchangeable": {**ex_info, **_wald(exchangeable, names)},
        "independence": {**ind_info, **_wald(independence, names)},
        "max_abs_beta_difference": float(np.max(np.abs(
            np.asarray(exchangeable.params) - np.asarray(independence.params)))),
        "separated_cells": int(((cell["successes"] == 0) |
                                (cell["failures"] == 0)).sum()),
        "minimum_cell_successes": int(cell["successes"].min()),
        "minimum_cell_failures": int(cell["failures"].min()),
    }


def diagnose_one(results_dir: Path, patients_path: Path) -> dict:
    patients, predictions, frame, rule_ids, checkpoint_ids = _load_study(
        results_dir, patients_path)
    y = frame["y"].to_numpy(dtype=float)
    groups = pd.factorize(frame["patient"], sort=True)[0]
    X_add, names_add, rules_order, cks_order = _design(frame, interaction=False)
    X_full, names_full, _, _ = _design(frame, interaction=True)

    add_ex, add_ex_info = _fit_gee(y, X_add, groups, Exchangeable())
    add_ind, add_ind_info = _fit_gee(y, X_add, groups, Independence())
    hand = sandwich_check(X_add, y, groups)

    full_ex, full_ex_info = _fit_gee(y, X_full, groups, Exchangeable())
    full_ind, full_ind_info = _fit_gee(y, X_full, groups, Independence())
    full_ex_br, full_ex_br_info = _fit_gee(
        y, X_full, groups, Exchangeable(), cov_type="bias_reduced")
    full_ind_br, full_ind_br_info = _fit_gee(
        y, X_full, groups, Independence(), cov_type="bias_reduced")

    cell_table = (frame.groupby(["rule", "checkpoint"], observed=True)["y"]
                  .agg(n="size", successes="sum", accuracy="mean")
                  .reset_index())
    cell_table["failures"] = cell_table["n"] - cell_table["successes"]
    cell_table = cell_table[["rule", "checkpoint", "n", "successes",
                             "failures", "accuracy"]]

    def gap(a, b):
        return float(np.max(np.abs(np.asarray(a) - np.asarray(b))))

    n_per_cluster = frame.groupby("patient", observed=True).size()
    matrix_add = {
        "shape": list(X_add.shape), "rank": int(np.linalg.matrix_rank(X_add)),
        "columns": names_add,
        "condition_number": float(np.linalg.cond(X_add)),
        "reference_rule": rules_order[0],
        "reference_checkpoint": cks_order[0],
    }
    matrix_full = {
        "shape": list(X_full.shape), "rank": int(np.linalg.matrix_rank(X_full)),
        "columns": names_full,
        "condition_number": float(np.linalg.cond(X_full)),
        "interaction_terms": int(sum(":" in n for n in names_full)),
    }
    add_gap = {
        "exchangeable_vs_independence_max_abs_beta": gap(
            add_ex.params, add_ind.params),
        "independence_vs_hand_fisher_max_abs_beta": gap(
            add_ind.params, hand["beta"]),
        "exchangeable_vs_hand_fisher_max_abs_beta": gap(
            add_ex.params, hand["beta"]),
        "largest_exchangeable_independence_coefficient": names_add[int(
            np.argmax(np.abs(np.asarray(add_ex.params) -
                             np.asarray(add_ind.params))))],
    }
    full_interaction = {
        "exchangeable": _wald(full_ex, names_full),
        "independence": _wald(full_ind, names_full),
        "exchangeable_bias_reduced": _wald(full_ex_br, names_full),
        "independence_bias_reduced": _wald(full_ind_br, names_full),
        "max_abs_beta_difference_exchangeable_vs_independence": gap(
            full_ex.params, full_ind.params),
    }

    # The saved study fit used the historical pooled-Babesia/Trypanosoma
    # grouping. Also fit the interaction under the actual six-parasite class
    # ontology and the source paper's five-parasite Ovale/Vivax merge so the
    # inferential result is not mistaken for an ontology-invariant quantity.
    ontology_sensitivities = {}
    for label, grouping in (
            ("six_parasite_classes", None),
            ("source_five_merge_ovale_vivax", SOURCE_FIVE_GROUPING)):
        _, _, variant_frame, _, _ = _load_study(
            results_dir, patients_path, grouping=grouping)
        ontology_sensitivities[label] = _interaction_ontology_summary(
            variant_frame)

    return {
        "analysis": results_dir.name,
        "paths": {"predictions": str((results_dir / "predictions.csv").resolve()),
                  "patients": str(patients_path.resolve())},
        "sha256": {"predictions_csv": file_sha256(results_dir / "predictions.csv"),
                   "patients_csv": file_sha256(patients_path)},
        "cohort": {
            "patients": int(patients["patient_id"].nunique()),
            "observations": int(len(frame)),
            "rules": rule_ids,
            "checkpoints": checkpoint_ids,
            "cluster_count": int(frame["patient"].nunique()),
            "observations_per_cluster_min": int(n_per_cluster.min()),
            "observations_per_cluster_max": int(n_per_cluster.max()),
        },
        "design_matrices": {"additive": matrix_add, "full_interaction": matrix_full},
        "additive_model": {
            "exchangeable": add_ex_info,
            "independence": add_ind_info,
            "hand_fisher_independence": {
                "converged": bool(hand["converged"]),
                "clusters": int(hand["n_clusters"]),
                "method": "Fisher scoring with independence working mean and cluster sandwich covariance",
            },
            "coefficient_gaps": add_gap,
            "max_abs_coefficient_difference_hand_vs_exchangeable": add_gap[
                "exchangeable_vs_hand_fisher_max_abs_beta"],
            "max_abs_coefficient_difference_hand_vs_independence": add_gap[
                "independence_vs_hand_fisher_max_abs_beta"],
        },
        "full_interaction_model": {
            "exchangeable": full_ex_info,
            "independence": full_ind_info,
            "bias_reduced_exchangeable": full_ex_br_info,
            "bias_reduced_independence": full_ind_br_info,
            "wald_tests": full_interaction,
        },
        "ontology_sensitivities": ontology_sensitivities,
        "cell_sparsity": {
            "zero_success_cells": int((cell_table["successes"] == 0).sum()),
            "zero_failure_cells": int((cell_table["failures"] == 0).sum()),
            "minimum_cell_successes": int(cell_table["successes"].min()),
            "minimum_cell_failures": int(cell_table["failures"].min()),
            "cells": cell_table.to_dict(orient="records"),
            "no_separated_cells": bool(
                not ((cell_table["successes"] == 0) |
                     (cell_table["failures"] == 0)).any()),
        },
        "interpretation": (
            "The hand-written Fisher-scoring estimator uses an independence "
            "working mean. Comparing it with an exchangeable GEE on the "
            "non-saturated additive model is not a like-for-like numerical "
            "validation. Its coefficient comparison should be made against "
            "the statsmodels independence GEE. The full interaction design "
            "is saturated at the rule-by-checkpoint cell-mean level; in that "
            "model the point estimates and interaction Wald test can be "
            "compared across the two working correlations."
        ),
    }


def write_report(reports: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "gee_diagnostics.json").write_text(
        json.dumps(reports, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    lines = [
        "# GEE reproducibility diagnostics",
        "",
        "This report is a diagnostic re-analysis of the saved patient-level prediction tables. It does not overwrite the frozen model outputs.",
        "",
        "## Interpretation",
        "",
        "The hand-written Fisher-scoring estimator uses an independence working mean. Its comparison with an exchangeable GEE on the non-saturated additive model is not a like-for-like cross-check. A valid independent implementation comparison is the statsmodels independence GEE versus the hand estimator. The full interaction model includes one parameterised mean for every rule-by-checkpoint cell; its interaction statistic is also checked under both working correlations.",
        "",
    ]
    for r in reports:
        add = r["additive_model"]
        full = r["full_interaction_model"]["wald_tests"]
        am = r["design_matrices"]["additive"]
        fm = r["design_matrices"]["full_interaction"]
        gaps = add["coefficient_gaps"]
        lines.extend([
            f"## {r['analysis']}", "",
            f"- Patients/clusters: {r['cohort']['patients']} / {r['cohort']['cluster_count']}",
            f"- Repeated observations: {r['cohort']['observations']} ({r['cohort']['observations_per_cluster_min']}–{r['cohort']['observations_per_cluster_max']} per patient)",
            f"- Additive design: {am['shape'][0]} × {am['shape'][1]}, rank {am['rank']}, condition number {am['condition_number']:.6g}",
            f"- Full interaction design: {fm['shape'][0]} × {fm['shape'][1]}, rank {fm['rank']}, condition number {fm['condition_number']:.6g}",
            f"- Additive exchangeable vs independence max |Δβ|: {gaps['exchangeable_vs_independence_max_abs_beta']:.9g}",
            f"- Additive hand Fisher vs independence GEE max |Δβ|: {gaps['independence_vs_hand_fisher_max_abs_beta']:.9g}",
            f"- Additive hand Fisher vs exchangeable GEE max |Δβ|: {gaps['exchangeable_vs_hand_fisher_max_abs_beta']:.9g}",
            f"- Full interaction β max |Δβ| (exchangeable vs independence): {full['max_abs_beta_difference_exchangeable_vs_independence']:.9g}",
            f"- Full interaction robust Wald: exchangeable χ²({full['exchangeable']['df']})={full['exchangeable']['statistic']:.6g}, p={full['exchangeable']['p_value']:.6g}; independence χ²({full['independence']['df']})={full['independence']['statistic']:.6g}, p={full['independence']['p_value']:.6g}",
            f"- Bias-reduced covariance sensitivity: exchangeable χ²({full['exchangeable_bias_reduced']['df']})={full['exchangeable_bias_reduced']['statistic']:.6g}, p={full['exchangeable_bias_reduced']['p_value']:.6g}; independence χ²({full['independence_bias_reduced']['df']})={full['independence_bias_reduced']['statistic']:.6g}, p={full['independence_bias_reduced']['p_value']:.6g}",
            f"- Separated rule×checkpoint cells: {r['cell_sparsity']['zero_success_cells'] + r['cell_sparsity']['zero_failure_cells']}; minimum successes/failures per cell: {r['cell_sparsity']['minimum_cell_successes']}/{r['cell_sparsity']['minimum_cell_failures']}",
            f"- Prediction SHA-256: `{r['sha256']['predictions_csv']}`",
            "- Interaction ontology sensitivities:",
            *[f"  - {label}: exchangeable robust Wald "
              f"χ²({v['exchangeable']['df']})={v['exchangeable']['statistic']:.6g}, "
              f"p={v['exchangeable']['p_value']:.6g}; "
              f"independence p={v['independence']['p_value']:.6g}; "
              f"separated cells={v['separated_cells']}"
              for label, v in r['ontology_sensitivities'].items()],
            "",
        ])
    lines.extend([
        "## Scope",
        "",
        "These estimates are conditional on the supplied cohort, patient-level calls, selected rule set, and saved result directory. They do not establish diagnostic utility or external validity. The interaction test is retained as a model-based association within this enriched archive, not a clinical claim.",
    ])
    (out_dir / "gee_diagnostics.md").write_text("\n".join(lines) + "\n",
                                                  encoding="utf-8")


def _p(x: float) -> str:
    x = float(x)
    return f"{x:.4f}" if x >= 1e-4 else f"${_sci(x)}$"


def _sci(x: float) -> str:
    """LaTeX scientific notation with three significant figures."""
    if x == 0:
        return "0"
    m, e = f"{x:.2e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def write_macros(reports: list[dict], out_dir: Path) -> Path:
    """\\defresult macros for every number the manuscript may quote, one
    set per results directory (tag: matched / source / cap)."""
    lines = ["% gee.tex --- generated by gee_diagnostics.py. Do not edit.",
             "% Diagnoses build 8d3140ff57 (vendor/mag3.0.0-reference)."]

    def tag_of(path: str) -> str:
        name = Path(path).parent.name
        return {"results": "Matched", "results_source": "Source",
                "results_cap3000": "Cap"}.get(name, name.replace("_", ""))

    def d(name, val):
        lines.append(f"\\defresult{{{name}}}{{{val}}}")

    for r in reports:
        t = tag_of(r["paths"]["predictions"])
        gaps = r["additive_model"]["coefficient_gaps"]
        w = r["full_interaction_model"]["wald_tests"]
        d(f"gee{t}AddExchIndepGap", f"{gaps['exchangeable_vs_independence_max_abs_beta']:.3f}")
        # These two are numerically zero; their exact digits depend on the
        # platform's linear algebra (Linux 6.9e-15 vs Windows 2.4e-15 for the
        # same data), so they are reported as bounds, which are reproducible.
        hg = gaps['independence_vs_hand_fisher_max_abs_beta']
        fg = w['max_abs_beta_difference_exchangeable_vs_independence']
        d(f"gee{t}HandIndepGap", "$<10^{-9}$" if hg < 1e-9 else f"${_sci(hg)}$")
        d(f"gee{t}FullExchIndepGap", "$<10^{-13}$" if fg < 1e-13 else f"${_sci(fg)}$")
        d(f"gee{t}IntWald", f"{w['exchangeable']['statistic']:.2f}")
        d(f"gee{t}IntDf", f"{w['exchangeable']['df']}")
        d(f"gee{t}IntP", _p(w['exchangeable']['p_value']))
        d(f"gee{t}IntWaldMD", f"{w['exchangeable_bias_reduced']['statistic']:.2f}")
        d(f"gee{t}IntPMD", _p(w['exchangeable_bias_reduced']['p_value']))
        onto = r.get("ontology_sensitivities") or {}
        for key, short in (("six_parasite_classes", "Six"),
                           ("source_five_merge_ovale_vivax", "Five")):
            ex = (onto.get(key) or {}).get("exchangeable") or {}
            if "p_value" in ex:
                d(f"gee{t}Int{short}P", _p(ex["p_value"]))
                d(f"gee{t}Int{short}Wald", f"{float(ex['statistic']):.2f}")
    path = out_dir / "gee.tex"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=REPO / "results")
    ap.add_argument("--results-source", type=Path, default=None)
    ap.add_argument("--results-cap", type=Path, default=None)
    ap.add_argument("--patients", type=Path, default=REPO / "data" / "patients.csv")
    ap.add_argument("--out", type=Path, default=REPO / "results_reviewer" / "gee")
    args = ap.parse_args(argv)

    dirs = [args.results]
    if args.results_source:
        dirs.append(args.results_source)
    if args.results_cap:
        dirs.append(args.results_cap)
    reports = []
    for directory in dirs:
        directory = directory.resolve()      # relative to the current directory
        print(f"diagnosing {directory}")
        reports.append(diagnose_one(directory, args.patients.resolve()))
    write_report(reports, args.out.resolve())
    print(f"wrote {write_macros(reports, args.out.resolve())}")
    print(f"wrote {args.out / 'gee_diagnostics.json'}")
    print(f"wrote {args.out / 'gee_diagnostics.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
