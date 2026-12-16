#!/usr/bin/env python3
"""Regression tests for matched working-correlation GEE validation."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "vendor" / "mag3.0.0-reference" / "src"))

from mag.attribute import _design, sandwich_check  # noqa: E402
from statsmodels.genmod.cov_struct import Exchangeable, Independence  # noqa: E402
from statsmodels.genmod.families import Binomial  # noqa: E402
from statsmodels.genmod.generalized_estimating_equations import GEE  # noqa: E402


def check(label: str, condition: bool, detail: str = "") -> bool:
    print(f"  [{'ok ' if condition else 'FAIL'}] {label}" +
          (f" ({detail})" if detail else ""))
    return condition


def main() -> int:
    print("GEE working-correlation diagnostics")
    generator = np.random.default_rng(723)
    rows = []
    n_patients = 80
    for patient in range(n_patients):
        random_intercept = generator.normal(0.0, 0.75)
        for checkpoint in ("ck_a", "ck_b"):
            for rule in ("R0", "R1", "R2"):
                rule_effect = {"R0": 0.0, "R1": 0.35, "R2": -0.2}[rule]
                ck_effect = 0.25 if checkpoint == "ck_b" else 0.0
                interaction = (0.30 if (rule == "R2" and checkpoint == "ck_b")
                               else 0.0)
                eta = -0.35 + rule_effect + ck_effect + interaction + random_intercept
                probability = 1.0 / (1.0 + np.exp(-eta))
                rows.append({"patient": f"P{patient:03d}",
                             "rule": rule, "checkpoint": checkpoint,
                             "y": int(generator.random() < probability)})
    frame = pd.DataFrame(rows)
    frame["rule"] = frame["rule"].astype("category")
    frame["checkpoint"] = frame["checkpoint"].astype("category")
    groups = pd.factorize(frame["patient"], sort=True)[0]
    y = frame["y"].to_numpy(dtype=float)
    X_add, add_names, _, _ = _design(frame, interaction=False)
    X_full, full_names, _, _ = _design(frame, interaction=True)

    independence = GEE(y, X_add, groups=groups, family=Binomial(),
                       cov_struct=Independence()).fit()
    exchangeable = GEE(y, X_add, groups=groups, family=Binomial(),
                       cov_struct=Exchangeable()).fit()
    hand = sandwich_check(X_add, y, groups)
    gap_hand = float(np.max(np.abs(np.asarray(independence.params) - hand["beta"])))

    full_ind = GEE(y, X_full, groups=groups, family=Binomial(),
                   cov_struct=Independence()).fit()
    full_ex = GEE(y, X_full, groups=groups, family=Binomial(),
                  cov_struct=Exchangeable()).fit()
    gap_full = float(np.max(np.abs(np.asarray(full_ind.params) -
                                   np.asarray(full_ex.params))))

    ok = True
    ok &= check("all patient clusters contribute six observations",
                len(frame) == n_patients * 6 and
                frame.groupby("patient", observed=True).size().eq(6).all())
    ok &= check("additive model matrix full rank",
                np.linalg.matrix_rank(X_add) == X_add.shape[1],
                f"{X_add.shape}; rank {np.linalg.matrix_rank(X_add)}")
    ok &= check("saturated interaction matrix full rank",
                np.linalg.matrix_rank(X_full) == X_full.shape[1],
                f"{X_full.shape}; rank {np.linalg.matrix_rank(X_full)}")
    ok &= check("hand Fisher scoring converges", hand["converged"])
    ok &= check("hand Fisher agrees with statsmodels independence GEE",
                gap_hand < 1e-6, f"max |Δβ|={gap_hand:.3e}")
    ok &= check("full interaction coefficients invariant to working correlation",
                gap_full < 1e-6, f"max |Δβ|={gap_full:.3e}")
    ok &= check("both main working-correlation fits converge",
                bool(getattr(independence, "converged", True)) and
                bool(getattr(exchangeable, "converged", True)))

    # Variables are intentionally retained in the fixture so the test fails
    # loudly if future changes remove or reorder the named model columns.
    ok &= check("model column names remain identifiable",
                add_names[0] == "(intercept)" and
                sum(":" in name for name in full_names) == 2)

    print("ALL PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
