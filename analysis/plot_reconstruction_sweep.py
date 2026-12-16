#!/usr/bin/env python3
"""
plot_reconstruction_sweep.py --- redraw the reconstruction-sweep figure against
the class-ontology-aligned target.

The engine's original figure was drawn against the source study's five-class
total (135/170). This analysis scores in the six-class ontology, whose
like-for-like published target is 116/170 (Guemas et al. 2024, Table 4, RT-DETR
column). This script redraws the same distribution against the correct target,
from the same cached sweep.csv. It computes nothing new about the study; it only
re-plots what the completed run already wrote.

USAGE
    python plot_reconstruction_sweep.py --sweep results/sweep.csv \\
        --recon 105 --target 116 --out manuscript/results/figures/reconstruction_sweep
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="results/sweep.csv")
    ap.add_argument("--recon", type=int, required=True,
                    help="documented-rule reconstruction total (six-class)")
    ap.add_argument("--target", type=int, required=True,
                    help="published like-for-like total (six-class)")
    ap.add_argument("--tolerance", type=int, default=5)
    ap.add_argument("--total", type=int, default=170)
    ap.add_argument("--out", required=True, help="output path without extension")
    a = ap.parse_args()

    p = Path(a.sweep)
    if not p.exists():
        sys.exit(f"REFUSED  missing {p}")
    rows = list(csv.DictReader(open(p, newline="")))
    vals = [int(float(r["n_correct"])) for r in rows if r.get("n_correct")]
    if not vals:
        sys.exit("REFUSED  no n_correct values in sweep.csv")

    fig, ax = plt.subplots(figsize=(7.2, 3.6))

    lo, hi = min(vals), max(vals)
    bins = range(lo, hi + 2)
    ax.hist(vals, bins=bins, color="#9ecae1", edgecolor="#4a6f8a", linewidth=0.4,
            label=f"{len(vals)} post hoc configurations")

    band = ax.axvspan(a.target - a.tolerance, a.target + a.tolerance,
                      color="#f0c987", alpha=0.35, zorder=0,
                      label=f"±{a.tolerance}-patient tolerance")
    ax.axvline(a.target, color="#b03a2e", lw=2.0, zorder=5,
               label=f"published six-class total ({a.target}/{a.total})")
    ax.axvline(a.recon, color="#1b5e20", lw=2.0, ls="--", zorder=5,
               label=f"documented rule, reconstructed ({a.recon}/{a.total})")

    ax.set_xlabel(f"patient-level total correct (of {a.total}), six-class ontology")
    ax.set_ylabel("configurations")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)

    n_exact = sum(1 for v in vals if v == a.target)
    n_within = sum(1 for v in vals if abs(v - a.target) <= a.tolerance)
    print(f"wrote {out}.pdf / {out}.png")
    print(f"  configurations: {len(vals)}  exact at {a.target}: {n_exact}  "
          f"within {a.tolerance}: {n_within}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
