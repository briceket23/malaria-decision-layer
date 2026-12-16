#!/usr/bin/env python3
r"""test_baseline_tools.py --- freeze / compare on a fixture with a known
baseline, then perturb it in each of the ways the comparator must classify.

    python test_baseline_tools.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import baseline_tools as BT

FAILED = 0


def check(name, ok, detail=""):
    global FAILED
    print(f"  [{'ok ' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        FAILED += 1


def fixture(root: Path):
    import pandas as pd
    (root / "build" / "results").mkdir(parents=True)
    (root / "build" / "data").mkdir(parents=True)
    pids = [f"S{i:03d}" for i in range(20)]
    species = ["uninfected"] * 8 + ["P_falciparum"] * 12
    pd.DataFrame({"patient_id": pids, "centre": ["A"] * 8 + ["B"] * 12,
                  "species": species, "partition": "test"}).to_csv(
        root / "build" / "data" / "patients.csv", index=False)
    wide = {"patient": pids,
            "rtdetr:R0": ["P_falciparum"] * 20,
            "rtdetr:R4": ["uninfected"] * 7 + ["P_falciparum"] * 13}
    pd.DataFrame(wide).to_csv(root / "build" / "results" / "predictions.csv",
                              index=False)
    pd.DataFrame([{"rule": "R0", "checkpoint": "rtdetr", "accuracy": 0.6,
                   "sensitivity": 1.0, "specificity": 0.0},
                  {"rule": "R4", "checkpoint": "rtdetr", "accuracy": 0.95,
                   "sensitivity": 1.0, "specificity": 0.875}]).to_csv(
        root / "build" / "results" / "factorial.csv", index=False)
    (root / "build" / "results" / "results.json").write_text(json.dumps({
        "confirmatory": {"checkpoint": "rtdetr", "mcnemar": {"b": 7, "c": 0}},
        "reconstruction": {"n_correct": 105, "published": 135}}))
    (root / "build" / "results" / "results.tex").write_text(
        "\\defresult{primaryB}{7}\n\\defresult{permCkptP}{0.0001}\n"
        "\\defresult{boxRawrtdetr}{300.0}\n\\defresult{someSentence}{a b c}\n")


def run(argv):
    return BT.main(argv)


def main() -> int:
    import pandas as pd
    with tempfile.TemporaryDirectory() as td:
        root = Path(td); fixture(root)
        cwd = os.getcwd(); os.chdir(root)
        try:
            print("\nfreeze")
            rc = run(["freeze", "--out", "baseline"])
            check("freeze succeeds", rc == BT.EXIT_OK, str(rc))
            fb = json.loads((root / "baseline" / "frozen_results.json").read_text())
            check("calls frozen for both arms", set(fb["calls"]) == {"rtdetr:R0", "rtdetr:R4"})
            check("confusion recomputed: R0 FP=8, TN=0",
                  fb["confusion"]["rtdetr:R0"]["FP"] == 8 and fb["confusion"]["rtdetr:R0"]["TN"] == 0)
            check("confusion recomputed: R4 TN=7, FP=1",
                  fb["confusion"]["rtdetr:R4"]["TN"] == 7 and fb["confusion"]["rtdetr:R4"]["FP"] == 1)
            check("macros frozen", fb["macros"].get("primaryB") == "7")
            check("inputs hashed", len(fb["inputs"]) >= 4)
            check("version is a sha256", len(fb["version"]) == 64)

            print("\nfreeze refuses to overwrite")
            check("second freeze refused", run(["freeze", "--out", "baseline"]) == BT.EXIT_PRECONDITION)

            print("\ncompare: unchanged build")
            rc = run(["compare", "--baseline", "baseline", "--report", "r0.json"])
            check("identical build passes", rc == BT.EXIT_OK, str(rc))

            print("\ncompare: a Monte-Carlo macro moves within its precision")
            tex = root / "build" / "results" / "results.tex"
            tex.write_text(tex.read_text().replace("{permCkptP}{0.0001}", "{permCkptP}{0.0002}"))
            rc = run(["compare", "--baseline", "baseline", "--report", "r1.json"])
            check("within-precision MC change is tolerance", rc == BT.EXIT_OK, str(rc))

            print("\ncompare: an undeclared non-consequential macro change")
            tex.write_text(tex.read_text().replace("{someSentence}{a b c}", "{someSentence}{a b d}"))
            rc = run(["compare", "--baseline", "baseline", "--report", "r2.json"])
            check("undeclared change -> EXIT_DIFF", rc == BT.EXIT_DIFF, str(rc))
            (root / "baseline" / "approved_changes.json").write_text(json.dumps({"approved": [
                {"key": "someSentence", "reason": "wording fix", "approved_by": "t", "date": "2026-08-31"}]}))
            rc = run(["compare", "--baseline", "baseline", "--report", "r3.json"])
            check("declared change -> passes", rc == BT.EXIT_OK, str(rc))

            print("\ncompare: a patient call flips")
            pc = root / "build" / "results" / "predictions.csv"
            df = pd.read_csv(pc); df.loc[0, "rtdetr:R4"] = "P_falciparum"; df.to_csv(pc, index=False)
            rc = run(["compare", "--baseline", "baseline", "--report", "r4.json"])
            check("flipped call -> CONSEQUENTIAL", rc == BT.EXIT_CONSEQUENTIAL, str(rc))
            rep = json.loads((root / "r4.json").read_text())
            check("the flipped patient and its confusion table are named",
                  any("calls.rtdetr:R4.S000" in str(r) for r in rep["CONSEQUENTIAL"])
                  and any("confusion.rtdetr:R4" in str(r) for r in rep["CONSEQUENTIAL"]))

            print("\ncompare: a consequential macro changes even if 'approved'")
            df.loc[0, "rtdetr:R4"] = "uninfected"; df.to_csv(pc, index=False)
            tex.write_text(tex.read_text().replace("{primaryB}{7}", "{primaryB}{8}"))
            (root / "baseline" / "approved_changes.json").write_text(json.dumps({"approved": [
                {"key": "someSentence", "reason": "wording fix", "approved_by": "t", "date": "2026-08-31"},
                {"key": "primaryB", "reason": "x", "approved_by": "t", "date": "2026-08-31"}]}))
            rc = run(["compare", "--baseline", "baseline", "--report", "r5.json"])
            check("consequential macro still fails the build", rc == BT.EXIT_CONSEQUENTIAL, str(rc))
        finally:
            os.chdir(cwd)
    print(f"\n{'ALL PASS' if not FAILED else f'{FAILED} FAILURE(S)'}")
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
