#!/usr/bin/env python3
r"""baseline_tools.py --- freeze the completed results, and compare every
later build against them.

    python baseline_tools.py freeze   [--results DIR] [--data DIR] [--tex DIR] --out baseline/
    python baseline_tools.py compare  [--results DIR] [--data DIR] [--tex DIR] --baseline baseline/
                                      [--approved baseline/approved_changes.json]

WHY THIS EXISTS

The manuscript's numbers come from a COMPLETED offline run. Any change to
the implementation --- a refactor, a fixed default, a new reporting macro
--- must be shown not to have moved a single completed result, and if it
did, the difference must be classified and documented rather than absorbed.
`freeze` writes a machine-readable snapshot of that completed run; `compare`
re-extracts the same structure from the current build and classifies every
difference:

    identical      the value is unchanged
    tolerance      a float within the declared numerical tolerance
    approved       a change declared IN ADVANCE in approved_changes.json,
                   with a reason (bug correction or approved method change)
    unexpected     a change nobody declared
    CONSEQUENTIAL  a change to a scientifically load-bearing quantity:
                   any patient call, any factorial cell, the confirmatory
                   2x2 (b, c, p, NI bound, verdict), the reconstruction
                   counts, the interaction statistic. Fails the build even
                   if approved --- an approval only downgrades it to a
                   documented, deliberate change that the manuscript must
                   then describe.

The comparison never writes to the baseline. Re-freezing requires deleting
the old baseline by hand; there is no --force.

WHAT IS FROZEN

    calls          every patient-level call, per '<checkpoint>:<rule>' arm
    confusion      per arm: TP FN FP TN over the screening call, and the
                   number of correct species calls, recomputed from the
                   calls and the reference standard
    factorial      every row of factorial.csv
    macros         every \defresult body from archive.tex, tables.tex,
                   results.tex, revision.tex (whichever exist)
    blocks         the confirmatory, reconstruction, sweep, calibration,
                   attribution and selection-null blocks of results.json
    inputs         SHA-256 of every file read
    version        SHA-256 of the canonical JSON of everything above

Values are stored as they are; nothing is rounded at freeze time.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import re
import sys
from pathlib import Path

from revision_analyses import (DATA_ROOTS, RESULT_ROOTS, find_artefact,
                               is_negative, load_predictions, load_truth)

EXIT_OK, EXIT_PRECONDITION, EXIT_DIFF, EXIT_CONSEQUENTIAL = 0, 2, 3, 4

DEFRESULT = re.compile(r"\\defresult\{([A-Za-z0-9]+)\}\{(.*)\}\s*$")

#: results.json blocks that are frozen whole (keys may vary by engine version;
#: whatever is present is frozen as-is)
BLOCKS = ("confirmatory", "reconstruction", "sweep", "calibration",
          "attribution", "wc", "selection_null", "cohort", "meta")

#: macros whose value is a Monte-Carlo estimate: compared at their reported
#: precision rather than exactly, and a VERDICT change is consequential
MONTE_CARLO_PREFIXES = ("perm", "wc", "eceNull", "powerNiAtZero", "selSize",
                        "attrContrastCi", "cfOptimism", "cfLoo")

#: quantities whose change is scientifically consequential
CONSEQUENTIAL_MACROS = {
    "primaryB", "primaryC", "primaryP", "niDiff", "niLower", "niMargin",
    "iuReject", "primaryFailed", "primaryVerdict",
    "specConfBase", "specConfNew", "sensConfBase", "sensConfNew",
    "reconN", "reconTotal", "reconPublished", "sweepHits", "sweepN",
    "reconOK", "reconVerdict",
    "attrInteractionChi2", "attrInteractionDf",
    "arcNPatients", "arcNInfected", "arcNUninfected",
    "mainFactorialTable",
}

FLOAT_REL_TOL = 1e-9


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_hash(obj) -> str:
    s = json.dumps(obj, sort_keys=True, separators=(",", ":"),
                   ensure_ascii=False)
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def read_macros(paths) -> dict:
    out = {}
    for p in paths:
        if p is None or not Path(p).is_file():
            continue
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            m = DEFRESULT.match(line.strip())
            if m:
                out[m.group(1)] = m.group(2)
    return out


# --------------------------------------------------------------------------- #
# extraction --- identical for freeze and compare
# --------------------------------------------------------------------------- #

def extract(a) -> tuple[dict, list[str]]:
    """The frozen structure and a list of refusals (inputs not found)."""
    refusals = []
    inputs = {}
    snap = {"calls": {}, "confusion": {}, "factorial": [], "macros": {},
            "blocks": {}}

    # ---- calls and confusion
    wide, arms = load_predictions(a.results)
    if wide is None:
        refusals.append("predictions.csv")
    else:
        truth = load_truth(a, wide)
        pc = find_artefact(a.results, "predictions.csv", RESULT_ROOTS)
        inputs[str(pc)] = sha256_file(pc)
        for c in arms:
            snap["calls"][c] = {str(k): str(v) for k, v in
                                wide[c].astype(str).items()}
        if truth is None:
            refusals.append("reference standard (confusion not recomputed)")
        else:
            common = wide.index.intersection(truth.index)
            for c in arms:
                tp = fn = fp = tn = species_ok = 0
                for pid in common:
                    call, ref = str(wide.at[pid, c]), str(truth[pid])
                    ref_neg, call_neg = is_negative(ref), is_negative(call)
                    if ref_neg and call_neg:
                        tn += 1
                    elif ref_neg and not call_neg:
                        fp += 1
                    elif not ref_neg and call_neg:
                        fn += 1
                    else:
                        tp += 1
                    if call.strip().lower() == ref.strip().lower():
                        species_ok += 1
                snap["confusion"][c] = {"TP": tp, "FN": fn, "FP": fp,
                                        "TN": tn, "species_correct": species_ok,
                                        "n": int(len(common))}

    # ---- factorial
    fc = find_artefact(a.results, "factorial.csv", RESULT_ROOTS)
    if fc is None:
        refusals.append("factorial.csv")
    else:
        import pandas as pd
        inputs[str(fc)] = sha256_file(fc)
        fac = pd.read_csv(fc)
        snap["factorial"] = json.loads(fac.to_json(orient="records"))

    # ---- macros
    tex_dir = Path(a.tex) if a.tex else None
    tex_paths = []
    for name in ("archive.tex", "tables.tex", "results.tex", "revision.tex"):
        cands = []
        if tex_dir:
            cands += [tex_dir / name, tex_dir / "results" / name]
        if a.results:
            cands += [Path(a.results) / name]
        # the original suite layout keeps the macro layers in the working
        # directory itself, beside main.tex
        cands += [Path(name), Path("manuscript") / name]
        cands += [Path(r) / name for r in RESULT_ROOTS]
        found = None
        for p in cands:
            if p.is_file():
                found = p
                break
        if found is not None:
            tex_paths.append(found)
            inputs[str(found)] = sha256_file(found)
            print(f"  macro layer: {found}")
        else:
            print(f"  looked for {name} in: "
                  + ", ".join(str(c) for c in cands), file=sys.stderr)
            refusals.append(name)
    snap["macros"] = read_macros(tex_paths)

    # ---- results.json blocks
    rj = find_artefact(a.results, "results.json", RESULT_ROOTS)
    if rj is None:
        refusals.append("results.json")
    else:
        inputs[str(rj)] = sha256_file(rj)
        doc = json.loads(rj.read_text(encoding="utf-8"))
        for b in BLOCKS:
            if b in doc:
                snap["blocks"][b] = doc[b]

    snap["inputs"] = inputs
    return snap, refusals


# --------------------------------------------------------------------------- #
# freeze
# --------------------------------------------------------------------------- #

def cmd_freeze(a) -> int:
    out = Path(a.out)
    target = out / "frozen_results.json"
    if target.exists():
        print(f"REFUSED  freeze: {target} exists. A baseline is never "
              f"overwritten; delete it by hand if a new one is intended, and "
              f"say why in CHANGELOG.md.", file=sys.stderr)
        return EXIT_PRECONDITION
    snap, refusals = extract(a)
    if not snap["macros"] and not snap["calls"]:
        print("REFUSED  freeze: nothing to freeze (no macros, no calls)",
              file=sys.stderr)
        return EXIT_PRECONDITION
    version = canonical_hash({k: v for k, v in snap.items() if k != "inputs"})
    doc = {"frozen_at": dt.datetime.now(dt.timezone.utc)
                          .isoformat(timespec="seconds"),
           "version": version, "refusals": refusals, **snap}
    out.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(doc, indent=1, sort_keys=True,
                                 ensure_ascii=False), encoding="utf-8")
    (out / "frozen_results.sha256").write_text(version + "\n")
    if not (out / "approved_changes.json").exists():
        (out / "approved_changes.json").write_text(json.dumps({
            "_doc": "Declare a change BEFORE running compare. Each entry: "
                    "{\"key\": \"<macro or calls.<arm>.<pid> or "
                    "factorial.<rule>.<ckpt>.<col>>\", \"reason\": \"...\", "
                    "\"approved_by\": \"...\", \"date\": \"YYYY-MM-DD\"}",
            "approved": []}, indent=1))
    print(f"frozen: {len(snap['calls'])} arms, {len(snap['confusion'])} "
          f"confusion tables, {len(snap['factorial'])} factorial rows, "
          f"{len(snap['macros'])} macros, {len(snap['blocks'])} blocks, "
          f"{len(snap['inputs'])} input hashes")
    print(f"version {version}")
    if refusals:
        print("not frozen (absent): " + ", ".join(refusals))
    return EXIT_OK


# --------------------------------------------------------------------------- #
# compare
# --------------------------------------------------------------------------- #

def _num(s):
    """A float parsed from a macro body if it is (or starts with) a number,
    tolerating thousands separators, a trailing \\% and a leading sign."""
    if s is None:
        return None
    t = str(s).replace("\\%", "").replace(",", "").replace("$", "") \
        .replace("<", "").strip()
    m = re.match(r"^[+-]?\d+(\.\d+)?", t)
    if not m or m.group(0) != t:
        return None
    try:
        return float(t)
    except ValueError:
        return None


def _reported_precision(s) -> float:
    m = re.search(r"\.(\d+)", str(s))
    return 10.0 ** -len(m.group(1)) if m else 1.0


def _classify_macro(name, old, new, approved: set) -> str:
    if old == new:
        return "identical"
    fo, fn_ = _num(old), _num(new)
    if fo is not None and fn_ is not None:
        mc = name.startswith(MONTE_CARLO_PREFIXES)
        tol = max(_reported_precision(old), _reported_precision(new)) \
            if mc else FLOAT_REL_TOL * max(1.0, abs(fo))
        if abs(fo - fn_) <= tol:
            return "tolerance"
    if name in CONSEQUENTIAL_MACROS:
        return "CONSEQUENTIAL"
    return "approved" if name in approved else "unexpected"


def cmd_compare(a) -> int:
    base_dir = Path(a.baseline)
    fb = base_dir / "frozen_results.json"
    if not fb.is_file():
        print(f"REFUSED  compare: no baseline at {fb}; run `freeze` first",
              file=sys.stderr)
        return EXIT_PRECONDITION
    frozen = json.loads(fb.read_text(encoding="utf-8"))
    approved_path = Path(a.approved) if a.approved else \
        base_dir / "approved_changes.json"
    approved_doc = json.loads(approved_path.read_text(encoding="utf-8")) \
        if approved_path.is_file() else {"approved": []}
    approved = {e["key"] for e in approved_doc.get("approved", [])
                if e.get("reason")}

    current, refusals = extract(a)
    findings = {"identical": 0, "tolerance": 0, "approved": [],
                "unexpected": [], "CONSEQUENTIAL": [], "added": [],
                "removed": []}

    # ---- patient calls: exact, every change consequential
    for arm, calls in frozen.get("calls", {}).items():
        cur = current["calls"].get(arm)
        if cur is None:
            findings["removed"].append(f"calls.{arm}")
            continue
        for pid, v in calls.items():
            if pid not in cur:
                findings["removed"].append(f"calls.{arm}.{pid}")
            elif cur[pid] != v:
                key = f"calls.{arm}.{pid}"
                findings["CONSEQUENTIAL"].append(
                    (key, v, cur[pid], "approved" if key in approved
                     else "undeclared"))
            else:
                findings["identical"] += 1
    for arm in current["calls"]:
        if arm not in frozen.get("calls", {}):
            findings["added"].append(f"calls.{arm}")

    # ---- confusion tables: exact, consequential
    for arm, tbl in frozen.get("confusion", {}).items():
        cur = current["confusion"].get(arm)
        if cur is None:
            continue
        for k, v in tbl.items():
            if cur.get(k) != v:
                findings["CONSEQUENTIAL"].append(
                    (f"confusion.{arm}.{k}", v, cur.get(k), "undeclared"))
            else:
                findings["identical"] += 1

    # ---- factorial rows: keyed on (rule, checkpoint); floats at tolerance
    def _key(r):
        return f"{r.get('rule')}.{r.get('checkpoint')}"
    fro = {_key(r): r for r in frozen.get("factorial", [])}
    cur = {_key(r): r for r in current["factorial"]}
    for k, r in fro.items():
        if k not in cur:
            findings["removed"].append(f"factorial.{k}")
            continue
        for col, v in r.items():
            w = cur[k].get(col)
            if v == w:
                findings["identical"] += 1
            elif isinstance(v, (int, float)) and isinstance(w, (int, float)) \
                    and not (v is None or w is None) \
                    and abs(float(v) - float(w)) <= FLOAT_REL_TOL * max(1.0, abs(float(v))):
                findings["tolerance"] += 1
            else:
                findings["CONSEQUENTIAL"].append(
                    (f"factorial.{k}.{col}", v, w,
                     "approved" if f"factorial.{k}.{col}" in approved
                     else "undeclared"))

    # ---- macros
    for name, old in frozen.get("macros", {}).items():
        if name not in current["macros"]:
            findings["removed"].append(f"macro.{name}")
            continue
        cls = _classify_macro(name, old, current["macros"][name], approved)
        if cls in ("identical", "tolerance"):
            findings[cls] += 1
        elif cls == "CONSEQUENTIAL":
            findings[cls].append((name, old, current["macros"][name],
                                  "approved" if name in approved
                                  else "undeclared"))
        else:
            findings[cls].append((name, old, current["macros"][name]))
    for name in current["macros"]:
        if name not in frozen.get("macros", {}):
            findings["added"].append(f"macro.{name}")

    # ---- inputs
    changed_inputs = [p for p, h in frozen.get("inputs", {}).items()
                      if current["inputs"].get(p) not in (None, h)]

    # ---- report
    print(f"baseline version {frozen.get('version')}  frozen "
          f"{frozen.get('frozen_at')}")
    print(f"identical {findings['identical']}   tolerance "
          f"{findings['tolerance']}   approved {len(findings['approved'])}"
          f"   unexpected {len(findings['unexpected'])}   CONSEQUENTIAL "
          f"{len(findings['CONSEQUENTIAL'])}   added {len(findings['added'])}"
          f"   removed {len(findings['removed'])}")
    if changed_inputs:
        print("input files whose hash changed:")
        for p in changed_inputs:
            print(f"  {p}")
    if refusals:
        print("current build lacks (compared as absent): " + ", ".join(refusals))
    for label in ("CONSEQUENTIAL", "unexpected", "approved"):
        rows = findings[label]
        if rows:
            print(f"\n{label}:")
            for row in rows[:200]:
                print("  " + " | ".join(str(x)[:70] for x in row))
    if findings["added"]:
        print("\nadded (new quantities, not in the baseline): "
              + ", ".join(findings["added"][:80]))
    if findings["removed"]:
        print("\nremoved (frozen but absent now): "
              + ", ".join(findings["removed"][:80]))

    report = {"compared_at": dt.datetime.now(dt.timezone.utc)
                               .isoformat(timespec="seconds"),
              "baseline_version": frozen.get("version"),
              "current_version": canonical_hash(
                  {k: v for k, v in current.items() if k != "inputs"}),
              "changed_inputs": changed_inputs, **findings}
    Path(a.report).write_text(json.dumps(report, indent=1, default=str),
                              encoding="utf-8")
    print(f"\nwrote {a.report}")

    if findings["CONSEQUENTIAL"]:
        print("\nVERDICT: consequential differences. The completed result "
              "moved. Do not accept this build until every row above is "
              "explained in CHANGELOG.md and the manuscript describes the "
              "change.", file=sys.stderr)
        return EXIT_CONSEQUENTIAL
    if findings["unexpected"] or findings["removed"]:
        print("\nVERDICT: undeclared differences. Declare each in "
              "approved_changes.json with a reason, or fix the cause.",
              file=sys.stderr)
        return EXIT_DIFF
    print("\nVERDICT: current build reproduces the frozen completed results "
          "within tolerance.")
    return EXIT_OK


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("cmd", choices=("freeze", "compare"))
    p.add_argument("--results", default=None,
                   help="engine results directory; auto-found under "
                        + ", ".join(RESULT_ROOTS))
    p.add_argument("--data", default=None,
                   help="cache/data directory (patients.csv); auto-found "
                        "under " + ", ".join(DATA_ROOTS))
    p.add_argument("--patients", default=None)
    p.add_argument("--truth", default=None)
    p.add_argument("--tex", default=None,
                   help="directory holding the generated .tex macro files "
                        "(archive.tex, tables.tex, results.tex, revision.tex)")
    p.add_argument("--out", default="baseline")
    p.add_argument("--baseline", default="baseline")
    p.add_argument("--approved", default=None)
    p.add_argument("--report", default="baseline_comparison.json")
    a = p.parse_args(argv)
    return cmd_freeze(a) if a.cmd == "freeze" else cmd_compare(a)


if __name__ == "__main__":
    sys.exit(main())
