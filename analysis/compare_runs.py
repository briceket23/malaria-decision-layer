#!/usr/bin/env python3
r"""compare_runs.py --- are two result directories the same results?

    python compare_runs.py <results_A> <results_B> [--strict]

Used to prove that a faster engine build reproduces an earlier one exactly.
Every CSV must be byte-identical. JSON files are compared value by value after
removing only fields that describe the RUN rather than the RESULT: wall-clock
timestamps, elapsed seconds, the engine's build fingerprint and version, and
absolute paths. Figures are compared as files only with --strict (PNG/PDF
writers embed creation dates). Exit 0 when identical, 1 otherwise, and every
difference is listed by file and key.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

#: keys whose value describes the run, not the result. WHOLE key names only:
#: a substring match once dropped `candidate_correct` (it contains "date") and
#: `direction` ("dir"), which are results.
VOLATILE_KEYS = {
    "generated_utc", "created_utc", "started_utc", "finished_utc", "utc",
    "timestamp", "time", "seconds", "elapsed", "duration", "build", "build_id",
    "version", "mag_version", "software", "software_versions", "python",
    "platform", "machine", "host", "hostname", "cwd", "path", "file", "dir",
    "cache_dir", "results_dir", "out", "archive", "command", "argv",
}
#: written by run_all.py's audit and report steps, not by the engine stages,
#: so a run of `run_experiment.py --stages analyse sensitivity` lacks them;
#: their absence on one side is not a difference in results
PIPELINE_ONLY = {"RESULTS.md", "audit_report.json", "findings.csv",
                 "force_reason.json", "manuscript_values.json"}
SKIP_FILES = {"run_state.json", "run_all.log", "stage_failures.json",
              "environment.json"}


def _scrub(x, key=""):
    if isinstance(x, dict):
        # a run-metadata key is dropped only when it holds a scalar; a key
        # such as "time" or "version" holding a structure is compared
        return {k: _scrub(v, k) for k, v in x.items()
                if not (str(k).lower() in VOLATILE_KEYS
                        and not isinstance(v, (dict, list)))}
    if isinstance(x, list):
        return [_scrub(v, key) for v in x]
    if isinstance(x, str):
        # embedded ABSOLUTE paths (at least two separators, so "22/54" is a
        # count, not a path) and build ids inside sentences
        x = re.sub(r"(?<![\w.])(?:/[\w.\-]+){2,}/?|[A-Za-z]:\\[^\s'\"]+",
                   "<path>", x)
        x = re.sub(r"\bbuild [0-9a-f]{10}\b", "build <id>", x)
        x = re.sub(r'"build": "[0-9a-f]{10}"', '"build": "<id>"', x)
        x = re.sub(r"\bmag 3\.\d+\.\d+\b", "mag <ver>", x)
    return x


def _diff(a, b, where=""):
    out = []
    if type(a) is not type(b):
        return [f"{where}: type {type(a).__name__} != {type(b).__name__}"]
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(f"{where}/{k}: only in {'B' if k not in a else 'A'}")
            else:
                out += _diff(a[k], b[k], f"{where}/{k}")
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append(f"{where}: length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            out += _diff(x, y, f"{where}[{i}]")
    elif a != b and not (a != a and b != b):          # NaN == NaN here
        out.append(f"{where}: {a!r} != {b!r}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a", type=Path)
    ap.add_argument("b", type=Path)
    ap.add_argument("--strict", action="store_true", help="also compare figures")
    a = ap.parse_args(argv)

    fa = {p.relative_to(a.a) for p in a.a.rglob("*") if p.is_file()}
    fb = {p.relative_to(a.b) for p in a.b.rglob("*") if p.is_file()}
    problems, n_same = [], 0
    for rel in sorted(fa | fb):
        if rel.name in SKIP_FILES:
            continue
        if (rel not in fa or rel not in fb) and rel.name in PIPELINE_ONLY:
            continue
        if rel not in fa or rel not in fb:
            problems.append(f"{rel}: only in {'B' if rel not in fa else 'A'}")
            continue
        pa, pb = a.a / rel, a.b / rel
        suf = rel.suffix.lower()
        if suf in (".png", ".pdf", ".svg") and not a.strict:
            continue
        if suf == ".json":
            ja = _scrub(json.loads(pa.read_text(encoding="utf-8")))
            jb = _scrub(json.loads(pb.read_text(encoding="utf-8")))
            d = _diff(ja, jb)
            problems += [f"{rel}{x}" for x in d[:20]]
            n_same += not d
        elif suf in (".tex", ".md", ".txt"):
            ta = _scrub(pa.read_text(encoding="utf-8"))
            tb = _scrub(pb.read_text(encoding="utf-8"))
            # generated-file headers carry the run's timestamp as comments
            ta = "\n".join(l for l in ta.splitlines() if not l.lstrip().startswith("%"))
            tb = "\n".join(l for l in tb.splitlines() if not l.lstrip().startswith("%"))
            if ta != tb:
                la, lb = ta.splitlines(), tb.splitlines()
                first = next((i for i, (x, y) in enumerate(zip(la, lb)) if x != y), min(len(la), len(lb)))
                problems.append(f"{rel}: differs at line {first + 1}: "
                                f"{(la[first] if first < len(la) else '<eof>')[:120]!r} vs "
                                f"{(lb[first] if first < len(lb) else '<eof>')[:120]!r}")
            else:
                n_same += 1
        else:
            if hashlib.sha256(pa.read_bytes()).digest() != hashlib.sha256(pb.read_bytes()).digest():
                problems.append(f"{rel}: bytes differ")
            else:
                n_same += 1
    print(f"compared {len(fa | fb)} files: {n_same} identical, {len(problems)} differences")
    for p in problems[:200]:
        print("  " + p)
    if not problems and not any((d / "results.json").is_file() for d in (a.a, a.b)):
        print("  nothing to compare: neither directory holds results.json")
        return 1
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
