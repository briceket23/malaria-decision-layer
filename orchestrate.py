#!/usr/bin/env python3
r"""orchestrate.py --- every stage of this project, one entry point.

    python orchestrate.py check                          what can run here?
    python orchestrate.py run       --root <archive> ... the full experiment
    python orchestrate.py revision  [...]                the revision-layer quantities
    python orchestrate.py freeze    [...]                freeze the completed results
    python orchestrate.py compare   [...]                current build vs frozen baseline
    python orchestrate.py register  [...]                which macros resolve, which are owed
    python orchestrate.py manuscript                     compile main_sn.pdf + additional_file_1.pdf
    python orchestrate.py test                           the offline test suites
    python orchestrate.py full      --root <archive> ... run -> revision -> compare -> register -> manuscript
    python orchestrate.py reviewer                       revision tables from stored calls (no GPU)
    python orchestrate.py zoom      --root <archive> ... detect + analyse the test-zoom images
    python orchestrate.py equivalence --out <data>  ... mag 3.0.0 vs 3.0.1 on your cache, every output compared
    python orchestrate.py scores    --data <data>      continuous patient scores + exploratory AUROC (no GPU)
    python orchestrate.py caparm    --data <data>      row-by-row diff of the two detection-cap arms (no GPU)

Every subcommand is a thin wrapper: it changes into the right directory, sets
PYTHONPATH so a mag package dropped into vendor/ is importable, and invokes
the existing script with your remaining arguments forwarded VERBATIM. No
analysis logic lives in this file, so orchestration can never change a
result.

ABOUT mag 3.0.0

The analysis engine `mag` (3.0.0, build 8d3140ff57) implements every
decision rule, gate and statistical procedure. It is bundled in this
repository as the full distribution  vendor/mag3.0.1/  (package in src/mag,
tests in tests/); this orchestrator prepends vendor/mag3.0.1/src to
PYTHONPATH for every stage, so no installation is needed.

3.0.1 is 3.0.0 made faster and nothing else: every result it writes is
identical to 3.0.0's on the same cache (see vendor/mag3.0.1/CHANGES.md and
`python orchestrate.py equivalence`). 3.0.0 itself is kept, unmodified, in
vendor/mag3.0.0-reference/ for that comparison.

`python orchestrate.py check` tells you which of the two it found, where,
and whether the version matches what the completed run recorded.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANALYSIS = HERE / "analysis"
MANUSCRIPT = HERE / "manuscript"
VENDOR = HERE / "vendor"
MAG_SRC = VENDOR / "mag3.0.1" / "src"   # the bundled engine distribution
#: the engine exactly as it produced the reported results, kept for `equivalence`
MAG_REF_SRC = VENDOR / "mag3.0.0-reference" / "src"
BASELINE = HERE / "baseline"

EXPECTED_MAG = ("3.", "74e42cdb83")  # (major version prefix, build id) of 3.0.1
#: 3.0.0, which produced the reported results; 3.0.1 reproduces it exactly
REPORTED_MAG_BUILD = "8d3140ff57"


def env_with_vendor() -> dict:
    env = dict(os.environ)
    parts = [str(MAG_SRC), str(VENDOR), str(ANALYSIS)]
    if env.get("PYTHONPATH"):
        parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def run(script: str, args, cwd: Path = ANALYSIS) -> int:
    cmd = [sys.executable, str(ANALYSIS / script), *args]
    print(f"$ {' '.join(cmd)}   (cwd: {cwd})")
    return subprocess.call(cmd, cwd=str(cwd), env=env_with_vendor())


# --------------------------------------------------------------------------- #

def cmd_check(_args) -> int:
    ok = True
    print(f"python      {sys.version.split()[0]}"
          + ("  (>=3.9 required)" if sys.version_info < (3, 9) else ""))
    if sys.version_info < (3, 9):
        ok = False

    for mod, why in (("pandas", "tables, baseline, revision layer"),
                     ("numpy", "detector output handling")):
        try:
            m = __import__(mod)
            print(f"{mod:<11} {getattr(m, '__version__', '?')}")
        except ImportError:
            print(f"{mod:<11} MISSING  ({why})")
            ok = False

    # ---- mag: the analysis engine (bundled at vendor/mag3.0.1/)
    sys.path.insert(0, str(VENDOR))
    sys.path.insert(0, str(MAG_SRC))
    try:
        import mag  # type: ignore
        ver = getattr(mag, "__version__", "?")
        build = getattr(mag, "__build__", getattr(mag, "BUILD", "?"))
        if build == "?" and callable(getattr(mag, "build_id", None)):
            build = mag.build_id()  # mag 3.0.0 exposes its fingerprint this way
        where = getattr(mag, "__file__", "?")
        print(f"mag         {ver} (build {build})")
        print(f"            loaded from {where}")
        if not str(ver).startswith(EXPECTED_MAG[0]):
            print(f"            ! the completed run used mag "
                  f"{EXPECTED_MAG[0]}x build {EXPECTED_MAG[1]}; a different "
                  f"major version is a methodological change --- declare it "
                  f"in baseline/approved_changes.json before trusting any "
                  f"new build")
        elif str(build) not in ("?", EXPECTED_MAG[1]):
            print(f"            ! build differs from the completed run's "
                  f"{EXPECTED_MAG[1]}; run `compare` after any build and "
                  f"treat differences per the baseline policy")
    except ImportError:
        ok = False
        print("mag         NOT FOUND")
        print("            Expected at vendor/mag3.0.1/src/mag/ (see the")
        print("            header of this file).")
        print("            Install your mag 3.0.0, or copy the package into")
        print(f"            {VENDOR / 'mag'}  so that "
              f"{VENDOR / 'mag' / '__init__.py'} exists.")
        print("            Stages that only read completed artefacts still")
        print("            work without it: revision, freeze, compare,")
        print("            register, manuscript, test.")

    for tool, why in (("pdflatex", "manuscript build"),
                      ("bibtex", "manuscript bibliography")):
        p = shutil.which(tool)
        print(f"{tool:<11} {p or 'missing  (' + why + ' unavailable)'}")

    frozen = BASELINE / "frozen_results.json"
    print(f"baseline    {'present: ' + str(frozen) if frozen.is_file() else 'not yet frozen (run: python orchestrate.py freeze ...)'}")
    return 0 if ok else 2


def cmd_run(args) -> int:
    return run("run_all.py", args)


def cmd_revision(args) -> int:
    fwd = list(args)
    if fwd and fwd[0] in ("inspect", "spans", "nulls", "paired",
                          "calibration", "geometry", "families",
                          "registration", "cohort", "all"):
        sub, fwd = fwd[0], fwd[1:]
    else:
        sub = "all"
    # Point the auto-search at the repository's own folders (stages run
    # from analysis/, where results/ and data/ do not exist).
    for flag, rel in (("--results", "results"),
                      ("--results-source", "results_source"),
                      ("--data", "data")):
        if flag not in fwd and (HERE / rel).is_dir():
            fwd += [flag, str(HERE / rel)]
    return run("revision_analyses.py", [sub, *fwd])


def _baseline_defaults(args, need_out: bool) -> list:
    fwd = list(args)
    if need_out and "--out" not in fwd:
        fwd += ["--out", str(BASELINE)]
    if not need_out and "--baseline" not in fwd:
        fwd += ["--baseline", str(BASELINE)]
    if "--tex" not in fwd:
        fwd += ["--tex", str(MANUSCRIPT)]
    # Stages run from analysis/, so the auto-search for results/ and data/
    # would look in the wrong folder: point it at the repository's own copies.
    if "--results" not in fwd and (HERE / "results").is_dir():
        fwd += ["--results", str(HERE / "results")]
    if "--data" not in fwd and (HERE / "data").is_dir():
        fwd += ["--data", str(HERE / "data")]
    return fwd


def cmd_freeze(args) -> int:
    return run("baseline_tools.py", ["freeze",
                                     *_baseline_defaults(args, True)])


def cmd_compare(args) -> int:
    return run("baseline_tools.py", ["compare",
                                     *_baseline_defaults(args, False)])


def cmd_register(args) -> int:
    fwd = list(args)
    if "--manuscript" not in fwd:
        fwd += ["--manuscript", str(MANUSCRIPT / "main_sn.tex")]
    if "--macros" not in fwd:
        layers = [MANUSCRIPT / n for n in
                  ("archive.tex", "tables.tex", "results.tex",
                   "revision.tex", "ontology.tex", "confusion.tex",
                   "environment.tex", "overrides.tex",
                   "bmc_extra_macros.tex", "gee.tex", "localrun.tex",
                   "reviewer.tex", "revision_prose.tex",
                   "supp_generated.tex", "selection.tex", "manifests.tex")]
        fwd += ["--macros", *[str(p) for p in layers if p.is_file()]]
    if "--known" not in fwd:
        fwd += ["--known", str(ANALYSIS / "results_keys.txt")]
    if "--md" not in fwd:
        fwd += ["--md", str(MANUSCRIPT / "MISSING_RESULTS.md")]
    if "--tex" not in fwd:
        fwd += ["--tex", str(MANUSCRIPT / "outstanding.tex")]
    return run("missing_results.py", fwd)


def cmd_manuscript(args) -> int:
    if shutil.which("pdflatex") is None:
        print("pdflatex not found; install a TeX distribution "
              "(TeX Live / MiKTeX) to build the PDFs", file=sys.stderr)
        return 2
    preview = "--preview" in args
    snap = MANUSCRIPT / "results.snapshot.tex"
    target = MANUSCRIPT / "results.tex"
    made_copy = False
    if preview and snap.is_file() and not target.is_file():
        shutil.copyfile(snap, target)
        made_copy = True
        print("preview: using the v4.0 snapshot values for results.tex")
    try:
        for doc in ("main_sn", "additional_file_1"):
            for step in (["pdflatex", "-interaction=nonstopmode", doc],
                         ["bibtex", doc],
                         ["pdflatex", "-interaction=nonstopmode", doc],
                         ["pdflatex", "-interaction=nonstopmode", doc]):
                rc = subprocess.call(step, cwd=str(MANUSCRIPT),
                                     stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
                if step[0] == "pdflatex" and rc != 0:
                    print(f"{doc}: pdflatex failed; see "
                          f"{MANUSCRIPT / (doc + '.log')}", file=sys.stderr)
                    return rc
            print(f"built {MANUSCRIPT / (doc + '.pdf')}")
    finally:
        if made_copy:
            target.unlink(missing_ok=True)
            print("preview copy of results.tex removed, so a real build can "
                  "never be shadowed by the snapshot")
    return 0


def cmd_test(_args) -> int:
    worst = 0
    for t in ("test_revision_analyses.py", "test_gee_diagnostics.py",
              "test_baseline_tools.py", "test_source_ontology.py"):
        worst = max(worst, run(t, []))
    print("(test_experiment.py needs the mag engine and a prepared archive; "
          "run it yourself when both are present)")
    return worst


def cmd_full(args) -> int:
    """run -> revision -> compare (if a baseline exists, else freeze) ->
    register -> manuscript. Stops at the first failure."""
    rc = cmd_run(args)
    if rc:
        return rc
    rc = cmd_revision([])
    if rc not in (0, 2):        # 2 = some optional inputs refused
        return rc
    if (BASELINE / "frozen_results.json").is_file():
        rc = cmd_compare([])
        if rc:
            print("BUILD REFUSED: the current results differ from the frozen "
                  "baseline; see baseline_comparison.json", file=sys.stderr)
            return rc
    else:
        rc = cmd_freeze([])
        if rc:
            return rc
    rc = cmd_register([])
    if rc:
        return rc
    return cmd_manuscript(args if "--preview" in args else [])


def cmd_reviewer(args) -> int:
    """Patient-level tables for the revision (exact intervals, per-species,
    per-centre, confusion matrices, field-count bands, reconstruction against
    the source study's published table, sweep de-duplication), from the
    stored per-patient calls. Writes results_reviewer/; changes nothing else.
    A test-zoom run, when present, is scored beside the test-set runs."""
    fwd = list(args)
    if "--results" not in fwd:
        fwd += ["--results", str(HERE / "results")]
    if "--results-source" not in fwd and (HERE / "results_source").is_dir():
        fwd += ["--results-source", str(HERE / "results_source")]
    if "--patients" not in fwd:
        fwd += ["--patients", str(HERE / "data" / "patients.csv")]
    if "--out" not in fwd:
        fwd += ["--out", str(HERE / "results_reviewer")]
    if "--extra" not in fwd:
        extra = [f"{lab}={HERE / d}" for lab, d in
                 (("zoom_source", "results_zoom_source"),
                  ("zoom_matched", "results_zoom_matched"))
                 if (HERE / d / "predictions.csv").is_file()]
        if extra:
            fwd += ["--extra", *extra]
    rc = run("reviewer_tables.py", fwd)
    # GEE working-correlation diagnosis of the reported build (8d3140ff57)
    args_gee = ["--results", str(HERE / "results")]
    for flag, d in (("--results-source", "results_source"),
                    ("--results-cap", "results_cap3000")):
        if (HERE / d / "predictions.csv").is_file():
            args_gee += [flag, str(HERE / d)]
    args_gee += ["--patients", str(HERE / "data" / "patients.csv"),
                 "--out", str(HERE / "results_reviewer" / "gee")]
    return max(rc, run("gee_diagnostics.py", args_gee))


def cmd_zoom(args) -> int:
    """Detect and analyse the zoom-corrected test images (images/test-zoom),
    the set the source study evaluated on, under one condition.

        python orchestrate.py zoom --root <archive> [--condition source]

    Needs the archive, the weights and a GPU for detection (an existing
    data/test-zoom cache is reused). Writes results_zoom_<condition>/. The
    patients are the same 170 smears as the test set, so data/patients.csv is
    used unchanged."""
    fwd = list(args)
    cond = "source"
    if "--condition" in fwd:
        cond = fwd[fwd.index("--condition") + 1]
    else:
        fwd += ["--condition", cond]
    defaults = (("--sets", ["test-zoom"]), ("--set", ["test-zoom"]),
                ("--stages", ["detect", "analyse"]),
                ("--out", [str(HERE / "data")]),
                ("--results", [str(HERE / f"results_zoom_{cond}")]),
                ("--force-reconstruction", []))
    for flag, val in defaults:
        if flag not in fwd:
            fwd += [flag, *val]
    return run("run_experiment.py", fwd)


def _take(fwd: list, flag: str):
    """Remove `flag VALUE` from fwd and return VALUE (or None)."""
    if flag in fwd:
        i = fwd.index(flag)
        val = fwd[i + 1]
        del fwd[i:i + 2]
        return val
    return None


def cmd_scores(args) -> int:
    r"""Continuous patient scores and exploratory AUROC/DeLong from YOUR
    detection cache (no GPU).

        python orchestrate.py scores --data <folder holding test\ and patients.csv>

    Checks that the labels it recomputes equal the shipped predictions, so it
    stops if the cache is not the one the reported results came from."""
    fwd = list(args)
    data = _take(fwd, "--data")
    if not data:
        print("scores: pass --data <the data folder of your completed run>",
              file=sys.stderr)
        return 2
    data = Path(data)
    fwd = ["--cache", str(data / "test"), "--patients", str(data / "patients.csv"),
           "--out", str(HERE / "results_reviewer" / "scores"),
           "--predictions", f"matched={HERE / 'results' / 'predictions.csv'}",
           f"source={HERE / 'results_source' / 'predictions.csv'}", *fwd]
    return run("export_patient_scores.py", fwd)


def cmd_caparm(args) -> int:
    r"""Row-by-row comparison of the two detection-cap arms (no GPU).

        python orchestrate.py caparm --data <folder holding test\ and test_cap3000\>
    """
    fwd = list(args)
    data = _take(fwd, "--data")
    if not data:
        print("caparm: pass --data <the data folder of your completed run>",
              file=sys.stderr)
        return 2
    data = Path(data)
    fwd = ["--a", str(data / "test"), "--b", str(data / "test_cap3000"),
           "--pred-a", str(HERE / "results" / "predictions.csv"),
           "--pred-b", str(HERE / "results_cap3000" / "predictions.csv"),
           "--out", str(HERE / "results_reviewer" / "caparm"), *fwd]
    return run("cap_arm_diff.py", fwd)


def cmd_equivalence(args) -> int:
    """Run the analyse and sensitivity stages twice on YOUR detection cache --
    once with mag 3.0.0 (the reported build), once with 3.0.1 -- and compare
    every output. No GPU; needs the cache and patients.csv.

        python orchestrate.py equivalence --out <data dir holding test/ and
            test_cap3000/> [--condition matched] [other run_experiment args]

    Writes results_equivalence/{3.0.0,3.0.1}/ and exits 0 only if every CSV
    is byte-identical and every JSON value matches (run metadata excepted)."""
    fwd = list(args)
    if "--out" not in fwd:
        print("equivalence: pass --out <data dir with the detection caches>",
              file=sys.stderr)
        return 2
    base = HERE / "results_equivalence"
    rc_all = 0
    for tag, src in (("3.0.0", MAG_REF_SRC), ("3.0.1", MAG_SRC)):
        res = base / tag
        cmd = [sys.executable, str(ANALYSIS / "run_experiment.py"),
               "--stages", "analyse", "sensitivity", "--reuse-sensitivity",
               "--force-reconstruction", "--results", str(res), *fwd]
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join([str(src), str(ANALYSIS)])
        print(f"$ [mag {tag}] {' '.join(cmd)}")
        t0 = __import__("time").time()
        rc = subprocess.call(cmd, cwd=str(ANALYSIS), env=env)
        print(f"  mag {tag}: rc={rc}, {__import__('time').time() - t0:,.0f} s")
        rc_all = max(rc_all, rc)
    rc = 0 if (base / "3.0.0" / "results.json").is_file() else 1
    for sub in ("", "_cap3000"):
        a, b = Path(str(base / "3.0.0") + sub), Path(str(base / "3.0.1") + sub)
        if a.is_dir() or b.is_dir():
            rc = max(rc, subprocess.call([sys.executable,
                                          str(ANALYSIS / "compare_runs.py"),
                                          str(a), str(b)]))
    print("EQUIVALENT: 3.0.1 reproduces 3.0.0 on this cache" if rc == 0 and
          rc_all == 0 else "NOT SHOWN EQUIVALENT: see the differences above")
    return rc or rc_all


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        usage="python orchestrate.py {check,run,revision,freeze,compare,"
              "register,manuscript,test,full,reviewer,zoom,equivalence,scores,caparm} [args forwarded to the "
              "underlying script]")
    p.add_argument("cmd", choices=("check", "run", "revision", "freeze",
                                   "compare", "register", "manuscript",
                                   "test", "full", "reviewer", "zoom",
                                   "equivalence", "scores", "caparm"))
    args, rest = p.parse_known_args(argv)
    return {"check": cmd_check, "run": cmd_run, "revision": cmd_revision,
            "freeze": cmd_freeze, "compare": cmd_compare,
            "register": cmd_register, "manuscript": cmd_manuscript,
            "test": cmd_test, "full": cmd_full, "reviewer": cmd_reviewer,
            "zoom": cmd_zoom, "equivalence": cmd_equivalence,
            "scores": cmd_scores, "caparm": cmd_caparm}[args.cmd](rest)


if __name__ == "__main__":
    sys.exit(main())
