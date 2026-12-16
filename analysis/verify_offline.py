#!/usr/bin/env python3
r"""verify_offline.py --- does a complete run actually fill the manuscript?

    python verify_offline.py --manuscript main.tex

The manuscript is written so that every number is a macro and an unresolved
macro renders red. That raises a question this script exists to answer with
evidence rather than assertion:

    when the analysis finally runs, does EVERY red box go black,
    and does EVERY figure appear?

It answers it by running the real pipeline --- mag's own `all`, the same
`run_experiment.py` stages, the same `make_archive_macros.py` and
`missing_results.py` --- against a SYNTHETIC cohort and a SYNTHETIC detection
cache, and then reporting which of the manuscript's macros resolved and which
figures were written.

WHAT THIS PROVES, AND WHAT IT DOES NOT

It proves the PLUMBING: that every macro the manuscript calls has a producer
that fires, that the producer is reached by the stages `run_all.py` runs, and
that the figures the manuscript includes are written under the names it
includes them by. A macro still red at the end is a real gap --- an analysis
that does not run, a name that does not match --- and it is named here rather
than discovered in a PDF after an hour of GPU time.

It proves NOTHING about the numbers. The cache is invented. Every value it
produces is meaningless and the script says so on every artefact it writes.
The real run replaces all of them.

    NOTHING IN THIS SCRIPT MAY BE QUOTED. It exists to test the pipeline,
    not to estimate anything.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import exp_schema as S                                        # noqa: E402
from exp_schema import EDA, VERIFY                            # noqa: E402

EXIT_OK, EXIT_GAP, EXIT_PRECONDITION = 0, 1, 2

WARNING = ("SYNTHETIC - NOT DATA. Produced by verify_offline.py to test that "
           "the pipeline fills the manuscript. Every number is invented and "
           "none may be quoted.")

#: The real cohort's composition, so the synthetic run exercises the same
#: shapes: the rank deficiency, the thin species, the prevalence. Counts only;
#: no measurement from the archive is reproduced here.
COHORT = [
    ("Montpellier", "uninfected", 54), ("Montpellier", "P_falciparum", 11),
    ("Toulouse", "P_falciparum", 5), ("Toulouse", "P_ovale", 5),
    ("Toulouse", "P_malariae", 5), ("Toulouse", "P_vivax", 5),
    ("Toulouse", "Babesia_divergens", 1), ("Toulouse", "T_brucei", 1),
    ("Lille", "P_falciparum", 9), ("Lille", "P_ovale", 1),
    ("Lille", "P_malariae", 1), ("Lille", "P_vivax", 2),
    ("Lille", "Babesia_divergens", 1), ("Lille", "T_brucei", 1),
    ("Nantes", "P_falciparum", 1),
    ("Rouen", "P_falciparum", 12), ("Rouen", "P_ovale", 12),
    ("Rouen", "P_malariae", 11), ("Rouen", "P_vivax", 10),
    ("Saint-Louis", "P_falciparum", 5), ("Saint-Louis", "P_ovale", 5),
    ("Saint-Louis", "P_malariae", 5), ("Saint-Louis", "P_vivax", 5),
    ("Saint-Louis", "Babesia_divergens", 1), ("Saint-Louis", "T_brucei", 1),
]

#: Per-checkpoint behaviour, chosen to reproduce the three shapes the real
#: verification found: a fixed decoder budget, a saturating detector, and a
#: variable-count one. The numbers are made up; the SHAPES are what matter,
#: because they are what the analysis branches on.
CHECKPOINTS = {
    "rtdetr":  dict(per_field=30, fixed=True,  score_lo=0.02, score_hi=0.98,
                    hit=0.62, fp=0.28),
    "yolov5x": dict(per_field=44, fixed=False, score_lo=0.30, score_hi=0.99,
                    hit=0.80, fp=0.42),
    "yolov8x": dict(per_field=36, fixed=False, score_lo=0.25, score_hi=0.99,
                    hit=0.74, fp=0.31),
}

BLOOD = ("RBC", "WBC", "platelet")


# --------------------------------------------------------------------------- #
# the synthetic cohort and cache
# --------------------------------------------------------------------------- #

def build_patients(out: Path, rng) -> "object":
    import pandas as pd

    rows, i = [], 0
    for centre, truth, n in COHORT:
        for _ in range(n):
            rows.append({"patient_id": f"P{i:04d}", "centre": centre,
                         "truth": truth,
                         "n_images": int(rng.randint(18, 34))})
            i += 1
    df = pd.DataFrame(rows)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


def synth_cache(cache: Path, patients, rng, max_det: int,
                spec: dict, log=print) -> None:
    """A detection table per checkpoint, written through mag's own `save`.

    Through `mag.cache.save`, not by hand: it validates the geometry, hashes
    what is on disk, and writes the manifest the downstream provenance check
    reads. A cache assembled any other way would be refused --- correctly ---
    and would test nothing.
    """
    import numpy as np
    import pandas as pd
    from mag import cache as mcache

    cache.mkdir(parents=True, exist_ok=True)
    (cache / "SYNTHETIC.txt").write_text(WARNING + "\n", encoding="utf-8")

    for ck, cfg in spec.items():
        shard_dir = cache / "_shards" / ck
        shard_dir.mkdir(parents=True, exist_ok=True)
        frames = []
        for p in patients.itertuples(index=False):
            infected = p.truth != "uninfected"
            rows = []
            for f in range(int(p.n_images)):
                img = f"{p.patient_id}_f{f:03d}"
                n = (cfg["per_field"] if cfg["fixed"] else
                     int(rng.gauss(cfg["per_field"], cfg["per_field"] / 4)))
                n = max(6, min(n, max_det))
                # blood components, which the density rule divides by
                for _ in range(n):
                    rows.append(_box(img, p.patient_id, ck,
                                     rng.choice(BLOOD),
                                     rng.uniform(0.05, cfg["score_hi"]), rng))
                # a true parasite, most fields, for an infected patient
                if infected and rng.random() < cfg["hit"]:
                    for _ in range(1 + int(rng.random() * 3)):
                        rows.append(_box(img, p.patient_id, ck, p.truth,
                                         rng.uniform(0.45, cfg["score_hi"]),
                                         rng))
                # low-scoring parasite false positives on everyone: this is
                # what makes a summed-confidence rule call a clean patient
                # positive while a counting rule at tau=0.50 does not, which
                # is the contrast the confirmatory comparison is about
                if rng.random() < cfg["fp"]:
                    other = rng.choice([c for c in S.PARASITE_CLASSES
                                        if c != p.truth])
                    rows.append(_box(img, p.patient_id, ck, other,
                                     rng.uniform(cfg["score_lo"], 0.48), rng))
            part = pd.DataFrame(rows, columns=list(_COLS))
            part.to_parquet(shard_dir / f"{p.patient_id}.parquet", index=False)
            (shard_dir / f"{p.patient_id}.json").write_text(
                json.dumps({"synthetic": True}), encoding="utf-8")
            frames.append(part)

        df = pd.concat(frames, ignore_index=True)
        sha = ("%064x" % (abs(hash(ck)) % (16 ** 60)))
        (cache / f"checkpoint_meta_{ck}.json").write_text(json.dumps(
            {"file": str(cache / f"SYNTHETIC_{ck}.pt"), "sha256": sha,
             "imgsz": 640, "format": "synthetic", "SYNTHETIC": True},
            indent=1), encoding="utf-8")
        man = mcache.save(df, cache, ck, checkpoint_sha=sha, conf_floor=0.001,
                          imgsz=640, nms="none", iou=None, seed=0)
        log(f"    {ck:<9} {man.n_detections:>9,} detections over "
            f"{man.n_images:,} fields, {len(frames)} shards")


_COLS = ("patient_id", "image_id", "checkpoint", "cls",
         "score", "x", "y", "w", "h")


def _box(img, pid, ck, cls, score, rng) -> dict:
    return {"patient_id": pid, "image_id": img, "checkpoint": ck,
            "cls": cls, "score": float(min(max(score, 0.001), 0.999)),
            "x": rng.uniform(40, 600), "y": rng.uniform(40, 440),
            "w": rng.uniform(8, 40), "h": rng.uniform(8, 40)}


# --------------------------------------------------------------------------- #
# the two JSON layers, when the real ones are not to hand
# --------------------------------------------------------------------------- #

def synth_eda(path: Path) -> None:
    """An eda.json with the archive's SHAPE, built through the schema.

    Through the schema, so it cannot encode a key the real producer does not
    write --- the failure that twice put a red macro in a build.
    """
    d: dict = {}
    EDA.ARCHIVE.put(d, "SYNTHETIC")
    EDA.MAG_VERSION.put(d, "synthetic")
    EDA.GENERATED.put(d, "1970-01-01T00:00:00+00:00")
    EDA.SETS.put(d, ["train", "validation", "test"])
    EDA.MANIFEST_ROWS.put(d, 29228)
    EDA.MANIFEST_COLUMNS.put(d, ["set_name", "origin", "species",
                                 "smear_name", "image_name", "image_path"])
    for st, (sm, im) in (("train", (403, 20830)), ("validation", (72, 3890)),
                         ("test", (170, 4508))):
        EDA.PART_SMEARS.put(d, sm, name=st)
        EDA.PART_IMAGES.put(d, im, name=st)
    EDA.PART_PROBLEMS.put(d, [])

    table: dict = {}
    for centre, truth, n in COHORT:
        table.setdefault(centre, {})[truth] = n
    for centre, row in table.items():
        row["Total"] = sum(row.values())
    total: dict = {}
    for row in table.values():
        for k, v in row.items():
            total[k] = total.get(k, 0) + v
    table["Total"] = total
    EDA.COHORT_TABLE.put(d, table)

    EDA.IDENT_N_PATIENTS.put(d, 170)
    EDA.IDENT_N_INFECTED.put(d, 116)
    EDA.IDENT_N_UNINFECTED.put(d, 54)
    EDA.IDENT_PREVALENCE.put(d, 0.6824)
    EDA.IDENT_CENTRES.put(d, ["Montpellier"])
    EDA.IDENT_SEPARABLE.put(d, False)

    EDA.LAB_SET.put(d, "test")
    EDA.LAB_BOXES.put(d, 359259)
    EDA.LAB_FIELDS.put(d, 4502)
    EDA.LAB_PER_FIELD.put(d, 79.8)
    EDA.LAB_PER_CLASS.put(d, {"RBC": 343287, "platelet": 10384,
                              "P_falciparum": 2965, "P_vivax": 706,
                              "P_ovale": 696, "P_malariae": 514, "WBC": 418,
                              "Babesia_divergens": 221, "T_brucei": 68})
    EDA.GEO_PAR_RADIUS.put(d, 0.2481)
    EDA.GEO_OTH_RADIUS.put(d, 0.4273)
    EDA.GEO_PAR_MARGIN.put(d, 0.1056)
    EDA.GEO_OTH_MARGIN.put(d, 0.3028)
    EDA.GEO_NEARER.put(d, True)
    EDA.GEO_PRED_PAR.put(d, 0.8944)
    EDA.GEO_PRED_OTH.put(d, 0.6972)
    EDA.LOAD_ENRICHMENT.put(d, 0.9673)
    EDA.LOAD_MEDIAN.put(d, 26.0)
    EDA.LOAD_MIN.put(d, 2.0)
    EDA.LOAD_MAX.put(d, 495.0)
    EDA.LOAD_COVERAGE.put(d, 116)
    EDA.LOAD_TOTAL.put(d, 116)
    EDA.TF_PARASITE_KEPT.put(d, 0.8718)
    EDA.TF_OTHER_KEPT.put(d, 0.7646)
    EDA.TF_ALL_KEPT.put(d, 0.7661)
    EDA.TF_VERDICT.put(d, "synthetic; 75% of boxes kept")
    EDA.TF_BY_CLASS.put(d, {"Babesia_divergens":
                            {"base": 221, "zoom": 250, "kept": 1.1312}})
    EDA.TF_RISING.put(d, {"Babesia_divergens":
                          {"base": 221, "zoom": 250, "kept": 1.1312}})
    EDA.IMG_SAMPLED.put(d, 400)
    EDA.IMG_SIZES.put(d, {"3840x2160": 231, "2560x1920": 152,
                          "1920x1440": 17})
    EDA.IMG_RATIOS.put(d, {"1.778": 231, "1.333": 169})
    EDA.FIGURES.put(d, [])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d, indent=1), encoding="utf-8")


def synth_verify(path: Path, max_det: int) -> None:
    d: dict = {}
    VERIFY.ARCHIVE.put(d, "SYNTHETIC")
    VERIFY.MAG_VERSION.put(d, "synthetic")
    VERIFY.GENERATED.put(d, "1970-01-01T00:00:00+00:00")
    VERIFY.DEVICE.put(d, "0")
    VERIFY.VERDICT.put(d, "synthetic")
    VERIFY.MAG_MAX_DET.put(d, 3000)
    VERIFY.GPU.put(d, {"name": "SYNTHETIC", "cuda": True})
    for ck, cfg in CHECKPOINTS.items():
        VERIFY.CK_SHA.put(d, "%064x" % abs(hash(ck)), name=ck)
        VERIFY.CK_BYTES.put(d, 1, name=ck)
        VERIFY.CK_NCLASSES.put(d, 9, name=ck)
        VERIFY.CK_PATH.put(d, f"SYNTHETIC/{ck}.pt", name=ck)
        VERIFY.CK_FORMAT.put(d, "synthetic", name=ck)
        VERIFY.CK_PROBLEMS.put(d, [], name=ck)
        VERIFY.SMOKE_N_IMAGES.put(d, 20, name=ck)
        VERIFY.SMOKE_LOADER.put(d, "synthetic", name=ck)
        VERIFY.SMOKE_DETECTIONS.put(d, 20 * cfg["per_field"], name=ck)
        VERIFY.SMOKE_PER_FIELD_MEAN.put(d, float(cfg["per_field"]), name=ck)
        VERIFY.SMOKE_PER_FIELD_MIN.put(d, cfg["per_field"], name=ck)
        VERIFY.SMOKE_PER_FIELD_MAX.put(d, cfg["per_field"], name=ck)
        VERIFY.SMOKE_FIELDS_WITH_ANY.put(d, 20, name=ck)
        VERIFY.SMOKE_SCORE_MEDIAN.put(d, 0.5, name=ck)
        VERIFY.SMOKE_SCORE_MAX.put(d, cfg["score_hi"], name=ck)
        VERIFY.SMOKE_SECONDS_PER_FIELD.put(d, 0.1, name=ck)
        VERIFY.SMOKE_BAD_GEOM.put(d, 0, name=ck)
        VERIFY.SMOKE_BAD_GEOM_SHARE.put(d, 0.0, name=ck)
        VERIFY.SMOKE_MIN_W.put(d, 0.004, name=ck)
        VERIFY.SMOKE_MIN_H.put(d, 0.004, name=ck)
        VERIFY.SMOKE_PROBLEMS.put(d, [], name=ck)
        VERIFY.SMOKE_NOTES.put(d, [], name=ck)
        VERIFY.OP_CONF.put(d, 0.001, name=ck)
        VERIFY.OP_IOU.put(d, 1.0, name=ck)
        VERIFY.OP_AGNOSTIC.put(d, False, name=ck)
        VERIFY.OP_MAX_DET.put(d, 3000, name=ck)
        cap = 5 if ck == "yolov5x" else 0
        VERIFY.SMOKE_FIELDS_AT_CAP.put(d, cap, name=ck)
        VERIFY.SMOKE_CAP_SHARE.put(d, cap / 20.0, name=ck)
        if cap:
            VERIFY.SMOKE_CENSORING.put(d, 0.002, name=ck)
            VERIFY.PROBE_MAX_DET.put(d, 30000, name=ck)
            VERIFY.PROBE_N_FIELDS.put(d, cap, name=ck)
            VERIFY.PROBE_TRUE_MEAN.put(d, 3113.0, name=ck)
            VERIFY.PROBE_TRUE_MAX.put(d, 3290, name=ck)
            VERIFY.PROBE_DISCARDED.put(d, 565, name=ck)
            VERIFY.PROBE_DISCARDED_SHARE.put(d, 0.036, name=ck)
            VERIFY.PROBE_BY_CLASS.put(d, {"RBC": 555, "platelet": 7,
                                          "P_vivax": 2, "WBC": 1}, name=ck)
            VERIFY.PROBE_KEPT_PAR.put(d, 113, name=ck)
            VERIFY.PROBE_KEPT_RBC.put(d, 14576, name=ck)
            VERIFY.PROBE_LOST_PAR.put(d, 2, name=ck)
            VERIFY.PROBE_LOST_RBC.put(d, 555, name=ck)
            VERIFY.PROBE_DENSITY_CAPPED.put(d, 0.007752, name=ck)
            VERIFY.PROBE_DENSITY_TRUE.put(d, 0.0076, name=ck)
            VERIFY.PROBE_DENSITY_BIAS.put(d, 0.02, name=ck)
            VERIFY.PROBE_MATERIAL.put(d, True, name=ck)
            VERIFY.PROBE_SUGGESTED.put(d, max_det, name=ck)
            VERIFY.PROBE_STILL_CAPPED.put(d, 0, name=ck)
    VERIFY.AGREE_PER_FIELD.put(d, {k: float(v["per_field"])
                                   for k, v in CHECKPOINTS.items()})
    VERIFY.AGREE_RATIO.put(d, 1.5)
    VERIFY.AGREE_EXCLUDED.put(d, [])
    VERIFY.AGREE_FIXED.put(d, ["rtdetr"])
    VERIFY.PROJ_FIELDS.put(d, 4508)
    VERIFY.PROJ_TOTAL_MIN.put(d, 25.7)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(d, indent=1), encoding="utf-8")


# --------------------------------------------------------------------------- #

def run(cmd, cwd=None, log=print) -> int:
    log("    $ " + " ".join(str(c) for c in cmd[1:]))
    r = subprocess.run([str(c) for c in cmd], cwd=cwd and str(cwd),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       text=True, encoding="utf-8", errors="replace")
    if r.returncode not in (0, 1):
        for line in (r.stdout or "").strip().splitlines()[-25:]:
            log("      " + line)
    return r.returncode


FIGURES = ("box_census", "factorial", "apportionment", "calibration")


def main(argv=None) -> int:
    import random

    p = argparse.ArgumentParser(prog="verify_offline.py",
                                description=__doc__.split("\n\n")[0])
    p.add_argument("--manuscript", default=str(HERE / "main.tex"))
    p.add_argument("--work", default=None,
                   help="where to build (default: a temporary directory)")
    p.add_argument("--keep", action="store_true",
                   help="keep the working directory and say where it is")
    p.add_argument("--eda", default=None,
                   help="a real eda/ folder to use instead of a synthetic one")
    p.add_argument("--verify", default=None,
                   help="a real verify/ folder to use instead of a synthetic")
    p.add_argument("--max-det", dest="max_det", type=int, default=6580)
    p.add_argument("--low-cap", dest="low_cap", type=int, default=3000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--depth", default="full", choices=("core", "full"))
    a = p.parse_args(argv)

    man = Path(a.manuscript)
    if not man.is_file():
        print(f"no manuscript at {man}", file=sys.stderr)
        return EXIT_PRECONDITION

    tmp = Path(a.work) if a.work else Path(tempfile.mkdtemp(prefix="verify-"))
    tmp.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)
    t0 = time.time()

    print("=" * 74)
    print(" verify_offline.py --- does a complete run fill the manuscript?")
    print("=" * 74)
    print("  " + WARNING)
    print(f"  working in {tmp}")

    # --- the two JSON layers ------------------------------------------------ #
    eda_dir, ver_dir = tmp / "eda", tmp / "verify"
    if a.eda and (Path(a.eda) / "eda.json").is_file():
        shutil.copytree(a.eda, eda_dir, dirs_exist_ok=True)
        print(f"\n  eda      real, from {a.eda}")
    else:
        synth_eda(eda_dir / "eda.json")
        print("\n  eda      synthetic (schema-built)")
    if a.verify and (Path(a.verify) / "verify.json").is_file():
        shutil.copytree(a.verify, ver_dir, dirs_exist_ok=True)
        print(f"  verify   real, from {a.verify}")
    else:
        synth_verify(ver_dir / "verify.json", a.max_det)
        print("  verify   synthetic (schema-built)")

    # --- cohort and caches -------------------------------------------------- #
    print("\n  cohort and detection caches")
    patients = build_patients(tmp / "data" / "patients.csv", rng)
    print(f"    {len(patients)} patients, "
          f"{int(patients['n_images'].sum()):,} fields")
    synth_cache(tmp / "data" / "test", patients, rng, a.max_det, CHECKPOINTS)

    # arm B: the same cohort with the saturating checkpoint truncated, which
    # is what the cap sensitivity arm compares against. Built here so the
    # arm can run without weights, exactly as --reuse-sensitivity intends.
    # `run_experiment.stage_sensitivity` looks for the arm B cache at
    # <out>/<set>_cap<low>, beside arm A rather than in a parallel tree. Built
    # here under that exact name so `--reuse-sensitivity` finds it: the point
    # of this script is to exercise the path the real run takes, and a cache
    # in the wrong place tests the fallback instead.
    alt = tmp / "data" / f"test_cap{a.low_cap}"
    print(f"\n  arm B cache at cap {a.low_cap:,}  ({alt})")
    low = {k: dict(v) for k, v in CHECKPOINTS.items()}
    low["yolov5x"]["per_field"] = int(low["yolov5x"]["per_field"] * 0.82)
    low["yolov5x"]["hit"] = low["yolov5x"]["hit"] * 0.93
    synth_cache(alt, patients, random.Random(a.seed), a.low_cap, low)

    # --- the pipeline, exactly as run_all runs it --------------------------- #
    print("\n  the pipeline")
    rc = run([sys.executable, HERE / "run_experiment.py",
              "--stages", "analyse", "sensitivity", "audit", "manuscript",
              "--out", tmp / "data", "--results", tmp / "results",
              "--eda", eda_dir, "--verify", ver_dir,
              "--max-det", a.max_det, "--depth", a.depth,
              "--seed", a.seed, "--force-reconstruction",
              "--reuse-sensitivity",
              "--manuscript", man])
    print(f"    run_experiment.py rc={rc}")

    # --- the manuscript layer ----------------------------------------------- #
    print("\n  the manuscript layer")
    run([sys.executable, HERE / "make_archive_macros.py",
         "--eda", eda_dir, "--verify", ver_dir, "--out", tmp / "archive.tex"])
    run([sys.executable, HERE / "missing_results.py",
         "--manuscript", man,
         "--macros", tmp / "archive.tex", tmp / "results" / "results.tex",
         "--known", HERE / "results_keys.txt",
         "--md", tmp / "MISSING_RESULTS.md",
         "--tex", tmp / "outstanding.tex"])

    return report(man, tmp, a, t0)


def report(man: Path, tmp: Path, a, t0) -> int:
    import re

    body = re.sub(r"(?<!\\)%.*", "", man.read_text(encoding="utf-8"))
    called = sorted(set(re.findall(r"\\R\{([A-Za-z0-9]+)\}", body)))
    defined: dict = {}
    for f in (tmp / "archive.tex", tmp / "results" / "results.tex"):
        if f.is_file():
            for m in re.finditer(r"\\defresult\{([^}]*)\}\{(.*)\}",
                                 f.read_text(encoding="utf-8")):
                defined[m.group(1)] = (m.group(2), f.name)

    red = [k for k in called if k not in defined]
    empty = [k for k in called if k in defined
             and not defined[k][0].strip()]
    figs = {f: (tmp / "results" / "figures" / (f + ".png")).is_file()
            or (tmp / "results" / "figures" / (f + ".pdf")).is_file()
            for f in FIGURES}

    print("\n" + "=" * 74)
    print(" VERDICT")
    print("=" * 74)
    print(f"  macros the manuscript calls        {len(called)}")
    print(f"  resolved by a complete run         {len(called) - len(red)}")
    print(f"  STILL RED after a complete run     {len(red)}")
    if empty:
        print(f"  defined but empty                  {len(empty)}: "
              + ", ".join(empty[:8]))
    src = {}
    for k in called:
        if k in defined:
            src[defined[k][1]] = src.get(defined[k][1], 0) + 1
    for f, n in sorted(src.items()):
        print(f"    from {f:<14} {n}")

    print("\n  figures the manuscript includes")
    for f, ok in figs.items():
        print(f"    {'written' if ok else 'MISSING':<8} {f}")

    if red:
        print("\n  THE GAP --- these would still render red in a real build:")
        for k in red:
            print(f"    {k}")
        print("\n  Each is a producer that did not fire. Fix before the run,")
        print("  not after: a red macro found in a PDF has already cost the")
        print("  GPU time that produced the PDF.")
    else:
        print("\n  Every macro the manuscript calls was produced.")
    if not all(figs.values()):
        print("\n  At least one figure was not written under the name the")
        print("  manuscript includes it by.")

    print(f"\n  {time.time() - t0:.0f}s")
    if a.keep or a.work:
        print(f"  working directory kept: {tmp}")
        print(f"    {tmp / 'results' / 'results.tex'}")
        print(f"    {tmp / 'MISSING_RESULTS.md'}")
    else:
        shutil.rmtree(tmp, ignore_errors=True)
    print("\n  " + WARNING)
    return EXIT_OK if (not red and all(figs.values())) else EXIT_GAP


if __name__ == "__main__":
    raise SystemExit(main())
