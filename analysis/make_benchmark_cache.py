#!/usr/bin/env python3
r"""make_benchmark_cache.py --- a synthetic cache for timing and equivalence.

    python make_benchmark_cache.py --out ../benchmark --scale 0.05
    python ../orchestrate.py equivalence --out ../benchmark/data

NOT DATA. Every box is invented and no number computed from this cache may be
quoted. It exists so that anyone can (1) time the analysis and (2) check that
two engine builds write identical outputs, without the archive or a GPU.

Shape: the released cohort's composition (170 patients, six centres, all 54
uninfected from Montpellier), 18-33 fields per patient, and per-field box
counts scaled from the real verification report (RT-DETR a fixed 300 queries,
YOLOv5x about 2,724, YOLOv8x about 1,142; --scale 1.0 is full size, which
needs several GB of memory). The second arm, test_cap3000/, copies RT-DETR and
YOLOv8x and truncates YOLOv5x per field, as the real cap arm does, so the two
arms differ. Placeholder shard files are written because the provenance check
requires evidence of a per-smear pass; they say SYNTHETIC on the folder.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--scale", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args(argv)

    sys.path.insert(0, str(HERE))
    from mag import cache as mcache
    import verify_offline as V                    # cohort composition only
    from exp_schema import PARASITE_CLASSES

    rng = np.random.default_rng(a.seed)
    data = a.out / "data"
    data.mkdir(parents=True, exist_ok=True)
    (a.out / "SYNTHETIC_NOT_DATA.txt").write_text(
        "Synthetic benchmark built by make_benchmark_cache.py. Not data; "
        "nothing computed from it may be quoted.\n", encoding="utf-8")

    rows, i = [], 0
    for centre, truth, n in V.COHORT:
        for _ in range(n):
            rows.append({"patient_id": f"P{i:04d}", "centre": centre,
                         "truth": truth, "n_images": int(rng.integers(18, 34))})
            i += 1
    pat = pd.DataFrame(rows)
    pat.to_csv(data / "patients.csv", index=False)

    spec = {"rtdetr": dict(n=300, fixed=True, hit=0.62, fp=0.9, lo=0.02, hi=0.98),
            "yolov5x": dict(n=2724, fixed=False, hit=0.80, fp=0.6, lo=0.001, hi=0.99),
            "yolov8x": dict(n=1142, fixed=False, hit=0.74, fp=0.5, lo=0.001, hi=0.99)}
    par, blood = list(PARASITE_CLASSES), ["RBC", "WBC", "platelet"]

    def save(df, cache, ck):
        sha = hashlib.sha256(ck.encode()).hexdigest()
        (cache / f"checkpoint_meta_{ck}.json").write_text(json.dumps(
            {"file": f"SYNTHETIC_{ck}.pt", "sha256": sha, "imgsz": 640,
             "format": "synthetic", "SYNTHETIC": True}, indent=1))
        m = mcache.save(df, cache, ck, checkpoint_sha=sha, conf_floor=0.001,
                        imgsz=640, nms="none", iou=None, seed=0)
        shards = cache / "_shards" / ck
        shards.mkdir(parents=True, exist_ok=True)
        for pid in pat["patient_id"]:
            pd.DataFrame({"synthetic_placeholder": [1]}).to_parquet(
                shards / f"{pid}.parquet", index=False)
        print(f"  {cache.name:<14} {ck:<8} {m.n_detections:>11,} boxes", flush=True)

    arm_a, arm_b = data / "test", data / "test_cap3000"
    for d in (arm_a, arm_b):
        d.mkdir(parents=True, exist_ok=True)
        (d / "SYNTHETIC.txt").write_text("SYNTHETIC BENCHMARK - NOT DATA\n")
    g = np.random.default_rng(a.seed)
    for ck, c in spec.items():
        parts = []
        for p in pat.itertuples(index=False):
            for f in range(int(p.n_images)):
                n = c["n"] if c["fixed"] else int(g.normal(c["n"], c["n"] / 4))
                n = max(6, min(int(n * a.scale), 6580))
                cls = g.choice(blood, size=n, p=[.95, .01, .04]).astype(object)
                sc = g.uniform(c["lo"], c["hi"], n)
                if p.truth != "uninfected" and g.random() < c["hit"]:
                    k = int(1 + g.integers(0, 4))
                    cls[:k] = p.truth
                    sc[:k] = g.uniform(0.45, c["hi"], k)
                if g.random() < c["fp"]:
                    cls[-1] = g.choice(par)
                    sc[-1] = g.uniform(0.02, 0.48)
                parts.append(pd.DataFrame({
                    "patient_id": p.patient_id, "image_id": f"{p.patient_id}_f{f:03d}",
                    "checkpoint": ck, "cls": cls, "score": np.clip(sc, 0.001, 0.999),
                    "x": g.uniform(40, 600, n), "y": g.uniform(40, 440, n),
                    "w": g.uniform(8, 40, n), "h": g.uniform(8, 40, n)}))
        df = pd.concat(parts, ignore_index=True)
        save(df, arm_a, ck)
        if ck == "yolov5x":            # the arm the cap binds: keep the top boxes
            cap = max(6, int(2200 * a.scale))
            df = (df.sort_values(["patient_id", "image_id", "score"],
                                 ascending=[True, True, False], kind="mergesort")
                    .groupby(["patient_id", "image_id"], sort=False).head(cap)
                    .sort_index())
        save(df, arm_b, ck)
    print(f"fields {int(pat.n_images.sum()):,}; run with --eda/--verify pointing "
          "at the repository's eda/ and verify/ folders")
    return 0


if __name__ == "__main__":
    sys.exit(main())
