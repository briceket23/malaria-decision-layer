#!/usr/bin/env python3
r"""cap_arm_diff.py --- what exactly differs between the two cap arms?

    python cap_arm_diff.py --a <data>\test --b <data>\test_cap3000 \
        --patients <data>\patients.csv --checkpoint yolov5x --out ..\results_reviewer\caparm

The manuscript says lowering the detection cap from 6,580 to 3,000 boxes per
field removed only boxes below a confidence of about 0.002 and "provably
changed nothing" in score-filtered rules. The shipped calls contradict that:
R5, which needs a box at >= 0.5, changed for one patient. This compares the
two caches row by row (no GPU) and answers:

  * are the arms identical for every checkpoint the cap does not bind?
  * for the capped checkpoint, are arm B's boxes a SUBSET of arm A's
    (pure truncation), or does arm B contain boxes arm A lacks
    (re-inference, nondeterminism, a different pass)?
  * what is the highest score among boxes present in only one arm, overall
    and per parasite class?
  * for patients whose call changed (from the two predictions.csv files, if
    given), which fields and classes differ.

Boxes are matched on (patient, image, class, score, x, y, w, h) exactly as
cached. Writes summary.json and changed_fields.csv.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

KEY = ["patient_id", "image_id", "cls", "score", "x", "y", "w", "h"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--a", required=True, type=Path, help="arm A cache (cap 6,580)")
    ap.add_argument("--b", required=True, type=Path, help="arm B cache (cap 3,000)")
    ap.add_argument("--patients", type=Path, default=None)
    ap.add_argument("--checkpoint", default="yolov5x")
    ap.add_argument("--pred-a", type=Path, default=None,
                    help="arm A predictions.csv (e.g. ..\\results\\predictions.csv)")
    ap.add_argument("--pred-b", type=Path, default=None,
                    help="arm B predictions.csv (e.g. ..\\results_cap3000\\predictions.csv)")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)

    from mag import cache as mcache
    from mag.schema import PARASITE_CLASSES

    a.out.mkdir(parents=True, exist_ok=True)
    summary = {"arm_a": str(a.a), "arm_b": str(a.b), "checkpoints": {}}

    names = sorted(set(mcache.available(a.a)) | set(mcache.available(a.b)))
    for ck in names:
        ma = json.loads((a.a / f"manifest_{ck}.json").read_text(encoding="utf-8"))
        mb = json.loads((a.b / f"manifest_{ck}.json").read_text(encoding="utf-8"))
        same = ma.get("content_sha256") == mb.get("content_sha256")
        summary["checkpoints"][ck] = {
            "identical_content": bool(same),
            "detections_a": ma.get("n_detections"), "detections_b": mb.get("n_detections"),
            "images_a": ma.get("n_images"), "images_b": mb.get("n_images")}
        print(f"  {ck:<8} identical={same}  boxes {ma.get('n_detections'):,} vs "
              f"{mb.get('n_detections'):,}  fields {ma.get('n_images')} vs {mb.get('n_images')}")

    ck = a.checkpoint
    da, _ = mcache.load(a.a, ck, verify=True)
    db, _ = mcache.load(a.b, ck, verify=True)
    ka = da[KEY].copy(); ka["_in"] = "a"
    kb = db[KEY].copy(); kb["_in"] = "b"
    m = ka.merge(kb, on=KEY, how="outer", indicator=True)
    only_a, only_b = m[m["_merge"] == "left_only"], m[m["_merge"] == "right_only"]
    par = set(PARASITE_CLASSES)

    def top(df):
        return {"n": int(len(df)),
                "max_score": float(df["score"].max()) if len(df) else None,
                "n_at_or_above_0_25": int((df["score"] >= 0.25).sum()),
                "n_at_or_above_0_5": int((df["score"] >= 0.5).sum()),
                "parasite_n": int(df["cls"].isin(par).sum()),
                "parasite_max_score": (float(df.loc[df["cls"].isin(par), "score"].max())
                                       if df["cls"].isin(par).any() else None)}

    det = {"only_in_a": top(only_a), "only_in_b": top(only_b),
           "b_is_subset_of_a": bool(len(only_b) == 0)}
    det["verdict"] = (
        "pure truncation: arm B's boxes are a subset of arm A's"
        if det["b_is_subset_of_a"] else
        "NOT pure truncation: arm B contains boxes absent from arm A, so the "
        "two arms come from different inference passes or nondeterministic "
        "output; the cap alone does not explain the differences")
    summary["capped_checkpoint"] = {"checkpoint": ck, **det}
    print(f"\n  {ck}: only in A {det['only_in_a']['n']:,} (max score "
          f"{det['only_in_a']['max_score']}), only in B {det['only_in_b']['n']:,} "
          f"(max score {det['only_in_b']['max_score']})")
    print(f"  {det['verdict']}")

    changed = []
    if a.pred_a and a.pred_b:
        pa = pd.read_csv(a.pred_a, dtype={"patient_id": str}).set_index("patient_id")
        pb = pd.read_csv(a.pred_b, dtype={"patient_id": str}).set_index("patient_id")
        cols = [c for c in pa.columns if c.startswith(f"{ck}:") and c in pb.columns]
        for col in cols:
            diff = pa.index[(pa[col] != pb.loc[pa.index, col]).to_numpy()]
            for pid in diff:
                changed.append({"rule": col.split(":", 1)[1], "patient_id": pid,
                                "call_a": pa.at[pid, col], "call_b": pb.at[pid, col]})
        summary["changed_calls"] = changed
        fields = []
        for pid in sorted({c["patient_id"] for c in changed}):
            sub = m[(m["patient_id"] == pid) & (m["_merge"] != "both")]
            for (img, cls), g in sub.groupby(["image_id", "cls"]):
                fields.append({"patient_id": pid, "image_id": img, "cls": cls,
                               "only_a": int((g["_merge"] == "left_only").sum()),
                               "only_b": int((g["_merge"] == "right_only").sum()),
                               "max_score": float(g["score"].max())})
        pd.DataFrame(fields).to_csv(a.out / "changed_fields.csv", index=False)
        print(f"  {len(changed)} changed calls on {ck}; field detail in changed_fields.csv")

    (a.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str),
                                        encoding="utf-8")
    print(f"wrote {a.out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
