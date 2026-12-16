# malaria experiment suite — v6.0

> Part of the unified `malaria_decision_layer/` release: prefer running
> every stage through `../orchestrate.py` (see `../README.md`). The `mag`
> engine is bundled at `../vendor/mag3.0.1/` (3.0.0, which produced the
> reported results, is kept at `../vendor/mag3.0.0-reference/`).

The analysis driver for *"The decision layer, not the detector checkpoint,
is what a released medical-AI model leaves unspecified"* (v5.0 manuscript,
companion repository `manuscript/`). v5.0 is the post-peer-review revision:
see `VERSION.txt` for the changelog keyed to panel concerns M1–M15 / m1–m20.

## Layout

| file | role |
|---|---|
| `run_all.py` | the whole experiment, one command (env → eda → verify → experiment → manuscript → bundle) |
| `run_experiment.py` | ingest → detect → analyse → sensitivity → audit → manuscript, driving `mag` 3.x |
| `baseline_tools.py` | **new in v6.0** — `freeze` snapshots the completed run (calls, confusion counts, factorial, every macro, results.json blocks, input hashes; canonical hash = version); `compare` classifies every later difference as identical / tolerance / approved / unexpected / CONSEQUENTIAL and fails the build on the last two |
| `CHANGELOG.md` | development history removed from the manuscript in v6.0 |
| `revision_analyses.py` | added in v5.0 — the revision's quantities (spans/composition, symmetric permutation nulls, paired source-condition companion, calibration references, geometry disclosure, family sizes) emitted as `revision.tex` macros |
| `verify_models.py` | checkpoint hashes, smoke tests, the detection-cap probe |
| `eda_dataset.py` | archive verification: manifests, label trees, identifiability |
| `make_archive_macros.py` / `make_result_tables.py` / `missing_results.py` | the generated macro layer |
| `test_experiment.py`, `test_revision_analyses.py`, `test_baseline_tools.py` | assertions; the last two run offline with no engine |

## Freezing the completed results, and comparing every later build

```bash
# once, on the completed run --- never overwritten by the tool
python baseline_tools.py freeze --results <results dir> --data <cache dir> --tex ../manuscript --out baseline
# after any change to the implementation, before any document is built
python baseline_tools.py compare --results <results dir> --data <cache dir> --tex ../manuscript --baseline baseline
```

`compare` exits 0 only when every difference is identical, within tolerance, or declared in advance in `baseline/approved_changes.json` with a reason. A change to any patient call, factorial cell, the confirmatory 2×2, the reconstruction counts or the interaction statistic is CONSEQUENTIAL and fails the build even if declared — it must then be described in `CHANGELOG.md` and in the manuscript.

## Running the revision analyses

```bash
python revision_analyses.py inspect            # where every input is, and results.json's shape
python revision_analyses.py all                # auto-finds results/, build/results/, ... and the cache dir

# the post hoc source-condition companion needs a second build of the SAME
# cache under the published operating point (no re-detection):
python run_experiment.py --root <archive> --stages analyse --condition source --out <cache dir> --results results_source
python revision_analyses.py paired --results <results dir> --results-source results_source
```

Everything lands in `revision.tex` as `\defresult` macros; the manuscript's
`resultmacros.tex` reads it after `tables.tex`. A macro whose input artefact
is absent is refused by name and renders red in the PDF — nothing is
defaulted.

## The reconstruction gate (changed in v5.0)

The gate refuses when the reconstructed rule does not land within tolerance
of the published figure — and on this archive it refuses (105/170 vs
135/170). Proceeding past the refusal now requires an explicit, recorded
decision:

```bash
python run_all.py --root <archive> \
  --accept-reconstruction-refusal "registered endpoint must be evaluated; refusal recorded"
```

The reason string is written to `results/force_reason.json` and travels with
the results object.

## Statistical conventions (v5.0)

Monte-Carlo p-values are `(1+r)/(1+B)` with `B` emitted beside every
simulated quantity (`--reps`, default 10,000). The paired-comparison
statistics (one-sided exact McNemar; Tango's score interval) are implemented
in `revision_analyses.py` in auditable form and are tested against the
manuscript's own published values in `test_revision_analyses.py`.

## What this repo does not contain

The analysis engine `mag` 3.x (rules, gates, GEE, calibration, selective
prediction). It must be archived at a citable DOI alongside this driver for
submission — the manuscript's data-and-code statement points there, and the
paper's own five-item release standard requires it.
