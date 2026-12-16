# Verification report, release v3.2

Every value below is copied from the logs in `verify/logs_v3.2/`; each log
starts with a header giving the date, the git commit, the Python version, the
package versions and the working-tree state when the command ran.

- Date of the runs: 14 December 2026 (UTC times in each log header).
- Git commit: `check`, `test`, `compare`, `register` and the engine tests
  were re-run on `a4cab7e7a1e86f3999056451c0adfed395d83293` ("board fixes
  F1-F9"); `revision` and `reviewer` were run on
  `8c98b250b836e3dd2abc7e1d6558c99bf7e0b205` plus the uncommitted v3.2
  working-tree changes listed in their log headers, and no analysis code or
  stored result has changed since. The working-tree changes listed in the
  headers of the re-run logs are the timestamps that `compare` and `register`
  rewrite. Files changed after the earlier logs were written (manuscript
  wording and PDFs, `analysis/baseline_comparison.json`,
  `manuscript/MISSING_RESULTS.md`, `manuscript/outstanding.tex`) carry no
  stored result. The manifest was regenerated on the final commit (the commit
  that adds it, a child of `71e2268`; `71e2268` changes only the wording of
  `ALGORITHMS.md`), which tag v3.2 should identify.
- Environment: Python 3.9.25 on Linux x86_64, with the pins of
  `requirements.txt` (numpy 2.0.2, pandas 2.3.3, pyarrow 21.0.0,
  matplotlib 3.9.4, statsmodels 0.14.6, openpyxl 3.1.5, Pillow 11.3.0; scipy
  1.13.1 installed as a dependency of statsmodels). The reported run used
  Python 3.9.13 on Windows.
- Inputs: the files of this repository only. No source image, checkpoint,
  cached detector output or GPU was used (Tier A in `README.md`).

## Commands and exit codes

| command | log | exit code | key result (from the log) |
|---|---|---|---|
| `python orchestrate.py check` | `check.log` | 0 | `mag 3.0.1 (build 74e42cdb83)` loaded from `vendor/mag3.0.1/src`; baseline present |
| `python orchestrate.py test` | `test.log` | 0 | `ALL PASS` for each of the 4 suites (revision analyses, GEE diagnostics, baseline tools, source ontology) |
| `python orchestrate.py compare` | `compare.log` | 0 | `identical 10212   tolerance 0   approved 0   unexpected 0   CONSEQUENTIAL 0   added 13   removed 0`; `VERDICT: current build reproduces the frozen completed results within tolerance.` |
| `python orchestrate.py revision` | `revision.log` | 0 | `wrote revision.tex (48 macro(s))`; two optional quantities refused by name (`eceBins*`, `registration`), as documented in `README.md` |
| `python orchestrate.py reviewer` | `reviewer.log` | 0 | R0 RT-DETR six-class: matched 51/170, source 105/170, zoom_source 117/170, zoom_matched 60/170 (published 116/170); sweep: 3 rows hit the published total exactly, 2 distinct confusion signatures; within 5: 73 rows, 38 distinct; GEE diagnosis written for `results`, `results_source`, `results_cap3000` |
| `python orchestrate.py register` | `register.log` | 0 | `macros called 193`, `resolved 193`, `outstanding 0`; `LaTeX hazards 2 (0 unhandled)` (both bare `^`, handled) |
| `cd vendor/mag3.0.1 && PYTHONPATH=src python -m pytest -q -p no:cacheprovider` | `mag_engine_pytest.log` | 0 | `300 passed` |

Additional checks made with these runs:

- The 48 macros written by `revision` to `analysis/revision.tex` have the same
  values as the corresponding 48 macros of `manuscript/revision.tex` (which
  holds 2 more, `r0Threshold` and `r0ThresholdSource`, set in
  `manuscript/overrides.tex`).
- `reviewer` rewrites the shipped files in `results_reviewer/`.
  `reviewer_output_vs_shipped.log` compares the rewritten files with the
  shipped ones. The macro layers `results_reviewer/reviewer.tex` and
  `results_reviewer/gee/gee.tex`, and every confusion, centre,
  reconstruction and sweep table, differ only in line endings. Three CSVs
  differ in the last floating-point digits (`cells.csv`, `fields.csv`,
  `species_recall.csv`; largest relative difference 9.289e-16). In
  `gee_diagnostics.json` the largest absolute difference is 1.523e-11; the
  only values with a relative difference above 1e-9 are agreement residuals
  of 5.2e-10 or less, and the recorded absolute input paths differ. No
  value that the manuscript reports changed. The shipped files were restored
  after the run.
- `register` previously exited 1 because the generated macro `errSentence`
  (`manuscript/overrides.tex`) contained a bare `~` in
  `\emph{P.~falciparum}`. It now reads `\emph{P.\nobreakspace{}falciparum}`.
  Additional file 1 was compiled before and after the change, and the
  sentence extracted from the PDF with `pdftotext` is identical.

## Re-run after the incoming R1 audit

These checks were run on `5b43f17` plus the working-tree changes that integrate the incoming R1 audit, which the next commit records. The changes are: Additional file 2 and the revised Data availability statement; the S16 provenance paragraph; the generator `analysis/make_localrun_macros.py`, which now also writes 13 provenance macros from `results_reviewer/logs/runB_detect.log` and refuses if a checkpoint hash there differs from `data/manifest_<checkpoint>.json`; README; and verification reporting. No stored result changed. The log, with header, is `logs_v3.2/audit_incoming_r1.log`.

| command | exit code | key result |
|---|---|---|
| `python orchestrate.py register` | 0 | `macros called 193`, `resolved 193`, `outstanding 0`; `LaTeX hazards 2 (0 unhandled)` |
| `python orchestrate.py compare` | 0 | `identical 10212 ... CONSEQUENTIAL 0 added 13 removed 0`; verdict "reproduces" |
| `python analysis/check_overrides.py --dir manuscript` | 0 | 35 overrides, 0 changing a numeral |
| `make_localrun_macros.py` regenerated into a temporary file | (cmp) | identical to `manuscript/localrun.tex` (373 macros; the 360 earlier macros unchanged) |
| `python orchestrate.py manuscript` | 0 | 0 LaTeX errors and 0 undefined references or citations in both documents; main text 45 pages, Additional file 1 35 pages |

## Re-run after the review pass against the verbatim comments

These checks were run on `682a81c` plus the working-tree changes that the next commit records: prose-only edits to `manuscript/main_sn.tex` (Methods 2.9: a sentence that referred to the review request reworded; the seed sentence now names the engine's seed and the post hoc selection bootstrap's seed through the existing macro `sbSeed`) and `manuscript/additional_file_1.tex` (S2: the settings applied inside the predictors, stated without new numbers; S12: "screening statistic" renamed "patient-level statistic"; S15: the seed sentence as in Methods 2.9). No stored result changed. The log, with header, is `logs_v3.2/review_pass_verbatim.log`.

| command | exit code | key result |
|---|---|---|
| `python orchestrate.py manuscript` | 0 | 0 LaTeX errors and 0 undefined references or citations in both documents; main text 45 pages (line layout unchanged), Additional file 1 35 pages |
| `python orchestrate.py register` | 0 | `macros called 194`, `resolved 194`, `outstanding 0` (one more call of the existing `sbSeed`) |
| `python orchestrate.py compare` | 0 | `identical 10212 ... CONSEQUENTIAL 0 added 13 removed 0`; verdict "reproduces" |
| `python analysis/check_overrides.py --dir manuscript` | 0 | 35 overrides, 0 changing a numeral |

## Not run here

- Tier B (`run`, `zoom`) needs the Plasmodium-v1 images and checkpoints and a
  CUDA GPU. `equivalence`, `scores` and `caparm` need the cached detector
  outputs, which are not in this repository. None was run for v3.2. The
  equivalence re-run reported in Additional file 1, S15 was performed by the
  authors with release v3.1 (engine 3.0.1). Release v3.2 has the same engine
  and the same analysis drivers.

## Integrity

`verify/MANIFEST_SHA256.txt` lists the SHA-256 of every tracked file
(`git ls-files`) of the final v3.2 commit, the commit that adds the manifest
(its header names the parent commit). Additional file 2 is built from that
commit.
The manifest does not list itself. Check it from the repository root with
`grep -v '^#' verify/MANIFEST_SHA256.txt | sha256sum -c --quiet`, which
prints nothing when every file matches.
