# CHANGELOG — development history of the analysis and manuscript

This file holds the development history that used to be narrated inside the
manuscript. From v6.0 the submitted manuscript describes the study; it does
not describe how the study's software or text evolved. Everything below is
provenance for readers of the repository.

No entry below changed a completed numerical result. Where a tool was added
to *check* results, the check ran against the frozen baseline
(`baseline/frozen_results.json`) and the comparison report is committed
beside it.

## v6.1 — revision support (results unchanged)

- **Engine 3.0.1** (`vendor/mag3.0.1`): speed only; every output identical to
  3.0.0 on the benchmark; `orchestrate.py equivalence` repeats the check on a
  real cache. 3.0.0 is kept untouched in `vendor/mag3.0.0-reference`. See
  `vendor/mag3.0.1/CHANGES.md`, including the known 3.0.x issues left
  unchanged because the results are locked.
- **`reviewer_tables.py`**: exact and Wilson intervals, per-species, per-centre,
  confusion matrices, field-count bands, reconstruction against the source's
  Table 3, de-duplicated sweep.
- **`gee_diagnostics.py`** and **`test_gee_diagnostics.py`**, adapted from an
  external revision package: re-pointed at the unmodified 3.0.0 engine,
  source five-class ontology defined locally, paths relative to the current
  directory, macros emitted. They show the recorded "implementations
  disagree" (0.076) compared two different estimators.
- **`revision_analyses.py`**: the symmetric permutation nulls are computed in
  vectorised batches (from the same external package): same random stream,
  same exceedance counts and macros; null means agree to within 1e-16.
  `find_artefact` no longer falls back to `./results` when an explicit
  directory is given (the offline test had scored a synthetic grid against
  the real factorial when run from the repository root).
- **`test_source_ontology.py`** (rewritten against `ontology_correction.py`)
  pins 105/116 six-class, 122/135 five-class, 155/156 binary, 40/54 negatives.
- **`compare_runs.py`**, **`make_benchmark_cache.py`**: equivalence tooling.
- **Not adopted from the external package:** its in-place edits to the engine
  under the unchanged 3.0.0 label (they change `results.json` and macros on a
  re-run and break two engine tests), and its typed numbers in the manuscript.

## v6.0 — publication-readiness pass (results frozen)

- **Frozen baseline.** `baseline_tools.py freeze` snapshotted the completed
  run: every patient call per arm, confusion tables recomputed from calls
  and reference standard, every factorial row, every generated macro, the
  load-bearing blocks of `results.json`, and the SHA-256 of every input.
  The canonical hash of that snapshot is the baseline version. `compare`
  classifies every later difference as identical / tolerance / approved /
  unexpected / CONSEQUENTIAL and refuses builds with the last two. The
  baseline is never overwritten by the tool.
- **`spreadContrastExR6`** added to `revision_analyses.py`: the ex-R6 span
  difference (rule span without the density rule minus checkpoint span),
  reported in the supplement beside the pre-declared contrast. Arithmetic
  on completed values; no analysis re-run.
- **Manuscript restructured** to three findings (decision layer;
  reproducibility; detector-output heterogeneity). The same-cache /
  two-conditions experiment became the central figure (macro-driven TikZ,
  so it cannot disagree with the results object) and the lead of the
  Results. Range comparisons moved to the supplement. Development narration
  removed from the manuscript (see "Removed from the manuscript" below).

### Removed from the manuscript in v6.0 (kept here)

These facts were true and remain true; they are engineering provenance,
not scientific findings.

- The manuscript is built from generated macros; a macro the analysis has
  not produced renders red rather than vanishing. In the v4.0 build three
  reviewers read unresolved macros as data; the red-placeholder discipline
  dates from then. At the v5.x build, 200 result macros called by the
  manuscript resolved from the completed run and 0 awaited an analysis
  stage; further quantities were generated and not cited (they are indexed
  in Supporting Information S15).
- The attribution equation in an earlier draft carried a patient random
  effect `u_i` while the fit was a marginal GEE; the equation was corrected
  to the marginal form. No fit changed.
- An earlier draft asserted that no permutation null exists for the rule
  factor. That was wrong; the within-patient×checkpoint construction is the
  mirror of the checkpoint null and is now computed in the revision layer.
- An earlier draft compared a range over fourteen rules with a range over
  two or three checkpoints and called the interaction "arithmetically the
  residual". Both readings were withdrawn in v4.0.
- The engine's generated checkpoint-selection sentence described the
  criterion as headroom-based; the registration's criterion is
  architectural. The template was corrected at source. The pre-declared
  checkpoint (RT-DETR) is also the headroom argmax (54 of 54), which the
  manuscript states as a coincidence, not a criterion.
- Two independent implementations of the GEE disagreed by 0.076 on the
  log-odds scale (tolerance 0.001); the coefficient is withheld and the
  manuscript reports the interaction statistic. The manuscript keeps this
  as a one-sentence methods fact; the narrative around it lives here.
- The driver appended `--force-reconstruction` unconditionally until v5.0,
  so the reconstruction gate could not stop a run. Since v5.0 the force is
  explicit (`--accept-reconstruction-refusal "<reason>"`) and recorded in
  `results/force_reason.json`. The completed run's results object records
  `forced_past_reconstruction = true`; the manuscript states that the gate
  refused and the run proceeded with the refusal recorded.
- `cropModelGap` emitted a bare `%` until v5.0; the hazard scan now covers
  every defined macro. `aurcConf` was mis-glossed in the register. The
  wording-guard test called only the engine's typed-verdict check until
  v5.0.
- The verification stage reported "1 of 3 checkpoints failed: yolov5x";
  the failure was detection-cap saturation on 5 of 20 probe fields, the cap
  was raised to twice the probed maximum (6,580), and no field reached it
  in the production pass. The manuscript states the saturation and the
  remedy in Methods; the verdict string and the driver's substring-match
  override live here.
- `--reps` defaulted to an undocumented 50 until v5.0; it is now 10,000 and
  documented. **If the completed run used the earlier default, its
  simulated p-values are bounded below by 1/51 and any "< 0.0001" among
  them must be reported as "< 0.02" or re-simulated as an approved
  methodological change recorded in `baseline/approved_changes.json`.**
  The frozen baseline records the run as completed either way.

## v5.0 — post-review revision

Panel concerns M1–M15 / m1–m20 answered; five driver defects fixed;
`revision_analyses.py` added; manuscript rewritten for PLOS Digital Health
(see `VERSION.txt` for the itemised list).

## v4.0 — pre-submission editorial audit

Headline quantity renamed (difference of marginal-mean spans, not a GEE
contrast); forced gate disclosed; non-inferiority conclusion corrected;
checkpoint claims rescoped; title changed from the "versus" framing.

## v3.x — protocol v3

Pre-declared confirmatory checkpoint (size simulation); Tango score
interval replaces the percentile bootstrap for the non-inferiority bound
(level study); cached single pass at floor 0.001 with suppression disabled.
