# mag 3.0.1: faster, results unchanged

3.0.1 changes how long the analysis takes, not what it computes. On the same
detection cache, every CSV it writes is byte-identical to 3.0.0's and every
value in `results.json` is equal; only the build fingerprint and run
timestamps differ. That claim is tested three ways:

1. `tests/test_speed_equivalence.py`: each faster path is checked against the
   slower path it replaced, array by array (values, order and dtype) and
   number by number.
2. A synthetic benchmark at the real cohort's shape (170 patients, 4,383
   fields, about one million boxes; NOT data) run end to end through
   `analyse` and `sensitivity` with both builds: all outputs identical.
3. `python orchestrate.py equivalence --out <your data dir>` repeats (2) on
   the real detection cache with the untouched 3.0.0 kept in
   `vendor/mag3.0.0-reference/`.

## What changed

| Where | Before | After | Why the result cannot change |
|---|---|---|---|
| `diagnostics.field_curve` (10,000 replicates x 5 field counts) | rebuilt a full `PatientView` for every patient in every replicate, then called `Rule.apply` | per-patient arrays packed once; R0 and R4 labels computed straight from them | R0's evidence is `.sum()` of the same values in the same order (numpy's pairwise sum depends only on the values and their count); R4's is an exact integer count; the call goes through the rule's own `screen` and `decide`; the random draws are the same calls in the same order |
| `diagnostics._FieldIndex._r0_screen` (inside the field curve) | R0's call always from the exact per-class sums | first tried from per-field sums; accepted only when the winner leads by more than the 1e-12 tie window plus twice a rigorous floating-point error bound and clears theta by a wide margin, otherwise (and for any negative or non-finite value) the exact sums decide | a call is taken from the quick sums only where no rounding difference could change it; tested against the exact call on about 385,000 adversarial cases (near-ties, duplicated classes, 3,000 boxes per field): no disagreement |
| `stress.run` | rebuilt every undiluted view on every replicate | built once and shared; diluted views gathered from packed arrays | rules never write to a view; the gathered arrays equal the concatenated ones element for element |
| `evidence.apply_condition` | suppression recomputed about a dozen times per stage on the same table | remembered per table object (weak reference) | same function, same input object, read-only result |
| `cache.load` | content hash recomputed for a file already verified in this process | remembered by the sha256 of the file's exact bytes | the hash is a function of those bytes; the integrity check and its refusal are unchanged |
| `field_curve`, `stress.run` across the two arms | computed again for the sensitivity arm | reused when the table's exact bytes, the ordered patient table, the reference standard, every argument and the build all match | the sensitivity arm copies every checkpoint the cap did not bind, including the declared primary one, so both arms asked for the identical computation |
| `rules.Rule` | decision inline in `apply` | `decide(ev, g, p)` shared by `apply` and the fast path | a straight extraction; one code path for the call |

## Timing

Synthetic benchmark (170 patients, 4,383 fields, about 0.9 million boxes in
the primary cache; the sensitivity arm caps YOLOv5x so that the two arms
differ in 109 patient calls), the driver's own settings (10,000 field-curve
replicates), 2 CPU cores, Python 3.13, numpy 2.0.2, pandas 2.3.3:

| stage | 3.0.0 | 3.0.1 | outputs |
|---|---|---|---|
| analyse | 766 s | 190 s | identical |
| sensitivity | 754 s | 18 s | identical |
| total | 1,521 s | 208 s | 7.3x faster |

The sensitivity stage falls furthest because the declared primary checkpoint
(RT-DETR) is copied unchanged into the capped arm, so its field curve and
stress test, which are most of the stage, are reused. That is also true of the
real run, where only YOLOv5x is capped. The field curve itself is about four
times faster. Absolute times on the real cache and your machine will differ;
`python orchestrate.py equivalence` reports both.

## Also fixed

`tests/test_acquire.py::test_a_cache_this_package_wrote_is_a_cache_it_can_analyse`
seeded its synthetic data with Python's salted `hash()`, so it failed on about
one run in five, under 3.0.0 and 3.0.1 alike (same seeds, same failures). It
now uses a stable seed. No package code was involved.

## Known issues in 3.0.x, left unchanged because the results are locked

Each of these is a property of the build that produced the reported results.
Changing the engine would change those results, so each is corrected where it
is reported (the manuscript text, or a separate analysis-layer output) and
listed here so that nobody mistakes it for intended behaviour.

| Issue | Where | What is reported instead |
|---|---|---|
| The reconstruction gate compares a count scored in `GROUPING_5` (Babesia + Trypanosoma pooled) with the source's five-class total 135, but the source's five-class ontology merges *P. ovale* with *P. vivax*. | `gates.PUBLISHED_N`, `study.run` | `analysis/ontology_correction.py`: six-class 105 vs 116, source five-class 122 vs 135, binary 155 vs 156; `analysis/test_source_ontology.py` pins them. |
| The "two implementations agree" check compares an exchangeable GEE with a hand-written estimator that is independence-working. They are different estimators on the additive model, so the recorded disagreement (0.076) is not an implementation fault. | `attribute.fit` (agreement block) | `analysis/gee_diagnostics.py`: the hand estimator matches an independence GEE to 5e-10; the saturated interaction model agrees across working correlations to 1e-14; Mancl-DeRouen bias-reduced Wald test alongside. Macros in `results_reviewer/gee/gee.tex`. |
| R4 (and R2, R3, R6, R7, R8) take the largest PER-CLASS statistic, not a statistic pooled over parasite classes. | `rules.py` | Manuscript definitions to be corrected. |
| R7 (noisy-OR) still saturates; 46 argmax ties on RT-DETR (matched), decided by the tie order. | `rules._ev_noisy_or` | Tie counts in `factorial.csv` (`argmax_ties`), to be reported beside R7. |
| The stress test rounds half to even, so the 2- and 5-field infected smears keep none of their own fields at the lowest rates. | `stress.py` | Stated in the manuscript. |
| The winner's-curse null is taken over 42 cells including fitted rules; the best cell is chosen from 30. | `study.py`, `report.py` | Stated in the manuscript. |
