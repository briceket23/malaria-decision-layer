# Pseudocode for the implementations

One algorithm per component, in the order data flows through the system:
the offline pipeline (engine + driver), the decision-layer rules, the gates,
the confirmatory statistics, the revision-layer quantities, the
frozen-results baseline, and the macro-driven manuscript build.

Notation. `//` comments. `assert` = a hard precondition that stops the stage.
`REFUSE(reason)` = emit a named refusal and produce nothing (never a default).
`⊥` = a red placeholder in the manuscript (a macro the run did not produce).
An asterisk\* marks a step implemented inside the `mag` 3.0.0 engine (not in
the shipped driver); everything unmarked is in the driver, the revision
layer, or the baseline tooler and is auditable in this folder.

---

## 0. Top-level orchestration — `orchestrate.py`

```
INPUT  subcommand ∈ {check, run, revision, freeze, compare,
                     register, manuscript, test, full}, forwarded args
GLOBALS  ANALYSIS, MANUSCRIPT, VENDOR, BASELINE   // fixed subfolders
         EXPECTED_MAG = ("3.", "8d3140ff57")

procedure DISPATCH(subcommand, args):
    env ← copy(OS environment)
    env.PYTHONPATH ← VENDOR ⊕ ANALYSIS ⊕ env.PYTHONPATH   // vendored mag wins
    switch subcommand:
        check      → CHECK_ENVIRONMENT()
        run        → SPAWN("run_all.py", args, env)
        revision   → SPAWN("revision_analyses.py", normalize(args), env)
        freeze     → SPAWN("baseline_tools.py", ["freeze",  defaults(args)], env)
        compare    → SPAWN("baseline_tools.py", ["compare", defaults(args)], env)
        register   → SPAWN("missing_results.py", registerDefaults(args), env)
        manuscript → BUILD_PDFS(args)
        test       → run the offline suites
        full       → RUN_CHAIN(args)          // §8
    // NB: DISPATCH contains no analysis logic, so it can never change a result

function CHECK_ENVIRONMENT():
    report python, pandas, numpy versions
    try import mag from VENDOR-augmented path:
        report mag.__version__, mag.__build__, load path
        if version prefix ≠ EXPECTED_MAG.major:  warn "methodological change"
        elif build ≠ EXPECTED_MAG.build:          warn "run compare after build"
    except ImportError:
        report "mag NOT FOUND; supply it in vendor/mag/ or pip-install it"
    report pdflatex, bibtex presence; baseline present?
    return OK if python≥3.9 ∧ pandas ∧ numpy ∧ mag else NEEDS_SETUP
```

---

## 1. The offline pipeline — `run_all.py` → `run_experiment.py`

### 1a. `run_all.py` — env → eda → verify → experiment → macros → bundle

```
INPUT  archive root, [--accept-reconstruction-refusal REASON], flags
procedure RUN_ALL(root, reason, flags):
    ENV_PHASE:                                   // before any GPU time
        assert python ∧ mag ∧ torch ∧ CUDA ∧ ultralytics importable
    EDA_PHASE:     eda.json     ← EDA_VERIFY(root)              // §1c
    VERIFY_PHASE:  verify.json  ← VERIFY_CHECKPOINTS(root)      // §1d
        if VERIFY failed:
            if failure_is_only_cap_saturation(verify):         // yolov5x
                max_det ← 2 × probed_per_field_max              // → 6,580
            else: HALT("a silent checkpoint measures nothing")
        else: max_det ← mag default (MAX_DET = 3,000)
    EXPERIMENT_PHASE:
        force ← (reason ≠ ∅)
        if force: write results/force_reason.json = {reason, who, when}
        RUN_EXPERIMENT(root, max_det, force, flags)            // §1b
    MACRO_PHASE:   archive.tex  ← MAKE_ARCHIVE_MACROS(eda, verify)
                   outstanding  ← REGISTER(main.tex)            // §7
    BUNDLE_PHASE:  zip every result, log, report; print paste-back summary
```

### 1b. `run_experiment.py` — the driver of the one cached pass

```
procedure RUN_EXPERIMENT(root, max_det, force, flags):
    stages = [preflight, ingest, detect, analyse, sensitivity, audit, manuscript]

    INGEST:*   patients.csv ← mag.ingest(image_list, set, min_fields)
               // one smear = one patient; refuses unmapped centre/species

    DETECT (once per checkpoint c):
        cache_c ← mag.detect(images, weights=c, conf=0.001,     // *
                             nms="none", max_det=max_det, seed)
        cache_c ← SANITISE_GEOMETRY(cache_c)                    // §1e
        if implausible_yield(cache_c): purge(cache_c); exclude arm c
        // resume key = (image list, floor, image size, class map, ckpt hash)

    ANALYSE (build ONCE, all outputs from one Study object):
        S ← mag.build(cache, patients, condition="matched",    // *
                      depth=full, folds=10, reps=B, seed, force)
        write results.json, factorial.csv, predictions.csv     // *
        figures ← mag.figures.write_all(S)                     // *
        results.tex ← mag.report.write(S, extra=DERIVED_MACROS(S))  // *+driver

    SENSITIVITY (detection-limit arm, pre-specified):
        low ← mag default (MAX_DET = 3,000; the analysis engine's own setting)
        re-detect ONLY the saturating checkpoint at max_det=low // mixed provenance
        copy the other caches byte-for-byte
        diff_arms(high, low) → capCells* macros

    AUDIT:     assert every rate == recompute_from_confusion_counts   // build gate
    MANUSCRIPT: emit tables.tex ← MAKE_RESULT_TABLES(results.json, factorial.csv)
```

### 1c. `eda_dataset.py` — archive verification and identifiability

```
function EDA_VERIFY(root) → eda.json:
    manifest ← read(root)                          // partition, centre, species, id, path
    for each pair of released partitions:
        assert |smears(P_i) ∩ smears(P_j)| == 0    // leakage check
    cohort ← count patients by (centre, species)
    IDENTIFIABLE ← (|distinct centres among uninfected| > 1)   // FALSE here
    enrichment ← fraction of infected-patient fields with ≥1 annotated parasite
    label_trees ← compare {test, test-zoom}: retention by class, crop model
    return {cohort, IDENTIFIABLE, enrichment, label_trees, hashes, ...}
```

### 1d. `verify_models.py` — checkpoint smoke test and cap probe

```
function VERIFY_CHECKPOINTS(root) → verify.json:
    for each checkpoint c:
        assert file opens; sha256(c) recorded
        run c on N=20 probe fields                             // *
        problems ← []
        if class map permuted:                 problems += "class map"
        if scores ∉ [0,1] ∨ boxes have area≤0: problems += "geometry"
        n_sat ← #fields returning exactly MAX_DET boxes
        if n_sat > 0:                                          // yolov5x saturates
            re-run those fields at max_det = 30,000            // probe
            bias ← Δ(parasites-per-erythrocyte) from the censored tail
            if |bias| ≥ 0.02: problems += "max_det (n_sat of N)"
            suggested_max_det ← 2 × true_per_field_max          // → 6,580
        verdict ← "k of 3 failed: {names}" if any problems
    return {hashes, per_field_boxes, suggested_max_det, verdict}
```

### 1e. `sanitise_geometry` — the one documented cache mutation

```
function SANITISE_GEOMETRY(cache):
    removed ← { d ∈ cache : width(d) ≤ 0 ∨ height(d) ≤ 0 }
    export geometry_exclusions.json = {
        n = |removed|,
        above_0_25 = |{ d ∈ removed : score(d) ≥ 0.25 }| }      // disclosed
    return cache \ removed          // every condition reads the cleaned cache
```

---

## 2. The decision-layer rules (engine\*; formalised in supplement S2)

Each rule maps one patient's cached detections to a screening call and a
species. `D_i` = detections over patient i's fields after the condition's
post-processing; `P` = parasite classes; `E` = erythrocyte class. **Under the
`matched` condition no confidence floor is applied**, so `D_i` includes the
whole low-confidence tail down to the 0.001 cache floor — the property that
makes R0 and R6 degenerate on RT-DETR.

```
function SCREEN(rule, D_i):                       // → infected? (boolean)
    switch rule:
        R0:  s ← Σ_{d∈D_i, class(d)∈P} conf(d);            return s ≥ τ0     // τ0 = registered
        R1:  s ← max_{d∈D_i, class(d)∈P} conf(d);          return s ≥ 0.50
        R4:  n ← #{d∈D_i : class(d)∈P ∧ conf(d) ≥ 0.50};   return n ≥ 2
        R5:  v ← (1/|F_i|)·#{fields f : ∃d∈D_i on f, class(d)∈P, conf(d)≥0.50}
                                                            return v ≥ 0.50
        R6:  ρ ← #{d∈D_i:class(d)∈P} / #{d∈D_i:class(d)=E} // NO score filter
                                                            return ρ ≥ 0.05   // R6b: 0.001
        B1:  return oracle over D_i vs the archive's label // a cache bound, not a rule

function SPECIATE(D_i):                            // only if SCREEN said infected
    return argmax_{p∈P} Σ_{d∈D_i, class(d)=p} conf(d)

function PATIENT_CALL(rule, D_i):
    if SCREEN(rule, D_i): return SPECIATE(D_i) else return "uninfected"
```

The factorial evaluates `PATIENT_CALL(rule, D_i)` for every
(rule × checkpoint × patient) from the one cached pass — every patient in
every cell — and writes `predictions.csv` (wide: patient × `ckpt:rule`) and
`factorial.csv` (per-cell accuracy/sensitivity/specificity + confusion
counts).

---

## 3. The gates (engine\*; run in a fixed order, each before what it could contaminate)

```
GATE ORDER:  identifiability → yield → checkpoint-selection
             → factorial → reconstruction → design → confirmatory

identifiability:  QUALIFIES, never stops.
    if ¬IDENTIFIABLE: attach scope "Montpellier-negative subset" to every
                      specificity; the verdict travels into the prose.

yield (post hoc): if a cache returns fewer boxes than fields at floor ≤ 0.05:
                  mark suspect, refuse that arm, name it with its cause.

checkpoint-selection (pre-declared):
    confirmatory checkpoint ← the architecture the source study reports  // RT-DETR
    // headroom (b + patients both rules miss) is NOT the selector, because
    // selecting on it selects part of the test statistic (size ≈ 6.5% vs 5%).

reconstruction:
    total ← implement the DOCUMENTED published rule on the release under the
            published operating point
    if |total − published| > 5 patients:                       // 105 vs 135 → refuse
        record REFUSAL (a finding about the release)
        if force:  proceed, carrying the comparator's revised description
        else:      STOP at the gate with the refusal recorded

design:  refuse a confirmatory pair whose candidate is screening-equivalent
         to the comparator, OR whose comparator has no headroom.
         // NOTE: does not test for a CONSTANT comparator; on this archive the
         // comparator is constant under `matched`, which the paper discloses.

confirmatory: only after all the above pass/qualify.               // §4
```

---

## 4. The confirmatory endpoint (implemented auditably in `revision_analyses.py`)

Intersection–union co-primary: specificity superiority AND sensitivity
non-inferiority, both one-sided at α = 0.05; reject only if both hold. The
engine computes it in the run; the revision layer recomputes it from
`predictions.csv` and **cross-checks against the engine, exiting DISAGREE on
a mismatch**.

```
function CONFIRMATORY(predictions, truth, ckpt=RT-DETR, cand=R4, comp=R0):
    // build the two paired 2×2 tables over screening calls
    for endpoint in {specificity over uninfected, sensitivity over infected}:
        b ← #patients candidate-correct ∧ comparator-wrong
        c ← #patients candidate-wrong  ∧ comparator-correct
        n ← #patients in that endpoint's population

    // — specificity superiority (one-sided exact McNemar) —
    p_spec ← Σ_{k=b_spec}^{b_spec+c_spec} C(b+c, k) / 2^(b+c)   // = 0.5^b when c=0
    // ⚠ comparator is constant-positive ⇒ c_spec ≡ 0 by construction:
    //   p is arithmetically forced; report b, c and the comparator's 0.0%
    //   specificity in the SAME sentence — never "superior" unqualified.
    CI_spec ← TANGO_TWO_SIDED(b_spec, c_spec, n_spec, α=0.05)   // score-type, governing

    // — sensitivity non-inferiority (Tango score lower bound) —
    Δ ← (b_sens − c_sens) / n_sens
    L ← TANGO_LOWER(b_sens, c_sens, n_sens, α=0.05)            // one-sided 95%
    non_inferior ← (L ≥ −margin)          // margin = 5 pp ; here L=−7.5 < −5 ⇒ FALSE

    reject ← (p_spec ≤ 0.05) ∧ non_inferior                    // IUT ⇒ FALSE here
    return {b, c, p_spec, Δ, L, margin, non_inferior, reject}

function TANGO_LOWER(b, c, n, α):        // Tango 1998 score interval, paired binary
    z ← Φ⁻¹(1−α)
    // score(δ) is monotone decreasing in δ; bisect for score(δ)=z
    return δ*  such that  (b − c − n·δ*) / sqrt(n·(2·q̂21(δ*) + δ*(1−δ*))) = z
    // q̂21 = restricted MLE of the discordant-cell probability under H0
```

Monte-Carlo companions (permutation nulls, selection null, ECE null, the
non-inferiority design probability) all report `p = (1+r)/(1+B)` with `B`
stated; a `p` shown as `< 0.0001` requires `B ≥ 10,000`.

---

## 5. The revision layer — `revision_analyses.py`

One module, engine-free, that derives the revision's quantities from the
completed run's own artefacts and emits them as `revision.tex` macros. Every
input is discovered by search; an absent input is REFUSED by name.

```
procedure REVISION(subcommand):
    results_dir ← FIND("results.json", ["results","build/results","hb2/results",...])
    data_dir    ← FIND("patients.csv", ["data","build/data","hb2/data",...])
    wide, arms  ← LOAD_PREDICTIONS(results_dir)      // patient × "ckpt:rule"
    truth       ← LOAD_TRUTH(wide.reference ?? patients.csv ?? --truth)
    M ← ∅                                            // macro accumulator, guards bare %

    SPANS:                                           // [M3]
        marginals_rule, marginals_ckpt ← mean accuracy by rule / by checkpoint (drop B1)
        span_rule ← max−min over rules ; span_ckpt ← max−min over checkpoints
        span_rule_exR6 ← same over rules minus {R6,R6b}
        M += {spreadRule, attrCkptSpread, spreadRuleExR6,
              spreadContrastExR6 = span_rule_exR6 − span_ckpt, composition sentence}
        assert |span_rule − engine.rule_spread| ≤ 0.005  else EXIT_DISAGREE
        WILSON per factorial cell → mainFactorialCiTable          // [m12]

    NULLS (symmetric permutation, B replicates):     // [M4]
        grid[patient, rule, ckpt] ← 1 if PATIENT_CALL correct else 0
        checkpoint null: within each rule, permute values across checkpoints (within patient)
        rule null:       within each (patient, checkpoint), permute rule labels
        M += { permNullCkptMean, permCkptP, permNullRuleMean, permRuleP, permB=B }
        // p = (1+#{null span ≥ observed})/(1+B)

    PAIRED:                                           // [M1,M2]
        recheck ← CONFIRMATORY(matched)      ; cross-check b vs engine
        companion ← CONFIRMATORY(source)     ; label POST HOC (functioning comparator)
        M += { recheck*, src*, reconNegSplit, reconPosSplit, specDeltaCiScore }

    CALIBRATION:   M += { brierNoSkill = prev·(1−prev), per-map bins/occupancy }  // [M12]
    GEOMETRY:      M += { geomExcluded, geomExcludedAbove25 }  from exclusions json // [M13]
    FAMILIES:      M += one macro per statistic naming its rule family              // [m8]
    REGISTRATION:  M += { r0Threshold, r0ThresholdSource } from registration.json   // [M7]
    COHORT:        M += cohortDupCheck    // do two centres share smear ids? (manifest)

    WRITE revision.tex ← M                // refuses to emit a bare % or unbalanced braces
```

Auditable statistics used above (no engine needed): `WILSON(k,n)`,
`MCNEMAR_EXACT_ONE_SIDED(b,c)`, `TANGO_LOWER / TANGO_TWO_SIDED`,
`Φ⁻¹` (Acklam), `mc_p(r,B)=(1+r)/(1+B)`. Each is tested against the study's
own published values in `test_revision_analyses.py`.

---

## 6. The frozen-results baseline — `baseline_tools.py`

### 6a. `freeze` — snapshot the completed run (never overwrites)

```
function EXTRACT(dirs) → snapshot:
    calls[arm][patient] ← predictions.csv                    // every call, verbatim
    for each arm:                                            // recomputed, not read
        confusion[arm] ← count TP,FN,FP,TN over screening call vs truth
                       + species_correct
    factorial ← every row of factorial.csv
    macros    ← every \defresult body from archive/tables/results/revision.tex
    blocks    ← {confirmatory, reconstruction, sweep, calibration,
                 attribution, wc, cohort, meta} of results.json
    inputs    ← sha256 of every file read
    return snapshot

function FREEZE(dirs, out):
    assert ¬exists(out/frozen_results.json)   // no --force; delete by hand to re-freeze
    S ← EXTRACT(dirs)
    S.version ← sha256(canonical_json(S \ inputs))
    write out/frozen_results.json, out/frozen_results.sha256
    seed out/approved_changes.json = { approved: [] }
```

### 6b. `compare` — classify every difference; refuse to move a result

```
function COMPARE(dirs, baseline):
    F ← read baseline/frozen_results.json
    C ← EXTRACT(dirs)
    A ← { e.key : e ∈ approved_changes.json with a reason }   // declared IN ADVANCE

    for every patient call and every confusion count:
        if C ≠ F:  class ← CONSEQUENTIAL                       // any flip is load-bearing
    for every factorial cell:
        if C == F: identical ; elif |Δ| ≤ 1e-9: tolerance ; else CONSEQUENTIAL
    for every macro m:
        if C[m] == F[m]:                       identical
        elif numeric ∧ |Δ| ≤ tol(m):           tolerance      // MC macros → reported precision
        elif m ∈ CONSEQUENTIAL_MACROS:         CONSEQUENTIAL   // primaryB/C/P, niLower, reconN,
                                                               //   attrInteractionChi2, factorial, ...
        elif m ∈ A:                            approved
        else:                                  unexpected

    write baseline_comparison.json
    if any CONSEQUENTIAL:  EXIT_CONSEQUENTIAL                  // fails even if "approved"
    elif any unexpected ∨ removed: EXIT_DIFF
    else: EXIT_OK                                             // reproduces within tolerance
```

The rule that governs the whole project: **an approval only downgrades a
non-consequential difference to a documented change; a consequential
difference — a moved patient call, factorial cell, endpoint statistic or
reconstruction count — fails the build until it is written up in
`CHANGELOG.md` and described in the manuscript.**

---

## 7. The manuscript build (macro discipline) — `missing_results.py` + LaTeX

```
function REGISTER(main.tex, macro_layers, known_names):        // missing_results.py
    called    ← { \R{name} and \Rrows{name} occurring in the .tex }
    defined   ← macros in archive/tables/results/revision(.snapshot).tex
    resolved  ← called ∩ defined
    outstanding ← called \ defined, matched to the stage that would produce each
    unknown   ← called with no producing stage        // a manuscript bug, not a gap
    hazards   ← every DEFINED macro body carrying a bare % or unbalanced braces
    write MISSING_RESULTS.md, outstanding.tex

function BUILD_PDFS(preview?):                                 // orchestrate manuscript
    if preview ∧ no results.tex: copy results.snapshot.tex → results.tex (temp)
    for doc in {main, supplement}:
        pdflatex; bibtex; pdflatex; pdflatex
    remove any temp results.tex           // a real build is never shadowed by the snapshot
    // \R{name}: expands the macro, or renders ⊥ (red [name]) if the run didn't produce it
    // \Rrows{name}: same, but the placeholder is a whole table row so the tabular stays valid
```

---

## 8. `full` — the guarded end-to-end chain

```
function RUN_CHAIN(args):
    RUN_ALL(args)                                    // §1
    REVISION("all")                                  // §5   (soft on optional refusals)
    if baseline exists:
        if COMPARE() ≠ OK: HALT "results moved — see baseline_comparison.json"   // §6b
    else:
        FREEZE()                                     // §6a  (first run establishes it)
    REGISTER()                                       // §7
    BUILD_PDFS()                                     // §7
```

Invariant across all stages: **no step changes the scientific answer.** The
engine computes the results once; the driver only orchestrates and audits;
the revision layer only re-reads and derives; the baseline only compares;
the manuscript only renders. The single place a number may legitimately
change is a re-run of the engine, and `compare` forces that change to be
declared and described before any document is built.
