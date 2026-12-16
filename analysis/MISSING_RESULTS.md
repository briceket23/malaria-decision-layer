# Outstanding results

Generated 2026-09-02T15:53:56+00:00 from `main.tex`.

The manuscript calls **126** result macros.
**126** are resolved from a completed run; **0** are not yet produced.

## Resolved

**../manuscript/archive.tex** --- 27 macro(s)

- `arcAtCapYolov5X` = 5
- `arcCapSentence` = yolov5x returned exactly the package default detection limit (3,000) on 5 of 20 fields at the cached operating ...
- `arcCheckpoints` = rtdetr, yolov5x and yolov8x
- `arcEnrichment` = 96.7\%
- `arcEnrichmentSentence` = 96.7\% of the fields of an infected patient carry at least one annotated parasite (median 26 parasite boxes pe ...
- `arcFixedBudgetSentence` = rtdetr returned exactly the same number of boxes on every field examined (300.0 per field, with no variation b ...
- `arcGpu` = NVIDIA GeForce RTX 4050 Laptop GPU
- `arcIdentifiabilitySentence` = All 54 uninfected patients in this archive come from a single centre (Montpellier), so screening specificity a ...
- `arcImagesTest` = 4,508
- `arcLabelBoxes` = 359,259
- `arcLabelFields` = 4,502
- `arcLeakageSentence` = The 3 released partitions (train, validation and test) were checked pairwise at smear level, all 3 pairs of th ...
- `arcManifestRows` = 29,228
- `arcNCentres` = 6
- `arcNInfected` = 116
- `arcNPatients` = 170
- `arcNUninfected` = 54
- `arcPrevalence` = 68.2\%
- `arcRbcShare` = 95.6\%
- `arcSaturatingArms` = yolov5x
- `arcSmearsTest` = 170
- `arcSmearsTrain` = 403
- `arcSmearsValidation` = 72
- `arcSmokeFields` = 20
- `arcSpecificityScope` = among uninfected patients of the Montpellier cohort of this archive
- `arcThinSpeciesSentence` = 2 species are carried by 5 patients or fewer (\emph{B.\,divergens} 3, \emph{T.\,brucei} 3). A per-class recall ...
- `arcUninfectedCentres` = Montpellier

**../manuscript/results.tex** --- 69 macro(s)

- `apportionmentSentence` = the spread across rules (38.0\%) exceeded the spread across checkpoints (19.2\%); both are descriptive ranges  ...
- `attrAgreeGap` = 0.076000
- `attrCkptSpread` = 19.2\%
- `attrInteractionChi2` = 284.75
- `attrInteractionDf` = 18
- `attrInteractionP` = $<$0.0001
- `attrNCheckpoints` = 3
- `attrNRules` = 10
- `bestCell` = YOLOv5x with R4
- `bestCellAcc` = 75.3\%
- `boxMatchedRatio` = 1.8
- `boxMatchedrtdetr` = 170.1
- `boxMatchedyolov5x` = 130.4
- `boxMatchedyolov8x` = 93.5
- `boxRawRatio` = 7.0
- `boxRawrtdetr` = 300.0
- `boxRawyolov5x` = 2112.9
- `boxRawyolov8x` = 849.0
- `brierRaw` = 0.3051
- `calFolds` = 10
- `capBinding` = no field reached the cap
- `capMaxDet` = 6,580
- `confCheckpoint` = RT-DETR
- `eceIso` = 0.0468
- `eceNull` = 0.0159
- `eceRaw` = 0.3047
- `fieldCurveMin` = 25
- `fieldCurveN` = 87
- `headroomList` = RT-DETR 54, YOLOv5x 32 and YOLOv8x 34
- `iuReject` = 0
- `jackknifeStable` = did not change
- `niDiff` = -3.4
- `niLower` = -7.5
- `niMargin` = 5.0
- `niStatement` = $\hat\Delta_{\mathrm{sens}} = -3.4$ percentage points, one-sided 95\% lower bound -7.5 against a non-inferiori ...
- `powerNDiscordant` = 47
- `powerNiAtZero` = 1.00
- `ppvCohort` = 94.1\%
- `ppvp001` = 7.0\%
- `primaryB` = 47
- `primaryC` = 0
- `primaryFailed` = sensitivity non inferior
- `primaryP` = $<$0.0001
- `primaryVerdict` = superiority on specificity was demonstrated (exact $p$ = $<$0.0001) and non-inferiority of sensitivity was not ...
- `provenance` = cache test/test, mag 3.0.0 build 8d3140ff57, post-processing matched, 3 checkpoints (rtdetr, yolov5x, yolov8x) ...
- `reconN` = 105
- `reconOK` = 0
- `reconPublished` = 135
- `reconTotal` = 170
- `reconVerdict` = not reconstructible from the released artefacts
- `reconWhere` = sensitivity 99.1\%; specificity 74.1\%
- `reconstructionShortfall` = 30 patients below
- `sensConfBase` = 100.0\%
- `sensConfNew` = 96.6\%
- `specConfBase` = 0.0\%
- `specConfNew` = 87.0\%
- `specDelta` = 87.0\%
- `specDeltaCi` = 77.8 to 94.4
- `spreadRule` = 38.0\%
- `stressDonorMismatch` = 105
- `stressSensR5` = 88.8\% at pi=1 to 0.0\% at pi=0.1
- `stressSentence` = Diluting each infected patient's fields with parasite-free fields down to a positive-field rate of 0.1, holdin ...
- `sweepClosest` = R2 at theta=0.1 under matched
- `sweepClosestGap` = 16
- `sweepHits` = 0
- `sweepN` = 276
- `sweepSentence` = across 276 configurations spanning 9 rules, 3 post-processing conditions and the declared threshold grid, 0 la ...
- `trivial` = 31.8\%
- `wcShrunkBest` = 68.7\%

**../manuscript/revision.tex** --- 23 macro(s)

- `brierNoSkill` = 0.2167
- `cohortDupCheck` = Saint-Louis and Toulouse carry identical species rows and share 0 patient identifier(s); the rows are a coinci ...
- `familyFactorialTable` = 6 (the six rules of Table 3 (five rules and the oracle bound))
- `familyGee` = 10 (the rules entering the patient-clustered model, excluding the oracle)
- `familySelectionNull` = 42 (the cells the null maximises over)
- `familySweep` = 9 (the rules swept against the published total)
- `geomExcluded` = 0
- `geomExcludedAbove25` = 0
- `permB` = 10,000
- `r0ThresholdSource` = the registration fixed no explicit threshold for R0: the documented rule calls a patient infected on any posit ...
- `reconNegSplit` = 40 of 54
- `reconPosSplit` = 115 of 116
- `specDeltaCiScore` = 74.6 to 93.6
- `spreadRuleComposition` = the rule span is the distance between R4 (69.8\%) and R6 (31.8\%)
- `spreadRuleExR6` = 23.1\%
- `srcSensB` = 0
- `srcSensC` = 4
- `srcSensN` = 116
- `srcSensTangoLower` = -7.5
- `srcSpecB` = 8
- `srcSpecC` = 0
- `srcSpecN` = 54
- `srcSpecP` = 0.0039

**../manuscript/tables.tex** --- 7 macro(s)

- `capArmLow` = 3,000
- `capCellsChanged` = 17
- `capCellsCompared` = 2,720
- `capCellsShare` = 0.6\%
- `capRulesAffected` = R2, R6b, R5, B1
- `fieldCurveHeadRow` = 5 & 10 & 15 & 20 & 25
- `mainFactorialHeadRow` = \multicolumn{3}{c}{RT-DETR} & \multicolumn{3}{c}{YOLOv5x} & \multicolumn{3}{c}{YOLOv8x}

## Outstanding, by the stage that produces them

## LaTeX hazards in generated macro bodies

Characters that break a build, found outside math mode. `mag report`
escapes `%` `&` `#` and `_` and nothing else.

- `specBrierFormula` (../manuscript/results.tex) (not currently called by this manuscript) --- 1 bare `^`: superscript in text mode: `! Missing $ inserted.`, and the rest of the sentence is dragged into maths. **neutralised by main.tex, which reads results.tex with ^ made ordinary**
- `specCalSentence` (../manuscript/results.tex) (not currently called by this manuscript) --- 1 bare `^`: superscript in text mode: `! Missing $ inserted.`, and the rest of the sentence is dragged into maths. **neutralised by main.tex, which reads results.tex with ^ made ordinary**

