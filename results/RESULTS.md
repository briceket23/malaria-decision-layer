# Results

Run 2026-08-31T23:03:05+00:00  
Condition `matched`, depth `full`, seed 0, `max_det` 6,580  
Provenance: `cache test/test, mag 3.0.0 build 8d3140ff57, post-processing matched, 3 checkpoints (rtdetr, yolov5x, yolov8x) [e170b0be+6e6f8574+0c5b8ff2], 170 patients [7026a3f0]`

## Findings that constrain the claims

12 of 14 fired.

| severity | finding | measured | belongs in |
|---|---|---|---|
| BLOCK | a checkpoint saturates the detection cap | yolov5x 5/20 fields at max_det=3000 | Methods / detection |
| BLOCK | specificity is not separable from centre (Proposition 5) | all 54 uninfected smears come from Montpellier; specificity and site are perfectly collinear | Methods / estimands; Limitations |
| BLOCK | some species are carried by too few smears for a per-class claim | Babesia_divergens 3 smears, T_brucei 3 smears | Results / speciation; Limitations |
| DECLARE | a pure crop does not account for the measured retention | parasite: crop predicts 89.4%, measured 87.2% (-2.3%); blood: crop predicts 69.7%, measured 76.5% (+6.7%)  --- OPPOSITE SIGNS: clipping cannot explain both | Data / transform |
| DECLARE | the cap moves R6/R6b density | yolov5x: R6/R6b density +2.0% on capped fields (555 RBC lost from the denominator, 2 parasite from the numerator)  --- material | Results / sensitivity |
| DECLARE | fields are parasite-enriched | 96.7% of an infected patient's fields carry a parasite box | Limitations; Results / stress |
| DECLARE | a checkpoint emits a query budget, not a detection count | rtdetr exactly 300 boxes on all 20 fields (the PRE-REGISTERED primary) | Methods / detectors; Results / box census |
| DECLARE | a class gains boxes after the transform | Babesia_divergens 221->250 (1.131x) | Data / transform |
| DECLARE | confidence distributions are not comparable across checkpoints | median confidence differs by 10.2x across checkpoints: rtdetr 0.0939, yolov5x 0.9528, yolov8x 0.9559 | Methods / conditions; Results / calibration |
| CAVEAT | parasites sit nearer the field centre | parasites sit nearer the field centre: median radius 0.2481 vs 0.4273; 10.6% vs 30.3% in the crop margin | Data / transform |
| CAVEAT | extreme class imbalance in the annotations | 5,048.3:1 (RBC 343,287 to T_brucei 68) | Data / annotations |
| CAVEAT | the archive carries more than one aspect ratio | 2 distinct aspect ratios: 16:9 (231), 4:3 (169) | Data / transform |

## Cap sensitivity

- arms: `max_det` 6,580 vs 3,000 on yolov5x
- 17 of 2,720 patient-rule cells changed

| rule | changed | of |
|---|---|---|
| R2 | 13 | 170 |
| R6b | 2 | 170 |
| R5 | 1 | 170 |
| B1 | 1 | 170 |

## Build audit

- 7 checks, 1 FAILED
- declarations supplied: True

- [declarations] 10 declaration(s) still hold a placeholder: ethics_source_study, ethics_present_study, consent_for_publication, funding, author_contributions, ai_use, repository_url, osf_registration, code_archive_doi, data_availability

## Macros

Every `\R{}` the manuscript may cite. A key absent here renders RED in the PDF.

```
accR0rtdetr                      30.0\%
accR0yolov5x                     55.9\%
accR0yolov8x                     54.1\%
annAfterTf                       275,240
annBase                          359,259
annParasiteAfterTf               4,507
annParasiteBase                  5,170
annRecovered                     -84,019
apportionmentInterval            the difference between the two spreads was 18.8\% (95\% bootstrap interval over patients 12.3 to 24.5 percentage points), which excludes zero
apportionmentSentence            the spread across rules (38.0\%) exceeded the spread across checkpoints (19.2\%); both are descriptive ranges over factors with different numbers of levels (10 against 3), and the median absolute pairwise difference, which does not grow with the number of levels, was 11.6\% between two rules against 18.6\% between two checkpoints
armsAnalysed                     RT-DETR, YOLOv5x and YOLOv8x
armsExcluded                     none
armsExcludedWhy                  no checkpoint was excluded
attrAgree                        0
attrAgreeChecked                 1
attrAgreeGap                     0.076000
attrCkptSpread                   19.2\%
attrCkptSpreadLogOdds            0.830
attrContrast                     18.8\%
attrContrastCi                   12.3 to 24.7
attrExcludesZero                 1
attrFitted                       1
attrInteractionChi2              284.75
attrInteractionDetected          1
attrInteractionDf                18
attrInteractionP                 $<$0.0001
attrLogOddsReported              0
attrLogOddsWhy                   the two implementations disagree by 7.60e-02 on the log-odds scale, which exceeds the tolerance; a number two independent fits cannot reproduce is not a number
attrNBoot                        2000
attrNCheckpoints                 3
attrNPatients                    170
attrNRules                       10
attrNSeparatedLevels             0
attrRuleSpread                   38.0\%
attrRuleSpreadLogOdds            1.660
attrSeparated                    0
attrSeparatedLevels              none
attributionCaveat                the marginal effects come from a patient-clustered generalised estimating equation with an exchangeable working correlation and robust standard errors; the descriptive ranges that accompany them are ranges over factors with different numbers of levels and are not variance components
attributionSentence              Within the levels surviving the yield gate and under matched post-processing, the marginal effect of the aggregation rule on patient-level accuracy exceeded the marginal effect of the detector checkpoint by 18.8 percentage points (95\% CI 12.3 to 24.7, bootstrapped over 170 patients, who each contribute an outcome to every cell). A rule-by-checkpoint interaction was detected (Wald chi-square 284.75 on 18 degrees of freedom, p = 0.0000), so the marginal effects above are averages over the other factor. These are marginal effects with an interval, not variance components, and the descriptive ranges reported beside them are ranges over factors with different numbers of levels.
aurcConf                         0.3191
aurcR0                           0.5161
aurcR4                           0.3191
bestCell                         YOLOv5x with R4
bestCellAcc                      75.3\%
bestCellIsFitted                 0
boxMatchedRatio                  1.8
boxMatchedrtdetr                 170.1
boxMatchedyolov5x                130.4
boxMatchedyolov8x                93.5
boxRawRatio                      7.0
boxRawrtdetr                     300.0
boxRawyolov5x                    2112.9
boxRawyolov8x                    849.0
boxSentence                      before suppression the busiest checkpoint emitted 7.0 times as many boxes per field as the quietest; after identical suppression the ratio was 1.8. RT-DETR emitted exactly the same number of boxes on every field, which is a fixed query budget and not a detection count
brierIso                         0.1112
brierPlatt                       0.1695
brierRaw                         0.3051
brierTemp                        0.2085
calFolds                         10
calibrationCaveat                calibration acts on the screening statistic alone. It is a monotone map on one number, so it can move the infected/uninfected boundary and cannot reorder the species; no speciation result here is attributable to it.
calibrationImproved              1
calibrationSentence              the uncalibrated screening statistic had a Brier score of 0.3051 and an expected calibration error of 0.3047 against a reference of 0.0159 for a perfectly calibrated predictor at this sample size; its calibration slope of 3.361 indicates scores that are too timid, and the best of the three cross-fitted maps (isotonic) reduced the calibration error, to 0.0468
capBinding                       no field reached the cap
capDensityBias                   +2.0\%
capDiscarded                     3.6\%
capMaxDet                        6,580
cfLooOptimism                    0.1\%
cfLooPenalty                     -0.0\%
cfOptimism                       0.1\%
cfOptimismP95                    0.6\%
cfSentence                       on a score constructed to carry no information, the best of the three cross-fitted calibrators still appeared to gain 0.1\% over the best constant predictor at 10 folds (95th centile 0.6\%); an observed fitted-rule gain must clear that before it is called an improvement
condition                        matched
confCheckpoint                   RT-DETR
confFamilySize                   1
cropModelGap                     other +6.7\%; parasite -2.3\%
ddCi                             -17.2 to 8.4
ddExtInt                         -4.6\%
ddNExternal                      60
ddNInternal                      56
ddSentence                       on speciation, the candidate's advantage over the baseline differed between internal and external centres by -4.6\% (95\% interval -17.2 to 8.4 percentage points, 56 internal against 60 external patients). Specificity cannot appear in this contrast: every uninfected smear in the cohort comes from one centre
eceIso                           0.0468
eceNull                          0.0159
ecePlatt                         0.1859
eceRaw                           0.3047
eceTemp                          0.1802
enrichmentShare                  96.7\%
errFlippedByTwo                  0.0\%
errMedianFragility               150.5
errMedianFragilityFP             207.5
errN                             119
errOvaleVivax                    6
errOvaleVivaxShare               5.0\%
errSentence                      of 119 misclassified patients, 42.9\% fell into a single category (many low confidence) and 87.4\% were called P falciparum; the median false positive would have been called correctly after removing 207.5 of its detections, and 0.0\% of them would have turned on two boxes or fewer
errTopCategory                   many low confidence
errTopCategoryShare              42.9\%
errTopPred                       P falciparum
errTopPredShare                  87.4\%
estimandSentence                 Specificity in this archive is not a site-invariant quantity: every uninfected patient in the released test set comes from one centre, which also supplied training material, so specificity is perfectly collinear with centre and with internal/external domain. This is rank deficiency, not low power: no estimator separates them and no sample size fixes it. Sensitivity is conditioned on fields selected to contain a parasite, so it is an estimate for the archive's own sampling regime and not for screening.
fieldCurveMin                    25
fieldCurveN                      87
fieldCurveSentence               over the 87 patients contributing at least 25 fields, the published rule reached 30.8\% on five fields against 32.1\% on the full subsample examined
fields10                         31.1\%
fields25                         32.1\%
fields5                          30.8\%
fittedAllDegenerate              0
fittedArms                       R10platt, R11temp, R13staged and R9iso
fittedBest                       YOLOv5x with R13staged
fittedBestAcc                    74.1\%
fittedDegenerate                 none
fittedGain                       -1.2\%
fittedSentence                   the best cross-fitted rule (R13staged on YOLOv5x) reached 74.1\% against 75.3\% for the best rule with parameters fixed in advance, a difference of -1.2\%, to be read against the 0.1\% such a procedure gains on a score carrying no information at all. No exact test is reported against any fitted arm: its parameters come from the patients it is scored on, so its discordant pairs are not exchangeable with the baseline's
fittedWarning                    no fitted arm degenerated: every fold carried both classes and was calibrated
fixedBudgetArms                  RT-DETR
foldsDegenerateIso               0
foldsDegeneratePlatt             0
foldsDegenerateTemp              0
headroomList                     RT-DETR 54, YOLOv5x 32 and YOLOv8x 34
iciIso                           0.0232
iciPlatt                         0.2049
iciRaw                           0.3079
iciTemp                          0.2038
identifiabilityNote              all 54 uninfected patients come from Montpellier, so specificity is perfectly collinear with centre; no estimator separates them and no sample size fixes it
identifiable                     0
interceptIso                     -0.077
interceptPlatt                   0.494
interceptRaw                     -13.343
interceptTemp                    -7.180
iuReject                         0
jackknifeArms                    3
jackknifeRange                   18.7 to 37.6 percentage points
jackknifeStable                  did not change
locoMaxSwing                     7.4\%
locoNCentres                     5
locoOverall                      51.7\%
locoSentence                     Holding each centre out in turn, speciation accuracy moved by at most 7.4\% from its all-centre value of 51.7\% across the 5 centres with enough infected patients to estimate it. specificity cannot appear in a leave-one-centre-out analysis: every uninfected patient comes from one centre, so holding that centre out leaves no negatives to score
nArms                            3
nArmsAnalysed                    3
nArmsExcluded                    0
nFittedArms                      4
nFittedExcluded                  4
nUninfected                      54
negativeCentres                  Montpellier
niDiff                           -3.4
niLower                          -7.5
niMargin                         5.0
niMet                            0
niStatement                      $\hat\Delta_{\mathrm{sens}} = -3.4$ percentage points, one-sided 95\% lower bound -7.5 against a non-inferiority margin of 5.0 percentage points; the bound lies outside the margin, so non-inferiority was not demonstrated
npvCohort                        92.2\%
npvp001                          100.0\%
npvp005                          99.8\%
npvp02                           99.0\%
oracle                           100.0\%
pairwiseCkpt                     18.6\%
pairwiseRule                     11.6\%
permCkptP                        $<$0.0001
permNullCkpt                     13.7\%
permNullNote                     the checkpoint null permutes each rule's values across checkpoints. No permutation null is reported for the rule factor: with one observation per cell-mean there is no permutation that removes a rule effect without also removing the values it is made of.
permNullRule                     ---
powerApproxAgrees                0
powerApproxGap                   0.0056
powerCaveat                      these are detectable effects, not observed power. Observed power is a monotone function of the p-value and would restate the test result as though it explained it.
powerCritB                       30
powerDetectableOdds              2.2
powerMinDiscordant               5
powerNDiscordant                 47
powerNiAtZero                    1.00
powerNiDetectable                0.4\%
powerRequiredN                   31
powerSensSentence                with 116 infected patients and a 5 percentage point margin, the component concludes non-inferiority with probability 1.00 when the two rules are in truth equally sensitive
powerSpecSentence                with 47 discordant pairs among 54 uninfected patients, a one-sided exact test rejects only if at least 30 of them favour the candidate
ppvCohort                        94.1\%
ppvp001                          7.0\%
ppvp001Ci                        4.1 to 15.2
ppvp005                          28.2\%
ppvp005Ci                        18.3 to 48.2
ppvp02                           65.1\%
ppvp02Ci                         51.6 to 81.6
primaryAlternative               greater
primaryB                         47
primaryC                         0
primaryFailed                    sensitivity non inferior
primaryP                         $<$0.0001
primaryVerdict                   superiority on specificity was demonstrated (exact $p$ = $<$0.0001) and non-inferiority of sensitivity was not demonstrated, so the intersection--union primary endpoint was not established
provenance                       cache test/test, mag 3.0.0 build 8d3140ff57, post-processing matched, 3 checkpoints (rtdetr, yolov5x, yolov8x) [e170b0be+6e6f8574+0c5b8ff2], 170 patients [7026a3f0]
pvCohortPrevalence               68.2\%
pvScope                          among uninfected patients from the Montpellier cohort of this archive, under the reconstructed pipeline
pvSentence                       At an assumed prevalence of 1\%, the positive predictive value was 7.0\% and the negative predictive value 100.0\%; at this cohort's own 68.2\% prevalence the positive predictive value was 94.1\%. Predictive values do not transport between settings, and the cohort figure is a referral-centre quantity. Among uninfected patients from the montpellier cohort of this archive, under the reconstructed pipeline.
reconDirection                   below
reconN                           105
reconOK                          0
reconPublished                   135
reconTotal                       170
reconVerdict                     not reconstructible from the released artefacts
reconWhere                       sensitivity 99.1\%; specificity 74.1\%
reconstructionShortfall          30 patients below
referred8R0                      34
referred8R4                      34
referred95R0                     9
referred95R4                     9
referred9R0                      17
referred9R4                      17
risk8R0                          69.1\%
risk8R4                          43.4\%
risk95R0                         70.8\%
risk95R4                         38.5\%
risk9R0                          72.5\%
risk9R4                          40.5\%
riskConfCov90                    40.5\% with 17 patients referred
ruleExceedsNull                  was not compared against a permutation null, which this design does not admit for the rule factor
ruleOverCkpt                     1
scopeSensitivity                 among infected patients, when every examined field is known to contain a parasite
scopeSpecificity                 among uninfected patients from the Montpellier cohort of this archive, under the reconstructed pipeline
scopeStillHolds                  1
selAgree                         ---
selAltCheckpoint                 RT-DETR
selSentence                      the pre-registered criterion chose the checkpoint on which the published rule leaves the most room to improve. That criterion is not level-preserving --- headroom contains the count the test statistic is built from --- and a criterion that is, maximum discordance, selects the same checkpoint, so the inflation cannot have affected this result
selSizeDegenerate                0
selSizeDiscordance               3.37\%
selSizeFixed                     0.00\%
selSizeHeadroom                  0.00\%
selSizeSentence                  at these arms the discordance criterion had the largest size (3.37\% against a nominal 5\%); selection by discordance held its level, as the conditional argument requires
selectionRule                    declared
selectiveCaveat                  the coverage threshold is taken by rank rather than by quantile value: dozens of patients sit at exactly zero confidence and no quantile separates them, which in the predecessor produced a reported risk at 90\% coverage that was the full-cohort risk with zero patients referred.
selectiveSentence                referring the 17 least confident patients (10\% of the cohort) left a risk of 72.5\% among those still answered automatically, against an area under the risk--coverage curve of 0.5161 for the published rule and 0.3191 for the counting rule. A lower area is better, and the comparison is meaningful because both rules are ranked by the same confidence
sensConfBase                     100.0\%
sensConfNew                      96.6\%
sensR0rtdetr                     100.0\%
sensR0yolov5x                    100.0\%
sensR0yolov8x                    100.0\%
slopeIso                         0.566
slopePlatt                       0.348
slopeRaw                         3.361
slopeTemp                        8.990
specBrier                        0.6445
specBrierFormula                 BS = mean\_i sum\_k (p\_ik - y\_ik)^2, range [0, 2]
specCalN                         116
specCalNote                      0 of 116 infected patients carried no parasite evidence and therefore no posterior; they are excluded from this analysis and counted here rather than given a uniform posterior, which would assert equal support where there is none
specCalSentence                  Among the 116 infected patients carrying any parasite evidence, the species posterior had a multiclass Brier score of 0.6445 (BS = mean\_i sum\_k (p\_ik - y\_ik)^2, range [0, 2]) and its top label was correct for 44.0\%. This is reported separately from the infection calibration above and is never pooled with it: the two are different questions on different denominators.
specConfBase                     0.0\%
specConfNew                      87.0\%
specDelta                        87.0\%
specDeltaCi                      77.8 to 94.4
specMeanTopProb                  0.5264
specR0rtdetr                     0/54 (0.0\%)
specR0yolov5x                    22/54 (40.7\%)
specR0yolov8x                    20/54 (37.0\%)
specTopAccuracy                  44.0\%
specUninfectedMass               none: the posterior is over the parasite classes only, conditional on infection, so no mass is assigned to uninfected
specificityIdentifiable          0
specificityRequiredForm          reduced false-positive calls in the Montpellier-negative subset of this archive
specificityWhyNot                every uninfected patient in the released test set comes from one centre, which also supplied training material, so specificity is perfectly collinear with centre and with internal/external domain. This is rank deficiency, not low power: no estimator separates them and no sample size fixes it
spreadCkpt                       19.2\%
spreadDiff                       18.8\%
spreadDiffCi                     12.3 to 24.5
spreadDiffExcludesZero           1
spreadRule                       38.0\%
stressDonorMismatch              105
stressInverted                   0
stressMinTau                     1.00
stressNDonorFields               1,692
stressRates                      1, 0.5, 0.25 and 0.1
stressSensR0                     100.0\% at pi=1 to 100.0\% at pi=0.1
stressSensR1                     98.3\% at pi=1 to 93.2\% at pi=0.1
stressSensR4                     96.6\% at pi=1 to 75.8\% at pi=0.1
stressSensR5                     88.8\% at pi=1 to 0.0\% at pi=0.1
stressSensR6                     100.0\% at pi=1 to 100.0\% at pi=0.1
stressSentence                   Diluting each infected patient's fields with parasite-free fields down to a positive-field rate of 0.1, holding the field count and the detector cache fixed, the ordering of the rules was preserved (minimum Kendall tau 1.00 against the undiluted ordering); the best-performing rule was unchanged. This is a sensitivity analysis under a stated resampling model, not an estimate of screening performance: the donor fields come from a different patient, and for 105 of 116 infected patients from a different centre.
stressStable                     1
stressTopChanges                 0
stressTopRules                   R0
sweepAnyReproduces               0
sweepCheckpoint                  RT-DETR
sweepClosest                     R2 at theta=0.1 under matched
sweepClosestGap                  16
sweepClosestN                    119/170
sweepHits                        0
sweepN                           276
sweepSentence                    across 276 configurations spanning 9 rules, 3 post-processing conditions and the declared threshold grid, 0 landed within 5 of the published 135/170; the closest was R2 at theta=0.1 under matched, scoring 119/170; this is a post hoc sweep and the configurations it names were selected by their scores, so none of these accuracies estimates out-of-sample performance
tfBaseSet                        test
tfFieldsBase                     4,508
tfFieldsZoom                     4,508
tfKept                           76.6\%
tfMeasured                       1
tfOtherKept                      76.5\%
tfParasiteKept                   87.2\%
tfSentence                       Counting annotations in both released label trees, the test-zoom tree retained 87.2\% of the 5,170 parasite boxes and 76.6\% of the 359,259 boxes overall across 4,508 fields. This is a direct count, not an inference from the images: consistent with a 4:3 to 16:9 crop of the field margins: all-box retention sits at the 75\% a uniform crop preserves, while parasite boxes survive preferentially, as expected when parasites are centred by the operator.
tfVerdict                        consistent with a 4:3 to 16:9 crop of the field margins: all-box retention sits at the 75\% a uniform crop preserves, while parasite boxes survive preferentially, as expected when parasites are centred by the operator
tfZoomSet                        test-zoom
thinSpeciesList                  Babesia\_divergens (3), T\_brucei (3)
trivial                          31.8\%
uninfectedCentreList             Montpellier
uninfectedCentres                Montpellier
wcBestCell                       yolov5x:R4
wcNull                           6.6\%
wcObserved                       16.6\%
wcP                              0.0005
wcSentence                       the best of 42 cells stands 16.6 percentage points above the mean cell; under a null in which no cell is better than any other, and with each patient's difficulty held fixed, that gap is 6.6 points on average and exceeds the observed gap in 0.0\% of replicates
wcShrunkBest                     68.7\%
```
