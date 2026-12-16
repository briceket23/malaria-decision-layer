# GEE reproducibility diagnostics

This report is a diagnostic re-analysis of the saved patient-level prediction tables. It does not overwrite the frozen model outputs.

## Interpretation

The hand-written Fisher-scoring estimator uses an independence working mean. Its comparison with an exchangeable GEE on the non-saturated additive model is not a like-for-like cross-check. A valid independent implementation comparison is the statsmodels independence GEE versus the hand estimator. The full interaction model includes one parameterised mean for every rule-by-checkpoint cell; its interaction statistic is also checked under both working correlations.

## results

- Patients/clusters: 170 / 170
- Repeated observations: 5100 (30–30 per patient)
- Additive design: 5100 × 12, rank 12, condition number 12.0693
- Full interaction design: 5100 × 30, rank 30, condition number 40.7104
- Additive exchangeable vs independence max |Δβ|: 0.0760000251
- Additive hand Fisher vs independence GEE max |Δβ|: 5.09021714e-10
- Additive hand Fisher vs exchangeable GEE max |Δβ|: 0.0760000247
- Full interaction β max |Δβ| (exchangeable vs independence): 2.44249065e-15
- Full interaction robust Wald: exchangeable χ²(18)=284.753, p=6.51079e-50; independence χ²(18)=284.753, p=6.51079e-50
- Bias-reduced covariance sensitivity: exchangeable χ²(18)=281.413, p=3.14957e-49; independence χ²(18)=281.413, p=3.14957e-49
- Separated rule×checkpoint cells: 0; minimum successes/failures per cell: 43/42
- Prediction SHA-256: `ebe2947c18f86672431ff0bd5df114572e81b797f5386ff00cef1434d34901e0`
- Interaction ontology sensitivities:
  - six_parasite_classes: exchangeable robust Wald χ²(18)=284.753, p=6.51079e-50; independence p=6.51079e-50; separated cells=0
  - source_five_merge_ovale_vivax: exchangeable robust Wald χ²(18)=271.044, p=4.1725e-47; independence p=4.1725e-47; separated cells=0

## results_source

- Patients/clusters: 170 / 170
- Repeated observations: 5100 (30–30 per patient)
- Additive design: 5100 × 12, rank 12, condition number 12.0693
- Full interaction design: 5100 × 30, rank 30, condition number 40.7104
- Additive exchangeable vs independence max |Δβ|: 0.0132249386
- Additive hand Fisher vs independence GEE max |Δβ|: 2.60851785e-10
- Additive hand Fisher vs exchangeable GEE max |Δβ|: 0.0132249385
- Full interaction β max |Δβ| (exchangeable vs independence): 1.7069679e-14
- Full interaction robust Wald: exchangeable χ²(18)=31.6253, p=0.0243412; independence χ²(18)=31.6253, p=0.0243412
- Bias-reduced covariance sensitivity: exchangeable χ²(18)=31.2543, p=0.0268966; independence χ²(18)=31.2543, p=0.0268966
- Separated rule×checkpoint cells: 0; minimum successes/failures per cell: 58/40
- Prediction SHA-256: `0975540758c27c4fbb2c0d08a13afa133d5d2ca9ab0d4c4070285a934308ee93`
- Interaction ontology sensitivities:
  - six_parasite_classes: exchangeable robust Wald χ²(18)=31.6253, p=0.0243412; independence p=0.0243412; separated cells=0
  - source_five_merge_ovale_vivax: exchangeable robust Wald χ²(18)=26.7428, p=0.0839469; independence p=0.0839469; separated cells=0

## results_cap3000

- Patients/clusters: 170 / 170
- Repeated observations: 5100 (30–30 per patient)
- Additive design: 5100 × 12, rank 12, condition number 12.0693
- Full interaction design: 5100 × 30, rank 30, condition number 40.7104
- Additive exchangeable vs independence max |Δβ|: 0.0766487837
- Additive hand Fisher vs independence GEE max |Δβ|: 5.13412424e-10
- Additive hand Fisher vs exchangeable GEE max |Δβ|: 0.0766487833
- Full interaction β max |Δβ| (exchangeable vs independence): 1.09912079e-14
- Full interaction robust Wald: exchangeable χ²(18)=280.576, p=4.67264e-49; independence χ²(18)=280.576, p=4.67264e-49
- Bias-reduced covariance sensitivity: exchangeable χ²(18)=277.285, p=2.2057e-48; independence χ²(18)=277.285, p=2.2057e-48
- Separated rule×checkpoint cells: 0; minimum successes/failures per cell: 43/42
- Prediction SHA-256: `7ccf4781da4c41d71a0c9005f2a3317fb987ada23ebe49ae8fc8b82be803a24a`
- Interaction ontology sensitivities:
  - six_parasite_classes: exchangeable robust Wald χ²(18)=280.576, p=4.67264e-49; independence p=4.67264e-49; separated cells=0
  - source_five_merge_ovale_vivax: exchangeable robust Wald χ²(18)=270.938, p=4.38603e-47; independence p=4.38603e-47; separated cells=0

## Scope

These estimates are conditional on the supplied cohort, patient-level calls, selected rule set, and saved result directory. They do not establish diagnostic utility or external validity. The interaction test is retained as a model-based association within this enriched archive, not a clinical claim.
