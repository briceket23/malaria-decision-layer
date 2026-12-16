# EDA --- what the archive says

Archive: `D:\malariaaggregation\malaria_france_data_set\Plasmodium-v1.zip\Plasmodium-v1`  
`mag` 3.0.0 build 8d3140ff57  
Generated 2026-09-01T18:34:06+00:00

## Identifiability (Proposition 5)

- 170 patients: 116 infected, 54 uninfected
- uninfected centres: Montpellier
- specificity separable from centre: **False**

> Specificity and site are perfectly collinear. This is rank deficiency, not low power: no sample size fixes it and no estimator recovers the separated effects.

## Annotations

- 359,259 boxes, 79.8/field

| class | boxes |
|---|---|
| RBC | 343,287 |
| platelet | 10,384 |
| P_falciparum | 2,965 |
| P_vivax | 706 |
| P_ovale | 696 |
| P_malariae | 514 |
| WBC | 418 |
| Babesia_divergens | 221 |
| T_brucei | 68 |

## Geometry and the transform

- median radius: parasite 0.2481, blood 0.4273
- crop predicts retention: parasite 0.8944, blood 0.6972
- measured retention: parasite 0.8717601547388781, blood 0.7645902583813674

### Classes that gained boxes

A crop removes boxes; it cannot add one.

| class | base | after | ratio |
|---|---|---|---|
| Babesia_divergens | 221 | 250 | 1.131 |

## Enrichment

- 96.7% of an infected patient's fields carry a parasite box
- over 116 of 116 infected smears that carry a label file

## Figures

- `fields_per_smear.png`
- `class_balance.png`
- `centre_distance_by_class.png`
- `boxes_per_field.png`
- `box_area_by_class.png`
- `crop_model_fit.png`
- `cohort_by_centre.png`
