# Module 4 Methodology

## Data and Unit of Analysis

The modeling input is `data/processed/readmission_clean.parquet`, containing
69,987 rows and 59 columns after Module 3 first-encounter-per-patient processing.
The target is `readmit_30d`: 1 for readmission within 30 days and 0 otherwise.
The positive rate is approximately 8.98%.

## Leakage and Feature Audit

Pseudonym identifiers were excluded: `enc_pseudo_id` and `pat_pseudo_id`.
Constant or post-discharge/duplicate fields removed include `glucose_tested`,
`a1c_tested`, `discharge_disposition_id`, `age_midpoint`, mapping columns,
and mapped-description columns. `glucose_tested` was logged specifically as a
constant column.

A single-feature AUC scan found no feature above 0.90. The report confirms that
no ID-column markers remain in the modeling feature list.

## Split Protocol

- Seed: 42
- Train: 70%
- Validation: 15%
- Test: 15%
- Stratified target split
- Stratified 5-fold CV inside the training partition
- Split indices saved to `models/split_indices.json`
- The test partition was evaluated once after validation-only threshold selection

## Protected Attributes

Race and gender were excluded from the selected model. Age was retained as an
ordinal clinical predictor. Protected attributes remain available for separate
fairness evaluation. Excluding race or gender does not remove proxies.

## Imbalance and Tuning

Class weighting was compared with SMOTE inside CV pipelines. Logistic regression,
random forest, and XGBoost tuning was configured with average precision scoring
because the target is highly imbalanced and PR-AUC is more informative than
accuracy. The selected validation-scoped run was the completed logistic
regression class-weight configuration with validation PR-AUC 0.1413.

## Threshold Policy

The validation threshold was selected by F-beta with beta=2 subject to minimum
precision 0.15. The selected threshold was 0.5848. The threshold needed to reach
approximately 70% recall on validation was 0.4612, with 11.43% precision and
approximately 55 patients flagged per 100 discharges.

## Derived Features

Derived features include `active_diabetes_medication_count`,
`medication_change_count`, `payer_code_missing`,
`medical_specialty_missing`, and `total_prior_visits`. Diagnosis codes were
mapped to broad clinical groups. Length of stay is not treated as actionable
post-discharge for counterfactual analysis.

## Fairness

The validation assessment used Fairlearn MetricFrame for race, gender, age, and
eligible race × gender intersections. n=500 was the reporting floor for
intersectional and low-confidence labels. Documented breach tolerances were
disparate-impact ratio below 0.80 and equalized-odds difference above 0.10.

Module 2 findings carried forward:

- Race base-rate ratio: 0.748
- Age base-rate ratio: 0.182
- Asian female count: approximately 247
- Asian male count: approximately 241

## Assumptions

- Pseudonymized encounter identifiers are not modeling features.
- Post-discharge disposition and exact source mapping are excluded.
- Race and gender exclusion is used for the Stage 3 selected model.
- Fairness mitigation is validation-only and does not retouch the test set.
- Demographic parity is reported but is not automatically a clinical objective.
- Historical missingness is imputed only inside the training pipeline.
- Counterfactuals are model-based scenarios, not causal treatment recommendations.
