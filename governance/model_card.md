# Model Card: Diabetes 30-Day Readmission Risk Model

## Model Details

- Model name: `readmission_risk_model`
- Model type: balanced logistic regression with preprocessing pipeline
- Version: `1`
- MLflow run: `c27e703eaa5343369b0ccc18083aa4de`
- Registry alias: `champion`
- Training date: 2026-12-20T02:54:42.827658+00:00
- Framework: scikit-learn `1.5.2`, joblib `1.4.2`
- Owner: Data Science / Model Governance
- Status: research prototype; not approved for clinical deployment

## Intended Use

Research-only estimation of 30-day hospital readmission risk for diabetic
patients represented by the historical 1999-2008 U.S. hospital dataset.
Predictions may support retrospective model validation and human-review
workflows. The API is decision support only.

## Out of Scope

- Clinical diagnosis or treatment decisions
- Individualized care recommendations
- External populations or hospitals
- Deployment without prospective validation, calibration, and governance review
- Counterfactuals as causal or safe treatment plans

## Training Data

- Module 3 parquet: `data/processed/readmission_clean.parquet`
- 69,987 index encounters after first-encounter-per-patient processing
- 59 source columns; identifier pseudonyms and post-discharge/leakage columns
  were removed
- Positive target rate: approximately 8.98%
- Protected attributes available for audit: race, gender, and age bracket
- Race and gender were excluded from the selected model features

## Factors

- Race, gender, and age remain available for fairness evaluation
- Age is retained as an ordinal clinical predictor
- Race and gender exclusion does not guarantee fairness because proxies may remain
- The data is historical and may reflect institutional, demographic, or
  documentation biases

## Quantitative Metrics

| Metric | Test value | 95% bootstrap CI |
|---|---:|---:|
| accuracy | 0.8087 | [0.8008, 0.8165] |
| precision | 0.1526 | [0.1352, 0.1699] |
| recall | 0.2481 | [0.2204, 0.2781] |
| f1 | 0.1890 | [0.1684, 0.2099] |
| roc_auc | 0.6224 | [0.6040, 0.6414] |
| pr_auc | 0.1454 | [0.1309, 0.1627] |
| brier | 0.2359 | [0.2341, 0.2380] |

- Selected threshold: `0.5848`
- Validation F-beta (beta=2): `0.2263`
- Minimum precision policy: `0.1500`
- Selected-threshold recall: `0.2481`
- Selected-threshold workload: `15.4220` patients flagged per 100 discharges

Recall target threshold:
- Threshold: `0.4612`
- Precision: `0.1143`
- Recall: `0.7010`
- Workload: `55.1057` patients flagged per 100 discharges

Provisional Module 2 targets:
- ROC-AUC >= 0.75: **not met**
- Recall >= 0.70: **not met**

## Baselines

| Baseline | Accuracy | Precision | Recall | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| dummy_most_frequent | 0.9102 | 0.0000 | 0.0000 | 0.5000 | 0.0898 |
| dummy_stratified | 0.8389 | 0.0872 | 0.0838 | 0.4986 | 0.0896 |

## Evaluation Data

- Fixed 70/15/15 stratified train/validation/test split
- Seed 42
- Held-out test sample: 10,499 encounters
- Held-out positive rate: 8.98%
- Test set was evaluated once after validation threshold selection

## Fairness

| Attribute | DP ratio | Equalized-odds difference | Disparate-impact flag |
|---|---:|---:|---|
| race | 0.6099 | 0.3158 | yes |
| gender | 0.9199 | 0.0372 | no |
| age | 0.0000 | 0.4138 | yes |

Race and age showed breaches under the documented tolerances. Race × gender
intersection metrics were reported only for cells with at least 500 records;
Asian female/male and other small cells remain low confidence.

Mitigation:
- Applied: yes
- Method: Fairlearn ThresholdOptimizer with equalized-odds constraints
- The mitigated method requires race at inference time
- Accuracy changed -0.082 and recall changed +0.137 on validation
- Race disparate-impact ratio changed 0.627 to 0.685
- Race equalized-odds difference changed 0.316 to 0.238
- Residual disparities remain; the mitigated model is not approved

## Explainability

- Top aggregate SHAP features: `diag_1_group`, `age`, `time_in_hospital`
- SHAP is behavioral and does not establish clinical causation
- LIME and local SHAP outputs cover true-positive, false-negative,
  false-positive, and true-negative cases
- DiCE found 0 feasible counterfactuals under the bounded
  num_medications/medication_change_count constraints

## Sensitivity

- 45 validation perturbation runs across seeds 42, 43, 44, 45, 46
- 20% missingness showed the largest observed recall degradation
- Numeric perturbations and Gaussian noise showed relatively small mean
  ROC-AUC changes

## Ethical Considerations

- Use can perpetuate historical allocation, documentation, or care disparities
- Small groups and missingness can produce unstable estimates
- Protected attributes may be proxy-bearing even if excluded from features
- The model has no external validation

## Caveats and Recommendations

- The provisional ROC-AUC and recall targets were not met
- Accuracy is misleading at the 8.98% positive rate
- External prospective validation is required before clinical use
- Human review is mandatory
- Residual fairness disparities should block automatic or unsupervised use

## Limitations

- Historical 1999-2008 U.S. hospital data
- One index encounter per patient
- No external validation
- Low-confidence Asian, Hispanic, Other, and extreme-age subgroups
- Small or no feasible counterfactual set
- ONNX export is deferred

## Monitoring

- PSI and KS drift for training-to-batch feature distributions
- Prediction and calibration drift
- Subgroup recall, false-positive rate, and selection-rate tracking
- Retraining review when acceptance or data-quality thresholds breach
