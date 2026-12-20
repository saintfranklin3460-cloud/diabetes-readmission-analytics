# Module 4 Monitoring and Acceptance Plan

## Acceptance Criteria

This prototype is not approved for clinical deployment. Any later promotion must
demonstrate:

| Criterion | Threshold |
|---|---:|
| Held-out ROC-AUC | >= 0.75 |
| Held-out recall at selected threshold | >= 0.70 |
| Held-out PR-AUC | Maintained above the best baseline and reviewed with ROC-AUC |
| Minimum validation precision | >= 0.15 |
| Calibration | Brier score and calibration curve reviewed; no documented threshold |
| Disparate-impact ratio | >= 0.80 for adequately sized groups |
| Equalized-odds difference | <= 0.10 |
| Small-group reporting | n < 500 marked low confidence |

Current actual held-out result: ROC-AUC 0.6224 and recall 0.2481 at threshold
0.5848. Both provisional Module 2 targets were missed. The threshold needed for
70% recall on validation flagged approximately 55 patients per 100 discharges,
with 11.4% precision.

## Monitoring Signals

### Input drift

- PSI per numeric and categorical feature using `src/models/monitoring.py`
- KS statistic for numeric features
- New-category and missingness counts
- Alert: PSI >= 0.25 for review and data-quality investigation
- Warning: 0.10 <= PSI < 0.25
- Data-quality failure: null, range, schema, or allowed-category failures

### Prediction and performance drift

- Daily/weekly risk-distribution PSI
- Mean predicted probability and high-risk workload
- Recall and precision when outcomes become available
- Calibration slope/intercept and Brier score
- Subgroup recall, false-positive rate, and selection rate
- Human-review queue volume and override rate

### Fairness alerts

- Disparate-impact ratio below 0.80
- Equalized-odds difference above 0.10
- Selection-rate change beyond a preapproved absolute 0.05
- Subgroup recall change beyond 0.10
- Small groups remain n < 500 and low confidence

## Retraining Triggers

Initiate governance review and retraining evaluation if any of:

- ROC-AUC or recall falls below acceptance thresholds
- Input PSI >= 0.25 in a top-SHAP or high-drift feature
- Calibration error worsens materially
- A fairness tolerance is breached
- Missingness or category drift indicates pipeline or source change
- The held-out/outcome-label delay reveals severe population shift

## Operational Controls

- No automated clinical action without prospective validation
- Human review is required for every risk output
- No identifiers or feature values in API logs
- Model predictions are logged only with timestamp, model version, status, and risk band
- Registry champion changes require repeatable validation and approval
