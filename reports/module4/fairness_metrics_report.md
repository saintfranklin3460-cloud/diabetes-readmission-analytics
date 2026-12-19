# Module 4 Fairness Metrics Report

- Assessment partition: **validation**
- Model run: `c27e703eaa5343369b0ccc18083aa4de`
- Decision threshold: 0.585
- Protected attributes in selected model features: **No**
- Patient-level records included: **No**

Fairness results are measured on validation data. No fairness threshold was tuned or evaluated on the held-out test partition.

## Group-level summary

| Attribute | DP difference | DP ratio | Equalized-odds difference | Equal-opportunity difference | Disparate-impact ratio |
|---|---:|---:|---:|---:|---:|
| race | 0.064 | 0.610 | 0.316 | 0.316 | 0.610 |
| gender | 0.013 | 0.920 | 0.037 | 0.037 | 0.920 |
| age | 0.350 | 0.000 | 0.414 | 0.414 | 0.000 |
Overall disparity summaries include all observed groups; groups below n=500 are marked low confidence, so ratios or gaps driven by those groups should not be over-interpreted.

## race subgroup metrics

| Group | Count | Base rate | Selection rate | Recall | Precision | FPR | Confidence |
|---|---:|---:|---:|---:|---:|---:|---|
| AfricanAmerican | 1879 | 0.092 | 0.126 | 0.208 | 0.152 | 0.118 | standard |
| Asian | 74 | 0.081 | 0.135 | 0.167 | 0.100 | 0.132 | low confidence |
| Caucasian | 7911 | 0.092 | 0.163 | 0.276 | 0.155 | 0.152 | standard |
| Hispanic | 222 | 0.086 | 0.131 | 0.316 | 0.207 | 0.113 | low confidence |
| Other | 161 | 0.043 | 0.161 | 0.143 | 0.038 | 0.162 | low confidence |
| Unknown | 251 | 0.056 | 0.100 | 0.000 | 0.000 | 0.105 | low confidence |
Group confidence intervals are percentile 95% bootstrap intervals; 500 resamples were used. Groups below n=500 are marked low confidence.

## gender subgroup metrics

| Group | Count | Base rate | Selection rate | Recall | Precision | FPR | Confidence |
|---|---:|---:|---:|---:|---:|---:|---|
| Female | 5586 | 0.087 | 0.160 | 0.241 | 0.131 | 0.153 | standard |
| Male | 4912 | 0.093 | 0.147 | 0.278 | 0.175 | 0.134 | standard |
Group confidence intervals are percentile 95% bootstrap intervals; 500 resamples were used. Groups below n=500 are marked low confidence.

## age subgroup metrics

| Group | Count | Base rate | Selection rate | Recall | Precision | FPR | Confidence |
|---|---:|---:|---:|---:|---:|---:|---|
| [0-10) | 26 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | low confidence |
| [10-20) | 74 | 0.041 | 0.027 | 0.333 | 0.500 | 0.014 | low confidence |
| [20-30) | 164 | 0.098 | 0.049 | 0.250 | 0.500 | 0.027 | low confidence |
| [30-40) | 418 | 0.053 | 0.050 | 0.273 | 0.286 | 0.038 | low confidence |
| [40-50) | 1044 | 0.061 | 0.057 | 0.125 | 0.133 | 0.053 | standard |
| [50-60) | 1834 | 0.069 | 0.090 | 0.183 | 0.139 | 0.083 | standard |
| [60-70) | 2359 | 0.088 | 0.126 | 0.207 | 0.145 | 0.118 | standard |
| [70-80) | 2618 | 0.112 | 0.204 | 0.290 | 0.159 | 0.194 | standard |
| [80-90) | 1724 | 0.106 | 0.260 | 0.341 | 0.138 | 0.250 | standard |
| [90-100) | 237 | 0.122 | 0.350 | 0.414 | 0.145 | 0.341 | low confidence |
Group confidence intervals are percentile 95% bootstrap intervals; 500 resamples were used. Groups below n=500 are marked low confidence.

## Race × gender intersections

Metrics include only cells with n ≥ 500.

| Group | Count | Selection rate | Recall | Precision | FPR | Confidence |
|---|---:|---:|---:|---:|---:|---|
| AfricanAmerican / Female | 1148 | 0.127 | 0.186 | 0.130 | 0.121 | standard |
| AfricanAmerican / Male | 731 | 0.124 | 0.239 | 0.187 | 0.112 | standard |
| Caucasian / Female | 4057 | 0.173 | 0.267 | 0.139 | 0.163 | standard |
| Caucasian / Male | 3854 | 0.154 | 0.285 | 0.174 | 0.140 | standard |

Cells below n=500 (low confidence; not interpreted):

- Unknown / Female: n=134
- Hispanic / Female: n=132
- Unknown / Male: n=117
- Hispanic / Male: n=90
- Other / Male: n=89
- Other / Female: n=72
- Asian / Female: n=43
- Asian / Male: n=31

## Mitigation

Documented breaches: race: disparate impact ratio below 0.80, race: equalized odds difference above 0.10, age: disparate impact ratio below 0.80, age: equalized odds difference above 0.10, race_x_gender: disparate impact ratio below 0.80.

Fairlearn ThresholdOptimizer with equalized-odds constraints was calibrated using a held-out slice of the training partition and evaluated on validation data. The before/after table is written to `reports/module4/metrics/mitigation_comparison.csv`.

The mitigated predictor requires race at inference time for group-specific post-processing; this protected-attribute use requires governance and policy review.

| Model | Accuracy | Precision | Recall | Selection rate | DP ratio | EO difference |
|---|---:|---:|---:|---:|---:|---:|
| unmitigated_refit | 0.802 | 0.154 | 0.267 | 0.156 | 0.627 | 0.316 |
| threshold_optimizer_equalized_odds | 0.720 | 0.138 | 0.404 | 0.263 | 0.685 | 0.238 |
Compared with the same refitted base estimator, mitigation changed accuracy by -0.082 and recall by +0.137; race DP ratio changed from 0.627 to 0.685, and equalized-odds difference from 0.316 to 0.238. These are validation-only estimates.
Residual breaches remain after mitigation: race disparate impact ratio remains below 0.80, race equalized-odds difference remains above 0.10.

## Interpretation and limitations

Demographic parity is not automatically the appropriate clinical objective: readmission base rates differ by group, and equal selection rates can conceal clinically important differences. Module 2 reported race base-rate ratio 0.748 and age ratio 0.182; small Asian female/male cells (~247/~241 in the source audit) remain low-confidence groups. Excluding race and gender from model features does not remove proxy information. Fairness metrics are descriptive and do not establish causality or clinical suitability.

Research-only: retain both versions for study, but do not deploy clinically. ThresholdOptimizer modestly improved race fairness and raised recall at a substantial accuracy cost; residual fairness breaches remain, and the post-processor requires race at inference. The selected model missed provisional performance targets and has no external validation.
