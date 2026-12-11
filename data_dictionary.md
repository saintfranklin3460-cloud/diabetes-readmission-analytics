# Data Dictionary (v0.1, preliminary)

**Source:** Diabetes 130-US Hospitals for Years 1999-2008, UCI Machine Learning Repository, ID 296 (Clore et al., 2014). Licence: CC BY 4.0.
**Files:** `diabetic_data.csv` (101,766 encounters, 50 columns incl. two IDs and the target) and `IDS_mapping.csv` (lookup for the three `*_id` fields).
**Status:** Written from the UCI documentation before profiling. Missingness figures and value sets are confirmed in Sprint 1 (Module 3). In the raw CSV, missing values appear as `?`.

| Field | Type | Role | Description | Fairness / privacy note |
|---|---|---|---|---|
| encounter_id | ID | Key | Unique encounter identifier | Drop from features |
| patient_nbr | ID | Group key | Unique patient identifier; used only for patient-level train/test splits | Drop from features; never link externally |
| race | Categorical | Audit attribute | Caucasian, African American, Hispanic, Asian, Other | Protected; excluded from model inputs, used for audit |
| gender | Categorical | Audit attribute | Male, Female, Unknown/Invalid | Protected; audit only |
| age | Ordinal | Feature + audit | 10-year bands, [0-10) to [90-100) | Protected; regrouped for audit (e.g. <30, 30-59, 60+) |
| weight | Categorical | Candidate feature | Weight band | Expected to be almost entirely missing; likely dropped |
| admission_type_id | Categorical | Feature | Emergency, urgent, elective, etc. (see IDS_mapping) | Check as proxy |
| discharge_disposition_id | Categorical | Feature | Discharge destination (home, facility, expired, etc.) | Exclude expired/hospice from cohort |
| admission_source_id | Categorical | Feature | Referral, emergency room, transfer, etc. | Check as proxy |
| time_in_hospital | Integer | Feature | Days from admission to discharge (1-14) | |
| payer_code | Categorical | Candidate feature | Payer type | Possible socioeconomic proxy; test before use |
| medical_specialty | Categorical | Candidate feature | Admitting physician specialty | High missingness expected |
| num_lab_procedures | Integer | Feature | Lab tests during encounter | |
| num_procedures | Integer | Feature | Non-lab procedures during encounter | |
| num_medications | Integer | Feature | Distinct medications administered | |
| number_outpatient | Integer | Feature | Outpatient visits in prior year | |
| number_emergency | Integer | Feature | Emergency visits in prior year | |
| number_inpatient | Integer | Feature | Inpatient visits in prior year | |
| diag_1, diag_2, diag_3 | Categorical | Feature | Primary, secondary, additional diagnoses (ICD-9 codes) | Group into clinical categories |
| number_diagnoses | Integer | Feature | Diagnoses entered for the encounter | |
| max_glu_serum | Categorical | Feature | Serum glucose result category | "None" means not measured |
| A1Cresult | Categorical | Feature | HbA1c result category | "None" means not measured |
| 23 medication fields | Categorical | Feature | metformin, repaglinide, nateglinide, chlorpropamide, glimepiride, acetohexamide, glipizide, glyburide, tolbutamide, pioglitazone, rosiglitazone, acarbose, miglitol, troglitazone, tolazamide, examide, citoglipton, insulin, glyburide-metformin, glipizide-metformin, glimepiride-pioglitazone, metformin-rosiglitazone, metformin-pioglitazone. Values: No, Steady, Up, Down | Very sparse fields may be dropped |
| change | Categorical | Feature | Whether diabetes medication was changed | |
| diabetesMed | Categorical | Feature | Whether any diabetes medication was prescribed | |
| readmitted | Categorical | **Target** | `<30`, `>30`, `NO`. Converted to binary: `<30` = 1, otherwise 0 | Label bias risk: reflects access to care (Module 1, risk E2) |

## Reference
Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US hospitals for years 1999-2008* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J
