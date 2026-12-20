# Data Dictionary

**Source:** UCI Diabetes 130-US Hospitals for Years 1999-2008.
**Raw files:** `diabetic_data.csv` (101,766 encounters, 50 columns) and
`IDs_mapping.csv` (admission, discharge, and source ID labels).
**Processed file:** `data/processed/readmission_clean.csv`
and `readmission_clean.parquet`.

## Module 4 Modeling Note

The modeling matrix removes pseudonym identifiers, `glucose_tested`,
`a1c_tested`, discharge-disposition details, mapping artifacts, and
mapped-description columns. Race and gender are retained in the sensitive-data
frame for fairness auditing but excluded from the selected protected-excluded
model features. Age remains a clinical ordinal feature.

| Field | Type | Role | Source | Transformation | Sensitivity |
|---|---|---|---|---|---|
| enc_pseudo_id | String | Key | encounter_id | Salted SHA-256 pseudonym | Restricted pseudonymous |
| pat_pseudo_id | String | Group key | patient_nbr | Salted SHA-256 pseudonym; original excluded | Restricted pseudonymous |
| race | Categorical | Fairness audit | race | `?`/missing grouped to Unknown; rare categories to Other | Protected quasi-ID |
| gender | Categorical | Fairness audit | gender | Unknown/Invalid rows removed | Protected |
| age | Categorical ordinal | Feature/audit | age | 10-year bracket retained | Protected quasi-ID |
| age_midpoint | Numeric | Feature | age | Midpoint of each bracket | Re-identification risk |
| admission_type_id_description | Categorical | Feature | admission_type_id | Joined from IDS_mapping | Internal |
| discharge_disposition_id_description | Categorical | Feature | discharge_disposition_id | Joined from IDS_mapping | Internal |
| admission_source_id_description | Categorical | Feature | admission_source_id | Joined from IDS_mapping | Internal |
| time_in_hospital | Integer | Feature | raw | Numeric 1-14 | Internal |
| num_lab_procedures | Integer | Feature | raw | Numeric | Internal |
| num_procedures | Integer | Feature | raw | Numeric | Internal |
| num_medications | Integer | Feature | raw | Numeric | Internal |
| number_outpatient | Integer | Feature | raw | Numeric | Internal |
| number_emergency | Integer | Feature | raw | Numeric | Internal |
| number_inpatient | Integer | Feature | raw | Numeric | Internal |
| number_diagnoses | Integer | Feature | raw | Numeric | Internal |
| payer_code | Categorical | Feature/audit | raw | Missing replaced with Unknown; indicator retained | Potential proxy |
| payer_code_missing | Binary | Feature | payer_code | 1 for missing, else 0 | Internal |
| medical_specialty | Categorical | Feature/audit | raw | Missing replaced with Unknown; rare values coarsened | Potential quasi-ID |
| medical_specialty_missing | Binary | Feature | medical_specialty | 1 for missing, else 0 | Internal |
| diag_1_group | Categorical | Feature | diag_1 | ICD-9 mapped to clinical group | Potential quasi-ID |
| diag_2_group | Categorical | Feature | diag_2 | ICD-9 mapped to clinical group | Potential quasi-ID |
| diag_3_group | Categorical | Feature | diag_3 | ICD-9 mapped to clinical group | Potential quasi-ID |
| max_glu_serum | Categorical | Feature | raw | Test result category retained | Internal |
| A1Cresult | Categorical | Feature | raw | Test result category retained | Internal |
| readmit_30d | Binary | Target | readmitted | 1 when `<30`, else 0; readmitted removed | Sensitive outcome |
| active_diabetes_medication_count | Integer | Derived feature | medication columns | Count values Steady/Up/Down | Internal |
| medication_change_count | Integer | Derived feature | change | 1 for `Ch`, else 0 | Internal |
| total_prior_visits | Integer | Derived feature | outpatient + emergency + inpatient | Sum of prior visit counts | Internal |
| a1c_tested | Binary | Derived feature | A1Cresult | 1 if not `None`, else 0 | Internal |
| glucose_tested | Binary | Derived feature | max_glu_serum | 1 if not `None`, else 0 | Internal |

## Clinical diagnosis groups

`circulatory`, `respiratory`, `digestive`, `diabetes`, `injury`,
`musculoskeletal`, `genitourinary`, `neoplasms`, and `other`. V/E ICD-9 codes
are mapped to `other`.

## Excluded fields

The pipeline removes original `encounter_id`, `patient_nbr`, `readmitted`,
`weight`, extreme-missingness columns, exact duplicate/patient-repeat records,
deceased/hospice dispositions, and zero-variance columns such as examide and
citoglipton.
