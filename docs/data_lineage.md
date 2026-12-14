# Data Lineage

| Final column | Source column(s) | Transformation | Step | Derived | Anonymised |
|---|---|---|---|---|---|
| `race` | race | Cleaned/integrated without value transformation | clean_or_integrate | False | True |
| `gender` | gender | Cleaned/integrated without value transformation | clean_or_integrate | False | True |
| `age` | age | Cleaned/integrated without value transformation | clean_or_integrate | False | True |
| `admission_type_id` | admission_type_id | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `discharge_disposition_id` | discharge_disposition_id | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `admission_source_id` | admission_source_id | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `time_in_hospital` | time_in_hospital | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `payer_code` | payer_code | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `medical_specialty` | medical_specialty | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `num_lab_procedures` | num_lab_procedures | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `num_procedures` | num_procedures | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `num_medications` | num_medications | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `number_outpatient` | number_outpatient | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `number_emergency` | number_emergency | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `number_inpatient` | number_inpatient | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `number_diagnoses` | number_diagnoses | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `A1Cresult` | A1Cresult | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `metformin` | metformin | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `repaglinide` | repaglinide | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `nateglinide` | nateglinide | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `chlorpropamide` | chlorpropamide | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `glimepiride` | glimepiride | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `acetohexamide` | acetohexamide | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `glipizide` | glipizide | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `glyburide` | glyburide | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `tolbutamide` | tolbutamide | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `pioglitazone` | pioglitazone | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `rosiglitazone` | rosiglitazone | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `acarbose` | acarbose | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `miglitol` | miglitol | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `troglitazone` | troglitazone | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `tolazamide` | tolazamide | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `insulin` | insulin | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `glyburide-metformin` | glyburide-metformin | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `glipizide-metformin` | glipizide-metformin | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `metformin-rosiglitazone` | metformin-rosiglitazone | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `metformin-pioglitazone` | metformin-pioglitazone | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `change` | change | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `diabetesMed` | diabetesMed | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `payer_code_missing` | payer_code_missing | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `medical_specialty_missing` | medical_specialty_missing | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `readmit_30d` | readmitted | Binary target: 1 for <30, else 0 | transform | True | False |
| `diag_1_group` | diag_1 | ICD-9 code mapped to clinical category | transform | True | False |
| `diag_2_group` | diag_2 | ICD-9 code mapped to clinical category | transform | True | False |
| `diag_3_group` | diag_3 | ICD-9 code mapped to clinical category | transform | True | False |
| `age_midpoint` | age | Derived feature | transform | True | False |
| `active_diabetes_medication_count` | multiple feature columns | Derived feature | transform | True | False |
| `medication_change_count` | multiple feature columns | Derived feature | transform | True | False |
| `total_prior_visits` | multiple feature columns | Derived feature | transform | True | False |
| `a1c_tested` | multiple feature columns | Derived feature | transform | True | False |
| `glucose_tested` | multiple feature columns | Derived feature | transform | True | False |
| `admission_type_id_mapping` | admission_type_id_mapping | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `admission_type_id_description` | admission_type_id_description | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `discharge_disposition_id_mapping` | discharge_disposition_id_mapping | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `discharge_disposition_id_description` | discharge_disposition_id_description | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `admission_source_id_mapping` | admission_source_id_mapping | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `admission_source_id_description` | admission_source_id_description | Cleaned/integrated without value transformation | clean_or_integrate | False | False |
| `enc_pseudo_id` | encounter_id | Salted SHA-256 pseudonym; original dropped | anonymize | True | True |
| `pat_pseudo_id` | patient_nbr | Salted SHA-256 pseudonym; original dropped | anonymize | True | True |

## Pipeline Flow

```mermaid
flowchart LR
  A[Raw UCI data] --> B[Ingestion]
  B --> C[Cleaning]
  C --> D[Transformation]
  D --> E[ID integration]
  E --> F[Anonymisation]
  F --> G[Validation]
  G --> H[Bias detection]
  H --> I[Processed dataset]
```