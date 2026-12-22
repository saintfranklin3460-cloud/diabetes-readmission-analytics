# Data Lineage

| Final column | Source column(s) | Transformation | Step | Derived | Anonymised |
|---|---|---|---|---|---|
| `enc_pseudo_id` | encounter_id | Salted SHA-256 pseudonym; original dropped | anonymize | True | True |
| `pat_pseudo_id` | patient_nbr | Salted SHA-256 pseudonym; original dropped | anonymize | True | True |
| `readmit_30d` | readmitted | Binary target: 1 for <30, else 0 | transform | True | False |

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