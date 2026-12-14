# Risk Register

| ID | Risk | Likelihood | Impact | Controls | Owner |
|---|---|---|---|---:|---:|---|
| R1 | Sensitive patient re-identification | Medium | High | Pseudonymisation, PII scanning, k-anonymity reporting, no external linkage | Data Protection Representatives |
| R2 | Leakage across repeated patient encounters | Medium | High | First encounter per patient, encounter ordering, split guidance for Module 4 | Data Engineer |
| R3 | Label or cohort bias | Medium | High | Cohort exclusions documented, bias and positive-rate reporting | Ethics Committee/IRB |
| R4 | Data quality drift | Medium | High | Great Expectations, DVC, checksums, run summaries | QA |
| R5 | Unauthorized access or secret leakage | Low | High | Role matrix, audit logging, runtime salt, least privilege | Data Engineer |
| R6 | Representation bias after deduplication | Medium | High | Pre/post cleaning share comparison, representation thresholds, human review | Ethics Committee/IRB |
| R7 | Residual re-identification risk | Medium | High | Rare-category coarsening, k-anonymity on [race, gender, age], external-linkage prohibition | Data Protection Representatives |
| R8 | Pseudonym salt leakage or reuse | Low | Critical | Salt environment variable only, secret rotation, no log/report storage | Data Engineer |
| R9 | Pipeline or source drift | Medium | High | Raw shape/checksum validation, DVC, MLflow metrics, reproducibility docs | QA |
