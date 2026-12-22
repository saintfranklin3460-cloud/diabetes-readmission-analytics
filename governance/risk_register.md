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
| R10 | Poor 30-day readmission discrimination | High | Critical | Holdout test, PR-AUC/ROC-AUC reporting, recall threshold review, no clinical deployment | Model Governance |
| R11 | Group-level model disparities | High | High | Fairlearn metrics, n>=500 reporting floor, ThresholdOptimizer validation, residual-breach reporting | Ethics Committee/IRB |
| R12 | Mitigation implementation requires protected attributes at inference | Medium | High | Governance approval, sensitivity/privacy review, no automatic clinical use | Data Protection Representatives |
| R13 | Counterfactual misuse as causal treatment advice | Medium | High | Immutable/actionable constraints, explicit causal caveats, human review | Clinical SME/Model Governance |
| R14 | Input, prediction, or calibration drift | Medium | High | PSI/KS monitoring, subgroup metric tracking, retraining triggers | QA/Model Monitoring |
| R15 | Serialized artifact misuse or version mismatch | Low | High | Joblib checksum/metadata, MLflow alias, round-trip test, staging approval | ML Engineering |
| R16 | Misinterpretation of dashboard risk scores as clinical probability or diagnosis | High | Critical | Relative-band and percentile labels, no percentage probability, prototype disclaimer, human-review notice | Model Governance |
| R17 | Dashboard assets become stale after model retraining | Medium | High | Asset manifest, build timestamp, rebuild Make target, versioned commit assets, redeployment check | QA/ML Engineering |
| R18 | Public dashboard outage or unavailable deployment | Medium | Medium | Streamlit Cloud status monitoring, Hugging Face fallback instructions, pre-presentation warm-up | Platform Operations |
