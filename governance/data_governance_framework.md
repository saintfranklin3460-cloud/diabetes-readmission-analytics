# Data Governance Framework

## Ownership and Stewardship

| Role | Responsibility |
|---|---|
| Data Owner — Data Engineer | Own technical source handling, pipeline changes, data quality, and approved retention |
| Data Steward — Data Engineer | Operate datasets, lineage, anonymisation, validation, and access controls |
| Data Protection Representatives | Interpret privacy obligations, review re-identification risk, incidents, and retention |
| Ethics Committee/IRB | Review purpose, fairness, human review, external linkage, and research use |
| QA — Data Engineer/Auditor | Verify validation, reproducibility, audit evidence, and release readiness |

## Classification

- **Restricted:** raw UCI identifiers and pseudonym-salt material.
- **Confidential:** interim records and any linkable patient-level record.
- **Internal model-ready:** de-identified processed dataset and feature specification.
- **Public aggregate:** aggregate missingness, validation, bias, and run summaries.

## Access Matrix

| Role | Ingest | Clean/Transform | Anonymize | Validate/Bias | Export |
|---|---|---|---|---|---|
| Data Engineer | Yes | Yes | Yes | Yes | Yes |
| Data Scientist | No | Yes | No | Yes | No |
| Auditor | No | No | No | Yes | No |
| Viewer | No | No | No | Validation only | No |

The executable matrix is maintained in `governance/access_roles.yaml`.

## Retention and Disposal

| Data class | Retention | Disposal |
|---|---|---|
| Raw data | Project duration, then deleted | Delete local/DVC copies after approved archive decision |
| Interim data | 30 days | Secure file deletion and DVC cache cleanup |
| Processed data | Until project completion plus review | Delete outputs and test copies after final project review |
| Audit logs | 12 months | Rotate, archive, and delete after the review period |

DVC remains the only intended data-tracking mechanism. Patient-level records are
not committed to Git. Disposal is performed only after review of dependencies
and is recorded in the audit log without logging record values.

## Change Management

Data, transformation, validation, and governance changes require peer review,
reproducible DVC execution, updated documentation, and a passing CI run.
Material pipeline or cohort changes require Ethics Committee/IRB and Data
Protection Representative review.

## Audit Review

- Pipeline audit logs: reviewed after each production-style run.
- Risk register: monthly during implementation and before project delivery.
- Access roles: quarterly and after role or staff changes.
- Retention: quarterly against the disposal schedule.

## Incident Response

Suspected disclosure, salt leakage, unauthorized access, or external linkage
requires: immediate access suspension, incident documentation, preservation of
aggregate evidence, Data Protection Representative notification, root-cause
analysis, corrective action, and affected stakeholder review.

## Compliance Alignment

Controls support the following commitments:

- GDPR: purpose limitation, data minimization, security, retention, and human
  governance review.
- HIPAA: use the public UCI data as de-identified research data and do not
  attempt re-identification or linkage.
- CCPA/CPRA: restrict onward use and access, maintain purpose and retention
  controls, and avoid unnecessary personal information.
- Zimbabwe Cyber and Data Protection Act: apply local lawful processing,
  purpose, security, and cross-border disclosure safeguards in Module 2's
  compliance checklist.
