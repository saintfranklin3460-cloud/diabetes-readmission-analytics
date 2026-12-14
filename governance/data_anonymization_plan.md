# Data Anonymization Plan

## Purpose

This plan applies to the BAN6800 diabetes readmission analytics pipeline. It defines
how direct identifiers are removed and how quasi-identifiers are coarsened before
the processed dataset is made available for modelling.

## Identifier Inventory

| Field | Classification | Treatment | Residual risk |
|---|---|---|---|
| `encounter_id` | Direct identifier | Salted SHA-256 pseudonym in `enc_pseudo_id` | Very low; salt and mapping prohibit linkage |
| `patient_nbr` | Direct identifier | Salted SHA-256 pseudonym in `pat_pseudo_id` | Very low; split-member linkage prevented |
| `race` | Quasi-identifier | Rare categories coarsened to `Other` | Low to moderate in small cells |
| `gender` | Quasi-identifier | Invalid cohort removed; retained as Male/Female | Moderate in intersectional groups |
| `age` | Quasi-identifier | Retain 10-year bracket only | Low to moderate; no exact age |
| `medical_specialty` | Quasi-identifier | Categories below k=11 records coarsened to `Other` | Moderate for distinctive specialties |
| `diag_*` groups | Quasi-identifier | Rare diagnosis groups coarsened to `Other` | Moderate if diagnosis patterns are highly distinctive |
| Free text/object fields | Potential PII | PII regex scan and prohibited-column check | Residual risk from unrecognized names or identifiers |

## Techniques

1. Direct identifiers are replaced with deterministic salted SHA-256 pseudonyms.
   The salt is read only from `BAN6800_PSEUDONYM_SALT`; it is never stored in
   source code or logs.
2. Original `encounter_id` and `patient_nbr` values are dropped from every
   cleaned, anonymised, and exported dataset.
3. Rare `race`, `medical_specialty`, and diagnosis-group categories with fewer
   than 11 records are replaced with `Other`.
4. Age is retained only in the original 10-year bracket. Exact age and names are
   not present.
5. K-anonymity is measured on `[race, gender, age]` with a minimum equivalence
   class size of 5. Violations are reported for human review.
6. The pipeline scans text/object values for SSN, phone, email, name/contact
   column indicators, and prohibited direct identifiers.

## Residual Re-identification Risk

Pseudonymisation reduces but does not eliminate re-identification risk. Rare
combinations of age, race, gender, diagnosis, admission route, specialty, and
timing may remain distinctive. The k-anonymity check is not proof of anonymity
and does not assess auxiliary attributes not present in the data. Results must
be interpreted with the fairness and governance reports.

## Prohibited Linkage

Processed records must not be linked to external datasets, public directories,
clinical systems, payer records, or names and contact details. Pseudonyms must
not be reversed outside the controlled pipeline. Any linking request requires
Data Protection Representative and Ethics Committee/IRB review.

## Salt Protection

- The environment variable is injected only at runtime.
- Secrets are not written to Git, logs, reports, or Docker images.
- Re-running with a different salt intentionally changes pseudonyms.
- Pseudonym output must not be combined with a mapping or exposed raw identifier.
