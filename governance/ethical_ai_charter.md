# Ethical AI Charter

## Existing Commitments

This project uses healthcare data only for accountable research on 30-day
readmission. It prohibits discriminatory or punitive use, requires human
oversight, and documents model limitations.

## Pipeline Commitments

- No re-identification or reversal of pseudonyms.
- No external linkage to names, directories, payer records, or contact data.
- Only aggregate fairness and privacy reports are published.
- Patient-level records are excluded from Git and application logs.
- Sensitive attributes remain available only for data and fairness auditing.
- Data deduplication and bias reporting occur before model training.
- Representation-bias findings require human review before modelling.
- Critical validation or bias failures stop the pipeline.
- Final model use requires clinical, ethics, and Data Protection Representative
  review; automated scores must not replace clinician judgment.
- The Module 4 model must evaluate equalized odds, subgroup recall, calibration,
  and appropriate uncertainty rather than relying only on accuracy.
