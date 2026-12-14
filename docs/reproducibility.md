# Reproducibility

## Environment

- Python 3.11 is the supported runtime.
- Dependencies are pinned in `requirements.txt`.
- Apache Airflow should be installed using the Airflow constraints URL appropriate
  for its Airflow/Python version when deployed.
- DVC stages in `dvc.yaml` reproduce the pipeline datasets.
- MLflow experiment name: `module3_pipeline`.

## Randomness

The fixed random seed is `42` in `src/config.py`. Test data uses Faker and NumPy
deterministic seeding. Scalers and encoders are deliberately not fitted during
Module 3; Module 4 must fit them inside its train/test split.

## Assumptions

- Missing categorical values are not imputed unless documented as `Unknown`.
- First encounter per patient is used to reduce patient-level leakage.
- ID 11/13/14/19/20/21 discharge dispositions indicate ineligible readmission
  outcomes and are removed.
- Rare categories below k=11 are coarsened for anonymisation.
- K-anonymity is checked on `[race, gender, age]` with k>=5 and reported as
  a residual-risk measure, not proof of anonymity.
- A positive rate outside 5%-20% is a validation warning rather than silent
  data loss.
