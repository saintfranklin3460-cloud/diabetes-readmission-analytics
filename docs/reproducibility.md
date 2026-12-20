# Reproducibility

## Environment

- Python 3.11 is the supported runtime.
- Dependencies are pinned in `requirements.txt`.
- Apache Airflow should be installed using the Airflow constraints URL appropriate
  for its Airflow/Python version when deployed.
- DVC stages in `dvc.yaml` reproduce the pipeline datasets.
- MLflow experiment name: `module3_pipeline`.
- Module 4 uses the local SQLite MLflow backend
  `sqlite:///mlflow.db` and experiment `module4_readmission_model`.
- MLflow 2.18.0 is pinned with SQLAlchemy 2.0.36 for SQLite backend compatibility.
- Module 4 pins `pandas==2.1.3` and `numpy==1.26.4` because the existing
  Great Expectations 1.2.4 pin requires pandas `<2.2`. DiCE is pinned to
  `0.12.0` because DiCE 0.11 requires pandas `<2.0`.
- Pydantic 2.10.4 is used with FastAPI 0.115.6.
- ONNX export is deferred for the selected logistic pipeline until its API
  contract and serialization semantics are finalized.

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
