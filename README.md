# Diabetes Readmission Analytics

Module 3 of the BAN6800 capstone implements a reproducible, privacy-preserving
data pipeline for predicting 30-day hospital readmission among diabetic patients.
The source is the UCI Diabetes 130-US Hospitals dataset.

## Pipeline

```mermaid
flowchart LR
  A[UCI raw CSV] --> B[Ingestion and checksum]
  B --> C[Cleaning]
  C --> D[Target and feature transformation]
  D --> E[ID mapping integration]
  E --> F[Anonymization]
  F --> G[Great Expectations validation]
  G --> H[Representation bias audit]
  H --> I[Parquet/CSV export and lineage]
```

## Run locally

```bash
python -m pip install -r requirements.txt
export BAN6800_PSEUDONYM_SALT="<runtime-secret>"
export BAN6800_ROLE=data_engineer
python -m src.run_pipeline
```

For Windows PowerShell:

```powershell
$env:BAN6800_PSEUDONYM_SALT="<runtime-secret>"
$env:BAN6800_ROLE="data_engineer"
python -m src.run_pipeline
```

## Main outputs

- `data/processed/readmission_clean.parquet`
- `data/processed/readmission_clean.csv`
- `data/processed/feature_spec.json`
- `data/processed/lineage.json`
- `data/reports/cleaning_report.json`
- `data/reports/missingness.csv`
- `data/reports/anonymization_report.json`
- `data/reports/bias_report.json`
- `data/reports/bias_report.csv`
- `data/reports/run_summary.json`
- `logs/privacy_audit.log`

Bias audit findings are recorded in the report and run summary. A `fail` status
emits a warning but does not block validation or export; review the findings
before using the dataset downstream.

## Orchestration

- Airflow DAG: `diabetes_readmission_etl`
- Schedule: `@weekly`
- Plain runner: `python -m src.run_pipeline`
- DVC reproduction: `dvc repro`

## Docker

The pseudonym salt must be provided at runtime and must never be baked into the
image:

```bash
export BAN6800_PSEUDONYM_SALT="<runtime-secret>"
docker compose run --rm pipeline
```

## Tests

```bash
python -m pytest
python -m ruff check .
make test
```

## Module 4 Predictive Model

Stage 8 deliverables include the model card, methodology, monitoring plan,
fairness report, and serialized model artifacts.

```bash
make train
make evaluate
make explain
make fairness
make serve
make test-api
make all
```

- MLflow: `sqlite:///mlflow.db`, experiment `module4_readmission_model`
- Serialized artifact: `models/readmission_model.joblib`
- Metadata: `models/model_metadata.json`
- Evaluation: `reports/module4/metrics/final_evaluation.json`
- Fairness: `reports/module4/fairness_metrics_report.md`
- Model card: `governance/model_card.md`
- API usage: `docs/api_usage.md`

The selected prototype missed the provisional ROC-AUC and recall targets and
must not be used for clinical decision-making without further validation.

## Stakeholder dashboard

Build the aggregate-only assets, then run the Streamlit dashboard:

```bash
make dashboard-assets
make dashboard
```

Run dashboard tests:

```bash
make test-dashboard
```

Demonstrate the API:

```bash
make serve
make api-demo
```

Deployment and Hugging Face fallback instructions are in
[dashboard/DEPLOY.md](dashboard/DEPLOY.md).

## Governance

Review the [data governance framework](governance/data_governance_framework.md),
[anonymization plan](governance/data_anonymization_plan.md),
[privacy audit policy](governance/privacy_audit_policy.md),
and [ethical AI charter](governance/ethical_ai_charter.md) before sharing outputs.
