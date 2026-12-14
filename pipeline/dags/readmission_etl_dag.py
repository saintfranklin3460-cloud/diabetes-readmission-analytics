"""Airflow DAG for the diabetes 30-day readmission ETL pipeline."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

try:
    from airflow import DAG
    from airflow.operators.python import PythonOperator
except ImportError:
    DAG = None
    PythonOperator = None

from src.data.anonymize import anonymize_data
from src.data.clean import clean_data
from src.data.export import export_dataset
from src.data.ingest import ingest_raw_data
from src.data.integrate import integrate_id_mappings
from src.data.transform import transform_data
from src.data.validate import validate_processed, validate_raw
from src.fairness.bias_detection import detect_bias, warn_on_bias_failure


def _ingest_task() -> str:
    diabetic, _mapping = ingest_raw_data()
    output = "data/interim/ingested_raw.csv"
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    diabetic.to_csv(output, index=False)
    return output


def _clean_task(input_path: str) -> str:
    from pathlib import Path

    import pandas as pd
    frame = pd.read_csv(input_path)
    cleaned = clean_data(frame)
    output = "data/interim/cleaned.csv"
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output, index=False)
    return output


def _transform_task(input_path: str) -> str:
    from pathlib import Path

    import pandas as pd
    frame = pd.read_csv(input_path)
    transformed = transform_data(frame)
    output = "data/interim/transformed.csv"
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    transformed.to_csv(output, index=False)
    return output


def _integrate_task(input_path: str) -> str:
    from pathlib import Path

    import pandas as pd
    frame = pd.read_csv(input_path)
    integrated = integrate_id_mappings(frame)
    output = "data/interim/integrated.csv"
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    integrated.to_csv(output, index=False)
    return output


def _anonymize_task(input_path: str) -> str:
    from pathlib import Path

    import pandas as pd
    frame = pd.read_csv(input_path)
    anonymized, _report = anonymize_data(frame)
    output = "data/interim/anonymized.csv"
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    anonymized.to_csv(output, index=False)
    return output


def _export_task(input_path: str) -> str:
    import pandas as pd
    frame = pd.read_csv(input_path)
    export_dataset(frame)
    return "data/processed/readmission_clean.parquet"


def _bias_audit() -> None:
    """Run the representation audit and log findings without blocking export."""
    import pandas as pd

    frame = pd.read_csv("data/interim/anonymized.csv")
    report = detect_bias(frame)
    warn_on_bias_failure(report)


if DAG is not None:
    default_args = {
        "owner": "BAN6800",
        "depends_on_past": False,
        "retries": 2,
        "retry_delay": timedelta(minutes=5),
    }
    with DAG(
        dag_id="diabetes_readmission_etl",
        description="Weekly diabetes readmission data ETL",
        schedule="@weekly",
        start_date=datetime(2026, 1, 1),
        catchup=False,
        default_args=default_args,
        tags=["BAN6800", "healthcare"],
    ) as dag:
        # Stage 1: ingest and checksum the immutable UCI raw sources.
        ingest_raw = PythonOperator(
            task_id="ingest_raw",
            python_callable=_ingest_task,
        )

        # Stage 2: validate raw records before transformations.
        validate_raw_task = PythonOperator(
            task_id="validate_raw",
            python_callable=validate_raw,
            op_args=["data/raw/diabetic_data.csv"],
        )

        # Stage 3: cleaning functions are pure and write aggregate reports.
        clean = PythonOperator(
            task_id="clean",
            python_callable=_clean_task,
            op_args=["{{ ti.xcom_pull(task_ids='ingest_raw') }}"],
        )

        transform = PythonOperator(
            task_id="transform",
            python_callable=_transform_task,
            op_args=["{{ ti.xcom_pull(task_ids='clean') }}"],
        )
        integrate = PythonOperator(
            task_id="integrate",
            python_callable=_integrate_task,
            op_args=["{{ ti.xcom_pull(task_ids='transform') }}"],
        )
        anonymize = PythonOperator(
            task_id="anonymize",
            python_callable=_anonymize_task,
            op_args=["{{ ti.xcom_pull(task_ids='integrate') }}"],
        )

        bias_detection = PythonOperator(
            task_id="bias_detection",
            python_callable=_bias_audit,
        )

        validate_processed_task = PythonOperator(
            task_id="validate_processed",
            python_callable=validate_processed,
            op_args=["data/interim/anonymized.csv"],
        )

        export_task = PythonOperator(
            task_id="export_and_lineage",
            python_callable=_export_task,
            op_args=["{{ ti.xcom_pull(task_ids='anonymize') }}"],
        )

        def notify_summary() -> None:
            """Write a final aggregate run summary."""
            import json

            from src.config import RUN_SUMMARY
            RUN_SUMMARY.parent.mkdir(parents=True, exist_ok=True)
            RUN_SUMMARY.write_text(
                json.dumps(
                    {"status": "complete"},
                    indent=2,
                    sort_keys=True,
                ),
                encoding="utf-8",
            )

        notify = PythonOperator(
            task_id="notify_summary",
            python_callable=notify_summary,
        )

        ingest_raw >> validate_raw_task >> clean >> transform
        transform >> integrate >> anonymize >> bias_detection
        bias_detection >> validate_processed_task >> export_task >> notify
