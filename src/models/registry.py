"""Register the Stage 3 selected model in the local MLflow registry."""

from __future__ import annotations

import json

import mlflow
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.explain._common import load_explanation_context
from src.governance.audit_logger import audited
from src.models.config_models import (
    MODEL_DIR,
    MLFLOW_EXPERIMENT,
    MLFLOW_TRACKING_URI,
)


@audited("MODEL_REGISTRY", "selected_mlflow_run", "mlflow_model_registry")
def register_champion() -> dict[str, object]:
    """Register the selected run and assign it the champion alias."""
    context = load_explanation_context()
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    run_id = context["run_id"]
    model_uri = f"runs:/{run_id}/model"
    registered_name = "readmission_risk_model"
    client = MlflowClient()
    try:
        client.get_registered_model(registered_name)
    except MlflowException:
        client.create_registered_model(
            registered_name,
            description="Module 4 diabetes 30-day readmission research prototype",
        )

    version = mlflow.register_model(model_uri, registered_name)
    client.set_registered_model_alias(
        registered_name,
        "champion",
        str(version.version),
    )
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    metadata_path = MODEL_DIR / "model_metadata.json"
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    else:
        metadata = {}
    metadata["model_registry_name"] = registered_name
    metadata["model_registry_alias"] = "champion"
    metadata["model_registry_version"] = str(version.version)
    metadata["mlflow_run_id"] = run_id
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {
        "name": registered_name,
        "alias": "champion",
        "version": str(version.version),
        "run_id": run_id,
        "metadata_path": str(metadata_path),
    }


if __name__ == "__main__":
    import logging

    logging.getLogger(__name__).info(
        "Registered champion: %s",
        json.dumps(register_champion(), indent=2),
    )
