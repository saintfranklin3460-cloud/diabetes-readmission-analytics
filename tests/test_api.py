"""Privacy-safe FastAPI smoke tests."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app
from src.api.schemas import PredictionRequest


def _valid_payload() -> dict[str, object]:
    payload: dict[str, object] = {}
    for name, field in PredictionRequest.model_fields.items():
        annotation = field.annotation
        if hasattr(annotation, "__args__") and annotation.__args__:
            payload[name] = annotation.__args__[0]
        else:
            payload[name] = 0.0
    return payload


def test_health_valid_prediction_and_batch():
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        payload = _valid_payload()
        prediction = client.post("/predict", json=payload)
        assert prediction.status_code == 200
        body = prediction.json()
        assert 0 <= body["risk_probability"] <= 1
        assert body["risk_band"] in {"low", "medium", "high"}
        assert body["predicted_label"] in {0, 1}
        assert body["disclaimer"] == "decision support only, human review required"

        batch = client.post("/predict/batch", json={"records": [payload, payload]})
        assert batch.status_code == 200
        assert len(batch.json()["predictions"]) == 2


def test_invalid_payload_is_rejected_and_does_not_echo_identifiers():
    with TestClient(app) as client:
        payload = _valid_payload()
        payload["patient_nbr"] = "patient-secret"
        response = client.post("/predict", json=payload)
        assert response.status_code == 422
        assert "patient_nbr" not in str(response.json())
        assert "patient-secret" not in str(response.json())


def test_risk_bands_and_model_info():
    from src.api.model_service import risk_band

    assert risk_band(0.32) == "low"
    assert risk_band(0.66) == "medium"
    assert risk_band(0.67) == "high"
    with TestClient(app) as client:
        response = client.get("/model-info")
        assert response.status_code == 200
        assert "fairness_summary" in response.json()
