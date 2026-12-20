"""FastAPI application for the Module 4 research-only readmission model."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from src.api.model_service import ReadmissionModelService, risk_band
from src.api.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    PredictionRequest,
    PredictionResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once for the application lifetime."""
    app.state.model_service = ReadmissionModelService()
    yield


app = FastAPI(
    title="Diabetes 30-Day Readmission Risk API",
    version="module4",
    description="Research-only decision support; human review required.",
    lifespan=lifespan,
)

cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "READMISSION_API_CORS_ORIGINS",
        "http://localhost,http://localhost:8501",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(
    request: object,
    exc: RequestValidationError,
) -> JSONResponse:
    """Return clear validation errors without echoing submitted field values."""
    del exc
    return JSONResponse(
        status_code=422,
        content={"detail": "Invalid request payload"},
    )


@app.get("/health")
def health() -> dict[str, str]:
    """Return API and model-loading health."""
    service = app.state.model_service
    return {
        "status": "ok",
        "model_version": service.model_version,
    }


@app.get("/model-info")
def model_info() -> dict[str, object]:
    """Return aggregate model metadata and fairness status."""
    service = app.state.model_service
    metadata = service.metadata
    test_metrics = metadata.get("test_metrics", {})
    return {
        "model_version": service.model_version,
        "model_name": metadata.get("model_name", "readmission_risk_model"),
        "threshold": service.threshold,
        "metrics": test_metrics,
        "fairness_summary": {
            "protected_attributes_in_features": False,
            "source": "reports/module4/metrics/fairness_report.json",
        },
        "disclaimer": "decision support only, human review required",
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    """Predict one aggregate encounter without accepting identifiers."""
    service = app.state.model_service
    frame = pd.DataFrame([payload.model_dump()])
    try:
        probabilities, explanations = service.predict(frame)
    except ValueError as error:
        service.audit_prediction(status="ERROR")
        raise HTTPException(status_code=422, detail=str(error)) from error

    probability = float(probabilities[0])
    band = risk_band(probability)
    label = int(probability >= service.threshold)
    service.audit_prediction(status="OK", band=band)
    return PredictionResponse(
        risk_probability=probability,
        risk_band=band,
        predicted_label=label,
        top_drivers=explanations[0],
        model_version=service.model_version,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse)
def predict_batch(
    payload: BatchPredictionRequest,
) -> BatchPredictionResponse:
    """Predict a bounded batch of aggregate encounter records."""
    service = app.state.model_service
    frame = pd.DataFrame([record.model_dump() for record in payload.records])
    try:
        probabilities, explanations = service.predict(frame)
    except ValueError as error:
        service.audit_prediction(status="ERROR")
        raise HTTPException(status_code=422, detail=str(error)) from error

    predictions = []
    for probability, drivers in zip(probabilities, explanations):
        probability_value = float(probability)
        band = risk_band(probability_value)
        service.audit_prediction(status="OK", band=band)
        predictions.append(
            PredictionResponse(
                risk_probability=probability_value,
                risk_band=band,
                predicted_label=int(probability_value >= service.threshold),
                top_drivers=drivers,
                model_version=service.model_version,
            )
        )
    return BatchPredictionResponse(predictions=predictions)
