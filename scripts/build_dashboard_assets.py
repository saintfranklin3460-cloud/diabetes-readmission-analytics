"""Build aggregate-only assets for the stakeholder dashboard."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = PROJECT_ROOT / "dashboard" / "assets"
FIGURES_DIR = ASSETS_DIR / "figures"
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "readmission_clean.parquet"
MODEL_PATH = PROJECT_ROOT / "models" / "readmission_model.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
SPLITS_PATH = PROJECT_ROOT / "models" / "split_indices.json"
MODULE4_METRICS = PROJECT_ROOT / "reports" / "module4" / "metrics"
MODULE4_FIGURES = PROJECT_ROOT / "reports" / "module4" / "figures"

IDENTIFIER_COLUMNS = {
    "patient_nbr",
    "encounter_id",
    "enc_pseudo_id",
    "pat_pseudo_id",
}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _copy_aggregate(path: Path, destination: Path) -> None:
    payload = _load_json(path)
    _write_json(destination, payload)


def _score(model: Any, frame: pd.DataFrame, feature_names: list[str]) -> np.ndarray:
    missing = [name for name in feature_names if name not in frame]
    if missing:
        raise ValueError("Synthetic profile missing model features")
    return np.asarray(model.predict_proba(frame[feature_names])[:, 1], dtype=float)


def _top_direct_drivers(
    model: Any,
    frame: pd.DataFrame,
    feature_names: list[str],
) -> list[dict[str, float | str]]:
    pipeline = model.named_steps
    preprocessor = pipeline["preprocessor"]
    classifier = pipeline["classifier"]
    transformed = preprocessor.transform(frame[feature_names])
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    names = list(preprocessor.get_feature_names_out())
    coefficients = np.asarray(classifier.coef_[0], dtype=float)
    grouped: dict[str, float] = {}
    for index, transformed_name in enumerate(names):
        suffix = transformed_name.split("__", maxsplit=1)[-1]
        matches = [
            name
            for name in feature_names
            if suffix == name or suffix.startswith(f"{name}_")
        ]
        original = max(matches, key=len) if matches else suffix
        value = float(transformed[:, index][0])
        grouped[original] = grouped.get(original, 0.0) + abs(value * coefficients[index])
    ranked = sorted(grouped.items(), key=lambda item: item[1], reverse=True)
    return [
        {"feature": name, "absolute_contribution": round(value, 8)}
        for name, value in ranked[:5]
    ]


def build_feature_defaults(
    frame: pd.DataFrame,
    feature_names: list[str],
    feature_spec: dict[str, Any],
) -> dict[str, Any]:
    numeric = set(feature_spec["numeric"] + feature_spec["ordinal"])
    defaults: dict[str, Any] = {}
    for name in feature_names:
        if name not in frame:
            continue
        series = frame[name]
        if name in numeric:
            clean = pd.to_numeric(series, errors="coerce").dropna()
            defaults[name] = {
                "type": "numeric",
                "default": float(clean.median()),
                "min": float(clean.min()),
                "max": float(clean.max()),
                "allowed": None,
            }
        else:
            clean = series.astype(str).where(series.notna(), "Unknown")
            counts = clean.value_counts()
            mode = str(counts.index[0]) if len(counts) else "Unknown"
            defaults[name] = {
                "type": "categorical",
                "default": mode,
                "min": None,
                "max": None,
                "allowed": sorted(str(value) for value in clean.unique()),
            }
    return defaults


def build_score_assets(
    model: Any,
    frame: pd.DataFrame,
    feature_names: list[str],
    splits: dict[str, Any],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    validation = frame.iloc[splits["validation_indices"]]
    test = frame.iloc[splits["test_indices"]]
    validation_scores = _score(model, validation, feature_names)
    test_scores = _score(model, test, feature_names)
    cut_points = [
        float(np.percentile(validation_scores, percentile))
        for percentile in range(101)
    ]

    decile = pd.qcut(test_scores, 10, labels=False, duplicates="drop") + 1
    outcome = test["readmit_30d"].astype(int).to_numpy()
    decile_rows: list[dict[str, Any]] = []
    for index in range(1, 11):
        mask = decile == index
        count = int(mask.sum())
        if count < 11:
            decile_rows.append({
                "decile": index,
                "n": "suppressed",
                "n_flagged": "suppressed",
                "observed_readmission_rate": "suppressed",
            })
        else:
            decile_rows.append({
                "decile": index,
                "n": count,
                "n_flagged": int((test_scores[mask] >= float(metadata["threshold"])).sum()),
                "observed_readmission_rate": float(outcome[mask].mean()),
            })
    pd.DataFrame(decile_rows).to_csv(
        ASSETS_DIR / "score_deciles.csv",
        index=False,
    )
    return {
        "percentile_cut_points": cut_points,
        "validation_score_count": len(validation_scores),
        "threshold": float(metadata["threshold"]),
        "score_min": float(validation_scores.min()),
        "score_max": float(validation_scores.max()),
    }


def build_personas(
    model: Any,
    feature_names: list[str],
    defaults: dict[str, Any],
    validation_scores: np.ndarray,
) -> dict[str, Any]:
    profiles = {
        "low": {
            "number_inpatient": 0,
            "number_emergency": 0,
            "number_outpatient": 0,
            "time_in_hospital": 2,
            "num_medications": 8,
            "number_diagnoses": 4,
            "A1Cresult": "None",
            "change": "No",
            "diabetesMed": "No",
            "diag_1_group": "Other",
            "age": "[50-60)",
        },
        "medium": {
            "number_inpatient": 1,
            "number_emergency": 1,
            "number_outpatient": 1,
            "time_in_hospital": 4,
            "num_medications": 14,
            "number_diagnoses": 7,
            "A1Cresult": ">8",
            "change": "Ch",
            "diabetesMed": "Yes",
            "diag_1_group": "Circulatory",
            "age": "[70-80)",
        },
        "high": {
            "number_inpatient": 3,
            "number_emergency": 2,
            "number_outpatient": 2,
            "time_in_hospital": 8,
            "num_medications": 20,
            "number_diagnoses": 9,
            "A1Cresult": ">8",
            "change": "Ch",
            "diabetesMed": "Yes",
            "diag_1_group": "Circulatory",
            "age": "[80-90)",
        },
    }
    personas: dict[str, Any] = {}
    for name, profile in profiles.items():
        row = {
            feature: defaults[feature]["default"]
            for feature in feature_names
            if feature in defaults
        }
        row.update(profile)
        frame = pd.DataFrame([row])[feature_names]
        probability = float(_score(model, frame, feature_names)[0])
        percentile = float(
            (validation_scores <= probability).mean() * 100
        )
        if percentile < 33:
            band = "low"
        elif percentile < 67:
            band = "medium"
        else:
            band = "high"
        personas[name] = {
            "profile": profile,
            "risk_score": probability,
            "percentile": percentile,
            "band": band,
            "top_drivers": _top_direct_drivers(model, frame, feature_names),
        }
    return personas


def _fairness_suppression(source: Path, destination: Path) -> None:
    frame = pd.read_csv(source)
    for column in ("count", "n"):
        if column in frame.columns:
            frame[column] = frame[column].apply(
                lambda value: "suppressed" if pd.notna(value) and int(value) < 11 else int(value)
            )
    frame.to_csv(destination, index=False)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    frame = pd.read_parquet(DATA_PATH)
    metadata = _load_json(METADATA_PATH)
    splits = _load_json(SPLITS_PATH)
    feature_spec = _load_json(PROJECT_ROOT / "data" / "processed" / "feature_spec.json")
    feature_names = list(metadata["feature_list"])

    identifiers = IDENTIFIER_COLUMNS.intersection(frame.columns)
    if identifiers:
        frame = frame.drop(columns=list(identifiers))

    model = joblib.load(MODEL_PATH)
    final_evaluation = _load_json(MODULE4_METRICS / "final_evaluation.json")
    model_metrics = {
        "test_metrics": metadata["test_metrics"],
        "test_metric_confidence_intervals_95": metadata[
            "test_metric_confidence_intervals_95"
        ],
        "validation_metrics": final_evaluation["selected_model"],
        "threshold_selection": final_evaluation["threshold_selection"],
        "threshold": float(metadata["threshold"]),
        "model_version": str(metadata.get("model_registry_version", "unknown")),
        "training_date": metadata["training_date_utc"],
        "model_registry_name": metadata.get("model_registry_name"),
        "model_registry_alias": metadata.get("model_registry_alias"),
        "module2_targets": final_evaluation["module2_targets"],
        "test_sample_count": final_evaluation["test_sample_count"],
        "positive_rate_test": final_evaluation["positive_rate_test"],
        "test_baselines": final_evaluation["test_baselines"],
    }
    _write_json(ASSETS_DIR / "model_metrics.json", model_metrics)

    for source_name, destination_name in (
        ("model_comparison.csv", "model_comparison.csv"),
    ):
        shutil.copy2(MODULE4_METRICS / source_name, ASSETS_DIR / destination_name)

    defaults = build_feature_defaults(frame, feature_names, feature_spec)
    _write_json(ASSETS_DIR / "feature_defaults.json", defaults)

    validation = frame.iloc[splits["validation_indices"]]
    validation_scores = _score(model, validation, feature_names)
    score_assets = build_score_assets(model, frame, feature_names, splits, metadata)
    _write_json(ASSETS_DIR / "score_distribution.json", score_assets)

    _copy_aggregate(MODULE4_METRICS / "shap_global_summary.json", ASSETS_DIR / "shap_global_summary.json")
    _copy_aggregate(MODULE4_METRICS / "local_explanation_summary.json", ASSETS_DIR / "local_explanation_summary.json")
    _copy_aggregate(MODULE4_METRICS / "counterfactual_summary.json", ASSETS_DIR / "counterfactual_summary.json")
    fairness_report = _load_json(MODULE4_METRICS / "fairness_report.json")
    fairness_report.pop("recommendation", None)
    _write_json(ASSETS_DIR / "fairness_report.json", fairness_report)
    _copy_aggregate(MODULE4_METRICS / "sensitivity_summary.json", ASSETS_DIR / "sensitivity_summary.json")

    _fairness_suppression(
        MODULE4_METRICS / "fairness_group_metrics.csv",
        ASSETS_DIR / "fairness_group_metrics.csv",
    )
    mitigation_json = _load_json(MODULE4_METRICS / "fairness_report.json")
    _write_json(
        ASSETS_DIR / "mitigation_comparison.json",
        {
            "mitigation": mitigation_json["mitigation"],
            "thresholds": mitigation_json["thresholds"],
        },
    )

    personas = build_personas(model, feature_names, defaults, validation_scores)
    _write_json(ASSETS_DIR / "personas.json", personas)

    figure_names = (
        "roc_curve.png",
        "confusion_matrix.png",
        "calibration_curve.png",
        "shap_summary.png",
        "shap_bar.png",
        "fairness_selection_rate_race.png",
        "fairness_recall_race.png",
        "fairness_false_positive_rate_race.png",
    )
    for figure_name in figure_names:
        source = MODULE4_FIGURES / figure_name
        if source.is_file():
            shutil.copy2(source, FIGURES_DIR / figure_name)

    file_paths = sorted(
        path for path in ASSETS_DIR.rglob("*")
        if path.is_file()
    )
    manifest_files: list[dict[str, Any]] = []
    for path in file_paths:
        manifest_files.append({
            "path": path.relative_to(ASSETS_DIR).as_posix(),
            "sha256": _sha256(path),
            "size_bytes": path.stat().st_size,
        })
    manifest = {
        "build_timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": _git_commit(),
        "model_version": str(metadata.get("model_registry_version", "unknown")),
        "files": manifest_files,
    }
    _write_json(ASSETS_DIR / "assets_manifest.json", manifest)

    logging.info("Built %d aggregate-only dashboard asset files", len(manifest_files))


if __name__ == "__main__":
    main()
