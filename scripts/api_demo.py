"""Narrated research-only demonstration of the readmission API."""

from __future__ import annotations

import argparse
import json
import math

import requests


DEFAULTS_PATH = "dashboard/assets/feature_defaults.json"


def synthetic_payload() -> dict[str, object]:
    """Create a synthetic payload containing every model feature."""
    with open(DEFAULTS_PATH, encoding="utf-8") as handle:
        defaults = json.load(handle)

    payload: dict[str, object] = {}
    for feature, spec in defaults.items():
        value = spec.get("default")
        if isinstance(value, float) and math.isnan(value):
            value = 0
        if feature == "age":
            value = "[50-60)"
        if feature == "A1Cresult":
            value = "Norm"
        payload[feature] = value
    return payload


def print_response(label: str, response: requests.Response) -> None:
    """Print a response without identifiers or raw input values."""
    print(f"\n{label}")
    print(f"HTTP {response.status_code}")
    try:
        body = response.json()
    except requests.JSONDecodeError:
        print(response.text)
        return
    if response.status_code == 200:
        if "predictions" in body:
            safe_predictions = [
                {
                    key: prediction[key]
                    for key in (
                        "risk_band",
                        "risk_probability",
                        "predicted_label",
                        "model_version",
                        "disclaimer",
                    )
                    if key in prediction
                }
                for prediction in body["predictions"]
            ]
            print(json.dumps({"predictions": safe_predictions}, indent=2))
            return
        safe = {
            key: body[key]
            for key in ("risk_band", "risk_probability", "predicted_label", "top_drivers", "model_version", "disclaimer")
            if key in body
        }
        print(json.dumps(safe, indent=2))
    else:
        print(json.dumps(body, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description="Demonstrate the Module 4 API.")
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")

    try:
        print_response("1. Health", requests.get(f"{base_url}/health", timeout=10))
        print_response("2. Model information", requests.get(f"{base_url}/model-info", timeout=10))

        payload = synthetic_payload()
        print_response(
            "3. Synthetic prediction",
            requests.post(f"{base_url}/predict", json=payload, timeout=10),
        )
        print_response(
            "4. Deliberately invalid prediction",
            requests.post(f"{base_url}/predict", json={}, timeout=10),
        )
        print_response(
            "5. Small batch",
            requests.post(
                f"{base_url}/predict/batch",
                json={"records": [payload, dict(payload)]},
                timeout=10,
            ),
        )
    except requests.RequestException as error:
        print(
            "Connection error. Start the API with: make serve\n"
            f"Details: {type(error).__name__}"
        )
        return 1

    print(
        "\nDisclaimer: research prototype. Not for clinical use. "
        "Decision support only; human review required."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
