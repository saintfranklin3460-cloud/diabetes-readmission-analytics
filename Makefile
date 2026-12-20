.PHONY: setup run test validate docker-build docker-run train evaluate explain fairness serve test-api all

setup:
	python -m pip install --upgrade pip
	python -m pip install -r requirements.txt

run:
	python -m src.run_pipeline

test:
	python -m pytest

validate:
	python -m pytest tests/test_validate.py

docker-build:
	docker build -t ban6800-diabetes-pipeline .

docker-run:
	docker compose run --rm pipeline

train:
	python -m src.models.train

evaluate:
	python -m src.models.evaluate

explain:
	python -m src.explain.shap_global
	python -m src.explain.local_explain
	python -m src.explain.counterfactuals

fairness:
	python -m src.fairness.mitigation

serve:
	uvicorn src.api.main:app --host 0.0.0.0 --port 8000

test-api:
	python -m pytest --no-cov tests/test_api.py

all: train evaluate explain fairness
