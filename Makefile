.PHONY: setup run test validate docker-build docker-run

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
