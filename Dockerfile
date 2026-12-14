FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    AIRFLOW_HOME=/opt/airflow \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

RUN useradd --create-home --shell /bin/bash pipeline

COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY pipeline/ ./pipeline/
COPY great_expectations/ ./great_expectations/
COPY governance/ ./governance/

RUN mkdir -p /app/data /app/logs /opt/airflow && \
    chown -R pipeline:pipeline /app /opt/airflow

USER pipeline

CMD ["python", "-m", "src.run_pipeline"]
