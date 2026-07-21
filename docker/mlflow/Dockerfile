# MLflow Tracking Server + Model Registry
# Backend store: Postgres (reuse existing instance) | Artifact store: MinIO (S3-compatible)
FROM python:3.11-slim

RUN apt-get update -qq && \
    apt-get install -y --no-install-recommends curl && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    mlflow==2.16.2 \
    psycopg2-binary==2.9.9 \
    boto3==1.34.131

EXPOSE 5000
