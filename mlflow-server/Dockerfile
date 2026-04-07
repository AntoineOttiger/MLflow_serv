FROM python:3.11-slim

WORKDIR /app

# Installation de MLflow et du client S3 (boto3 pour communiquer avec MinIO)
RUN pip install --no-cache-dir \
    mlflow==2.13.0 \
    boto3==1.34.0 \
    psutil

EXPOSE 5000

# Démarre le serveur MLflow en pointant vers MinIO comme stockage d'artefacts
CMD ["mlflow", "server", \
     "--backend-store-uri", "sqlite:///mlflow.db", \
     "--default-artifact-root", "s3://mlflow-artifacts/", \
     "--host", "0.0.0.0", \
     "--port", "5000"]
