"""Settings shared by all Kubeflow components."""
import os

# Image with our code + dependencies (built from docker/Dockerfile.ml and loaded into kind).
ML_IMAGE = os.getenv("AQ_ML_IMAGE", "air-quality-ml:0.1.0")

# Kubernetes secret created from .env (see guide). Its keys become environment variables in the pods.
SECRET_NAME = "aq-credentials"
SECRET_ENV = {k: k for k in [
    "MLFLOW_TRACKING_URI", "MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD",
    "DAGSHUB_USERNAME", "DAGSHUB_REPO", "DAGSHUB_TOKEN",
]}
