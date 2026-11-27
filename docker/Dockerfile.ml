# Base image for every Kubeflow pipeline step (preprocess, train, tune, evaluate, package).
# Contains our code + pinned dependencies, NO data and NO secrets (credentials come from a K8s secret).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    AQ_OUTPUT_ROOT=/tmp/aq \
    PIP_NO_CACHE_DIR=1

# libgomp1 = OpenMP runtime needed by XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt requirements-pipelines.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt -r requirements-pipelines.txt

COPY configs/ configs/
COPY src/ src/
COPY pipelines/__init__.py pipelines/__init__.py
COPY pipelines/kubeflow/ pipelines/kubeflow/

# smoke test at build time: the image must be able to import every module
RUN python -c "import src.data.validation, src.features.preprocessing, src.models.train, src.models.evaluate, pipelines.kubeflow.components.train_component; print('ML image OK')"
