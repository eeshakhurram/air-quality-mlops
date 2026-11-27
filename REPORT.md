# Air Quality Forecasting and Pollution Alert System - Technical Report

> Fill in every `<...>` with your own results (from `reports/`, MLflow and screenshots) before submitting.

**Team:** <Student A name> (Student 1 + Student 2 roles), <Student B name> (Student 3 role)
**Repository:** <GitHub URL> · **DagsHub:** <DagsHub URL> · **API endpoint (during demo):** <http://ip:8000>

## 1. Problem and dataset
Forecast PM2.5 six hours ahead for 12 Beijing stations and raise an alert at >= 75 ug/m3.
Dataset: UCI Beijing Multi-Site Air Quality (CC BY 4.0), hourly 2013-03-01 to 2017-02-28, 420,768 rows,
6 pollutants + 6 weather variables. Details, limitations and licence: `docs/dataset_card.md`.
<Insert EDA figure reports/figures/eda_pm25_monthly.png and share of hours above 75: x%>

## 2. Architecture
See `docs/architecture.md` (system + workflow diagrams). <Insert both diagrams>

## 3. Data pipeline, versioning and reproducibility
Ingestion -> Pandera validation (quality gate) -> preprocessing (gap filling, 43 features, chronological split
with 6 h gaps). Raw data versioned with `dvc add`; pipeline stages in `dvc.yaml`, versions in `dvc.lock`; remote on
DagsHub. Two data versions (tags `data-v1`, `data-v2`) and restore demonstration: <screenshot>.

## 4. Feature store (Feast)
Entity `station`, event timestamp, feature view `pm25_station_features` (43 features, TTL 2 h); offline Parquet,
online SQLite; materialization, online retrieval used by `/predict {"stations": [...]}`; skew test identical
values. Production choice and limits: `docs/feature_store.md`.

## 5. Models and results
Persistence baseline, Ridge, Random Forest, XGBoost, tuned XGBoost (random search, 10 trials).
<Paste reports/model_comparison.md: validation table + test results vs baseline + quality gate>
Selected model: <name> because <lowest validation RMSE, passes gate, alert recall x>.

## 6. Experiment tracking and model registry
Every run logs params, metrics, duration, plots, model, configs, git commit, DVC hashes, Feast repo hash
(DagsHub MLflow). Registry `air-quality-pm25-forecaster`: aliases `candidate` / `champion`, versions <1..n>,
promotion and rollback: <screenshots>.

## 7. Orchestration (Airflow + Kubeflow)
Roles: `docs/orchestration.md`. Airflow DAG (weekly + manual, retries, branch on drift/new data, triggers KFP).
Kubeflow pipeline (preprocess -> 4 parallel train pods + tune -> evaluate/gate/register -> conditional package).
<screenshots of both>

## 8. Testing and CI/CD
pytest: unit, data, model, API, feature store, BentoML, drift, monitoring, storage, integration, regression,
orchestration (<n> tests). CI: ruff, bandit, gitleaks, pip-audit, pytest + coverage, regression gate on the real
champion, container build + run tests (Flask + BentoML), Trivy, ML image to GHCR. CD: approval gate, regression
gate, ECR push, ECS rolling deploy with circuit breaker, rollback by image tag. Evidence of a blocked PR: <screenshot>.

## 9. Serving
Flask API (`docs/api.md`) with validation, status codes, API key, rate limit, safe logging, Prometheus metrics,
gunicorn. BentoML service packaging the approved model (from `models/champion` or MLflow `@champion`).
Hugging Face: not appropriate for this tabular task (explained in `docs/api.md`).

## 10. Containers and Kubernetes
Images: `Dockerfile.ml` (KFP steps), `Dockerfile.api` (non-root, healthcheck, no data/secrets), Airflow image,
Bento container. Docker Compose: API + Prometheus + Grafana. Kubernetes: 3 replicas, probes, scaling,
self-healing, load balancing and limitations (`docs/kubernetes.md`). <screenshots>

## 11. AWS deployment
Services, access control, cost control, reproduction and cleanup: `docs/aws_deployment.md`.
Endpoint: <...>. Evidence: ECR image + scan, ECS service, CloudWatch logs + alarm, S3 model package, valid
prediction from your PC. <screenshots>

## 12. Monitoring, alerting and retraining
Metrics, dashboards, alert thresholds, investigation steps and retraining paths: `docs/monitoring.md`.
Demonstrated: Grafana dashboard, firing alert (<which>), Evidently drift report, retraining triggered by
<schedule / drift>, candidate vs champion decision, promotion, rollback. <screenshots>

## 13. Security, privacy and ethics
`docs/security.md` (measures, limitations, fairness, explainability, potential harm, risk assessment with 5 risks).

## 14. Automated vs manual steps
| Step | Automated / manual |
|---|---|
| CI checks on push/PR, data validation, training, tuning, evaluation gate, registration | automated |
| Scheduled / drift-triggered retraining (Airflow -> Kubeflow) | automated |
| Promotion candidate -> champion | manual approval (`promote.py`) |
| Production deployment | automatic after CI, waits for environment approval |
| Rollback | manual (registry version / image tag) |

## 15. Limitations and future work
<e.g. single-city data, no HTTPS/load balancer on AWS, local kind cluster, file-based Feast offline store,
in-memory feedback matching; next: ALB + HTTPS, EKS, Redis online store, canary releases>

## 16. Individual contribution statement
| Member | Role(s) | Main contributions |
|---|---|---|
| <Student A> | Student 1 (Data & ML) + Student 2 (MLOps & Automation) | <dataset, validation, features, training, tuning, evaluation, registry, DVC, MLflow, GitHub workflow, DagsHub, DVC pipeline, tests, CI/CD, Airflow, Kubeflow, Feast> |
| <Student B> | Student 3 (Deployment & Reliability) | <Flask API, BentoML, Docker/Compose, Kubernetes, AWS, monitoring, alerts, security> |
Both members reviewed each other's code and can explain the end-to-end workflow.
