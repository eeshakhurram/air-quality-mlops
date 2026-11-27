# Air Quality Forecasting and Pollution Alert System

Forecasts PM2.5 **6 hours ahead** for 12 Beijing monitoring stations and raises an **alert** when the forecast
is >= 75 ug/m3 - with a complete MLOps lifecycle: versioned data, tracked experiments, automated pipelines,
tests and CI/CD, containers, Kubernetes, AWS deployment, monitoring and controlled retraining.

## Architecture
See `docs/architecture.md`. Short version:
```
GitHub ─► Actions CI (lint, bandit, gitleaks, pytest, regression gate, Flask+Bento containers, Trivy) ─► GHCR
   │                                          └─► deploy.yml (approval, gate) ─► ECR ─► ECS Fargate ─► CloudWatch
DagsHub: DVC storage · MLflow + Model Registry · S3 bucket
Airflow (weekly/drift) ─► Kubeflow (preprocess ─► train×4 + tune ─► evaluate/gate/register ─► package)
Flask API ─► Prometheus ─► Grafana     Feast (offline/online)     BentoML     Evidently
```

## Quick start (Windows PowerShell, Python 3.11) - full guide: `PROJECT_GUIDE.md`
```powershell
py -3.11 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
Copy-Item .env.example .env              # fill in values (names listed below)
dvc remote modify origin --local access_key_id <DAGSHUB_TOKEN>
dvc remote modify origin --local secret_access_key <DAGSHUB_TOKEN>
dvc pull
```

## Main commands
| Task | Command |
|---|---|
| Data | `python -m src.data.ingestion` · `python -m src.data.validation` · `python -m src.data.eda` |
| ML pipeline | `dvc repro` (validate → preprocess → train → tune → evaluate → report) |
| Promote / rollback | `python -m src.models.promote` · `python -m src.models.promote --version N` |
| Feature store | `python -m feature_store.materialize --check` |
| Tests | `ruff check src pipelines tests feature_store scripts` · `pytest -m "not regression"` · `pytest -m regression` |
| Flask API (dev) | `python -m src.serving.app` → http://localhost:8000 |
| API + monitoring | `docker compose up -d --build` → API :8000, Prometheus :9090, Grafana :3000 |
| BentoML | `python -m src.serving.bento_package` · `bentoml build` · `bentoml serve air_quality_forecaster:latest` |
| Kubernetes | `kubectl apply -f k8s/namespace.yaml -f k8s/api-configmap.yaml -f k8s/api-deployment.yaml -f k8s/api-service.yaml` |
| Kubeflow | `python -m pipelines.kubeflow.run_pipeline --raw-key <key> --wait` |
| Airflow | `docker compose -f pipelines/airflow/docker-compose.yaml up -d --build` → http://localhost:8080 |
| Monitoring | `python -m src.monitoring.monitor --predictions logs/api/predictions.jsonl --actuals data/raw/beijing_air_quality_raw.csv` |
| AWS | CloudFormation `infra/aws/cloudformation.yaml` + `.github/workflows/deploy.yml` (`docs/aws_deployment.md`) |

## Environment variables (names only - values in `.env`, GitHub secrets or AWS Secrets Manager)
`DAGSHUB_USERNAME`, `DAGSHUB_REPO`, `DAGSHUB_TOKEN`, `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_USERNAME`,
`MLFLOW_TRACKING_PASSWORD`, `API_KEY`, `GRAFANA_ADMIN_PASSWORD`, `AIRFLOW_URL`, `AIRFLOW_USERNAME`,
`AIRFLOW_PASSWORD`, optional `KFP_HOST`, `STORAGE_*`, `MODEL_SOURCE`, `MODEL_URI`, `APP_ENV`, `AQ_FEATURE_SOURCE`.
GitHub: secrets `DAGSHUB_TOKEN`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`; variables `AWS_REGION`,
`ECR_REPOSITORY`, `ECS_CLUSTER`, `ECS_SERVICE`, `ECS_TASK_FAMILY`, `S3_BUCKET`, `API_SECRET_ARN`.

## Documentation
`docs/dataset_card.md` · `docs/architecture.md` · `docs/api.md` · `docs/feature_store.md` · `docs/orchestration.md`
· `docs/git_workflow.md` · `docs/kubernetes.md` · `docs/aws_deployment.md` · `docs/monitoring.md` ·
`docs/security.md` · `docs/REPRODUCE.md` · `REPORT.md`

## Data versions
| Git tag | Data |
|---|---|
| `data-v1` | 2013-03-01 to 2016-02-29 |
| `data-v2` | 2013-03-01 to 2017-02-28 |

## Cleanup
`docker compose down` · `docker compose -f pipelines/airflow/docker-compose.yaml down -v` ·
`kind delete cluster --name aq-kfp` · AWS: `docs/aws_deployment.md#cleanup-after-the-demo`

Dataset: Chen, S. (2017), Beijing Multi-Site Air Quality, UCI ML Repository, CC BY 4.0.
