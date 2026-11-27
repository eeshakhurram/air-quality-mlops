# Orchestration: roles of DVC, Airflow, Kubeflow and GitHub Actions

| Tool | Role in this project | Triggered by |
|---|---|---|
| **DVC pipeline** (`dvc.yaml`) | Reproducible developer pipeline: re-runs only changed stages, records exact data/param versions in `dvc.lock` | developer: `dvc repro` |
| **Airflow** (`ml_orchestrator_dag`) | Scheduling + data: ingests and validates data, checks drift, **decides** whether retraining is needed, uploads validated data to object storage, triggers Kubeflow and waits | weekly schedule or manual trigger (with parameters) |
| **Kubeflow Pipelines** | The ML workflow graph on Kubernetes: preprocessing, parallel training pods, tuning, evaluation gate, registration, packaging | Airflow (KFP API) or `python -m pipelines.kubeflow.run_pipeline` |
| **MLflow (DagsHub)** | Experiment tracking + Model Registry (versions, `candidate` / `champion` aliases) | every training / evaluation step |
| **GitHub Actions** | Quality gates on every push/PR: lint, security scans, tests, regression gate, image build/publish | push / pull request |

Airflow and Kubeflow do not duplicate work: Airflow owns *when* and *on which data*; Kubeflow owns
*how the model is built*. The same Python modules (`src/`) are used everywhere, so a model built by
`dvc repro`, by Kubeflow or by CI behaves identically.

## Automated vs manual steps
| Step | Mode |
|---|---|
| Ingestion, validation, drift check, retraining decision | automated (Airflow, weekly) |
| Feature engineering, training, tuning, evaluation, registration | automated (Kubeflow) |
| Quality gate (test metrics vs thresholds and baseline) | automated - failing models are never registered |
| Lint, tests, regression gate, image build | automated (GitHub Actions) - failing checks block merge |
| **Promotion to `champion`** | **manual approval**: `python -m src.models.promote` (compares against current champion) |
| Rollback | manual: `python -m src.models.promote --version N` |

## Retraining strategy
* **Scheduled**: the DAG runs `@weekly`.
* **Triggered by data**: retraining runs only if new data arrived, PSI drift > 0.2 in >= 30% of monitored
  columns, or `force_retrain=true`; otherwise the DAG takes the `skip_retraining` branch.
* **Candidate evaluation**: the new model must pass the quality gate and is compared with the current
  champion on the same test data before a human promotes it.

## Data hand-off Airflow -> Kubeflow
Airflow uploads the validated CSV to the DagsHub S3-compatible bucket (`raw/<timestamp>/...`) and passes
the object key and the file's SHA-256 to Kubeflow. The first Kubeflow step downloads exactly that file and
re-validates it. On AWS, the same code works with an S3 bucket by setting `STORAGE_*` variables.
