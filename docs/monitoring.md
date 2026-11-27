# Monitoring, alerts and retraining runbook

## What is monitored
| Signal | Where | Metric / file |
|---|---|---|
| Request count, error rate | Prometheus + Grafana | `aq_api_requests_total`, `aq_api_errors_total` |
| Latency | Prometheus + Grafana | `aq_api_request_latency_seconds` (p50/p95/p99) |
| Application health | Prometheus, K8s probes, ECS health check | `aq_app_healthy`, `up`, `/health` |
| Model version per prediction | metrics + prediction log | `aq_predictions_total{model_version}`, `model_version` field |
| Data-quality failures | Prometheus | `aq_data_quality_failures_total{reason}` |
| Input drift (live) | Prometheus | `aq_input_drift_psi{feature}` (PSI vs training data) |
| Input drift + data quality (offline) | Evidently | `reports/monitoring/evidently_report.html` |
| Performance with ground truth | Prometheus (live) + monitor.py (offline) | `aq_model_rolling_mae`, `performance_with_labels` |
| AWS infrastructure + logs | CloudWatch | ECS CPU/memory, log group `/ecs/air-quality-api`, alarms |
| Resource use (local) | Grafana | `process_cpu_seconds_total`, `process_resident_memory_bytes` |

## Alerts (monitoring/prometheus/alert_rules.yml + Grafana + CloudWatch)

### ApiDown
`up == 0` for 1 min. **Investigate:** `docker compose ps` / `kubectl get pods`, container logs, `/health`.
Model file missing -> `dvc pull models/champion`, rebuild image. **Fix:** restart; roll back if a new version
caused it (`kubectl rollout undo`, or redeploy previous image tag on AWS).

### HighErrorRate
> 5% of requests fail for 1 min (CloudWatch: > 10 errors / 5 min). **Investigate:** Grafana "Request rate by
status" (4xx = client/input problem, 5xx = server bug), `aq_data_quality_failures_total` by reason, logs filtered
by status. **Fix:** 4xx - contact client / data source; 5xx - roll back the last deployment.

### HighPredictionLatency
p95 `/predict` > 1 s for 2 min. **Investigate:** CPU/memory panel, request size (rows), replicas. **Fix:** scale out
(`kubectl scale`, ECS desired count), larger task size.

### InputDataDrift
max PSI > 0.2 for 1 min. **Investigate:** which feature (Grafana drift panel), run the Evidently report
(`python -m src.monitoring.monitor ...`), check sensors/data source and season. **Fix:** if the data source is
broken - fix ingestion; if the world changed - **retrain** (below).

### DataQualityFailures
> 10 rejected inputs in 5 min. **Investigate:** reasons (`schema_validation`, `missing_fields`, ...).
**Fix:** upstream data feed; the model is protected because invalid inputs are rejected, not predicted.

### ModelPerformanceDegraded
rolling MAE with ground truth > 15 ug/m3. **Investigate:** offline performance per model version in
`monitoring_summary.json`; compare with the champion's test metrics. **Fix:** retrain; if a new version is worse,
roll back.

## How retraining is initiated
1. **Scheduled:** Airflow DAG `air_quality_ml_orchestrator` runs `@weekly`.
2. **Condition-based:** the DAG's drift/new-data check (`src/monitoring/drift.py`) branches to retraining.
3. **Monitoring-triggered:** `python -m src.monitoring.monitor --trigger-retraining ...` starts the DAG through
   the Airflow REST API when Evidently drift share >= 0.5, MAE > 15 or alert recall < 0.5.
4. **Manual:** `python -m src.monitoring.trigger_retraining --reason "..."` or the Airflow UI.

The DAG revalidates data and triggers Kubeflow, which trains, tunes and evaluates a **candidate**. Only a candidate
that passes the quality gate is registered; it is compared with the **champion** on the same test data and a
human promotes it (`python -m src.models.promote`). CI regression tests and the deployment approval gate run
before AWS is updated. Rollback: `python -m src.models.promote --version N` (registry) and redeploying an older
image tag (`deploy.yml` -> Run workflow -> image_tag).
