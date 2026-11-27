# REST API documentation (Flask)

Base URL: local `http://localhost:8000` · Docker Compose `http://localhost:8000` · AWS `http://<task-public-ip>:8000`
Production (`APP_ENV=prod`): `/predict` and `/feedback` need the header `X-API-Key: <key>`.

| Method | Path | Purpose | Success | Errors |
|---|---|---|---|---|
| GET | `/health` | liveness/readiness; model loaded? which version? which replica? | 200 | 503 no model |
| GET | `/model-info` | model name, version, type, run id, horizon, threshold, features, test metrics | 200 | 503 |
| POST | `/predict` | PM2.5 forecast 6 h ahead + alert flag per station | 200 | 400, 401, 413, 422, 429, 501, 503 |
| POST | `/feedback` | ground-truth PM2.5 for an earlier forecast (live performance metric) | 200 | 400, 401, 404, 422 |
| GET | `/metrics` | Prometheus metrics | 200 | - |

## POST /predict - request formats (send exactly one)
1. **Raw history** (normal use): `{"history": [<hourly rows>]}` with >= 25 consecutive hours per station.
   Row fields: `datetime, station, pm25, pm10, so2, no2, co, o3, temp, pres, dewp, rain, wd, wspm`.
2. **Engineered features**: `{"features": [<rows with the 43 feature columns>]}` (max 500 rows).
3. **Feature store** (needs Feast online store): `{"stations": ["Dongsi", "Tiantan"]}`.

Example files (created by `python scripts/make_example_requests.py`): `docs/examples/predict_request.json`,
`predict_request_invalid.json`, `predict_request_feature_store.json`.

### Example (Windows PowerShell, `curl.exe`)
```powershell
curl.exe -s http://localhost:8000/health
curl.exe -s -X POST http://localhost:8000/predict -H "Content-Type: application/json" -H "X-API-Key: $env:API_KEY" --data "@docs/examples/predict_request.json"
```
Response:
```json
{
  "request_id": "a505f6ffd46f4cde",
  "model_version": "2",
  "horizon_hours": 6,
  "predictions": [
    {"station": "Dongsi", "observed_at": "2017-02-28T23:00:00", "forecast_for": "2017-03-01T05:00:00",
     "predicted_pm25": 40.6, "alert": false, "alert_threshold": 75.0, "model_version": "2"}
  ]
}
```
Invalid value (`pm25: 99999`) -> **422**:
```json
{"error": "Input failed data validation", "request_id": "...", "details": [{"column": "pm25", "check": "in_range(0, 1500)"}]}
```

## Status codes
| Code | When |
|---|---|
| 400 | body not JSON, missing fields, wrong format, two input modes at once, bad datetime |
| 401 | missing/wrong `X-API-Key` (prod) |
| 404 | `/feedback` for an unknown forecast; unknown route |
| 405 | wrong HTTP method |
| 413 | body > 2 MB or > 2000 history rows |
| 422 | values outside valid ranges, unknown station, too little history, non-numeric values |
| 429 | more than 120 requests/minute from one client (prod) |
| 501 / 503 | feature store not installed / model or feature store unavailable |

## Safety
* Request bodies and API keys are never written to the application log (JSON line per request: id, endpoint,
  status, latency, number of rows). Prediction outputs + monitored input values (environmental readings, no
  personal data) go to `logs/predictions.jsonl` (rotating, 3 x 10 MB) for drift monitoring.
* Input validation uses the same Pandera schema as the training pipeline.

## BentoML path (alternative serving, requirement 12.2)
`POST http://localhost:3000/predict` with `{"history": [...]}` (same rows), `POST /model_info`,
`GET /livez`, `GET /readyz`. Invalid requests return 400 with the validation message.

## Why no Hugging Face model
The task is tabular time-series regression on sensor data; gradient-boosted trees (XGBoost) are the
appropriate model family. A pretrained transformer would add cost and latency without a suitable pretrained
model for this data, so Hugging Face integration is "not appropriate" in the sense of requirement 3.8.
