"""
FLASK REST API for the air-quality forecaster.

  GET  /health      application health (200 healthy / 503 no model)        - no API key needed
  GET  /model-info  model version and metadata                              - no API key needed
  POST /predict     forecast PM2.5 6 h ahead + alert flag                  - API key in prod
  POST /feedback    ground-truth PM2.5 for an earlier forecast (monitoring) - API key in prod
  GET  /metrics     Prometheus metrics

/predict accepts ONE of:
  {"history":  [ raw hourly rows ... ]}   >= 25 consecutive hours per station (same columns as data/raw)
  {"features": [ feature rows ... ]}      already engineered features (43 columns)
  {"stations": ["Dongsi", ...], "source": "feature_store"}   features from the Feast online store

Run (dev):   python -m src.serving.app
Run (prod):  gunicorn --workers 1 --threads 4 --bind 0.0.0.0:8000 "src.serving.app:create_app()"
"""
import hmac
import json
import os
import socket
import time
import uuid
from collections import defaultdict, deque
from logging.handlers import RotatingFileHandler
from threading import Lock

import pandas as pd
from flask import Flask, Response, g, jsonify, request
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from werkzeug.exceptions import HTTPException

from src.features.preprocessing import build_inference_features, min_history_hours
from src.serving import metrics as m
from src.serving.model_loader import LoadedModel, load_serving_model
from src.utils.config import load_config, load_yaml, project_path
from src.utils.logger import get_logger

logger = get_logger("api")
RAW_COLUMNS = ["datetime", "station", "pm25", "pm10", "so2", "no2", "co", "o3",
               "temp", "pres", "dewp", "rain", "wd", "wspm"]


class ApiError(Exception):
    def __init__(self, status: int, message: str, details=None, reason: str | None = None):
        super().__init__(message)
        self.status, self.message, self.details, self.reason = status, message, details, reason


def load_settings() -> dict:
    conf = load_yaml("configs/serving_config.yaml")
    env = os.getenv("APP_ENV", "dev").lower()
    if env not in ("dev", "prod"):
        raise ValueError("APP_ENV must be 'dev' or 'prod'")
    return {**conf["common"], **conf[env], "env": env}


class RateLimiter:
    """Simple per-client sliding window (protects against abusive request floods)."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = Lock()

    def allow(self, client: str) -> bool:
        now = time.monotonic()
        with self.lock:
            q = self.hits[client]
            while q and now - q[0] > 60:
                q.popleft()
            if len(q) >= self.per_minute:
                return False
            q.append(now)
            return True


def _prediction_logger(path: str):
    import logging
    plog = logging.getLogger("prediction-log")
    if not plog.handlers:
        handler = RotatingFileHandler(project_path(path), maxBytes=10_000_000, backupCount=3, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(message)s"))
        plog.addHandler(handler)
        plog.setLevel(logging.INFO)
        plog.propagate = False
    return plog


def create_app(loaded: LoadedModel | None = None, settings: dict | None = None) -> Flask:
    settings = settings or load_settings()
    cfg = load_config()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = int(settings["max_content_length_mb"] * 1024 * 1024)
    app.json.sort_keys = False
    api_key = os.getenv("API_KEY", "")
    if settings["require_api_key"] and not api_key:
        raise RuntimeError("APP_ENV=prod requires the API_KEY environment variable")

    state = {"model": loaded, "load_error": None, "started": time.time()}
    if state["model"] is None:
        try:
            state["model"] = load_serving_model()
        except Exception as exc:               # app still starts; /health reports 503
            state["load_error"] = str(exc)
            logger.error("Model could not be loaded: %s", exc)

    lm = state["model"]
    if lm is not None:
        m.MODEL_INFO.labels(model_version=lm.version, model_type=str(lm.metadata.get("model_type"))).set(1)
        m.APP_HEALTH.set(1)
    else:
        m.APP_HEALTH.set(0)
    drift = m.DriftTracker(lm.reference_stats if lm else {}, settings["drift_window"], settings["drift_update_every"])
    perf = m.PerformanceTracker(settings["feedback_window"], cfg["alerts"]["pm25_threshold"])
    limiter = RateLimiter(settings["rate_limit_per_minute"])
    plog = _prediction_logger(settings["prediction_log"])
    hostname = socket.gethostname()

    # ------------------------------------------------------------------ request hooks
    @app.before_request
    def _start():
        g.start = time.perf_counter()
        g.request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:16]
        if request.endpoint in ("predict", "feedback"):
            client = request.headers.get("X-Forwarded-For", request.remote_addr or "unknown").split(",")[0]
            if not limiter.allow(client):
                raise ApiError(429, "Too many requests - slow down", reason="rate_limited")
            if settings["require_api_key"]:
                sent = request.headers.get("X-API-Key", "")
                if not hmac.compare_digest(sent, api_key):
                    raise ApiError(401, "Missing or invalid API key (header X-API-Key)", reason="unauthorised")

    @app.after_request
    def _finish(resp):
        endpoint = request.url_rule.rule if request.url_rule else "unknown"
        if endpoint != "/metrics":
            elapsed = time.perf_counter() - getattr(g, "start", time.perf_counter())
            m.REQUESTS.labels(endpoint, request.method, str(resp.status_code)).inc()
            m.LATENCY.labels(endpoint).observe(elapsed)
            if resp.status_code >= 400:
                m.ERRORS.labels(endpoint, str(resp.status_code)).inc()
            # safe structured log: NO request body, NO API key (CloudWatch-friendly JSON line)
            logger.info(json.dumps({"event": "request", "request_id": getattr(g, "request_id", "-"),
                                    "method": request.method, "endpoint": endpoint, "status": resp.status_code,
                                    "latency_ms": round(elapsed * 1000, 1), "rows": getattr(g, "rows", 0)}))
        resp.headers["X-Request-ID"] = getattr(g, "request_id", "-")
        return resp

    @app.errorhandler(ApiError)
    def _api_error(err: ApiError):
        if err.reason:
            m.DATA_QUALITY_FAILURES.labels(reason=err.reason).inc()
        body = {"error": err.message, "request_id": getattr(g, "request_id", "-")}
        if err.details:
            body["details"] = err.details
        return jsonify(body), err.status

    @app.errorhandler(HTTPException)
    def _http_error(err: HTTPException):
        if err.code == 413:
            m.DATA_QUALITY_FAILURES.labels(reason="payload_too_large").inc()
        return jsonify({"error": err.description, "request_id": getattr(g, "request_id", "-")}), err.code

    @app.errorhandler(Exception)
    def _unexpected(err: Exception):
        logger.exception("Unhandled error (request %s)", getattr(g, "request_id", "-"))
        return jsonify({"error": "Internal server error", "request_id": getattr(g, "request_id", "-")}), 500

    # ------------------------------------------------------------------ helpers
    def _model() -> LoadedModel:
        if state["model"] is None:
            raise ApiError(503, "Model not loaded", details=state["load_error"])
        return state["model"]

    def _json_body() -> dict:
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise ApiError(400, "Request body must be a JSON object", reason="malformed_json")
        return body

    def _validate_history(rows) -> pd.DataFrame:
        from src.data.validation import build_schema
        if not isinstance(rows, list) or not rows:
            raise ApiError(400, "'history' must be a non-empty list of hourly rows", reason="malformed_input")
        if len(rows) > settings["max_history_rows"]:
            raise ApiError(413, f"At most {settings['max_history_rows']} history rows per request",
                           reason="too_many_rows")
        df = pd.DataFrame(rows)
        missing = [c for c in RAW_COLUMNS if c not in df.columns]
        if missing:
            raise ApiError(400, "Missing required fields", details={"missing": missing}, reason="missing_fields")
        df = df[RAW_COLUMNS].copy()
        try:
            df["datetime"] = pd.to_datetime(df["datetime"], errors="raise")
        except (ValueError, TypeError) as exc:
            raise ApiError(400, "Invalid 'datetime' value", details=str(exc)[:200], reason="invalid_datetime")
        numeric = [c for c in RAW_COLUMNS if c not in ("datetime", "station", "wd")]
        bad_numbers = [c for c in numeric if pd.to_numeric(df[c], errors="coerce").isna().sum()
                       > df[c].isna().sum()]
        if bad_numbers:
            raise ApiError(422, "Non-numeric values", details={"columns": bad_numbers}, reason="invalid_type")
        df[numeric] = df[numeric].apply(pd.to_numeric)
        try:
            build_schema(cfg).validate(df, lazy=True)
        except Exception as exc:                        # pandera SchemaErrors -> 422 with a short summary
            fc = getattr(exc, "failure_cases", None)
            details = (fc[["column", "check"]].drop_duplicates().astype(str).to_dict(orient="records")[:20]
                       if fc is not None else str(exc)[:300])
            raise ApiError(422, "Input failed data validation", details=details, reason="schema_validation")
        return df

    def _respond(lm: LoadedModel, feats: pd.DataFrame, preds) -> dict:
        horizon = int(lm.metadata["forecast_horizon_hours"])
        threshold = float(lm.metadata["alert_threshold_pm25"])
        out = []
        monitored = list(lm.reference_stats) or ["pm25"]
        for (_, row), p in zip(feats.iterrows(), preds):
            p = max(float(p), 0.0)
            observed = pd.Timestamp(row["datetime"]) if "datetime" in row else None
            forecast_for = (observed + pd.Timedelta(hours=horizon)).isoformat() if observed is not None else None
            observed_iso = observed.isoformat() if observed is not None else None
            item = {"station": row.get("station"), "observed_at": observed_iso,
                    "forecast_for": forecast_for, "predicted_pm25": round(p, 1), "alert": p >= threshold,
                    "alert_threshold": threshold, "model_version": lm.version}
            out.append(item)
            m.PREDICTIONS.labels(lm.version, str(item["alert"]).lower()).inc()
            m.PREDICTED_PM25.labels(lm.version).observe(p)
            if item["station"] and forecast_for:
                perf.remember(item["station"], forecast_for, p, lm.version)
            plog.info(json.dumps({"ts": time.time(), "request_id": g.request_id, **item,
                                  "inputs": {c: float(row[c]) for c in monitored if c in row}}))
        drift.add([{c: float(r[c]) for c in monitored if c in r} for _, r in feats.iterrows()])
        g.rows = len(out)
        return {"request_id": g.request_id, "model_version": lm.version,
                "horizon_hours": horizon, "predictions": out}

    # ------------------------------------------------------------------ endpoints
    @app.get("/health")
    def health():
        lm = state["model"]
        body = {"status": "ok" if lm else "unavailable", "model_loaded": lm is not None,
                "model_version": lm.version if lm else None, "environment": settings["env"],
                "served_by": hostname, "uptime_seconds": round(time.time() - state["started"], 1)}
        return jsonify(body), 200 if lm else 503

    @app.get("/model-info")
    def model_info():
        lm = _model()
        keep = ["model_name", "model_version", "model_type", "run_id", "target", "forecast_horizon_hours",
                "alert_threshold_pm25", "min_history_hours_for_inference", "data_end_date", "git_commit",
                "test_metrics", "promoted_at_utc", "source"]
        info = {k: lm.metadata.get(k) for k in keep if k in lm.metadata}
        info["n_features"] = len(lm.metadata["feature_columns"])
        info["feature_columns"] = lm.metadata["feature_columns"]
        return jsonify(info)

    @app.post("/predict")
    def predict():
        lm = _model()
        body = _json_body()
        modes = [k for k in ("history", "features", "stations") if k in body]
        if len(modes) != 1:
            raise ApiError(400, "Send exactly one of 'history', 'features' or 'stations'", reason="malformed_input")
        mode = modes[0]
        if mode == "history":
            history = _validate_history(body["history"])
            try:
                feats = build_inference_features(history, cfg)
            except ValueError:
                raise ApiError(422, f"Not enough consecutive hourly history: need >= {min_history_hours(cfg)} "
                                    "complete hours per station", reason="insufficient_history")
        elif mode == "features":
            rows = body["features"]
            if not isinstance(rows, list) or not rows or len(rows) > settings["max_feature_rows"]:
                raise ApiError(400, f"'features' must be a list of 1-{settings['max_feature_rows']} rows",
                               reason="malformed_input")
            feats = pd.DataFrame(rows)
            missing = [c for c in lm.metadata["feature_columns"] if c not in feats.columns]
            if missing:
                raise ApiError(400, "Missing feature columns", details={"missing": missing}, reason="missing_fields")
        else:
            stations = body["stations"]
            if not isinstance(stations, list) or not stations or not set(stations) <= set(cfg["stations"]):
                raise ApiError(422, "'stations' must be a list of known station names", reason="unknown_station")
            try:
                from src.features.feast_store import get_online_features
                feats = get_online_features(stations)
            except ImportError:
                raise ApiError(501, "Feature store support is not installed in this deployment")
            except Exception as exc:
                raise ApiError(503, "Feature store unavailable", details=str(exc)[:200])
        X = feats[lm.metadata["feature_columns"]].apply(pd.to_numeric, errors="coerce").astype("float32")
        if X.isna().any().any():
            raise ApiError(422, "Feature values missing or not numeric", reason="invalid_features")
        return jsonify(_respond(lm, feats, lm.model.predict(X)))

    @app.post("/feedback")
    def feedback():
        body = _json_body()
        try:
            station, forecast_for = str(body["station"]), pd.Timestamp(body["forecast_for"]).isoformat()
            actual = float(body["actual_pm25"])
        except (KeyError, ValueError, TypeError):
            raise ApiError(400, "Need 'station', 'forecast_for' (ISO time) and numeric 'actual_pm25'",
                           reason="malformed_feedback")
        if not 0 <= actual <= 1500:
            raise ApiError(422, "'actual_pm25' outside plausible range 0-1500", reason="invalid_feedback")
        result = perf.feedback(station, forecast_for, actual)
        if result is None:
            raise ApiError(404, "No forecast found for this station and time (send feedback to the same replica "
                                "that made the prediction, or use offline evaluation)")
        return jsonify({"request_id": g.request_id, **result})

    @app.get("/metrics")
    def metrics_endpoint():
        return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)

    return app


if __name__ == "__main__":
    # development server only: localhost by default (containers use gunicorn, see gunicorn.conf.py)
    create_app().run(host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")), debug=False)
