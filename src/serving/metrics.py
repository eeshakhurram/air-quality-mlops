"""Prometheus metrics + live drift and performance tracking for the API (scraped at GET /metrics)."""
from collections import deque
from threading import Lock

import numpy as np
from prometheus_client import Counter, Gauge, Histogram

REQUESTS = Counter("aq_api_requests_total", "HTTP requests", ["endpoint", "method", "status"])
ERRORS = Counter("aq_api_errors_total", "HTTP responses with status >= 400", ["endpoint", "status"])
LATENCY = Histogram("aq_api_request_latency_seconds", "Request latency", ["endpoint"],
                    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5))
PREDICTIONS = Counter("aq_predictions_total", "Predicted station-rows", ["model_version", "alert"])
PREDICTED_PM25 = Histogram("aq_predicted_pm25", "Distribution of predicted PM2.5", ["model_version"],
                           buckets=(10, 25, 50, 75, 100, 150, 250, 400))
DATA_QUALITY_FAILURES = Counter("aq_data_quality_failures_total", "Rejected inputs", ["reason"])
MODEL_INFO = Gauge("aq_model_info", "Currently served model (value 1)", ["model_version", "model_type"])
APP_HEALTH = Gauge("aq_app_healthy", "1 if the model is loaded and the app can serve predictions")
INPUT_DRIFT = Gauge("aq_input_drift_psi", "PSI between recent inputs and training data", ["feature"])
FEEDBACK = Counter("aq_feedback_total", "Ground-truth labels received")
ROLLING_MAE = Gauge("aq_model_rolling_mae", "MAE of recent predictions with ground truth", ["model_version"])
ROLLING_ALERT_RECALL = Gauge("aq_model_rolling_alert_recall", "Alert recall on recent labelled predictions",
                             ["model_version"])


def psi_from_reference(values: np.ndarray, ref: dict) -> float:
    edges = np.concatenate([[-np.inf], np.asarray(ref["inner_edges"], dtype=float), [np.inf]])
    cur = np.histogram(values, edges)[0] / max(len(values), 1)
    ref_shares = np.clip(np.asarray(ref["shares"], dtype=float), 1e-6, None)
    cur = np.clip(cur, 1e-6, None)
    return float(np.sum((cur - ref_shares) * np.log(cur / ref_shares)))


class DriftTracker:
    """Keeps the last N input values per feature and updates the PSI gauge periodically."""

    def __init__(self, reference: dict, window: int, update_every: int):
        self.reference = reference
        self.values = {c: deque(maxlen=window) for c in reference}
        self.update_every = update_every
        self.seen = 0
        self.lock = Lock()

    def add(self, rows: list[dict]) -> None:
        if not self.reference:
            return
        with self.lock:
            for row in rows:
                for c, buf in self.values.items():
                    v = row.get(c)
                    if v is not None and np.isfinite(v):
                        buf.append(float(v))
            self.seen += len(rows)
            if self.seen >= self.update_every:
                self.seen = 0
                for c, buf in self.values.items():
                    if len(buf) >= 50:
                        INPUT_DRIFT.labels(feature=c).set(psi_from_reference(np.asarray(buf), self.reference[c]))


class PerformanceTracker:
    """Joins ground-truth feedback with earlier predictions -> rolling MAE and alert recall."""

    def __init__(self, window: int, threshold: float):
        self.pending: dict[tuple, tuple] = {}
        self.errors = deque(maxlen=window)
        self.alerts = deque(maxlen=window)
        self.threshold = threshold
        self.lock = Lock()

    def remember(self, station: str, forecast_for: str, predicted: float, version: str) -> None:
        with self.lock:
            if len(self.pending) > 50_000:                       # bounded memory
                self.pending.pop(next(iter(self.pending)))
            self.pending[(station, forecast_for)] = (predicted, version)

    def feedback(self, station: str, forecast_for: str, actual: float) -> dict | None:
        with self.lock:
            hit = self.pending.pop((station, forecast_for), None)
            if hit is None:
                return None
            predicted, version = hit
            self.errors.append(abs(predicted - actual))
            if actual >= self.threshold:
                self.alerts.append(predicted >= self.threshold)
            mae = float(np.mean(self.errors))
            ROLLING_MAE.labels(model_version=version).set(mae)
            if self.alerts:
                ROLLING_ALERT_RECALL.labels(model_version=version).set(float(np.mean(self.alerts)))
            FEEDBACK.inc()
            return {"predicted_pm25": predicted, "actual_pm25": actual, "abs_error": abs(predicted - actual),
                    "rolling_mae": mae, "model_version": version}
