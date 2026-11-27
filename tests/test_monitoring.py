"""MONITORING TESTS: Evidently drift report, performance with ground truth, retraining decision and trigger."""
import json

import numpy as np
import pandas as pd
import pytest

from src.monitoring import monitor


def _pred_log(tmp_path, shift: float = 0.0, n: int = 300):
    rng = np.random.default_rng(0)
    times = pd.date_range("2016-01-01", periods=n, freq="h")
    path = tmp_path / "predictions.jsonl"
    with open(path, "w") as f:
        for t in times:
            rec = {"station": "Dongsi", "observed_at": str(t), "forecast_for": str(t + pd.Timedelta(hours=6)),
                   "predicted_pm25": 50 + shift + rng.normal(0, 5), "alert": False, "model_version": "2",
                   "inputs": {"pm25": 50 + shift + rng.normal(0, 10), "temp": 5 + rng.normal(0, 3)}}
            f.write(json.dumps(rec) + "\n")
    return path


def _reference(n=2000):
    rng = np.random.default_rng(1)
    return pd.DataFrame({"pm25": 50 + rng.normal(0, 10, n), "temp": 5 + rng.normal(0, 3, n)})


def test_no_drift_on_similar_data(tmp_path):
    pytest.importorskip("evidently")
    preds = monitor.load_prediction_log(_pred_log(tmp_path))
    res = monitor.evidently_drift(_reference(), preds, ["pm25", "temp"], tmp_path / "r.html")
    assert res["drift_share"] < 0.5 and (tmp_path / "r.html").exists()


def test_drift_detected_on_shifted_inputs(tmp_path):
    pytest.importorskip("evidently")
    preds = monitor.load_prediction_log(_pred_log(tmp_path, shift=60))
    res = monitor.evidently_drift(_reference(), preds, ["pm25", "temp"], tmp_path / "r.html")
    assert "pm25" in res["drifted_columns"]


def test_performance_with_labels(tmp_path):
    preds = monitor.load_prediction_log(_pred_log(tmp_path))
    actuals = preds[["station", "forecast_for"]].rename(columns={"forecast_for": "datetime"})
    actuals["pm25"] = preds["predicted_pm25"] + 4.0                       # every forecast 4 ug/m3 too low
    perf = monitor.performance_with_labels(preds, actuals, threshold=75)
    assert perf["labelled_predictions"] == 300
    assert perf["per_model_version"]["2"]["mae"] == pytest.approx(4.0, abs=1e-6)


def test_decision_thresholds(cfg):
    m = cfg["monitoring"]
    assert not monitor.decide({"drift_share": 0.1}, {"per_model_version": {"2": {"mae": 5, "alert_recall": 0.9}}},
                              m)["retrain_recommended"]
    bad = monitor.decide({"drift_share": 0.9, "drifted_columns": ["pm25"]},
                         {"per_model_version": {"2": {"mae": 40, "alert_recall": 0.1}}}, m)
    assert bad["retrain_recommended"] and len(bad["reasons"]) == 3


def test_trigger_retraining_calls_airflow_api(monkeypatch):
    from src.monitoring import trigger_retraining as tr
    calls = []

    class Resp:
        def __init__(self, data):
            self.data = data

        def raise_for_status(self):
            pass

        def json(self):
            return self.data

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append((url, json, headers))
        return Resp({"access_token": "tok"} if url.endswith("/auth/token") else
                    {"dag_run_id": "manual__x", "state": "queued"})

    monkeypatch.setattr(tr.requests, "post", fake_post)
    monkeypatch.setenv("AIRFLOW_URL", "http://airflow:8080")
    out = tr.trigger_dag("air_quality_ml_orchestrator", {"force_retrain": True}, "drift")
    assert out["state"] == "queued"
    assert calls[1][0] == "http://airflow:8080/api/v2/dags/air_quality_ml_orchestrator/dagRuns"
    assert calls[1][1]["conf"] == {"force_retrain": True} and calls[1][2]["Authorization"] == "Bearer tok"
