"""API TESTS for the Flask service: endpoints, validation, status codes, auth, limits, metrics, safe logging."""
import logging

import numpy as np
import pandas as pd
import pytest
from xgboost import XGBRegressor

from src.features.preprocessing import get_feature_columns, split_by_time, target_column_name
from src.serving.model_loader import LoadedModel

API_KEY = "test-key-123"


def _settings(**over):
    base = {"model_dir": "models/champion", "max_history_rows": 2000, "max_feature_rows": 500,
            "max_content_length_mb": 2, "prediction_log": "logs/test_predictions.jsonl", "drift_window": 300,
            "drift_update_every": 5, "feedback_window": 100, "require_api_key": False,
            "rate_limit_per_minute": 1000, "log_level": "INFO", "env": "dev"}
    base.update(over)
    return base


@pytest.fixture(scope="module")
def loaded(cfg, features_df):
    train, _, _ = split_by_time(features_df, cfg)
    cols = get_feature_columns(cfg)
    model = XGBRegressor(n_estimators=60, max_depth=4, n_jobs=2, random_state=0)
    model.fit(train[cols], train[target_column_name(cfg)])
    meta = {"model_name": "air-quality-pm25-forecaster", "model_version": "7", "model_type": "xgboost",
            "target": target_column_name(cfg), "forecast_horizon_hours": 6, "feature_columns": cols,
            "min_history_hours_for_inference": 25, "alert_threshold_pm25": 75.0}
    ref = {c: {"inner_edges": list(np.quantile(train[c], np.linspace(0.1, 0.9, 9))), "shares": [0.1] * 10}
           for c in ["pm25", "temp"]}
    return LoadedModel(model, meta, ref)


@pytest.fixture()
def client(loaded):
    from src.serving.app import create_app
    return create_app(loaded=loaded, settings=_settings()).test_client()


@pytest.fixture(scope="module")
def history(raw_df):
    last = raw_df["datetime"].max()
    h = raw_df[(raw_df["datetime"] > last - pd.Timedelta(hours=30)) & raw_df["station"].isin(["Dongsi", "Tiantan"])]
    h = h.assign(datetime=h["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S"))
    return h.to_dict(orient="records")


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.get_json()["model_loaded"] and r.get_json()["model_version"] == "7"


def test_health_503_without_model(monkeypatch):
    from src.serving import app as app_module
    monkeypatch.setattr(app_module, "load_serving_model", lambda: (_ for _ in ()).throw(FileNotFoundError("x")))
    c = app_module.create_app(settings=_settings()).test_client()
    assert c.get("/health").status_code == 503
    assert c.post("/predict", json={"history": [{}]}).status_code == 503


def test_model_info(client):
    body = client.get("/model-info").get_json()
    assert body["model_version"] == "7" and body["n_features"] == 43


def test_predict_from_history(client, history):
    r = client.post("/predict", json={"history": history})
    assert r.status_code == 200, r.get_json()
    preds = r.get_json()["predictions"]
    assert {p["station"] for p in preds} == {"Dongsi", "Tiantan"}
    p = preds[0]
    assert p["model_version"] == "7" and isinstance(p["alert"], bool) and p["predicted_pm25"] >= 0
    assert pd.Timestamp(p["forecast_for"]) - pd.Timestamp(p["observed_at"]) == pd.Timedelta(hours=6)
    assert r.headers["X-Request-ID"]


def test_predict_from_features(client, features_df, cfg):
    rows = features_df[get_feature_columns(cfg) + ["station", "datetime"]].head(3).copy()
    rows["datetime"] = rows["datetime"].astype(str)
    r = client.post("/predict", json={"features": rows.to_dict(orient="records")})
    assert r.status_code == 200 and len(r.get_json()["predictions"]) == 3


@pytest.mark.parametrize("payload,status", [
    ("not json", 400),
    ({"history": [], "features": []}, 400),                       # two modes at once
    ({"history": []}, 400),                                        # empty
    ({"history": [{"station": "Dongsi"}]}, 400),                   # missing fields
    ({"features": [{"pm25": 1}]}, 400),                            # missing feature columns
    ({"stations": ["Lahore"]}, 422),                               # unknown station
])
def test_malformed_requests(client, payload, status):
    if isinstance(payload, str):
        r = client.post("/predict", data=payload, content_type="application/json")
    else:
        r = client.post("/predict", json=payload)
    assert r.status_code == status
    assert "error" in r.get_json()


def test_invalid_values_rejected(client, history):
    bad = [dict(history[0], pm25=99999)] + history[1:]
    r = client.post("/predict", json={"history": bad})
    assert r.status_code == 422 and r.get_json()["error"] == "Input failed data validation"
    bad_type = [dict(history[0], temp="hot")] + history[1:]
    assert client.post("/predict", json={"history": bad_type}).status_code == 422
    bad_date = [dict(history[0], datetime="yesterday")] + history[1:]
    assert client.post("/predict", json={"history": bad_date}).status_code == 400


def test_insufficient_history(client, history):
    r = client.post("/predict", json={"history": history[:10]})
    assert r.status_code == 422 and "consecutive" in r.get_json()["error"]


def test_wrong_method_and_unknown_route(client):
    assert client.get("/predict").status_code == 405
    assert client.get("/does-not-exist").status_code == 404


def test_api_key_required_in_prod(loaded, history, monkeypatch):
    from src.serving.app import create_app
    monkeypatch.setenv("API_KEY", API_KEY)
    c = create_app(loaded=loaded, settings=_settings(require_api_key=True, env="prod")).test_client()
    assert c.post("/predict", json={"history": history}).status_code == 401
    assert c.post("/predict", json={"history": history}, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/predict", json={"history": history}, headers={"X-API-Key": API_KEY}).status_code == 200
    assert c.get("/health").status_code == 200                      # health stays public for probes


def test_prod_without_api_key_refuses_to_start(loaded, monkeypatch):
    from src.serving.app import create_app
    monkeypatch.delenv("API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        create_app(loaded=loaded, settings=_settings(require_api_key=True, env="prod"))


def test_rate_limit(loaded, history):
    from src.serving.app import create_app
    c = create_app(loaded=loaded, settings=_settings(rate_limit_per_minute=2)).test_client()
    codes = [c.post("/predict", json={"history": history}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_payload_too_large(loaded):
    from src.serving.app import create_app
    c = create_app(loaded=loaded, settings=_settings(max_content_length_mb=0.001)).test_client()
    assert c.post("/predict", data="x" * 5000, content_type="application/json").status_code == 413


def test_too_many_rows(loaded, history):
    from src.serving.app import create_app
    c = create_app(loaded=loaded, settings=_settings(max_history_rows=5)).test_client()
    assert c.post("/predict", json={"history": history}).status_code == 413


def test_feedback_updates_performance_metric(client, history):
    pred = client.post("/predict", json={"history": history}).get_json()["predictions"][0]
    r = client.post("/feedback", json={"station": pred["station"], "forecast_for": pred["forecast_for"],
                                       "actual_pm25": pred["predicted_pm25"] + 10})
    assert r.status_code == 200 and r.get_json()["abs_error"] == pytest.approx(10, abs=0.2)
    assert client.post("/feedback", json={"station": "Dongsi", "forecast_for": "2001-01-01T00:00:00",
                                          "actual_pm25": 5}).status_code == 404
    assert client.post("/feedback", json={"station": "Dongsi"}).status_code == 400
    assert "aq_model_rolling_mae" in client.get("/metrics").get_data(as_text=True)


def test_metrics_exposed(client, history):
    client.post("/predict", json={"history": history})
    client.post("/predict", json={"history": []})
    text = client.get("/metrics").get_data(as_text=True)
    for name in ["aq_api_requests_total", "aq_api_errors_total", "aq_api_request_latency_seconds_bucket",
                 "aq_predictions_total", "aq_data_quality_failures_total", "aq_model_info", "aq_app_healthy"]:
        assert name in text, name
    assert 'model_version="7"' in text


def test_inputs_not_logged(client, history, caplog):
    caplog.set_level(logging.INFO)
    marker = 123.456
    rows = [dict(r, pm10=marker) for r in history]
    client.post("/predict", json={"history": rows})
    assert str(marker) not in caplog.text            # request bodies never appear in application logs
