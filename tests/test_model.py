"""MODEL TESTS: output shape, valid predictions, metrics, quality-gate logic."""
import numpy as np
import pytest
from xgboost import XGBRegressor

from src.features.preprocessing import get_feature_columns, split_by_time, target_column_name
from src.models.baselines import PersistenceBaseline
from src.models.common import regression_and_alert_metrics
from src.models.evaluate import check_quality_gate


@pytest.fixture(scope="module")
def trained(cfg, features_df):
    train, val, test = split_by_time(features_df, cfg)
    cols, target = get_feature_columns(cfg), target_column_name(cfg)
    model = XGBRegressor(n_estimators=150, max_depth=5, learning_rate=0.1, n_jobs=2, random_state=0)
    model.fit(train[cols], train[target])
    return model, test[cols], test[target]


def test_prediction_shape_and_values(trained):
    model, X, _ = trained
    pred = model.predict(X)
    assert pred.shape == (len(X),)
    assert np.isfinite(pred).all()
    assert (pred > -20).all() and (pred < 1500).all()


def test_model_beats_persistence_baseline(trained, cfg):
    model, X, y = trained
    thr = cfg["alerts"]["pm25_threshold"]
    m = regression_and_alert_metrics(y, model.predict(X), thr)
    b = regression_and_alert_metrics(y, PersistenceBaseline().fit(X).predict(X), thr)
    assert m["rmse"] < b["rmse"]


def test_persistence_baseline_returns_current_value(features_df, cfg):
    X = features_df[get_feature_columns(cfg)]
    assert np.array_equal(PersistenceBaseline().fit(X).predict(X), X["pm25"].to_numpy(dtype=float))


def test_metrics_known_values():
    m = regression_and_alert_metrics([10, 80, 100, 50], [10, 70, 90, 80], threshold=75)
    assert m["mae"] == pytest.approx(12.5)
    assert m["alert_recall"] == pytest.approx(0.5)      # 2 real alerts, 1 caught
    assert m["alert_precision"] == pytest.approx(0.5)   # 2 predicted alerts, 1 correct


def test_quality_gate_blocks_bad_model(cfg):
    good = {"test_r2": 0.8, "test_rmse": 10.0, "test_alert_recall": 0.8}
    bad = {"test_r2": 0.2, "test_rmse": 19.5, "test_alert_recall": 0.3}
    baseline = {"test_rmse": 20.0}
    assert check_quality_gate(good, baseline, cfg["quality_gate"])["passed"]
    result = check_quality_gate(bad, baseline, cfg["quality_gate"])
    assert not result["passed"]
    assert not any(c["passed"] for c in result["checks"].values())
