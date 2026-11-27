"""Tests for the drift / retraining-decision logic used by Airflow."""
import numpy as np
import pandas as pd

from src.monitoring.drift import compute_drift, psi
from tests.conftest import make_raw


def test_psi_same_distribution_is_small():
    rng = np.random.default_rng(0)
    assert psi(pd.Series(rng.normal(0, 1, 5000)), pd.Series(rng.normal(0, 1, 5000))) < 0.05


def test_psi_shifted_distribution_is_large():
    rng = np.random.default_rng(0)
    assert psi(pd.Series(rng.normal(0, 1, 5000)), pd.Series(rng.normal(2, 1, 5000))) > 0.5


def test_no_retrain_when_nothing_changed(cfg):
    ref = make_raw(days=120, seed=1)
    report = compute_drift(ref, ref.copy(), cfg)
    assert not report["drift_detected"] and not report["new_data_available"]
    assert not report["retrain_recommended"]


def test_new_data_triggers_retraining(cfg):
    ref = make_raw(days=120, seed=1)
    cur = make_raw(days=150, seed=1)
    assert compute_drift(ref, cur, cfg)["retrain_recommended"]


def test_shifted_data_detected_as_drift(cfg):
    ref = make_raw(days=120, seed=1)
    cur = ref.copy()
    for c in ["pm25", "pm10", "no2", "co", "temp"]:
        cur[c] = cur[c] * 3 + 50
    report = compute_drift(ref, cur, cfg)
    assert report["drift_detected"] and len(report["drifted_columns"]) >= 3
