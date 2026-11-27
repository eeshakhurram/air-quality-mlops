"""
INTEGRATION TEST: ingestion -> validation -> preprocessing -> training -> tuning -> evaluation
-> registry -> promotion -> prediction, all working together on a small synthetic dataset.
Uses a temporary output folder and a throw-away MLflow database (see conftest.py).
"""
import pandas as pd
import pytest

from tests.conftest import make_raw, make_uci_style_zip

pytestmark = pytest.mark.integration


def test_end_to_end_pipeline(tmp_root, tmp_path, cfg):
    from src.data import ingestion, validation
    from src.features import preprocessing
    from src.models import evaluate, predict, promote, train, tune
    from src.utils.config import project_path

    zip_path = tmp_path / "uci.zip"
    zip_path.write_bytes(make_uci_style_zip(make_raw(days=75, seed=3)))

    raw_path = ingestion.run_ingestion(source_zip=str(zip_path))
    assert raw_path.exists() and str(raw_path).startswith(tmp_root)   # never touches the real project
    assert validation.run_validation()
    preprocessing.run_preprocessing()

    results = train.run_training(only=["baseline_persistence", "ridge_regression", "xgboost"])
    assert {r["model_type"] for r in results} == {"baseline_persistence", "ridge_regression", "xgboost"}
    baseline = next(r for r in results if r["model_type"] == "baseline_persistence")
    best = min(results, key=lambda r: r["val_rmse"])
    assert best["val_rmse"] < baseline["val_rmse"]

    assert tune.run_tuning()["final_tuned_run"]["val_rmse"] > 0
    assert evaluate.run_evaluation(), "quality gate should pass on the synthetic data"
    assert promote.promote(version=None, force=False)

    model, meta = predict.load_model("models/champion")
    raw = pd.read_csv(project_path("data/raw/beijing_air_quality_raw.csv"), parse_dates=["datetime"])
    history = raw[raw["datetime"] > raw["datetime"].max() - pd.Timedelta(hours=48)]
    out = predict.predict_from_history(model, meta, history, cfg)
    assert len(out) == 12
    assert out["predicted_pm25"].notna().all()
    assert set(out.columns) >= {"station", "forecast_for", "predicted_pm25", "alert", "model_version"}
