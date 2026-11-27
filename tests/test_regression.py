"""
REGRESSION TESTS on the REAL champion model and REAL test data (pulled with `dvc pull`).
They fail if model quality deteriorates below the quality gate -> CI blocks the merge.
Skipped automatically when the real artifacts are not available (e.g. fresh clone without dvc pull).
"""
import json

import joblib
import pandas as pd
import pytest

from src.models.baselines import PersistenceBaseline
from src.models.common import regression_and_alert_metrics
from src.models.evaluate import check_quality_gate
from src.utils.config import PROJECT_ROOT, load_config

pytestmark = pytest.mark.regression

CHAMPION = PROJECT_ROOT / "models" / "champion"
PROCESSED = PROJECT_ROOT / "data" / "processed"
needs_artifacts = pytest.mark.skipif(
    not (CHAMPION / "model.joblib").exists() or not (PROCESSED / "test.parquet").exists(),
    reason="real model/data not present - run `dvc pull` first")


@pytest.fixture(scope="module")
def evaluation():
    cfg = load_config()
    meta = json.loads((CHAMPION / "model_metadata.json").read_text(encoding="utf-8"))
    model = joblib.load(CHAMPION / "model.joblib")
    test = pd.read_parquet(PROCESSED / "test.parquet")
    X, y = test[meta["feature_columns"]], test[meta["target"]]
    thr = cfg["alerts"]["pm25_threshold"]
    m = regression_and_alert_metrics(y, model.predict(X), thr, prefix="test_")
    b = regression_and_alert_metrics(y, PersistenceBaseline().fit(X).predict(X), thr, prefix="test_")
    return cfg, meta, m, b


@needs_artifacts
def test_champion_still_passes_quality_gate(evaluation):
    cfg, _, m, b = evaluation
    gate = check_quality_gate(m, b, cfg["quality_gate"])
    assert gate["passed"], f"Champion model fails the quality gate on current test data: {gate['checks']}"


@needs_artifacts
def test_champion_metrics_reproducible(evaluation):
    """If the test data is the one the champion was evaluated on, metrics must match what was recorded."""
    _, meta, m, _ = evaluation
    recorded = meta.get("test_metrics", {}).get("test_rmse")
    schema = json.loads((PROCESSED / "feature_schema.json").read_text(encoding="utf-8"))
    if recorded is None or schema["splits"]["test"]["end"][:10] != meta.get("data_end_date"):
        pytest.skip("champion was evaluated on a different data version")
    assert m["test_rmse"] == pytest.approx(recorded, rel=0.01)
