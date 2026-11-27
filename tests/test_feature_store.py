"""FEATURE STORE TESTS (Feast): schema, entity keys, timestamps, freshness, nulls, offline/online retrieval, skew."""
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("feast")
pytestmark = pytest.mark.integration

from src.features.preprocessing import get_feature_columns  # noqa: E402
from src.utils.config import PROJECT_ROOT, project_path  # noqa: E402
from tests.conftest import make_raw  # noqa: E402


@pytest.fixture(scope="module")
def store(tmp_root, cfg):
    repo = Path(tmp_root) / "feature_repo"
    shutil.rmtree(repo, ignore_errors=True)
    shutil.copytree(PROJECT_ROOT / "feature_store" / "feature_repo", repo,
                    ignore=shutil.ignore_patterns("data", "__pycache__"))
    os.environ["FEAST_REPO_PATH"] = str(repo)
    from src.features import feast_store as fs
    from src.features.preprocessing import run_preprocessing
    make_raw(days=40, seed=5).to_csv(project_path("data/raw/beijing_air_quality_raw.csv"), index=False)
    run_preprocessing()
    fs.export_feature_source(cfg)
    fs.apply_repo()
    fs.materialize()
    yield fs
    os.environ.pop("FEAST_REPO_PATH", None)


def test_source_schema_and_keys(store, cfg):
    src = pd.read_parquet(store.repo_path() / "data" / "air_quality_features.parquet")
    assert {"station", "event_timestamp", "created", "event_epoch"} <= set(src.columns)
    assert set(get_feature_columns(cfg)) <= set(src.columns)
    assert set(src["station"]) <= set(cfg["stations"])                       # valid entity keys
    assert str(src["event_timestamp"].dt.tz) == "UTC"                         # timezone-aware event time
    assert not src.duplicated(["station", "event_timestamp"]).any()          # one row per entity + hour
    assert not src[get_feature_columns(cfg)].isna().any().any()              # no nulls


def test_feature_view_definition(store, cfg):
    fv = store._store().get_feature_view("pm25_station_features")
    names = [f.name for f in fv.features]
    assert names[:43] == get_feature_columns(cfg)                            # same names + order as training
    assert fv.entities == ["station"] and fv.ttl.total_seconds() == 2 * 3600
    assert all(f.description for f in fv.features)                           # every feature documented


def test_offline_retrieval_matches_training_data(store, cfg):
    """Training/serving skew: features from Feast == features the model was trained on."""
    test = pd.read_parquet(project_path("data/processed/test.parquet")).sample(200, random_state=1)
    hist = store.get_training_features(test[["station", "datetime"]], cfg, chunk_size=100)
    merged = test.merge(hist, on=["station", "datetime"], suffixes=("", "_feast"))
    assert len(merged) == 200
    for c in get_feature_columns(cfg):
        np.testing.assert_allclose(merged[c], merged[f"{c}_feast"], rtol=1e-6)


def test_online_retrieval_returns_latest(store, cfg):
    online = store.get_online_features(cfg["stations"], cfg)
    assert len(online) == 12 and not online[get_feature_columns(cfg)].isna().any().any()
    src = pd.read_parquet(store.repo_path() / "data" / "air_quality_features.parquet")
    latest = src.groupby("station")["event_epoch"].max()
    assert (online.set_index("station")["event_epoch"] == latest).all()      # newest row per station


def test_freshness_report(store, cfg):
    report = store.freshness_report(cfg)
    assert (report["age_hours"] > 0).all()        # historical data -> "stale" is detected and reported


def test_invalid_entity_raises(store, cfg):
    with pytest.raises(ValueError):
        store.get_online_features(["NotAStation"], cfg)
