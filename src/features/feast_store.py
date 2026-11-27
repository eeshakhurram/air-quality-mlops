"""
FEATURE STORE helpers (Feast).

* export_feature_source()  data/processed/*.parquet -> feature_store/feature_repo/data/air_quality_features.parquet
* apply_repo()             registers entity / source / feature view (same as `feast apply`)
* materialize()            offline store -> online store
* get_training_features()  point-in-time correct HISTORICAL retrieval for training
* get_online_features()    low-latency ONLINE retrieval of the latest features for serving
* freshness_report()       how old the newest online features are
"""
import hashlib
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.features.preprocessing import get_feature_columns, target_column_name
from src.utils.config import PROJECT_ROOT, load_config, project_path
from src.utils.logger import get_logger

logger = get_logger("feature-store")
VIEW = "pm25_station_features"


def repo_path() -> Path:
    """Feature repository folder (env FEAST_REPO_PATH overrides, e.g. for tests)."""
    return Path(os.getenv("FEAST_REPO_PATH", str(PROJECT_ROOT / "feature_store" / "feature_repo")))


def _store():
    from feast import FeatureStore
    repo = str(repo_path())
    if repo not in sys.path:
        sys.path.insert(0, repo)          # feature-repo modules import each other by plain name
    return FeatureStore(repo_path=repo)


def repo_hash() -> str:
    """Version of the feature definitions (recorded on every MLflow run)."""
    h = hashlib.sha256()
    repo = repo_path()
    for f in sorted(repo.glob("*.py")) + [repo / "feature_store.yaml"]:
        if f.exists():
            h.update(f.read_bytes())
    return h.hexdigest()[:16]


def export_feature_source(cfg: dict | None = None) -> Path:
    cfg = cfg or load_config()
    parts = [pd.read_parquet(project_path(f"{cfg['data']['processed_dir']}/{n}.parquet"))
             for n in ("train", "val", "test")]
    df = pd.concat(parts, ignore_index=True)
    cols = get_feature_columns(cfg)
    out = df[["station", "datetime"] + cols].copy()
    out["event_timestamp"] = pd.to_datetime(out.pop("datetime")).dt.tz_localize("UTC")
    out["event_epoch"] = (out["event_timestamp"].astype("int64") // 10**9).astype("int64")
    out["created"] = pd.Timestamp.now(tz="UTC")
    target = repo_path() / "data" / "air_quality_features.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(target, index=False)
    logger.info("Feature source written: %d rows, %d features -> %s", len(out), len(cols), target)
    return target


def apply_repo() -> None:
    store = _store()
    from entities import station
    from feature_views import pm25_station_features

    from features import air_quality_source
    store.apply([station, air_quality_source, pm25_station_features])
    logger.info("Feast repo applied (project %s, feature view %s)", store.project, VIEW)


def materialize(start: datetime | None = None, end: datetime | None = None) -> None:
    src = pd.read_parquet(repo_path() / "data" / "air_quality_features.parquet", columns=["event_timestamp"])
    start = start or src["event_timestamp"].min().to_pydatetime()
    end = end or (src["event_timestamp"].max() + pd.Timedelta(hours=1)).to_pydatetime()
    _store().materialize(start_date=start, end_date=end, feature_views=[VIEW])
    logger.info("Materialized %s -> online store (%s .. %s)", VIEW, start, end)


def feature_refs(cfg: dict | None = None) -> list[str]:
    return [f"{VIEW}:{c}" for c in get_feature_columns(cfg or load_config())]


def get_training_features(entity_df: pd.DataFrame, cfg: dict | None = None, chunk_size: int = 500) -> pd.DataFrame:
    """
    entity_df: columns station, datetime (+ optional target). Returns features joined point-in-time.
    The local FILE offline store joins every entity row with every feature row of its station, so memory grows
    with (entity rows x feature rows). We therefore query in chunks; a production offline store (Redshift,
    BigQuery, Spark) does this join inside the warehouse.
    """
    cfg = cfg or load_config()
    store, refs = _store(), feature_refs(cfg)
    ent = entity_df.rename(columns={"datetime": "event_timestamp"}).copy()
    ent["event_timestamp"] = pd.to_datetime(ent["event_timestamp"]).dt.tz_localize("UTC")
    parts = [store.get_historical_features(entity_df=ent.iloc[i:i + chunk_size], features=refs).to_df()
             for i in range(0, len(ent), chunk_size)]
    out = pd.concat(parts, ignore_index=True)
    out["datetime"] = out.pop("event_timestamp").dt.tz_localize(None)
    return out.sort_values(["station", "datetime"]).reset_index(drop=True)


def get_online_features(stations: list[str], cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    resp = _store().get_online_features(features=feature_refs(cfg) + [f"{VIEW}:event_epoch"],
                                        entity_rows=[{"station": s} for s in stations]).to_df()
    missing = resp[resp[get_feature_columns(cfg)].isna().any(axis=1)]["station"].tolist()
    if missing:
        raise ValueError(f"No online features for stations {missing} (run materialize)")
    resp["datetime"] = pd.to_datetime(resp["event_epoch"], unit="s")
    return resp


def freshness_report(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    df = get_online_features(cfg["stations"], cfg)[["station", "datetime"]]
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    df["age_hours"] = ((now - df["datetime"]).dt.total_seconds() / 3600).round(1)
    return df


def load_split_from_feature_store(name: str, cfg: dict, sample: int | None = None) -> pd.DataFrame:
    """Training path through Feast: take (station, datetime, target) from the split and fetch the features
    from the OFFLINE store. `sample` limits the rows (the local file store is slow for large joins)."""
    split = pd.read_parquet(project_path(f"{cfg['data']['processed_dir']}/{name}.parquet"),
                            columns=["station", "datetime", target_column_name(cfg)])
    if sample and sample < len(split):
        split = split.sample(n=sample, random_state=42)
    logger.info("Fetching %d %s rows from the Feast offline store ...", len(split), name)
    return get_training_features(split, cfg)
