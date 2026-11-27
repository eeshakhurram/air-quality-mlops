"""Feast SOURCE: where the engineered features come from (written by feature_store/materialize.py)."""
from pathlib import Path

from feast import FileSource

FEATURE_FILE = Path(__file__).resolve().parent / "data" / "air_quality_features.parquet"

air_quality_source = FileSource(
    name="air_quality_features_source",
    path=str(FEATURE_FILE),
    timestamp_field="event_timestamp",       # hour the features describe
    created_timestamp_column="created",      # when the row was written (deduplication)
    description="Hourly engineered features from src/features/preprocessing.py (DVC-versioned data/processed)",
)
