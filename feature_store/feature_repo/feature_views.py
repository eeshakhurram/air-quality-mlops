"""
Feast FEATURE VIEW: the versioned definition of every model feature.
The feature list is generated from src/features/preprocessing.get_feature_columns(), so the feature
store, training and serving can never disagree about names or order.
"""
from datetime import timedelta

from entities import station
from feast import FeatureView, Field
from feast.types import Float32, Int64

from features import air_quality_source

FEATURE_DESCRIPTIONS = {
    "pm25": "PM2.5 at event hour (ug/m3)", "pm10": "PM10 (ug/m3)", "so2": "SO2 (ug/m3)", "no2": "NO2 (ug/m3)",
    "co": "CO (ug/m3)", "o3": "O3 (ug/m3)", "temp": "temperature (C)", "pres": "pressure (hPa)",
    "dewp": "dew point (C)", "rain": "precipitation (mm)", "wspm": "wind speed (m/s)",
    "wd_sin": "sin of wind direction", "wd_cos": "cos of wind direction", "wind_u": "east-west wind vector",
    "wind_v": "north-south wind vector", "hour": "hour of day", "day_of_week": "0=Monday",
    "month": "month 1-12", "is_weekend": "1 on Sat/Sun", "hour_sin": "cyclic hour", "hour_cos": "cyclic hour",
    "month_sin": "cyclic month", "month_cos": "cyclic month", "station_id": "fixed integer code of the station",
}


def _describe(name: str) -> str:
    if name in FEATURE_DESCRIPTIONS:
        return FEATURE_DESCRIPTIONS[name]
    if "_lag_" in name:
        return f"{name.split('_lag_')[0]} value {name.split('_lag_')[1]} earlier (same station)"
    if "_roll_mean_" in name:
        return f"rolling mean of PM2.5 over {name.split('_roll_mean_')[1]}"
    if "_roll_std_" in name:
        return f"rolling std of PM2.5 over {name.split('_roll_std_')[1]}"
    if "_diff_" in name:
        return f"PM2.5 change over {name.split('_diff_')[1]}"
    return name


def _feature_columns() -> list[str]:
    try:
        from src.features.preprocessing import get_feature_columns
    except ImportError:                          # `feast apply` run from inside the repo folder
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from src.features.preprocessing import get_feature_columns
    from src.utils.config import load_config
    return get_feature_columns(load_config())


pm25_station_features = FeatureView(
    name="pm25_station_features",
    entities=[station],
    ttl=timedelta(hours=2),               # freshness: features older than 2 h are not used for a training row
    schema=[Field(name=c, dtype=Float32, description=_describe(c)) for c in _feature_columns()]
    + [Field(name="event_epoch", dtype=Int64, description="event hour as Unix seconds (freshness checks)")],
    online=True,
    source=air_quality_source,
    description="All 43 model inputs for the 6-hour PM2.5 forecaster, one row per station and hour",
    owner="student1-data-ml",
    tags={"model": "air-quality-pm25-forecaster", "refresh": "hourly", "dvc_source": "data/processed"},
)
