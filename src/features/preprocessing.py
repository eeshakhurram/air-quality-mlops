"""
STEP 3 - CLEANING + FEATURE ENGINEERING + TRAIN/VAL/TEST SPLIT

The SAME functions are used for training AND for serving (the API), so the model always
receives features built in exactly the same way (no training/serving skew).

Outputs (data/processed/):
  train.parquet, val.parquet, test.parquet   features + target, split by time
  feature_schema.json                         list of features, target, horizon, split dates

Run:  python -m src.features.preprocessing
"""
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.utils.config import load_config, project_dir, project_path
from src.utils.logger import get_logger

logger = get_logger("preprocessing")

WIND_DEGREES = {"N": 0, "NNE": 22.5, "NE": 45, "ENE": 67.5, "E": 90, "ESE": 112.5, "SE": 135,
                "SSE": 157.5, "S": 180, "SSW": 202.5, "SW": 225, "WSW": 247.5, "W": 270,
                "WNW": 292.5, "NW": 315, "NNW": 337.5}
ID_COLUMNS = ["station", "datetime"]      # entity key + event timestamp (also used by Feast later)


# ----------------------------------------------------------------------------- cleaning
def clean_data(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Make every station a complete hourly series and fill SHORT gaps only."""
    fcfg = cfg["features"]
    numeric_cols = fcfg["pollutant_columns"] + fcfg["weather_columns"]
    limit = fcfg["interpolation_limit_hours"]

    df = df.copy()
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.drop_duplicates(subset=ID_COLUMNS).sort_values(ID_COLUMNS)

    cleaned = []
    for station, g in df.groupby("station", sort=True):
        g = g.set_index("datetime")
        full_index = pd.date_range(g.index.min(), g.index.max(), freq="h")
        g = g.reindex(full_index)                                   # missing hours become NaN rows
        g["station"] = station
        # time-based interpolation, only for gaps up to `limit` hours
        g[numeric_cols] = g[numeric_cols].interpolate(method="time", limit=limit, limit_area="inside")
        g["wd"] = g["wd"].ffill(limit=limit)
        g.index.name = "datetime"
        cleaned.append(g.reset_index())
    out = pd.concat(cleaned, ignore_index=True)
    # clip negative values that interpolation could never create but bad sensors could
    out[fcfg["pollutant_columns"]] = out[fcfg["pollutant_columns"]].clip(lower=0)
    return out


# ----------------------------------------------------------------------------- features
def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    dt = df["datetime"].dt
    df["hour"] = dt.hour
    df["day_of_week"] = dt.dayofweek
    df["month"] = dt.month
    df["is_weekend"] = (dt.dayofweek >= 5).astype(int)
    # cyclical encoding: hour 23 and hour 0 are close together
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["month_sin"] = np.sin(2 * np.pi * (df["month"] - 1) / 12)
    df["month_cos"] = np.cos(2 * np.pi * (df["month"] - 1) / 12)
    return df


def add_wind_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn wind direction text (e.g. 'NW') into numbers the model can use."""
    radians = np.deg2rad(df["wd"].map(WIND_DEGREES))
    df["wd_sin"] = np.sin(radians)
    df["wd_cos"] = np.cos(radians)
    # wind vector components (speed x direction): north-west winds usually clean Beijing air
    df["wind_u"] = df["wspm"] * df["wd_sin"]
    df["wind_v"] = df["wspm"] * df["wd_cos"]
    return df


def add_station_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    mapping = {name: i for i, name in enumerate(cfg["stations"])}   # fixed order from config
    df["station_id"] = df["station"].map(mapping).astype("Int64")
    return df


def add_lag_and_rolling_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Past values of PM2.5 (lags) and recent averages (rolling windows), per station."""
    fcfg = cfg["features"]
    col = fcfg["target_source_column"]
    grouped = df.groupby("station", sort=False)[col]
    for lag in fcfg["lag_hours"]:
        df[f"{col}_lag_{lag}h"] = grouped.shift(lag)
    for w in fcfg["rolling_windows_hours"]:
        df[f"{col}_roll_mean_{w}h"] = grouped.transform(lambda s, w=w: s.rolling(w, min_periods=w).mean())
        df[f"{col}_roll_std_{w}h"] = grouped.transform(lambda s, w=w: s.rolling(w, min_periods=w).std())
    df[f"{col}_diff_1h"] = grouped.diff(1)
    df[f"{col}_diff_24h"] = grouped.diff(24)
    # short memory of the other pollutants as well
    for other in ["pm10", "co", "no2"]:
        df[f"{other}_lag_1h"] = df.groupby("station", sort=False)[other].shift(1)
    return df


def target_column_name(cfg: dict) -> str:
    f = cfg["features"]
    return f"target_{f['target_source_column']}_t_plus_{f['forecast_horizon_hours']}h"


def add_target(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Target = PM2.5 value `horizon` hours in the FUTURE (shift backwards by horizon)."""
    f = cfg["features"]
    df[target_column_name(cfg)] = df.groupby("station", sort=False)[f["target_source_column"]].shift(
        -f["forecast_horizon_hours"])
    return df


def get_feature_columns(cfg: dict) -> list[str]:
    """The exact, ordered list of model inputs. Training and serving both use this."""
    f = cfg["features"]
    col = f["target_source_column"]
    feats = list(f["pollutant_columns"]) + list(f["weather_columns"])
    feats += ["wd_sin", "wd_cos", "wind_u", "wind_v"]
    feats += ["hour", "day_of_week", "month", "is_weekend", "hour_sin", "hour_cos", "month_sin", "month_cos"]
    feats += ["station_id"]
    feats += [f"{col}_lag_{lag}h" for lag in f["lag_hours"]]
    for w in f["rolling_windows_hours"]:
        feats += [f"{col}_roll_mean_{w}h", f"{col}_roll_std_{w}h"]
    feats += [f"{col}_diff_1h", f"{col}_diff_24h", "pm10_lag_1h", "co_lag_1h", "no2_lag_1h"]
    return feats


def min_history_hours(cfg: dict) -> int:
    """How many past hours are needed to compute every feature for one prediction."""
    f = cfg["features"]
    return max(max(f["lag_hours"]), max(f["rolling_windows_hours"]), 24) + 1


def build_features(df: pd.DataFrame, cfg: dict, include_target: bool = True) -> pd.DataFrame:
    """Full feature pipeline. include_target=False is used at prediction time."""
    df = clean_data(df, cfg)
    df = add_time_features(df)
    df = add_wind_features(df)
    df = add_station_features(df, cfg)
    df = add_lag_and_rolling_features(df, cfg)
    feature_cols = get_feature_columns(cfg)
    keep = ID_COLUMNS + feature_cols
    if include_target:
        df = add_target(df, cfg)
        keep = keep + [target_column_name(cfg)]
    out = df[keep].dropna().reset_index(drop=True)     # rows with incomplete features/target are removed
    out[feature_cols] = out[feature_cols].astype("float32")
    if include_target:
        out[target_column_name(cfg)] = out[target_column_name(cfg)].astype("float32")
    return out


def build_inference_features(history: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    For the API: given recent hourly raw observations (>= min_history_hours per station),
    return ONE feature row per station for the most recent hour.
    """
    feats = build_features(history, cfg, include_target=False)
    if feats.empty:
        raise ValueError(f"Not enough complete history: need >= {min_history_hours(cfg)} consecutive hours")
    return feats.sort_values(ID_COLUMNS).groupby("station", as_index=False).tail(1).reset_index(drop=True)


# ----------------------------------------------------------------------------- splitting
def split_by_time(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chronological split: oldest data -> train, newer -> validation, newest -> test."""
    s = cfg["features"]["split"]
    times = np.sort(df["datetime"].unique())
    train_end = times[int(len(times) * s["train_fraction"]) - 1]
    val_end = times[int(len(times) * (s["train_fraction"] + s["val_fraction"])) - 1]
    horizon = pd.Timedelta(hours=cfg["features"]["forecast_horizon_hours"])
    train = df[df["datetime"] <= train_end]
    # gap of `horizon` hours between splits so a target never "leaks" into the next split
    val = df[(df["datetime"] > train_end + horizon) & (df["datetime"] <= val_end)]
    test = df[df["datetime"] > val_end + horizon]
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def run_preprocessing() -> None:
    cfg = load_config()
    raw_path = project_path(f"{cfg['data']['raw_dir']}/{cfg['data']['raw_filename']}")
    df = pd.read_csv(raw_path, parse_dates=["datetime"])
    logger.info("Loaded raw data: %d rows", len(df))

    features = build_features(df, cfg, include_target=True)
    logger.info("Feature table: %d rows x %d columns (rows dropped due to gaps: %d)",
                len(features), features.shape[1], len(df) - len(features))

    train, val, test = split_by_time(features, cfg)
    out_dir = project_dir(cfg["data"]["processed_dir"])
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_parquet(out_dir / f"{name}.parquet", index=False)
        logger.info("%-5s %7d rows  %s -> %s", name, len(part), part["datetime"].min(), part["datetime"].max())

    schema = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "entity_key": "station",
        "event_timestamp": "datetime",
        "target": target_column_name(cfg),
        "forecast_horizon_hours": cfg["features"]["forecast_horizon_hours"],
        "feature_columns": get_feature_columns(cfg),
        "n_features": len(get_feature_columns(cfg)),
        "min_history_hours_for_inference": min_history_hours(cfg),
        "stations": cfg["stations"],
        "splits": {n: {"rows": int(len(p)), "start": str(p["datetime"].min()), "end": str(p["datetime"].max())}
                   for n, p in [("train", train), ("val", val), ("test", test)]},
    }
    with open(out_dir / "feature_schema.json", "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)
    logger.info("Feature schema written to %s", out_dir / "feature_schema.json")


def main() -> int:
    try:
        run_preprocessing()
        return 0
    except Exception as exc:
        logger.exception("PREPROCESSING FAILED: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
