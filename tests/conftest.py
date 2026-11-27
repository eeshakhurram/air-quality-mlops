"""
Shared test setup.
IMPORTANT: environment variables are set BEFORE any `src` module is imported, so tests
  * write all outputs into a temporary folder (never into your real data/ or models/),
  * use a throw-away local MLflow database (never your DagsHub experiments).
"""
import io
import os
import tempfile
import zipfile

import numpy as np
import pandas as pd
import pytest

_TMP_ROOT = tempfile.mkdtemp(prefix="aq_tests_")
os.environ["AQ_OUTPUT_ROOT"] = _TMP_ROOT
os.environ["AQ_ALLOW_LOCAL_MLFLOW"] = "1"
os.environ["MLFLOW_TRACKING_URI"] = ""           # empty -> local sqlite in the temp folder
os.environ["GIT_PYTHON_REFRESH"] = "quiet"

from src.utils.config import load_config  # noqa: E402

STATIONS = load_config()["stations"]
WIND = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def make_raw(days: int = 60, seed: int = 0, start: str = "2015-01-01", stations=None) -> pd.DataFrame:
    """Small synthetic dataset with the SAME columns as data/raw (after ingestion)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(start, periods=days * 24, freq="h")
    n = len(idx)
    frames = []
    for k, st in enumerate(stations or STATIONS):
        ar = np.zeros(n)
        eps = rng.normal(0, 1, n)
        for i in range(1, n):
            ar[i] = 0.99 * ar[i - 1] + 0.12 * eps[i]
        pm25 = np.clip(np.exp(3.9 + 0.6 * ar) + 15 * np.sin(2 * np.pi * idx.hour / 24) + k, 3, 900)
        frames.append(pd.DataFrame({
            "datetime": idx, "station": st, "pm25": pm25.round(0),
            "pm10": (pm25 * 1.3 + 10).round(0), "so2": rng.uniform(2, 40, n).round(0),
            "no2": (pm25 * 0.4 + 15).round(0), "co": (pm25 * 12 + 300).round(0),
            "o3": rng.uniform(5, 120, n).round(0), "temp": rng.normal(5, 8, n).round(1),
            "pres": rng.normal(1015, 6, n).round(1), "dewp": rng.normal(-5, 8, n).round(1),
            "rain": np.where(rng.random(n) < 0.03, 0.5, 0.0), "wd": rng.choice(WIND, n),
            "wspm": rng.gamma(2, 1, n).round(1)}))
    return pd.concat(frames, ignore_index=True)


def make_uci_style_zip(raw: pd.DataFrame) -> bytes:
    """Zip-inside-a-zip with per-station CSVs in the ORIGINAL UCI format (+ macOS junk file)."""
    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as zin:
        for st, g in raw.groupby("station"):
            dt = g["datetime"]
            orig = pd.DataFrame({
                "No": range(1, len(g) + 1), "year": dt.dt.year, "month": dt.dt.month, "day": dt.dt.day,
                "hour": dt.dt.hour, "PM2.5": g["pm25"], "PM10": g["pm10"], "SO2": g["so2"], "NO2": g["no2"],
                "CO": g["co"], "O3": g["o3"], "TEMP": g["temp"], "PRES": g["pres"], "DEWP": g["dewp"],
                "RAIN": g["rain"], "wd": g["wd"], "WSPM": g["wspm"], "station": st})
            zin.writestr(f"PRSA_Data_20130301-20170228/PRSA_Data_{st}_20130301-20170228.csv",
                         orig.to_csv(index=False, na_rep="NA"))
    outer = io.BytesIO()
    with zipfile.ZipFile(outer, "w") as z:
        z.writestr("PRSA2017_Data_20130301-20170228.zip", inner.getvalue())
        z.writestr("__MACOSX/._PRSA_Data_Dongsi_20130301-20170228.csv", b"\x00\x05junk")
    return outer.getvalue()


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def raw_df():
    return make_raw()


@pytest.fixture(scope="session")
def features_df(raw_df, cfg):
    from src.features.preprocessing import build_features
    return build_features(raw_df, cfg)


@pytest.fixture(scope="session")
def tmp_root():
    return _TMP_ROOT
