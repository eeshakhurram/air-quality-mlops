"""
BENTOML SERVING PATH (alternative to the Flask API, requirement 12.2).

The approved model is stored in the BentoML model store as "air_quality_pm25" by
`python -m src.serving.bento_package` (from models/champion or from MLflow @champion).
`bentoml build` packages that exact model version + this code into a versioned Bento.

Endpoints (POST, JSON):  /predict   /model_info      health: GET /livez  /readyz  (built into BentoML)
Serve locally:  bentoml serve src.serving.bentoml_service:AirQualityForecaster --port 3000
"""
import os

import bentoml
import pandas as pd
from bentoml.exceptions import InvalidArgument
from pydantic import BaseModel, Field

from src.features.preprocessing import build_inference_features, min_history_hours
from src.utils.config import load_config

MODEL_TAG = os.getenv("BENTO_MODEL_TAG", "air_quality_pm25:latest")
CFG = load_config()
WIND = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


class HourlyObservation(BaseModel):
    """One raw hourly observation. Ranges mirror configs/pipeline_config.yaml -> validation."""
    datetime: str
    station: str
    pm25: float = Field(ge=0, le=1500)
    pm10: float = Field(ge=0, le=1500)
    so2: float = Field(ge=0, le=1000)
    no2: float = Field(ge=0, le=500)
    co: float = Field(ge=0, le=15000)
    o3: float = Field(ge=0, le=1500)
    temp: float = Field(ge=-40, le=50)
    pres: float = Field(ge=950, le=1070)
    dewp: float = Field(ge=-50, le=40)
    rain: float = Field(ge=0, le=200)
    wd: str
    wspm: float = Field(ge=0, le=30)


def forecast(model, metadata: dict, rows: list[dict]) -> list[dict]:
    """Shared prediction logic (also unit-tested without starting a server)."""
    if not rows:
        raise InvalidArgument("'history' must not be empty")
    unknown = {r["station"] for r in rows} - set(CFG["stations"])
    if unknown:
        raise InvalidArgument(f"Unknown stations: {sorted(unknown)}")
    if {r["wd"] for r in rows} - set(WIND):
        raise InvalidArgument("Invalid wind direction 'wd'")
    df = pd.DataFrame(rows)
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    if df["datetime"].isna().any():
        raise InvalidArgument("Invalid 'datetime' value")
    try:
        feats = build_inference_features(df, CFG)
    except ValueError:
        raise InvalidArgument(f"Need >= {min_history_hours(CFG)} consecutive hours per station")
    X = feats[metadata["feature_columns"]].astype("float32")
    preds = model.predict(X)
    horizon, threshold = int(metadata["forecast_horizon_hours"]), float(metadata["alert_threshold_pm25"])
    return [{"station": s, "observed_at": t.isoformat(), "forecast_for": (t + pd.Timedelta(hours=horizon)).isoformat(),
             "predicted_pm25": round(max(float(p), 0.0), 1), "alert": float(p) >= threshold,
             "model_version": str(metadata.get("model_version"))}
            for s, t, p in zip(feats["station"], feats["datetime"], preds)]


@bentoml.service(name="air_quality_forecaster", traffic={"timeout": 30}, resources={"cpu": "1", "memory": "1Gi"})
class AirQualityForecaster:
    bento_model = bentoml.models.BentoModel(MODEL_TAG)     # packaged INTO the Bento at build time

    def __init__(self) -> None:
        self.metadata = dict(self.bento_model.info.metadata)
        if self.bento_model.info.module.endswith("mlflow"):
            self.model = bentoml.mlflow.load_model(self.bento_model)      # imported from the MLflow registry
        else:
            self.model = bentoml.sklearn.load_model(self.bento_model)     # saved from models/champion

    @bentoml.api
    def predict(self, history: list[HourlyObservation]) -> dict:
        rows = [h.model_dump() for h in history]
        return {"model_version": str(self.metadata.get("model_version")),
                "bento_model_tag": str(self.bento_model.tag), "predictions": forecast(self.model, self.metadata, rows)}

    @bentoml.api
    def model_info(self) -> dict:
        keep = ["model_name", "model_version", "model_type", "run_id", "forecast_horizon_hours",
                "alert_threshold_pm25", "data_end_date", "git_commit", "source"]
        return {"bento_model_tag": str(self.bento_model.tag), **{k: self.metadata.get(k) for k in keep}}
