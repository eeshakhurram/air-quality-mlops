"""BentoML serving path: shared prediction logic and request validation (server smoke test is in the guide/CI)."""
import pandas as pd
import pytest

bentoml = pytest.importorskip("bentoml")


def test_forecast_logic(raw_df, features_df, cfg):
    from xgboost import XGBRegressor

    from src.features.preprocessing import get_feature_columns, target_column_name
    from src.serving.bentoml_service import forecast
    cols = get_feature_columns(cfg)
    model = XGBRegressor(n_estimators=30, max_depth=3).fit(features_df[cols], features_df[target_column_name(cfg)])
    meta = {"feature_columns": cols, "forecast_horizon_hours": 6, "alert_threshold_pm25": 75.0, "model_version": "3"}
    last = raw_df["datetime"].max()
    hist = raw_df[(raw_df["datetime"] > last - pd.Timedelta(hours=30)) & (raw_df["station"] == "Dongsi")].copy()
    hist["datetime"] = hist["datetime"].astype(str)
    out = forecast(model, meta, hist.to_dict(orient="records"))
    assert len(out) == 1 and out[0]["station"] == "Dongsi" and out[0]["model_version"] == "3"
    with pytest.raises(bentoml.exceptions.InvalidArgument):
        forecast(model, meta, [dict(hist.iloc[0], station="Lahore")])
    with pytest.raises(bentoml.exceptions.InvalidArgument):
        forecast(model, meta, hist.head(5).to_dict(orient="records"))


def test_request_schema_rejects_out_of_range():
    from pydantic import ValidationError

    from src.serving.bentoml_service import HourlyObservation
    ok = dict(datetime="2016-01-01 00:00:00", station="Dongsi", pm25=50, pm10=60, so2=5, no2=30, co=800, o3=20,
              temp=1, pres=1020, dewp=-10, rain=0, wd="NW", wspm=2)
    HourlyObservation(**ok)
    with pytest.raises(ValidationError):
        HourlyObservation(**{**ok, "pm25": 5000})
