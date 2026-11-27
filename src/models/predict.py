"""
PREDICTION LOGIC (used by the Flask API that Student 3 builds)

  load_model()              -> model + metadata from models/champion/ (or models/candidate/)
  predict_from_features()   -> predictions from an already-built feature table
  predict_from_history()    -> raw recent hourly observations in, forecast + alert flag out

Demo:  python -m src.models.predict              (uses the last hours of data/raw)
       python -m src.models.predict --model-dir models/candidate
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

from src.features.preprocessing import build_inference_features
from src.utils.config import OUTPUT_ROOT, load_config, project_path
from src.utils.logger import get_logger

logger = get_logger("predict")


def load_model(model_dir: str = "models/champion"):
    folder = Path(model_dir)
    folder = folder if folder.is_absolute() else OUTPUT_ROOT / folder
    model_file, meta_file = folder / "model.joblib", folder / "model_metadata.json"
    if not model_file.exists():
        raise FileNotFoundError(f"No model at {model_file}. Run evaluate (and promote) first.")
    model = joblib.load(model_file)
    metadata = json.loads(meta_file.read_text(encoding="utf-8"))
    return model, metadata


def predict_from_features(model, metadata: dict, features: pd.DataFrame) -> pd.Series:
    missing = [c for c in metadata["feature_columns"] if c not in features.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    X = features[metadata["feature_columns"]].astype("float32")
    if X.isna().any().any():
        raise ValueError("Feature values contain NaN")
    return pd.Series(model.predict(X), index=features.index, name="predicted_pm25")


def predict_from_history(model, metadata: dict, history: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """history: raw hourly rows (columns like data/raw) covering >= min_history_hours per station."""
    cfg = cfg or load_config()
    feats = build_inference_features(history, cfg)
    preds = predict_from_features(model, metadata, feats)
    horizon = int(metadata["forecast_horizon_hours"])
    threshold = float(metadata["alert_threshold_pm25"])
    return pd.DataFrame({
        "station": feats["station"],
        "observed_at": feats["datetime"],
        "forecast_for": feats["datetime"] + pd.Timedelta(hours=horizon),
        "current_pm25": feats["pm25"].round(1),
        "predicted_pm25": preds.astype(float).round(1).clip(lower=0),
        "alert": preds >= threshold,
        "model_version": str(metadata.get("model_version")),
    })


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/champion")
    parser.add_argument("--hours", type=int, default=48, help="hours of history per station to use")
    args = parser.parse_args()
    try:
        cfg = load_config()
        model, meta = load_model(args.model_dir)
        raw = pd.read_csv(project_path(f"{cfg['data']['raw_dir']}/{cfg['data']['raw_filename']}"),
                          parse_dates=["datetime"])
        cutoff = raw["datetime"].max() - pd.Timedelta(hours=args.hours - 1)
        history = raw[raw["datetime"] >= cutoff]
        result = predict_from_history(model, meta, history, cfg)
        pd.set_option("display.width", 160)
        logger.info("Model %s v%s (%s), horizon %sh, alert threshold %s ug/m3",
                    meta["model_name"], meta["model_version"], meta["model_type"],
                    meta["forecast_horizon_hours"], meta["alert_threshold_pm25"])
        print(result.to_string(index=False))
        logger.info("Stations with ALERT: %d / %d", int(result["alert"].sum()), len(result))
        return 0
    except Exception as exc:
        logger.exception("PREDICTION FAILED: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
