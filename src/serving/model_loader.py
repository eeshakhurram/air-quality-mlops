"""
Loads the APPROVED model for serving.

MODEL_SOURCE=local  (default) -> files in models/champion/ (baked into the Docker image)
MODEL_SOURCE=mlflow           -> MLflow Model Registry, e.g. MODEL_URI=models:/air-quality-pm25-forecaster@champion
                                 (or a fixed version: models:/air-quality-pm25-forecaster/3)
Only versions that passed the quality gate get the 'champion' alias, so serving '@champion' always
means "the approved model".
"""
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import joblib

from src.utils.config import OUTPUT_ROOT, load_config
from src.utils.logger import get_logger

logger = get_logger("model-loader")


@dataclass
class LoadedModel:
    model: object
    metadata: dict
    reference_stats: dict = field(default_factory=dict)

    @property
    def version(self) -> str:
        return str(self.metadata.get("model_version", "unknown"))


def _from_local(model_dir: str) -> LoadedModel:
    folder = Path(model_dir)
    folder = folder if folder.is_absolute() else OUTPUT_ROOT / folder
    if not (folder / "model.joblib").exists():
        raise FileNotFoundError(f"No model in {folder}. Run `dvc pull` or promote a model first.")
    metadata = json.loads((folder / "model_metadata.json").read_text(encoding="utf-8"))
    ref_file = folder / "reference_stats.json"
    ref = json.loads(ref_file.read_text(encoding="utf-8")) if ref_file.exists() else {}
    return LoadedModel(joblib.load(folder / "model.joblib"), metadata, ref)


def _from_mlflow(model_uri: str) -> LoadedModel:
    import mlflow
    import mlflow.sklearn
    from mlflow import MlflowClient

    from src.models.common import setup_mlflow

    cfg = load_config()
    setup_mlflow(cfg)
    client = MlflowClient()
    name = cfg["mlflow"]["registered_model_name"]
    ref = model_uri.split(f"{name}", 1)[-1]                       # "@champion" or "/3"
    mv = (client.get_model_version_by_alias(name, ref[1:]) if ref.startswith("@")
          else client.get_model_version(name, ref.strip("/")))
    model = mlflow.sklearn.load_model(f"models:/{name}/{mv.version}")
    schema_path = mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="configs/feature_schema.json")
    schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
    metadata = {
        "model_name": name, "model_version": mv.version, "run_id": mv.run_id,
        "model_type": mv.tags.get("model_type"), "data_end_date": mv.tags.get("data_end_date"),
        "git_commit": mv.tags.get("git_commit"), "test_metrics": {"test_rmse": mv.tags.get("test_rmse"),
                                                                   "test_r2": mv.tags.get("test_r2")},
        "target": schema["target"], "forecast_horizon_hours": schema["forecast_horizon_hours"],
        "feature_columns": schema["feature_columns"],
        "min_history_hours_for_inference": schema["min_history_hours_for_inference"],
        "alert_threshold_pm25": cfg["alerts"]["pm25_threshold"], "source": model_uri,
    }
    return LoadedModel(model, metadata, {})


def load_serving_model() -> LoadedModel:
    source = os.getenv("MODEL_SOURCE", "local").lower()
    if source == "mlflow":
        uri = os.getenv("MODEL_URI", "models:/air-quality-pm25-forecaster@champion")
        loaded = _from_mlflow(uri)
    else:
        loaded = _from_local(os.getenv("MODEL_DIR", "models/champion"))
    logger.info("Loaded model %s version %s (%s) from %s", loaded.metadata.get("model_name"), loaded.version,
                loaded.metadata.get("model_type"), source)
    return loaded
