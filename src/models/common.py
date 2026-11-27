"""Code shared by train / tune / evaluate: data loading, metrics, plots, MLflow setup."""
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score

from src.utils.config import OUTPUT_ROOT, project_dir, project_path
from src.utils.logger import get_logger
from src.utils.versioning import file_sha256, version_tags

logger = get_logger("models")


# ----------------------------------------------------------------------------- data
def load_schema(cfg: dict) -> dict:
    path = project_path(f"{cfg['data']['processed_dir']}/feature_schema.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def feature_source() -> str:
    """'parquet' (default, DVC-versioned files) or 'feast' (offline feature store), via env AQ_FEATURE_SOURCE."""
    return os.getenv("AQ_FEATURE_SOURCE", "parquet").lower()


def load_split(name: str, cfg: dict) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Returns X (features), y (target) and the id columns (station, datetime) for one split."""
    schema = load_schema(cfg)
    path = project_path(f"{cfg['data']['processed_dir']}/{name}.parquet")
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.features.preprocessing")
    if feature_source() == "feast" and name in ("train", "val"):
        from src.features.feast_store import load_split_from_feature_store
        sample = int(os.getenv("AQ_FEAST_SAMPLE", "3000"))
        df = load_split_from_feature_store(name, cfg, sample=sample if name == "train" else sample // 2)
    else:
        df = pd.read_parquet(path)
    return df[schema["feature_columns"]], df[schema["target"]], df[["station", "datetime"]]


def data_fingerprint(cfg: dict) -> dict:
    """Content hashes of the exact processed files used (always correct, even before `dvc add`)."""
    d = project_dir(cfg["data"]["processed_dir"])
    return {f"data_sha256_{n}": file_sha256(d / f"{n}.parquet")[:16] for n in ("train", "val", "test")}


# ----------------------------------------------------------------------------- metrics
def regression_and_alert_metrics(y_true, y_pred, threshold: float, prefix: str = "") -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    true_alert = y_true >= threshold
    pred_alert = y_pred >= threshold
    m = {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "alert_precision": float(precision_score(true_alert, pred_alert, zero_division=0)),
        "alert_recall": float(recall_score(true_alert, pred_alert, zero_division=0)),
        "alert_f1": float(f1_score(true_alert, pred_alert, zero_division=0)),
        "alert_rate_true": float(true_alert.mean()),
    }
    return {f"{prefix}{k}": round(v, 5) for k, v in m.items()}


# ----------------------------------------------------------------------------- plots
def save_prediction_plots(y_true, y_pred, ids: pd.DataFrame, title: str, out_dir: Path,
                          threshold: float) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # actual vs predicted scatter
    p = out_dir / "actual_vs_predicted.png"
    lim = float(np.percentile(np.concatenate([y_true, y_pred]), 99.5))
    plt.figure(figsize=(5.5, 5.5))
    plt.scatter(y_true, y_pred, s=2, alpha=0.25)
    plt.plot([0, lim], [0, lim], "r--", linewidth=1)
    plt.xlim(0, lim)
    plt.ylim(0, lim)
    plt.xlabel("actual PM2.5")
    plt.ylabel("predicted PM2.5")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(p, dpi=110)
    plt.close()
    paths.append(p)

    # two weeks of one station as a time series
    p = out_dir / "forecast_timeseries_sample.png"
    frame = ids.assign(actual=y_true, predicted=y_pred)
    station = frame["station"].iloc[0]
    sample = frame[frame["station"] == station].sort_values("datetime").head(24 * 14)
    plt.figure(figsize=(11, 4))
    plt.plot(sample["datetime"], sample["actual"], label="actual")
    plt.plot(sample["datetime"], sample["predicted"], label="predicted", alpha=0.8)
    plt.axhline(threshold, color="red", linestyle="--", linewidth=1, label="alert threshold")
    plt.title(f"{title} - {station}, first 14 days")
    plt.ylabel("PM2.5")
    plt.legend()
    plt.tight_layout()
    plt.savefig(p, dpi=110)
    plt.close()
    paths.append(p)

    # residual histogram
    p = out_dir / "residuals_hist.png"
    plt.figure(figsize=(6, 4))
    plt.hist(y_pred - y_true, bins=80)
    plt.xlabel("prediction error (pred - actual)")
    plt.title("Residuals")
    plt.tight_layout()
    plt.savefig(p, dpi=110)
    plt.close()
    paths.append(p)
    return paths


def save_feature_importance(model, feature_names: list[str], out_dir: Path) -> Path | None:
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    if hasattr(est, "feature_importances_"):
        values = est.feature_importances_
    elif hasattr(est, "coef_"):
        values = np.abs(np.ravel(est.coef_))
    else:
        return None
    imp = pd.Series(values, index=feature_names).sort_values().tail(20)
    p = out_dir / "feature_importance.png"
    plt.figure(figsize=(7, 6))
    imp.plot(kind="barh")
    plt.title("Top 20 features")
    plt.tight_layout()
    plt.savefig(p, dpi=110)
    plt.close()
    return p


# ----------------------------------------------------------------------------- mlflow
def setup_mlflow(cfg: dict) -> str:
    """
    Connect to the MLflow tracking server given by MLFLOW_TRACKING_URI (DagsHub).
    Credentials come from MLFLOW_TRACKING_USERNAME / MLFLOW_TRACKING_PASSWORD (.env or CI secrets).
    A throw-away local SQLite store is only allowed for automated tests (AQ_ALLOW_LOCAL_MLFLOW=1).
    """
    uri = os.getenv("MLFLOW_TRACKING_URI", "").strip()
    if not uri:
        if os.getenv("AQ_ALLOW_LOCAL_MLFLOW") == "1":
            uri = "sqlite:///" + (OUTPUT_ROOT / "mlflow_test.db").as_posix()
        else:
            raise RuntimeError("MLFLOW_TRACKING_URI is not set. Create .env from .env.example "
                               "(DagsHub MLflow URL, username and token).")
    mlflow.set_tracking_uri(uri)
    name = cfg["mlflow"]["experiment_name"]
    if uri.startswith("sqlite") and mlflow.get_experiment_by_name(name) is None:
        # local test store: keep artifacts in the temporary output folder, not in the project
        mlflow.create_experiment(name, artifact_location=(OUTPUT_ROOT / "mlruns").as_uri())
    mlflow.set_experiment(name)
    logger.info("MLflow tracking URI: %s | experiment: %s", uri, cfg["mlflow"]["experiment_name"])
    return uri


def data_end_date(cfg: dict) -> str:
    """Last date in the data actually used (read from the feature schema, not from the config)."""
    try:
        return load_schema(cfg)["splits"]["test"]["end"][:10]
    except (FileNotFoundError, KeyError):
        return cfg["data"]["end_date"]


def common_run_tags(cfg: dict, stage: str) -> dict:
    tags = version_tags()
    tags.update(data_fingerprint(cfg))
    tags["feature_source"] = feature_source()
    try:
        from src.features.feast_store import repo_hash
        tags["feast_repo_hash"] = repo_hash()            # version of the feature definitions
    except Exception:
        tags["feast_repo_hash"] = "n/a"
    tags.update({
        "project": cfg["project"]["name"],
        "stage": stage,
        "data_end_date": data_end_date(cfg),
        "forecast_horizon_hours": str(cfg["features"]["forecast_horizon_hours"]),
        "dataset": cfg["data"]["source_name"],
    })
    return tags


def run_artifact_dir(run_name: str) -> Path:
    return project_dir(f"reports/run_artifacts/{run_name}")
