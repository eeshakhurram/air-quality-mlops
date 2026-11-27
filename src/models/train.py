"""
STEP 4 - TRAINING
Trains the baseline and every enabled model in configs/model_params.yaml, evaluates each
on the VALIDATION split and logs everything to MLflow:
  parameters, metrics, training time, model file, plots, git commit and data version.

Run:  python -m src.models.train
"""
import argparse
import json
import sys
import time

import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.models.baselines import PersistenceBaseline
from src.models.common import (
    common_run_tags,
    feature_source,
    load_split,
    logger,
    regression_and_alert_metrics,
    run_artifact_dir,
    save_feature_importance,
    save_prediction_plots,
    setup_mlflow,
)
from src.utils.config import config_file, load_config, load_model_params, project_path


def build_model(name: str, params: dict):
    """Create an (untrained) model object from its name + parameters."""
    if name == "baseline_persistence":
        return PersistenceBaseline(source_column="pm25")
    if name == "ridge_regression":
        return Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(**params))])
    if name == "random_forest":
        return RandomForestRegressor(**params)
    if name == "xgboost":
        return XGBRegressor(**params)
    raise ValueError(f"Unknown model name: {name}")


def fit_model(model, name: str, X_train, y_train, X_val, y_val):
    if name == "xgboost":    # early stopping watches the validation set
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    else:
        model.fit(X_train, y_train)
    return model


def train_and_log(name: str, params: dict, cfg: dict, data: dict, run_name: str | None = None,
                  extra_tags: dict | None = None, nested: bool = False, log_model: bool = True) -> dict:
    """Train ONE model and record it as ONE MLflow run. Returns a summary dict."""
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val, ids_val = data["X_val"], data["y_val"], data["ids_val"]
    threshold = cfg["alerts"]["pm25_threshold"]
    run_name = run_name or name

    with mlflow.start_run(run_name=run_name, nested=nested) as run:
        tags = common_run_tags(cfg, stage="training")
        # Runs on a Feast SAMPLE are demonstrations: their val metrics are not comparable -> never deployable
        tags.update({"model_type": name, "candidate": "true" if tags["feature_source"] == "parquet" else "false"})
        tags.update(extra_tags or {})
        mlflow.set_tags(tags)
        mlflow.log_params({"model_type": name, **{k: v for k, v in params.items()}})
        mlflow.log_params({"n_train_rows": len(X_train), "n_val_rows": len(X_val), "n_features": X_train.shape[1]})

        model = build_model(name, params)
        start = time.perf_counter()
        fit_model(model, name, X_train, y_train, X_val, y_val)
        duration = time.perf_counter() - start

        y_pred = model.predict(X_val)
        metrics = regression_and_alert_metrics(y_val, y_pred, threshold, prefix="val_")
        metrics["training_duration_sec"] = round(duration, 2)
        if name == "xgboost" and getattr(model, "best_iteration", None) is not None:
            metrics["best_iteration"] = int(model.best_iteration)
        mlflow.log_metrics(metrics)

        if log_model:   # tuning trials skip this to save upload time; their metrics are enough
            art_dir = run_artifact_dir(run_name)
            for p in save_prediction_plots(y_val, y_pred, ids_val, f"{run_name} (validation)", art_dir, threshold):
                mlflow.log_artifact(str(p), artifact_path="plots")
            fi = save_feature_importance(model, list(X_train.columns), art_dir)
            if fi:
                mlflow.log_artifact(str(fi), artifact_path="plots")
            mlflow.log_artifact(str(config_file("configs/pipeline_config.yaml")), artifact_path="configs")
            mlflow.log_artifact(str(config_file("configs/model_params.yaml")), artifact_path="configs")
            schema_path = project_path(f"{cfg['data']['processed_dir']}/feature_schema.json")
            mlflow.log_artifact(str(schema_path), artifact_path="configs")

            example = X_val.head(5)
            signature = infer_signature(example, model.predict(example))
            mlflow.sklearn.log_model(model, artifact_path="model", signature=signature, input_example=example)

        logger.info("%-22s val_RMSE=%.3f val_MAE=%.3f val_R2=%.3f alert_recall=%.3f (%.1fs)",
                    run_name, metrics["val_rmse"], metrics["val_mae"], metrics["val_r2"],
                    metrics["val_alert_recall"], duration)
        return {"run_id": run.info.run_id, "run_name": run_name, "model_type": name,
                "data_sha256_val": tags["data_sha256_val"], **metrics}


def load_all_splits(cfg: dict) -> dict:
    X_train, y_train, _ = load_split("train", cfg)
    X_val, y_val, ids_val = load_split("val", cfg)
    return {"X_train": X_train, "y_train": y_train, "X_val": X_val, "y_val": y_val, "ids_val": ids_val}


def run_training(only: list[str] | None = None, summary_name: str = "training_summary.json") -> list[dict]:
    """Train all enabled models, or only the names in `only` (used by Kubeflow: one pod per model)."""
    cfg = load_config()
    mp = load_model_params()
    setup_mlflow(cfg)
    data = load_all_splits(cfg)
    logger.info("Train rows: %d | Val rows: %d | Features: %d",
                len(data["X_train"]), len(data["X_val"]), data["X_train"].shape[1])

    results = []
    if mp["baseline"]["enabled"] and (only is None or "baseline_persistence" in only):
        results.append(train_and_log("baseline_persistence", {}, cfg, data))
    for name, spec in mp["models"].items():
        if spec.get("enabled", True) and (only is None or name in only):
            results.append(train_and_log(name, spec.get("params", {}), cfg, data))
    if not results:
        raise ValueError(f"No enabled model matches {only}")

    results.sort(key=lambda r: r["val_rmse"])
    if feature_source() == "feast" and summary_name == "training_summary.json":
        summary_name = "training_summary_feast.json"      # never overwrite the DVC-tracked pipeline output
    out = project_path(f"reports/{summary_name}")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Best model on validation: %s (val_RMSE=%.3f)", results[0]["run_name"], results[0]["val_rmse"])
    logger.info("Training summary written to %s", out)
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Train models and log them to MLflow")
    parser.add_argument("--models", nargs="*", default=None,
                        help="train only these (e.g. xgboost random_forest); default = all enabled")
    args = parser.parse_args()
    try:
        run_training(args.models)
        return 0
    except Exception as exc:
        logger.exception("TRAINING FAILED: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
