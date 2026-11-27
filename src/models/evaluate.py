"""
STEP 6 - FINAL EVALUATION + QUALITY GATE + MODEL REGISTRY

1. Finds the best CANDIDATE run (lowest validation RMSE) trained on the CURRENT data.
2. Evaluates it on the untouched TEST split, together with the persistence baseline
   and (if one exists) the current "champion" model from the registry.
3. Applies the quality gate from configs/pipeline_config.yaml.
4. PASS -> registers a new version in the MLflow Model Registry, gives it the alias
          "candidate" and exports it to models/candidate/  (exit code 0)
   FAIL -> nothing is registered                         (exit code 1)

Run:  python -m src.models.evaluate
"""
import json
import shutil
import sys
from datetime import datetime, timezone

import joblib
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.models.baselines import PersistenceBaseline
from src.models.common import (
    common_run_tags,
    data_end_date,
    data_fingerprint,
    load_schema,
    load_split,
    logger,
    regression_and_alert_metrics,
    run_artifact_dir,
    save_prediction_plots,
    setup_mlflow,
)
from src.utils.config import load_config, project_dir, project_path
from src.utils.versioning import version_tags


def find_best_candidate(cfg: dict) -> mlflow.entities.Run:
    client = MlflowClient()
    exp = client.get_experiment_by_name(cfg["mlflow"]["experiment_name"])
    fp = data_fingerprint(cfg)
    filter_str = (f"tags.candidate = 'true' and tags.stage = 'training' and attributes.status = 'FINISHED' "
                  f"and tags.data_sha256_val = '{fp['data_sha256_val']}' and tags.model_type != 'baseline_persistence'")
    runs = client.search_runs([exp.experiment_id], filter_string=filter_str,
                              order_by=["metrics.val_rmse ASC"], max_results=1)
    if not runs:
        raise RuntimeError("No candidate runs for the current data. Run training first.")
    return runs[0]


def get_champion(client: MlflowClient, model_name: str):
    try:
        return client.get_model_version_by_alias(model_name, "champion")
    except MlflowException:
        return None


def check_quality_gate(test_m: dict, baseline_m: dict, gate: dict) -> dict:
    max_rmse = gate["max_rmse_ratio_vs_baseline"] * baseline_m["test_rmse"]
    checks = {
        "min_test_r2": {"value": test_m["test_r2"], "required": f">= {gate['min_test_r2']}",
                        "passed": test_m["test_r2"] >= gate["min_test_r2"]},
        "rmse_vs_baseline": {"value": round(test_m["test_rmse"] / baseline_m["test_rmse"], 4),
                             "required": f"<= {gate['max_rmse_ratio_vs_baseline']}",
                             "passed": test_m["test_rmse"] <= max_rmse},
        "min_alert_recall": {"value": test_m["test_alert_recall"], "required": f">= {gate['min_alert_recall']}",
                             "passed": test_m["test_alert_recall"] >= gate["min_alert_recall"]},
    }
    return {"passed": all(c["passed"] for c in checks.values()), "checks": checks}


def reference_statistics(cfg: dict) -> dict:
    """Quantile bins + shares of the TRAINING data for the drift columns.
    The API uses them to compute live input drift (PSI) without needing the training data."""
    import numpy as np
    import pandas as pd

    train = pd.read_parquet(project_path(f"{cfg['data']['processed_dir']}/train.parquet"))
    stats = {}
    for col in cfg["drift"]["columns"]:
        values = train[col].dropna().to_numpy(dtype=float)
        inner = np.unique(np.quantile(values, np.linspace(0, 1, 11)))[1:-1]   # bins open at both ends
        shares = np.histogram(values, np.concatenate([[-np.inf], inner, [np.inf]]))[0] / len(values)
        stats[col] = {"inner_edges": [float(e) for e in inner], "shares": [float(x) for x in shares],
                      "mean": float(values.mean()), "std": float(values.std())}
    return stats


def export_model(model, metadata: dict, folder: str) -> None:
    out = project_dir(folder)
    for old in out.glob("*"):
        if old.is_file() and old.name != ".gitkeep":
            old.unlink()
    cfg = load_config()
    joblib.dump(model, out / "model.joblib")
    with open(out / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    shutil.copyfile(project_path(f"{cfg['data']['processed_dir']}/feature_schema.json"),
                    out / "feature_schema.json")
    with open(out / "reference_stats.json", "w", encoding="utf-8") as f:
        json.dump(reference_statistics(cfg), f, indent=2)


def run_evaluation() -> bool:
    cfg = load_config()
    setup_mlflow(cfg)
    client = MlflowClient()
    threshold = cfg["alerts"]["pm25_threshold"]
    model_name = cfg["mlflow"]["registered_model_name"]
    schema = load_schema(cfg)
    X_test, y_test, ids_test = load_split("test", cfg)

    best = find_best_candidate(cfg)
    cand_type = best.data.tags.get("model_type")
    logger.info("Best candidate: run '%s' (%s) val_RMSE=%.3f", best.info.run_name, cand_type,
                best.data.metrics["val_rmse"])
    model = mlflow.sklearn.load_model(f"runs:/{best.info.run_id}/model")

    y_pred = model.predict(X_test)
    test_m = regression_and_alert_metrics(y_test, y_pred, threshold, prefix="test_")
    baseline_m = regression_and_alert_metrics(y_test, PersistenceBaseline().fit(X_test).predict(X_test),
                                              threshold, prefix="test_")

    champion = get_champion(client, model_name)
    champion_m = None
    if champion is not None:
        try:
            champ_model = mlflow.sklearn.load_model(f"models:/{model_name}@champion")
            champion_m = regression_and_alert_metrics(y_test, champ_model.predict(X_test), threshold, prefix="test_")
            logger.info("Current champion v%s on same test set: RMSE=%.3f", champion.version, champion_m["test_rmse"])
        except Exception as exc:     # e.g. champion uses a different feature set
            logger.warning("Could not evaluate champion on current test data: %s", exc)

    gate = check_quality_gate(test_m, baseline_m, cfg["quality_gate"])
    for name, c in gate["checks"].items():
        logger.info("Quality gate %-18s value=%-8s required %-8s %s", name, c["value"], c["required"],
                    "PASSED" if c["passed"] else "FAILED")

    report = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_run_id": best.info.run_id,
        "candidate_run_name": best.info.run_name,
        "candidate_model_type": cand_type,
        "test_rows": int(len(X_test)),
        "test_period": [str(ids_test["datetime"].min()), str(ids_test["datetime"].max())],
        "candidate_test_metrics": test_m,
        "baseline_test_metrics": baseline_m,
        "champion_version": champion.version if champion else None,
        "champion_test_metrics": champion_m,
        "quality_gate": gate,
        "registered_version": None,
    }

    # Log the evaluation itself as an MLflow run (audit trail)
    with mlflow.start_run(run_name="final_evaluation"):
        mlflow.set_tags({**common_run_tags(cfg, stage="evaluation"), "candidate_run_id": best.info.run_id,
                         "quality_gate": "passed" if gate["passed"] else "failed"})
        mlflow.log_metrics(test_m)
        mlflow.log_metrics({f"baseline_{k}": v for k, v in baseline_m.items()})
        art_dir = run_artifact_dir("final_evaluation")
        for p in save_prediction_plots(y_test, y_pred, ids_test, f"{best.info.run_name} (test)", art_dir, threshold):
            mlflow.log_artifact(str(p), artifact_path="plots")

        if gate["passed"]:
            mv = mlflow.register_model(f"runs:/{best.info.run_id}/model", model_name)
            client.set_registered_model_alias(model_name, "candidate", mv.version)
            vt = version_tags()
            for k, v in {"quality_gate": "passed", "model_type": cand_type,
                         "test_rmse": test_m["test_rmse"], "test_r2": test_m["test_r2"],
                         "test_alert_recall": test_m["test_alert_recall"],
                         "git_commit": vt["git_commit"], "dvc_raw_md5": vt["dvc_raw_md5"],
                         "dvc_lock_md5": vt["dvc_lock_md5"],
                         "data_end_date": data_end_date(cfg)}.items():
                client.set_model_version_tag(model_name, mv.version, k, str(v))
            report["registered_version"] = mv.version
            mlflow.set_tag("registered_version", mv.version)
            metadata = {
                "model_name": model_name, "model_version": mv.version, "alias": "candidate",
                "run_id": best.info.run_id, "model_type": cand_type,
                "target": schema["target"], "forecast_horizon_hours": schema["forecast_horizon_hours"],
                "feature_columns": schema["feature_columns"],
                "min_history_hours_for_inference": schema["min_history_hours_for_inference"],
                "alert_threshold_pm25": threshold, "test_metrics": test_m,
                "git_commit": vt["git_commit"], "dvc_raw_md5": vt["dvc_raw_md5"],
                "data_end_date": data_end_date(cfg),
                "exported_at_utc": datetime.now(timezone.utc).isoformat(),
            }
            export_model(model, metadata, f"{cfg['paths']['models_dir']}/candidate")
            logger.info("QUALITY GATE PASSED -> registered '%s' version %s (alias: candidate)", model_name, mv.version)
            logger.info("Exported to %s/candidate/", cfg["paths"]["models_dir"])
        else:
            logger.error("QUALITY GATE FAILED -> model NOT registered and must not be deployed")

        out = project_path("reports/evaluation_report.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        mlflow.log_artifact(str(out))
    logger.info("Evaluation report written to %s", out)
    return gate["passed"]


def main() -> int:
    try:
        return 0 if run_evaluation() else 1
    except Exception as exc:
        logger.exception("EVALUATION FAILED: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
