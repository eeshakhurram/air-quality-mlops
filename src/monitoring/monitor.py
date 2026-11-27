"""
OFFLINE MODEL MONITORING (complements the live Prometheus metrics of the API).

1. Data drift + data quality (Evidently): inputs seen by the API (prediction log) vs training data.
2. Model performance when ground truth arrives: join logged forecasts with the actual PM2.5 measured
   later (newly ingested raw data), per model version.
3. Decision: retrain if drift share or performance crosses the thresholds in configs/pipeline_config.yaml
   (monitoring). With --trigger-retraining the Airflow DAG is started through its REST API.

Run:  python -m src.monitoring.monitor --predictions logs/predictions.jsonl \
          --reference data/processed/train.parquet --actuals data/raw/beijing_air_quality_raw.csv
Outputs: reports/monitoring/evidently_report.html, reports/monitoring/monitoring_summary.json
"""
import argparse
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.utils.config import load_config, project_dir
from src.utils.logger import get_logger

logger = get_logger("monitor")


def load_prediction_log(path: str) -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rec = json.loads(line)
                rows.append({**{k: v for k, v in rec.items() if k != "inputs"}, **rec.get("inputs", {})})
    if not rows:
        raise ValueError(f"No predictions logged in {path}")
    df = pd.DataFrame(rows)
    df["forecast_for"] = pd.to_datetime(df["forecast_for"])
    return df


def evidently_drift(reference: pd.DataFrame, current: pd.DataFrame, columns: list[str], html_path) -> dict:
    from evidently import Report
    from evidently.presets import DataDriftPreset, DataSummaryPreset

    cols = [c for c in columns if c in reference.columns and c in current.columns]
    snapshot = Report([DataDriftPreset(), DataSummaryPreset()]).run(current_data=current[cols],
                                                                     reference_data=reference[cols])
    snapshot.save_html(str(html_path))
    result = {"columns": cols, "drifted_columns": [], "drift_scores": {}}
    for metric in snapshot.dict()["metrics"]:
        name, value = metric["metric_name"], metric["value"]
        if name.startswith("DriftedColumnsCount"):
            result["drift_share"] = float(value["share"])
            result["drifted_count"] = int(value["count"])
        elif name.startswith("ValueDrift(column="):
            col = name.split("column=")[1].split(",")[0]
            method = str(metric["config"].get("method", ""))
            threshold = float(metric["config"].get("threshold", 0.05))
            # Evidently picks the test by sample size: p-value tests drift when value < threshold,
            # distance-based tests (e.g. Wasserstein) drift when value >= threshold
            drifted = float(value) < threshold if "p_value" in method else float(value) >= threshold
            result["drift_scores"][col] = {"method": method, "value": round(float(value), 6),
                                           "threshold": threshold, "drifted": drifted}
            if drifted:
                result["drifted_columns"].append(col)
    result["missing_share_current"] = round(float(current[cols].isna().mean().mean()), 4)
    return result


def performance_with_labels(preds: pd.DataFrame, actuals: pd.DataFrame, threshold: float) -> dict:
    """Compare each logged forecast with the PM2.5 actually measured at forecast_for."""
    truth = actuals[["station", "datetime", "pm25"]].rename(columns={"datetime": "forecast_for",
                                                                     "pm25": "actual_pm25"})
    truth["forecast_for"] = pd.to_datetime(truth["forecast_for"])
    joined = preds.merge(truth, on=["station", "forecast_for"], how="inner").dropna(subset=["actual_pm25"])
    if joined.empty:
        return {"labelled_predictions": 0}
    out = {"labelled_predictions": int(len(joined)), "per_model_version": {}}
    for version, g in joined.groupby("model_version"):
        err = g["predicted_pm25"] - g["actual_pm25"]
        real = g["actual_pm25"] >= threshold
        recall = float((g.loc[real, "predicted_pm25"] >= threshold).mean()) if real.any() else None
        out["per_model_version"][str(version)] = {
            "n": int(len(g)), "mae": round(float(err.abs().mean()), 3),
            "rmse": round(float(np.sqrt((err ** 2).mean())), 3),
            "alert_recall": round(recall, 3) if recall is not None else None,
        }
    return out


def decide(drift: dict, perf: dict, mcfg: dict) -> dict:
    reasons = []
    if drift.get("drift_share", 0) >= mcfg["drift_share_threshold"]:
        reasons.append(f"data drift in {drift['drifted_columns']} (share {drift['drift_share']:.2f})")
    for version, p in perf.get("per_model_version", {}).items():
        if p["mae"] > mcfg["max_mae_with_labels"]:
            reasons.append(f"model v{version} MAE {p['mae']} > {mcfg['max_mae_with_labels']}")
        if p["alert_recall"] is not None and p["alert_recall"] < mcfg["min_recall_with_labels"]:
            reasons.append(f"model v{version} alert recall {p['alert_recall']} < {mcfg['min_recall_with_labels']}")
    return {"retrain_recommended": bool(reasons), "reasons": reasons or ["all monitored values within limits"]}


def run(predictions: str, reference: str, actuals: str | None, trigger: bool) -> dict:
    cfg = load_config()
    mcfg = cfg["monitoring"]
    preds = load_prediction_log(predictions)
    ref = pd.read_parquet(reference) if reference.endswith(".parquet") else pd.read_csv(reference)
    ref = ref.sample(n=min(mcfg["reference_sample_rows"], len(ref)), random_state=0)
    out_dir = project_dir("reports/monitoring")

    drift = evidently_drift(ref, preds, mcfg["columns"], out_dir / "evidently_report.html")
    perf = (performance_with_labels(preds, pd.read_csv(actuals), cfg["alerts"]["pm25_threshold"])
            if actuals else {"labelled_predictions": 0})
    decision = decide(drift, perf, mcfg)
    summary = {"checked_at_utc": datetime.now(timezone.utc).isoformat(), "predictions_analysed": int(len(preds)),
               "model_versions_seen": sorted(map(str, preds["model_version"].unique())),
               "drift": drift, "performance_with_labels": perf, **decision}
    if trigger and decision["retrain_recommended"]:
        from src.monitoring.trigger_retraining import trigger_dag
        summary["airflow_run"] = trigger_dag(mcfg["airflow_dag_id"], conf={"force_retrain": True},
                                             note="; ".join(decision["reasons"]))
    (out_dir / "monitoring_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Drift share %.2f (drifted: %s) | labelled predictions: %s",
                drift.get("drift_share", 0), drift["drifted_columns"], perf.get("labelled_predictions"))
    logger.info("RETRAIN RECOMMENDED: %s -> %s", decision["retrain_recommended"], "; ".join(decision["reasons"]))
    logger.info("Reports: %s", out_dir)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Drift, data-quality and performance monitoring")
    parser.add_argument("--predictions", default="logs/predictions.jsonl", help="API prediction log (JSONL)")
    parser.add_argument("--reference", default="data/processed/train.parquet")
    parser.add_argument("--actuals", default=None, help="raw CSV containing the real PM2.5 (ground truth)")
    parser.add_argument("--trigger-retraining", action="store_true", help="start the Airflow DAG if needed")
    args = parser.parse_args()
    try:
        run(args.predictions, args.reference, args.actuals, args.trigger_retraining)
        return 0
    except Exception as exc:
        logger.exception("MONITORING FAILED: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
