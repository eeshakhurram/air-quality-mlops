"""
Builds reports/model_comparison.md: a table comparing every model + the justification
for the selected model. Copy it into REPORT.md / your slides.

Run:  python -m src.models.report
"""
import json
import sys

from src.models.common import data_end_date
from src.utils.config import load_config, project_path
from src.utils.logger import get_logger

logger = get_logger("report")


def _load(name: str):
    p = project_path(f"reports/{name}")
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def run_report() -> None:
    cfg = load_config()
    training = _load("training_summary.json")
    tuning = _load("tuning_summary.json")
    evaluation = _load("evaluation_report.json")
    if not training or not evaluation:
        raise FileNotFoundError("Run train and evaluate first")
    current = training[0].get("data_sha256_val")
    rows = list(training)
    if tuning and tuning["final_tuned_run"].get("data_sha256_val") == current:
        rows.append(tuning["final_tuned_run"])      # only compare runs trained on the SAME data
    elif tuning:
        logger.warning("tuning_summary.json is from different data - re-run tuning to include it")
    rows.sort(key=lambda r: r["val_rmse"])

    lines = ["# Model comparison and selection", "",
             f"Data: {cfg['data']['source_name']}, up to {data_end_date(cfg)}. "
             f"Target: PM2.5 {cfg['features']['forecast_horizon_hours']} hours ahead. "
             f"Alert threshold: {cfg['alerts']['pm25_threshold']:g} ug/m3.", "",
             "## Validation results (all candidates)", "",
             "| Run | Model | val RMSE | val MAE | val R2 | alert recall | alert precision | train time (s) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['run_name']} | {r['model_type']} | {r['val_rmse']:.3f} | {r['val_mae']:.3f} | "
                     f"{r['val_r2']:.3f} | {r['val_alert_recall']:.3f} | {r['val_alert_precision']:.3f} | "
                     f"{r['training_duration_sec']:.1f} |")
    c, b = evaluation["candidate_test_metrics"], evaluation["baseline_test_metrics"]
    gate = evaluation["quality_gate"]
    lines += ["", "## Selected model on the untouched test set", "",
              f"Selected: **{evaluation['candidate_run_name']}** ({evaluation['candidate_model_type']}), "
              f"chosen because it has the lowest validation RMSE.", "",
              "| Metric | Selected model | Persistence baseline |", "|---|---|---|"]
    for k in ["test_rmse", "test_mae", "test_r2", "test_alert_recall", "test_alert_precision", "test_alert_f1"]:
        lines.append(f"| {k} | {c[k]:.3f} | {b[k]:.3f} |")
    improvement = 100 * (1 - c["test_rmse"] / b["test_rmse"])
    lines += ["", f"The selected model's RMSE is {improvement:.1f}% lower than the persistence baseline.", "",
              f"## Quality gate: {'PASSED' if gate['passed'] else 'FAILED'}", "",
              "| Check | Value | Required | Result |", "|---|---|---|---|"]
    for name, chk in gate["checks"].items():
        lines.append(f"| {name} | {chk['value']} | {chk['required']} | {'PASSED' if chk['passed'] else 'FAILED'} |")
    lines += ["", f"Registered model version: {evaluation['registered_version']}", ""]
    out = project_path("reports/model_comparison.md")
    out.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Model comparison written to %s", out)


def main() -> int:
    try:
        run_report()
        return 0
    except Exception as exc:
        logger.error("REPORT FAILED: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
