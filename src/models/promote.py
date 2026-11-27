"""
MODEL PROMOTION AND ROLLBACK (controlled, never automatic)

Moves the "champion" alias (= the model that should be served) to a model version and
exports that version to models/champion/ for the API.

  python -m src.models.promote                 # promote current 'candidate' if it beats the champion
  python -m src.models.promote --version 1     # promote / ROLL BACK to a specific version
  python -m src.models.promote --list          # show all versions, aliases and tags
"""
import argparse
import json
import sys
from datetime import datetime, timezone

import mlflow.sklearn
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.models.common import logger, setup_mlflow
from src.models.evaluate import export_model
from src.utils.config import load_config, project_path


def list_versions(client: MlflowClient, name: str) -> None:
    try:
        aliases = {}
        for alias, ver in client.get_registered_model(name).aliases.items():
            aliases.setdefault(str(ver), []).append(alias)
    except MlflowException:
        logger.info("No registered model named '%s' yet.", name)
        return
    for mv in sorted(client.search_model_versions(f"name = '{name}'"), key=lambda m: int(m.version)):
        logger.info("version %-3s aliases=%-22s test_rmse=%-9s data_end=%s commit=%s", mv.version,
                    ",".join(aliases.get(str(mv.version), [])) or "-", mv.tags.get("test_rmse"),
                    mv.tags.get("data_end_date"), mv.tags.get("git_commit", "")[:8])


def promote(version: str | None, force: bool) -> bool:
    cfg = load_config()
    setup_mlflow(cfg)
    client = MlflowClient()
    name = cfg["mlflow"]["registered_model_name"]

    if version is None:                       # default: promote the candidate after a check
        cand = client.get_model_version_by_alias(name, "candidate")
        version = cand.version
        report_path = project_path("reports/evaluation_report.json")
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
        champ_m = report.get("champion_test_metrics")
        cand_m = report.get("candidate_test_metrics")
        if str(report.get("registered_version")) == str(version) and champ_m and cand_m and not force:
            if cand_m["test_rmse"] > champ_m["test_rmse"]:
                logger.error("Candidate v%s RMSE %.3f is WORSE than champion RMSE %.3f -> NOT promoted "
                             "(use --force to override)", version, cand_m["test_rmse"], champ_m["test_rmse"])
                return False
            logger.info("Candidate v%s RMSE %.3f <= champion RMSE %.3f -> promoting",
                        version, cand_m["test_rmse"], champ_m["test_rmse"])

    mv = client.get_model_version(name, str(version))
    if mv.tags.get("quality_gate") != "passed":
        logger.error("Version %s did not pass the quality gate -> refusing to promote", version)
        return False

    client.set_registered_model_alias(name, "champion", mv.version)
    client.set_model_version_tag(name, mv.version, "promoted_at_utc", datetime.now(timezone.utc).isoformat())
    model = mlflow.sklearn.load_model(f"models:/{name}/{mv.version}")
    meta_path = project_path(f"{cfg['paths']['models_dir']}/candidate/model_metadata.json")
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    if str(metadata.get("model_version")) != str(mv.version):     # rollback to an older version
        metadata = {"model_name": name, "model_version": mv.version, "run_id": mv.run_id,
                    "model_type": mv.tags.get("model_type"), "data_end_date": mv.tags.get("data_end_date"),
                    "git_commit": mv.tags.get("git_commit")}
        from src.models.common import load_schema
        schema = load_schema(cfg)
        metadata.update({"target": schema["target"], "forecast_horizon_hours": schema["forecast_horizon_hours"],
                         "feature_columns": schema["feature_columns"],
                         "min_history_hours_for_inference": schema["min_history_hours_for_inference"],
                         "alert_threshold_pm25": cfg["alerts"]["pm25_threshold"]})
    metadata.update({"alias": "champion", "promoted_at_utc": datetime.now(timezone.utc).isoformat()})
    export_model(model, metadata, f"{cfg['paths']['models_dir']}/champion")
    logger.info("Version %s is now CHAMPION and exported to %s/champion/", mv.version, cfg["paths"]["models_dir"])
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Promote or roll back the champion model")
    parser.add_argument("--version", default=None, help="registry version to make champion (rollback)")
    parser.add_argument("--force", action="store_true", help="skip the candidate-vs-champion comparison")
    parser.add_argument("--list", action="store_true", help="list registered versions")
    args = parser.parse_args()
    try:
        if args.list:
            cfg = load_config()
            setup_mlflow(cfg)
            list_versions(MlflowClient(), cfg["mlflow"]["registered_model_name"])
            return 0
        return 0 if promote(args.version, args.force) else 1
    except Exception as exc:
        logger.exception("PROMOTION FAILED: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
