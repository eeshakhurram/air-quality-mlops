"""
Start the Airflow retraining DAG through the Airflow 3 REST API (used when monitoring detects a problem).

  python -m src.monitoring.trigger_retraining --reason "manual test"

Env: AIRFLOW_URL (default http://localhost:8080), AIRFLOW_USERNAME / AIRFLOW_PASSWORD (default airflow/airflow
for the local Docker setup - change them for anything shared).
"""
import argparse
import os
import sys

import requests

from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("retrain-trigger")


def _token(base: str) -> str:
    r = requests.post(f"{base}/auth/token", timeout=15,
                      json={"username": os.getenv("AIRFLOW_USERNAME", "airflow"),
                            "password": os.getenv("AIRFLOW_PASSWORD", "airflow")})
    r.raise_for_status()
    return r.json()["access_token"]


def trigger_dag(dag_id: str, conf: dict | None = None, note: str = "") -> dict:
    base = os.getenv("AIRFLOW_URL", "http://localhost:8080").rstrip("/")
    headers = {"Authorization": f"Bearer {_token(base)}"}
    body = {"logical_date": None, "conf": conf or {}, "note": note[:1000] or None}
    r = requests.post(f"{base}/api/v2/dags/{dag_id}/dagRuns", json=body, headers=headers, timeout=30)
    r.raise_for_status()
    run = r.json()
    logger.info("Triggered Airflow DAG %s -> run %s (state %s)", dag_id, run.get("dag_run_id"), run.get("state"))
    return {"dag_id": dag_id, "dag_run_id": run.get("dag_run_id"), "state": run.get("state")}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reason", default="manual retraining request")
    args = parser.parse_args()
    try:
        trigger_dag(load_config()["monitoring"]["airflow_dag_id"], {"force_retrain": True}, args.reason)
        return 0
    except Exception as exc:
        logger.error("Could not trigger Airflow: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
