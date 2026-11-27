"""
Submit the compiled pipeline to Kubeflow Pipelines and (optionally) wait for the result.
Used by the Airflow DAG and runnable by hand.

  python -m pipelines.kubeflow.run_pipeline --raw-key raw/manual/beijing_air_quality_raw.csv --wait

KFP_HOST (env) = address of the KFP API, default http://localhost:8888
(you expose it with: kubectl port-forward -n kubeflow svc/ml-pipeline-ui 8888:80 --address 0.0.0.0)
"""
import argparse
import os
import sys
from datetime import datetime

import kfp

from pipelines.kubeflow.pipeline_definition import COMPILED, compile_pipeline
from src.utils.logger import get_logger
from src.utils.versioning import get_git_commit

logger = get_logger("kfp-submit")


def submit(raw_key: str, raw_sha256: str = "unknown", wait: bool = False, timeout_min: int = 90,
           enable_caching: bool = False) -> str:
    host = os.getenv("KFP_HOST", "http://localhost:8888")
    compile_pipeline()                       # always submit the definition from the current code
    client = kfp.Client(host=host)
    run_name = f"air-quality-{datetime.now():%Y%m%d-%H%M%S}"
    run = client.create_run_from_pipeline_package(
        str(COMPILED), run_name=run_name, experiment_name="air-quality-forecasting",
        arguments={"raw_data_key": raw_key, "git_commit": get_git_commit(), "raw_data_sha256": raw_sha256},
        enable_caching=enable_caching)
    url = f"{host}/#/runs/details/{run.run_id}"
    logger.info("Submitted Kubeflow run '%s' (id %s)", run_name, run.run_id)
    logger.info("Watch it at: %s", url)
    if not wait:
        return "SUBMITTED"
    result = client.wait_for_run_completion(run.run_id, timeout=timeout_min * 60, sleep_duration=15)
    state = str(result.state)
    logger.info("Kubeflow run finished with state: %s", state)
    return state


def main() -> int:
    parser = argparse.ArgumentParser(description="Submit the Kubeflow training pipeline")
    parser.add_argument("--raw-key", required=True, help="object key of the validated raw CSV in storage")
    parser.add_argument("--raw-sha256", default="unknown")
    parser.add_argument("--wait", action="store_true", help="wait until the run finishes")
    parser.add_argument("--cache", action="store_true", help="allow KFP to reuse cached step results")
    args = parser.parse_args()
    try:
        state = submit(args.raw_key, args.raw_sha256, wait=args.wait, enable_caching=args.cache)
        return 0 if state in ("SUBMITTED", "SUCCEEDED") else 1
    except Exception as exc:
        logger.exception("KUBEFLOW SUBMISSION FAILED: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
