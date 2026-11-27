"""
AIRFLOW DAG: scheduled ingestion + validation, then triggers the Kubeflow ML pipeline.

  ingest_data -> validate_data -> check_drift -> decide_retraining
      decide_retraining --(retrain)--> upload_validated_data -> trigger_kubeflow_pipeline --> pipeline_summary
      decide_retraining --(no need)--> skip_retraining ---------------------------------> pipeline_summary

* Schedule: weekly (scheduled retraining) + manual trigger with parameters.
* Retraining trigger: new data, significant data drift, or force_retrain=True (conditional branch).
* Every ML step runs our project code with a separate Python environment (/home/airflow/ml-venv),
  so Airflow's own libraries never clash with the ML libraries.
* Retries + timeouts on every task; task logs are visible in the Airflow UI.
"""
import json
import os
from datetime import datetime, timedelta
from pathlib import Path

from airflow.providers.standard.operators.bash import BashOperator
from airflow.providers.standard.operators.empty import EmptyOperator
from airflow.providers.standard.operators.python import BranchPythonOperator, PythonOperator
from airflow.sdk import DAG, Param

PROJECT = os.getenv("AQ_PROJECT_DIR", "/opt/project")                 # repository mounted read-write
WORK = os.getenv("AQ_OUTPUT_ROOT", "/opt/airflow/aq_work")            # Airflow's own output folder
PY = os.getenv("AQ_ML_PYTHON", "/home/airflow/ml-venv/bin/python")    # ML virtual environment
RUN = f"cd {PROJECT} && {PY} -m"
RAW_FILE = f"{WORK}/data/raw/beijing_air_quality_raw.csv"
REFERENCE_FILE = f"{PROJECT}/data/raw/beijing_air_quality_raw.csv"    # data the current model was trained on

default_args = {
    "owner": "mlops-team",
    "retries": 2,
    "retry_delay": timedelta(minutes=1),
    "execution_timeout": timedelta(hours=2),
}


def _decide(**context) -> str:
    report = json.loads(Path(WORK, "reports", "drift_report.json").read_text())
    print("Drift decision:", json.dumps({k: report[k] for k in
                                         ("drift_detected", "new_data_available", "retrain_recommended", "reasons")}))
    return "upload_validated_data" if report["retrain_recommended"] else "skip_retraining"


def _summary(**context) -> None:
    ti = context["ti"]
    report = json.loads(Path(WORK, "reports", "drift_report.json").read_text())
    validation = json.loads(Path(WORK, "reports", "validation_report.json").read_text())
    print("=" * 70)
    print("Data validation passed :", validation["overall_passed"], "| rows:", validation["rows"])
    print("Retraining recommended :", report["retrain_recommended"], "->", "; ".join(report["reasons"]))
    key = ti.xcom_pull(task_ids="upload_validated_data")
    print("Data sent to Kubeflow  :", key or "(not needed - retraining skipped)")
    print("=" * 70)


with DAG(
    dag_id="air_quality_ml_orchestrator",
    description="Ingest + validate air-quality data, detect drift, trigger Kubeflow training when needed",
    schedule="@weekly",
    start_date=datetime(2026, 11, 1),
    catchup=False,
    max_active_runs=1,
    default_args=default_args,
    tags=["air-quality", "mlops", "kubeflow"],
    params={
        "end_date": Param("2017-02-28", type="string", description="last day of data to ingest (YYYY-MM-DD)"),
        "force_retrain": Param(False, type="boolean", description="retrain even without drift/new data"),
    },
) as dag:

    ingest_data = BashOperator(
        task_id="ingest_data",
        bash_command=f"{RUN} src.data.ingestion --end-date {{{{ params.end_date }}}}",
    )

    validate_data = BashOperator(
        task_id="validate_data",
        bash_command=f"{RUN} src.data.validation",
        retries=0,                                   # bad data will not fix itself by retrying
    )

    check_drift = BashOperator(
        task_id="check_drift",
        bash_command=(f"{RUN} src.monitoring.drift --reference {REFERENCE_FILE} --current {RAW_FILE}"
                      " {% if params.force_retrain %}--force{% endif %}"),
    )

    decide_retraining = BranchPythonOperator(task_id="decide_retraining", python_callable=_decide)

    upload_validated_data = BashOperator(
        task_id="upload_validated_data",
        # last printed line (the object key) is pushed to XCom for the next task
        bash_command=(
            'KEY="raw/$(date -u +%Y%m%dT%H%M%SZ)/beijing_air_quality_raw.csv" && '
            f'{RUN} src.data.storage upload --file {RAW_FILE} --key "$KEY" && echo "$KEY"'
        ),
    )

    trigger_kubeflow_pipeline = BashOperator(
        task_id="trigger_kubeflow_pipeline",
        bash_command=(
            f'SHA=$(sha256sum {RAW_FILE} | cut -d" " -f1) && '
            f"{RUN} pipelines.kubeflow.run_pipeline "
            "--raw-key \"{{ ti.xcom_pull(task_ids='upload_validated_data') }}\" --raw-sha256 \"$SHA\" --wait"
        ),
        execution_timeout=timedelta(hours=2),
    )

    skip_retraining = EmptyOperator(task_id="skip_retraining")

    pipeline_summary = PythonOperator(
        task_id="pipeline_summary",
        python_callable=_summary,
        trigger_rule="none_failed_min_one_success",   # runs after whichever branch was taken
    )

    ingest_data >> validate_data >> check_drift >> decide_retraining
    decide_retraining >> upload_validated_data >> trigger_kubeflow_pipeline >> pipeline_summary
    decide_retraining >> skip_retraining >> pipeline_summary
