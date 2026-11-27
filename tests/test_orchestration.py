"""Pipeline-definition tests: the Kubeflow pipeline compiles and the Airflow DAG has the right structure."""
import pytest

from src.utils.config import PROJECT_ROOT


def test_kubeflow_pipeline_compiles(tmp_path):
    pytest.importorskip("kfp")
    import yaml
    from kfp import compiler

    from pipelines.kubeflow.pipeline_definition import air_quality_pipeline
    out = tmp_path / "pipeline.yaml"
    compiler.Compiler().compile(air_quality_pipeline, str(out))
    spec = next(yaml.safe_load_all(out.read_text()))     # doc 1 = pipeline, doc 2 = k8s settings
    tasks = set(spec["root"]["dag"]["tasks"])
    assert {"preprocess", "evaluate"} <= tasks
    assert sum(t.startswith("train") for t in tasks) >= 4      # parallel training pods
    assert any(t.startswith("condition") for t in tasks)       # package only if gate passed


def test_airflow_dag_structure():
    pytest.importorskip("airflow")
    from airflow.models import DagBag
    bag = DagBag(dag_folder=str(PROJECT_ROOT / "pipelines" / "airflow" / "dags"))
    assert not bag.import_errors, bag.import_errors
    dag = bag.get_dag("air_quality_ml_orchestrator")
    ids = {t.task_id for t in dag.tasks}
    assert {"ingest_data", "validate_data", "check_drift", "decide_retraining",
            "upload_validated_data", "trigger_kubeflow_pipeline", "skip_retraining"} <= ids
    assert dag.get_task("validate_data").upstream_task_ids == {"ingest_data"}
    assert dag.default_args["retries"] >= 1
