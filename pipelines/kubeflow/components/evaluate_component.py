"""STEP C: evaluate the best candidate on the test split, apply the quality gate, register in MLflow.
STEP D: package the approved model as a versioned artifact (only runs if the gate passed)."""
from kfp import dsl
from kfp.dsl import Artifact, Dataset, Input, Metrics, Model, Output

from pipelines.kubeflow.components.common_component import ML_IMAGE


@dsl.component(base_image=ML_IMAGE, install_kfp_package=False)
def evaluate(train_data: Input[Dataset], val_data: Input[Dataset], test_data: Input[Dataset],
             feature_schema: Input[Artifact], candidate_scores: dict, git_commit: str, raw_data_sha256: str,
             metrics: Output[Metrics], candidate_model: Output[Model]) -> str:
    """Returns the registered model version if the quality gate PASSED, or "" if it FAILED."""
    import json
    import os
    import shutil

    os.environ.update({"GIT_COMMIT": git_commit, "RAW_DATA_SHA256": raw_data_sha256, "AQ_ORCHESTRATOR": "kubeflow"})
    from src.models.evaluate import run_evaluation
    from src.utils.config import load_config, project_dir, project_path

    cfg = load_config()
    processed = project_dir(cfg["data"]["processed_dir"])
    for art, name in [(train_data, "train.parquet"), (val_data, "val.parquet"), (test_data, "test.parquet"),
                      (feature_schema, "feature_schema.json")]:
        shutil.copyfile(art.path, processed / name)

    print("Validation RMSE reported by the training pods:", json.dumps(candidate_scores, indent=2))
    passed = run_evaluation()
    report = json.loads(project_path("reports/evaluation_report.json").read_text())
    for k, v in report["candidate_test_metrics"].items():
        metrics.log_metric(k, float(v))
    metrics.log_metric("quality_gate_passed", 1.0 if passed else 0.0)

    version = str(report.get("registered_version") or "")
    if passed:
        shutil.copytree(project_dir(f"{cfg['paths']['models_dir']}/candidate"), candidate_model.path,
                        dirs_exist_ok=True)
        candidate_model.metadata.update({"registered_version": version,
                                         "model_type": report["candidate_model_type"]})
    else:
        os.makedirs(candidate_model.path, exist_ok=True)
        print("QUALITY GATE FAILED - the model will NOT be packaged or deployed")
    return version if passed else ""


@dsl.component(base_image=ML_IMAGE, install_kfp_package=False)
def package_model(candidate_model: Input[Model], model_version: str, model_package: Output[Artifact]) -> str:
    """Bundle model + metadata + feature schema into one versioned .tar.gz and tag the registry version."""
    import tarfile

    from mlflow import MlflowClient

    from src.models.common import setup_mlflow
    from src.utils.config import load_config

    with tarfile.open(model_package.path, "w:gz") as tar:
        tar.add(candidate_model.path, arcname=f"air-quality-model-v{model_version}")
    model_package.metadata.update({"model_version": model_version, "format": "tar.gz"})

    cfg = load_config()
    setup_mlflow(cfg)
    MlflowClient().set_model_version_tag(cfg["mlflow"]["registered_model_name"], model_version,
                                         "kfp_packaged", "true")
    print(f"Packaged model version {model_version} -> {model_package.path}")
    return model_package.path
