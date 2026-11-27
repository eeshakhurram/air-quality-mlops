"""STEP B: train ONE model per pod (they run in parallel) + a tuning pod. Every run is logged to MLflow."""
from typing import NamedTuple

from kfp import dsl
from kfp.dsl import Artifact, Dataset, Input, Metrics, Output

from pipelines.kubeflow.components.common_component import ML_IMAGE


@dsl.component(base_image=ML_IMAGE, install_kfp_package=False)
def train(model_name: str, train_data: Input[Dataset], val_data: Input[Dataset], test_data: Input[Dataset],
          feature_schema: Input[Artifact], git_commit: str, raw_data_sha256: str,
          metrics: Output[Metrics]) -> NamedTuple("TrainOutputs", [("val_rmse", float), ("run_id", str)]):
    import os
    import shutil
    from collections import namedtuple

    os.environ.update({"GIT_COMMIT": git_commit, "RAW_DATA_SHA256": raw_data_sha256, "AQ_ORCHESTRATOR": "kubeflow"})
    from src.models.train import run_training
    from src.utils.config import load_config, project_dir

    processed = project_dir(load_config()["data"]["processed_dir"])
    for art, name in [(train_data, "train.parquet"), (val_data, "val.parquet"), (test_data, "test.parquet"),
                      (feature_schema, "feature_schema.json")]:
        shutil.copyfile(art.path, processed / name)

    result = run_training(only=[model_name], summary_name=f"training_summary_{model_name}.json")[0]
    for k in ("val_rmse", "val_mae", "val_r2", "val_alert_recall", "training_duration_sec"):
        metrics.log_metric(k, float(result[k]))
    out = namedtuple("TrainOutputs", ["val_rmse", "run_id"])
    return out(float(result["val_rmse"]), str(result["run_id"]))


@dsl.component(base_image=ML_IMAGE, install_kfp_package=False)
def tune(train_data: Input[Dataset], val_data: Input[Dataset], test_data: Input[Dataset],
         feature_schema: Input[Artifact], git_commit: str, raw_data_sha256: str,
         metrics: Output[Metrics]) -> NamedTuple("TuneOutputs", [("val_rmse", float), ("run_id", str)]):
    import os
    import shutil
    from collections import namedtuple

    os.environ.update({"GIT_COMMIT": git_commit, "RAW_DATA_SHA256": raw_data_sha256, "AQ_ORCHESTRATOR": "kubeflow"})
    from src.models.tune import run_tuning
    from src.utils.config import load_config, project_dir

    processed = project_dir(load_config()["data"]["processed_dir"])
    for art, name in [(train_data, "train.parquet"), (val_data, "val.parquet"), (test_data, "test.parquet"),
                      (feature_schema, "feature_schema.json")]:
        shutil.copyfile(art.path, processed / name)

    final = run_tuning()["final_tuned_run"]
    metrics.log_metric("val_rmse", float(final["val_rmse"]))
    metrics.log_metric("val_r2", float(final["val_r2"]))
    out = namedtuple("TuneOutputs", ["val_rmse", "run_id"])
    return out(float(final["val_rmse"]), str(final["run_id"]))
