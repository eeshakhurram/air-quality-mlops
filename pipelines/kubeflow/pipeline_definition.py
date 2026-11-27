"""
KUBEFLOW PIPELINE: the ML workflow graph (Steps A-D of requirement 3.4).

  preprocess ──► train(baseline) ─┐
             ├─► train(ridge)    ─┤
             ├─► train(rf)       ─┼─► evaluate (quality gate + registry) ──[if passed]──► package_model
             ├─► train(xgboost)  ─┤
             └─► tune(xgboost)   ─┘
Component outputs (datasets, schema, scores, model) are passed explicitly to later components.

Compile:  python -m pipelines.kubeflow.pipeline_definition
          -> pipelines/kubeflow/compiled_pipeline.yaml
"""
from pathlib import Path

from kfp import compiler, dsl, kubernetes

from pipelines.kubeflow.components.common_component import SECRET_ENV, SECRET_NAME
from pipelines.kubeflow.components.evaluate_component import evaluate, package_model
from pipelines.kubeflow.components.preprocess_component import preprocess
from pipelines.kubeflow.components.train_component import train, tune

MODELS = ["baseline_persistence", "ridge_regression", "random_forest", "xgboost"]
COMPILED = Path(__file__).resolve().parent / "compiled_pipeline.yaml"


def _configure(task, memory_limit: str = "4G", retries: int = 1):
    """Secrets as env vars, local image (loaded with kind), resources and retries for one task."""
    kubernetes.use_secret_as_env(task, secret_name=SECRET_NAME, secret_key_to_env=SECRET_ENV)
    kubernetes.set_image_pull_policy(task, "IfNotPresent")
    task.set_memory_request("512M").set_memory_limit(memory_limit)
    task.set_cpu_request("0.5").set_cpu_limit("2")
    task.set_retry(num_retries=retries)
    return task


@dsl.pipeline(name="air-quality-training-pipeline",
              description="Feature engineering, parallel training, tuning, evaluation gate, registration, packaging")
def air_quality_pipeline(raw_data_key: str, git_commit: str = "unknown", raw_data_sha256: str = "unknown"):
    pre = _configure(preprocess(raw_data_key=raw_data_key)).set_display_name("A. preprocess + split")
    data = dict(train_data=pre.outputs["train_data"], val_data=pre.outputs["val_data"],
                test_data=pre.outputs["test_data"], feature_schema=pre.outputs["feature_schema"])
    versions = dict(git_commit=git_commit, raw_data_sha256=raw_data_sha256)

    scores, train_tasks = {}, []
    for name in MODELS:
        t = _configure(train(model_name=name, **data, **versions), memory_limit="6G")
        t.set_display_name(f"B. train {name}")
        scores[name] = t.outputs["val_rmse"]
        train_tasks.append(t)
    tuning = _configure(tune(**data, **versions)).set_display_name("B. tune xgboost")
    scores["xgboost_tuned"] = tuning.outputs["val_rmse"]

    ev = _configure(evaluate(**data, candidate_scores=scores, **versions), retries=0)
    ev.set_display_name("C. evaluate + quality gate + register")
    ev.after(*train_tasks, tuning)

    # evaluate returns the registered version, or "" when the quality gate failed
    with dsl.If(ev.outputs["Output"] != "", name="quality-gate-passed"):
        pkg = _configure(package_model(candidate_model=ev.outputs["candidate_model"],
                                       model_version=ev.outputs["Output"]))
        pkg.set_display_name("D. package approved model")


def compile_pipeline(path: Path = COMPILED) -> Path:
    compiler.Compiler().compile(air_quality_pipeline, str(path))
    return path


if __name__ == "__main__":
    print("Compiled ->", compile_pipeline())
