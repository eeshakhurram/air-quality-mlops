"""
STEP 5 - HYPER-PARAMETER TUNING
Random search over the search space in configs/model_params.yaml.
MLflow structure: one PARENT run ("tuning_xgboost") with one NESTED CHILD run per trial,
then the best parameter set is re-trained and logged as a candidate model.

Run:  python -m src.models.tune
"""
import json
import random
import sys

import mlflow

from src.models.common import common_run_tags, logger, setup_mlflow
from src.models.train import load_all_splits, train_and_log
from src.utils.config import load_config, load_model_params, project_path


def sample_params(space: dict, rng: random.Random) -> dict:
    return {k: rng.choice(v) for k, v in space.items()}


def run_tuning() -> dict:
    cfg = load_config()
    tcfg = load_model_params()["tuning"]
    setup_mlflow(cfg)
    data = load_all_splits(cfg)
    rng = random.Random(tcfg["random_seed"])
    model_name = tcfg["model"]

    trials = []
    with mlflow.start_run(run_name=f"tuning_{model_name}") as parent:
        mlflow.set_tags({**common_run_tags(cfg, stage="tuning"), "model_type": model_name,
                         "tuning_parent": "true"})
        mlflow.log_params({"search_method": "random_search", "n_trials": tcfg["n_trials"],
                           "tuned_model": model_name})
        mlflow.log_dict(tcfg["search_space"], "search_space.json")

        seen = set()
        for i in range(1, tcfg["n_trials"] + 1):
            params = sample_params(tcfg["search_space"], rng)
            key = json.dumps(params, sort_keys=True)
            if key in seen:                      # skip identical combinations
                continue
            seen.add(key)
            full = {**tcfg["fixed_params"], **params}
            res = train_and_log(model_name, full, cfg, data, run_name=f"trial_{i:02d}", nested=True,
                                extra_tags={"candidate": "false", "tuning_trial": str(i),
                                            "parent_run_id": parent.info.run_id},
                                log_model=False)
            res["params"] = params
            trials.append(res)

        best = min(trials, key=lambda r: r["val_rmse"])
        mlflow.log_metrics({"best_val_rmse": best["val_rmse"], "best_val_r2": best["val_r2"]})
        mlflow.log_dict(best["params"], "best_params.json")
        logger.info("Best trial: %s val_RMSE=%.3f params=%s", best["run_name"], best["val_rmse"], best["params"])

    # Re-train the best configuration as its own (non-nested) CANDIDATE run
    final = train_and_log(model_name, {**tcfg["fixed_params"], **best["params"]}, cfg, data,
                          run_name=f"{model_name}_tuned",
                          extra_tags={"tuned_from_parent": parent.info.run_id})

    summary = {"best_trial": best, "final_tuned_run": final,
               "all_trials": sorted(trials, key=lambda r: r["val_rmse"])}
    out = project_path("reports/tuning_summary.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    logger.info("Tuning summary written to %s", out)
    return summary


def main() -> int:
    try:
        run_tuning()
        return 0
    except Exception as exc:
        logger.exception("TUNING FAILED: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
