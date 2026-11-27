"""
Save the APPROVED model into the BentoML model store as 'air_quality_pm25' (a new versioned tag each time).

  python -m src.serving.bento_package --source local     # from models/champion (default)
  python -m src.serving.bento_package --source mlflow    # from MLflow: models:/air-quality-pm25-forecaster@champion
Then:  bentoml build   ->   bentoml containerize air_quality_forecaster:latest
"""
import argparse
import json
import sys

import bentoml

from src.serving.model_loader import _from_local
from src.utils.config import load_config
from src.utils.logger import get_logger

logger = get_logger("bento-package")
MODEL_NAME = "air_quality_pm25"


def _plain(metadata: dict) -> dict:
    """BentoML metadata must be simple JSON values."""
    return json.loads(json.dumps(metadata, default=str))


def package(source: str, model_uri: str) -> str:
    cfg = load_config()
    if source == "mlflow":
        from src.models.common import setup_mlflow
        from src.serving.model_loader import _from_mlflow
        setup_mlflow(cfg)
        loaded = _from_mlflow(model_uri)                      # metadata (features, version, ...) from the registry
        name = cfg["mlflow"]["registered_model_name"]
        version_uri = f"models:/{name}/{loaded.version}"      # pin the exact approved version
        bm = bentoml.mlflow.import_model(MODEL_NAME, model_uri=version_uri, metadata=_plain(loaded.metadata),
                                         labels={"model_version": loaded.version, "source": "mlflow"})
    else:
        loaded = _from_local("models/champion")
        bm = bentoml.sklearn.save_model(MODEL_NAME, loaded.model, metadata=_plain(loaded.metadata),
                                        labels={"model_version": loaded.version, "source": "local-champion"})
    logger.info("Saved BentoML model %s (registry version %s)", bm.tag, loaded.version)
    return str(bm.tag)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["local", "mlflow"], default="local")
    parser.add_argument("--model-uri", default="models:/air-quality-pm25-forecaster@champion")
    args = parser.parse_args()
    try:
        package(args.source, args.model_uri)
        return 0
    except Exception as exc:
        logger.exception("BENTO PACKAGING FAILED: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
