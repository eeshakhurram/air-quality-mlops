"""Load YAML configuration files, secrets from .env, and resolve project paths.

PROJECT_ROOT : where the code + configs live (the Git repository).
OUTPUT_ROOT  : where generated files go (data, reports, models, logs).
               Normally the same folder. Airflow, Kubeflow pods and tests point it elsewhere
               with the environment variable AQ_OUTPUT_ROOT so they never touch your working copy.
"""
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Secrets (DagsHub token, MLflow URI...) come from .env, which is git-ignored.
# override=False: variables already set in the environment (CI, Airflow, Kubernetes) win.
load_dotenv(PROJECT_ROOT / ".env", override=False)

OUTPUT_ROOT = Path(os.getenv("AQ_OUTPUT_ROOT", str(PROJECT_ROOT))).resolve()


def load_yaml(relative_path: str) -> dict:
    """Read a YAML file located relative to the project root."""
    path = PROJECT_ROOT / relative_path
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_config() -> dict:
    """Pipeline configuration (data, features, validation, mlflow, quality gate)."""
    return load_yaml("configs/pipeline_config.yaml")


def load_model_params() -> dict:
    """Model hyper-parameters and tuning search space."""
    return load_yaml("configs/model_params.yaml")


def project_path(relative_path: str) -> Path:
    """Path of a generated FILE (e.g. 'reports/x.json') under OUTPUT_ROOT; parent folders are created."""
    path = OUTPUT_ROOT / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def project_dir(relative_path: str) -> Path:
    """Path of a generated FOLDER under OUTPUT_ROOT; the folder is created."""
    path = OUTPUT_ROOT / relative_path
    path.mkdir(parents=True, exist_ok=True)
    return path


def config_file(relative_path: str) -> Path:
    """Path of a file that is part of the repository (configs, schemas) - always under PROJECT_ROOT."""
    return PROJECT_ROOT / relative_path
