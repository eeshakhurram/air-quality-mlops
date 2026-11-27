"""STEP A: download validated raw data from object storage, re-validate, build features, split."""
from kfp import dsl
from kfp.dsl import Artifact, Dataset, Output

from pipelines.kubeflow.components.common_component import ML_IMAGE


@dsl.component(base_image=ML_IMAGE, install_kfp_package=False)
def preprocess(raw_data_key: str, train_data: Output[Dataset], val_data: Output[Dataset],
               test_data: Output[Dataset], feature_schema: Output[Artifact]) -> int:
    import shutil

    from src.data.storage import download_file
    from src.data.validation import run_validation
    from src.features.preprocessing import run_preprocessing
    from src.utils.config import load_config, project_dir, project_path

    cfg = load_config()
    raw_file = project_path(f"{cfg['data']['raw_dir']}/{cfg['data']['raw_filename']}")
    download_file(raw_data_key, raw_file)
    if not run_validation():                         # defence in depth: never train on bad data
        raise RuntimeError("Data validation failed inside the Kubeflow pipeline")
    run_preprocessing()

    processed = project_dir(cfg["data"]["processed_dir"])
    shutil.copyfile(processed / "train.parquet", train_data.path)
    shutil.copyfile(processed / "val.parquet", val_data.path)
    shutil.copyfile(processed / "test.parquet", test_data.path)
    shutil.copyfile(processed / "feature_schema.json", feature_schema.path)

    import pandas as pd
    rows = len(pd.read_parquet(train_data.path))
    train_data.metadata["rows"] = rows
    return rows
