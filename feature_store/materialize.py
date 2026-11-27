"""
Build and fill the Feast feature store from the DVC-versioned processed data.

  python -m feature_store.materialize            export -> apply -> materialize -> demo queries
  python -m feature_store.materialize --check    + training/serving skew and freshness checks
"""
import argparse
import sys

import numpy as np
import pandas as pd

from src.features import feast_store as fs
from src.features.preprocessing import get_feature_columns
from src.utils.config import load_config, project_path
from src.utils.logger import get_logger

logger = get_logger("materialize")


def main() -> int:
    parser = argparse.ArgumentParser(description="Export, apply and materialize Feast features")
    parser.add_argument("--check", action="store_true", help="run skew + freshness checks after materializing")
    args = parser.parse_args()
    try:
        cfg = load_config()
        fs.export_feature_source(cfg)
        fs.apply_repo()
        fs.materialize()

        online = fs.get_online_features(cfg["stations"][:3], cfg)
        logger.info("ONLINE features (latest per station):\n%s",
                    online[["station", "datetime", "pm25", "pm25_lag_1h", "pm25_roll_mean_24h"]].to_string(index=False))
        logger.info("Feature repo version (feast_repo_hash): %s", fs.repo_hash())

        if args.check:
            test = pd.read_parquet(project_path(f"{cfg['data']['processed_dir']}/test.parquet"))
            sample = test.sample(n=min(500, len(test)), random_state=0)
            hist = fs.get_training_features(sample[["station", "datetime"]], cfg)
            merged = sample.merge(hist, on=["station", "datetime"], suffixes=("", "_feast"))
            cols = get_feature_columns(cfg)
            max_diff = max(float(np.abs(merged[c] - merged[f"{c}_feast"]).max()) for c in cols)
            logger.info("Training/serving skew check: %d rows, max |parquet - feast| = %.6f -> %s",
                        len(merged), max_diff, "OK" if max_diff < 1e-4 else "MISMATCH")
            logger.info("Freshness of online features:\n%s", fs.freshness_report(cfg).to_string(index=False))
            if max_diff >= 1e-4:
                return 1
        return 0
    except Exception as exc:
        logger.exception("FEATURE STORE STEP FAILED: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
