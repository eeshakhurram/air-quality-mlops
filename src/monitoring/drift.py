"""
DATA DRIFT CHECK + RETRAINING DECISION (used by the Airflow DAG to decide whether to retrain)

Compares the NEW data (most recent `window_days`) with the REFERENCE data the current model was
trained on, using the Population Stability Index (PSI) per column:
    PSI < 0.1  no change | 0.1-0.2 moderate change | > 0.2 significant drift

Retraining is recommended if:
  * the share of drifted columns >= drift.min_share_drifted_columns, OR
  * new data arrived (newest timestamp later than the reference), OR
  * --force is given.
Writes reports/drift_report.json. Exit code 0 (the decision is in the JSON, not a failure).

Run:  python -m src.monitoring.drift --reference data/raw/beijing_air_quality_raw.csv --current <new.csv>
"""
import argparse
import json
import sys
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.utils.config import load_config, project_path
from src.utils.logger import get_logger

logger = get_logger("drift")


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population Stability Index between two numeric samples (bins = reference quantiles)."""
    ref = reference.dropna().to_numpy(dtype=float)
    cur = current.dropna().to_numpy(dtype=float)
    if len(ref) < 50 or len(cur) < 50:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref_pct = np.histogram(ref, edges)[0] / len(ref)
    cur_pct = np.histogram(cur, edges)[0] / len(cur)
    ref_pct = np.clip(ref_pct, 1e-6, None)
    cur_pct = np.clip(cur_pct, 1e-6, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def compute_drift(reference: pd.DataFrame, current: pd.DataFrame, cfg: dict, force: bool = False) -> dict:
    dcfg = cfg["drift"]
    ref_end = reference["datetime"].max()
    cur_end = current["datetime"].max()
    window_start = cur_end - pd.Timedelta(days=dcfg["window_days"])
    recent = current[current["datetime"] > window_start]
    # compare the same calendar months in the reference, so normal seasonality is not called "drift"
    months = recent["datetime"].dt.month.unique()
    ref_same_season = reference[reference["datetime"].dt.month.isin(months)]

    scores = {c: round(psi(ref_same_season[c], recent[c]), 4) for c in dcfg["columns"]}
    drifted = [c for c, v in scores.items() if not np.isnan(v) and v > dcfg["psi_threshold"]]
    share = len(drifted) / max(len([v for v in scores.values() if not np.isnan(v)]), 1)
    new_data = bool(cur_end > ref_end)
    drift_detected = share >= dcfg["min_share_drifted_columns"]
    reasons = []
    if drift_detected:
        reasons.append(f"data drift in {drifted}")
    if new_data:
        reasons.append(f"new data available ({ref_end} -> {cur_end})")
    if force:
        reasons.append("forced by user")
    return {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_period": [str(reference["datetime"].min()), str(ref_end)],
        "current_window": [str(window_start), str(cur_end)],
        "psi_threshold": dcfg["psi_threshold"],
        "psi_per_column": scores,
        "drifted_columns": drifted,
        "share_drifted": round(share, 3),
        "drift_detected": drift_detected,
        "new_data_available": new_data,
        "retrain_recommended": bool(drift_detected or new_data or force),
        "reasons": reasons or ["no drift, no new data"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Check data drift and decide whether to retrain")
    parser.add_argument("--reference", required=True, help="CSV the current model was trained on")
    parser.add_argument("--current", required=True, help="newly ingested CSV")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--output", default="reports/drift_report.json")
    args = parser.parse_args()
    try:
        cfg = load_config()
        ref = pd.read_csv(args.reference, parse_dates=["datetime"])
        cur = pd.read_csv(args.current, parse_dates=["datetime"])
        report = compute_drift(ref, cur, cfg, force=args.force)
        out = project_path(args.output)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        for c, v in report["psi_per_column"].items():
            logger.info("PSI %-6s %s", c, v)
        logger.info("Drift detected: %s | new data: %s | RETRAIN RECOMMENDED: %s (%s)",
                    report["drift_detected"], report["new_data_available"],
                    report["retrain_recommended"], "; ".join(report["reasons"]))
        logger.info("Drift report written to %s", out)
        return 0
    except Exception as exc:
        logger.exception("DRIFT CHECK FAILED: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
