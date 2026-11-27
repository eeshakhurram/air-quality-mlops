"""
STEP 2 - DATA VALIDATION (quality gate for data)
Checks the raw data BEFORE it is used:
  * schema   : required columns exist with the right data types (Pandera)
  * values   : numbers are inside physically plausible ranges, categories are known
  * missing  : share of missing values per column is below the configured limit
  * duplicates: no repeated (station, datetime) pairs
  * volume   : enough rows and all configured stations present
Writes reports/validation_report.json and exits with code 1 if any check fails,
so later steps (and tomorrow's Airflow DAG) stop automatically on bad data.

Run:  python -m src.data.validation
"""
import json
import sys
from datetime import datetime, timezone

import pandas as pd
import pandera.pandas as pa

from src.utils.config import load_config, project_path
from src.utils.logger import get_logger

logger = get_logger("validation")

WIND_DIRECTIONS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
                   "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def build_schema(cfg: dict) -> pa.DataFrameSchema:
    """Pandera schema built from the config file (types + allowed ranges + allowed categories)."""
    ranges = cfg["validation"]["value_ranges"]
    columns = {
        "datetime": pa.Column("datetime64[ns]", nullable=False),
        "station": pa.Column(str, pa.Check.isin(cfg["stations"]), nullable=False),
        "wd": pa.Column(str, pa.Check.isin(WIND_DIRECTIONS), nullable=True),
    }
    for col, (low, high) in ranges.items():
        columns[col] = pa.Column(float, pa.Check.in_range(low, high), nullable=True, coerce=True)
    return pa.DataFrameSchema(columns, strict=False)


def load_raw(cfg: dict) -> pd.DataFrame:
    path = project_path(f"{cfg['data']['raw_dir']}/{cfg['data']['raw_filename']}")
    if not path.exists():
        raise FileNotFoundError(f"Raw data not found: {path}. Run ingestion first.")
    return pd.read_csv(path, parse_dates=["datetime"])


def validate(df: pd.DataFrame, cfg: dict) -> dict:
    vcfg = cfg["validation"]
    checks = []

    # 1) Schema, types, ranges, categories (Pandera collects ALL errors with lazy=True)
    schema_errors = []
    try:
        build_schema(cfg).validate(df, lazy=True)
    except pa.errors.SchemaErrors as err:
        fc = err.failure_cases
        summary = fc.groupby(["column", "check"], dropna=False).size().reset_index(name="n_failures")
        schema_errors = summary.astype(str).to_dict(orient="records")
    checks.append({"check": "schema_types_ranges_categories", "passed": not schema_errors,
                   "details": schema_errors[:50]})

    # 2) Missing values per column
    missing = df.isna().mean().round(5).to_dict()
    too_many = {c: missing.get(c, 1.0) for c, limit in vcfg["max_missing_fraction"].items()
                if missing.get(c, 1.0) > limit}
    checks.append({"check": "missing_value_fraction", "passed": not too_many,
                   "details": {"missing_fraction": missing, "columns_over_limit": too_many}})

    # 3) Duplicate (station, datetime) rows
    n_dup = int(df.duplicated(subset=["station", "datetime"]).sum())
    checks.append({"check": "no_duplicate_station_timestamps", "passed": n_dup == 0,
                   "details": {"duplicate_rows": n_dup}})

    # 4) Volume and station coverage
    missing_stations = sorted(set(cfg["stations"]) - set(df["station"].unique()))
    checks.append({"check": "row_count_and_station_coverage",
                   "passed": len(df) >= vcfg["min_rows"] and not missing_stations,
                   "details": {"rows": int(len(df)), "min_rows": vcfg["min_rows"],
                               "missing_stations": missing_stations}})

    # 5) Hourly continuity (informational: gaps are filled later in preprocessing)
    expected_per_station = int((df["datetime"].max() - df["datetime"].min()) / pd.Timedelta(hours=1)) + 1
    per_station = df.groupby("station").size()
    checks.append({"check": "hourly_continuity_info", "passed": True,
                   "details": {"expected_rows_per_station": expected_per_station,
                               "min_rows_any_station": int(per_station.min())}})

    passed = all(c["passed"] for c in checks)
    return {
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "date_range": [str(df["datetime"].min()), str(df["datetime"].max())],
        "overall_passed": passed,
        "checks": checks,
    }


def run_validation() -> bool:
    cfg = load_config()
    df = load_raw(cfg)
    report = validate(df, cfg)
    out = project_path(cfg["validation"]["report_path"])
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    for c in report["checks"]:
        logger.info("%-35s %s", c["check"], "PASSED" if c["passed"] else "FAILED")
    logger.info("Validation report written to %s", out)
    if report["overall_passed"]:
        logger.info("DATA VALIDATION PASSED")
    else:
        logger.error("DATA VALIDATION FAILED - see %s", out)
    return report["overall_passed"]


def main() -> int:
    try:
        return 0 if run_validation() else 1
    except Exception as exc:
        logger.error("VALIDATION ERROR: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
