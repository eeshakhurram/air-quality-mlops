"""
STEP 1 - DATA INGESTION
Downloads the UCI Beijing Multi-Site Air Quality dataset, extracts the 12 station CSV
files (the download is a zip inside a zip), combines them into ONE table, standardises
column names, filters the configured date range and saves data/raw/beijing_air_quality_raw.csv

Run:  python -m src.data.ingestion
      python -m src.data.ingestion --source-zip "C:/path/to/manually_downloaded.zip"
"""
import argparse
import io
import json
import shutil
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

from src.utils.config import OUTPUT_ROOT, load_config, project_path
from src.utils.logger import get_logger

logger = get_logger("ingestion")

# Original UCI column name -> clean snake_case name used everywhere in the project
COLUMN_RENAME = {
    "PM2.5": "pm25", "PM10": "pm10", "SO2": "so2", "NO2": "no2", "CO": "co", "O3": "o3",
    "TEMP": "temp", "PRES": "pres", "DEWP": "dewp", "RAIN": "rain", "wd": "wd",
    "WSPM": "wspm", "station": "station",
}
RAW_COLUMNS = ["datetime", "station", "pm25", "pm10", "so2", "no2", "co", "o3",
               "temp", "pres", "dewp", "rain", "wd", "wspm"]


def download_zip(url: str, destination: Path, retries: int = 3, timeout: int = 120) -> Path:
    """Download the dataset zip (with retries). Skips the download if the file already exists."""
    if destination.exists() and destination.stat().st_size > 0:
        logger.info("Zip already present, skipping download: %s", destination)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            logger.info("Downloading dataset (attempt %d/%d): %s", attempt, retries, url)
            with requests.get(url, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                tmp = destination.with_suffix(".part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            tmp.replace(destination)
            logger.info("Downloaded %.1f MB", destination.stat().st_size / 1e6)
            return destination
        except requests.RequestException as exc:
            logger.warning("Download failed: %s", exc)
            time.sleep(3 * attempt)
    raise RuntimeError(
        "Could not download the dataset. Download it manually from "
        "https://archive.ics.uci.edu/dataset/501 and re-run with --source-zip <path>"
    )


def _collect_csvs(zf: zipfile.ZipFile, found: dict) -> None:
    """Recursively walk a zip file (and zips inside it) and collect every station CSV."""
    for name in zf.namelist():
        lower = name.lower()
        if "__macosx" in lower or Path(name).name.startswith("._"):   # hidden macOS metadata files
            continue
        if lower.endswith(".zip"):
            with zf.open(name) as inner_bytes:
                with zipfile.ZipFile(io.BytesIO(inner_bytes.read())) as inner:
                    _collect_csvs(inner, found)
        elif lower.endswith(".csv") and "prsa_data_" in Path(name).name.lower():
            with zf.open(name) as f:
                found[Path(name).name] = pd.read_csv(f, na_values=["NA", ""])


def extract_station_frames(zip_path: Path) -> list[pd.DataFrame]:
    found: dict[str, pd.DataFrame] = {}
    with zipfile.ZipFile(zip_path) as zf:
        _collect_csvs(zf, found)
    if not found:
        raise RuntimeError(f"No PRSA_Data_*.csv files found inside {zip_path}")
    logger.info("Found %d station files: %s", len(found), ", ".join(sorted(found)))
    return [found[k] for k in sorted(found)]


def combine_and_standardise(frames: list[pd.DataFrame], start_date: str, end_date: str) -> pd.DataFrame:
    """Combine station tables, build a datetime column, rename columns and filter dates."""
    df = pd.concat(frames, ignore_index=True)
    df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
    df = df.rename(columns=COLUMN_RENAME)
    df = df[RAW_COLUMNS]

    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date) + pd.Timedelta(hours=23)       # include the whole last day
    df = df[(df["datetime"] >= start) & (df["datetime"] <= end)]
    df = df.sort_values(["station", "datetime"]).reset_index(drop=True)
    return df


def run_ingestion(source_zip: str | None = None, end_date: str | None = None) -> Path:
    cfg = load_config()
    dcfg = dict(cfg["data"])
    if end_date:                                     # Airflow passes the date window as a parameter
        dcfg["end_date"] = end_date
    zip_path = project_path(f"{dcfg['download_dir']}/{dcfg['zip_filename']}")

    if source_zip:                                   # user supplied a manually downloaded zip
        src = Path(source_zip).expanduser().resolve()
        if not src.exists():
            raise FileNotFoundError(src)
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        if src != zip_path:
            shutil.copyfile(src, zip_path)
        logger.info("Using local zip: %s", src)
    else:
        download_zip(dcfg["source_url"], zip_path)

    frames = extract_station_frames(zip_path)
    df = combine_and_standardise(frames, dcfg["start_date"], dcfg["end_date"])

    out_path = project_path(f"{dcfg['raw_dir']}/{dcfg['raw_filename']}")
    df.to_csv(out_path, index=False, date_format="%Y-%m-%d %H:%M:%S")

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": dcfg["source_name"],
        "source_url": dcfg["source_url"],
        "license": dcfg["license"],
        "start_date": dcfg["start_date"],
        "end_date": dcfg["end_date"],
        "rows": int(len(df)),
        "stations": sorted(df["station"].unique().tolist()),
        "first_timestamp": str(df["datetime"].min()),
        "last_timestamp": str(df["datetime"].max()),
        "missing_values_per_column": {c: int(v) for c, v in df.isna().sum().items()},
        "output_file": out_path.relative_to(OUTPUT_ROOT).as_posix(),
    }
    summary_path = project_path(f"{cfg['paths']['reports_dir']}/ingestion_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.info("Saved %d rows x %d columns -> %s", len(df), df.shape[1], out_path)
    logger.info("Date range: %s to %s", summary["first_timestamp"], summary["last_timestamp"])
    logger.info("Ingestion summary written to %s", summary_path)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest the Beijing air-quality dataset")
    parser.add_argument("--source-zip", default=None, help="Path to a manually downloaded UCI zip")
    parser.add_argument("--end-date", default=None, help="Override data.end_date from the config (YYYY-MM-DD)")
    args = parser.parse_args()
    try:
        run_ingestion(args.source_zip, args.end_date)
        return 0
    except Exception as exc:                     # non-zero exit code lets Airflow/CI detect failure
        logger.error("INGESTION FAILED: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
