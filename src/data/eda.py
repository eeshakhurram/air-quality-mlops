"""
Exploratory data analysis: creates figures + a JSON profile used to justify the dataset
and preprocessing decisions in the report.

Run:  python -m src.data.eda
"""
import json
import sys

import matplotlib

matplotlib.use("Agg")                  # draw to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd

from src.utils.config import load_config, project_dir, project_path
from src.utils.logger import get_logger

logger = get_logger("eda")


def run_eda() -> None:
    cfg = load_config()
    path = project_path(f"{cfg['data']['raw_dir']}/{cfg['data']['raw_filename']}")
    df = pd.read_csv(path, parse_dates=["datetime"])
    fig_dir = project_dir(cfg["paths"]["figures_dir"])
    threshold = cfg["alerts"]["pm25_threshold"]

    # 1. Missing values per column
    miss = df.isna().mean().sort_values(ascending=False) * 100
    ax = miss.plot(kind="bar", figsize=(10, 4), color="#4C72B0")
    ax.set_ylabel("% missing")
    ax.set_title("Missing values per column (raw data)")
    plt.tight_layout()
    plt.savefig(fig_dir / "eda_missing_values.png", dpi=120)
    plt.close()

    # 2. Monthly mean PM2.5 across all stations
    monthly = df.set_index("datetime")["pm25"].resample("MS").mean()
    ax = monthly.plot(figsize=(10, 4), marker="o")
    ax.axhline(threshold, color="red", linestyle="--", label=f"alert threshold {threshold:g}")
    ax.set_ylabel("PM2.5 (ug/m3)")
    ax.set_title("Monthly mean PM2.5 (all stations)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(fig_dir / "eda_pm25_monthly.png", dpi=120)
    plt.close()

    # 3. Average daily cycle
    hourly = df.groupby(df["datetime"].dt.hour)["pm25"].mean()
    ax = hourly.plot(kind="bar", figsize=(10, 4), color="#55A868")
    ax.set_xlabel("hour of day")
    ax.set_ylabel("PM2.5 (ug/m3)")
    ax.set_title("Average PM2.5 by hour")
    plt.tight_layout()
    plt.savefig(fig_dir / "eda_pm25_by_hour.png", dpi=120)
    plt.close()

    # 4. Station comparison
    by_station = df.groupby("station")["pm25"].mean().sort_values()
    ax = by_station.plot(kind="barh", figsize=(8, 5), color="#C44E52")
    ax.set_xlabel("mean PM2.5 (ug/m3)")
    ax.set_title("Mean PM2.5 by station")
    plt.tight_layout()
    plt.savefig(fig_dir / "eda_pm25_by_station.png", dpi=120)
    plt.close()

    profile = {
        "rows": int(len(df)),
        "stations": int(df["station"].nunique()),
        "date_range": [str(df["datetime"].min()), str(df["datetime"].max())],
        "pm25_describe": {k: round(float(v), 2) for k, v in df["pm25"].describe().items()},
        "share_of_hours_above_threshold": round(float((df["pm25"] >= threshold).mean()), 4),
        "missing_percent": {k: round(float(v), 3) for k, v in miss.items()},
        "numeric_correlation_with_pm25": {
            k: round(float(v), 3) for k, v in
            df.select_dtypes("number").corr()["pm25"].drop("pm25").sort_values().items()},
    }
    out = project_path(f"{cfg['paths']['reports_dir']}/data_profile.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
    logger.info("EDA figures saved in %s", fig_dir)
    logger.info("Hours with PM2.5 >= %g: %.1f%%", threshold, 100 * profile["share_of_hours_above_threshold"])
    logger.info("Profile written to %s", out)


def main() -> int:
    try:
        run_eda()
        return 0
    except Exception as exc:
        logger.error("EDA FAILED: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
