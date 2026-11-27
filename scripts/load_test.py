"""
Traffic simulator for the monitoring demo (dashboards, alerts, drift, feedback).

  python scripts/load_test.py --mode normal   --minutes 3     realistic requests from data/raw
  python scripts/load_test.py --mode errors   --minutes 2     ~40% invalid requests -> HighErrorRate alert
  python scripts/load_test.py --mode drift    --minutes 3     shifted inputs        -> InputDataDrift alert
  python scripts/load_test.py --mode feedback                 send ground truth     -> rolling MAE metric

Env: API_URL (default http://localhost:8000), API_KEY (needed when the API runs with APP_ENV=prod)
"""
import argparse
import os
import random
import sys
import time
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "beijing_air_quality_raw.csv"


def windows(raw: pd.DataFrame, hours: int = 30):
    """Random 30-hour windows (2 stations) taken from the real data."""
    times = raw["datetime"].sort_values().unique()
    stations = raw["station"].unique()
    while True:
        end = times[random.randint(hours + 30, len(times) - 7)]
        st = random.sample(list(stations), 2)
        in_window = (raw["datetime"] > end - pd.Timedelta(hours=hours)) & (raw["datetime"] <= end)
        w = raw[in_window & raw["station"].isin(st)]
        w = pd.concat([g.ffill().bfill() for _, g in w.groupby("station")])
        if len(w) == 2 * hours and not w.isna().any().any():
            yield w


def to_payload(w: pd.DataFrame) -> dict:
    w = w.copy()
    w["datetime"] = w["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
    return {"history": w.to_dict(orient="records")}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["normal", "errors", "drift", "feedback"], default="normal")
    p.add_argument("--minutes", type=float, default=2.0)
    p.add_argument("--rps", type=float, default=2.0, help="requests per second")
    args = p.parse_args()
    url = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
    headers = {"X-API-Key": os.getenv("API_KEY", "")} if os.getenv("API_KEY") else {}
    raw = pd.read_csv(RAW, parse_dates=["datetime"])
    gen = windows(raw)
    stats: dict[int, int] = {}
    sent_forecasts = []
    end = time.time() + args.minutes * 60
    while time.time() < end:
        w = next(gen)
        if args.mode == "errors" and random.random() < 0.4:
            payload = random.choice([{"history": []}, {"history": [{"station": "Dongsi"}]},
                                     {"history": [dict(r, pm25=99999) for r in to_payload(w)["history"]]},
                                     {"stations": ["Lahore"]}])
        elif args.mode == "drift":
            w = w.copy()                     # much more polluted, colder, calmer air than in training
            w[["pm25", "pm10", "no2", "co"]] = (w[["pm25", "pm10", "no2", "co"]] * 3 + 150).clip(upper=990)
            w["temp"] = (w["temp"] - 15).clip(lower=-39)
            w["wspm"] = (w["wspm"] * 0.2).round(1)
            payload = to_payload(w)
        else:
            payload = to_payload(w)
        try:
            r = requests.post(f"{url}/predict", json=payload, headers=headers, timeout=15)
            stats[r.status_code] = stats.get(r.status_code, 0) + 1
            if r.status_code == 200:
                sent_forecasts += r.json()["predictions"]
        except requests.RequestException as exc:
            stats[0] = stats.get(0, 0) + 1
            print("request failed:", exc)
        if args.mode == "feedback" and len(sent_forecasts) >= 200:
            break
        time.sleep(1 / args.rps)

    if args.mode == "feedback":
        truth = raw.set_index(["station", "datetime"])["pm25"]
        ok = 0
        for f in sent_forecasts:
            key = (f["station"], pd.Timestamp(f["forecast_for"]))
            if key in truth.index and pd.notna(truth[key]):
                r = requests.post(f"{url}/feedback", headers=headers, timeout=15,
                                  json={"station": key[0], "forecast_for": f["forecast_for"],
                                        "actual_pm25": float(truth[key])})
                ok += r.status_code == 200
        print(f"feedback sent for {ok} forecasts (ground truth from data/raw)")
    print("HTTP status counts:", dict(sorted(stats.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
