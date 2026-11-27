"""Create example request bodies in docs/examples/ from data/raw (for curl / Postman demos)."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
raw = pd.read_csv(ROOT / "data" / "raw" / "beijing_air_quality_raw.csv", parse_dates=["datetime"])
end = raw["datetime"].max()
w = raw[(raw["datetime"] > end - pd.Timedelta(hours=30)) & raw["station"].isin(["Dongsi", "Tiantan"])]
w = pd.concat([g.ffill().bfill() for _, g in w.groupby("station")])
w["datetime"] = w["datetime"].dt.strftime("%Y-%m-%d %H:%M:%S")
out = ROOT / "docs" / "examples"
out.mkdir(parents=True, exist_ok=True)
rows = w.to_dict(orient="records")
(out / "predict_request.json").write_text(json.dumps({"history": rows}, indent=1))
(out / "bentoml_request.json").write_text(json.dumps({"history": rows}, indent=1))
bad = [dict(r) for r in rows]
bad[0]["pm25"] = 99999
(out / "predict_request_invalid.json").write_text(json.dumps({"history": bad}, indent=1))
(out / "predict_request_feature_store.json").write_text(json.dumps({"stations": ["Dongsi", "Tiantan"]}, indent=1))
print("Example requests written to", out)
