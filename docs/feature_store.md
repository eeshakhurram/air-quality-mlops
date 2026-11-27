# Feature store (Feast)

| Item | Value |
|---|---|
| Repository | `feature_store/feature_repo/` (`feature_store.yaml`, `entities.py`, `features.py`, `feature_views.py`) |
| Entity (key) | `station` (string, 12 Beijing stations) |
| Event timestamp | `event_timestamp` (hour the features describe, UTC); `created` = write time |
| Feature view | `pm25_station_features`: 43 Float32 features + `event_epoch`, TTL 2 h, online enabled |
| Source | Parquet exported from DVC-versioned `data/processed` by `feature_store/materialize.py` |
| Offline store | local Parquet files (point-in-time joins) - production: S3 Parquet + Athena/Spark, Redshift or BigQuery |
| Online store | SQLite file - production: Redis or DynamoDB (millisecond lookups) |
| Owner | Student 1 (data/ML); serving use: Student 3 |
| Freshness expectation | features recomputed hourly; online values older than 2 h are stale (`freshness_report`) |
| Version recorded in MLflow | tag `feast_repo_hash` (hash of the feature definitions) + `data_sha256_*`, `dvc_raw_md5` |

## Features
| Group | Features | Transformation (src/features/preprocessing.py) |
|---|---|---|
| Current readings | pm25, pm10, so2, no2, co, o3, temp, pres, dewp, rain, wspm | gaps <= 6 h interpolated |
| Wind | wd_sin, wd_cos, wind_u, wind_v | compass direction -> angle -> sin/cos, x speed |
| Calendar | hour, day_of_week, month, is_weekend, hour/month sin/cos | from timestamp |
| Station | station_id | fixed code from the config order |
| PM2.5 history | lags 1/2/3/6/12/24 h, rolling mean+std 3/6/12/24 h, diff 1/24 h | per station, past values only |
| Other history | pm10_lag_1h, co_lag_1h, no2_lag_1h | per station |

## Commands
```powershell
python -m feature_store.materialize --check     # export -> apply -> materialize -> online query -> skew + freshness checks
cd feature_store/feature_repo; feast feature-views list; cd ../..
$env:AQ_FEATURE_SOURCE="feast"; python -m src.models.train --models xgboost; Remove-Item Env:AQ_FEATURE_SOURCE
```
Training from Feast uses a random sample (default 3000 rows): the local FILE offline store joins every entity row
with every feature row of its station, which does not scale to the full dataset on a laptop. Such runs are tagged
`feature_source=feast`, `candidate=false` (never deployed). The main pipeline trains from the identical DVC Parquet
files; `tests/test_feature_store.py` proves both paths give identical features (no training/serving skew).
