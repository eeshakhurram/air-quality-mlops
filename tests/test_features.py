"""UNIT TESTS for preprocessing / feature engineering."""
import numpy as np
import pandas as pd

from src.features import preprocessing as pp


def test_feature_list_is_stable(cfg, features_df):
    cols = pp.get_feature_columns(cfg)
    assert len(cols) == 43 and len(set(cols)) == 43
    assert all(c in features_df.columns for c in cols)


def test_no_missing_values_after_feature_building(cfg, features_df):
    assert not features_df[pp.get_feature_columns(cfg) + [pp.target_column_name(cfg)]].isna().any().any()


def test_wind_encoding():
    df = pd.DataFrame({"wd": ["N", "E", "S", "W"], "wspm": [1.0, 1.0, 1.0, 1.0]})
    out = pp.add_wind_features(df)
    assert np.allclose(out["wd_sin"], [0, 1, 0, -1], atol=1e-9)
    assert np.allclose(out["wd_cos"], [1, 0, -1, 0], atol=1e-9)


def test_short_gaps_filled_long_gaps_kept(cfg, raw_df):
    one = raw_df[raw_df["station"] == cfg["stations"][0]].copy().reset_index(drop=True)
    one.loc[10:12, "pm25"] = np.nan          # 3-hour gap  -> filled
    one.loc[100:130, "pm25"] = np.nan        # 31-hour gap -> stays missing
    clean = pp.clean_data(one, cfg)
    assert clean.loc[10:12, "pm25"].notna().all()
    assert clean.loc[100:130, "pm25"].isna().sum() > 0


def test_lags_do_not_leak_across_stations(cfg, raw_df):
    df = pp.add_lag_and_rolling_features(pp.clean_data(raw_df, cfg), cfg)
    first_rows = df.groupby("station").head(1)
    assert first_rows["pm25_lag_1h"].isna().all()       # first hour of each station has no history


def test_target_is_future_value(cfg, raw_df):
    df = pp.add_target(pp.clean_data(raw_df, cfg), cfg)
    h = cfg["features"]["forecast_horizon_hours"]
    st = df[df["station"] == cfg["stations"][0]].reset_index(drop=True)
    assert st.loc[0, pp.target_column_name(cfg)] == st.loc[h, "pm25"]


def test_chronological_split_without_overlap(cfg, features_df):
    train, val, test = pp.split_by_time(features_df, cfg)
    gap = pd.Timedelta(hours=cfg["features"]["forecast_horizon_hours"])
    assert train["datetime"].max() + gap < val["datetime"].min()
    assert val["datetime"].max() + gap < test["datetime"].min()
    total = len(train) + len(val) + len(test)
    assert abs(len(train) / total - cfg["features"]["split"]["train_fraction"]) < 0.05


def test_inference_features_one_row_per_station(cfg, raw_df):
    history = raw_df[raw_df["datetime"] >= raw_df["datetime"].max() - pd.Timedelta(hours=47)]
    feats = pp.build_inference_features(history, cfg)
    assert len(feats) == 12
    assert (feats["datetime"] == raw_df["datetime"].max()).all()


def test_training_and_serving_features_match(cfg, raw_df, features_df):
    """Training/serving skew test: the same timestamp must give identical features both ways."""
    end = raw_df["datetime"].max() - pd.Timedelta(hours=10)
    history = raw_df[(raw_df["datetime"] <= end) & (raw_df["datetime"] > end - pd.Timedelta(hours=48))]
    serving = pp.build_inference_features(history, cfg).set_index("station")
    training = features_df[features_df["datetime"] == end].set_index("station")
    cols = pp.get_feature_columns(cfg)
    np.testing.assert_allclose(serving.loc[training.index, cols].values, training[cols].values, rtol=1e-5)
