"""DATA TESTS: schema, missing values, data types, invalid records, ingestion parsing."""
import pandas as pd

from src.data.ingestion import combine_and_standardise, extract_station_frames
from src.data.validation import validate
from tests.conftest import make_raw, make_uci_style_zip


def _check(report, name):
    return next(c for c in report["checks"] if c["check"] == name)


def test_valid_data_passes(raw_df, cfg):
    report = validate(raw_df, cfg)
    assert report["overall_passed"], report


def test_out_of_range_value_fails(raw_df, cfg):
    bad = raw_df.copy()
    bad.loc[5, "pm25"] = 5000           # physically impossible
    report = validate(bad, cfg)
    assert not report["overall_passed"]
    assert not _check(report, "schema_types_ranges_categories")["passed"]


def test_unknown_station_and_wind_direction_fail(raw_df, cfg):
    bad = raw_df.copy()
    bad.loc[0, "station"] = "Lahore"
    bad.loc[1, "wd"] = "XYZ"
    report = validate(bad, cfg)
    details = _check(report, "schema_types_ranges_categories")["details"]
    failed_columns = {d["column"] for d in details}
    assert {"station", "wd"} <= failed_columns


def test_too_many_missing_values_fail(raw_df, cfg):
    bad = raw_df.copy()
    bad.loc[bad.sample(frac=0.5, random_state=1).index, "co"] = None
    report = validate(bad, cfg)
    assert "co" in _check(report, "missing_value_fraction")["details"]["columns_over_limit"]


def test_duplicates_detected(raw_df, cfg):
    bad = pd.concat([raw_df, raw_df.head(3)], ignore_index=True)
    assert _check(validate(bad, cfg), "no_duplicate_station_timestamps")["details"]["duplicate_rows"] == 3


def test_missing_station_fails(cfg):
    report = validate(make_raw(days=60, stations=cfg["stations"][:11]), cfg)
    assert _check(report, "row_count_and_station_coverage")["details"]["missing_stations"] == [cfg["stations"][11]]


def test_ingestion_parses_nested_uci_zip(tmp_path, raw_df):
    zip_path = tmp_path / "uci.zip"
    zip_path.write_bytes(make_uci_style_zip(raw_df))
    frames = extract_station_frames(zip_path)
    assert len(frames) == 12                                  # macOS junk file ignored
    df = combine_and_standardise(frames, "2015-01-01", "2015-01-31")
    assert list(df.columns[:3]) == ["datetime", "station", "pm25"]
    assert df["datetime"].max() == pd.Timestamp("2015-01-31 23:00")
    assert len(df) == 12 * 31 * 24
