from pathlib import Path

import pandas as pd

from forecasting.io_pipeline import (
    detect_german_load_column,
    detect_open_meteo_header_row,
)
from forecasting.settings import load_settings


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def test_detect_german_load_column():
    columns = ["utc_timestamp", "DE_load_actual_entsoe_transparency", "other"]
    assert detect_german_load_column(columns) == "DE_load_actual_entsoe_transparency"


def test_detect_open_meteo_real_header():
    settings = load_settings(project_root())
    row = detect_open_meteo_header_row(settings.paths.source_weather_csv)
    assert row == 3


def test_no_duplicate_curated_timestamps_after_prepare():
    root = project_root()
    settings = load_settings(root)
    hourly = pd.read_csv(settings.paths.curated_dir / "hourly_germany_load.csv", parse_dates=["timestamp"])
    assert hourly["timestamp"].duplicated().sum() == 0


def test_weekly_aggregation_correctness():
    settings = load_settings(project_root())
    hourly = pd.read_csv(settings.paths.curated_dir / "hourly_germany_load.csv", parse_dates=["timestamp"])
    weekly = pd.read_csv(settings.paths.curated_dir / "weekly_germany_load.csv", parse_dates=["timestamp"])

    calc = (
        hourly.set_index("timestamp")["germany_load_mw"]
        .resample("W-SUN")
        .mean()
        .reset_index()
    )
    merged = weekly.merge(calc, on="timestamp", suffixes=("_file", "_calc"))
    diff = (merged["germany_load_mw_file"] - merged["germany_load_mw_calc"]).abs().max()
    assert diff < 1e-9
