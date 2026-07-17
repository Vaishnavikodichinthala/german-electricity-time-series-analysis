from pathlib import Path

import numpy as np
import pandas as pd

from forecasting.diagnostics import temporal_split
from forecasting.settings import load_settings


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def test_chronological_split_ordering():
    settings = load_settings(project_root())
    weekly = pd.read_csv(settings.paths.curated_dir / "weekly_germany_load.csv", parse_dates=["timestamp"])
    train, test = temporal_split(weekly, settings.data["time"]["test_years"])
    assert train["timestamp"].max() < test["timestamp"].min()


def test_lag_feature_correctness():
    settings = load_settings(project_root())
    feat = pd.read_csv(settings.paths.curated_dir / "weekly_regression_features.csv", parse_dates=["timestamp"])
    sample_idx = feat["load_lag_1"].first_valid_index() + 3
    assert np.isclose(feat.loc[sample_idx, "load_lag_1"], feat.loc[sample_idx - 1, "germany_load_mw"], equal_nan=False)


def test_shifted_rolling_feature_uses_past_only():
    settings = load_settings(project_root())
    feat = pd.read_csv(settings.paths.curated_dir / "weekly_regression_features.csv", parse_dates=["timestamp"])
    i = feat["load_roll_mean_8"].first_valid_index() + 2
    expected = feat.loc[i - 8 : i - 1, "germany_load_mw"].mean()
    assert np.isclose(feat.loc[i, "load_roll_mean_8"], expected)
