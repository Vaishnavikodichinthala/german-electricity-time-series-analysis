from pathlib import Path

import numpy as np
import pandas as pd

from forecasting.sarimax_weather import scale_exog_train_test
from forecasting.settings import load_settings


def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def test_forecast_date_alignment_and_interval_ordering():
    settings = load_settings(project_root())
    sarima = pd.read_csv(settings.paths.results_dir / "sarima_predictions.csv", parse_dates=["timestamp"])
    assert sarima["timestamp"].is_monotonic_increasing
    assert (sarima["lower_80"] <= sarima["upper_80"]).all()
    assert (sarima["lower_95"] <= sarima["upper_95"]).all()


def test_sarima_stage1_has_full_147_attempts_recorded():
    settings = load_settings(project_root())
    stage1 = pd.read_csv(settings.paths.results_dir / "sarima_stage1_grid.csv")
    assert len(stage1) == 147


def test_recursive_regression_does_not_use_future_actual_load():
    settings = load_settings(project_root())
    pred = pd.read_csv(settings.paths.results_dir / "regression_predictions.csv")
    assert (pred["uses_future_actual_load"] == False).all()


def test_training_only_scaler_fitting_behavior():
    train = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
    test = pd.DataFrame({"x": [100.0, 101.0]})
    x_train_s, x_test_s, scaler = scale_exog_train_test(train, test, ["x"])
    assert np.isclose(x_train_s["x"].mean(), 0.0)
    assert x_test_s["x"].mean() > 10
    assert np.isclose(float(scaler.mean_[0]), 1.5)
