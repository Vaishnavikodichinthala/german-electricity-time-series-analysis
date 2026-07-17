from __future__ import annotations

import time

import numpy as np
import pandas as pd

from forecasting.charts import create_baseline_panel
from forecasting.scoring import score_row
from forecasting.settings import Settings


def overall_mean_forecast(train: pd.Series, horizon: int) -> np.ndarray:
    return np.repeat(train.mean(), horizon)


def last_observation_forecast(train: pd.Series, horizon: int) -> np.ndarray:
    return np.repeat(train.iloc[-1], horizon)


def seasonal_persistence_forecast(train: pd.Series, horizon: int, lag: int = 52) -> np.ndarray:
    values = []
    for i in range(horizon):
        idx = len(train) - lag + i
        if idx < len(train):
            values.append(train.iloc[idx])
        else:
            values.append(values[-lag])
    return np.asarray(values)


def linear_drift_forecast(train: pd.Series, horizon: int) -> np.ndarray:
    drift = (train.iloc[-1] - train.iloc[0]) / max((len(train) - 1), 1)
    return np.array([train.iloc[-1] + drift * (h + 1) for h in range(horizon)])


def run_baselines(settings: Settings, weekly: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    test_years = settings.data["time"]["test_years"]
    max_ts = weekly["timestamp"].max()
    split = max_ts - pd.DateOffset(years=test_years)
    train = weekly[weekly["timestamp"] <= split].copy()
    test = weekly[weekly["timestamp"] > split].copy()
    y_train = train["germany_load_mw"].reset_index(drop=True)
    y_test = test["germany_load_mw"].reset_index(drop=True)

    preds = []
    scores = []

    model_specs = [
        ("Overall Mean", overall_mean_forecast, "static mean benchmark"),
        ("Last Observation", last_observation_forecast, "naive last-value benchmark"),
        ("Seasonal Persistence", lambda t, h: seasonal_persistence_forecast(t, h, 52), "principal seasonal benchmark"),
        ("Linear Drift", linear_drift_forecast, "naive trend continuation benchmark"),
    ]

    for name, fn, design in model_specs:
        t0 = time.perf_counter()
        yhat = fn(y_train, len(y_test))
        runtime = time.perf_counter() - t0
        pred_df = pd.DataFrame(
            {
                "timestamp": test["timestamp"].values,
                "actual": y_test.values,
                "forecast": yhat,
                "model": name,
            }
        )
        preds.append(pred_df)
        scores.append(
            score_row(
                model=name,
                actual=test["germany_load_mw"],
                forecast=pd.Series(yhat, index=test.index),
                training_series=train["germany_load_mw"],
                seasonal_period=settings.data["time"]["seasonal_period"],
                forecast_design=design,
                runtime_seconds=runtime,
            )
        )

    pred_all = pd.concat(preds, ignore_index=True)
    score_df = pd.DataFrame(scores)

    pred_all.to_csv(settings.paths.results_dir / "baseline_predictions.csv", index=False)
    score_df.to_csv(settings.paths.results_dir / "baseline_scores.csv", index=False)
    create_baseline_panel(pred_all, settings.paths.charts_dir, settings.data["plot"]["dpi"])
    return pred_all, score_df
