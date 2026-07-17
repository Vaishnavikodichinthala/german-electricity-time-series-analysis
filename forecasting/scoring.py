from __future__ import annotations

import numpy as np
import pandas as pd


def rmse(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.sqrt(np.mean((actual - forecast) ** 2)))


def mae(actual: np.ndarray, forecast: np.ndarray) -> float:
    return float(np.mean(np.abs(actual - forecast)))


def mape(actual: np.ndarray, forecast: np.ndarray) -> float:
    actual_safe = np.where(actual == 0, np.nan, actual)
    return float(np.nanmean(np.abs((actual - forecast) / actual_safe)) * 100)


def smape(actual: np.ndarray, forecast: np.ndarray) -> float:
    denom = np.abs(actual) + np.abs(forecast)
    denom = np.where(denom == 0, np.nan, denom)
    return float(np.nanmean(200 * np.abs(actual - forecast) / denom))


def mase(
    actual: np.ndarray,
    forecast: np.ndarray,
    training_series: pd.Series,
    seasonal_period: int,
) -> float:
    naive_diff = training_series.diff(seasonal_period).dropna().abs()
    denom = float(naive_diff.mean()) if len(naive_diff) else np.nan
    if denom == 0 or np.isnan(denom):
        return float("nan")
    return float(np.mean(np.abs(actual - forecast)) / denom)


def score_row(
    model: str,
    actual: pd.Series,
    forecast: pd.Series,
    training_series: pd.Series,
    seasonal_period: int,
    forecast_design: str,
    runtime_seconds: float,
) -> dict[str, float | str]:
    a = actual.to_numpy(dtype=float)
    f = forecast.to_numpy(dtype=float)
    return {
        "model": model,
        "RMSE": rmse(a, f),
        "MAE": mae(a, f),
        "MAPE": mape(a, f),
        "sMAPE": smape(a, f),
        "MASE": mase(a, f, training_series, seasonal_period),
        "forecast_design": forecast_design,
        "runtime_seconds": float(runtime_seconds),
    }


def interval_coverage(actual: pd.Series, lower: pd.Series, upper: pd.Series) -> float:
    mask = (actual >= lower) & (actual <= upper)
    return float(mask.mean() * 100)
