from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import jarque_bera
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import adfuller, kpss

from forecasting.settings import Settings


def temporal_split(weekly: pd.DataFrame, test_years: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    max_ts = weekly["timestamp"].max()
    split_ts = max_ts - pd.DateOffset(years=test_years)
    train = weekly[weekly["timestamp"] <= split_ts].copy()
    test = weekly[weekly["timestamp"] > split_ts].copy()
    return train, test


def hourly_temporal_split(hourly: pd.DataFrame, test_years: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    max_ts = hourly["timestamp"].max()
    split_ts = max_ts - pd.DateOffset(years=test_years)
    return hourly[hourly["timestamp"] <= split_ts].copy(), hourly[hourly["timestamp"] > split_ts].copy()


def save_temporal_split_summary(settings: Settings, weekly: pd.DataFrame, hourly: pd.DataFrame) -> pd.DataFrame:
    w_train, w_test = temporal_split(weekly, settings.data["time"]["test_years"])
    h_train, h_test = hourly_temporal_split(hourly, settings.data["time"]["test_years"])
    summary = pd.DataFrame(
        [
            {
                "frequency": "weekly",
                "train_start": w_train["timestamp"].min(),
                "train_end": w_train["timestamp"].max(),
                "test_start": w_test["timestamp"].min(),
                "test_end": w_test["timestamp"].max(),
                "train_rows": len(w_train),
                "test_rows": len(w_test),
            },
            {
                "frequency": "hourly",
                "train_start": h_train["timestamp"].min(),
                "train_end": h_train["timestamp"].max(),
                "test_start": h_test["timestamp"].min(),
                "test_end": h_test["timestamp"].max(),
                "train_rows": len(h_train),
                "test_rows": len(h_test),
            },
        ]
    )
    summary.to_csv(settings.paths.results_dir / "temporal_split_summary.csv", index=False)
    return summary


def stationarity_table(settings: Settings, weekly_series: pd.Series) -> pd.DataFrame:
    y = weekly_series.dropna()
    transforms = {
        "original": y,
        "first_difference": y.diff(1).dropna(),
        "seasonal_difference_52": y.diff(52).dropna(),
        "first_plus_seasonal": y.diff(1).diff(52).dropna(),
    }

    rows = []
    for name, s in transforms.items():
        adf = adfuller(s, autolag="AIC")
        kps = kpss(s, regression="c", nlags="auto")
        rows.append(
            {
                "transformation": name,
                "adf_statistic": adf[0],
                "adf_p_value": adf[1],
                "adf_lags": adf[2],
                "adf_observations": adf[3],
                "adf_critical_1_percent": adf[4]["1%"],
                "adf_critical_5_percent": adf[4]["5%"],
                "adf_critical_10_percent": adf[4]["10%"],
                "kpss_statistic": kps[0],
                "kpss_p_value": kps[1],
                "adf_stationary_5_percent": bool(adf[1] < 0.05),
                "kpss_stationary_5_percent": bool(kps[1] > 0.05),
            }
        )

    out = pd.DataFrame(rows)
    out.to_csv(settings.paths.results_dir / "stationarity_summary.csv", index=False)
    return out


def residual_diagnostics(residuals: pd.Series) -> pd.DataFrame:
    r = residuals.dropna().copy()
    rows = [
        {"metric": "residual_mean", "value": float(r.mean())},
        {"metric": "residual_std", "value": float(r.std(ddof=1))},
        {"metric": "residual_skew", "value": float(r.skew())},
        {"metric": "residual_kurtosis", "value": float(r.kurtosis())},
    ]
    for lag in [12, 26, 52]:
        if len(r) > lag + 1:
            lb = acorr_ljungbox(r, lags=[lag], return_df=True)
            rows.append({"metric": f"ljung_box_pvalue_lag_{lag}", "value": float(lb["lb_pvalue"].iloc[0])})
    jb = jarque_bera(r)
    rows.append({"metric": "jarque_bera_stat", "value": float(jb.statistic)})
    rows.append({"metric": "jarque_bera_pvalue", "value": float(jb.pvalue)})
    return pd.DataFrame(rows)
