from __future__ import annotations

import numpy as np
import pandas as pd

from forecasting.settings import Settings


def build_weekly_regression_features(settings: Settings, weekly_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = weekly_frame.copy().sort_values("timestamp").reset_index(drop=True)

    iso = df["timestamp"].dt.isocalendar()
    df["week_number"] = iso.week.astype(int)
    df["month_number"] = df["timestamp"].dt.month
    df["quarter_number"] = df["timestamp"].dt.quarter
    df["year_number"] = df["timestamp"].dt.year

    df["sin_week"] = np.sin(2 * np.pi * df["week_number"] / 52)
    df["cos_week"] = np.cos(2 * np.pi * df["week_number"] / 52)
    df["sin_month"] = np.sin(2 * np.pi * df["month_number"] / 12)
    df["cos_month"] = np.cos(2 * np.pi * df["month_number"] / 12)

    feature_catalogue = []

    for lag in settings.data["features"]["load_lags"]:
        c = f"load_lag_{lag}"
        df[c] = df["germany_load_mw"].shift(lag)
        feature_catalogue.append(
            {
                "feature_name": c,
                "source": "weekly_load",
                "lag_or_window": f"lag_{lag}",
                "known_at_forecast_origin": True,
                "description": f"Load lag at {lag} weeks",
            }
        )

    for lag in settings.data["features"]["temperature_lags"]:
        c = f"temp_mean_lag_{lag}"
        df[c] = df["temperature_2m_mean"].shift(lag)
        feature_catalogue.append(
            {
                "feature_name": c,
                "source": "weekly_weather",
                "lag_or_window": f"lag_{lag}",
                "known_at_forecast_origin": True,
                "description": f"Temperature mean lag at {lag} weeks",
            }
        )

    df["load_roll_median_4"] = df["germany_load_mw"].shift(1).rolling(4).median()
    for w in settings.data["features"]["rolling_windows"]["load_mean"]:
        df[f"load_roll_mean_{w}"] = df["germany_load_mw"].shift(1).rolling(w).mean()
    for w in settings.data["features"]["rolling_windows"]["load_std"]:
        df[f"load_roll_std_{w}"] = df["germany_load_mw"].shift(1).rolling(w).std()
    df["load_roll_min_13"] = df["germany_load_mw"].shift(1).rolling(13).min()
    df["load_roll_max_13"] = df["germany_load_mw"].shift(1).rolling(13).max()

    for w in settings.data["features"]["rolling_windows"]["temp_mean"]:
        df[f"temp_roll_mean_{w}"] = df["temperature_2m_mean"].shift(1).rolling(w).mean()

    df["interaction_load52_holiday_week"] = df["load_lag_52"] * df["holiday_week"]
    df["interaction_temp_holiday_week"] = df["temperature_2m_mean"] * df["holiday_week"]
    df["interaction_hdd_sin_week"] = df["heating_degree_proxy"] * df["sin_week"]

    interactions = [
        "interaction_load52_holiday_week",
        "interaction_temp_holiday_week",
        "interaction_hdd_sin_week",
    ]
    for c in interactions:
        feature_catalogue.append(
            {
                "feature_name": c,
                "source": "interaction",
                "lag_or_window": "derived",
                "known_at_forecast_origin": True,
                "description": "Interaction feature for calendar and weather/load effects",
            }
        )

    static_cols = [
        "week_number",
        "month_number",
        "quarter_number",
        "year_number",
        "sin_week",
        "cos_week",
        "sin_month",
        "cos_month",
        "holiday_days",
        "holiday_week",
        "christmas_new_year_week",
        "temperature_2m_mean",
        "temperature_2m_min",
        "temperature_2m_max",
        "temperature_range",
        "heating_degree_proxy",
        "cooling_degree_proxy",
    ]
    for c in static_cols:
        feature_catalogue.append(
            {
                "feature_name": c,
                "source": "calendar/weather",
                "lag_or_window": "none",
                "known_at_forecast_origin": True,
                "description": "Calendar or contemporaneous weather feature",
            }
        )

    feat_df = pd.DataFrame(feature_catalogue).drop_duplicates(subset=["feature_name"])

    df.to_csv(settings.paths.curated_dir / "weekly_regression_features.csv", index=False)
    feat_df.to_csv(settings.paths.results_dir / "regression_feature_catalogue.csv", index=False)
    return df, feat_df
