from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.graphics.gofplots import qqplot
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import STL


def _save(fig: plt.Figure, path: Path, dpi: int) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def create_exploration_charts(weekly: pd.DataFrame, daily: pd.DataFrame, hourly: pd.DataFrame, output_dir: Path, dpi: int) -> None:
    w = weekly.copy().set_index("timestamp")
    d = daily.copy().set_index("timestamp")
    h = hourly.copy().set_index("timestamp")

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=False)
    h["germany_load_mw"].plot(ax=axes[0], color="#005f73", lw=0.7, title="Hourly Germany Electricity Demand (MW)")
    d["germany_load_mw"].plot(ax=axes[1], color="#0a9396", lw=1.0, title="Daily Mean Germany Electricity Demand (MW)")
    w["germany_load_mw"].plot(ax=axes[2], color="#ee9b00", lw=1.4, title="Weekly Mean Germany Electricity Demand (MW)")
    for ax in axes:
        ax.set_ylabel("MW")
        ax.grid(alpha=0.2)
    _save(fig, output_dir / "load_overview_three_scales.png", dpi)

    hp = hourly.copy()
    hp["hour"] = hp["timestamp"].dt.hour
    hp["dow"] = hp["timestamp"].dt.day_name()
    hour_prof = hp.groupby("hour")["germany_load_mw"].mean()
    dow_prof = hp.groupby("dow")["germany_load_mw"].mean().reindex(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    month_prof = hp.groupby(hp["timestamp"].dt.month)["germany_load_mw"].mean()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    hour_prof.plot(kind="bar", ax=axes[0], color="#94d2bd", title="Hour-of-Day Profile")
    dow_prof.plot(kind="bar", ax=axes[1], color="#e9d8a6", title="Day-of-Week Profile")
    month_prof.plot(kind="bar", ax=axes[2], color="#bb3e03", title="Month Profile")
    for ax in axes:
        ax.set_ylabel("Mean MW")
    _save(fig, output_dir / "hourly_calendar_profiles.png", dpi)

    ww = weekly.copy()
    ww["week_of_year"] = ww["timestamp"].dt.isocalendar().week.astype(int)
    fig, ax = plt.subplots(figsize=(13, 5))
    ww.boxplot(column="germany_load_mw", by="week_of_year", ax=ax, grid=False)
    ax.set_title("Weekly Demand Distribution by Week-of-Year")
    ax.set_xlabel("Week of Year")
    ax.set_ylabel("MW")
    fig.suptitle("")
    _save(fig, output_dir / "weekly_seasonal_boxplot.png", dpi)


def create_weather_relationship_chart(weekly_frame: pd.DataFrame, output_dir: Path, dpi: int) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    axes[0].scatter(weekly_frame["temperature_2m_mean"], weekly_frame["germany_load_mw"], s=12, alpha=0.7, color="#005f73")
    axes[0].set_title("Load vs Mean Temperature")
    axes[0].set_xlabel("Temperature (degC)")
    axes[0].set_ylabel("Weekly Mean Load (MW)")

    axes[1].scatter(weekly_frame["heating_degree_proxy"], weekly_frame["germany_load_mw"], s=12, alpha=0.7, color="#ca6702")
    axes[1].set_title("Load vs Heating Degree Proxy")
    axes[1].set_xlabel("Heating Degree Proxy")

    axes[2].scatter(weekly_frame["cooling_degree_proxy"], weekly_frame["germany_load_mw"], s=12, alpha=0.7, color="#ae2012")
    axes[2].set_title("Load vs Cooling Degree Proxy")
    axes[2].set_xlabel("Cooling Degree Proxy")
    _save(fig, output_dir / "weather_load_relationships.png", dpi)


def create_stl_and_rolling_charts(weekly: pd.DataFrame, output_dir: Path, dpi: int) -> None:
    w = weekly.set_index("timestamp")["germany_load_mw"].dropna()
    stl = STL(w, period=52, robust=True).fit()

    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    axes[0].plot(stl.observed, color="#005f73")
    axes[0].set_title("Observed")
    axes[1].plot(stl.trend, color="#0a9396")
    axes[1].set_title("Trend")
    axes[2].plot(stl.seasonal, color="#ee9b00")
    axes[2].set_title("Seasonal")
    axes[3].plot(stl.resid, color="#ae2012")
    axes[3].set_title("Remainder")
    for ax in axes:
        ax.grid(alpha=0.2)
    _save(fig, output_dir / "weekly_stl_components.png", dpi)

    roll = pd.DataFrame(index=w.index)
    roll["series"] = w
    roll["mean_13"] = w.rolling(13).mean()
    roll["mean_52"] = w.rolling(52).mean()
    roll["std_13"] = w.rolling(13).std()
    roll["std_52"] = w.rolling(52).std()

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    axes[0].plot(roll.index, roll["series"], label="Weekly Load", color="#005f73", alpha=0.6)
    axes[0].plot(roll.index, roll["mean_13"], label="13-week Mean", color="#ca6702")
    axes[0].plot(roll.index, roll["mean_52"], label="52-week Mean", color="#ee9b00")
    axes[0].legend()
    axes[0].set_ylabel("MW")
    axes[0].set_title("Rolling Means")

    axes[1].plot(roll.index, roll["std_13"], label="13-week Std", color="#94d2bd")
    axes[1].plot(roll.index, roll["std_52"], label="52-week Std", color="#bb3e03")
    axes[1].legend()
    axes[1].set_ylabel("MW")
    axes[1].set_title("Rolling Standard Deviation")
    _save(fig, output_dir / "weekly_rolling_variability.png", dpi)


def create_acf_pacf_charts(weekly: pd.DataFrame, output_dir: Path, dpi: int) -> None:
    y = weekly.set_index("timestamp")["germany_load_mw"].dropna()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(y, ax=axes[0], lags=104)
    plot_pacf(y, ax=axes[1], lags=52, method="ywm")
    axes[0].set_title("ACF: Original Weekly Series")
    axes[1].set_title("PACF: Original Weekly Series")
    _save(fig, output_dir / "original_series_acf_pacf.png", dpi)

    yd = y.diff().dropna()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(yd, ax=axes[0], lags=104)
    plot_pacf(yd, ax=axes[1], lags=52, method="ywm")
    axes[0].set_title("ACF: First-Differenced Weekly Series")
    axes[1].set_title("PACF: First-Differenced Weekly Series")
    _save(fig, output_dir / "differenced_series_acf_pacf.png", dpi)


def create_baseline_panel(df: pd.DataFrame, output_dir: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df["timestamp"], df["actual"], label="Actual", color="black", lw=1.2)
    for model, g in df.groupby("model"):
        ax.plot(g["timestamp"], g["forecast"], lw=1.0, label=model)
    ax.set_title("Weekly Benchmark Forecasts")
    ax.set_ylabel("MW")
    ax.legend(ncol=2)
    ax.grid(alpha=0.2)
    _save(fig, output_dir / "baseline_forecast_panel.png", dpi)


def create_interval_width_chart(pred: pd.DataFrame, out: Path, name: str, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(12, 4))
    width80 = pred["upper_80"] - pred["lower_80"]
    width95 = pred["upper_95"] - pred["lower_95"]
    ax.plot(pred["timestamp"], width80, label="80% Interval Width", color="#0a9396")
    ax.plot(pred["timestamp"], width95, label="95% Interval Width", color="#bb3e03")
    ax.set_title(f"{name} Forecast Interval Widths")
    ax.set_ylabel("MW")
    ax.legend()
    ax.grid(alpha=0.2)
    _save(fig, out / f"{name.lower()}_interval_widths.png", dpi)


def create_forecast_chart(pred: pd.DataFrame, out: Path, name: str, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(pred["timestamp"], pred["actual"], color="black", label="Actual", lw=1.2)
    ax.plot(pred["timestamp"], pred["forecast"], color="#005f73", label=f"{name} Forecast", lw=1.2)
    ax.fill_between(pred["timestamp"], pred["lower_95"], pred["upper_95"], color="#94d2bd", alpha=0.3, label="95% Interval")
    ax.set_title(f"{name} Weekly Forecast vs Actual")
    ax.set_ylabel("MW")
    ax.legend()
    ax.grid(alpha=0.2)
    _save(fig, out / f"{name.lower()}_test_forecast.png", dpi)


def create_residual_diagnostic_chart(residuals: pd.Series, out: Path, name: str, dpi: int) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    axes[0, 0].plot(residuals.index, residuals.values, color="#005f73")
    axes[0, 0].axhline(0, color="black", lw=0.8)
    axes[0, 0].set_title("Residuals Over Time")
    axes[0, 0].grid(alpha=0.2)

    axes[0, 1].hist(residuals.values, bins=30, color="#ee9b00", alpha=0.8)
    axes[0, 1].set_title("Residual Distribution")

    qqplot(residuals.values, line="45", ax=axes[1, 0], fit=True)
    axes[1, 0].set_title("Q-Q Plot")

    max_lags = int(min(52, max(1, len(residuals) // 2 - 1)))
    plot_acf(residuals.values, lags=max_lags, ax=axes[1, 1])
    axes[1, 1].set_title("Residual ACF")
    _save(fig, out / f"{name.lower()}_residual_diagnostics.png", dpi)


def create_regression_importance_chart(importance: pd.DataFrame, name: str, out: Path, dpi: int) -> None:
    top = importance.sort_values("importance_mean", ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top["feature"][::-1], top["importance_mean"][::-1], color="#0a9396")
    ax.set_title(f"{name} Permutation Importance")
    ax.set_xlabel("Mean Importance")
    if name == "HistGradientBoosting":
        file_name = "hist_gradient_boosting_permutation_importance.png"
    elif name == "Extra Trees":
        file_name = "extra_trees_permutation_importance.png"
    else:
        file_name = f"{name.lower().replace(' ', '_')}_permutation_importance.png"
    _save(fig, out / file_name, dpi)


def create_regression_forecast_comparison(predictions: pd.DataFrame, out: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(predictions["timestamp"], predictions["actual"], color="black", lw=1.2, label="Actual")
    for model, g in predictions.groupby("model"):
        ax.plot(g["timestamp"], g["forecast"], lw=1.0, label=model)
    ax.set_title("Recursive Weekly Regression Forecast Comparison")
    ax.set_ylabel("MW")
    ax.legend()
    ax.grid(alpha=0.2)
    _save(fig, out / "regression_forecast_comparison.png", dpi)


def create_weekly_score_charts(scoreboard: pd.DataFrame, out: Path, dpi: int) -> None:
    rmse = scoreboard.sort_values("RMSE").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(rmse["model"], rmse["RMSE"], color="#0a9396")
    ax.set_title("Weekly RMSE Ranking")
    ax.set_ylabel("RMSE (MW)")
    ax.tick_params(axis="x", rotation=45)
    for i, b in enumerate(bars):
        ax.text(i, b.get_height() + max(1.0, b.get_height() * 0.01), f"{b.get_height():,.0f}", ha="center", va="bottom", fontsize=8)
    seasonal_rmse = rmse.loc[rmse["model"] == "Seasonal Persistence", "RMSE"]
    if len(seasonal_rmse):
        ax.axhline(float(seasonal_rmse.iloc[0]), linestyle="--", color="#ae2012", lw=1.2, label="Seasonal Persistence")
        ax.legend()
    _save(fig, out / "weekly_rmse_ranking.png", dpi)

    mae = scoreboard.sort_values("MAE").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(mae["model"], mae["MAE"], color="#ca6702")
    ax.set_title("Weekly MAE Ranking")
    ax.set_ylabel("MAE (MW)")
    ax.tick_params(axis="x", rotation=45)
    for i, b in enumerate(bars):
        ax.text(i, b.get_height() + max(1.0, b.get_height() * 0.01), f"{b.get_height():,.0f}", ha="center", va="bottom", fontsize=8)
    seasonal_mae = mae.loc[mae["model"] == "Seasonal Persistence", "MAE"]
    if len(seasonal_mae):
        ax.axhline(float(seasonal_mae.iloc[0]), linestyle="--", color="#ae2012", lw=1.2, label="Seasonal Persistence")
        ax.legend()
    _save(fig, out / "weekly_mae_ranking.png", dpi)


def create_weekly_overlay_chart(predictions: pd.DataFrame, out: Path, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(predictions["timestamp"], predictions["actual"], color="black", lw=1.7, label="Actual")
    style_map = {
        "Seasonal Persistence": {"color": "#6c757d", "linestyle": "--", "linewidth": 1.2},
        "SARIMA": {"color": "#005f73", "linestyle": "-", "linewidth": 1.4},
        "SARIMAX": {"color": "#0a9396", "linestyle": "-", "linewidth": 1.4},
        "Extra Trees": {"color": "#ca6702", "linestyle": "-.", "linewidth": 1.3},
        "HistGradientBoosting": {"color": "#ae2012", "linestyle": ":", "linewidth": 1.8},
    }
    for m in ["Seasonal Persistence", "SARIMA", "SARIMAX", "Extra Trees", "HistGradientBoosting"]:
        g = predictions[predictions["model"] == m]
        if len(g):
            ax.plot(g["timestamp"], g["forecast"], label=m, **style_map[m])
    ax.set_title("Weekly Forecast Overlay")
    ax.set_ylabel("MW")
    ax.legend(ncol=2, frameon=True)
    ax.grid(alpha=0.2)
    _save(fig, out / "weekly_forecasts_overlaid.png", dpi)
