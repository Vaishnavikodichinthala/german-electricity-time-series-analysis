from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from forecasting.baseline_models import run_baselines
from forecasting.charts import (
    create_acf_pacf_charts,
    create_stl_and_rolling_charts,
    create_weather_relationship_chart,
    create_weekly_overlay_chart,
    create_weekly_score_charts,
    create_exploration_charts,
)
from forecasting.diagnostics import save_temporal_split_summary, stationarity_table
from forecasting.io_pipeline import inspect_sources, prepare_curated_data
from forecasting.neural_forecaster import run_lstm
from forecasting.regression_models import run_regressors
from forecasting.sarima_search import run_sarima_search
from forecasting.sarimax_weather import evaluate_sarima, evaluate_sarimax
from forecasting.settings import load_settings, set_global_seed
from forecasting.tabular_features import build_weekly_regression_features


def _read_curated(settings):
    hourly = pd.read_csv(settings.paths.curated_dir / "hourly_germany_load.csv", parse_dates=["timestamp"])
    daily = pd.read_csv(settings.paths.curated_dir / "daily_germany_load.csv", parse_dates=["timestamp"])
    weekly = pd.read_csv(settings.paths.curated_dir / "weekly_germany_load.csv", parse_dates=["timestamp"])
    weekly_frame = pd.read_csv(settings.paths.curated_dir / "weekly_modelling_frame.csv", parse_dates=["timestamp"])
    return hourly, daily, weekly, weekly_frame


def stage_inspect(settings):
    audit = inspect_sources(settings)
    print(audit)


def stage_prepare(settings):
    summary = prepare_curated_data(settings)
    print(summary)


def stage_explore(settings):
    hourly, daily, weekly, weekly_frame = _read_curated(settings)
    create_exploration_charts(weekly, daily, hourly, settings.paths.charts_dir, settings.data["plot"]["dpi"])
    create_weather_relationship_chart(weekly_frame, settings.paths.charts_dir, settings.data["plot"]["dpi"])
    create_stl_and_rolling_charts(weekly, settings.paths.charts_dir, settings.data["plot"]["dpi"])
    create_acf_pacf_charts(weekly, settings.paths.charts_dir, settings.data["plot"]["dpi"])
    stationarity_table(settings, weekly.set_index("timestamp")["germany_load_mw"])
    save_temporal_split_summary(settings, weekly, hourly)


def stage_baselines(settings):
    _, _, weekly, _ = _read_curated(settings)
    run_baselines(settings, weekly)


def stage_sarima_search(settings):
    _, _, weekly, _ = _read_curated(settings)
    run_sarima_search(settings, weekly)


def stage_sarima(settings):
    _, _, _, weekly_frame = _read_curated(settings)
    evaluate_sarima(settings, weekly_frame)


def stage_sarimax(settings):
    _, _, _, weekly_frame = _read_curated(settings)
    evaluate_sarimax(settings, weekly_frame)


def stage_regressors(settings):
    _, _, _, weekly_frame = _read_curated(settings)
    features_df, _ = build_weekly_regression_features(settings, weekly_frame)
    run_regressors(settings, features_df)


def stage_lstm(settings):
    hourly, _, _, _ = _read_curated(settings)
    run_lstm(settings, hourly)


def stage_compare(settings):
    baseline_scores = pd.read_csv(settings.paths.results_dir / "baseline_scores.csv")
    sarima_scores = pd.read_csv(settings.paths.results_dir / "sarima_scores.csv")
    sarimax_scores = pd.read_csv(settings.paths.results_dir / "sarimax_scores.csv")
    reg_scores = pd.read_csv(settings.paths.results_dir / "regression_scores.csv")

    weekly_scores = pd.concat(
        [
            baseline_scores,
            sarima_scores,
            sarimax_scores.assign(model="SARIMAX"),
            reg_scores,
        ],
        ignore_index=True,
    )
    weekly_scores = weekly_scores[
        ["model", "RMSE", "MAE", "MAPE", "sMAPE", "MASE", "forecast_design", "runtime_seconds"]
    ].copy()

    base_row = weekly_scores[weekly_scores["model"] == "Seasonal Persistence"].iloc[0]
    weekly_scores["RMSE_improvement_vs_seasonal_persistence_percent"] = (
        (base_row["RMSE"] - weekly_scores["RMSE"]) / base_row["RMSE"] * 100
    )
    weekly_scores["MAE_improvement_vs_seasonal_persistence_percent"] = (
        (base_row["MAE"] - weekly_scores["MAE"]) / base_row["MAE"] * 100
    )

    weekly_scores.to_csv(settings.paths.results_dir / "weekly_model_scoreboard.csv", index=False)

    baseline_pred = pd.read_csv(settings.paths.results_dir / "baseline_predictions.csv", parse_dates=["timestamp"])
    sarima_pred = pd.read_csv(settings.paths.results_dir / "sarima_predictions.csv", parse_dates=["timestamp"]).assign(model="SARIMA")
    sarimax_pred = pd.read_csv(settings.paths.results_dir / "sarimax_predictions.csv", parse_dates=["timestamp"]).assign(model="SARIMAX")
    reg_pred = pd.read_csv(settings.paths.results_dir / "regression_predictions.csv", parse_dates=["timestamp"])

    compare_pred = pd.concat(
        [
            baseline_pred,
            sarima_pred[["timestamp", "actual", "forecast", "model"]],
            sarimax_pred[["timestamp", "actual", "forecast", "model"]],
            reg_pred[["timestamp", "actual", "forecast", "model"]],
        ],
        ignore_index=True,
    )
    create_weekly_score_charts(weekly_scores, settings.paths.charts_dir, settings.data["plot"]["dpi"])
    create_weekly_overlay_chart(compare_pred, settings.paths.charts_dir, settings.data["plot"]["dpi"])


def stage_all(settings):
    stage_inspect(settings)
    stage_prepare(settings)
    stage_explore(settings)
    stage_baselines(settings)
    stage_sarima_search(settings)
    stage_sarima(settings)
    stage_sarimax(settings)
    stage_regressors(settings)
    stage_lstm(settings)
    stage_compare(settings)


def main():
    parser = argparse.ArgumentParser(description="Germany electricity forecasting study pipeline")
    parser.add_argument(
        "stage",
        choices=[
            "inspect",
            "prepare",
            "explore",
            "baselines",
            "sarima-search",
            "sarima",
            "sarimax",
            "regressors",
            "lstm",
            "compare",
            "all",
        ],
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    settings = load_settings(root)
    set_global_seed(settings.seed)

    dispatch = {
        "inspect": stage_inspect,
        "prepare": stage_prepare,
        "explore": stage_explore,
        "baselines": stage_baselines,
        "sarima-search": stage_sarima_search,
        "sarima": stage_sarima,
        "sarimax": stage_sarimax,
        "regressors": stage_regressors,
        "lstm": stage_lstm,
        "compare": stage_compare,
        "all": stage_all,
    }
    dispatch[args.stage](settings)


if __name__ == "__main__":
    main()
